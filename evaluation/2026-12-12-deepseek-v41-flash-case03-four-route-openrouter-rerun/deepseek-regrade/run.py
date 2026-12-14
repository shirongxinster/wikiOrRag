from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from typing import TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.evaluate_traditional_jev import save_progress
from scripts.render_evaluation_table import render_table


class Score(TypedDict):
    grade: str
    reason: str


def read_key(path: Path) -> str:
    match: re.Match[str] | None = re.fullmatch(
        r"\s*api-key\s*[:=]\s*(.+?)\s*", path.read_text(encoding="utf-8-sig"), re.I
    )
    if match is None:
        raise ValueError("凭据文件缺少 api-key")
    return match[1].strip("\"'")


def judge(
    context: dict[str, object], endpoint: str, key: str, model: str,
    labels: tuple[str, ...], grades: set[str], request_lock: Lock, starts: list[float],
) -> dict[str, Score]:
    instructions: str = (
        "对同一题的匿名回答逐条独立判分。使用给定规则和参考答案，"
        "允许等价表达和准确且不误导的补充。每个回答给出具体理由，"
        "扣分时说明错漏的条件、数值或结论。只返回 JSON 对象，"
        "键为回答编号，值为含 grade 和 reason 的对象。"
    )
    payload: dict[str, object] = {
        "model": model, "temperature": 0, "thinking": {"type": "enabled"},
        "reasoning_effort": "low", "max_tokens": 5500, "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
    }
    request: Request = Request(
        endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "User-Agent": "DecisionRAG-Evaluation/1",
        },
    )
    for attempt in range(5):
        try:
            with request_lock:
                sleep(max(0.0, starts[0] + 2.2 - monotonic()))
                starts[0] = monotonic()
            with urlopen(request, timeout=90) as response:
                result: dict = json.load(response)
            if result.get("model") != model:
                raise RuntimeError("判分接口返回了不同的模型")
            scores: dict[str, Score] = json.loads(result["choices"][0]["message"]["content"])
            if set(scores) != set(labels) or any(
                value["grade"] not in grades or not value["reason"].strip() for value in scores.values()
            ):
                raise ValueError("判分缺少有效等级或理由")
            return scores
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code in (401, 403):
                raise
            print("判分重试", context["题号"], attempt + 1, type(error).__name__, flush=True)
            sleep(3 * (attempt + 1))
    raise RuntimeError("判分循环未返回结果")


def main() -> None:
    output: Path = Path(__file__).resolve().parent
    source: Path = output.parent
    source_manifest: dict = json.loads((source / "manifest.json").read_bytes())
    comparison_bytes: bytes = (source / "comparison.json").read_bytes()
    comparison: dict = json.loads(comparison_bytes)
    rubric: dict = source_manifest["answer_grading_rubric"]
    model: str = source_manifest["model"]
    routes: tuple[str, ...] = tuple(source_manifest["routes"])
    labels: tuple[str, ...] = ("R1", "R2", "R3", "R4")
    endpoint: str = source_manifest["base_url"] + "/chat/completions"
    key: str = read_key(Path("C:/Users/user/deepseek.txt"))
    request_lock: Lock = Lock()
    starts: list[float] = [0.0]
    manifest_path: Path = output / "manifest.json"
    score_path: Path = output / "grades-with-reasons.json"
    manifest: dict = {
        **source_manifest, "judge_model": model, "judge_provider": "rayinai",
        "source_comparison_sha256": sha256(comparison_bytes).hexdigest(),
        "judge_runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if score_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("现有断点使用了不同的答复或判分配置")
    save_progress(manifest_path, manifest)
    saved: dict[str, dict[str, Score]] = json.loads(score_path.read_bytes()) if score_path.exists() else {}

    def grade_case(entry: tuple[int, str]) -> tuple[str, dict[str, Score]]:
        index, case_id = entry
        row: dict = comparison[case_id]
        offset: int = index % len(routes)
        order: tuple[str, ...] = routes[offset:] + routes[:offset]
        context: dict[str, object] = {
            "题号": source_manifest["files"][case_id], "题目": row["question"],
            "政策参考日": row["as_of"], "参考答案": row["gold"], "评分规则": rubric["options"],
            "匿名回答": {label: row["deepseek"][route]["answer"] for label, route in zip(labels, order, strict=True)},
        }
        scores: dict[str, Score] = judge(context, endpoint, key, model, labels, set(rubric["options"]), request_lock, starts)
        return case_id, {route: scores[label] for label, route in zip(labels, order, strict=True)}

    pending: list[tuple[int, str]] = [(index, case_id) for index, case_id in enumerate(comparison) if case_id not in saved]
    if pending and not saved:
        case_id, scores = grade_case(pending.pop(0))
        saved[case_id] = scores
        save_progress(score_path, saved)
        print("单题验证通过，开始全量判分", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for case_id, scores in pool.map(grade_case, pending):
            saved[case_id] = scores
            save_progress(score_path, saved)
            if len(saved) % 5 == 0:
                print("已判分", len(saved), "/", len(comparison), flush=True)
    regraded: dict = {
        case_id: {**row, "grades": {**row["grades"], "after": {
            route: saved[case_id][route]["grade"] for route in routes
        }}, "regrade_reasons": {route: saved[case_id][route]["reason"] for route in routes}}
        for case_id, row in comparison.items()
    }
    counts: dict[str, Counter[str]] = {
        route: Counter(row["grades"]["after"][route] for row in regraded.values()) for route in routes
    }
    save_progress(output / "comparison.json", regraded)
    save_progress(output / "summary.json", {"judge_model": model, "questions": len(regraded), "grades": counts})
    table: Path = render_table(output)
    html: str = table.read_text(encoding="utf-8")
    details: dict[str, dict[str, str]] = {
        f"{source_manifest['files'][case_id]}-{route}": {
            "jev": row["grades"]["deepseek"][route], "reason": row["regrade_reasons"][route],
        }
        for case_id, row in regraded.items() for route in routes
    }
    detail_json: str = json.dumps(details, ensure_ascii=False).replace("<", "\\u003c")
    html = html.replace("</dl>", '<dt>原 Jev 判分</dt><dd id="original-score"></dd>'
                        '<dt>DeepSeek 判分理由</dt><dd id="judge-reason"></dd></dl>', 1)
    html = html.replace('  const cells =', f'  const judgeDetails = {detail_json};\n  const cells =', 1)
    html = html.replace('    dialog.showModal();', '''
    const judgment = judgeDetails[button.dataset.cell];
    const labels = {pass: "通过", partial: "部分正确", fail: "错误"};
    document.getElementById("original-score").textContent = labels[judgment.jev] ?? "未判定";
    document.getElementById("judge-reason").textContent = judgment.reason;
    dialog.showModal();''', 1)
    html = html.replace("<title>cases-03", "<title>cases-03 · DeepSeek 重判", 1)
    table.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
