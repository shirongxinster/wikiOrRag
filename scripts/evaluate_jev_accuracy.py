from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic, sleep
from typing import NotRequired, TypedDict, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from decisionrag.jev import JEV_MODEL
from decisionrag.vectors import EMBEDDING_MODEL, _embed
from scripts.compare_jev_evidence import compare_evidence
from scripts.evaluate_final_answers import Answer, answer_request, parse_answer
from scripts.evaluate_traditional_jev import BaselineAnswer, save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, retrieve

ROOT: Path = Path(__file__).resolve().parents[1]
MODEL: str = "deepseek-v4.1-flash"
ENDPOINT: str = "https://www.rayinai.com/v1/chat/completions"
QUERY_PREFIX: str = "Instruct: Given a Chinese housing provident fund question, retrieve the relevant policy text.\nQuery: "
JUDGE: str = (
    "依据题面、参考答案和归档条款对匿名回答独立评分。允许等价表达及准确的补充。"
    "pass 表示完整正确，partial 表示核心正确但有实质漏答或缺少影响结论的限定，"
    "fail 表示核心错误、可答时拒答、或给出误导办理的条件。"
    "题面或参考答案存在歧义、过时或与原文冲突时，说明问题并给出 review。"
    "归档条款只在具备相应口径时使用。两份原文范围有差异时按题面限定核对。"
    "引用编号不参与评分。输出 JSON 对象，键是匿名回答编号，值有 grade 和 reason 两个字符串字段。"
)


class Case(TypedDict):
    question: str
    as_of: str
    gold: str
    source: NotRequired[list[dict[str, object]]]


class Reply(TypedDict):
    content: str
    seconds: float
    usage: dict[str, object]
    attempts: int


class Grade(TypedDict):
    grade: str
    reason: str


def api_key(path: Path) -> str:
    match: re.Match[str] | None = re.fullmatch(
        r"\s*api-key\s*[:=]\s*(.+?)\s*", path.read_text(encoding="utf-8-sig"), re.I)
    if match is None:
        raise ValueError("凭据文件缺少 api-key")
    return match[1].strip(chr(34) + chr(39))


def request_model(messages: list[dict[str, str]], key: str, max_tokens: int) -> Reply:
    data: dict[str, object] = {"model": MODEL, "messages": messages, "temperature": 0, "stream": False,
        "response_format": {"type": "json_object"}, "thinking": {"type": "enabled"},
        "reasoning_effort": "low", "max_tokens": max_tokens}
    request: Request = Request(ENDPOINT, data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "DecisionRAG-Evaluation/1"})
    started: float = monotonic()
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as response:
                raw: dict[str, object] = json.load(response)
            if raw["model"] != MODEL:
                raise ValueError("接口返回了不同的模型")
            choices: list[dict[str, object]] = cast(list[dict[str, object]], raw["choices"])
            message: dict[str, str] = cast(dict[str, str], choices[0]["message"])
            if not message.get("content", "").strip():
                raise ValueError("接口未生成可用内容")
            return {"content": message["content"], "seconds": monotonic() - started,
                    "usage": cast(dict[str, object], raw.get("usage") or {}), "attempts": attempt + 1}
        except HTTPError as error:
            if error.code not in {408, 429, 500, 502, 503, 504} or attempt == 3:
                raise RuntimeError(f"DeepSeek 请求失败，HTTP {error.code}") from None
        except (TimeoutError, URLError):
            if attempt == 3:
                raise
        sleep(2 ** (attempt + 1))
    raise RuntimeError("DeepSeek 重试结束")


def generate_with_limit(case: Case, evidence: list[dict[str, object]], key: str, max_tokens: int) -> tuple[Answer, Reply]:
    body: dict[str, object] = answer_request(case["question"], case["as_of"], evidence, MODEL)
    messages: list[dict[str, str]] = cast(list[dict[str, str]], body["messages"])
    messages[0]["content"] += "\n只输出符合以下 JSON Schema 的 JSON 对象：" + json.dumps(
        body["format"], ensure_ascii=False)
    reply: Reply = request_model(messages, key, max_tokens)
    return parse_answer(reply["content"], len(evidence)), reply


def generate(case: Case, evidence: list[dict[str, object]], key: str) -> tuple[Answer, Reply]:
    return generate_with_limit(case, evidence, key, 3500)


def blind_grade_with_limit(identifier: str, case: Case, answers: dict[str, Answer], key: str,
                           max_tokens: int) -> dict[str, Grade]:
    routes: list[str] = list(answers)
    Random(identifier).shuffle(routes)
    labels: dict[str, str] = {str(number): route for number, route in enumerate(routes, 1)}
    query: dict[str, object] = {"问题": case["question"], "日期": case["as_of"], "参考答案": case["gold"],
        "归档条款": case.get("source", []),
        "匿名回答": {label: answers[route]["answer"] for label, route in labels.items()}}
    reply: Reply = request_model([{"role": "system", "content": JUDGE},
        {"role": "user", "content": json.dumps(query, ensure_ascii=False)}], key, max_tokens)
    grades: dict[str, Grade] = json.loads(reply["content"])
    if grades.keys() != labels.keys() or any(
        item["grade"] not in {"pass", "partial", "fail", "review"} or not item["reason"].strip()
        for item in grades.values()
    ):
        raise ValueError("DeepSeek 缺少有效判分")
    return {route: grades[label] for label, route in labels.items()}


def blind_grade(identifier: str, case: Case, answers: dict[str, Answer], key: str) -> dict[str, Grade]:
    return blind_grade_with_limit(identifier, case, answers, key, 5500)


def evaluate_case(identifier: str, case: Case, candidates: list[dict[str, object]],
                  corpus: list[dict[str, object]], url: str, key: str,
                  routes: list[str]) -> dict[str, object]:
    row: BaselineAnswer = {"question": case["question"], "as_of": case["as_of"],
                           "evidence": candidates, "answer": "", "citations": []}
    selection = compare_evidence(row, corpus, url)
    choices: dict[str, list[dict[str, object]]] = selection["variants"]
    evidence: dict[str, list[dict[str, object]]] = {route: choices.get(route, candidates) for route in routes}
    answers: dict[str, Answer] = {}
    calls: dict[str, Reply] = {}
    for route in routes:
        previous: str | None = next((name for name in answers if evidence[name] == evidence[route]), None)
        if previous is not None:
            answers[route] = answers[previous]
            calls[route] = calls[previous]
        elif evidence[route]:
            answers[route], calls[route] = generate(case, evidence[route], key)
        else:
            answers[route] = {"answer": "当前检索结果缺少可支持答复的政策依据。", "citations": []}
            calls[route] = {"content": "", "seconds": 0.0, "usage": {}, "attempts": 0}
    unique: dict[str, Answer] = {
        route: answer for route, answer in answers.items()
        if route == next(name for name in answers if answers[name]["answer"] == answer["answer"])
    }
    scored: dict[str, Grade] = blind_grade(identifier, case, unique, key)
    grades: dict[str, Grade] = {route: scored[next(
        name for name in unique if unique[name]["answer"] == answer["answer"]
    )] for route, answer in answers.items()}
    return {"case": case, "evidence": evidence, "jev": selection["jev"], "answers": answers,
            "calls": calls, "grades": grades}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="传统 RAG 与 Jev 的同候选盲评")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--credential", type=Path, required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--routes", nargs="+", choices=["baseline", "protected", "reranked", "filtered"], required=True)
    parser.add_argument("--workers", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    cases: dict[str, Case] = json.loads(args.cases.read_bytes())
    key: str = api_key(args.credential)
    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)
    fingerprint: dict[str, object] = {
        "cases": sha256(args.cases.read_bytes()).hexdigest(), "routes": args.routes,
        "model": MODEL, "embedding": EMBEDDING_MODEL, "jev": JEV_MODEL, "judge": JUDGE, "effort": "low",
        "files": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in [
            *sorted((ROOT / "knowledge").glob("*.json")), Path(__file__),
            ROOT / "scripts/evaluate_final_answers.py", ROOT / "scripts/evaluate_traditional_rag.py",
            ROOT / "scripts/compare_jev_evidence.py", ROOT / "scripts/evaluate_traditional_jev.py",
            ROOT / "decisionrag/jev.py",
        ]},
    }
    manifest: Path = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != fingerprint:
        raise ValueError("输出目录已有不同配置的评测")
    save_progress(manifest, fingerprint)
    remaining: dict[str, Case] = {identifier: case for identifier, case in cases.items()
                                 if not (out / f"{identifier}.json").exists()}
    if not remaining:
        return
    index: SearchIndex = build_index(ROOT, args.ollama_url)
    queries: list[str] = [QUERY_PREFIX + case["question"] for case in remaining.values()]
    vectors: list[list[float]] = [
        vector for start in range(0, len(queries), 24)
        for vector in _embed(args.ollama_url, EMBEDDING_MODEL, queries[start:start + 24])
    ]
    print(f"已召回 {len(remaining)} 题，开始配对作答和盲评", flush=True)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs: dict[Future[dict[str, object]], str] = {
            pool.submit(evaluate_case, identifier, case, retrieve(case["question"], vector, index),
                        index["passages"], args.ollama_url, key, args.routes): identifier
            for (identifier, case), vector in zip(remaining.items(), vectors, strict=True)
        }
        for job in as_completed(jobs):
            identifier = jobs[job]
            try:
                result: dict[str, object] = job.result()
                save_progress(out / f"{identifier}.json", result)
                print(identifier, result["grades"], flush=True)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
                errors[identifier] = f"{type(error).__name__} {error}"
                print(identifier, errors[identifier], flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 题运行失败，重启同一命令可补跑")


if __name__ == "__main__":
    main()
