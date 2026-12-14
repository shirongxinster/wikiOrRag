from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TypedDict, cast

from decisionrag.jev import JEV_MODEL, Judgment, _settings, openrouter_choices_with_usage
from decisionrag.vectors import EMBEDDING_MODEL, _embed
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import MODEL, QUERY_PREFIX, ROOT, Case, Grade, Reply, api_key, generate_with_limit
from scripts.evaluate_jev_candidate_pools import ANSWER_SIZE, Prepared, identify, judge, numbered
from scripts.evaluate_jev_continuous import URL, DecisionUsage, Evidence
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, retrieve_candidates

ROUTES: dict[str, str] = {"fusion": "Fusion 前10", "unguarded": "缺证据时补 Fusion 下一段",
                          "gated": "Jev 判缺再选补充证据"}
GATE: str = (
    "只根据前十段判断，当前原文能否完整回答问题中用户明确要求的各项结论和必要条件。"
    "按业务、对象、政策日期、情形和办理阶段逐项核对，不要为题面没有问的事项扩大范围。"
    "同业务通用规定可以与专项条款组合。只有同词但属于别的业务阶段不能作依据。"
    "如果题意清楚且缺少实质依据，选择 gap。范围无法确定或没有证据支持确定结论时选择 uncertain，"
    "但能明确说出缺哪类原文时选择 gap。"
)
SELECT: str = (
    "前十段已经判断存在证据缺口。选择一条补充候选，它必须提供原前十段缺少的实质依据，"
    "并能与原前十段共同回答题面明确要求的内容。"
    "必须核对同一项业务、对象、办理阶段和日期，允许明确适用的通用条款。"
    "正文不能核实的推断、仅重复前十段、只含相同词语但属其他业务或阶段，均选择 none。"
    "如果候选都不合适或范围无法确认，选择 none。"
)


class Trace(Prepared):
    gate: str | None
    selected: int | None
    supplement_candidates: Evidence


def context_for(case: Case, evidence: Evidence) -> dict[str, str]:
    return {"用户问题": case["question"], "政策参考日": case["as_of"],
            "原有证据": json.dumps(evidence, ensure_ascii=False)}


def decide(judgment: Judgment, context: dict[str, str], key: str) -> tuple[str | None, DecisionUsage]:
    started: float = perf_counter()
    choices, usage = openrouter_choices_with_usage([judgment], context, key)
    return choices[judgment["key"]], {"seconds": perf_counter() - started, "usage": usage}


def linked_candidates(original: Evidence, tail: Evidence, corpus: Evidence) -> Evidence:
    existing: set[tuple[str, int]] = {identify(p) for p in original}
    dependencies: set[str] = {target for p in original for target in cast(list[str], p.get("依据条款ID", []))}
    linked: Evidence = [p for p in corpus if identify(p)[0] in dependencies]
    # 优先显式关联条款，剩余候选沿用原 Fusion 排名，限定补查规模。
    available: dict[tuple[str, int], dict[str, object]] = {}
    for passage in [*linked, *tail]:
        identity: tuple[str, int] = identify(passage)
        if identity not in existing:
            available.setdefault(identity, passage)
    return numbered(list(available.values())[:10])


def prepare(case: Case, pool: Evidence, corpus: Evidence, key: str) -> Trace:
    original: Evidence = pool[:ANSWER_SIZE]
    extra: Evidence = linked_candidates(original, pool[ANSWER_SIZE:], corpus)
    context: dict[str, str] = context_for(case, original)
    gate: Judgment = {"key": "coverage", "prompt": GATE, "options": {
        "enough": "前十段足以回答题面明确所问和必要限定。",
        "gap": "题意清楚，前十段缺少回答该问题的一项具体实质依据。",
        "uncertain": "无法确定题意、适用范围或证据缺口。"}}
    coverage, usage = decide(gate, context, key)
    calls: dict[str, DecisionUsage] = {"coverage": usage}
    selected: int | None = None
    if coverage == "gap" and extra:
        options: dict[str, str] = {"none": "都没有填补缺口，或无法核对适用范围。"}
        options.update({str(i): f"补充候选{i}提供一项适用于当前问题且原前十段没有的实质依据。"
                        for i in range(1, len(extra) + 1)})
        choice, second = decide({"key": "supplement", "prompt": SELECT, "options": options},
            {**context, "补充候选": json.dumps(extra, ensure_ascii=False)}, key)
        calls["supplement"] = second
        selected = int(choice) if choice is not None and choice != "none" else None
    gated: Evidence = numbered([*original, extra[selected - 1]]) if selected is not None else original
    # 同一触发题给两组相同的证据预算，直接补段组采用 Fusion 下一段。
    unguarded: Evidence = numbered([*original, pool[ANSWER_SIZE]]) if selected is not None else original
    return {"case": case, "gate": coverage, "selected": selected, "supplement_candidates": extra,
            "pools": {"fusion": pool, "supplement": extra},
            "evidence": {"fusion": original, "unguarded": unguarded, "gated": gated},
            "scores": {}, "jev_calls": calls}


def evaluate(identifier: str, trace: Trace, out: Path, key: str) -> None:
    checkpoint: Path = out / "generated" / f"{identifier}.json"
    if checkpoint.exists():
        previous: dict[str, dict[str, Answer] | dict[str, Reply]] = json.loads(checkpoint.read_bytes())
        answers: dict[str, Answer] = cast(dict[str, Answer], previous["answers"])
        calls: dict[str, Reply] = cast(dict[str, Reply], previous["calls"])
    else:
        answers = {}
        calls = {}
        for route, evidence in trace["evidence"].items():
            duplicate: str | None = next((name for name in answers if trace["evidence"][name] == evidence), None)
            if duplicate is None:
                answers[route], calls[route] = generate_with_limit(trace["case"], evidence, key, 7000)
            else:
                answers[route], calls[route] = answers[duplicate], calls[duplicate]
        save_progress(checkpoint, {"answers": answers, "calls": calls})
    grades: dict[str, Grade] = judge(identifier, trace, answers, key)
    save_progress(out / f"{identifier}.json", {**trace, "answers": answers, "calls": calls, "grades": grades})
    print(identifier, trace["gate"], trace["selected"], {r: g["grade"] for r, g in grades.items()}, flush=True)


def run_one(identifier: str, case: Case, pool: Evidence, corpus: Evidence, out: Path, key: str, jev_key: str) -> None:
    checkpoint: Path = out / "retrieval" / f"{identifier}.json"
    trace: Trace
    if checkpoint.exists():
        trace = json.loads(checkpoint.read_bytes())
    else:
        trace = prepare(case, pool, corpus, jev_key)
        save_progress(checkpoint, dict(trace))
    evaluate(identifier, trace, out, key)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    cases: dict[str, Case] = json.loads(args.cases.read_bytes())
    out: Path = args.output
    for name in ("retrieval", "generated"):
        (out / name).mkdir(parents=True, exist_ok=True)
    files: list[Path] = [*sorted((ROOT / "knowledge").glob("*.json")), Path(__file__),
        ROOT / "decisionrag/jev.py", ROOT / "scripts/evaluate_jev_accuracy.py",
        ROOT / "scripts/evaluate_jev_candidate_pools.py", ROOT / "scripts/evaluate_final_answers.py",
        ROOT / "scripts/evaluate_traditional_rag.py"]
    manifest: dict[str, object] = {"cases_sha256": sha256(args.cases.read_bytes()).hexdigest(),
        "case_ids": list(cases), "routes": ROUTES, "answer_model": MODEL, "effort": "low",
        "embedding_model": EMBEDDING_MODEL, "jev_model": JEV_MODEL,
        "files": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in files}}
    manifest_file: Path = out / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_bytes()) != manifest:
        raise ValueError("当前配置与冻结果不一致")
    save_progress(manifest_file, manifest)
    pending: dict[str, Case] = {i: case for i, case in cases.items() if not (out / f"{i}.json").exists()}
    if not pending:
        return
    index: SearchIndex = build_index(ROOT, URL)
    queries: list[str] = [QUERY_PREFIX + case["question"] for case in pending.values()]
    vectors: list[list[float]] = [v for start in range(0, len(queries), 24)
        for v in _embed(URL, EMBEDDING_MODEL, queries[start:start + 24])]
    key: str = api_key(Path("C:/Users/user/deepseek.txt"))
    jev_key: str = _settings()["OPENROUTER_API_KEY"]
    print(f"已召回 {len(pending)} 题", flush=True)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs: dict[Future[None], str] = {
            pool.submit(run_one, i, case, retrieve_candidates(case["question"], vector, index, 20),
                        index["passages"], out, key, jev_key): i
            for (i, case), vector in zip(pending.items(), vectors, strict=True)}
        for future in as_completed(jobs):
            identifier: str = jobs[future]
            try:
                future.result()
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                errors[identifier] = type(error).__name__
                print(identifier, errors[identifier], str(error)[:160], flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 题待补跑")


if __name__ == "__main__":
    main()
