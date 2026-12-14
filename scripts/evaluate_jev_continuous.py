from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TypedDict, cast
from urllib.error import HTTPError, URLError

from decisionrag.jev import JEV_MODEL, _settings, openrouter_choices_with_usage, openrouter_decisions, passage_judgments
from decisionrag.vectors import EMBEDDING_MODEL, _embed
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import (
    JUDGE, MODEL, QUERY_PREFIX, ROOT, Case, Grade, Reply, api_key, blind_grade_with_limit, generate_with_limit,
)
from scripts.evaluate_traditional_jev import order_passages, save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, retrieve

Evidence = list[dict[str, object]]
PROMPT: str = ("这段原文是否直接支持用户所问的至少一项结论？核对业务、对象、办理阶段、条件、"
               "文件和政策参考日。只有同一主题或关键词、实际适用范围不同的，应判为否。")
URL: str = "http://127.0.0.1:11435"


class DecisionUsage(TypedDict):
    seconds: float
    usage: dict[str, object]


def score_evidence(case: Case, evidence: Evidence, key: str) -> tuple[dict[str, float], DecisionUsage]:
    _, context = passage_judgments(case["question"], case["as_of"], evidence)
    positions: list[str] = [f"段落{number}" for number in range(1, len(evidence) + 1)]
    questions: dict[str, object] = {name: {"type": "noul", "instructions": f"只评估{name}。{PROMPT}"}
                                    for name in positions}
    started: float = perf_counter()
    response: dict[str, object] = openrouter_decisions(context, questions, key)
    elapsed: float = perf_counter() - started
    raw: dict[str, dict[str, object]] = cast(dict[str, dict[str, object]], response["answers"])
    values: dict[str, float] = {}
    for name in positions:
        score: object = raw[name].get("noul")
        if raw[name].get("type") != "noul" or type(score) not in (int, float) or not 0 <= cast(float, score) <= 1:
            raise ValueError(f"Jev 返回了无效的连续分数：{name}")
        values[name] = float(cast(float, score))
    return values, {"seconds": elapsed, "usage": cast(dict[str, object], response.get("usage") or {})}


def prepare(case: Case, evidence: Evidence, jev_key: str) -> dict[str, object]:
    judgments, context = passage_judgments(case["question"], case["as_of"], evidence)
    started: float = perf_counter()
    grades, usage = openrouter_choices_with_usage(judgments, context, jev_key)
    ordinal_cost: DecisionUsage = {"seconds": perf_counter() - started, "usage": usage}
    values, continuous_cost = score_evidence(case, evidence, jev_key)
    ordinal: Evidence = [{k: v for k, v in passage.items() if k != "候选编号"}
                         for passage in order_passages(evidence, grades)]
    positions: list[int] = sorted(range(len(evidence)), key=lambda i: -values[f"段落{i + 1}"])
    continuous: Evidence = [{**evidence[index], "编号": number} for number, index in enumerate(positions, 1)]
    return {"case": case, "evidence": {"fusion": evidence, "ordinal": ordinal, "continuous": continuous},
            "ordinal_grades": grades, "continuous_scores": values,
            "jev_calls": {"ordinal": ordinal_cost, "continuous": continuous_cost}}


def evaluate(identifier: str, trace: dict[str, object], key: str) -> dict[str, object]:
    case: Case = cast(Case, trace["case"])
    variants: dict[str, Evidence] = cast(dict[str, Evidence], trace["evidence"])
    answers: dict[str, Answer] = {}
    calls: dict[str, Reply] = {}
    representative: dict[str, str] = {}
    for route, evidence in variants.items():
        representative[route] = next((other for other in answers if variants[other] == evidence), route)
        if representative[route] == route:
            answers[route], calls[route] = generate_with_limit(case, evidence, key, 7000)
    unique_answers: dict[str, Answer] = {}
    for route, name in representative.items():
        answer: Answer = answers[name]
        unique: str = next((other for other, prior in unique_answers.items() if prior["answer"] == answer["answer"]), name)
        unique_answers[unique] = answer
        representative[route] = unique
    judge_case: Case = {**case, "source": variants["fusion"]}
    grades: dict[str, Grade] = blind_grade_with_limit(identifier, judge_case, unique_answers, key, 9000)
    return {**trace, "answers": {route: answers[name] for route, name in representative.items()},
            "calls": calls, "grades": {route: grades[name] for route, name in representative.items()}}


def run_one(identifier: str, case: Case, evidence: Evidence, out: Path, key: str, jev_key: str) -> None:
    checkpoint: Path = out / "retrieval" / f"{identifier}.json"
    trace: dict[str, object]
    if checkpoint.exists():
        trace = json.loads(checkpoint.read_bytes())
    else:
        trace = prepare(case, evidence, jev_key)
        save_progress(checkpoint, trace)
    result: dict[str, object] = evaluate(identifier, trace, key)
    save_progress(out / f"{identifier}.json", result)
    print(identifier, {name: row["grade"] for name, row in cast(dict[str, Grade], result["grades"]).items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="同一 Fusion 前十的 Jev 三档与连续分数对照")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    cases: dict[str, Case] = json.loads(args.cases.read_bytes())
    out: Path = args.output
    (out / "retrieval").mkdir(parents=True, exist_ok=True)
    paths: list[Path] = [*sorted((ROOT / "knowledge").glob("*.json")), Path(__file__),
        ROOT / "decisionrag/jev.py", ROOT / "scripts/evaluate_traditional_rag.py",
        ROOT / "scripts/evaluate_traditional_jev.py", ROOT / "scripts/evaluate_jev_accuracy.py",
        ROOT / "scripts/evaluate_final_answers.py"]
    fingerprint: dict[str, object] = {"cases_sha256": sha256(args.cases.read_bytes()).hexdigest(),
        "model": MODEL, "effort": "low", "embedding": EMBEDDING_MODEL, "jev": JEV_MODEL, "judge": JUDGE,
        "files": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in paths}}
    manifest: Path = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != fingerprint:
        raise ValueError("已有清单与当前配置不符")
    save_progress(manifest, fingerprint)
    pending: dict[str, Case] = {identifier: case for identifier, case in cases.items()
                                if not (out / f"{identifier}.json").exists()}
    if not pending:
        return
    key: str = api_key(Path("C:/Users/user/deepseek.txt"))
    jev_key: str = _settings()["OPENROUTER_API_KEY"]
    index: SearchIndex = build_index(ROOT, URL)
    vectors: list[list[float]] = _embed(URL, EMBEDDING_MODEL,
                                       [QUERY_PREFIX + case["question"] for case in pending.values()])
    print(f"已召回 {len(pending)} 题，开始三路排序作答", flush=True)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs: dict[Future[None], str] = {
            pool.submit(run_one, identifier, case, retrieve(case["question"], vector, index), out, key, jev_key): identifier
            for (identifier, case), vector in zip(pending.items(), vectors, strict=True)
        }
        for future in as_completed(jobs):
            identifier = jobs[future]
            try:
                future.result()
            except (ValueError, RuntimeError, URLError, TimeoutError, KeyError) as error:
                errors[identifier] = f"HTTP {error.code}" if isinstance(error, HTTPError) else str(error)
                print(identifier, errors[identifier], flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 题待补跑")


if __name__ == "__main__":
    main()
