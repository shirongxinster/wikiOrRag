from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from time import perf_counter, sleep
from typing import NotRequired, TypedDict, cast
from urllib.error import HTTPError, URLError

from decisionrag.jev import JEV_MODEL, OPENROUTER_JEV_MODEL, _settings, passage_judgments, select_options
from scripts.evaluate_final_answers import Answer, answer_at_url
from scripts.evaluate_traditional_rag import build_passages
from scripts.rerun_retrieval_comparison import _retry, _write


class BaselineAnswer(Answer):
    question: str
    as_of: str
    evidence: list[dict[str, object]]


class Baseline(TypedDict):
    answer_model: str
    results: dict[str, BaselineAnswer]


class FilteredAnswer(TypedDict):
    question: str
    as_of: str
    grades: dict[str, str | None]
    evidence: list[dict[str, object]]
    answer: NotRequired[str]
    citations: NotRequired[list[int]]
    fallback_reason: NotRequired[str]
    restored_clauses: NotRequired[list[str]]
    jev_seconds: NotRequired[float]


GRADES: dict[str, int] = {"direct": 2, "support": 1, "discard": 0}
TRADITIONAL_EVIDENCE_MODE: str = "protected_dependencies"


def passage_grades(row: BaselineAnswer, url: str) -> dict[str, str | None]:
    judgments, context = passage_judgments(row["question"], row["as_of"], row["evidence"])
    return _retry(lambda: select_options(judgments, context, url, JEV_MODEL))


def order_passages(evidence: list[dict[str, object]], grades: dict[str, str | None]) -> list[dict[str, object]]:
    positions: list[int] = sorted(range(len(evidence)),
        key=lambda index: -GRADES.get(grades[f"段落{index + 1}"] or "discard", 0))
    return [{**evidence[index], "候选编号": evidence[index]["编号"], "编号": position}
            for position, index in enumerate(positions, 1)]


def filter_passages(evidence: list[dict[str, object]], grades: dict[str, str | None]) -> list[dict[str, object]]:
    scored: list[tuple[str, dict[str, object]]] = [
        (grade, passage) for position, passage in enumerate(evidence, 1)
        if (grade := grades[f"段落{position}"]) in {"direct", "support"}
    ]
    ranked: list[tuple[str, dict[str, object]]] = sorted(scored, key=lambda item: -GRADES[item[0]])
    return [{**passage, "候选编号": passage["编号"], "编号": position}
            for position, (_, passage) in enumerate(ranked, 1)]


def score_passages(row: BaselineAnswer, url: str) -> FilteredAnswer:
    grades: dict[str, str | None] = passage_grades(row, url)
    evidence: list[dict[str, object]] = filter_passages(row["evidence"], grades)
    return {"question": row["question"], "as_of": row["as_of"], "grades": grades, "evidence": evidence}


def protected_evidence(row: BaselineAnswer, grades: dict[str, str | None],
                       corpus: list[dict[str, object]]) -> FilteredAnswer:
    result: FilteredAnswer = {"question": row["question"], "as_of": row["as_of"],
                              "grades": grades, "evidence": row["evidence"]}
    if "direct" not in grades.values():
        return {**result, "fallback_reason": "Jev 未标出直接依据"}
    ordered: list[dict[str, object]] = order_passages(row["evidence"], grades)
    kept: list[dict[str, object]] = filter_passages(row["evidence"], grades)
    required: set[object] = {identifier for passage in kept
                             for identifier in cast(list[str], passage.get("依据条款ID", []))}
    # 先用完整索引确定每条依据有哪些切片，避免把一个残片当成整条依据。
    linked: dict[tuple[object, object], dict[str, object]] = {
        (passage["条款"], passage.get("片段偏移", 0)): passage
        for passage in [*corpus, *ordered] if passage.get("条款") in required
    }
    if required - {identifier for identifier, _ in linked}:
        return {**result, "fallback_reason": "关联条款无法补齐"}
    present: set[tuple[object, object]] = {(passage.get("条款"), passage.get("片段偏移", 0)) for passage in kept}
    restored: list[dict[str, object]] = [passage for key, passage in linked.items() if key not in present]
    evidence: list[dict[str, object]] = [
        {**passage, "编号": position} for position, passage in enumerate([*kept, *restored], 1)
    ]
    return {**result, "evidence": evidence,
            "restored_clauses": list(dict.fromkeys(cast(str, passage["条款"]) for passage in restored))}


def score_traditional_passages(row: BaselineAnswer, url: str,
                               corpus: list[dict[str, object]]) -> FilteredAnswer:
    start: float = perf_counter()
    try:
        grades: dict[str, str | None] = passage_grades(row, url)
    except (URLError, TimeoutError, HTTPException, ValueError, KeyError, TypeError) as error:
        failure: str = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
        logging.warning("Jev 段落判定失败，使用原始候选（%s）", failure)
        return {"question": row["question"], "as_of": row["as_of"], "grades": {}, "evidence": row["evidence"],
                "fallback_reason": f"Jev 调用失败（{failure}）", "jev_seconds": perf_counter() - start}
    return {**protected_evidence(row, grades, corpus), "jev_seconds": perf_counter() - start}


def save_progress(output: Path, record: dict[str, object]) -> None:
    for attempt in range(5):
        try:
            _write(output, record)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.2 * (attempt + 1))


def evaluate(source: Path, output: Path, url: str) -> None:
    if _settings()["DECISIONRAG_JEV_PROVIDER"] != "openrouter":
        raise ValueError("此对照采用 OpenRouter Jev")
    baseline: Baseline = json.loads(source.read_text(encoding="utf-8"))
    previous: dict[str, FilteredAnswer] = {}
    if output.exists():
        checkpoint = json.loads(output.read_text(encoding="utf-8"))
        if (checkpoint["baseline"] != source.name or checkpoint["answer_model"] != baseline["answer_model"]
                or checkpoint.get("evidence_mode") != TRADITIONAL_EVIDENCE_MODE):
            raise ValueError("已有输出属于另一组评测输入")
        previous = checkpoint["results"]
    results: dict[str, FilteredAnswer] = dict(previous)
    record: dict[str, object] = {
        "baseline": source.name, "answer_model": baseline["answer_model"],
        "jev_model": OPENROUTER_JEV_MODEL, "grades": GRADES, "results": results,
        "evidence_mode": TRADITIONAL_EVIDENCE_MODE,
    }
    keys: list[str] = [key for key in baseline["results"] if key not in results]
    corpus: list[dict[str, object]] = build_passages(Path(__file__).resolve().parents[1])
    with ThreadPoolExecutor(max_workers=4) as pool:
        scored = pool.map(lambda key: score_traditional_passages(baseline["results"][key], url, corpus), keys)
        for key, row in zip(keys, scored, strict=True):
            results[key] = row
            save_progress(output, record)
            print(f"{key} 保留 {len(row['evidence'])}/{len(baseline['results'][key]['evidence'])}", flush=True)
    for key, row in results.items():
        if "answer" in row:
            continue
        answer: Answer = (
            _retry(lambda: answer_at_url(row["question"], row["as_of"], row["evidence"], baseline["answer_model"], url))
            if row["evidence"] else {"answer": "当前检索结果缺少可支持答复的政策依据。", "citations": []}
        )
        row["answer"] = answer["answer"]
        row["citations"] = answer["citations"]
        save_progress(output, record)
        print(f"{key} 答复已保存", flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="运行传统 RAG 加 Jev 段落评分对照")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ollama-url", required=True)
    args: argparse.Namespace = parser.parse_args()
    evaluate(args.baseline, args.output, args.ollama_url)


if __name__ == "__main__":
    main()
