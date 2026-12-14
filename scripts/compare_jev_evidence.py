from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import TypedDict

from decisionrag.vectors import OLLAMA_URL
from scripts.evaluate_final_answers import Answer, answer_at_url
from scripts.evaluate_traditional_jev import (
    BaselineAnswer, FilteredAnswer, filter_passages, order_passages, save_progress, score_traditional_passages,
)
from scripts.evaluate_traditional_rag import build_passages


class Comparison(TypedDict):
    jev: FilteredAnswer
    variants: dict[str, list[dict[str, object]]]


class Measurement(TypedDict):
    passages: int
    evidence_chars: int
    answer_seconds: float
    jev_seconds: float
    total_seconds: float


class Trial(TypedDict):
    answer: Answer
    measurement: Measurement


def measure(evidence: list[dict[str, object]], answer_seconds: float, jev_seconds: float) -> Measurement:
    return {"passages": len(evidence), "evidence_chars": sum(len(str(passage["text"])) for passage in evidence),
            "answer_seconds": answer_seconds, "jev_seconds": jev_seconds,
            "total_seconds": answer_seconds + jev_seconds}


def compare_evidence(row: BaselineAnswer, corpus: list[dict[str, object]], url: str) -> Comparison:
    selected: FilteredAnswer = score_traditional_passages(row, url, corpus)
    original: list[dict[str, object]] = row["evidence"]
    ranked: list[dict[str, object]] = order_passages(original, selected["grades"]) if selected["grades"] else original
    # 只调整证据顺序，引用编号按送入模型的新顺序排列。
    reordered: list[dict[str, object]] = [
        {key: value for key, value in passage.items() if key != "候选编号"} for passage in ranked
    ]
    variants: dict[str, list[dict[str, object]]] = {"baseline": original, "protected": selected["evidence"]}
    # 接口失败时只有原始候选与回退结果，避免把回退误记成一次成功重排。
    if selected["grades"]:
        variants["reranked"] = reordered
        variants["filtered"] = filter_passages(original, selected["grades"])
    return {"jev": selected, "variants": variants}


def run_trial(row: BaselineAnswer, evidence: list[dict[str, object]], model: str,
              jev_seconds: float) -> Trial:
    started: float = perf_counter()
    answer: Answer = (answer_at_url(row["question"], row["as_of"], evidence, model, OLLAMA_URL)
                      if evidence else {"answer": "当前检索结果缺少可支持答复的政策依据。", "citations": []})
    return {"answer": answer, "measurement": measure(evidence, perf_counter() - started, jev_seconds)}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="用同一批 RAG 候选对照 Jev 排序与保护筛选")
    parser.add_argument("input", type=Path, help="包含 results 字段的传统 RAG 结果")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="本地作答模型")
    args: argparse.Namespace = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data: dict[str, dict[str, BaselineAnswer]] = json.loads(args.input.read_bytes())
    corpus: list[dict[str, object]] = build_passages(Path(__file__).resolve().parents[1])
    results: dict[str, object] = {}
    measurements: dict[str, list[Measurement]] = {}
    for identifier, row in data["results"].items():
        comparison: Comparison = compare_evidence(row, corpus, OLLAMA_URL)
        trials: dict[str, Trial] = {
            name: run_trial(row, evidence, args.model,
                            0.0 if name == "baseline" else comparison["jev"]["jev_seconds"])
            for name, evidence in comparison["variants"].items()
        }
        for name, trial in trials.items():
            measurements.setdefault(name, []).append(trial["measurement"])
        results[identifier] = {**comparison, "answers": {name: trial["answer"] for name, trial in trials.items()},
                               "measurements": {name: trial["measurement"] for name, trial in trials.items()}}
        averages: dict[str, dict[str, int | float]] = {
            name: {
                "questions": len(items),
                "passages": mean(item["passages"] for item in items),
                "evidence_chars": mean(item["evidence_chars"] for item in items),
                "answer_seconds": mean(item["answer_seconds"] for item in items),
                "jev_seconds": mean(item["jev_seconds"] for item in items),
                "total_seconds": mean(item["total_seconds"] for item in items),
            }
            for name, items in measurements.items()
        }
        save_progress(args.output, {"model": args.model, "results": results, "averages": averages})


if __name__ == "__main__":
    main()
