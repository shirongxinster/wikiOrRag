from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade, Reply, api_key, blind_grade, generate
from scripts.evaluate_traditional_jev import FilteredAnswer, save_progress


class Trial(TypedDict):
    case: Case
    answers: dict[str, Answer]
    evidence: dict[str, list[dict[str, object]]]
    jev: FilteredAnswer


HINTS: dict[str, str] = {
    "direct": "可能直接回答问题中的一项，使用前核对正文的适用范围和条件。",
    "support": "可能补充适用条件、例外或材料，和其他条款一起核对。",
    "discard": "可能只涉及相近情形。引用前核对对象、日期、业务和例外。",
}


def annotate_evidence(evidence: list[dict[str, object]],
                      grades: dict[str, str | None]) -> list[dict[str, object]]:
    if "direct" not in grades.values():
        return evidence
    annotated: list[dict[str, object]] = []
    for position, passage in enumerate(evidence, 1):
        hint: str | None = HINTS.get(grades[f"段落{position}"] or "")
        annotated.append({**passage, "相关性提示（需核对原文）": hint} if hint else passage)
    return annotated


def check(path: Path, output: Path, key: str) -> None:
    trial: Trial = json.loads(path.read_bytes())
    baseline: list[dict[str, object]] = trial["evidence"]["baseline"]
    hints: list[dict[str, object]] = annotate_evidence(baseline, trial["jev"]["grades"])
    baseline_answer: Answer = trial["answers"]["baseline"]
    annotated_answer: Answer = baseline_answer
    reply: Reply | None = None
    if hints != baseline:
        annotated_answer, reply = generate(trial["case"], hints, key)
    case: Case = {**trial["case"], "source": [
        {name: value for name, value in passage.items() if name != "编号"} for passage in baseline
    ]}
    answers: dict[str, Answer] = {"baseline": baseline_answer, "annotated": annotated_answer}
    grades: dict[str, Grade] = blind_grade("hints-" + path.stem, case, answers, key)
    if baseline_answer["answer"] == annotated_answer["answer"]:
        grades = {route: grades["baseline"] for route in answers}
    save_progress(output, {"case": case, "answers": answers, "grades": grades,
                           "evidence": hints, "generation": reply})
    print(path.stem, {route: result["grade"] for route, result in grades.items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--credential", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    key: str = api_key(args.credential)
    paths: list[Path] = sorted(path for path in args.source.glob("case*.json")
                               if not (args.output / path.name).exists())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda path: check(path, args.output / path.name, key), paths))


if __name__ == "__main__":
    main()
