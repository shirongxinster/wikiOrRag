from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from typing import TypedDict

from decisionrag.jev import JEV_MODEL, Judgment, select_options
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade
from scripts.evaluate_traditional_jev import save_progress


class RecordedTrial(TypedDict):
    case: Case
    answers: dict[str, Answer]
    evidence: dict[str, list[dict[str, object]]]
    grades: dict[str, Grade]


PROMPT: str = (
    "核对用户问题、日期和原始政策片段，判断是否应采用备选答复。"
    "只有备选答复纠正了初稿的关键结论、适用条件或必答事项，"
    "且备选的实质结论都有适用原文支持，才选择 replace。"
    "证据范围存在冲突时，检查两份回答是否恰当写明适用条件或保留不确定性。"
    "改写、正确但不影响结论的额外信息、两份都有重要问题、两份都正确、无法确认时选择 keep。"
)


def check(source: Path, candidate: str, output: Path, url: str) -> None:
    row: RecordedTrial = json.loads(source.read_bytes())
    case: Case = row["case"]
    baseline: str = row["answers"]["baseline"]["answer"]
    alternative: str = row["answers"][candidate]["answer"]
    choice: str | None = None
    seconds: float = 0.0
    if baseline != alternative:
        passages: list[dict[str, object]] = row["evidence"]["baseline"]
        context: dict[str, str] = {
            "用户问题": case["question"], "政策参考日": case["as_of"],
            "原始政策片段": json.dumps(passages, ensure_ascii=False),
            "初稿": baseline, "备选答复": alternative,
        }
        judgment: Judgment = {"key": "adopt", "prompt": PROMPT, "options": {
            "keep": "保留初稿。初稿足够正确，或无法证实备选给出了实质更准确且有依据的答复。",
            "replace": "采用备选。其纠正了初稿中的实质错误或漏项，关键结论和限定均有原文支持。",
        }}
        started: float = monotonic()
        choice = select_options([judgment], context, url, JEV_MODEL)["adopt"]
        seconds = monotonic() - started
    selected: str = candidate if choice == "replace" else "baseline"
    save_progress(output, {"choice": choice, "selected": selected, "seconds": seconds,
                           "grade": row["grades"][selected], "baseline": row["grades"]["baseline"]})


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", choices=["protected", "reranked"], required=True)
    parser.add_argument("--url", required=True)
    args: argparse.Namespace = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = sorted(path for path in args.source.glob("*.json")
                               if path.name != "manifest.json" and not (args.output / path.name).exists())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda path: check(path, args.candidate, args.output / path.name, args.url), paths))


if __name__ == "__main__":
    main()
