from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade, api_key, blind_grade
from scripts.evaluate_traditional_jev import save_progress


class Trial(TypedDict):
    case: Case
    answers: dict[str, Answer]
    evidence: dict[str, list[dict[str, object]]]
    grades: dict[str, Grade]


def review(path: Path, output: Path, key: str) -> None:
    row: Trial = json.loads(path.read_bytes())
    grades: set[str] = {score["grade"] for score in row["grades"].values()}
    if len(grades) == 1 and "review" not in grades:
        return
    grouped: dict[str, Answer] = {}
    representatives: dict[str, str] = {}
    for route, answer in row["answers"].items():
        representative: str = next((name for name, prior in grouped.items() if prior["answer"] == answer["answer"]), route)
        grouped[representative] = answer
        representatives[route] = representative
    sources: list[dict[str, object]] = []
    seen: set[tuple[object, object]] = set()
    # 按共同候选顺序提供原文，并补上保护筛选从索引取回的显式依赖。
    for passage in [*row["evidence"]["baseline"], *row["evidence"].get("protected", [])]:
        identity: tuple[object, object] = (passage.get("条款"), passage.get("片段偏移"))
        if identity not in seen:
            sources.append({k: v for k, v in passage.items() if k not in {"编号", "候选编号"}})
            seen.add(identity)
    case: Case = {**row["case"], "source": sources}
    adjudicated: dict[str, Grade] = blind_grade("source-review-" + path.stem, case, grouped, key)
    result: dict[str, Grade] = {route: adjudicated[name] for route, name in representatives.items()}
    save_progress(output, {"blind": row["grades"], "source_review": result,
                           "source_ids": [p.get("条款") for p in sources]})
    print(path.stem, {route: item["grade"] for route, item in result.items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--credential", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    key: str = api_key(args.credential)
    paths: list[Path] = sorted(path for path in args.source.glob("*.json")
                               if path.name != "manifest.json" and not (args.output / path.name).exists())
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda path: review(path, args.output / path.name, key), paths))


if __name__ == "__main__":
    main()
