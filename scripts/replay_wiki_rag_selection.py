from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
from typing import TypedDict, cast

from decisionrag.jev import JEV_MODEL, Judgment, select_options
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_wiki_rag_fusion import passage_key
from scripts.evaluate_wiki_roles import Passage
from scripts.rerun_retrieval_comparison import _retry


class Replay(TypedDict):
    case: Case
    evidence: dict[str, list[Passage]]
    answers: dict[str, Answer]
    grades: dict[str, Grade]


class Selection(TypedDict):
    choice: str | None
    route: str
    grade: Grade


class Result(TypedDict):
    source: str
    selections: dict[str, Selection]
    seconds: float


def replay(path: Path, url: str) -> Result:
    row: Replay = cast(Replay, json.loads(path.read_bytes()))
    case: Case = row["case"]
    routes: tuple[str, str] = ("traditional", "wiki")
    evidence: dict[str, list[Passage]] = {
        route: list({passage_key(passage): passage for passage in row["evidence"][route]}.values())
        for route in routes
    }
    context: dict[str, str] = {
        "用户问题": case["question"],
        "政策参考日": case["as_of"],
        "答复甲及其引用": json.dumps(row["answers"]["traditional"], ensure_ascii=False),
        "答复乙及其引用": json.dumps(row["answers"]["wiki"], ensure_ascii=False),
        "甲路线证据": json.dumps(evidence["traditional"], ensure_ascii=False),
        "乙路线证据": json.dumps(evidence["wiki"], ensure_ascii=False),
    }
    labels: dict[str, str] = {"traditional": "甲", "wiki": "乙"}
    judgments: list[Judgment] = [
        {
            "key": primary,
            "prompt": f"以答复{labels[primary]}为主答，{labels[alternative]}为备选。"
                      "核对明确所问内容和适用原文。只有备选纠正主答的实质错误或漏项，"
                      "且备选没有关键错误、遗漏或无据结论，才选择替换。核对业务、对象、办理分支、版本和日期。"
                      "拿不准、都正确、都不完整或者仅措辞不同，均保留主答。",
            "options": {"keep": "保留主答原文。", "replace": "整份采用备选原文。"},
        }
        for primary, alternative in (routes, routes[::-1])
    ]
    started: float = monotonic()
    choices: dict[str, str | None] = _retry(lambda: select_options(judgments, context, url, JEV_MODEL))
    seconds: float = monotonic() - started
    selections: dict[str, Selection] = {}
    for primary, alternative in (routes, routes[::-1]):
        choice: str | None = choices[primary]
        selected: str = alternative if choice == "replace" else primary
        selections[primary] = {"choice": choice, "route": selected, "grade": row["grades"][selected]}
    return {"source": path.as_posix(), "selections": selections, "seconds": seconds}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="在冻结回答上对照两种 Jev 换答主路")
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--url", required=True)
    args: argparse.Namespace = parser.parse_args()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs: dict[Future[Result], Path] = {pool.submit(replay, path, args.url): path for path in args.sources}
        for job in as_completed(jobs):
            source: Path = jobs[job]
            name: str = f"{source.parent.name}-{source.name}"
            try:
                result: Result = job.result()
                save_progress(output / name, result)
                print(name, result["selections"], flush=True)
            except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
                errors[name] = str(error)
                print(name, f"{type(error).__name__}: {error}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 道题的换答评测未完成")


if __name__ == "__main__":
    main()
