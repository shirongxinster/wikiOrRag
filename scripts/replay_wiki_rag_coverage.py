from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypedDict, cast

from scripts.evaluate_final_answers import Answer, answer_request, parse_answer
from scripts.evaluate_jev_accuracy import Grade, MODEL, api_key, request_model
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_wiki5 import read
from scripts.evaluate_wiki_rag_fusion import ReplayCase
from scripts.evaluate_wiki_roles import Passage, grade_answers
from scripts.rerun_retrieval_comparison import _retry

COVERAGE_PROMPT: str = (
    "先识别问题明确要求的各个输出项。对每一项，找到适用的主规则和必要的例外、条件或政策版本。"
    "同一个分支中，核对基础要求仍有哪些、例外明确减少了哪些；单独出现的增补条款只补充基础清单。"
    "用户比较几种方式时分别计算，某种方式的上限或材料要求只作用于该方式。"
    "答案逐项覆盖明确所问内容，发出前检查是否漏项，以及是否把不同政策、日期、对象或办理分支混在一起。"
)


class Replay(TypedDict):
    case: ReplayCase
    evidence: dict[str, list[Passage]]
    answers: dict[str, Answer]
    grades: dict[str, Grade]


def answer_with_coverage(case: ReplayCase, evidence: list[Passage], key: str) -> Answer:
    request: dict[str, object] = answer_request(case["question"], case["as_of"], evidence, MODEL)
    messages: list[dict[str, str]] = cast(list[dict[str, str]], request["messages"])
    messages[0]["content"] += "\n" + COVERAGE_PROMPT + "\n只输出符合此 JSON Schema 的 JSON 对象：" + json.dumps(
        request["format"], ensure_ascii=False
    )
    for attempt in range(3):
        try:
            return parse_answer(request_model(messages, key, 10000)["content"], len(evidence))
        except (ValueError, KeyError, TypeError):
            if attempt == 2:
                raise
    raise RuntimeError("作答重试结束")


def replay(source: Path, output: Path, key: str) -> None:
    row: Replay = cast(Replay, read(source))
    case: ReplayCase = row["case"]
    added: Answer = _retry(lambda: answer_with_coverage(case, row["evidence"]["fusion"], key))
    answers: dict[str, Answer] = {"fusion": row["answers"]["fusion"], "checked": added}
    try:
        grades: dict[str, Grade] = grade_answers(source.stem, case, answers, key)
    except (ValueError, KeyError, TypeError, OSError) as error:
        grades = {name: {"grade": "review", "reason": f"自动评分暂不可用：{error}"} for name in answers}
    save_progress(output, {"case": case, "source": source.name, "prompt": COVERAGE_PROMPT,
                           "answers": answers, "grades": grades})
    print(source.stem, {name: grade["grade"] for name, grade in grades.items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="在冻结的融合证据上复跑作答完整性核对")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--credential", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    key: str = api_key(args.credential)
    inputs: list[Path] = [path for path in sorted(args.source.glob("*.json")) if path.stem != "manifest"
                          and not (output / path.name).exists()]
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs: dict[Future[None], str] = {pool.submit(replay, path, output / path.name, key): path.stem for path in inputs}
        for job in as_completed(jobs):
            try:
                job.result()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                errors[jobs[job]] = str(error)
                print(jobs[job], error, flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 道题未完成完整性复跑")


if __name__ == "__main__":
    main()
