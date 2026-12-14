from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.jev import JEV_MODEL, Judgment, select_options
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade, Reply, api_key, generate_with_limit
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_wiki5 import read
from scripts.evaluate_wiki_roles import LIMIT, Passage, grade_answers, numbered, supplement
from scripts.rerun_retrieval_comparison import _retry


class Replay(TypedDict):
    case: Case
    evidence: dict[str, list[Passage]]
    linked: list[Passage]
    answers: dict[str, Answer]


class Decision(TypedDict):
    choices: dict[str, str | None]
    evidence: list[Passage]


def gate(case: Case, wiki: list[Passage], linked: list[Passage], hybrid: list[Passage], url: str) -> Decision:
    original_texts: set[object] = {entry["text"] for entry in [*wiki, *linked]}
    raw: list[Passage] = [entry for entry in hybrid if entry["text"] not in original_texts]
    context: dict[str, str] = {
        "用户问题": case["question"], "政策参考日": case["as_of"],
        "已有事项依据": json.dumps(wiki, ensure_ascii=False),
    }
    judgments: list[Judgment] = []
    if linked:
        context["规则关系候选"] = json.dumps(linked, ensure_ascii=False)
        judgments.append({
            "key": "relation",
            "prompt": "判断规则关系候选能否为用户明确询问的事项补充必要的适用范围、例外或依据。"
                      "只问材料、办理流程或额度时，不能仅因题面提到提前还款，就加入提取间隔规则。",
            "options": {
                "add": "候选正文直接回答用户明确询问的一个要点，且补充了当前事项依据中缺少的结论、适用边界或对应原文。",
                "keep": "用户没有问该约束，或者现有事项依据已经覆盖相同要点与限定。",
            },
        })
    for index, passage in enumerate(raw, 1):
        key: str = f"raw_{index}"
        context[key] = json.dumps(passage, ensure_ascii=False)
        judgments.append({
            "key": key,
            "prompt": f"判断原文候选 {key} 是否填补已有事项依据对用户明确所问内容的缺口。"
                      "核对业务、对象、日期、文件和实际所问事项。只判断证据用途，不推断用户资格或政策是否续期。",
            "options": {
                "add": "当前事项依据缺少一个必要依据，而且该原文正文直接补上这一点。",
                "keep": "正文只与主题相关、适用范围不符、根据现有信息无法确认，或只是重复已有依据。",
            },
        })
    choices: dict[str, str | None] = _retry(lambda: select_options(judgments, context, url, JEV_MODEL))
    related: list[Passage] = linked if choices.get("relation") == "add" else []
    additions: list[Passage] = [entry for index, entry in enumerate(raw, 1) if choices[f"raw_{index}"] == "add"]
    if len(related) + len(additions) > 4:
        additions = additions[:max(0, 4 - len(related))]
    result: list[Passage] = supplement(wiki, [*related, *additions])
    if len(result) > LIMIT:
        raise ValueError("证据超出评测预算")
    return {"choices": choices, "evidence": result}


def replay(identifier: str, path: Path, url: str, key: str) -> dict[str, object]:
    row: Replay = cast(Replay, read(path))
    evidence: list[Passage] = numbered(row["evidence"]["wiki"])
    decision: Decision = gate(row["case"], evidence, row["linked"], row["evidence"]["wiki_hybrid"], url)
    guarded: Answer
    usage: Reply | None = None
    if decision["evidence"] == evidence:
        guarded = row["answers"]["wiki"]
    else:
        guarded, usage = _retry(lambda: generate_with_limit(row["case"], decision["evidence"], key, 10000))
    answers: dict[str, Answer] = {name: row["answers"][name] for name in
                                  ("wiki", "wiki_links", "wiki_hybrid", "traditional")}
    answers["guarded"] = guarded
    unique: dict[str, Answer] = {}
    labels: dict[str, str] = {}
    for name, answer in answers.items():
        route: str = labels.setdefault(answer["answer"], name)
        unique[route] = answers[route]
    grades: dict[str, Grade] = grade_answers(identifier, row["case"], unique, key)
    return {"case": row["case"], "decision": decision, "answers": answers, "guarded_call": usage,
            "grades": {name: grades[labels[answer["answer"]]] for name, answer in answers.items()}}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="配对复核 Jev 只为已知证据缺口补充依据")
    parser.add_argument("source", type=Path)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--credential", type=Path, required=True)
    parser.add_argument("--ollama-url", required=True)
    args: argparse.Namespace = parser.parse_args()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    key: str = api_key(args.credential)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs: dict[Future[dict[str, object]], str] = {
            pool.submit(replay, name, args.source / f"{name}.json", args.ollama_url, key): name
            for name in args.ids if not (output / f"{name}.json").exists()
        }
        for job in as_completed(jobs):
            name: str = jobs[job]
            try:
                result: dict[str, object] = job.result()
                save_progress(output / f"{name}.json", result)
                print(name, cast(Decision, result["decision"])["choices"], flush=True)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                errors[name] = f"{type(error).__name__}: {error}"
                print(name, errors[name], flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 道题未完成证据门控复核")


if __name__ == "__main__":
    main()
