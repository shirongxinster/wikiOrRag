from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
from typing import TypedDict, cast

from decisionrag.jev import JEV_MODEL, Judgment, select_options
from decisionrag.material_checklist import ChecklistAnswer, checked_material_answer
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade, Reply, api_key, request_model
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_wiki_rag_fusion import passage_key
from scripts.evaluate_wiki_roles import Passage, grade_answers
from scripts.rerun_retrieval_comparison import _retry


class Replay(TypedDict):
    case: Case
    evidence: dict[str, list[Passage]]
    answers: dict[str, Answer]
    grades: dict[str, Grade]


class Candidate(TypedDict):
    text: str
    cites: list[int]


class Point(TypedDict):
    label: str
    candidates: dict[str, Candidate]
    preferred: str


class Plan(TypedDict):
    points: list[Point]


ROUTES: tuple[str, str] = ("wiki", "traditional")
INSUFFICIENT: str = "insufficient"
PROMPT: str = (
    "你为住房公积金答复逐项核对证据。先按用户实际所问列出必答点，保持问题顺序。"
    "只问一个事实时只设一个问点。相关条件与对应结论放在同一项，避免把日期、额度、条件串入其他分支。"
    "每项先检查甲、乙的完整原答。若其中一份有适用于本项且完整的连续原句，给出该原句和支撑它的证据编号。"
    "保留限定条件，不从相矛盾的原答截取看似正确的半句。"
    "两份对本项均不完整，且材料可直接填补时，才拟写一条补答并引用支撑结论的证据。"
    "核对政策版本、办理分支、适用对象、时点、文件字段。没有原文证明续期或替代政策时保留不确定性。"
    "引用只能来自提供的统一证据编号，可以跨路线选证。不可将原答本身当政策证据。"
    "输出 JSON 对象，唯一顶层键 points，数组的每项有 label、candidates、preferred。"
    "label 是独立可读的简短问点。candidates 是对象，允许键 wiki、traditional、patch，"
    "前两键的 text 必须是对应原答的完整连续原文，patch 的 text 是仅回答本点的补答。"
    "每个候选是 {text: 字符串, cites: 非空整数编号数组}。不可用的候选直接省略。"
    "preferred 是最有依据的候选键，均无依据则填 insufficient。"
)


def evidence_union(evidence: dict[str, list[Passage]]) -> list[Passage]:
    unique: dict[str, Passage] = {}
    for route in ROUTES:
        for passage in evidence[route]:
            unique.setdefault(passage_key(passage), passage)
    return [{**passage, "编号": index} for index, passage in enumerate(unique.values(), 1)]


def validate_plan(raw: Plan, answers: dict[str, Answer], count: int) -> tuple[Plan, list[str]]:
    if not raw["points"] or len(raw["points"]) > 16:
        raise ValueError("逐项方案未提供有效问点")
    points: list[Point] = []
    rejected: list[str] = []
    for point in raw["points"]:
        label: str = point["label"].strip()
        if not label:
            raise ValueError("逐项方案包含空问点")
        allowed: dict[str, Candidate] = {}
        for route, candidate in point["candidates"].items():
            text: str = candidate["text"]
            cites: list[int] = candidate["cites"]
            if not text.strip() or not cites or any(type(number) is not int or number < 1 or number > count
                                                     for number in cites):
                rejected.append(f"{label} / {route}：候选为空或引用编号无效")
            elif route in ROUTES and text not in answers[route]["answer"]:
                rejected.append(f"{label} / {route}：原答中没有该连续原文")
            elif route in (*ROUTES, "patch"):
                allowed[route] = candidate
            else:
                rejected.append(f"{label} / {route}：候选来自未知路线")
        preferred: str = point["preferred"] if point["preferred"] in allowed else INSUFFICIENT
        points.append({"label": label, "candidates": allowed, "preferred": preferred})
    return {"points": points}, rejected


def verify_points(case: Case, plan: Plan, evidence: list[Passage], url: str) -> dict[str, str | None]:
    used: set[int] = {number for point in plan["points"] for candidate in point["candidates"].values()
                      for number in candidate["cites"]}
    context: dict[str, str] = {
        "问题": case["question"],
        "日期": case["as_of"],
        "候选所引证据": json.dumps([evidence[number - 1] for number in sorted(used)], ensure_ascii=False),
    }
    judgments: list[Judgment] = []
    for index, point in enumerate(plan["points"], 1):
        if not point["candidates"]:
            continue
        identifier: str = str(index)
        context[f"问点{identifier}"] = json.dumps(
            {"问点": point["label"], "候选": point["candidates"]}, ensure_ascii=False)
        options: dict[str, str] = {
            route: f"候选 {route} 完整答复这一问点，所引条文明示适用或足以推导其结论，条件和数字均准确。"
            for route in point["candidates"]
        }
        options[INSUFFICIENT] = "所有候选均缺少决定结论的适用证据、存在实质错误，或未回答这个问点。"
        judgments.append({
            "key": identifier,
            "prompt": f"只核对问点{identifier}的候选及其各自引用。结合完整问题核对业务、对象、条款版本、"
                      "日期、条件和数字。有正式原文支持的不确定性可以是完整回答。"
                      "均成立时优先保留原答摘录。确实没有可用依据时选证据不足。",
            "options": options,
        })
    return _retry(lambda: select_options(judgments, context, url, JEV_MODEL))


def render(plan: Plan, choices: dict[str, str | None]) -> Answer:
    parts: list[str] = []
    numbers: set[int] = set()
    for index, point in enumerate(plan["points"], 1):
        selected: str | None = choices.get(str(index))
        candidate: Candidate | None = point["candidates"].get(selected) if selected else None
        text: str = "现有证据不足以确认。" if candidate is None else candidate["text"].strip()
        if candidate is not None:
            numbers.update(candidate["cites"])
        parts.append(f"{point['label']}：{text}")
    return {"answer": "\n\n".join(parts), "citations": sorted(numbers)}


def evaluate(path: Path, repeat: int, credential: str, url: str) -> dict[str, object]:
    row: Replay = cast(Replay, json.loads(path.read_bytes()))
    case: Case = row["case"]
    evidence: list[Passage] = evidence_union(row["evidence"])
    rounds: object = case.get("rounds")
    current: str = cast(str, rounds[-1]) if isinstance(rounds, list) and rounds else case["question"]
    checklist: ChecklistAnswer | None = checked_material_answer(current, case["as_of"], evidence)
    reply: Reply | None = None
    plan: Plan = {"points": []}
    rejected: list[str] = []
    proposed: dict[str, str | None] = {}
    checked: dict[str, str | None] = {}
    jev_seconds: float = 0.0
    if checklist is not None:
        direct: Answer = {"answer": checklist["answer"], "citations": checklist["citations"]}
        answers: dict[str, Answer] = {**row["answers"], "points": direct, "points_jev": direct}
    else:
        context: dict[str, object] = {
            "问题": case["question"], "日期": case["as_of"],
            "甲原答（wiki）": row["answers"]["wiki"]["answer"],
            "乙原答（traditional）": row["answers"]["traditional"]["answer"], "证据": evidence,
        }
        reply = request_model([{"role": "system", "content": PROMPT},
                               {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
                              credential, 9000)
        plan, rejected = validate_plan(cast(Plan, json.loads(reply["content"])), row["answers"], len(evidence))
        proposed = {str(index): point["preferred"] for index, point in enumerate(plan["points"], 1)}
        started: float = monotonic()
        checked = verify_points(case, plan, evidence, url)
        jev_seconds = monotonic() - started
        answers = {**row["answers"], "points": render(plan, proposed), "points_jev": render(plan, checked)}
    representatives: dict[str, str] = {}
    for route, answer in answers.items():
        representatives.setdefault(answer["answer"], route)
    subset: dict[str, Answer] = {route: answers[route] for route in representatives.values()}
    grades: dict[str, Grade] = grade_answers(f"{path.stem}-{repeat}", case, subset, credential)
    return {
        "source": path.as_posix(), "repeat": repeat, "case": case,
        "evidence": {**row["evidence"], "points": evidence, "points_jev": evidence}, "answers": answers,
        "original_grades": row["grades"],
        "grades": {route: grades[representatives[answer["answer"]]] for route, answer in answers.items()},
        "checklist": checklist is not None, "plan": plan, "rejected": rejected,
        "proposed": proposed, "checked": checked, "planner_call": reply, "jev_seconds": jev_seconds,
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="在冻结候选上盲评逐项保留与补证")
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--credential", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=int)
    args: argparse.Namespace = parser.parse_args()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    key: str = api_key(args.credential)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs: dict[Future[dict[str, object]], str] = {}
        for source in args.sources:
            name: str = f"{source.parent.name}-{source.stem}-{args.repeat}.json"
            if not (output / name).exists():
                jobs[pool.submit(evaluate, source, args.repeat, key, args.url)] = name
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                result: dict[str, object] = job.result()
                save_progress(output / name, result)
                print(name, {route: grade["grade"] for route, grade in
                             cast(dict[str, Grade], result["grades"]).items()}, flush=True)
            except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
                errors[name] = str(error)
                print(name, f"{type(error).__name__}: {error}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 条逐项融合评测未完成")


if __name__ == "__main__":
    main()
