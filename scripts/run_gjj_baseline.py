from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.dialogue import Dialogue, continue_dialogue, open_dialogue
from decisionrag.jev import JEV_MODEL
from decisionrag.vectors import OLLAMA_URL


class Question(TypedDict):
    id: str
    row: int | None
    question: str
    item: str | None
    kind: str
    patterns: list[str]
    evidence: str | None
    expected: str


class Conversation(TypedDict):
    id: str
    row: int
    question: str
    item: str
    replies: list[str]
    facts: dict[str, object]
    status: str | None
    pattern: str | None
    expected: str


class Cases(TypedDict):
    as_of: str
    workbook: str
    sheet: str
    single: list[Question]
    dialogues: list[Conversation]


def evaluate_question(root: Path, case: Question, day: str) -> dict[str, object]:
    state: Dialogue = open_dialogue(root, case["question"], {"as_of": day}, OLLAMA_URL, JEV_MODEL)
    decision = state["decision"]
    expected_item: str | None = case["item"]
    citations: str = "\n".join(str(source["text"]) for source in decision["evidence"])
    evidence: str | None = case["evidence"]
    missing: list[str] = [pattern for pattern in case["patterns"] if not re.search(pattern, state["reply"])]
    response_type_ok: bool = (
        case["kind"] != "资格追问" or decision["status"] == "需补充信息" and state["pending"] is not None
    )
    evidence_ok: bool | None = bool(re.search(evidence, citations)) if evidence else None
    item_ok: bool = decision["item_id"] == expected_item
    return {
        **case, "actual": state, "recall": expected_item in decision["candidate_ids"] if expected_item else None,
        "item_ok": item_ok, "missing_response_patterns": missing, "evidence_ok": evidence_ok,
        "response_type_ok": response_type_ok, "pass": item_ok and not missing and response_type_ok and evidence_ok is not False,
    }


def evaluate_conversation(root: Path, case: Conversation, day: str) -> dict[str, object]:
    state: Dialogue = open_dialogue(root, case["question"], {"as_of": day}, OLLAMA_URL, JEV_MODEL)
    states: list[Dialogue] = [state]
    for reply in case["replies"]:
        state = continue_dialogue(root, state, reply, OLLAMA_URL, JEV_MODEL)
        states.append(state)
    actual_facts: dict[str, object] = state["decision"]["facts"]
    facts_ok: bool = all(actual_facts.get(key) == value for key, value in case["facts"].items())
    item_ok: bool = states[0]["decision"]["item_id"] == case["item"] == state["decision"]["item_id"]
    status_ok: bool = case["status"] is None or state["decision"]["status"] == case["status"]
    response_ok: bool = case["pattern"] is None or bool(re.search(case["pattern"], state["reply"]))
    return {**case, "states": states, "facts_ok": facts_ok, "item_ok": item_ok,
            "status_ok": status_ok, "response_ok": response_ok,
            "pass": facts_ok and item_ok and status_ok and response_ok}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="复跑首轮公积金盲测")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args()
    root: Path = Path(__file__).resolve().parents[1]
    case_path: Path = args.cases if args.cases is not None else root / "evaluation/公积金首轮题集.json"
    cases: Cases = cast(Cases, json.loads(case_path.read_text(encoding="utf-8")))
    single: list[dict[str, object]] = [evaluate_question(root, case, cases["as_of"]) for case in cases["single"]]
    dialogues: list[dict[str, object]] = [
        evaluate_conversation(root, case, cases["as_of"]) for case in cases["dialogues"]
    ]
    args.output.write_text(
        json.dumps({"as_of": cases["as_of"], "model": JEV_MODEL, "single": single, "dialogues": dialogues},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"首轮 {sum(case['pass'] is True for case in single)}/{len(single)}，"
          f"多轮 {sum(case['pass'] is True for case in dialogues)}/{len(dialogues)} 通过自动检查")


if __name__ == "__main__":
    main()
