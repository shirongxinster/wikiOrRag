from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TypedDict, cast
from urllib.request import Request, urlopen

from decisionrag.types import Candidate


OPENROUTER_JEV_MODEL: str = "typesafe/jev-1.13"
JEV_MODEL: str = OPENROUTER_JEV_MODEL
OPENROUTER_DECISIONS_URL: str = "https://openrouter.ai/api/alpha/decisions"
_ENV_FILE: Path = Path(__file__).resolve().parents[1] / ".env"
_PROVIDER_KEY: str = "DECISIONRAG_JEV_PROVIDER"
_API_KEY: str = "OPENROUTER_API_KEY"


ITEM_PROMPT: str = (
    "优先判断申请提取资金的用途。房屋类型和材料是办理条件；问题指明偿还贷款本息提取时，按还贷业务选择，即使问题也提到购买某类住房。"
    "问现金结清后提取或该流程的冲还贷协议，属于偿还贷款提取。问借款人因工作调动断缴、补缴和连续缴存认定，属于个人住房贷款的申请资格。"
    "根据用户问题与选项说明，选择用户当前希望办理或咨询的唯一事项。"
    "若意图不明确、涉及多个事项且无法确定主事项，或没有适用的候选，选择 unclear。"
    " 判断的是用户在咨询哪类业务。咨询某业务的办理条件、时限、额度或材料时，可选择该业务。"
)
POLICY_PROMPT: str = (
    "在当前业务事项的规则中，选择正文能直接回答用户所问政策的一条。"
    "核对动作、对象、触发条件和所问要点。含义相近但情形不同的规则不适用，优先选择正文直接写明所问细节的规则。"
    "问常规材料时优先选常规清单，只有问题涉及联网核验或免交时才选免交规则。"
    "题目明确指定文件时，优先选择答复范围覆盖该文件及所问细节的规则。"
    "优先选择适用申请日期的内容。如果政策口径存在差异，优先选择明确交代差异的规则。"
    "仅提供补答事实或规则无法回答时选 unclear。"
)


class Judgment(TypedDict):
    key: str
    prompt: str
    options: dict[str, str]


class ChoiceQuestion(TypedDict):
    type: str
    instructions: str
    criteria: dict[str, str]


PASSAGE_CRITERIA: dict[str, str] = {
    "direct": "2分：正文直接支持问题至少一个所问要点，适用情形、日期和文件口径匹配。",
    "support": "1分：提供回答所需的前提、适用边界或辅助依据，包括能为其他候选确认文件身份、适用对象、时点或例外的证据。",
    "discard": "0分：与所问无关、仅同主题但无答题依据，或属于题面排除的业务、文件、日期或办理分支。",
}


def passage_judgments(question: str, day: str, passages: list[dict[str, object]]) -> tuple[list[Judgment], dict[str, str]]:
    context: dict[str, str] = {"用户问题": question, "政策参考日": day}
    judgments: list[Judgment] = []
    for position, passage in enumerate(passages, 1):
        key: str = f"段落{position}"
        context[key] = json.dumps(passage, ensure_ascii=False)
        judgments.append({
            "key": key,
            "prompt": f"结合其他候选评估{key}对回答用户问题的用途。"
                      "题目要求比较文件时，纳入能支持各自口径的条款。"
                      "多项问题的段落可以只覆盖其中一项。"
                      "若该段能为另一候选补足回答所需的文件身份、适用条件或例外，即使单独无法回答，也判为辅助依据。"
                      "根据正文和文档元数据确认依据及其适用范围，区分本文文号与正文引用的其他文件文号，不能用常识补足。",
            "options": PASSAGE_CRITERIA,
        })
    return judgments, context


def _settings() -> dict[str, str]:
    try:
        lines: list[str] = _ENV_FILE.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    settings: dict[str, str] = {}
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip() == _API_KEY:
            settings[key.strip()] = value.strip().strip('"').strip("'")
    return {_PROVIDER_KEY: "openrouter", _API_KEY: os.environ.get(_API_KEY, settings.get(_API_KEY, ""))}


def _unclear(judgment: Judgment) -> str:
    if judgment["prompt"] == ITEM_PROMPT:
        return "事项不明确或超出候选"
    if judgment["key"] == "policy":
        return "当前事项没有正文能回答所问政策的适用规则，或本轮只补充事实"
    return "未知：本轮未明确陈述、对象不符、只是问句或假设，或无适用选项"


def openrouter_decisions(context: dict[str, str], questions: dict[str, object],
                         api_key: str) -> dict[str, object]:
    if not api_key:
        raise RuntimeError("请在项目根目录 .env 中填写 OPENROUTER_API_KEY")
    payload: dict[str, object] = {"model": OPENROUTER_JEV_MODEL, "state": context, "questions": questions}
    request: Request = Request(
        OPENROUTER_DECISIONS_URL, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return cast(dict[str, object], json.load(response))


def _openrouter_choices(judgments: list[Judgment], context: dict[str, str], api_key: str) -> dict[str, str | None]:
    choices, _ = openrouter_choices_with_usage(judgments, context, api_key)
    return choices


def openrouter_choices_with_usage(judgments: list[Judgment], context: dict[str, str],
                                  api_key: str) -> tuple[dict[str, str | None], dict[str, object]]:
    questions: dict[str, ChoiceQuestion] = {}
    label_sets: dict[str, dict[str, str]] = {}
    for judgment in judgments:
        key: str = judgment["key"]
        labels: dict[str, str] = {f"c{index:02}": choice for index, choice in enumerate(judgment["options"])}
        criteria: dict[str, str] = {label: judgment["options"][choice] for label, choice in labels.items()}
        criteria["unclear"] = _unclear(judgment)
        questions[key] = {"type": "choice", "instructions": judgment["prompt"], "criteria": criteria}
        label_sets[key] = labels
    result: dict[str, object] = openrouter_decisions(context, dict(questions), api_key)
    answers: dict[str, dict[str, object]] = cast(dict[str, dict[str, object]], result["answers"])
    choices: dict[str, str | None] = {}
    for key, labels in label_sets.items():
        answer: dict[str, object] = answers[key]
        choice: object = answer.get("choice")
        if answer.get("type") != "choice" or not isinstance(choice, str) or (choice != "unclear" and choice not in labels):
            raise ValueError(f"OpenRouter Jev 判断 {key} 未返回有效选项")
        choices[key] = labels.get(choice)
    return choices, cast(dict[str, object], result.get("usage") or {})


def select_options(judgments: list[Judgment], context: dict[str, str], url: str, model: str) -> dict[str, str | None]:
    if not judgments:
        return {}
    keys: list[str] = [judgment["key"] for judgment in judgments]
    if len(keys) != len(set(keys)) or any(not judgment["options"] for judgment in judgments):
        raise ValueError("Jev 判断编号必须唯一，且每项至少需要一个选项")
    if model != OPENROUTER_JEV_MODEL:
        raise ValueError(f"Jev 模型必须为 {OPENROUTER_JEV_MODEL}")
    return _openrouter_choices(judgments, context, _settings()[_API_KEY])


def select_option(prompt: str, context: dict[str, str], options: dict[str, str], url: str, model: str) -> str | None:
    if not options:
        return None
    judgment: Judgment = {"key": "selection", "prompt": prompt, "options": options}
    return select_options([judgment], context, url, model)["selection"]


def _item_label(candidate: Candidate) -> str:
    name: str = candidate["name"]
    description: str = candidate.get("intent_description", "")
    return f"{name}｜{description}" if description else name


def select_item(question: str, candidates: list[Candidate], url: str, model: str) -> str | None:
    options: dict[str, str] = {candidate["item_id"]: _item_label(candidate) for candidate in candidates}
    return select_option(ITEM_PROMPT, {"用户问题": question}, options, url, model)
