from __future__ import annotations

import json
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from decisionrag.jev import POLICY_PROMPT, Judgment, select_options
from decisionrag.rules import active
from decisionrag.types import Candidate, Rule


class FactAttribute(TypedDict):
    id: str
    fact_description: NotRequired[str]
    fact_triggers: NotRequired[list[str]]


class JudgmentConfig(TypedDict):
    item_attributes: dict[str, list[str]]


def request_kind_judgment() -> Judgment:
    return {
        "key": "request_kind",
        "prompt": "判断本轮需要核对个人资格或金额、解答通用政策，还是记录补答事实。按用户实际问的内容判断。问句中描述的贷款状态、业务时间间隔或办理情形可以用来限定所问政策。"
                  "如果明确只问办理地点、柜面或审核时限，即使用户提到自己要办理某项业务，也按政策咨询处理。"
                  "已经核定商品房租房提取额度，且只问同一个月已提一次后能否再提，属于提取频次政策咨询。"
                  "询问指定政策文件何时公布、发布或施行属于政策咨询。"
                  "询问计算贷款比例时采用的抵押物价值属于政策咨询，即使暂缺房型或价格。",
        "options": {
            "personal": "个人办理：用户想申请提取或贷款、问本人是否符合条件或实际能办多少，或问具体某个人能不能替自己办理。包括已经离职、已经退休、正在偿还商贷后打算提取等具体情况。用户问如何开始申请且没有明确指定材料、时限标准或渠道时，也属于个人办理。",
            "policy": "政策咨询：用户问一般办理条件、材料、时限、额度标准、渠道、情形之间的政策区别，或问某个业务情形如何处理。题面已经假定符合资格并要求按给定数据计算政策额度上限时，属于政策咨询。无需认定用户本人是否最终符合全部条件。",
            "fact_reply": "仅补充或更正个人事实，例如回答是或否、说日期或金额，没有提出新的政策问题。",
        },
    }


def load_judgment_config(root: Path) -> JudgmentConfig:
    return cast(JudgmentConfig, json.loads((root / "curation/问答判断.json").read_text(encoding="utf-8")))


def load_fact_attributes(root: Path) -> dict[str, FactAttribute]:
    attributes: list[FactAttribute] = cast(
        list[FactAttribute], json.loads((root / "knowledge/attributes.json").read_text(encoding="utf-8"))
    )
    return {attribute["id"]: attribute for attribute in attributes}


def policy_judgment(candidate: Candidate, rules: list[Rule], day: str) -> Judgment | None:
    item_id: str = candidate["item_id"]
    by_id: dict[str, Rule] = {rule["id"]: rule for rule in rules if item_id in rule["item_ids"]}
    rule_ids: list[str] = candidate.get("rule_ids", list(by_id))
    options: dict[str, str] = {}
    for rule_id in rule_ids:
        rule: Rule = by_id[rule_id]
        if not active(rule, day) or rule["type"] == "抵押物价值求值":
            continue
        start: str = rule.get("effective_from", "未标注")
        end: str = rule.get("effective_until") or "未标注"
        answer_scope: str = rule.get("answer_scope", "")
        scope: str = f"答复范围：{answer_scope} " if answer_scope else ""
        options[rule_id] = f"{scope}{rule['type']}。{rule['result']} 生效日期 {start}，失效日期 {end}。"
    return {"key": "policy", "prompt": POLICY_PROMPT, "options": options} if options else None


def select_policy_rules(intent: str | None, policy: Judgment | None, rules: list[Rule],
                        context: dict[str, str], url: str, model: str) -> tuple[str, ...]:
    if intent is None or policy is None:
        return ()
    roles: dict[str, str] = {rule["id"]: rule["material_role"] for rule in rules
                             if rule["id"] in policy["options"] and "material_role" in rule}
    primary_role: str | None = roles.get(intent)
    if primary_role is None:
        return (intent,)
    other_role: str = "supplement" if primary_role == "base" else "base"
    complement: dict[str, str] = {key: option for key, option in policy["options"].items()
                                  if roles.get(key) == other_role}
    if not complement:
        return (intent,)

    scope: Judgment = {
        "key": "material_scope",
        "prompt": "根据用户实际问的内容，判断需要回答哪部分材料。仅提及办理阶段并不等于只问该阶段新增的材料。",
        "options": {
            "full": "完整清单：问某种还贷提取需要哪些材料，既未限定只问基础材料也未限定只问增补；应覆盖适用的基础和增补材料。",
            "base": "仅基础材料：明确只问基础、常规、首次一般业务证明，或只问基础材料中某一项。",
            "supplement": "仅增补材料：明确问额外、另需、补交或结清后新增的材料，或只问某项增补凭证。单独询问办理贷款提前结清本身的材料，也属于具体事件材料。",
        },
    }
    extra: Judgment = {
        "key": "complement",
        "prompt": "从这一组中选择实际适用于用户描述情形的材料规则，只看适用情况。"
                  "首次提取须有首次情形。提前部分偿还与全部结清是不同事件。"
                  "用户没有描述该组规则所需的办理阶段或还款事件时选择 unclear。",
        "options": complement,
    }
    chosen: dict[str, str | None] = select_options([scope, extra], context, url, model)
    material_scope: str = chosen["material_scope"] or primary_role
    by_role: dict[str, str | None] = {primary_role: intent, other_role: chosen["complement"]}
    requested: tuple[str, ...] = ("base", "supplement") if material_scope == "full" else (material_scope,)
    return tuple(rule_id for role in requested if (rule_id := by_role.get(role)) is not None)
