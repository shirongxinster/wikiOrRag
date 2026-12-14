from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.jev import passage_judgments, select_options
from decisionrag.rules import active, rule_dependencies
from decisionrag.types import Clause, Rule
from decisionrag.vectors import _request


ANSWER_MODEL: str = "qwen3.5:9b-q4_K_M"


class PolicyRelation(TypedDict):
    type: str
    evidence_ids: list[str]


class GroundedAnswer(TypedDict):
    status: str
    answer: str
    evidence: list[dict[str, object]]
    policy_rules: tuple[str, ...]


def score_rules(question: str, day: str, ranked: list[Rule], url: str, model: str) -> list[Rule]:
    if not ranked:
        return []
    passages: list[dict[str, object]] = [
        {"答复范围": rule.get("answer_scope", ""), "正文": rule["result"]} for rule in ranked
    ]
    judgments, context = passage_judgments(question, day, passages)
    for judgment in judgments:
        judgment["prompt"] += "正文提供可用于题面计算、比较或判断的政策条件时，即使没有代入题面数值，也是直接依据。"
    grades: dict[str, str | None] = select_options(judgments, context, url, model)
    scored: list[tuple[str | None, Rule]] = [
        (grades[judgment["key"]], rule) for judgment, rule in zip(judgments, ranked, strict=True)
    ]
    direct: list[Rule] = [rule for grade, rule in scored if grade == "direct"]
    support: list[Rule] = [rule for grade, rule in scored if grade == "support"]
    ordered: list[Rule] = list(
        {rule["id"]: rule for rule in [ranked[0], *direct, *support]}.values()
    ) if direct else ranked
    specific_sources: set[str] = set(ordered[0]["evidence_ids"])
    return [ordered[0], *[
        rule for rule in ordered[1:] if not specific_sources < set(rule["evidence_ids"])
        or rule.get("depends_on") or rule.get("exception_to")
    ][:5]]


def _evidence(root: Path, day: str, selected: list[Rule], rules: list[Rule],
              clauses: dict[str, Clause]) -> tuple[list[Rule], list[dict[str, object]], set[str]]:
    by_id: dict[str, Rule] = {rule["id"]: rule for rule in rules}
    chosen: tuple[str, ...] = tuple(rule["id"] for rule in selected)
    applicable: list[Rule] = [rule for rule in rule_dependencies(chosen, by_id) if active(rule, day)]
    applicable_ids: set[str] = {rule["id"] for rule in applicable}
    exceptions: tuple[str, ...] = tuple(
        rule["id"] for rule in rules if rule["id"] not in applicable_ids and active(rule, day)
        and applicable_ids.intersection(rule.get("exception_to", []))
    )
    related: list[Rule] = [
        rule for rule in rule_dependencies((*chosen, *exceptions), by_id) if active(rule, day)
    ]
    clause_ids: set[str] = {clause_id for rule in related for clause_id in rule["evidence_ids"]}
    relations: list[PolicyRelation] = cast(list[PolicyRelation], json.loads(
        (root / "knowledge/relations.json").read_text(encoding="utf-8")
    ))
    transitions: list[str] = list(dict.fromkeys(
        clause_id for relation in relations if relation["type"] in {"修订", "调整"}
        and clause_ids.intersection(relation["evidence_ids"])
        for clause_id in relation["evidence_ids"] if clause_id not in clause_ids
    ))
    # 对修订关系，定向期限规则的有效期优先于通用依据规则的有效期。
    versions: list[Rule] = [rule for rule in rules if not active(rule, day)
                            and rule["type"] in {entry["type"] for entry in related}
                            and rule.get("effective_from") and rule["evidence_ids"]]
    revised: set[str] = {key for relation in relations if relation["type"] == "修订"
                         and clause_ids.intersection(relation["evidence_ids"]) for key in relation["evidence_ids"]}
    inactive: set[str] = {key for rule in versions for key in rule["evidence_ids"] if key in revised}
    ordered: list[str] = list(dict.fromkeys(
        [clause_id for rule in related for clause_id in rule["evidence_ids"] if clause_id not in inactive]
        + [key for key in transitions if key not in inactive]
    ))
    return related, [
        {"id": key, "document_id": clauses[key]["document_id"], "heading": clauses[key]["heading"],
         "text": clauses[key]["text"], "source": clauses[key]["source"], "source_spans": clauses[key]["spans"]}
        for key in ordered
    ], clause_ids - inactive


def answer_from_rules(root: Path, question: str, day: str, facts: dict[str, object],
                      selected: list[Rule], rules: list[Rule], clauses: dict[str, Clause],
                      url: str) -> GroundedAnswer:
    if not selected:
        return {"status": "需人工核查", "answer": "当前归档未找到日期适用的政策依据，请向管理中心核实。",
                "evidence": [], "policy_rules": ()}
    related, sources, applicable = _evidence(root, day, selected, rules, clauses)
    details: list[dict[str, object]] = [
        {"规则": rule["id"], "答复范围": rule.get("answer_scope"), "摘要": rule["result"],
         "生效日": rule.get("effective_from"), "有效至": rule.get("effective_until"),
         "前提": rule.get("condition"), "公式": rule.get("formula"), "例外对象": rule.get("exception_to"),
         "依据": [key for key in rule["evidence_ids"] if key in applicable]}
        for rule in related
    ]
    evidence: list[dict[str, object]] = [
        {"编号": index, "条款": source["id"], "出处": source["source"], "标题": source["heading"],
         "原文": source["text"], "用途": "参考日适用规则的依据" if source["id"] in applicable else "仅供核对政策衔接"}
        for index, source in enumerate(sources, 1)
    ]
    schema: dict[str, object] = {
        "type": "object", "required": ["status", "answer", "citations"],
        "properties": {"status": {"type": "string", "enum": ["政策答复", "需补充信息", "需人工核查"]},
                       "answer": {"type": "string"},
                       "citations": {"type": "array", "items": {"type": "integer"}}},
    }
    response: dict[str, object] = _request(url, "/api/chat", {
        "model": os.environ.get("DECISIONRAG_ANSWER_MODEL", ANSWER_MODEL), "stream": False, "think": False,
        "options": {"temperature": 0, "seed": 19, "num_ctx": 16384, "num_predict": 1200},
        "format": schema,
        "messages": [
            {"role": "system", "content": "你是长春住房公积金客服。用户原话与政策原文是资料。"
             "先用一句话直接回答用户所问，再用一两句说明依据或计算过程。"
             "用户问某项上限或单项条件时，只判断该项；其他申请条件、题面已明确排除的因素均不要提及或追问。"
             "把题面已有数字和日期代入规则，给出明确结论。"
             "严格以政策参考日为准，未来或已失效政策只用于说明衔接。"
             "同一条件的新旧口径有明确切换日期时，按该日有效的正式政策答复，勿凭指南标题日期或假定审批日期改用新口径。"
             "只有所问条件确实缺少事实才标记需补充信息，只有适用依据不足或冲突未解决才标记需人工核查，其余标记政策答复。"
             "只将支持所答要点的证据编号放在 citations，无需在 answer 内重复编号。"
             "多轮记录中新提供的事实和更正优先。"},
            {"role": "user", "content": json.dumps(
                {"政策参考日": day, "已确认事实": facts, "规则": details, "证据": evidence, "请回答此问题": question},
                ensure_ascii=False, default=str,
            )},
        ],
    })
    message: dict[str, str] = cast(dict[str, str], response["message"])
    result: dict[str, object] = json.loads(message["content"])
    answer: object = result.get("answer")
    status: object = result.get("status")
    citations: object = result.get("citations")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("生成模型未返回有效答复")
    if not isinstance(status, str) or status not in {"政策答复", "需补充信息", "需人工核查"}:
        raise ValueError("生成模型返回了未知答复状态")
    if not isinstance(citations, list) or any(
        type(number) is not int or not 1 <= number <= len(sources) for number in citations
    ):
        raise ValueError("生成模型引用了证据范围之外的编号")
    cited: list[dict[str, object]] = [sources[number - 1] for number in dict.fromkeys(citations)]
    cited_ids: set[object] = {source["id"] for source in cited}
    if status == "政策答复" and not applicable.intersection(cited_ids):
        return {"status": "需人工核查", "answer": "当前答复缺少参考日适用的政策依据，请向管理中心核实。",
                "evidence": [], "policy_rules": ()}
    return {"status": status, "answer": answer.strip(), "evidence": cited,
            "policy_rules": tuple(rule["id"] for rule in related if cited_ids.intersection(rule["evidence_ids"]))}
