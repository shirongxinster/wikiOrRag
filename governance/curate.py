from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypeAlias, TypedDict, cast
from urllib.parse import quote

if TYPE_CHECKING:
    from governance.build import Clause, Document


Expression: TypeAlias = dict[str, "str | int | bool | Expression | list[Expression]"]


class Selector(TypedDict):
    document_prefix: str
    starts_with: str
    contains: NotRequired[str]


class Item(TypedDict):
    id: str
    name: str
    category: str
    aliases: list[str]
    description: str
    intent_description: NotRequired[str]
    search_aliases: NotRequired[list[str]]
    search_sources: NotRequired[list[str]]
    region: str
    related_item_ids: list[str]
    coverage: str
    rule_ids: NotRequired[list[str]]
    evidence_ids: NotRequired[list[str]]
    routing_evidence_ids: NotRequired[list[str]]


class Attribute(TypedDict):
    id: str
    name: str
    type: str
    unit: str | None
    meaning: str
    missing_value: str
    minimum: NotRequired[int]
    fact_description: NotRequired[str]
    fact_triggers: NotRequired[list[str]]


class Rule(TypedDict):
    id: str
    item_ids: list[str]
    type: str
    result: str
    answer_scope: NotRequired[str]
    common_policy: NotRequired[Literal["extraction", "housing-extraction", "purchase-repayment", "spouse-housing-extraction"]]
    material_role: NotRequired[Literal["base", "supplement"]]
    review_status: str
    condition: NotRequired[Expression]
    formula: NotRequired[Expression]
    depends_on: NotRequired[list[str]]
    exception_to: NotRequired[list[str]]
    effective_from: NotRequired[str]
    effective_until: NotRequired[str | None]
    retrieval_note_for: NotRequired[list[str]]


class Relation(TypedDict):
    type: str
    subject: str
    object: str


class RuleDraft(Rule):
    evidence: list[Selector]


class RelationDraft(Relation):
    evidence: list[Selector]


class PublishedRule(Rule):
    evidence_ids: list[str]


class PublishedRelation(Relation):
    evidence_ids: list[str]


class Curation(TypedDict):
    items: list[Item]
    attributes: list[Attribute]
    rules: list[RuleDraft]
    relations: list[RelationDraft]
    wiki_evidence: NotRequired[dict[str, list[Selector]]]
    wiki_source_only: NotRequired[dict[str, str]]


def resolve(selectors: list[Selector], clauses: list[Clause]) -> list[str]:
    identifiers: list[str] = []
    for selector in selectors:
        matches: list[str] = [
            c["id"] for c in clauses
            if c["document_id"].startswith(selector["document_prefix"])
            and c["text"].startswith(selector["starts_with"])
            and selector.get("contains", "") in c["text"]
        ]
        if len(matches) != 1:
            raise ValueError(f"依据定位应唯一，实得 {len(matches)} 项。{selector}")
        identifiers.extend(matches)
    if not identifiers:
        raise ValueError("缺少原文依据")
    return list(dict.fromkeys(identifiers))


def attributes_in(expression: Expression) -> set[str]:
    result: set[str] = {value for key, value in expression.items()
                        if key in {"attribute", "start", "end"} and isinstance(value, str)}
    for value in expression.values():
        if isinstance(value, dict):
            result |= attributes_in(value)
        elif isinstance(value, list):
            for child in value:
                result |= attributes_in(child)
    return result


def resolve_rules(curation: Curation, clauses: list[Clause]) -> list[PublishedRule]:
    item_ids: set[str] = {i["id"] for i in curation["items"]}
    attr_ids: set[str] = {a["id"] for a in curation["attributes"]}
    rule_ids: set[str] = {r["id"] for r in curation["rules"]}
    if (len(item_ids), len(attr_ids), len(rule_ids)) != (len(curation["items"]), len(curation["attributes"]), len(curation["rules"])):
        raise ValueError("治理数据含重复 ID")
    rules: list[PublishedRule] = []
    for original in curation["rules"]:
        evidence: list[str] = resolve(original["evidence"], clauses)
        fields: dict[str, object] = {key: value for key, value in original.items() if key != "evidence"}
        rule: PublishedRule = cast(PublishedRule, {**fields, "evidence_ids": evidence})
        if not set(rule.get("retrieval_note_for", [])) <= set(evidence):
            raise ValueError(f"检索说明必须关联本规则的原文依据。{rule['id']}")
        linked_rules: set[str] = set(rule.get("depends_on", []) + rule.get("exception_to", []))
        used_attrs: set[str] = attributes_in(rule.get("condition", {})) | attributes_in(rule.get("formula", {}))
        if not set(rule["item_ids"]) <= item_ids or not linked_rules <= rule_ids or not used_attrs <= attr_ids:
            raise ValueError(f"规则引用不存在的事项、规则或属性。{rule['id']}")
        rules.append(rule)
    return rules


def wiki_page(item: Item, items: list[Item], rules: list[PublishedRule], clauses: dict[str, Clause],
              docs: dict[str, Document], attributes: list[Attribute], relations: list[PublishedRelation],
              direct_evidence: list[str]) -> str:
    lines: list[str] = [
        f"# {item['name']}", "", item["description"], "",
        f"- 所属分类为{item['category']}", f"- 适用范围为{item['region']}",
        f"- 常见问法包括{'、'.join([*item['aliases'], *item.get('search_aliases', [])])}", f"- {item['coverage']}", "",
    ]
    related: list[Item] = [other for other in items if other["id"] in item["related_item_ids"]]
    if related:
        lines.extend(["## 关联事项", ""] + [f"- [{other['name']}]({other['id']}.md)" for other in related] + [""])
    used_attrs: set[str] = set()
    lines.extend(["## 业务规则", ""])
    active: list[PublishedRule] = [rule for rule in rules if item["id"] in rule["item_ids"]]
    for rule in active:
        lines.extend([f"### {rule['type']} · {rule['id']}", "", rule["result"], "", f"- {rule['review_status']}"])
        if rule.get("effective_from"):
            lines.append(f"- 自 {rule['effective_from']} 生效")
        if rule.get("effective_until"):
            lines.append(f"- 有效期至 {rule['effective_until']}")
        if rule.get("depends_on"):
            lines.append(f"- 前提规则 · {'、'.join(rule['depends_on'])}")
        if rule.get("exception_to"):
            lines.append(f"- 例外影响 · {'、'.join(rule['exception_to'])}")
        lines.append("- 原文依据 · " + "、".join(f"[{i}](#{i})" for i in rule["evidence_ids"]))
        expressions: list[tuple[str, Expression]] = [("条件", rule.get("condition", {})), ("公式", rule.get("formula", {}))]
        for label, expression in expressions:
            if expression:
                used_attrs |= attributes_in(expression)
                lines.extend(["", label, "", "~~~json", json.dumps(expression, ensure_ascii=False, indent=2), "~~~"])
        lines.append("")
    if used_attrs:
        lines.extend(["## 所需属性", ""])
        lines.extend(f"- {a['id']} · {a['name']} · {a['type']} {a['unit'] or ''}。{a['meaning']}"
                     for a in attributes if a["id"] in used_attrs)
        lines.extend(["", "属性缺失时保留未知，按规则涉及的属性补问。", ""])
    active_ids: set[str] = {rule["id"] for rule in active}
    relevant: list[PublishedRelation] = [
        r for r in relations if r["type"] != "属于"
        and (r["subject"] == item["id"] or r["object"] == item["id"] or r["subject"] in active_ids)
    ]
    if relevant:
        lines.extend(["## 政策关系", ""])
        lines.extend(f"- {r['type']} · {r['subject']} → {r['object']}。"
                     + "、".join(f"[{i}](#{i})" for i in r["evidence_ids"]) for r in relevant)
        lines.append("")
    lines.extend(["## 政策原文", ""])
    references: list[str] = list(dict.fromkeys(
        [i for rule in active for i in rule["evidence_ids"]]
        + [i for relation in relevant for i in relation["evidence_ids"]]
        + direct_evidence
    ))
    for identifier in references:
        clause: Clause = clauses[identifier]
        doc: Document = docs[clause["document_id"]]
        lines.extend([f'<a id="{identifier}"></a>', f"### {doc['title']} · {clause['heading']}", "",
                      f"首段字符偏移 {clause['spans'][0]['start']} · {identifier} · [归档 HTML](../../{quote(clause['source'])})", ""])
        if doc["source_url"]:
            lines.extend([f"[来源网页]({doc['source_url']})", ""])
        lines.extend(f"适用说明：{rule['result']}" for rule in active if identifier in rule.get("retrieval_note_for", []))
        lines.extend([*(f"> {part}" for part in clause["text"].splitlines()), ""])
    return "\n".join(lines)


def curate(project: Path, docs: list[Document], clauses: list[Clause]) -> dict[str, object]:
    source: Path = project / "curation/公积金.json"
    curation: Curation = cast(Curation, json.loads(source.read_text(encoding="utf-8")))
    for item in curation["items"]:
        description: str = item.get("intent_description", item["description"])
        if not description.strip() or len(description) > 64 or len(description.splitlines()) != 1:
            raise ValueError(f"事项 {item['id']} 的意图说明须为不超过 64 字符的一行")
    rules: list[PublishedRule] = resolve_rules(curation, clauses)
    extraction_ids: set[str] = {item["id"] for item in curation["items"] if item["category"] == "提取"}
    common_scopes: dict[str, set[str]] = {
        "extraction": extraction_ids, "housing-extraction": {"purchase", "construction"},
        "purchase-repayment": {"purchase", "repayment"},
        "spouse-housing-extraction": {"purchase", "repayment", "construction", "elevator"},
    }
    for rule in rules:
        if "common_policy" in rule and (
            common_scopes.get(rule["common_policy"]) != set(rule["item_ids"])
            or rule["review_status"] != "原文核对"
            or {"condition", "formula", "depends_on", "exception_to"}.intersection(rule)
        ):
            raise ValueError(f"共享提取规则须与登记的事项范围一致并能直接按原文答复：{rule['id']}")
    items: list[Item] = [
        {**item, "rule_ids": [r["id"] for r in rules if item["id"] in r["item_ids"]],
         "evidence_ids": list(dict.fromkeys(i for r in rules if item["id"] in r["item_ids"] for i in r["evidence_ids"]))}
        for item in curation["items"]
    ]
    item_ids: set[str] = {i["id"] for i in items}
    if any(not item["rule_ids"] or not set(item["related_item_ids"]) <= item_ids for item in items):
        raise ValueError("事项缺少规则或关联事项不存在")
    relations: list[PublishedRelation] = [
        {"type": r["type"], "subject": r["subject"], "object": r["object"], "evidence_ids": resolve(r["evidence"], clauses)}
        for r in curation["relations"]
    ]
    rules_by_id: dict[str, PublishedRule] = {rule["id"]: rule for rule in rules}
    for relation in relations:
        if relation["type"] != "适用边界":
            continue
        subject: str = relation["subject"]
        target: str = relation["object"]
        if subject == target or subject not in rules_by_id or target not in rules_by_id:
            raise ValueError(f"适用边界须连接两条不同的规则：{subject} → {target}")
        linked: set[str] = set(relation["evidence_ids"])
        if any(not linked.intersection(rules_by_id[key]["evidence_ids"]) for key in (subject, target)):
            raise ValueError(f"适用边界须引用两端各自的原文依据：{subject} → {target}")
    relations += [
        {"type": "属于", "subject": item["id"], "object": item["category"], "evidence_ids": item["evidence_ids"]}
        for item in items
    ]
    clauses_by_id: dict[str, Clause] = {c["id"]: c for c in clauses}
    docs_by_id: dict[str, Document] = {d["id"]: d for d in docs}
    wiki_selectors: dict[str, list[Selector]] = curation.get("wiki_evidence", {})
    unknown_items: set[str] = wiki_selectors.keys() - item_ids
    if unknown_items:
        raise ValueError(f"Wiki 原文对应的事项不存在：{'、'.join(sorted(unknown_items))}")
    wiki_evidence: dict[str, list[str]] = {
        item_id: resolve(selectors, clauses) for item_id, selectors in wiki_selectors.items()
    }
    items = [
        {**item, "routing_evidence_ids": list(dict.fromkeys([
            *item["evidence_ids"], *wiki_evidence.get(item["id"], []),
        ]))}
        for item in items
    ]
    pages: dict[str, object] = {
        f"wiki/{item['id']}.md": wiki_page(
            item, items, rules, clauses_by_id, docs_by_id, curation["attributes"], relations,
            wiki_evidence.get(item["id"], []),
        )
        for item in items
    }
    toc: list[str] = ["# 长春住房公积金政策知识库", "", "重点治理覆盖离职提取和装修提取。其他事项提供政策证据及原文核对状态。", ""]
    for category in dict.fromkeys(item["category"] for item in items):
        toc.extend([f"## {category}", ""])
        toc.extend(f"- [{item['name']}]({item['id']}.md) · {item['coverage']}" for item in items if item["category"] == category)
        toc.append("")
    toc.append("[查看质量报告](../quality.md)")
    references: set[str] = {i for rule in rules for i in rule["evidence_ids"]} | {i for r in relations for i in r["evidence_ids"]}
    references.update(identifier for identifiers in wiki_evidence.values() for identifier in identifiers)
    counts: Counter[str] = Counter(c["document_id"] for c in clauses if c["id"] in references)
    unlinked: list[str] = [c["id"] for c in clauses if c["id"] not in references]
    source_only: dict[str, str] = curation.get("wiki_source_only", {})
    invalid_source_only: list[str] = [
        identifier for identifier, reason in source_only.items() if identifier not in unlinked or not reason.strip()
    ]
    if invalid_source_only:
        raise ValueError(f"来源层保留记录须为未引用条款并注明理由：{'、'.join(invalid_source_only)}")
    pending: list[str] = [identifier for identifier in unlinked if identifier not in source_only]
    quality: list[str] = ["# 治理质量报告", "",
                         f"共归档 {len(docs)} 个 HTML，提取 {len(clauses)} 个条款或结构块，归集 {len(items)} 个事项和 {len(rules)} 条规则，定义 {len(curation['attributes'])} 个属性。",
                         f"{len(references)} 个结构块被规则、政策关系或事项 Wiki 引用，{len(source_only)} 个保留于来源层，{len(pending)} 个待确定归属。", "",
                         "| 文档 | 结构块 | 已引用 | 生效日期 |", "| --- | ---: | ---: | --- |"]
    for doc in docs:
        total: int = sum(c["document_id"] == doc["id"] for c in clauses)
        quality.append(f"| {doc['title']} | {total} | {counts[doc['id']]} | {doc['effective_at'] or '待核查'} |")
    quality.extend(["", "## 待核查及口径差异", ""])
    quality.extend(f"- [{rule['id']}](wiki/{rule['item_ids'][0]}.md) · {rule['review_status']}。{rule['result']}"
                   for rule in rules if rule["review_status"] != "原文核对")
    quality.extend(["", "## 来源与结构恢复说明", "",
                    "- 第一批随档未提供文章级来源 URL，未知字段保留为空。第二批保留随档 URL 和元数据。补充归档保留官方链接，摘要标题及元数据标注来源性质。",
                    "- 所有事项均经本会话按原文归集。构建可重复解析和校验引用，新增政策的语义归集需补充治理记录。",
                    "- 字符偏移使用归档 HTML 解码后的 Unicode 字符位置，去除可能存在的 UTF-8 BOM。原始 HTML 按字节归档。",
                    "- 表格保留单元格及 rowspan、colspan、首行与跨行上下文。HTML 附件链接可定位，附件正文及图像文字待补充。", ""])
    for doc in docs:
        quality.extend(f"- {doc['title']} · {w}" for w in doc["warnings"])
    return {**pages, "wiki/index.md": "\n".join(toc) + "\n", "quality.md": "\n".join(quality) + "\n",
            "items.json": items, "attributes.json": curation["attributes"], "rules.json": rules,
            "relations.json": relations, "coverage.json": {
                "unlinked_clause_ids": unlinked,
                "pending_clause_ids": pending,
                "wiki_direct_evidence_ids": wiki_evidence,
                "wiki_source_only": source_only,
                "by_document": dict(counts),
            }}
