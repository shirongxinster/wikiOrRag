from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, TypedDict, cast

# jieba 0.42.1 的正则字符串在 Python 3.12 导入时会触发转义警告。
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r"invalid escape sequence '\\[.s]'", category=SyntaxWarning)
    import jieba  # type: ignore[import-untyped]

from decisionrag.rules import assess_rule
from decisionrag.types import Candidate, Clause, DecisionResponse, Item, Rule
from decisionrag.vectors import VectorIndex, vector_scores


class ChineseTokenizer(Protocol):
    def lcut(self, sentence: str) -> list[str]: ...


class RoutingPassage(TypedDict):
    clause_id: str
    item_ids: list[str]
    text: str


_TOKENIZER: ChineseTokenizer = jieba
_STOP_WORDS: frozenset[str] = frozenset({
    "公积金", "住房", "住房公积金", "提取", "可以", "能否", "怎么", "怎么办",
})
_RRF_OFFSET: int = 60
_RULE_WEIGHT: float = 0.5


def _terms(text: str) -> list[str]:
    return list(dict.fromkeys(
        token for token in _TOKENIZER.lcut(text)
        if len(token) >= 2 and token.isalnum() and token not in _STOP_WORDS
    ))


def load_knowledge(root: Path) -> tuple[list[Item], list[Rule], dict[str, Clause]]:
    knowledge: Path = root / "knowledge"
    items: list[Item] = cast(list[Item], json.loads((knowledge / "items.json").read_text(encoding="utf-8")))
    rules: list[Rule] = cast(list[Rule], json.loads((knowledge / "rules.json").read_text(encoding="utf-8")))
    clauses_list: list[Clause] = cast(list[Clause], json.loads((knowledge / "clauses.json").read_text(encoding="utf-8")))
    return items, rules, {clause["id"]: clause for clause in clauses_list}


def routing_passages(text: str, items: list[Item], clauses: dict[str, Clause], limit: int) -> list[RoutingPassage]:
    terms: set[str] = set(_terms(text))
    owners: dict[str, list[str]] = {}
    for item in items:
        for identifier in item.get("routing_evidence_ids", item["evidence_ids"]):
            owners.setdefault(identifier, []).append(item["id"])

    hits: list[tuple[set[str], RoutingPassage]] = []
    frequencies: Counter[str] = Counter()
    for identifier, item_ids in sorted(owners.items()):
        clause: Clause = clauses[identifier]
        for start in range(0, len(clause["text"]), 480):
            excerpt: str = clause["text"][start:start + 520]
            matched: set[str] = terms.intersection(_terms(excerpt))
            frequencies.update(matched)
            if matched:
                hits.append((matched, {"clause_id": identifier, "item_ids": item_ids, "text": excerpt}))
            if start + 520 >= len(clause["text"]):
                break
    weights: dict[str, float] = {term: math.log1p(len(owners) / count) for term, count in frequencies.items()}
    return [passage for _, passage in sorted(
        hits, key=lambda hit: -math.fsum(weights[term] for term in sorted(hit[0])),
    )[:limit]]


def rank_policy_rules(text: str, rules: list[Rule], limit: int) -> list[Rule]:
    terms: set[str] = set(_terms(text))
    matches: list[tuple[set[str], Rule]] = [
        (terms.intersection(_terms(f"{rule.get('answer_scope', '')} {rule['result']}")), rule)
        for rule in rules
    ]
    frequencies: Counter[str] = Counter(term for matched, _ in matches for term in matched)
    ranked: list[tuple[set[str], Rule]] = sorted(
        ((matched, rule) for matched, rule in matches if len(matched) >= 2),
        key=lambda hit: -math.fsum(math.log1p(len(rules) / frequencies[term]) for term in sorted(hit[0])),
    )
    return [rule for _, rule in ranked[:limit]]


def lexical_matches(items: list[Item], text: str) -> dict[str, list[str]]:
    terms: list[str] = _terms(text)
    matches: dict[str, list[str]] = {}
    for item in items:
        searchable: list[str] = [
            item["name"], item["description"], *item["aliases"],
            *item.get("search_aliases", []),
        ]
        item_terms: set[str] = {term for value in searchable for term in _terms(value)}
        matched: list[str] = [term for term in terms if term in item_terms]
        if matched:
            matches[item["id"]] = matched
    return dict(sorted(matches.items(), key=lambda row: (-len(row[1]), row[0])))


def _rule_ranks(items: list[Item], rules: list[Rule], text: str) -> dict[str, int]:
    query_terms: set[str] = set(_terms(text))
    if len(query_terms) < 2:
        return {}

    item_ids: set[str] = {item["id"] for item in items}
    terms_by_item: dict[str, set[str]] = {item_id: set() for item_id in item_ids}
    rule_matches: list[tuple[set[str], set[str]]] = []
    for rule in rules:
        matched: set[str] = query_terms.intersection(_terms(rule["result"]))
        targets: set[str] = item_ids.intersection(rule["item_ids"])
        for item_id in targets:
            terms_by_item[item_id].update(matched)
        if len(matched) >= 2 and targets:
            rule_matches.append((targets, matched))

    frequency: Counter[str] = Counter(term for terms in terms_by_item.values() for term in terms)
    scores: dict[str, float] = {}
    # 每个事项只取最相关的一条规则，避免规则较多的事项累积得分。
    for targets, matched in rule_matches:
        score: float = math.fsum(math.log1p(len(items) / frequency[term]) for term in matched)
        for item_id in targets:
            scores[item_id] = max(scores.get(item_id, 0.0), score)
    ordered: list[str] = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))
    return {item_id: rank for rank, item_id in enumerate(ordered, 1)}


def _fuse_ranks(lexical: dict[str, int], vector: dict[str, int], rules: dict[str, int]) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranks, weight in ((vector, 1.0), (lexical, 1.0), (rules, _RULE_WEIGHT)):
        for item_id, rank in ranks.items():
            fused[item_id] = fused.get(item_id, 0.0) + weight / (_RRF_OFFSET + rank)
    return fused


def _response(text: str, attributes: dict[str, object], ranked: list[str], items: list[Item],
              rules: list[Rule], clauses: dict[str, Clause], matches: dict[str, list[str]]) -> DecisionResponse:
    items_by_id: dict[str, Item] = {item["id"]: item for item in items}
    candidates: list[Candidate] = []
    for item_id in ranked:
        item: Item = items_by_id[item_id]
        matched: list[str] = matches.get(item_id, [])
        item_rules: list[Rule] = [rule for rule in rules if item["id"] in rule["item_ids"]]
        assessments = [assess_rule(rule, attributes) for rule in item_rules]
        evidence_ids: list[str] = list(dict.fromkeys(identifier for rule in item_rules for identifier in rule["evidence_ids"]))
        if any(identifier not in clauses for identifier in evidence_ids):
            raise ValueError("候选事项包含无法定位的原文证据")
        evidence: list[dict[str, object]] = [
            {"id": identifier, "document_id": clauses[identifier]["document_id"],
             "heading": clauses[identifier]["heading"], "text": clauses[identifier]["text"],
             "source": clauses[identifier]["source"], "source_spans": clauses[identifier]["spans"]}
            for identifier in evidence_ids
        ]
        candidates.append({"item_id": item["id"], "name": item["name"], "score": len(matched),
                           "intent_description": item.get("intent_description", item["description"]),
                           "matched_terms": matched, "assessments": assessments, "rule_ids": item["rule_ids"],
                           "evidence_ids": evidence_ids, "evidence": evidence})
    missing: list[str] = list(dict.fromkeys(attribute for candidate in candidates
                                             for assessment in candidate["assessments"]
                                             for attribute in assessment["missing_attributes"]))
    return {"query": text, "candidates": candidates, "missing_attributes": missing}


def query(root: Path, text: str, attributes: dict[str, object], limit: int) -> DecisionResponse:
    items, rules, clauses = load_knowledge(root)
    matches: dict[str, list[str]] = lexical_matches(items, text)
    lexical_ranks: dict[str, int] = {item_id: rank for rank, item_id in enumerate(matches, 1)}
    rule_ranks: dict[str, int] = _rule_ranks(items, rules, text)
    fused: dict[str, float] = _fuse_ranks(lexical_ranks, {}, rule_ranks)
    ranked: list[str] = sorted(fused, key=lambda item_id: (-fused[item_id], item_id))
    result: DecisionResponse = _response(text, attributes, ranked[:limit], items, rules, clauses, matches)
    for candidate in result["candidates"]:
        candidate["rule_rank"] = rule_ranks.get(candidate["item_id"])
    return result


def load_selected(root: Path, item_id: str, facts: dict[str, object]) -> tuple[Candidate, list[Rule]]:
    items, rules, clauses = load_knowledge(root)
    return _response("", facts, [item_id], items, rules, clauses, {})["candidates"][0], rules


def query_hybrid(root: Path, text: str, attributes: dict[str, object], limit: int,
                 index: VectorIndex, url: str) -> DecisionResponse:
    items, rules, clauses = load_knowledge(root)
    if not text.strip():
        raise ValueError("请输入查询问题")
    with ThreadPoolExecutor(max_workers=2) as pool:
        vector_future = pool.submit(vector_scores, text, items, index, url)
        matches: dict[str, list[str]] = lexical_matches(items, text)
        rule_ranks: dict[str, int] = _rule_ranks(items, rules, text)
        similarities: dict[str, float] = vector_future.result()
    vector_order: list[str] = sorted(similarities, key=lambda item_id: (-similarities[item_id], item_id))
    lexical_ranks: dict[str, int] = {item_id: rank for rank, item_id in enumerate(matches, 1)}
    vector_ranks: dict[str, int] = {item_id: rank for rank, item_id in enumerate(vector_order, 1)}
    fused: dict[str, float] = _fuse_ranks(lexical_ranks, vector_ranks, rule_ranks)
    ranked: list[str] = sorted(fused, key=lambda item_id: (-fused[item_id], vector_ranks[item_id]))
    result: DecisionResponse = _response(text, attributes, ranked[:limit], items, rules, clauses, matches)
    for candidate in result["candidates"]:
        item_id = candidate["item_id"]
        candidate["lexical_rank"] = lexical_ranks.get(item_id)
        candidate["vector_rank"] = vector_ranks[item_id]
        candidate["vector_score"] = similarities[item_id]
        candidate["rule_rank"] = rule_ranks.get(item_id)
        candidate["fusion_score"] = fused[item_id]
    return result
