from __future__ import annotations

from typing import Literal, TypedDict, NotRequired


class Expression(TypedDict, total=False):
    op: str
    args: list[Expression]
    attribute: str
    value: object
    start: str
    end: str
    comparison: str
    unit: str


class Rule(TypedDict):
    id: str
    item_ids: list[str]
    type: str
    result: str
    answer_scope: NotRequired[str]
    common_policy: NotRequired[Literal["extraction", "housing-extraction", "purchase-repayment", "spouse-housing-extraction"]]
    material_role: NotRequired[Literal["base", "supplement"]]
    review_status: str
    evidence_ids: list[str]
    condition: NotRequired[Expression]
    formula: NotRequired[Expression]
    depends_on: NotRequired[list[str]]
    exception_to: NotRequired[list[str]]
    effective_from: NotRequired[str]
    effective_until: NotRequired[str | None]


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
    rule_ids: list[str]
    evidence_ids: list[str]
    routing_evidence_ids: NotRequired[list[str]]


class Clause(TypedDict):
    id: str
    document_id: str
    heading: str
    section_path: list[str]
    text: str
    source: str
    spans: list[dict[str, int]]


class RuleAssessment(TypedDict):
    rule_id: str
    status: str
    result: str
    missing_attributes: list[str]
    value: object
    evidence_ids: list[str]


class Candidate(TypedDict):
    item_id: str
    name: str
    intent_description: NotRequired[str]
    score: int
    matched_terms: list[str]
    assessments: list[RuleAssessment]
    rule_ids: NotRequired[list[str]]
    evidence_ids: list[str]
    evidence: list[dict[str, object]]
    lexical_rank: NotRequired[int | None]
    vector_rank: NotRequired[int | None]
    vector_score: NotRequired[float | None]
    rule_rank: NotRequired[int | None]
    fusion_score: NotRequired[float]


class DecisionResponse(TypedDict):
    query: str
    candidates: list[Candidate]
    missing_attributes: list[str]
