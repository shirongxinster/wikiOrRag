from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.jev import JEV_MODEL, select_item
from decisionrag.retrieval import _fuse_ranks, _response, _rule_ranks, lexical_matches, load_knowledge
from decisionrag.types import Candidate, Clause, Item, Rule
from decisionrag.vectors import OLLAMA_URL, QUERY_INSTRUCTION, _embed, load_index


class Case(TypedDict):
    id: str
    group: str
    question: str
    expected: str | None


class RuleHit(TypedDict):
    id: str
    score: float


class Outcome(TypedDict):
    candidates: list[str]
    jev: str | None


def _similarity(query: list[float], indexed: list[float]) -> float:
    return math.fsum(left * right for left, right in zip(query, indexed, strict=True))


def _rule_hits(query: list[float], rules: list[Rule], vectors: list[list[float]]) -> dict[str, RuleHit]:
    hits: dict[str, RuleHit] = {}
    for rule, vector in zip(rules, vectors, strict=True):
        score: float = _similarity(query, vector)
        for item_id in rule["item_ids"]:
            best: RuleHit | None = hits.get(item_id)
            if best is None or score > best["score"]:
                hits[item_id] = {"id": rule["id"], "score": score}
    return hits


def _rank(scores: dict[str, float]) -> dict[str, int]:
    return {item_id: rank for rank, item_id in enumerate(sorted(scores, key=lambda key: (-scores[key], key)), 1)}


def _top_five(scores: dict[str, float], item_ranks: dict[str, int]) -> list[str]:
    return sorted(scores, key=lambda item_id: (-scores[item_id], item_ranks[item_id]))[:5]


def evaluate(root: Path, cases: list[Case], url: str, jev_model: str) -> dict[str, object]:
    items: list[Item]
    rules: list[Rule]
    clauses: dict[str, Clause]
    items, rules, clauses = load_knowledge(root)
    index = load_index(root, url)
    model: str = index["model"]
    item_vectors: dict[str, list[float]] = index["vectors"]
    if item_vectors.keys() != {item["id"] for item in items}:
        raise ValueError("事项索引与事项清单不一致")
    rule_vectors: list[list[float]] = []
    for start in range(0, len(rules), 24):
        rule_vectors.extend(_embed(url, model, [rule["result"] for rule in rules[start:start + 24]]))
    query_vectors: list[list[float]] = _embed(url, model, [QUERY_INSTRUCTION + case["question"] for case in cases])
    rows: list[dict[str, object]] = []
    for case, query in zip(cases, query_vectors, strict=True):
        text: str = case["question"]
        matches: dict[str, list[str]] = lexical_matches(items, text)
        lexical: dict[str, int] = {item_id: rank for rank, item_id in enumerate(matches, 1)}
        vector: dict[str, int] = _rank({key: _similarity(query, value) for key, value in item_vectors.items()})
        rule_terms: dict[str, int] = _rule_ranks(items, rules, text)
        hits: dict[str, RuleHit] = _rule_hits(query, rules, rule_vectors)
        rule_vector: dict[str, int] = _rank({key: hit["score"] for key, hit in hits.items()})
        item_scores: dict[str, float] = _fuse_ranks(lexical, vector, {})
        terms_scores: dict[str, float] = _fuse_ranks(lexical, vector, rule_terms)
        vector_scores: dict[str, float] = _fuse_ranks(lexical, vector, rule_vector)
        # 两路规则平分原规则总权重，让三组结果可直接对照。
        combined: dict[str, float] = {key: (terms_scores[key] + vector_scores[key]) / 2 for key in item_scores}
        variants: dict[str, dict[str, float]] = {
            "rule_terms": terms_scores, "rule_vector": vector_scores, "rule_combined": combined,
        }
        selection_cache: dict[tuple[str, ...], str | None] = {}
        results: dict[str, Outcome] = {}
        for name, scores in variants.items():
            ranked: list[str] = _top_five(scores, vector)
            key: tuple[str, ...] = tuple(ranked)
            if key not in selection_cache:
                candidates: list[Candidate] = _response(text, {}, ranked, items, rules, clauses, matches)["candidates"]
                selection_cache[key] = select_item(text, candidates, url, jev_model)
            results[name] = {"candidates": ranked, "jev": selection_cache[key]}
        rows.append({**case, "results": results, "best_rule_vector_hits": hits})
        print(case["id"], flush=True)
    return {"embedding_model": model, "embedding_digest": index["model_digest"], "jev_model": jev_model,
            "rule_count": len(rules), "candidate_limit": 5, "rule_vector_input": "rules.json result",
            "combined_rule_weight_split": [0.5, 0.5], "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="对照规则词项、规则向量和融合召回")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases: list[Case] = cast(list[Case], json.loads(args.cases.read_text(encoding="utf-8")))
    report: dict[str, object] = evaluate(Path(__file__).resolve().parents[1], cases, OLLAMA_URL, JEV_MODEL)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
