from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from decisionrag.jev import JEV_MODEL, select_item
from decisionrag.retrieval import _RRF_OFFSET, _TOKENIZER, _terms
from decisionrag.types import Candidate, Item
from decisionrag.vectors import EMBEDDING_MODEL, OLLAMA_URL, QUERY_INSTRUCTION, _embed, _model_digest
from scripts.evaluate_rule_vectors import Case, _similarity


CLAUSE_LINK: re.Pattern[str] = re.compile(r"\]\(#(cl-[\w-]+)\)")
CLAUSE_ANCHOR: re.Pattern[str] = re.compile(r'<a id="(cl-[\w-]+)"></a>')


class Passage(TypedDict):
    item_id: str
    line: int
    text: str
    evidence_ids: NotRequired[list[str]]
    clause_id: NotRequired[str]


class Hit(TypedDict):
    item_id: str
    line: int
    score: float


def passages(path: Path) -> list[Passage]:
    lines: list[str] = path.read_text(encoding="utf-8").splitlines()
    title: str = lines[0].removeprefix("# ")
    intro: list[str] = []
    blocks: list[tuple[str, int, str, list[str]]] = []
    section: str = ""
    for number, line in enumerate(lines[1:], 2):
        if line.startswith("## "):
            section = line[3:]
        elif not section and line and (not line.startswith("- ") or line.startswith("- 常见问法")):
            intro.append(line.removeprefix("- "))
        elif section in {"业务规则", "政策原文"}:
            if line.startswith("### "):
                blocks.append((section, number, line[4:], []))
            elif blocks and blocks[-1][0] == section:
                blocks[-1][3].append(line)
    result: list[Passage] = [{"item_id": path.stem, "line": 1, "text": "\n".join([title, *intro])}]
    for section, number, heading, body in blocks:
        segments: list[str]
        evidence_ids: list[str] = []
        clause_id: str | None = None
        if section == "业务规则":
            heading = heading.split(" · ")[0]
            segments = [next(line.strip() for line in body if line.strip())]
            evidence_ids = [identifier for line in body if line.startswith("- 原文依据 · ")
                            for identifier in CLAUSE_LINK.findall(line)]
        else:
            anchor: re.Match[str] | None = CLAUSE_ANCHOR.fullmatch(lines[number - 2])
            if anchor is not None:
                clause_id = anchor[1]
            quote: str = "\n".join(line[1:].strip() for line in body if line.startswith(">"))
            notes: list[str] = [line for line in body if line.startswith("适用说明：")]
            segments = ["\n".join([*notes, quote[start:start + 520]]) for start in range(0, len(quote), 480)]
        for segment in segments:
            passage: Passage = {"item_id": path.stem, "line": number, "text": "\n".join((title, heading, segment))}
            if evidence_ids:
                passage["evidence_ids"] = evidence_ids
            if clause_id is not None:
                passage["clause_id"] = clause_id
            result.append(passage)
    return result


def bm25(question: str, counts: list[Counter[str]], frequencies: Counter[str], average: float) -> list[float]:
    query: list[str] = _terms(question)
    weights: dict[str, float] = {
        term: math.log1p((len(counts) - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
        for term in query
    }
    scores: list[float] = []
    for document in counts:
        normalization: float = 1.2 * (0.25 + 0.75 * document.total() / average)
        scores.append(math.fsum(
            weights[term] * document[term] * 2.2 / (document[term] + normalization)
            for term in query if term in document
        ))
    return scores


def best_items(chunks: list[Passage], scores: list[float]) -> list[Hit]:
    matches: dict[str, Hit] = {}
    for chunk, score in zip(chunks, scores, strict=True):
        item_id: str = chunk["item_id"]
        best: Hit | None = matches.get(item_id)
        if best is None or score > best["score"]:
            matches[item_id] = {"item_id": item_id, "line": chunk["line"], "score": score}
    return sorted(matches.values(), key=lambda hit: (-hit["score"], hit["item_id"]))[:5]


def fuse_hits(lexical: list[Hit], vector: list[Hit]) -> list[str]:
    fused: dict[str, float] = {}
    for hits in (lexical, vector):
        for rank, hit in enumerate(hits, 1):
            item_id: str = hit["item_id"]
            fused[item_id] = fused.get(item_id, 0.0) + 1 / (_RRF_OFFSET + rank)
    vector_ranks: dict[str, int] = {hit["item_id"]: rank for rank, hit in enumerate(vector, 1)}
    return sorted(fused, key=lambda item_id: (-fused[item_id], vector_ranks.get(item_id, 6), item_id))[:5]


def evaluate(root: Path, cases: list[Case], url: str) -> dict[str, object]:
    wiki: Path = root / "knowledge/wiki"
    pages: list[Path] = [path for path in sorted(wiki.glob("*.md")) if path.stem != "index"]
    chunks: list[Passage] = [chunk for path in pages for chunk in passages(path)]
    items: list[Item] = cast(list[Item], json.loads((root / "knowledge/items.json").read_text(encoding="utf-8")))
    labels: dict[str, Candidate] = {
        item["id"]: cast(Candidate, {"item_id": item["id"], "name": item["name"],
                                    "intent_description": item.get("intent_description", item["description"])})
        for item in items
    }
    if set(labels) != {path.stem for path in pages}:
        raise ValueError("Wiki 页面与事项清单不一致")
    digest: str = _model_digest(url, EMBEDDING_MODEL)
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), 24):
        vectors.extend(_embed(url, EMBEDDING_MODEL, [chunk["text"] for chunk in chunks[start:start + 24]]))
    queries: list[list[float]] = _embed(url, EMBEDDING_MODEL, [QUERY_INSTRUCTION + case["question"] for case in cases])
    counts: list[Counter[str]] = [Counter(token for token in _TOKENIZER.lcut(chunk["text"])
                                          if len(token) >= 2 and token.isalnum()) for chunk in chunks]
    frequencies: Counter[str] = Counter(term for count in counts for term in count)
    average: float = sum(count.total() for count in counts) / len(counts)
    print(f"已索引 {len(pages)} 页 Wiki，{len(chunks)} 个段落", flush=True)
    rows: list[dict[str, object]] = []
    for case, query in zip(cases, queries, strict=True):
        text: str = case["question"]
        lexical_hits: list[Hit] = [hit for hit in best_items(chunks, bm25(text, counts, frequencies, average))
                                   if hit["score"] > 0]
        vector_hits: list[Hit] = best_items(chunks, [_similarity(query, vector) for vector in vectors])
        picks: dict[tuple[str, ...], str | None] = {}
        results: dict[str, dict[str, object]] = {}
        for name, hits in (("bm25", lexical_hits), ("vector", vector_hits)):
            ids: tuple[str, ...] = tuple(hit["item_id"] for hit in hits)
            if ids not in picks:
                picks[ids] = select_item(text, [labels[item_id] for item_id in ids], url, JEV_MODEL)
            results[name] = {"hits": hits, "jev": picks[ids]}
        fused: tuple[str, ...] = tuple(fuse_hits(lexical_hits, vector_hits))
        if fused not in picks:
            picks[fused] = select_item(text, [labels[item_id] for item_id in fused], url, JEV_MODEL)
        results["hybrid"] = {"candidates": list(fused), "jev": picks[fused]}
        rows.append({**case, "results": results})
    return {"wiki_pages": len(pages), "passages": len(chunks), "embedding": EMBEDDING_MODEL,
            "embedding_digest": digest, "jev_model": JEV_MODEL, "candidate_limit": 5,
            "rrf_offset": _RRF_OFFSET, "rrf_weights": {"bm25": 1, "vector": 1},
            "rrf_tie_break": "vector rank, item id", "cases": rows}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="对照 Wiki 全文和向量召回")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args()
    cases: list[Case] = cast(list[Case], json.loads(args.cases.read_text(encoding="utf-8")))
    report: dict[str, object] = evaluate(Path(__file__).resolve().parents[1], cases, OLLAMA_URL)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
