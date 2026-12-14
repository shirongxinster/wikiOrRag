from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from decisionrag.dialogue import Dialogue, continue_dialogue, open_dialogue
from decisionrag.jev import JEV_MODEL, OPENROUTER_JEV_MODEL, _settings
from decisionrag.retrieval import _TOKENIZER
from decisionrag.vectors import EMBEDDING_MODEL, QUERY_INSTRUCTION, _embed
from governance.build import extract
from scripts.evaluate_final_answers import Answer, answer_at_url
from scripts.evaluate_rule_vectors import _similarity
from scripts.evaluate_traditional_jev import (
    TRADITIONAL_EVIDENCE_MODE, FilteredAnswer, save_progress, score_passages, score_traditional_passages,
)
from scripts.evaluate_traditional_rag import build_index, rank_passages, retrieve
from scripts.evaluate_wiki_search import bm25, passages
from scripts.rerun_retrieval_comparison import ANSWER_MODEL, _retry


class Case(TypedDict):
    as_of: str
    turns: list[str]
    gold: str
    clauses: list[str]


class Turn(TypedDict):
    question: str
    wiki_candidates: list[str]
    wiki_item: str | None
    wiki_evidence: list[dict[str, object]]
    wiki_candidate_passages: list[dict[str, object]]
    wiki_grades: dict[str, str | None]
    structured: Dialogue
    baseline_evidence: list[dict[str, object]]
    filtered: FilteredAnswer
    wiki_answer: NotRequired[Answer]
    baseline_answer: NotRequired[Answer]
    filtered_answer: NotRequired[Answer]


def load_cases(path: Path) -> dict[str, Case]:
    cases: dict[str, Case] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        key, day, clauses, questions, gold = line.split(" | ", 4)
        if key in cases:
            raise ValueError(f"题号重复：{key}")
        cases[key] = {"as_of": date.fromisoformat(day).isoformat(), "turns": questions.split(" // "),
                      "gold": gold, "clauses": clauses.split(",")}
    return cases


def embed(url: str, texts: list[str]) -> list[list[float]]:
    return [vector for offset in range(0, len(texts), 24)
            for vector in _retry(lambda: _embed(url, EMBEDDING_MODEL, texts[offset:offset + 24]))]


def generate(question: str, day: str, evidence: list[dict[str, object]], empty: str, url: str) -> Answer:
    if not evidence:
        return {"answer": empty, "citations": []}
    return _retry(lambda: answer_at_url(question, day, evidence, ANSWER_MODEL, url))


class WikiSource(TypedDict):
    item_id: str
    line: int


def wiki_passages(root: Path) -> list[dict[str, object]]:
    sources_by_text: dict[str, list[WikiSource]] = {}
    evidence_by_text: dict[str, set[str]] = {}
    clauses_by_text: dict[str, set[str]] = {}
    for page in sorted((root / "knowledge/wiki").glob("*.md")):
        if page.stem == "index":
            continue
        for passage in passages(page):
            if passage["line"] == 1:
                continue
            # 跨页共享正文只参与一次排名，保留所有出处。
            body: str = passage["text"].partition("\n")[2]
            sources_by_text.setdefault(body, []).append({"item_id": passage["item_id"], "line": passage["line"]})
            if "evidence_ids" in passage:
                evidence_by_text.setdefault(body, set()).update(passage["evidence_ids"])
            if "clause_id" in passage:
                clauses_by_text.setdefault(body, set()).add(passage["clause_id"])
    return [
        {"text": body, "事项": list(dict.fromkeys(source["item_id"] for source in sources)), "Wiki出处": sources,
         **({"依据条款ID": sorted(evidence_by_text[body])} if body in evidence_by_text else {}),
         **({"条款ID": sorted(clauses_by_text[body])} if body in clauses_by_text else {})}
        for body, sources in sources_by_text.items()
    ]


def expand_wiki_evidence(candidates: list[dict[str, object]], chunks: list[dict[str, object]]) -> list[dict[str, object]]:
    parents: dict[str, list[int]] = {}
    for candidate in candidates:
        for identifier in cast(list[str], candidate.get("依据条款ID", [])):
            parents.setdefault(identifier, []).append(cast(int, candidate["编号"]))
    seen: set[str] = {cast(str, candidate["text"]) for candidate in candidates}
    expanded: list[dict[str, object]] = list(candidates)
    for chunk in chunks:
        body: str = cast(str, chunk["text"])
        parent_numbers: list[int] = sorted({
            number for identifier in cast(list[str], chunk.get("条款ID", []))
            for number in parents.get(identifier, [])
        })
        if parent_numbers and body not in seen:
            expanded.append({**chunk, "编号": len(expanded) + 1, "依据关联候选": parent_numbers})
            seen.add(body)
    return expanded


def wiki_item(scored: FilteredAnswer) -> str | None:
    direct: dict[str, object] | None = next(
        (entry for entry in scored["evidence"]
         if scored["grades"][f"段落{entry['候选编号']}"] == "direct"),
        None,
    )
    items: list[str] = cast(list[str], direct["事项"]) if direct is not None else []
    return items[0] if len(items) == 1 else None


def evaluate(root: Path, source: Path, output: Path, url: str) -> None:
    if _settings()["DECISIONRAG_JEV_PROVIDER"] != "openrouter":
        raise ValueError("本轮评测使用 OpenRouter Jev")
    cases: dict[str, Case] = load_cases(source)
    docs, clauses = extract(root / "raw")
    raw_clauses = {clause["id"]: clause for clause in clauses}
    gold_ids: set[str] = {clause_id for case in cases.values() for clause_id in case["clauses"]}
    gold_sources = {key: raw_clauses[key] for key in sorted(gold_ids)}
    covered = {clause["document_id"] for clause in gold_sources.values()}
    if covered != {doc["id"] for doc in docs}:
        raise ValueError("题集原文依据未覆盖完整归档")
    settings: dict[str, object] = {
        "input_sha256": sha256(source.read_bytes()).hexdigest(), "ollama_url": url, "answer_model": ANSWER_MODEL,
        "embedding_model": EMBEDDING_MODEL, "jev_model": OPENROUTER_JEV_MODEL,
        "wiki_retrieval": "passage_scoring_with_linked_evidence",
        "traditional_jev_evidence": TRADITIONAL_EVIDENCE_MODE,
    }
    results: dict[str, list[Turn]] = {}
    if output.exists():
        checkpoint = json.loads(output.read_text(encoding="utf-8"))
        if checkpoint["settings"] != settings:
            raise ValueError("已有输出的题集或配置不同")
        results = checkpoint["results"]
    record: dict[str, object] = {
        "settings": settings, "cases": cases, "gold_sources": gold_sources, "results": results,
    }
    pending: dict[str, Case] = {key: case for key, case in cases.items() if key not in results}
    if pending:
        chunks: list[dict[str, object]] = wiki_passages(root)
        wiki_texts: list[str] = [cast(str, chunk["text"]) for chunk in chunks]
        counts: list[Counter[str]] = [
            Counter(token for token in _TOKENIZER.lcut(body) if len(token) >= 2 and token.isalnum())
            for body in wiki_texts
        ]
        frequencies: Counter[str] = Counter(term for count in counts for term in count)
        average: float = sum(count.total() for count in counts) / len(counts)
        wiki_vectors: list[list[float]] = embed(url, wiki_texts)
        index = _retry(lambda: build_index(root, url))
        queries: list[str] = list(dict.fromkeys(
            "\n".join(case["turns"][:end]) for case in pending.values() for end in range(1, len(case["turns"]) + 1)
        ))
        wiki_queries: dict[str, list[float]] = dict(zip(
            queries, embed(url, [QUERY_INSTRUCTION + query for query in queries]), strict=True
        ))
        baseline_instruction: str = (
            "Instruct: Given a Chinese housing provident fund question, retrieve the relevant policy text.\nQuery: "
        )
        baseline_queries: dict[str, list[float]] = dict(zip(
            queries, embed(url, [baseline_instruction + query for query in queries]), strict=True
        ))

        def prepare(case: Case) -> list[Turn]:
            state: Dialogue | None = None
            rows: list[Turn] = []
            for position, reply in enumerate(case["turns"], 1):
                query: str = "\n".join(case["turns"][:position])
                lexical: list[float] = bm25(query, counts, frequencies, average)
                semantic: list[float] = [_similarity(wiki_queries[query], vector) for vector in wiki_vectors]
                wiki_candidates: list[dict[str, object]] = expand_wiki_evidence(
                    rank_passages(chunks, lexical, semantic), chunks
                )
                wiki_scored: FilteredAnswer = score_passages(
                    {"question": query, "as_of": case["as_of"], "evidence": wiki_candidates,
                     "answer": "", "citations": []}, url
                )
                ids: list[str] = list(dict.fromkeys(
                    item_id for entry in wiki_candidates for item_id in cast(list[str], entry["事项"])
                ))
                evidence: list[dict[str, object]] = retrieve(query, baseline_queries[query], index)
                filtered: FilteredAnswer = score_traditional_passages(
                    {"question": query, "as_of": case["as_of"], "evidence": evidence, "answer": "", "citations": []},
                    url, index["passages"]
                )
                previous: Dialogue | None = state
                state = (_retry(lambda: open_dialogue(root, reply, {"as_of": case["as_of"]}, url, JEV_MODEL))
                         if previous is None
                         else _retry(lambda: continue_dialogue(root, previous, reply, url, JEV_MODEL)))
                rows.append({
                    "question": query, "wiki_candidates": ids, "wiki_item": wiki_item(wiki_scored),
                    "wiki_evidence": wiki_scored["evidence"], "wiki_candidate_passages": wiki_candidates,
                    "wiki_grades": wiki_scored["grades"],
                    "structured": state, "baseline_evidence": evidence, "filtered": filtered,
                })
            return rows

        with ThreadPoolExecutor(max_workers=4) as pool:
            for key, rows in zip(pending, pool.map(prepare, pending.values()), strict=True):
                results[key] = rows
                save_progress(output, record)
                print(f"{key} 召回、评分及结构化完成 {len(results)}/{len(cases)}", flush=True)

    for key, case in cases.items():
        for row in results[key]:
            if "wiki_answer" not in row:
                row["wiki_answer"] = generate(row["question"], case["as_of"], row["wiki_evidence"],
                                              "当前检索结果缺少可支持答复的政策依据。", url)
                save_progress(output, record)
            if "baseline_answer" not in row:
                row["baseline_answer"] = generate(row["question"], case["as_of"], row["baseline_evidence"],
                                                  "当前检索结果缺少可支持答复的政策依据。", url)
                save_progress(output, record)
            if "filtered_answer" not in row:
                row["filtered_answer"] = generate(row["question"], case["as_of"], row["filtered"]["evidence"],
                                                  "当前检索结果缺少可支持答复的政策依据。", url)
                save_progress(output, record)
        print(f"{key} 四路答复已保存", flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="运行四路线新题评测")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ollama-url", required=True)
    args: argparse.Namespace = parser.parse_args()
    evaluate(Path(__file__).resolve().parents[1], args.cases, args.output, args.ollama_url)


if __name__ == "__main__":
    main()
