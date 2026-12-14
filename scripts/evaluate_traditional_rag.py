from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from decisionrag.retrieval import _RRF_OFFSET, _terms
from decisionrag.types import Clause
from decisionrag.vectors import EMBEDDING_MODEL, _embed
from governance.curate import PublishedRule
from governance.source import TextBlock
from scripts.evaluate_final_answers import Answer, answer_at_url
from scripts.evaluate_rule_vectors import _similarity
from scripts.evaluate_wiki_search import bm25


class Document(TypedDict):
    id: str
    title: str
    doc_number: NotRequired[str | None]
    published_at: str | None
    effective_at: str | None
    effective_until: str | None
    metadata: NotRequired[dict[str, str | bool]]


class Question(TypedDict):
    id: str
    question: str
    as_of: NotRequired[str]


class QuestionSet(TypedDict):
    as_of: str
    single: list[Question]


class SearchIndex(TypedDict):
    passages: list[dict[str, object]]
    counts: list[Counter[str]]
    frequencies: Counter[str]
    average: float
    vectors: list[list[float]]


class RetrievalClause(Clause):
    blocks: NotRequired[list[TextBlock]]


def build_passages(root: Path) -> list[dict[str, object]]:
    documents: list[Document] = json.loads((root / "knowledge/documents.json").read_text(encoding="utf-8"))
    titles: dict[str, Document] = {document["id"]: document for document in documents}
    clauses: list[RetrievalClause] = json.loads((root / "knowledge/clauses.json").read_text(encoding="utf-8"))
    rules: list[PublishedRule] = json.loads((root / "knowledge/rules.json").read_text(encoding="utf-8"))
    notes_by_clause: dict[str, list[str]] = {}
    dependencies: dict[str, set[str]] = {}
    for rule in rules:
        for clause_id in rule.get("retrieval_note_for", []):
            notes_by_clause.setdefault(clause_id, []).append(f"适用说明：{rule['result']}")
            dependencies.setdefault(clause_id, set()).update(set(rule["evidence_ids"]) - {clause_id})
    passages: list[dict[str, object]] = []
    for clause in clauses:
        document: Document = titles[clause["document_id"]]
        body: str = clause["text"]
        contexts: list[str] = list(dict.fromkeys(
            block["table_context"] for block in clause.get("blocks", []) if block.get("table_context")
        ))
        table_notes: list[str] = [f"表格上下文：{context}" for context in contexts]
        required: list[str] = sorted(dependencies.get(clause["id"], set()))
        for offset in range(0, len(body), 480):
            excerpt: str = body[offset:offset + 520]
            passage: dict[str, object] = {
                "条款": clause["id"], "文件": document["title"], "文号": document.get("doc_number"),
                "来源": clause["source"],
                "公布日期": document.get("published_at"), "施行日期": document.get("effective_at"),
                "失效日期": document.get("effective_until"), "片段偏移": offset,
                "text": "\n".join([document["title"], *clause["section_path"], *table_notes,
                                   *notes_by_clause.get(clause["id"], []), excerpt]),
            }
            if required:
                passage["依据条款ID"] = required
            source_type: str | bool | None = document.get("metadata", {}).get("source_type")
            if source_type:
                passage["来源性质"] = source_type
            passages.append(passage)
            if offset + 520 >= len(body):
                break
    return passages


def build_index(root: Path, url: str) -> SearchIndex:
    passages: list[dict[str, object]] = build_passages(root)
    texts: list[str] = [cast(str, passage["text"]) for passage in passages]
    # 文号属于整份文件，随各段进入词项索引，使按文号提问能命中正文。
    counts: list[Counter[str]] = [
        Counter(_terms(f"{passage['文号']}\n{text}" if passage.get("文号") else text))
        for passage, text in zip(passages, texts, strict=True)
    ]
    frequencies: Counter[str] = Counter(term for count in counts for term in count)
    average: float = sum(count.total() for count in counts) / len(counts)
    vectors: list[list[float]] = [
        vector for start in range(0, len(texts), 24)
        for vector in _embed(url, EMBEDDING_MODEL, texts[start:start + 24])
    ]
    return {"passages": passages, "counts": counts, "frequencies": frequencies,
            "average": average, "vectors": vectors}


def retrieve(question: str, vector: list[float], index: SearchIndex) -> list[dict[str, object]]:
    return retrieve_candidates(question, vector, index, 10)


def retrieve_candidates(question: str, vector: list[float], index: SearchIndex,
                        limit: int) -> list[dict[str, object]]:
    lexical: list[float] = bm25(question, index["counts"], index["frequencies"], index["average"])
    semantic: list[float] = [_similarity(vector, candidate) for candidate in index["vectors"]]
    return rank_candidates(index["passages"], lexical, semantic, limit)


def rank_passages(passages: list[dict[str, object]], lexical: list[float],
                  semantic: list[float]) -> list[dict[str, object]]:
    return rank_candidates(passages, lexical, semantic, 10)


def rank_candidates(passages: list[dict[str, object]], lexical: list[float],
                    semantic: list[float], limit: int) -> list[dict[str, object]]:
    scores: dict[int, float] = {}
    for values, positions in ((lexical, [i for i, score in enumerate(lexical) if score > 0]),
                              (semantic, list(range(len(semantic))))):
        ranked: list[int] = sorted(positions, key=lambda i: (-values[i], i))
        for rank, i in enumerate(ranked, 1):
            scores[i] = scores.get(i, 0.0) + 1 / (_RRF_OFFSET + rank)
    selected: list[int] = sorted(scores, key=lambda i: (-scores[i], i))[:limit]
    return [{"编号": number, **passages[i]} for number, i in enumerate(selected, 1)]


def evaluate(root: Path, files: list[Path], output: Path, url: str, model: str) -> None:
    loaded: list[QuestionSet] = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    questions: list[tuple[Question, str]] = [
        (question, question.get("as_of", group["as_of"])) for group in loaded for question in group["single"]
    ]
    if len({question["id"] for question, _ in questions}) != len(questions):
        raise ValueError("评测题号存在重复")
    index: SearchIndex = build_index(root, url)
    queries: list[str] = [
        "Instruct: Given a Chinese housing provident fund question, retrieve the relevant policy text.\nQuery: "
        + question["question"] for question, _ in questions
    ]
    vectors: list[list[float]] = [
        vector for start in range(0, len(queries), 24)
        for vector in _embed(url, EMBEDDING_MODEL, queries[start:start + 24])
    ]
    results: dict[str, dict[str, object]] = {}
    for (question, day), vector in zip(questions, vectors, strict=True):
        evidence: list[dict[str, object]] = retrieve(question["question"], vector, index)
        answer: Answer = answer_at_url(question["question"], day, evidence, model, url)
        results[question["id"]] = {"question": question["question"], "as_of": day, "evidence": evidence, **answer}
        pending: Path = output.with_suffix(".tmp")
        pending.write_text(json.dumps({"answer_model": model, "embedding_model": EMBEDDING_MODEL,
                                      "indexed_passages": len(index["passages"]), "results": results},
                                     ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(output)
        print(f"{question['id']} {len(results)}/{len(questions)}", flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="运行传统 RAG 原文检索对照")
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--answer-model", required=True)
    args: argparse.Namespace = parser.parse_args()
    evaluate(Path(__file__).resolve().parents[1], args.cases, args.output, args.ollama_url, args.answer_model)


if __name__ == "__main__":
    main()
