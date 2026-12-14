from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.material_checklist import ChecklistAnswer, checked_material_answer
from decisionrag.vectors import EMBEDDING_MODEL, QUERY_INSTRUCTION
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade, MODEL, QUERY_PREFIX, api_key, generate_with_limit
from scripts.evaluate_new_cases import embed, expand_wiki_evidence, wiki_passages
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, retrieve
from scripts.evaluate_wiki5 import WIKI, build_indexes, read, search, wiki_passages as source_passages
from scripts.evaluate_wiki_roles import ROOT, Passage, Pools, grade_answers, numbered
from scripts.rerun_retrieval_comparison import _retry

Answerer = Callable[[Case, list[Passage], str], Answer]


class DatasetEntry(TypedDict):
    replay: str
    case_id: str | None
    wiki: str
    category: str


class ReplayCase(Case):
    rounds: list[str]
    original: DatasetEntry


def load_case(folder: Path, entry: DatasetEntry) -> ReplayCase:
    replay: dict[str, object] = cast(dict[str, object], read(folder / entry["replay"]))
    identifier: str | None = entry["case_id"]
    if identifier is None:
        case: Case = cast(Case, replay["case"])
        return {**case, "rounds": [case["question"]], "original": entry}
    row: dict[str, object] = cast(dict[str, object], replay[identifier])
    question: str | list[str] = cast(str | list[str], row["question"])
    rounds: list[str] = [question] if isinstance(question, str) else question
    return {
        "question": "\n".join(rounds), "rounds": rounds, "gold": cast(str, row["gold"]),
        "as_of": cast(str, row.get("reference_date") or row["as_of"]), "original": entry,
    }


def passage_key(passage: Passage) -> str:
    # 只有正文一致才去重，同条款的不同切片可能各自包含必要条件。
    return "".join(cast(str, passage["text"]).split())


def fuse(wiki: list[Passage], raw: list[Passage]) -> list[Passage]:
    # 给两路保留相同数量的首批候选，用剩余候选补齐共同预算。
    priority: list[Passage] = [*raw[:6], *wiki[:6], *raw[6:], *wiki[6:]]
    unique: dict[str, Passage] = {}
    for passage in priority:
        unique.setdefault(passage_key(passage), passage)
    return numbered(list(unique.values()))


def answer(case: Case, passages: list[Passage], key: str) -> Answer:
    for attempt in range(3):
        try:
            response, _ = _retry(lambda: generate_with_limit(case, passages, key, 10000))
            return response
        except (ValueError, KeyError, TypeError):
            if attempt == 2:
                raise
    raise RuntimeError("作答重试结束")


def answer_with_material_check(case: Case, passages: list[Passage], key: str) -> Answer:
    rounds: object = case.get("rounds")
    current: str = cast(str, rounds[-1]) if isinstance(rounds, list) and rounds else case["question"]
    checklist: ChecklistAnswer | None = checked_material_answer(current, case["as_of"], passages)
    if checklist is None:
        return answer(case, passages, key)
    return {"answer": checklist["answer"], "citations": checklist["citations"]}


def evaluate(identifier: str, case: ReplayCase, pools: Pools, key: str, output: Path,
             answerer: Answerer) -> None:
    wiki: list[Passage] = pools["source"] if case["original"]["wiki"] == "source" else pools["wiki"]
    evidence: dict[str, list[Passage]] = {
        "wiki": numbered(wiki), "traditional": numbered(pools["traditional"]),
        "fusion": fuse(wiki, pools["traditional"]),
    }
    answers: dict[str, Answer] = {}
    for name, passages in evidence.items():
        answers[name] = answerer(case, passages, key)
    try:
        grades: dict[str, Grade] = grade_answers(identifier, case, answers, key)
    except (ValueError, KeyError, TypeError, OSError) as error:
        grades = {name: {"grade": "review", "reason": f"自动评分暂不可用：{error}"} for name in answers}
    save_progress(output, {"case": case, "evidence": evidence, "answers": answers, "grades": grades})
    print(identifier, {name: entry["grade"] for name, entry in grades.items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="在同一快照上对照 Wiki、原文 RAG 和证据融合")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indexes", type=Path, required=True)
    parser.add_argument("--credential", type=Path, required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--answer-mode", choices=("material-check", "baseline"), default="material-check")
    args: argparse.Namespace = parser.parse_args()
    dataset: dict[str, DatasetEntry] = cast(dict[str, DatasetEntry], read(args.dataset))
    cases: dict[str, ReplayCase] = {name: load_case(args.dataset.parent, entry) for name, entry in dataset.items()}
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    snapshots: list[Path] = [
        Path(__file__), ROOT / "decisionrag/material_checklist.py", args.dataset,
        *sorted((ROOT / "knowledge").glob("*.json")),
        *sorted((ROOT / "knowledge/wiki").glob("*.md")), *sorted((WIKI / "pages").glob("*.md")),
        WIKI / "sources/来源清单.json", *(args.dataset.parent / entry["replay"] for entry in dataset.values()),
    ]
    manifest: dict[str, object] = {
        "model": MODEL, "embedding": EMBEDDING_MODEL, "fusion": "原文与 Wiki 各预留前六段，正文去重后最多十四段",
        "cases": cases, "answer_mode": args.answer_mode,
        "files": {str(path.resolve()): sha256(path.read_bytes()).hexdigest() for path in snapshots},
    }
    manifest_path: Path = output / "manifest.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("题集或运行快照变化，请使用新的输出目录")
    save_progress(manifest_path, manifest)
    pending: dict[str, ReplayCase] = {name: case for name, case in cases.items()
                                     if not (output / f"{name}.json").exists()}
    if not pending:
        return
    url: str = args.ollama_url
    key: str = api_key(args.credential)
    answerers: dict[str, Answerer] = {"material-check": answer_with_material_check, "baseline": answer}
    answerer: Answerer = answerers[args.answer_mode]
    items: list[Passage] = [{**entry, "段落": f"wiki:{index}"}
                            for index, entry in enumerate(wiki_passages(ROOT))]
    sources: list[Passage] = source_passages(WIKI)
    item_lex, item_vectors = build_indexes(items, url, args.indexes / "wiki-index")
    source_lex, source_vectors = build_indexes(sources, url, args.indexes / "source-index")
    index: SearchIndex = build_index(ROOT, url)
    wiki_queries: list[list[float]] = embed(url, [QUERY_INSTRUCTION + case["question"] for case in pending.values()])
    raw_queries: list[list[float]] = embed(url, [QUERY_PREFIX + case["question"] for case in pending.values()])
    print(f"候选索引就绪，开始实跑 {len(pending)} 题", flush=True)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs: dict[Future[None], str] = {}
        for (name, case), w, r in zip(pending.items(), wiki_queries, raw_queries, strict=True):
            question: str = case["question"]
            item_candidates, _ = search(question, w, items, item_lex, item_vectors)
            source_candidates, _ = search(question, w, sources, source_lex, source_vectors)
            pools: Pools = {"wiki": expand_wiki_evidence(item_candidates, items), "source": source_candidates,
                            "traditional": retrieve(question, r, index)}
            jobs[pool.submit(evaluate, name, case, pools, key, output / f"{name}.json", answerer)] = name
        for job in as_completed(jobs):
            try:
                job.result()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                errors[jobs[job]] = str(error)
                print(jobs[job], error, flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 道题未完成，可以用相同参数补跑")


if __name__ == "__main__":
    main()
