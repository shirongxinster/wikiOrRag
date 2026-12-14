from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.jev import OPENROUTER_JEV_MODEL, _settings
from decisionrag.retrieval import _TOKENIZER
from decisionrag.vectors import EMBEDDING_MODEL, OLLAMA_URL, QUERY_INSTRUCTION
from scripts.evaluate_new_cases import embed, generate, load_cases, wiki_item, wiki_passages
from scripts.evaluate_rule_vectors import _similarity
from scripts.evaluate_traditional_jev import save_progress, score_passages
from scripts.evaluate_traditional_rag import rank_passages
from scripts.evaluate_wiki_search import bm25
from scripts.rerun_retrieval_comparison import ANSWER_MODEL


class AuditCase(TypedDict):
    group: str
    day: str
    turns: list[str]
    gold: str
    clauses: list[str]


def read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_suite(field: Path) -> dict[str, AuditCase]:
    suite: dict[str, AuditCase] = {}
    for suffix, group in (
        ("capability-wiki-document", "政策细节"),
        ("capability-structured-execution", "规则边界"),
        ("html-scope-cases", "政策范围"),
    ):
        source: dict[str, object] = cast(dict[str, object], read(field / f"2026-12-10-{suffix}.json"))
        for row in cast(list[dict[str, str]], source["single"]):
            day: str = row.get("as_of", cast(str, source["as_of"]))
            if row["id"] in {"S01", "S02"}:
                day = "2026-10-11" if row["id"] == "S01" else "2026-10-12"
            suite[row["id"]] = {"group": group, "day": day, "turns": [row["question"]],
                                 "gold": row["reference"], "clauses": []}
    for key, case in load_cases(field / "2026-12-10-new-cases.txt").items():
        suite[key] = {"group": "综合与多轮", "day": case["as_of"], "turns": case["turns"],
                      "gold": case["gold"], "clauses": case["clauses"]}
    source_rows: dict[str, dict[str, object]] = cast(
        dict[str, dict[str, object]], read(field / "2026-12-10-common-policy-mini.json"))
    for key, row in source_rows.items():
        outcome: dict[str, object] = cast(dict[str, object], row["outcome"])
        evidence: list[dict[str, str]] = cast(list[dict[str, str]], outcome["evidence"])
        suite[key] = {"group": "通用条款", "day": cast(str, row["day"]),
                      "turns": [cast(str, row["question"])], "gold": cast(str, row["expected"]),
                      "clauses": [entry["id"] for entry in evidence]}
    boundaries: dict[str, AuditCase] = cast(dict[str, AuditCase], read(Path(__file__).with_name("boundaries.json")))
    return suite | boundaries


def run(suite: dict[str, AuditCase], root: Path, path: Path, url: str) -> None:
    if _settings()["DECISIONRAG_JEV_PROVIDER"] != "openrouter":
        raise ValueError("评测要求 OpenRouter Jev")
    wiki_pages: list[Path] = sorted((root / "knowledge/wiki").glob("*.md"))
    wiki_hash: str = sha256(b"".join(page.read_bytes() for page in wiki_pages)).hexdigest()
    settings: dict[str, object] = {"wiki_sha256": wiki_hash, "ollama_url": url, "jev": OPENROUTER_JEV_MODEL,
                                  "generation": ANSWER_MODEL, "embedding": EMBEDDING_MODEL}
    record: dict[str, object] = {"settings": settings, "cases": suite, "results": {}}
    if path.exists():
        old: dict[str, object] = cast(dict[str, object], read(path))
        if old["settings"] != settings or old["cases"] != suite:
            raise ValueError("结果文件的知识版本或题集有变化")
        record = old
    results: dict[str, list[dict[str, object]]] = cast(dict[str, list[dict[str, object]]], record["results"])
    pending: dict[str, AuditCase] = {key: case for key, case in suite.items() if key not in results}
    if not pending:
        return
    save_progress(path, record)
    chunks: list[dict[str, object]] = wiki_passages(root)
    texts: list[str] = [cast(str, chunk["text"]) for chunk in chunks]
    counts: list[Counter[str]] = [
        Counter(token for token in _TOKENIZER.lcut(body) if len(token) >= 2 and token.isalnum()) for body in texts
    ]
    frequencies: Counter[str] = Counter(term for count in counts for term in count)
    average: float = sum(count.total() for count in counts) / len(counts)
    print(f"开始嵌入 {len(texts)} 段 Wiki 和 {len(pending)} 题", flush=True)
    cache: Path = path.with_name("vectors.json")
    if cache.exists():
        cached: dict[str, object] = cast(dict[str, object], read(cache))
        if cached["settings"] != settings:
            raise ValueError("向量缓存配置不一致")
        vectors: list[list[float]] = cast(list[list[float]], cached["vectors"])
    else:
        vectors = embed(url, texts)
        save_progress(cache, {"settings": settings, "vectors": vectors})
    queries: list[str] = list(dict.fromkeys(
        "\n".join(case["turns"][:end]) for case in pending.values() for end in range(1, len(case["turns"]) + 1)
    ))
    indexed: dict[str, list[float]] = dict(zip(
        queries, embed(url, [QUERY_INSTRUCTION + query for query in queries]), strict=True
    ))
    print(f"完成嵌入，开始检索及问答，共 {len(queries)} 个查询", flush=True)

    def execute(case: AuditCase) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for end in range(1, len(case["turns"]) + 1):
            query: str = "\n".join(case["turns"][:end])
            lexical: list[float] = bm25(query, counts, frequencies, average)
            semantic: list[float] = [_similarity(indexed[query], vector) for vector in vectors]
            ranked: list[dict[str, object]] = rank_passages(chunks, lexical, semantic)
            filtered = score_passages(
                {"question": query, "as_of": case["day"], "evidence": ranked, "answer": "", "citations": []}, url
            )
            answer = generate(query, case["day"], filtered["evidence"],
                              "当前检索结果缺少可支持答复的政策依据。", url)
            rows.append({"query": query, "ranked": ranked, "grades": filtered["grades"],
                         "evidence": filtered["evidence"], "item": wiki_item(filtered), **answer})
        return rows

    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(execute, case): key for key, case in pending.items()}
        for job in as_completed(jobs):
            key: str = jobs[job]
            try:
                results[key] = job.result()
            except (OSError, ValueError, RuntimeError) as error:
                errors[key] = f"{type(error).__name__}: {error}"
                print(f"{key} 运行错误 {errors[key]}", flush=True)
            save_progress(path, record)
            if len(results) % 10 == 0 or len(results) == len(suite):
                print(f"已保存 {len(results)}/{len(suite)}，运行错误 {len(errors)}", flush=True)
    save_progress(path.with_name("runtime-errors.json"), errors)
    if errors:
        raise RuntimeError(f"{len(errors)} 题需重试，详见 runtime-errors.json")


if __name__ == "__main__":
    root: Path = Path.cwd()
    field: Path = root / "evaluation"
    run(load_suite(field), root, Path(__file__).with_name("live.json"), OLLAMA_URL)
