"""建立来源版 Wiki 的双路索引并运行客服对照。"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from decisionrag.jev import OPENROUTER_JEV_MODEL, _settings
from decisionrag.retrieval import _TOKENIZER
from decisionrag.vectors import EMBEDDING_MODEL, OLLAMA_URL, QUERY_INSTRUCTION, _model_digest
from scripts.evaluate_new_cases import embed, generate
from scripts.evaluate_rule_vectors import _similarity
from scripts.evaluate_traditional_jev import FilteredAnswer, save_progress, score_passages
from scripts.evaluate_traditional_rag import rank_passages
from scripts.evaluate_wiki_search import bm25
from scripts.rerun_retrieval_comparison import ANSWER_MODEL


ROOT: Path = Path(__file__).resolve().parents[1]
BASELINE: Path = ROOT / "evaluation/2026-12-10-llmwiki-full"
OUTPUT: Path = ROOT / "evaluation/2026-12-11-wiki5"
WIKI: Path = ROOT / "公积金政策Wiki"
SECTION: re.Pattern[str] = re.compile(
    r'^<a id="(cl-[^"]+)"></a>\n### ([^\n]+)\n(.*?)(?=^<a id="cl-|\Z)', re.M | re.S
)


class Source(TypedDict):
    id: str
    title: str
    doc_number: NotRequired[str | None]
    source: str
    published_at: str
    effective_at: str | None
    clause_ids: list[str]


class Case(TypedDict):
    group: str
    day: str
    turns: list[str]
    gold: str
    clauses: list[str]


class LexicalIndex(TypedDict):
    fingerprint: str
    ids: list[str]
    counts: list[dict[str, int]]
    frequencies: dict[str, int]
    average: float


class VectorIndex(TypedDict):
    fingerprint: str
    model: str
    digest: str
    vectors: list[list[float]]


def read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def wiki_passages(wiki: Path) -> list[dict[str, object]]:
    sources: list[Source] = cast(list[Source], read(wiki / "sources/来源清单.json"))
    passages: list[dict[str, object]] = []
    for source in sources:
        relative: Path = Path("pages") / Path(source["id"] + ".md")
        page: str = (wiki / relative).read_text(encoding="utf-8")
        sections: list[tuple[str, str, str]] = SECTION.findall(page)
        if [key for key, _, _ in sections] != source["clause_ids"]:
            raise ValueError(f"来源清单与 Wiki 页的条款不一致：{relative}")
        for key, heading, rendered in sections:
            notes: list[str] = [line for line in rendered.splitlines() if line.startswith("适用说明：")]
            body: str = "\n".join(
                line for line in rendered.strip().splitlines()
                if not line.startswith(("来源文件：", "字符位置：", "适用说明："))
            ).strip()
            heading = heading.rsplit(" · ", 1)[0]
            locator: str = f"{WIKI.name}/{relative.as_posix()}#{key}"
            for offset in range(0, len(body), 480):
                passages.append({
                    "段落": f"{key}:{offset}", "条款": key, "Wiki出处": locator,
                    "归档HTML": source["source"], "文号": source.get("doc_number"), "公布日期": source["published_at"],
                    "施行日期": source["effective_at"],
                    "text": "\n".join((source["title"], heading, *notes, body[offset:offset + 520])),
                })
                if offset + 520 >= len(body):
                    break
    return passages


def build_indexes(passages: list[dict[str, object]], url: str, output: Path) -> tuple[LexicalIndex, VectorIndex]:
    fingerprint: str = sha256(json.dumps(passages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    texts: list[str] = [cast(str, passage["text"]) for passage in passages]
    counts: list[Counter[str]] = [
        Counter(token for token in _TOKENIZER.lcut(body) if len(token) >= 2 and token.isalnum()) for body in texts
    ]
    lexical: LexicalIndex = {
        "fingerprint": fingerprint, "ids": [cast(str, passage["段落"]) for passage in passages],
        "counts": counts, "frequencies": Counter(term for count in counts for term in count),
        "average": sum(count.total() for count in counts) / len(counts),
    }
    save_progress(output / "bm25.json", dict(lexical))
    digest: str = _model_digest(url, EMBEDDING_MODEL)
    path: Path = output / "vectors.json"
    if path.exists():
        cached: VectorIndex = cast(VectorIndex, read(path))
        if (cached["fingerprint"], cached["model"], cached["digest"], len(cached["vectors"])) == (
            fingerprint, EMBEDDING_MODEL, digest, len(texts)
        ):
            return lexical, cached
    vectors: VectorIndex = {
        "fingerprint": fingerprint, "model": EMBEDDING_MODEL, "digest": digest, "vectors": embed(url, texts),
    }
    save_progress(path, dict(vectors))
    return lexical, vectors


def search(question: str, vector: list[float], passages: list[dict[str, object]],
           index: LexicalIndex, vectors: VectorIndex) -> tuple[list[dict[str, object]], dict[str, object]]:
    lexical: list[float] = bm25(question, [Counter(row) for row in index["counts"]],
                               Counter(index["frequencies"]), index["average"])
    semantic: list[float] = [_similarity(vector, candidate) for candidate in vectors["vectors"]]
    trace: dict[str, object] = {
        name: [{"段落": index["ids"][pos], "score": values[pos]} for pos in positions[:10]]
        for name, values, positions in (
            ("bm25", lexical, sorted((pos for pos, score in enumerate(lexical) if score > 0),
                                     key=lambda pos: (-lexical[pos], pos))),
            ("vector", semantic, sorted(range(len(semantic)), key=lambda pos: (-semantic[pos], pos))),
        )
    }
    return rank_passages(passages, lexical, semantic), trace


def run_case(case: Case, query_vectors: dict[str, list[float]], passages: list[dict[str, object]],
             index: LexicalIndex, vectors: VectorIndex, url: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for end in range(1, len(case["turns"]) + 1):
        query: str = "\n".join(case["turns"][:end])
        ranked, trace = search(query, query_vectors[query], passages, index, vectors)
        filtered: FilteredAnswer = score_passages(
            {"question": query, "as_of": case["day"], "evidence": ranked, "answer": "", "citations": []}, url
        )
        answer = generate(query, case["day"], filtered["evidence"], "当前检索结果缺少可支持答复的政策依据。", url)
        rows.append({"query": query, "retrieval": trace, "ranked": ranked, "grades": filtered["grades"],
                     "evidence": filtered["evidence"], **answer})
    return rows


def evaluate(output: Path, url: str, workers: int, selected: list[str]) -> None:
    if _settings()["DECISIONRAG_JEV_PROVIDER"] != "openrouter":
        raise ValueError("本次对照使用旧实验相同的 OpenRouter Jev")
    baseline: dict[str, object] = cast(dict[str, object], read(BASELINE / "live.json"))
    cases: dict[str, Case] = cast(dict[str, Case], baseline["cases"])
    if set(selected) - cases.keys():
        raise ValueError(f"题号不存在：{set(selected) - cases.keys()}")
    output.mkdir(parents=True, exist_ok=True)
    passages: list[dict[str, object]] = wiki_passages(WIKI)
    index, vectors = build_indexes(passages, url, output)
    print(f"索引已建立，{len(passages)} 个段落", flush=True)
    settings: dict[str, object] = {
        "route": "wiki5", "wiki_sha256": index["fingerprint"], "ollama_url": url, "jev": OPENROUTER_JEV_MODEL,
        "generation": ANSWER_MODEL, "embedding": EMBEDDING_MODEL, "embedding_digest": vectors["digest"],
        "indexed_passages": len(passages),
    }
    path: Path = output / "live.json"
    results: dict[str, list[dict[str, object]]] = {}
    if path.exists():
        previous: dict[str, object] = cast(dict[str, object], read(path))
        if previous["settings"] != settings or previous["cases"] != cases:
            raise ValueError("已有评测的知识版本、模型配置或题集发生变化")
        results = cast(dict[str, list[dict[str, object]]], previous["results"])
    pending: list[str] = [key for key in (selected or list(cases)) if key not in results]
    record: dict[str, object] = {"settings": settings, "cases": cases, "results": results}
    save_progress(path, record)
    if not pending:
        return
    queries: list[str] = list(dict.fromkeys(
        "\n".join(cases[key]["turns"][:end]) for key in pending for end in range(1, len(cases[key]["turns"]) + 1)
    ))
    query_vectors: dict[str, list[float]] = dict(zip(
        queries, embed(url, [QUERY_INSTRUCTION + query for query in queries]), strict=True
    ))
    error_path: Path = output / "runtime-errors.json"
    errors: dict[str, str] = cast(dict[str, str], read(error_path)) if error_path.exists() else {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs: dict[Future[list[dict[str, object]]], str] = {
            pool.submit(run_case, cases[key], query_vectors, passages, index, vectors, url): key for key in pending
        }
        for job in as_completed(jobs):
            key: str = jobs[job]
            try:
                results[key] = job.result()
            except (OSError, ValueError, RuntimeError) as error:
                errors[key] = f"{type(error).__name__}: {error}"
                print(f"{key} 运行错误 {errors[key]}", flush=True)
            else:
                errors.pop(key, None)
                save_progress(path, record)
                print(f"{key} 已保存 {len(results)}/{len(cases)}", flush=True)
            save_progress(error_path, dict(errors))
    if any(key in errors for key in pending):
        raise RuntimeError(f"评测存在运行错误，详见 {error_path}")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="来源版公积金 Wiki 客服评测")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--case", action="append", default=[])
    args: argparse.Namespace = parser.parse_args()
    evaluate(args.output, args.ollama_url, args.workers, args.case)


if __name__ == "__main__":
    main()
