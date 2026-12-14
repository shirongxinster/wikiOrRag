from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import TypedDict, cast
from urllib.error import HTTPError, URLError

from decisionrag.jev import JEV_MODEL, _settings
from decisionrag.vectors import EMBEDDING_MODEL, _embed
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import MODEL, QUERY_PREFIX, ROOT, Case, Grade, Reply, api_key, generate_with_limit, request_model
from scripts.evaluate_jev_continuous import PROMPT, URL, DecisionUsage, Evidence, score_evidence
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, rank_candidates
from scripts.evaluate_wiki_search import bm25
from scripts.evaluate_rule_vectors import _similarity

POOL_SIZE: int = 20
ANSWER_SIZE: int = 10
ROUTES: dict[str, str] = {"fusion": "Fusion 前10",
    "fusion_jev": "Fusion 前20 + Jev 选10", "union_jev": "双路交替去重20 + Jev 选10"}
JUDGE: str = (
    "依据题面和适用政策原文独立评价匿名回答。参考答案用于定位题意，归档正文优先。"
    "仅对题目所问及会改变办理结果的条件评分，准确的额外说明不扣分。"
    "pass 表示完整正确，partial 表示核心正确但有实质漏项，fail 表示核心错误或误导办理。"
    "候选原文不足以验证参考答案、或无法确定适用口径时用 review，并写明缺少什么依据。"
    "评价等价内容应一致。只返回 JSON，以匿名编号为键，值含 grade 和 reason。"
)


class Prepared(TypedDict):
    case: Case
    pools: dict[str, Evidence]
    evidence: dict[str, Evidence]
    scores: dict[str, dict[str, float]]
    jev_calls: dict[str, DecisionUsage]


def identify(passage: dict[str, object]) -> tuple[str, int]:
    return cast(str, passage["条款"]), cast(int, passage["片段偏移"])


def numbered(evidence: Evidence) -> Evidence:
    return [{**passage, "编号": position} for position, passage in enumerate(evidence, 1)]


def candidate_pools(question: str, vector: list[float], index: SearchIndex) -> dict[str, Evidence]:
    lexical: list[float] = bm25(question, index["counts"], index["frequencies"], index["average"])
    semantic: list[float] = [_similarity(vector, candidate) for candidate in index["vectors"]]
    passages: Evidence = index["passages"]
    fusion: Evidence = rank_candidates(passages, lexical, semantic, POOL_SIZE)
    keywords: list[int] = sorted((i for i, score in enumerate(lexical) if score > 0), key=lambda i: (-lexical[i], i))
    vectors: list[int] = sorted(range(len(semantic)), key=lambda i: (-semantic[i], i))
    # 按各路名次交替取候选。重复片段只占一个位置，避免重复证据挤占预算。
    alternating: list[int] = [position for rank in range(POOL_SIZE)
                              for channel in (keywords, vectors) if rank < len(channel)
                              for position in [channel[rank]]]
    merged: list[int] = list(dict.fromkeys(alternating))[:POOL_SIZE]
    if len(merged) != POOL_SIZE:
        raise ValueError("两路无法填满共同候选预算")
    return {"fusion_jev": fusion, "union_jev": numbered([passages[i] for i in merged])}


def prepare(case: Case, pools: dict[str, Evidence], key: str) -> Prepared:
    evidence: dict[str, Evidence] = {"fusion": pools["fusion_jev"][:ANSWER_SIZE]}
    scores: dict[str, dict[str, float]] = {}
    calls: dict[str, DecisionUsage] = {}
    for route, pool in pools.items():
        # 两组都按条款和偏移呈现给 Jev，降低原排序位置的影响，同分用相同规则处理。
        ordered: Evidence = numbered(sorted(pool, key=identify))
        values, usage = score_evidence(case, ordered, key)
        order: list[int] = sorted(range(len(ordered)), key=lambda i: -values[f"段落{i + 1}"])
        evidence[route] = numbered([ordered[i] for i in order[:ANSWER_SIZE]])
        scores[route] = {f"{clause}@{offset}": values[f"段落{i}"] for i, p in enumerate(ordered, 1)
                         for clause, offset in [identify(p)]}
        calls[route] = usage
    return {"case": case, "pools": pools, "evidence": evidence, "scores": scores, "jev_calls": calls}


def judge(identifier: str, trace: Prepared, answers: dict[str, Answer], key: str) -> dict[str, Grade]:
    routes: list[str] = list(answers)
    Random(identifier).shuffle(routes)
    unique: dict[str, str] = {}
    labels: dict[str, str] = {}
    for route in routes:
        answer: str = answers[route]["answer"]
        label: str = next((i for i, text in unique.items() if text == answer), str(len(unique) + 1))
        unique[label] = answer
        labels[route] = label
    sources: dict[tuple[str, int], dict[str, object]] = {
        identify(p): {k: v for k, v in p.items() if k != "编号"}
        for pool in trace["pools"].values() for p in pool
    }
    case: Case = trace["case"]
    question: dict[str, object] = {"题面": case["question"], "日期": case["as_of"], "参考答案": case["gold"],
        "政策原文": [sources[i] for i in sorted(sources)], "匿名回答": unique}
    reply: Reply = request_model([{"role": "system", "content": JUDGE},
        {"role": "user", "content": json.dumps(question, ensure_ascii=False)}], key, 11000)
    grades: dict[str, Grade] = json.loads(reply["content"])
    if grades.keys() != unique.keys() or any(row["grade"] not in {"pass", "partial", "fail", "review"}
                                             or not row["reason"].strip() for row in grades.values()):
        raise ValueError("DeepSeek 判分响应无效")
    return {route: grades[labels[route]] for route in answers}


def evaluate(identifier: str, case: Case, pools: dict[str, Evidence], out: Path, key: str, jev_key: str) -> None:
    trace_file: Path = out / "retrieval" / f"{identifier}.json"
    trace: Prepared = json.loads(trace_file.read_bytes()) if trace_file.exists() else prepare(case, pools, jev_key)
    if not trace_file.exists():
        save_progress(trace_file, dict(trace))
    answers: dict[str, Answer] = {}
    calls: dict[str, Reply] = {}
    for route, evidence in trace["evidence"].items():
        duplicate: str | None = next((name for name in answers if trace["evidence"][name] == evidence), None)
        if duplicate is None:
            answers[route], calls[route] = generate_with_limit(case, evidence, key, 7000)
        else:
            answers[route] = answers[duplicate]
            calls[route] = calls[duplicate]
    grades: dict[str, Grade] = judge(identifier, trace, answers, key)
    save_progress(out / f"{identifier}.json", {**trace, "answers": answers, "calls": calls, "grades": grades})
    print(identifier, {route: score["grade"] for route, score in grades.items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="同预算比较融合与双路交替候选")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    cases: dict[str, Case] = json.loads(args.cases.read_bytes())
    out: Path = args.output
    (out / "retrieval").mkdir(parents=True, exist_ok=True)
    inputs: list[Path] = [*sorted((ROOT / "knowledge").glob("*.json")), Path(__file__),
        ROOT / "decisionrag/jev.py", ROOT / "scripts/evaluate_jev_continuous.py",
        ROOT / "scripts/evaluate_traditional_rag.py", ROOT / "scripts/evaluate_jev_accuracy.py",
        ROOT / "scripts/evaluate_final_answers.py"]
    manifest: dict[str, object] = {"cases_sha256": sha256(args.cases.read_bytes()).hexdigest(),
        "case_ids": list(cases), "pool_size": POOL_SIZE, "answer_size": ANSWER_SIZE, "routes": ROUTES,
        "model": MODEL, "effort": "low", "embedding": EMBEDDING_MODEL, "jev": JEV_MODEL, "prompt": PROMPT,
        "files": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in inputs}}
    path: Path = out / "manifest.json"
    if path.exists() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("当前配置与已冻结的运行清单不符")
    save_progress(path, manifest)
    pending: dict[str, Case] = {i: case for i, case in cases.items() if not (out / f"{i}.json").exists()}
    if not pending:
        return
    key: str = api_key(Path("C:/Users/user/deepseek.txt"))
    jev_key: str = _settings()["OPENROUTER_API_KEY"]
    index: SearchIndex = build_index(ROOT, URL)
    queries: list[str] = [QUERY_PREFIX + case["question"] for case in pending.values()]
    vectors: list[list[float]] = [vector for i in range(0, len(queries), 24)
                                  for vector in _embed(URL, EMBEDDING_MODEL, queries[i:i + 24])]
    print(f"已召回 {len(pending)} 题，开始固定预算对照", flush=True)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs: dict[Future[None], str] = {
            pool.submit(evaluate, i, case, candidate_pools(case["question"], vector, index), out, key, jev_key): i
            for (i, case), vector in zip(pending.items(), vectors, strict=True)}
        for future in as_completed(jobs):
            identifier: str = jobs[future]
            try:
                future.result()
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                errors[identifier] = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
                print(identifier, errors[identifier], flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 题待补跑")


if __name__ == "__main__":
    main()
