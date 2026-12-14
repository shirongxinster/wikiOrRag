from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import cast

from decisionrag.vectors import EMBEDDING_MODEL, _embed
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import MODEL, QUERY_PREFIX, Case, Grade, Reply, api_key, blind_grade_with_limit, generate
from scripts.evaluate_traditional_jev import BaselineAnswer, order_passages, passage_grades, save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, retrieve_candidates

DIRECTORY: Path = Path(__file__).resolve().parent
ROOT: Path = DIRECTORY.parents[1]
URL: str = "http://127.0.0.1:11435"


def scores(case: Case, evidence: list[dict[str, object]]) -> dict[int, str | None]:
    row: BaselineAnswer = {"question": case["question"], "as_of": case["as_of"],
                           "evidence": evidence, "answer": "", "citations": []}
    grades: dict[str, str | None] = passage_grades(row, URL)
    return {cast(int, passage["编号"]): grades[f"段落{position}"]
            for position, passage in enumerate(evidence, 1)}


def order(evidence: list[dict[str, object]],
          grades: dict[int, str | None]) -> list[dict[str, object]]:
    # 两组评分都映射回相同候选，评分相同时均使用融合顺序。
    mapped: dict[str, str | None] = {f"段落{position}": grades[cast(int, passage["编号"])]
                                     for position, passage in enumerate(evidence, 1)}
    return [{key: value for key, value in passage.items() if key != "候选编号"}
            for passage in order_passages(evidence, mapped)]


def evaluate(identifier: str, case: Case, candidates: list[dict[str, object]], key: str) -> dict[str, object]:
    original: list[dict[str, object]] = candidates[:10]
    # 逆序后使用相同编号规则，让 Jev 不会从原始编号看到融合排名。
    reversed_input: list[dict[str, object]] = [
        {**passage, "编号": position} for position, passage in enumerate(reversed(original), 1)
    ]
    forward: dict[int, str | None] = scores(case, original)
    reverse_position: dict[int, str | None] = scores(case, reversed_input)
    reverse: dict[int, str | None] = {position: reverse_position[len(original) + 1 - position]
                                      for position in forward}
    wide: dict[int, str | None] = scores(case, candidates)
    variants: dict[str, list[dict[str, object]]] = {
        "融合前十": original, "Jev重排前十": order(original, forward),
        "逆序输入Jev后重排": order(original, reverse),
        "Jev重排前二十后取十": order(candidates, wide)[:10],
    }
    answers: dict[str, Answer] = {}
    calls: dict[str, Reply] = {}
    representatives: dict[str, str] = {}
    for route, evidence in variants.items():
        representative: str = next((known for known in answers if variants[known] == evidence), route)
        if representative == route:
            answers[route], calls[route] = generate(case, evidence, key)
        representatives[route] = representative
    judge_case: Case = {**case, "source": candidates}
    try:
        grades: dict[str, Grade] = blind_grade_with_limit(identifier, judge_case, answers, key, 5500)
    except json.JSONDecodeError:
        grades = blind_grade_with_limit(identifier, judge_case, answers, key, 11000)
    return {"case": case, "candidates": candidates, "forward": forward, "reverse": reverse, "wide": wide,
            "evidence": variants, "calls": calls,
            "answers": {route: answers[name] for route, name in representatives.items()},
            "grades": {route: grades[name] for route, name in representatives.items()}}


def main() -> None:
    previous: Path = DIRECTORY.parent / "2026-12-13-jev-paired"
    prior: dict[str, Case] = json.loads((previous / "holdout.json").read_bytes())
    diagnostic: dict[str, Case] = json.loads((previous / "diagnostic.json").read_bytes())
    ids: tuple[str, ...] = ("E2054", "E2394", "E2402", "E1921", "E1956", "E2413", "E2334", "E2449", "E2237")
    cases: dict[str, Case] = {identifier: prior[identifier] for identifier in ids}
    cases["case06-0013"] = diagnostic["case06-0013"]
    cases["E2394"] = {**cases["E2394"], "question": "我本人到柜台办住房公积金异地转入长春，需要带什么材料？",
                       "gold": "职工本人携带身份证和两份《住房公积金异地转移接续申请表》。"}
    cases["E2402"] = {**cases["E2402"], "gold": "按管理中心普通异地转入公开答复，长春个人账户连续正常缴存半年以上；原异地个人账户封存满半年以上并满足当地转出条件。"}
    save_progress(DIRECTORY / "manifest.json", {"cases": cases, "answer_model": MODEL, "reasoning_effort": "low",
        "corpus": {name: sha256((ROOT / "knowledge" / name).read_bytes()).hexdigest()
                   for name in ("documents.json", "clauses.json", "rules.json")}})
    pending: dict[str, Case] = {identifier: case for identifier, case in cases.items()
                              if not (DIRECTORY / f"{identifier}.json").exists()}
    if not pending:
        return
    key: str = api_key(Path("C:/Users/user/deepseek.txt"))
    index: SearchIndex = build_index(ROOT, URL)
    vectors: list[list[float]] = _embed(URL, EMBEDDING_MODEL,
                                        [QUERY_PREFIX + case["question"] for case in pending.values()])
    print(f"开始 {len(pending)} 题排序对照", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs: dict[Future[dict[str, object]], str] = {
            pool.submit(evaluate, identifier, case, retrieve_candidates(case["question"], vector, index, 20), key): identifier
            for (identifier, case), vector in zip(pending.items(), vectors, strict=True)
        }
        for future in as_completed(jobs):
            identifier = jobs[future]
            result: dict[str, object] = future.result()
            save_progress(DIRECTORY / f"{identifier}.json", result)
            print(identifier, result["grades"], flush=True)


if __name__ == "__main__":
    main()
