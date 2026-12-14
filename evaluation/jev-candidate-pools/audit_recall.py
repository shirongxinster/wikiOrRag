from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TypedDict

from decisionrag.vectors import EMBEDDING_MODEL, _embed
from scripts.evaluate_jev_accuracy import QUERY_PREFIX, ROOT
from scripts.evaluate_jev_candidate_pools import ANSWER_SIZE, URL, candidate_pools
from scripts.evaluate_jev_continuous import Evidence
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index


class ArchivedCase(TypedDict):
    question: str
    clause: str


def main() -> None:
    split: Path = ROOT / "evaluation/2026-12-10-rule-coverage/splits-10"
    cases: dict[str, ArchivedCase] = {}
    for path in sorted(split.glob("cases-[0-9][0-9].json")):
        batch: dict[str, ArchivedCase] = json.loads(path.read_bytes())
        for number, case in enumerate(batch.values(), 1):
            if (path.stem, number) != ("cases-07", 19):
                cases[f"{path.stem}-{number:04}"] = case
    if len(cases) != 492:
        raise ValueError(f"历史题数量异常：{len(cases)}")
    index: SearchIndex = build_index(ROOT, URL)
    archive_ids: set[object] = {p["条款"] for p in index["passages"]}
    counts: Counter[str] = Counter()
    rows: dict[str, dict[str, object]] = {}
    ids: list[str] = list(cases)
    for start in range(0, len(ids), 24):
        part: list[str] = ids[start:start + 24]
        vectors: list[list[float]] = _embed(URL, EMBEDDING_MODEL,
            [QUERY_PREFIX + cases[i]["question"] for i in part])
        for identifier, vector in zip(part, vectors, strict=True):
            case: ArchivedCase = cases[identifier]
            candidate: dict[str, Evidence] = candidate_pools(case["question"], vector, index)
            routes: dict[str, Evidence] = {"fusion10": candidate["fusion_jev"][:ANSWER_SIZE], **candidate}
            hits: dict[str, int | None] = {route: next(
                (i for i, p in enumerate(pool, 1) if p["条款"] == case["clause"]), None)
                for route, pool in routes.items()}
            counts.update(route for route, rank in hits.items() if rank is not None)
            rows[identifier] = {"question": case["question"], "target": case["clause"],
                                "in_knowledge": case["clause"] in archive_ids, "ranks": hits}
    save_progress(Path(__file__).parent / "recall-492.json", {"questions": len(rows), "hits": dict(counts), "rows": rows})
    print(f"历史 {len(rows)} 题标注条款召回", dict(counts), flush=True)


if __name__ == "__main__":
    main()
