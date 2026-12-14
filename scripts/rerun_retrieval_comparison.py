from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, TypeVar, TypedDict, cast
from urllib.error import HTTPError, URLError

from decisionrag.dialogue import Dialogue, continue_dialogue, open_dialogue
from decisionrag.jev import JEV_MODEL, OPENROUTER_JEV_MODEL, _settings, select_item
from decisionrag.retrieval import _TOKENIZER, load_knowledge
from decisionrag.types import Candidate
from decisionrag.vectors import EMBEDDING_MODEL, OLLAMA_URL, QUERY_INSTRUCTION, _embed
from scripts.evaluate_final_answers import Answer, answer_from_evidence, wiki_evidence
from scripts.evaluate_rule_vectors import _similarity
from scripts.evaluate_wiki_search import Passage, best_items, bm25, fuse_hits, passages
from scripts.run_gjj_baseline import Cases

_T = TypeVar("_T")
ANSWER_MODEL: str = "qwen3.5:27b-q4_K_M"
DAY: str = "2026-12-08"


class Case(TypedDict):
    key: str
    dataset: str
    case: dict[str, object]
    turns: list[str]


class WikiTurn(TypedDict):
    item: str | None
    candidates: list[str]
    evidence: list[dict[str, object]]


def _retry(call: Callable[[], _T]) -> _T:
    for attempt in range(3):
        try:
            return call()
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("重试次数已耗尽")


def _case(dataset: str, case: dict[str, object], turns: list[str]) -> Case:
    return {"key": f"{dataset}/{case['id']}", "dataset": dataset, "case": case, "turns": turns}


def _load_cases(field: Path) -> list[Case]:
    cases: list[Case] = []
    for source in sorted(field.glob("公积金*题集.json")):
        data: Cases = cast(Cases, json.loads(source.read_text(encoding="utf-8")))
        if data["as_of"] != DAY:
            raise ValueError(f"评测日期不一致：{source.name}")
        cases.extend(_case(source.stem, dict(case), [case["question"]]) for case in data["single"])
        cases.extend(_case(source.stem, dict(conversation), [conversation["question"], *conversation["replies"]])
                     for conversation in data["dialogues"])
    for filename, dataset in (
        ("2026-12-09-rule-vector-new-cases.json", "38道自编题"),
        ("2026-12-09-openrouter-jev-comparison.json", "24道Excel题"),
        ("2026-12-09-wiki-vector-comparison.json", "定向复测"),
    ):
        data_raw: object = json.loads((field / filename).read_text(encoding="utf-8"))
        if dataset == "38道自编题":
            rows: list[dict[str, object]] = cast(list[dict[str, object]], data_raw)
        else:
            rows = cast(list[dict[str, object]], cast(dict[str, object], data_raw)["cases"])
        for row in rows:
            if dataset == "定向复测" and row["dataset"] != "targeted_regression":
                continue
            case: dict[str, object] = dict(cast(dict[str, object], row["case"])) if dataset == "24道Excel题" else {
                "id": row["id"], "question": row["question"], "item": row["expected"]
            }
            if dataset == "24道Excel题":
                case.update(item=row["expected_item"], scope=row["expected_scope"])
            cases.append(_case(dataset, case, [cast(str, case["question"])]))
    return cases


def _structured(root: Path, turns: list[str]) -> list[Dialogue]:
    state: Dialogue = _retry(lambda: open_dialogue(root, turns[0], {"as_of": DAY}, OLLAMA_URL, JEV_MODEL))
    states: list[Dialogue] = [state]
    for reply in turns[1:]:
        state = _retry(lambda: continue_dialogue(root, state, reply, OLLAMA_URL, JEV_MODEL))
        states.append(state)
    return states


def _write(path: Path, output: dict[str, object]) -> None:
    pending: Path = path.with_suffix(".tmp")
    pending.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    pending.replace(path)


def _rank(root: Path, cases: list[Case], output: dict[str, object], path: Path) -> None:
    rows: dict[str, dict[str, object]] = cast(dict[str, dict[str, object]], output["results"])
    pending: list[Case] = [case for case in cases if case["key"] not in rows]
    chunks: list[Passage] = [chunk for file in sorted((root / "knowledge/wiki").glob("*.md")) if file.stem != "index"
                             for chunk in passages(file)]
    items, _, _ = load_knowledge(root)
    labels: dict[str, Candidate] = {
        item["id"]: cast(Candidate, {"item_id": item["id"], "name": item["name"],
                                    "intent_description": item.get("intent_description", item["description"])})
        for item in items
    }
    counts: list[Counter[str]] = [Counter(token for token in _TOKENIZER.lcut(chunk["text"])
                                          if len(token) >= 2 and token.isalnum()) for chunk in chunks]
    freq: Counter[str] = Counter(term for count in counts for term in count)
    average: float = sum(count.total() for count in counts) / len(counts)
    texts: list[str] = [chunk["text"] for chunk in chunks]
    queries: list[str] = list(dict.fromkeys("\n".join(case["turns"][:end])
                         for case in pending for end in range(1, len(case["turns"]) + 1)))
    vectors: list[list[float]] = [vector for start in range(0, len(texts), 24)
                                   for vector in _embed(OLLAMA_URL, EMBEDDING_MODEL, texts[start:start + 24])]
    query_vectors: list[list[float]] = [
        vector for start in range(0, len(queries), 24)
        for vector in _embed(OLLAMA_URL, EMBEDDING_MODEL, [QUERY_INSTRUCTION + q for q in queries[start:start + 24]])
    ]
    query_index: dict[str, list[float]] = dict(zip(queries, query_vectors, strict=True))

    def both(case: Case) -> tuple[str, dict[str, object]]:
        wiki: list[WikiTurn] = []
        for end in range(1, len(case["turns"]) + 1):
            query: str = "\n".join(case["turns"][:end])
            scores: list[float] = bm25(query, counts, freq, average)
            vector: list[float] = [_similarity(query_index[query], value) for value in vectors]
            ids: list[str] = fuse_hits([hit for hit in best_items(chunks, scores) if hit["score"] > 0],
                                       best_items(chunks, vector))
            item: str | None = _retry(lambda: select_item(query, [labels[key] for key in ids], OLLAMA_URL, JEV_MODEL))
            evidence: list[dict[str, object]] = wiki_evidence(item, chunks, scores, vector) if item else []
            wiki.append({"item": item, "candidates": ids, "evidence": evidence})
        return case["key"], {**case, "wiki_turns": wiki, "structured_turns": _structured(root, case["turns"])}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, row in pool.map(both, pending):
            rows[key] = row
            _write(path, output)
            if len(rows) % 10 == 0:
                print(f"召回与结构化答复 {len(rows)}/{len(cases)}", flush=True)


def _generate(rows: dict[str, dict[str, object]], output: dict[str, object], path: Path) -> None:
    for index, row in enumerate(rows.values(), 1):
        if "wiki_answers" in row:
            continue
        turns: list[str] = cast(list[str], row["turns"])
        wiki_turns: list[WikiTurn] = cast(list[WikiTurn], row["wiki_turns"])
        generated: list[Answer] = []
        for end, turn in enumerate(wiki_turns, 1):
            query: str = "\n".join(turns[:end])
            generated.append(_retry(lambda: answer_from_evidence(query, DAY, turn["evidence"], ANSWER_MODEL))
                             if turn["evidence"] else {"answer": "请补充您要咨询的公积金业务，我暂时无法确定对应事项。",
                                                       "citations": []})
        row["wiki_answers"] = generated
        _write(path, output)
        if index % 10 == 0:
            print(f"Wiki 答复 {index}/{len(rows)}", flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("rank", "generate"))
    args: argparse.Namespace = parser.parse_args()
    root: Path = Path(__file__).resolve().parents[1]
    field: Path = root / "evaluation"
    cases: list[Case] = _load_cases(field)
    assert len(cases) == len({case["key"] for case in cases})
    if _settings()["DECISIONRAG_JEV_PROVIDER"] != "openrouter":
        raise ValueError("本轮对照需要 OpenRouter Jev")
    path: Path = field / "2026-12-09-latest-routes-comparison.json"
    output: dict[str, object] = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "as_of": DAY, "jev_model": OPENROUTER_JEV_MODEL, "wiki_answer_model": ANSWER_MODEL, "results": {}
    })
    if args.phase == "rank":
        _rank(root, cases, output, path)
    else:
        rows: dict[str, dict[str, object]] = cast(dict[str, dict[str, object]], output["results"])
        if set(rows) != {case["key"] for case in cases}:
            raise ValueError("召回阶段尚未覆盖全部题目")
        _generate(rows, output, path)


if __name__ == "__main__":
    main()
