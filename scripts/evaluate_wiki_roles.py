from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.jev import JEV_MODEL
from decisionrag.retrieval import load_knowledge
from decisionrag.rules import active
from decisionrag.types import Rule
from decisionrag.vectors import EMBEDDING_MODEL, QUERY_INSTRUCTION
from governance.curate import PublishedRelation
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import (
    Case, Grade, MODEL, QUERY_PREFIX, Reply, api_key, blind_grade_with_limit, generate_with_limit,
)
from scripts.evaluate_new_cases import embed, expand_wiki_evidence, wiki_passages
from scripts.evaluate_traditional_jev import BaselineAnswer, filter_passages, order_passages, passage_grades, save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, retrieve
from scripts.evaluate_wiki5 import WIKI, build_indexes, read, search, wiki_passages as source_passages

ROOT: Path = Path(__file__).resolve().parents[1]
LIMIT: int = 14
Passage = dict[str, object]


class Pools(TypedDict):
    traditional: list[Passage]
    source: list[Passage]
    wiki: list[Passage]


def rule_ids(passage: Passage, locations: dict[tuple[str, int], str]) -> set[str]:
    sources: list[dict[str, object]] = cast(list[dict[str, object]], passage.get("Wiki出处", []))
    return {locations[key] for source in sources
            if (key := (cast(str, source["item_id"]), cast(int, source["line"]))) in locations}


def rule_locations(root: Path, rules: dict[str, Rule]) -> dict[tuple[str, int], str]:
    locations: dict[tuple[str, int], str] = {}
    for page in sorted((root / "knowledge/wiki").glob("*.md")):
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            identifier: str = line.rsplit(" · ", 1)[-1]
            if line.startswith("### ") and identifier in rules:
                locations[(page.stem, number)] = identifier
    return locations


def clause_ids(passage: Passage) -> set[str]:
    identifiers: set[str] = set(cast(list[str], passage.get("条款ID", [])))
    raw: object = passage.get("条款")
    if isinstance(raw, str):
        identifiers.add(raw)
    return identifiers


def linked_passages(ranked: list[Passage], chunks: list[Passage], locations: dict[tuple[str, int], str],
                    rules: dict[str, Rule], relations: list[PublishedRelation], day: str) -> list[Passage]:
    selected: set[str] = {key for passage in ranked for key in rule_ids(passage, locations) if active(rules[key], day)}
    matched: list[PublishedRelation] = [
        relation for relation in relations if relation["type"] == "适用边界"
        and selected.intersection((relation["subject"], relation["object"]))
        and all(active(rules[key], day) for key in (relation["subject"], relation["object"]))
    ]
    seen: set[str] = {cast(str, passage["text"]) for passage in ranked}
    clauses: set[str] = {key for relation in matched for key in relation["evidence_ids"]}
    endpoints: set[str] = {key for relation in matched for key in (relation["subject"], relation["object"])}
    related: list[Passage] = [passage for passage in chunks if passage["text"] not in seen
                             and rule_ids(passage, locations).intersection(endpoints)]
    included: set[str] = {key for passage in ranked for key in clause_ids(passage)}
    originals: list[Passage] = [passage for passage in chunks if passage["text"] not in seen
                               and clause_ids(passage).intersection(clauses - included)]
    return [*related, *originals]


def numbered(passages: list[Passage]) -> list[Passage]:
    return [{**passage, "编号": number} for number, passage in enumerate(passages[:LIMIT], 1)]


def supplement(ranked: list[Passage], extra: list[Passage]) -> list[Passage]:
    if not extra:
        return numbered(ranked)
    additions: list[Passage] = extra[:4]
    retained: int = LIMIT - len(additions)
    return numbered([*ranked[:retained], *additions])


def grade_answers(identifier: str, case: Case, answers: dict[str, Answer], key: str) -> dict[str, Grade]:
    try:
        return blind_grade_with_limit(identifier, case, answers, key, 14000)
    except (ValueError, KeyError, TypeError) as error:
        print(f"{identifier} 联合判分返回无效，按匿名单答重评：{error}", flush=True)
        try:
            return {route: blind_grade_with_limit(identifier, case, {route: answer}, key, 10000)[route]
                    for route, answer in answers.items()}
        except (ValueError, KeyError, TypeError) as retry_error:
            raise ValueError(f"{identifier} 匿名单答判分返回无效：{retry_error}") from retry_error


def evaluate(identifier: str, case: Case, pools: Pools, linked: list[Passage], url: str, key: str) -> dict[str, object]:
    wiki: list[Passage] = numbered(pools["wiki"])
    row: BaselineAnswer = {"question": case["question"], "as_of": case["as_of"],
                           "evidence": wiki, "answer": "", "citations": []}
    grades: dict[str, str | None] = passage_grades(row, url)
    source: list[Passage] = numbered(pools["source"])
    source_grades: dict[str, str | None] = passage_grades({**row, "evidence": source}, url)
    linked_wiki: list[Passage] = supplement(wiki, linked)
    covered: set[str] = {key for passage in linked_wiki for key in clause_ids(passage)}
    raw_extra: list[Passage] = [passage for passage in pools["traditional"]
                               if clause_ids(passage) - covered][:2]
    overflow: int = max(0, len(linked_wiki) + len(raw_extra) - LIMIT)
    hybrid: list[Passage] = numbered([*linked_wiki[:8 - overflow], *raw_extra, *linked_wiki[8:]])
    evidence: dict[str, list[Passage]] = {
        "traditional": numbered(pools["traditional"]), "source": source, "wiki": wiki,
        "source_filter": filter_passages(source, source_grades), "source_rerank": order_passages(source, source_grades),
        "wiki_filter": filter_passages(wiki, grades), "wiki_rerank": order_passages(wiki, grades),
        "wiki_links": linked_wiki, "wiki_hybrid": hybrid,
    }
    # 作答只接收实际顺序编号；原候选编号保存在 Jev 判定记录中。
    input_evidence: dict[str, list[Passage]] = {
        route: [{key: value for key, value in passage.items() if key != "候选编号"} for passage in passages]
        for route, passages in evidence.items()
    }
    answers: dict[str, Answer] = {}
    calls: dict[str, Reply] = {}
    retries: dict[str, str] = {}
    for route, passages in input_evidence.items():
        previous: str | None = next((name for name in answers if input_evidence[name] == passages), None)
        if previous is not None:
            answers[route] = answers[previous]
            if previous in calls:
                calls[route] = calls[previous]
        elif passages:
            try:
                answers[route], calls[route] = generate_with_limit(case, passages, key, 10000)
            except (ValueError, KeyError, TypeError) as error:
                retries[route] = f"{type(error).__name__}: {error}"
                try:
                    answers[route], calls[route] = generate_with_limit(case, passages, key, 10000)
                except (ValueError, KeyError, TypeError) as retry_error:
                    raise ValueError(f"{route} 作答返回无效：{retry_error}") from retry_error
        else:
            answers[route] = {"answer": "当前检索结果缺少可支持答复的政策依据。", "citations": []}
    unique: dict[str, Answer] = {}
    answer_route: dict[str, str] = {}
    for route, answer in answers.items():
        first: str = answer_route.setdefault(answer["answer"], route)
        unique[first] = answers[first]
    try:
        scores: dict[str, Grade] = grade_answers(identifier, case, unique, key)
    except (ValueError, KeyError, TypeError) as error:
        retries["grading"] = f"{type(error).__name__}: {error}"
        scores = {route: {"grade": "review", "reason": "自动判分返回无效，保留原答与证据供人工复核。"}
                  for route in unique}
    return {"case": case, "evidence": evidence, "jev_grades": grades, "source_jev_grades": source_grades,
            "linked": linked, "answers": answers, "retries": retries,
            "calls": calls, "grades": {route: scores[answer_route[answer["answer"]]] for route, answer in answers.items()}}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="事项 Wiki 治理与 Jev 角色配对评测")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--credential", type=Path, required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--workers", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)
    snapshot: list[Path] = [Path(__file__), args.cases, *sorted((ROOT / "knowledge").glob("*.json")),
                            *sorted((ROOT / "knowledge/wiki").glob("*.md")),
                            *sorted((WIKI / "pages").glob("*.md")), WIKI / "sources/来源清单.json",
                            *(ROOT / "scripts" / f"{name}.py" for name in
                              ("evaluate_jev_accuracy", "evaluate_traditional_jev", "evaluate_final_answers",
                               "evaluate_wiki5", "evaluate_new_cases", "evaluate_wiki_search", "evaluate_traditional_rag")),
                            ROOT / "decisionrag/jev.py"]
    manifest: dict[str, object] = {
        "answer": MODEL, "embedding": EMBEDDING_MODEL, "jev": JEV_MODEL, "limit": LIMIT,
        "files": {str(path.resolve()): sha256(path.read_bytes()).hexdigest() for path in snapshot},
    }
    if (out / "manifest.json").exists() and read(out / "manifest.json") != manifest:
        raise ValueError("题集、Wiki 或评测代码已变化，请使用新输出目录")
    save_progress(out / "manifest.json", manifest)
    cases: dict[str, Case] = {name: case for name, case in cast(dict[str, Case], read(args.cases)).items()
                              if not (out / f"{name}.json").exists()}
    if not cases:
        return
    key: str = api_key(args.credential)
    url: str = args.ollama_url
    _, all_rules, _ = load_knowledge(ROOT)
    rules: dict[str, Rule] = {rule["id"]: rule for rule in all_rules}
    locations: dict[tuple[str, int], str] = rule_locations(ROOT, rules)
    relations: list[PublishedRelation] = cast(list[PublishedRelation], read(ROOT / "knowledge/relations.json"))
    chunks: list[Passage] = [{**passage, "段落": f"wiki:{index}"}
                             for index, passage in enumerate(wiki_passages(ROOT))]
    sources: list[Passage] = source_passages(WIKI)
    for folder in ("wiki-index", "source-index"):
        (out / folder).mkdir(exist_ok=True)
    wiki_lex, wiki_vectors = build_indexes(chunks, url, out / "wiki-index")
    source_lex, source_vectors = build_indexes(sources, url, out / "source-index")
    traditional: SearchIndex = build_index(ROOT, url)
    questions: list[str] = [case["question"] for case in cases.values()]
    wiki_queries: list[list[float]] = embed(url, [QUERY_INSTRUCTION + question for question in questions])
    raw_queries: list[list[float]] = embed(url, [QUERY_PREFIX + question for question in questions])
    print(f"索引就绪，开始实跑 {len(cases)} 道题", flush=True)
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs: dict[Future[dict[str, object]], str] = {}
        for (name, case), wiki_query, raw_query in zip(cases.items(), wiki_queries, raw_queries, strict=True):
            question: str = case["question"]
            ranked, _ = search(question, wiki_query, chunks, wiki_lex, wiki_vectors)
            wiki: list[Passage] = expand_wiki_evidence(ranked, chunks)
            source, _ = search(question, wiki_query, sources, source_lex, source_vectors)
            pools: Pools = {"wiki": wiki, "source": source, "traditional": retrieve(question, raw_query, traditional)}
            linked: list[Passage] = linked_passages(wiki, chunks, locations, rules, relations, case["as_of"])
            jobs[pool.submit(evaluate, name, case, pools, linked, url, key)] = name
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                result: dict[str, object] = job.result()
                save_progress(out / f"{name}.json", result)
                grading_error: str | None = cast(dict[str, str], result["retries"]).get("grading")
                if grading_error:
                    raise ValueError(f"已保存原答和证据，自动判分需人工复核：{grading_error}")
                print(name, {route: grade["grade"] for route, grade in cast(dict[str, Grade], result["grades"]).items()},
                      flush=True)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                errors[name] = f"{type(error).__name__}: {error}"
                print(name, errors[name], flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} 道题未跑完，可用相同命令补跑")


if __name__ == "__main__":
    main()
