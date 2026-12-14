from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import TypedDict, cast

from decisionrag.dialogue import Dialogue, open_dialogue
from decisionrag.jev import JEV_MODEL, select_item
from decisionrag.material_checklist import ChecklistAnswer, checked_material_answer
from decisionrag.retrieval import _RRF_OFFSET, _TOKENIZER
from decisionrag.types import Candidate, Item
from decisionrag.vectors import EMBEDDING_MODEL, OLLAMA_URL, QUERY_INSTRUCTION, _embed, _request
from scripts.evaluate_rule_vectors import _similarity
from scripts.evaluate_wiki_search import Passage, best_items, bm25, fuse_hits, passages
from scripts.run_gjj_baseline import Cases, Question

ANSWER_MODEL: str = "qwen3:14b"


class Answer(TypedDict):
    answer: str
    citations: list[int]


def answer_from_evidence(question: str, day: str, evidence: list[dict[str, object]], model: str) -> Answer:
    return answer_at_url(question, day, evidence, model, OLLAMA_URL)


def answer_at_url(question: str, day: str, evidence: list[dict[str, object]], model: str, url: str) -> Answer:
    checklist: ChecklistAnswer | None = checked_material_answer(question, day, evidence)
    if checklist is not None:
        return {"answer": checklist["answer"], "citations": checklist["citations"]}
    response: dict[str, object] = _request(url, "/api/chat", answer_request(question, day, evidence, model))
    message: dict[str, str] = cast(dict[str, str], response["message"])
    return parse_answer(message["content"], len(evidence))


def answer_request(question: str, day: str, evidence: list[dict[str, object]], model: str) -> dict[str, object]:
    return {
        "model": model, "stream": False, "think": False,
        "options": {"temperature": 0, "seed": 19, "num_ctx": 8192},
        "format": {"type": "object", "required": ["answer", "citations"], "properties": {
            "answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "integer"}}}},
        "messages": [
            {"role": "system", "content": "你是长春公积金客服。根据证据直接回答，并严格遵守用户指定的答复范围。"
             "题面限定只问增补材料时，只列适用的增补材料和必要条件，省略基础清单。"
             "根据证据的上下文理解适用对象和条件。引用某个分支的结论时，一并写明决定该结论是否适用的条件。若条文中的“他人”“其他情形”等用语承接前文，在答复中明确它指哪些对象或情形。"
             "题面已经明确决定结论的条件时，只回答适用的分支。"
             "题面未明确该条件，且证据对不同条件给出不同结论时，按条件分别给出与问题直接相关的结论。"
             "适用日期和政策范围必须一致。若两份政策口径不同，交代差异，不能确定时提示核查。"
             "个人资格或额度缺必要事实时，说明条件并追问。不要假定用户具备条件。"
             "证据没写的要求不要补造。citations 只填实质支持答复的证据编号。"
             + ("保留结构化决策中适用的额度上限、事实和政策冲突。"
                "用户只问一般材料或政策时先回答该问题；若是个人申请且决策缺信息，明确追问。"
                if any(source.get("类型") == "结构化决策" for source in evidence) else "")},
            {"role": "user", "content": json.dumps(
                {"日期": day, "问题": question, "证据": evidence}, ensure_ascii=False)},
        ],
    }


def parse_answer(content: str, evidence_count: int) -> Answer:
    result: Answer = cast(Answer, json.loads(content))
    if not result["answer"].strip() or any(number < 1 or number > evidence_count for number in result["citations"]):
        raise ValueError("生成答复为空或引用编号超出证据范围")
    return result


def wiki_evidence(item_id: str, chunks: list[Passage], lexical: list[float],
                  vector: list[float]) -> list[dict[str, object]]:
    indices: list[int] = [index for index, chunk in enumerate(chunks) if chunk["item_id"] == item_id]
    fused: dict[int, float] = {}
    for scores in (lexical, vector):
        for rank, index in enumerate(sorted(indices, key=lambda index: (-scores[index], index)), 1):
            fused[index] = fused.get(index, 0.0) + 1 / (_RRF_OFFSET + rank)
    ranked: list[int] = sorted(fused, key=lambda index: (-fused[index], index))[:10]
    return [{"编号": number, **chunks[index]} for number, index in enumerate(ranked, 1)]


def read_cases(root: Path) -> tuple[str, list[Question]]:
    field: Path = root / "evaluation"
    fifth: Cases = cast(Cases, json.loads((field / "公积金第五轮题集.json").read_text(encoding="utf-8")))
    first: Cases = cast(Cases, json.loads((field / "公积金首轮题集.json").read_text(encoding="utf-8")))
    if first["as_of"] != fifth["as_of"]:
        raise ValueError("两批评测题的政策参考日期不一致")
    extras: set[str] = {"E1939", "E2353", "S1", "S3", "E2281"}
    return fifth["as_of"], [*fifth["single"], *(case for case in first["single"] if case["id"] in extras)]


def main() -> None:
    parser = argparse.ArgumentParser(description="评测 Wiki、结构化知识与合并答复")
    parser.add_argument("stage", choices=("baseline", "combined"))
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--answer-model", default=ANSWER_MODEL)
    args = parser.parse_args()
    root: Path = Path(__file__).resolve().parents[1]
    day: str
    cases: list[Question]
    if args.cases is None:
        day, cases = read_cases(root)
    else:
        supplied: Cases = cast(Cases, json.loads(args.cases.read_text(encoding="utf-8")))
        day, cases = supplied["as_of"], supplied["single"]
    model: str = args.answer_model
    wiki_dir: Path = root / "knowledge/wiki"
    chunks: list[Passage] = [chunk for page in sorted(wiki_dir.glob("*.md")) if page.stem != "index"
                             for chunk in passages(page)]
    items: list[Item] = cast(list[Item], json.loads((root / "knowledge/items.json").read_text(encoding="utf-8")))
    labels: dict[str, Candidate] = {
        item["id"]: cast(Candidate, {"item_id": item["id"], "name": item["name"],
                                    "intent_description": item.get("intent_description", item["description"])})
        for item in items
    }
    counts: list[Counter[str]] = [Counter(token for token in _TOKENIZER.lcut(chunk["text"])
                                          if len(token) >= 2 and token.isalnum()) for chunk in chunks]
    frequencies: Counter[str] = Counter(term for count in counts for term in count)
    average: float = sum(count.total() for count in counts) / len(counts)
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), 24):
        vectors.extend(_embed(OLLAMA_URL, EMBEDDING_MODEL, [chunk["text"] for chunk in chunks[start:start + 24]]))
    queries: list[list[float]] = _embed(OLLAMA_URL, EMBEDDING_MODEL,
                                        [QUERY_INSTRUCTION + case["question"] for case in cases])
    baseline: Path = root / "evaluation/2026-12-09-final-answer-comparison.json"
    output: Path = args.output or (root / "evaluation/2026-12-09-combined-answer-comparison.json"
                                  if args.stage == "combined" else baseline)
    baseline_rows: list[dict[str, object]] = (cast(list[dict[str, object]],
        json.loads(baseline.read_text(encoding="utf-8"))["cases"]) if args.stage == "combined" else [{} for _ in cases])
    rows: list[dict[str, object]] = []
    for case, query, baseline_row in zip(cases, queries, baseline_rows, strict=True):
        question: str = case["question"]
        lexical: list[float] = bm25(question, counts, frequencies, average)
        vector: list[float] = [_similarity(query, value) for value in vectors]
        if args.stage == "baseline":
            ranked: list[str] = fuse_hits([hit for hit in best_items(chunks, lexical) if hit["score"] > 0],
                                         best_items(chunks, vector))
            wiki_item: str | None = select_item(question, [labels[key] for key in ranked], OLLAMA_URL, JEV_MODEL)
            wiki_sources: list[dict[str, object]] = wiki_evidence(wiki_item, chunks, lexical, vector) if wiki_item else []
            wiki: Answer = (answer_from_evidence(question, day, wiki_sources, model) if wiki_sources
                            else {"answer": "请补充您要咨询的公积金业务，我暂时无法确定对应事项。", "citations": []})
            rows.append({"case": case, "wiki": wiki, "wiki_item": wiki_item, "wiki_candidates": ranked,
                         "wiki_evidence": wiki_sources,
                         "structured": open_dialogue(root, question, {"as_of": day}, OLLAMA_URL, JEV_MODEL)})
            print(case["id"], flush=True)
            continue
        if case != baseline_row["case"]:
            raise ValueError("合并评测与基线题目不一致")
        structured: Dialogue = cast(Dialogue, baseline_row["structured"])
        decision = structured["decision"]
        item_id: str | None = decision["item_id"] or cast(str | None, baseline_row["wiki_item"])
        wiki_sources = wiki_evidence(item_id, chunks, lexical, vector) if item_id else []
        structured_sources: list[dict[str, object]] = []
        if decision["item_id"] == item_id and item_id is not None:
            structured_sources.append({"类型": "结构化决策", "状态": decision["status"],
                                       "答复": structured["reply"], "事实": decision["facts"],
                                       "待补属性": decision["missing_attributes"]})
            structured_sources.extend({"类型": "政策原文", "条款": entry["id"], "正文": entry["text"]}
                                      for entry in decision["evidence"][:4])
        evidence: list[dict[str, object]] = [
            {**source, "编号": number} for number, source in enumerate([*structured_sources, *wiki_sources], 1)]
        combined: Answer = (answer_from_evidence(question, day, evidence, model) if evidence
                            else {"answer": structured["reply"], "citations": []})
        rows.append({**baseline_row, "combined": combined, "combined_item": item_id, "combined_evidence": evidence})
        print(case["id"], flush=True)
    output.write_text(json.dumps({"as_of": day, "wiki_answer_model": model, "cases": rows},
                                 ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
