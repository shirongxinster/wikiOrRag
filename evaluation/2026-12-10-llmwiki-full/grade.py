from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

from decisionrag.jev import JEV_MODEL, Judgment, select_options
from decisionrag.vectors import OLLAMA_URL
from scripts.rerun_retrieval_comparison import _retry
from scripts.evaluate_traditional_jev import save_progress


ANSWER_OPTIONS: dict[str, str] = {
    "pass": "回答核心结论及全部必需条件、材料关系、数值和追问。相同意思可以换种说法。",
    "partial": "核心正确但缺少重要要点，或给了正确规则但未回答题目要求的计算值或结论。错误办理分支仅属附带且不改变核心结论。",
    "fail": "核心结论、期限、口径、金额或适用分支错误，或回避了可作答的问题。个人资格缺事实时擅自肯定也算失败。",
}
EVIDENCE_OPTIONS: dict[str, str] = {
    "full": "合起来足以答出全部核心政策要点，日期、地区和分支匹配。计算题只要求有适用规则公式，输入数值可来自题面。",
    "partial": "至少实质支持一个必要要点，但缺少核心条件、适用日期、分支或政策差异的依据。",
    "none": "没有对所问结论有实质支持的依据。仅同主题、不同日期或分支均不算支持。",
}
CITATION_OPTIONS: dict[str, str] = {
    "pass": "引用段落实质支持答复的关键政策断言，引用的段落均有对应关系。只作合理拒答或澄清且不陈述政策时可无引用。",
    "partial": "至少一项关键断言有引用支持，但存在其他无支持断言或无关引用。",
    "fail": "核心政策断言没有实际引用支持，或引用与核心结论相矛盾。只给编号不代表支持。",
}


def run(field: Path) -> None:
    live: dict[str, object] = json.loads((field / "live.json").read_text(encoding="utf-8"))
    cases: dict[str, dict[str, object]] = cast(dict[str, dict[str, object]], live["cases"])
    results: dict[str, list[dict[str, object]]] = cast(dict[str, list[dict[str, object]]], live["results"])
    judgments: list[Judgment] = [
        {"key": "answer", "prompt": "按完整对话与标准核对答复。若标准明确要求首轮要点，连同首轮核对。", "options": ANSWER_OPTIONS},
        {"key": "retrieval", "prompt": "只查候选段落足不足以支持末轮标准答案。", "options": EVIDENCE_OPTIONS},
        {"key": "filtered", "prompt": "只查标出的 Jev 保留段号足不足以支持末轮标准答案。", "options": EVIDENCE_OPTIONS},
        {"key": "citation", "prompt": "按标出的实际引用候选段号，核对末轮答复的每一项关键政策断言。", "options": CITATION_OPTIONS},
    ]

    def judge(key: str) -> dict[str, str | None]:
        case: dict[str, object] = cases[key]
        rows: list[dict[str, object]] = results[key]
        last: dict[str, object] = rows[-1]
        ranked: list[dict[str, object]] = cast(list[dict[str, object]], last["ranked"])
        kept: list[dict[str, object]] = cast(list[dict[str, object]], last["evidence"])
        numbers: list[int] = cast(list[int], last["citations"])
        context: dict[str, str] = {
            "完整题面": str(last["query"]), "政策日期": str(case["day"]), "标准答案": str(case["gold"]),
            "各轮答复": json.dumps([row["answer"] for row in rows], ensure_ascii=False),
            "候选段落": json.dumps({entry["编号"]: entry["text"] for entry in ranked}, ensure_ascii=False),
            "Jev保留的候选段号": json.dumps([entry["候选编号"] for entry in kept]),
            "实际引用的候选段号": json.dumps([kept[number - 1]["候选编号"] for number in numbers]),
        }
        return _retry(lambda: select_options(judgments, context, OLLAMA_URL, JEV_MODEL))

    path: Path = field / "grades.json"
    grades: dict[str, dict[str, str | None]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    keys: list[str] = sorted(results.keys() - grades.keys())
    with ThreadPoolExecutor(max_workers=5) as pool:
        for key, evaluated in zip(keys, pool.map(judge, keys), strict=True):
            grades[key] = evaluated
            save_progress(path, grades)
    print(f"已判分 {len(grades)}/{len(results)}", flush=True)


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
