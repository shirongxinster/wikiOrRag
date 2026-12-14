"""按同题号比较两套 Wiki 的客服答复和证据。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TypedDict, cast

from scripts.evaluate_wiki5 import BASELINE, OUTPUT, Case, read


class Turn(TypedDict):
    answer: str
    citations: list[int]
    evidence: list[dict[str, object]]


class Run(TypedDict):
    cases: dict[str, Case]
    results: dict[str, list[Turn]]
    settings: dict[str, object]


Grade = dict[str, str | None]


def metrics(label: str, grades: dict[str, Grade], keys: list[str]) -> str:
    answer: Counter[str | None] = Counter(grades[key]["answer"] for key in keys)
    recall: int = sum(grades[key]["retrieval"] == "full" for key in keys)
    kept: int = sum(grades[key]["filtered"] == "full" for key in keys)
    cited: int = sum(grades[key]["citation"] == "pass" for key in keys)
    return (f"| {label} | {answer['pass']} | {answer['partial']} | {answer['fail']} | {answer[None]} | "
            f"{answer['pass'] / len(keys):.1%} | {recall} | {kept} | {cited} |")


def compact(text: str) -> str:
    return " ".join(text.split()).replace("|", "&#124;").replace("<", "&lt;").replace(">", "&gt;")


def compare(output: Path) -> None:
    old: Run = cast(Run, read(BASELINE / "live.json"))
    new: Run = cast(Run, read(output / "live.json"))
    old_grades: dict[str, Grade] = cast(dict[str, Grade], read(BASELINE / "grades.json"))
    overrides: dict[str, Grade] = cast(dict[str, Grade], read(BASELINE / "review-overrides.json"))
    reviewed: dict[str, Grade] = {key: grade | overrides.get(key, {}) for key, grade in old_grades.items()}
    fresh: dict[str, Grade] = cast(dict[str, Grade], read(output / "grades.json"))
    if new["cases"] != old["cases"] or not (
        new["cases"].keys() == new["results"].keys() == fresh.keys() == old_grades.keys()
    ):
        raise ValueError("两套 Wiki 的题集、答复或评分尚未对齐")
    keys: list[str] = list(old["cases"])
    turns: int = sum(len(rows) for rows in new["results"].values())
    stages: dict[str, str] = {"pass": "通过", "partial": "部分", "fail": "失败",
                              "full": "充分", "none": "无依据"}
    table: str = "| Wiki | 完整通过 | 部分通过 | 失败 | 未判定 | 严格通过率 | 候选充分 | 筛后充分 | 引用充分 |"
    separator: str = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines: list[str] = [
        "# 两套公积金 Wiki 同集客服对照", "",
        f"两套 Wiki 使用同一批 {len(keys)} 题、{turns} 轮和相同的逐题参考日。第五条路线索引来源版 Wiki 的 "
        f"{new['settings']['indexed_passages']} 个段落，分别进行 BM25 与向量召回，RRF 取前 10 段。"
        "Jev 保留直接依据和辅助依据，按分数降序交给 Qwen 作答。", "",
        f"两次使用同名模型 `{new['settings']['embedding']}`、`{new['settings']['jev']}` 和 "
        f"`{new['settings']['generation']}`。旧结果来自此前实跑。新 Wiki 的分段、来源与日期元数据"
        "随语料组织一起变化，属于整条路线对照。", "",
        "## 总体结果", "", table, separator,
        metrics("事项版 Wiki（Jev 初判）", old_grades, keys),
        metrics("事项版 Wiki（原报告人工校订后）", reviewed, keys),
        metrics("来源版 Wiki（Jev 初判）", fresh, keys),
        "", "回答判分按整题，证据与引用评分按末轮。两行 Jev 初判采用同一评审脚本。", "",
        "## 按题组比较 Jev 初判", "", table, separator,
    ]
    for group in dict.fromkeys(case["group"] for case in old["cases"].values()):
        subset: list[str] = [key for key in keys if old["cases"][key]["group"] == group]
        lines.extend((metrics(f"{group} · 事项版", old_grades, subset),
                      metrics(f"{group} · 来源版", fresh, subset)))
    lines.extend(("", "## 全部题目与答复", "",
                  "每行的两个等级来自同一自动评审；多轮题显示末轮答复，完整会话和候选在逐题记录中。",
                  "", "| 题号 | 预期 | 事项版等级 | 来源版等级 | 来源版候选 → 筛后 | 事项版末轮答复 | 来源版末轮答复 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"))
    for key in keys:
        previous: str | None = old_grades[key]["answer"]
        current: str | None = fresh[key]["answer"]
        recall: str | None = fresh[key]["retrieval"]
        filtered: str | None = fresh[key]["filtered"]
        lines.append(f"| {key} | {compact(old['cases'][key]['gold'])} | {stages.get(previous or '', '未判定')} | "
                     f"{stages.get(current or '', '未判定')} | {stages.get(recall or '', '未判定')} → "
                     f"{stages.get(filtered or '', '未判定')} | {compact(old['results'][key][-1]['answer'])} | "
                     f"{compact(new['results'][key][-1]['answer'])} |")
    lines.extend(("", "[新路线逐题记录](live.json) · [新路线判分](grades.json) · "
                  "[旧路线报告](../2026-12-10-llmwiki-full/report.md)", ""))
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    compare(OUTPUT)
