from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path
from typing import TypedDict


ROUTES: dict[str, str] = {
    "source_wiki": "政策原文 Wiki",
    "knowledge_wiki": "结构化知识 Wiki",
    "traditional": "传统 RAG",
    "traditional_jev": "传统 RAG + Jev",
}
LABELS: dict[str, str] = {"pass": "通过", "partial": "部分正确", "fail": "错误", "unrated": "未判定"}


class Answer(TypedDict):
    answer: str


class ComparisonRow(TypedDict):
    question: str
    gold: str
    as_of: str
    deepseek: dict[str, Answer]
    grades: dict[str, dict[str, str | None]]


class CellDetail(TypedDict):
    number: str
    route: str
    verdict: str
    question: str
    gold: str
    answer: str
    date: str


def render_table(directory: Path) -> Path:
    manifest_path: Path = directory / "manifest.json"
    if not manifest_path.exists():
        manifest_path = directory.parent / "manifest.json"
    files: dict[str, str] = json.loads(manifest_path.read_bytes())["files"]
    rows: dict[str, ComparisonRow] = json.loads((directory / "comparison.json").read_bytes())
    if not rows or rows.keys() != files.keys():
        raise ValueError("评测题号与运行清单不一致")
    case_name: str = Path(json.loads(manifest_path.read_bytes())["source"]).stem
    counts: dict[str, Counter[str]] = {route: Counter() for route in ROUTES}
    cells: dict[str, CellDetail] = {}
    body: list[str] = []
    for case_id, number in sorted(files.items(), key=lambda entry: entry[1]):
        row: ComparisonRow = rows[case_id]
        grades: dict[str, str | None] = row["grades"].get("after", row["grades"].get("deepseek", {}))
        if grades.keys() != ROUTES.keys() or row["deepseek"].keys() != ROUTES.keys():
            raise ValueError(f"第 {number} 题缺少四路判分或答复")
        buttons: list[str] = []
        for route, title in ROUTES.items():
            grade: str = grades[route] or "unrated"
            verdict: str = LABELS[grade]
            counts[route][grade] += 1
            cell_id: str = f"{number}-{route}"
            cells[cell_id] = {"number": number, "route": title, "verdict": verdict, "question": row["question"],
                "gold": row["gold"], "answer": row["deepseek"][route]["answer"], "date": row["as_of"]}
            buttons.append(f'<td><button type="button" class="grade {grade}" data-cell="{cell_id}" '
                f'aria-label="{escape(f"第 {number} 题，{title}，{verdict}")}">{verdict}</button></td>')
        marker: str = "wrong" if any(value != "pass" for value in grades.values()) else "correct"
        body.append(f'<tr data-result="{marker}"><th scope="row">{escape(number)}</th>{"".join(buttons)}</tr>')
    heads: str = "".join(f'<th scope="col">{escape(title)}<small>{counts[route]["pass"]}/{len(rows)} · '
        f'{counts[route]["pass"] / len(rows):.0%}</small></th>' for route, title in ROUTES.items())
    payload: str = json.dumps(cells, ensure_ascii=False).replace("<", "\\u003c")
    template: str = Path(__file__).with_name("evaluation_table.html").read_text(encoding="utf-8")
    output: Path = directory / "score-table.html"
    replacements: dict[str, str] = {"CASE_TITLE": escape(case_name), "ROUTE_HEADERS": heads,
        "SCORE_ROWS": "\n".join(body), "CELL_DATA": payload}
    for name, value in replacements.items():
        template = template.replace(f"<!-- {name} -->", value, 1)
    output.write_text(template, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="生成可点击的四路判分表")
    parser.add_argument("directory", nargs="+", type=Path)
    args: argparse.Namespace = parser.parse_args()
    for path in args.directory:
        print(render_table(path))
