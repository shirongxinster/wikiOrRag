from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from math import comb
from pathlib import Path
from statistics import mean
from typing import TypedDict, cast

from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import ROOT, Case, Grade, Reply
from scripts.evaluate_jev_continuous import DecisionUsage, Evidence
from scripts.evaluate_traditional_jev import save_progress

ROUTES: dict[str, str] = {"fusion": "Fusion 原序", "ordinal": "Jev 三档", "continuous": "Jev 连续分数"}
LABELS: dict[str, str] = {"pass": "通过", "partial": "部分正确", "fail": "错误", "review": "待复核"}


class Trial(TypedDict):
    case: Case
    grades: dict[str, Grade]
    answers: dict[str, Answer]
    evidence: dict[str, Evidence]
    jev_calls: dict[str, DecisionUsage]
    calls: dict[str, Reply]
    ordinal_grades: dict[str, str | None]
    continuous_scores: dict[str, float]


def identity(passage: dict[str, object]) -> tuple[object, object, object]:
    return passage["条款"], passage["片段偏移"], passage["text"]


def summarize(rows: dict[str, Trial], route: str) -> dict[str, object]:
    grades: Counter[str] = Counter(result["grades"][route]["grade"] for result in rows.values())
    gained: list[str] = [k for k, row in rows.items() if row["grades"]["fusion"]["grade"] != "pass"
                         and row["grades"][route]["grade"] == "pass"]
    lost: list[str] = [k for k, row in rows.items() if row["grades"]["fusion"]["grade"] == "pass"
                       and row["grades"][route]["grade"] != "pass"]
    new_fail: list[str] = [k for k, row in rows.items() if row["grades"]["fusion"]["grade"] != "fail"
                            and row["grades"][route]["grade"] == "fail"]
    decisions: list[DecisionUsage] = [r["jev_calls"][route] for r in rows.values() if route in r["jev_calls"]]
    costs: list[float] = [value for d in decisions if isinstance(value := d["usage"].get("cost"), (float, int))]
    total_disagreements: int = len(gained) + len(lost)
    p_value: float = min(1.0, 2 * sum(comb(total_disagreements, i)
        for i in range(min(len(gained), len(lost)) + 1)) / 2 ** total_disagreements)
    changed_first: int = sum(identity(row["evidence"][route][0]) != identity(row["evidence"]["fusion"][0])
                             for row in rows.values())
    return {"grades": grades, "gained": gained, "lost": lost, "new_fail": new_fail, "paired_p": p_value,
            "jev_total_cost_usd": sum(costs), "cost_coverage": len(costs),
            "jev_mean_seconds": mean(d["seconds"] for d in decisions) if decisions else 0.0,
            "different_first": changed_first,
            "different_order": sum(row["evidence"][route] != row["evidence"]["fusion"] for row in rows.values())}


def render(directory: Path, rows: dict[str, Trial]) -> None:
    heads: list[str] = []
    for route, title in ROUTES.items():
        passed: int = sum(row["grades"][route]["grade"] == "pass" for row in rows.values())
        heads.append(f"<th>{title}<small>{passed}/{len(rows)}</small></th>")
    payload: dict[str, dict[str, str]] = {}
    body: list[str] = []
    for identifier, row in rows.items():
        cells: list[str] = []
        marker: str = "correct"
        for route, title in ROUTES.items():
            grade: Grade = row["grades"][route]
            label: str = LABELS[grade["grade"]]
            css: str = grade["grade"] if grade["grade"] != "review" else "unrated"
            cell_id: str = f"{identifier}-{route}"
            payload[cell_id] = {"number": identifier, "route": title, "verdict": label,
                "question": row["case"]["question"], "date": row["case"]["as_of"], "gold": row["case"]["gold"],
                "answer": row["answers"][route]["answer"], "reason": grade["reason"]}
            cells.append(f'<td><button type="button" class="grade {css}" data-cell="{escape(cell_id)}">{label}</button></td>')
            if css != "pass":
                marker = "wrong"
        body.append(f'<tr data-result="{marker}"><th><a href="{escape(identifier)}.json">{escape(identifier)}</a></th>'
                    f'{"".join(cells)}</tr>')
    template: str = (ROOT / "scripts/evaluation_table.html").read_text(encoding="utf-8")
    output: str = (template.replace("<!-- CASE_TITLE --> 四路判分表", "Jev 连续分数排序对照")
        .replace("<!-- ROUTE_HEADERS -->", "".join(heads)).replace("<!-- SCORE_ROWS -->", "\n".join(body))
        .replace("<!-- CELL_DATA -->", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
        .replace('<dd id="answer"></dd>', '<dd id="answer"></dd><dt>判分理由</dt><dd id="reason"></dd>')
        .replace('["question", "date", "gold", "answer"]', '["question", "date", "gold", "answer", "reason"]'))
    (directory / "score-table.html").write_text(output, encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("cases", type=Path)
    args: argparse.Namespace = parser.parse_args()
    cases: dict[str, Case] = json.loads(args.cases.read_bytes())
    rows: dict[str, Trial] = {identifier: json.loads((args.directory / f"{identifier}.json").read_bytes())
                              for identifier in cases}
    for row in rows.values():
        original: Counter[tuple[object, object, object]] = Counter(map(identity, row["evidence"]["fusion"]))
        if original.total() != 10 or any(Counter(map(identity, p)) != original for p in row["evidence"].values()):
            raise ValueError("三组未使用相同的十段证据")
    metrics: dict[str, dict[str, object]] = {route: summarize(rows, route) for route in ROUTES}
    initial: dict[str, dict[str, object]] = metrics
    reviewed_ids: list[str] = []
    for identifier, row in rows.items():
        review_path: Path = args.directory / "review" / f"{identifier}.json"
        if review_path.exists():
            review: dict[str, dict[str, Grade]] = json.loads(review_path.read_bytes())
            rows[identifier] = {**row, "grades": review["reviewed"]}
            reviewed_ids.append(identifier)
    metrics = {route: summarize(rows, route) for route in ROUTES}
    comparison: Counter[tuple[str, str]] = Counter((row["grades"]["ordinal"]["grade"],
        row["grades"]["continuous"]["grade"]) for row in rows.values())
    save_progress(args.directory / "summary.json", {"questions": len(rows), "routes": metrics,
        "initial_blind": initial, "reviewed_ids": reviewed_ids,
        "ordinal_vs_continuous": {"/".join(pair): size for pair, size in comparison.items()}})
    render(args.directory, rows)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
