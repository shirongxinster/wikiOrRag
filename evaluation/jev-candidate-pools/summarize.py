from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean
from typing import TypedDict

from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import ROOT, Grade
from scripts.evaluate_jev_candidate_pools import ANSWER_SIZE, POOL_SIZE, ROUTES, Prepared, identify
from scripts.evaluate_traditional_jev import save_progress

LABELS: dict[str, str] = {"pass": "通过", "partial": "部分正确", "fail": "错误", "review": "待复核"}


class Trial(Prepared):
    answers: dict[str, Answer]
    grades: dict[str, Grade]


def introduced(trial: Trial, route: str, baseline: str) -> set[tuple[str, int]]:
    return {identify(p) for p in trial["evidence"][route]} - {identify(p) for p in trial["evidence"][baseline]}


def cited(trial: Trial, route: str) -> set[tuple[str, int]]:
    return {identify(trial["evidence"][route][i - 1]) for i in trial["answers"][route]["citations"]}


def summarize(rows: dict[str, Trial], route: str, baseline: str) -> dict[str, object]:
    totals: Counter[str] = Counter(row["grades"][route]["grade"] for row in rows.values())
    gained: list[str] = [i for i, row in rows.items()
                         if row["grades"][route]["grade"] == "pass" != row["grades"][baseline]["grade"]]
    lost: list[str] = [i for i, row in rows.items()
                       if row["grades"][baseline]["grade"] == "pass" != row["grades"][route]["grade"]]
    severe: list[str] = [i for i, row in rows.items()
                         if row["grades"][route]["grade"] == "fail" != row["grades"][baseline]["grade"]]
    calls: list[float] = [row["jev_calls"][route]["seconds"] for row in rows.values() if route in row["jev_calls"]]
    usage: list[float] = [float(cost) for row in rows.values() if route in row["jev_calls"]
                          if isinstance(cost := row["jev_calls"][route]["usage"].get("cost"), (int, float))]
    return {"grades": totals, "gained": gained, "lost": lost, "new_errors": severe,
            "changed_final_membership": sum(bool(introduced(row, route, baseline)) for row in rows.values()),
            "cited_new_evidence": [i for i, row in rows.items() if cited(row, route) & introduced(row, route, baseline)],
            "mean_jev_seconds": mean(calls) if calls else 0, "jev_cost_usd": sum(usage), "cost_coverage": len(usage)}


def render(directory: Path, rows: dict[str, Trial]) -> None:
    heads: str = "".join(f"<th>{title}<small>{sum(r['grades'][route]['grade'] == 'pass' for r in rows.values())}"
                         f"/{len(rows)}</small></th>" for route, title in ROUTES.items())
    payload: dict[str, dict[str, str]] = {}
    body: list[str] = []
    for identifier, row in rows.items():
        cells: list[str] = []
        for route, title in ROUTES.items():
            grade: Grade = row["grades"][route]
            status: str = grade["grade"] if grade["grade"] != "review" else "unrated"
            cell_id: str = f"{identifier}-{route}"
            payload[cell_id] = {"number": identifier, "route": title, "verdict": LABELS[grade["grade"]],
                "question": row["case"]["question"], "gold": row["case"]["gold"], "date": row["case"]["as_of"],
                "answer": row["answers"][route]["answer"], "reason": grade["reason"]}
            cells.append(f'<td><button type="button" class="grade {status}" data-cell="{cell_id}">'
                         f'{LABELS[grade["grade"]]}</button></td>')
        marker: str = "correct" if all(g["grade"] == "pass" for g in row["grades"].values()) else "wrong"
        body.append(f'<tr data-result="{marker}"><th><a href="{escape(identifier)}.json">{escape(identifier)}</a></th>'
                    f'{"".join(cells)}</tr>')
    template: str = (ROOT / "scripts/evaluation_table.html").read_text(encoding="utf-8")
    output: str = (template.replace("<!-- CASE_TITLE --> 四路判分表", "Jev 候选池同预算对照")
        .replace("<!-- ROUTE_HEADERS -->", heads).replace("<!-- SCORE_ROWS -->", "\n".join(body))
        .replace("<!-- CELL_DATA -->", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
        .replace('<dd id="answer"></dd>', '<dd id="answer"></dd><dt>判分理由</dt><dd id="reason"></dd>')
        .replace('["question", "date", "gold", "answer"]', '["question", "date", "gold", "answer", "reason"]'))
    (directory / "score-table.html").write_text(output, encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args: argparse.Namespace = parser.parse_args()
    directory: Path = args.directory
    manifest: dict[str, list[str]] = json.loads((directory / "manifest.json").read_bytes())
    rows: dict[str, Trial] = {i: json.loads((directory / f"{i}.json").read_bytes()) for i in manifest["case_ids"]}
    for row in rows.values():
        if any(len(set(map(identify, pool))) != POOL_SIZE for pool in row["pools"].values()):
            raise ValueError("候选池大小不一致")
        if any(len(evidence) != ANSWER_SIZE for evidence in row["evidence"].values()):
            raise ValueError("作答证据数量不一致")
    initial: dict[str, dict[str, object]] = {route: summarize(rows, route, "fusion") for route in ROUTES}
    reviewed: list[str] = []
    for identifier, row in rows.items():
        path: Path = directory / "review" / f"{identifier}.json"
        if path.exists():
            result: dict[str, dict[str, Grade]] = json.loads(path.read_bytes())
            rows[identifier] = {**row, "grades": result["reviewed"]}
            reviewed.append(identifier)
    summary: dict[str, object] = {
        "questions": len(rows),
        "initial_vs_fusion10": initial,
        "reviewed": reviewed,
        "vs_fusion10": {route: summarize(rows, route, "fusion") for route in ROUTES},
        "union_vs_fusion20": summarize(rows, "union_jev", "fusion_jev"),
        "union_new_pool_count": {i: len(set(map(identify, row["pools"]["union_jev"]))
                                 - set(map(identify, row["pools"]["fusion_jev"]))) for i, row in rows.items()},
        "cited_outside_fusion_pool": [i for i, row in rows.items()
            if cited(row, "union_jev") - set(map(identify, row["pools"]["fusion_jev"]))],
        "identical_answers": sum(row["answers"]["union_jev"]["answer"] == row["answers"]["fusion_jev"]["answer"]
                                 for row in rows.values()),
    }
    save_progress(directory / "summary.json", summary)
    render(directory, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
