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
from scripts.evaluate_jev_candidate_pools import identify
from scripts.evaluate_jev_gap_retrieval import ROUTES, Trace
from scripts.evaluate_traditional_jev import save_progress

LABELS: dict[str, str] = {"pass": "通过", "partial": "部分正确", "fail": "错误", "review": "待复核"}


class Trial(Trace):
    answers: dict[str, Answer]
    grades: dict[str, Grade]


def compare(rows: dict[str, Trial], route: str, baseline: str) -> dict[str, object]:
    pairs: dict[str, tuple[str, str]] = {i: (row["grades"][baseline]["grade"], row["grades"][route]["grade"])
                                         for i, row in rows.items()}
    return {"grades": Counter(after for _, after in pairs.values()),
            "rescued": [i for i, (before, after) in pairs.items() if before != "pass" and after == "pass"],
            "lost": [i for i, (before, after) in pairs.items() if before == "pass" and after != "pass"],
            "new_errors": [i for i, (before, after) in pairs.items() if before != "fail" and after == "fail"]}


def render(directory: Path, rows: dict[str, Trial]) -> None:
    heads: str = "".join(f"<th>{title}<small>{sum(r['grades'][route]['grade'] == 'pass' for r in rows.values())}"
                         f"/{len(rows)}</small></th>" for route, title in ROUTES.items())
    payload: dict[str, dict[str, str]] = {}
    body: list[str] = []
    for identifier, row in rows.items():
        cells: list[str] = []
        for route, title in ROUTES.items():
            grade: Grade = row["grades"][route]
            css: str = grade["grade"] if grade["grade"] != "review" else "unrated"
            cell_id: str = f"{identifier}-{route}"
            label: str = LABELS[grade["grade"]]
            payload[cell_id] = {"number": identifier, "route": title, "verdict": label,
                "question": row["case"]["question"], "gold": row["case"]["gold"], "date": row["case"]["as_of"],
                "answer": row["answers"][route]["answer"], "reason": grade["reason"]}
            cells.append(f'<td><button type="button" class="grade {css}" data-cell="{cell_id}">{label}</button></td>')
        marker: str = "correct" if all(g["grade"] == "pass" for g in row["grades"].values()) else "wrong"
        body.append(f'<tr data-result="{marker}"><th><a href="{identifier}.json">{escape(identifier)}</a></th>'
                    f'{"".join(cells)}</tr>')
    template: str = (ROOT / "scripts/evaluation_table.html").read_text(encoding="utf-8")
    html: str = (template.replace("<!-- CASE_TITLE --> 四路判分表", "Jev 缺证据补查对照")
        .replace("<!-- ROUTE_HEADERS -->", heads).replace("<!-- SCORE_ROWS -->", "\n".join(body))
        .replace("<!-- CELL_DATA -->", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
        .replace('<dd id="answer"></dd>', '<dd id="answer"></dd><dt>判分理由</dt><dd id="reason"></dd>')
        .replace('["question", "date", "gold", "answer"]', '["question", "date", "gold", "answer", "reason"]'))
    (directory / "score-table.html").write_text(html, encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args: argparse.Namespace = parser.parse_args()
    directory: Path = args.directory
    manifest: dict[str, list[str]] = json.loads((directory / "manifest.json").read_bytes())
    rows: dict[str, Trial] = {i: json.loads((directory / f"{i}.json").read_bytes()) for i in manifest["case_ids"]}
    initial: dict[str, dict[str, object]] = {route: compare(rows, route, "fusion") for route in ROUTES}
    reviewed: list[str] = []
    for identifier, row in rows.items():
        original: list[dict[str, object]] = row["evidence"]["fusion"]
        size: int = 11 if row["selected"] is not None else 10
        if len(original) != 10 or any(len(row["evidence"][route]) != size or row["evidence"][route][:10] != original
                                      for route in ("unguarded", "gated")):
            raise ValueError(f"{identifier} 改变了原有证据")
        path: Path = directory / "review" / f"{identifier}.json"
        if path.exists():
            result: dict[str, dict[str, Grade]] = json.loads(path.read_bytes())
            rows[identifier] = {**row, "grades": result["reviewed"]}
            reviewed.append(identifier)
    costs: list[float] = [float(value) for row in rows.values() for call in row["jev_calls"].values()
                          if isinstance(value := call["usage"].get("cost"), (int, float))]
    selected: dict[str, Trial] = {i: row for i, row in rows.items() if row["selected"] is not None}
    summary: dict[str, object] = {"questions": len(rows), "gate_counts": Counter(row["gate"] or "unclear" for row in rows.values()),
        "selected": list(selected), "reviewed": reviewed,
        "supplement_cited": [i for i, row in selected.items() if 11 in row["answers"]["gated"]["citations"]],
        "selection_differs_from_rank11": [i for i, row in selected.items()
            if identify(row["evidence"]["gated"][-1]) != identify(row["evidence"]["unguarded"][-1])],
        "initial": initial, "final": {route: compare(rows, route, "fusion") for route in ROUTES},
        "gated_vs_rank11": compare(rows, "gated", "unguarded"),
        "jev_calls": sum(len(row["jev_calls"]) for row in rows.values()),
        "jev_total_cost_usd": sum(costs), "cost_coverage": len(costs),
        "mean_jev_seconds_per_question": mean(sum(c["seconds"] for c in row["jev_calls"].values()) for row in rows.values())}
    save_progress(directory / "summary.json", summary)
    render(directory, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
