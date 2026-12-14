from __future__ import annotations

import json
from collections import Counter
from html import escape
from math import comb
from pathlib import Path
from statistics import mean
from typing import TypedDict, cast

from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Case, Grade, Reply
from scripts.evaluate_traditional_jev import FilteredAnswer, save_progress

DIRECTORY: Path = Path(__file__).resolve().parent
ROUTES: dict[str, str] = {"baseline": "传统 RAG", "protected": "Jev 保护筛选",
                          "reranked": "Jev 仅重排", "selection": "Jev 复核后择优"}
LABELS: dict[str, str] = {"pass": "通过", "partial": "部分正确",
                          "fail": "错误", "unrated": "待复核"}


class Trial(TypedDict):
    case: Case
    grades: dict[str, Grade]
    evidence: dict[str, list[dict[str, object]]]
    answers: dict[str, Answer]
    calls: dict[str, Reply]
    jev: FilteredAnswer


class Selection(TypedDict):
    selected: str
    seconds: float


class Review(TypedDict):
    source_review: dict[str, Grade]


class Metrics(TypedDict):
    grades: Counter[str]
    answered: int
    regained: list[str]
    lost: list[str]
    new_failures: list[str]
    paired_exact_p: float
    mean_online_seconds: float | None
    mean_deepseek_prompt_tokens: float | None
    prompt_usage_coverage: int
    mean_deepseek_completion_tokens: float | None
    completion_usage_coverage: int


def route_metrics(rows: dict[str, Trial], selections: dict[str, Selection], route: str) -> Metrics:
    grades: Counter[str] = Counter()
    seconds: list[float] = []
    prompts: list[int] = []
    completions: list[int] = []
    regained: list[str] = []
    lost: list[str] = []
    severe: list[str] = []
    for identifier, row in rows.items():
        selection: Selection | None = selections.get(identifier)
        if route == "selection" and selection is None:
            continue
        used: str = selection["selected"] if route == "selection" and selection else route
        grade: str = row["grades"][used]["grade"]
        grades[grade] += 1
        baseline: str = row["grades"]["baseline"]["grade"]
        if baseline != "pass" and grade == "pass":
            regained.append(identifier)
        if baseline == "pass" and grade != "pass":
            lost.append(identifier)
        if baseline != "fail" and grade == "fail":
            severe.append(identifier)
        calls: list[Reply] = [row["calls"][used]]
        elapsed: float = 0.0 if route == "baseline" else row["jev"].get("jev_seconds", 0.0)
        if route == "selection" and selection:
            calls = [row["calls"]["baseline"]]
            if row["evidence"]["baseline"] != row["evidence"]["reranked"]:
                calls.append(row["calls"]["reranked"])
            elapsed += selection["seconds"]
        seconds.append(elapsed + sum(call["seconds"] for call in calls))
        if all(not call["attempts"] or isinstance(call["usage"].get("prompt_tokens"), int) for call in calls):
            prompts.append(sum(cast(int, call["usage"].get("prompt_tokens", 0)) for call in calls))
        if all(not call["attempts"] or isinstance(call["usage"].get("completion_tokens"), int) for call in calls):
            completions.append(sum(cast(int, call["usage"].get("completion_tokens", 0)) for call in calls))
    discordance: int = len(regained) + len(lost)
    p_value: float = min(1., 2 * sum(comb(discordance, i) for i in range(min(len(regained), len(lost)) + 1))
                         / (2 ** discordance))
    return {"grades": grades, "answered": sum(grades.values()), "regained": regained, "lost": lost,
            "new_failures": severe, "paired_exact_p": p_value, "mean_online_seconds": mean(seconds) if seconds else None,
            "mean_deepseek_prompt_tokens": mean(prompts) if prompts else None, "prompt_usage_coverage": len(prompts),
            "mean_deepseek_completion_tokens": mean(completions) if completions else None,
            "completion_usage_coverage": len(completions)}


def read_rows(directory: Path) -> dict[str, object]:
    return {path.stem: json.loads(path.read_bytes()) for path in sorted(directory.glob("*.json"))
            if path.name != "manifest.json"}


def render(group: str) -> None:
    rows: dict[str, Trial] = cast(dict[str, Trial], read_rows(DIRECTORY / group))
    enabled_routes: dict[str, str] = {
        route: title for route, title in ROUTES.items()
        if route in next(iter(rows.values()))["answers"] or (route == "selection" and group != "confirmation")
    }
    selections: dict[str, Selection] = cast(dict[str, Selection], read_rows(DIRECTORY / f"{group}-answer-selection"))
    reviews: dict[str, Review] = cast(dict[str, Review], read_rows(DIRECTORY / f"{group}-source-review"))
    first_pass: dict[str, Metrics] = {
        route: route_metrics(rows, selections, route) for route in enabled_routes
    }
    rows = {identifier: {**row, "grades": reviews[identifier]["source_review"] if identifier in reviews else row["grades"]}
            for identifier, row in rows.items()}
    metrics: dict[str, Metrics] = {
        route: route_metrics(rows, selections, route) for route in enabled_routes
    }
    save_progress(DIRECTORY / f"{group}-summary.json", {"routes": metrics, "initial_blind": first_pass,
        "source_reviewed": sorted(reviews), "jev_fallbacks": Counter(
        row["jev"].get("fallback_reason") or "成功并保留直接依据" for row in rows.values())})
    template: str = (DIRECTORY.parents[1] / "scripts/evaluation_table.html").read_text(encoding="utf-8")
    heads: str = "".join(
        f'<th scope="col">{escape(title)}<small>{metrics[route]["grades"].get("pass", 0)}/'
        f'{metrics[route]["answered"]}</small></th>' for route, title in enabled_routes.items())
    cells: dict[str, dict[str, str]] = {}
    body: list[str] = []
    for identifier, row in rows.items():
        buttons: list[str] = []
        for route, title in enabled_routes.items():
            selection: Selection | None = selections.get(identifier)
            used: str = (selection["selected"] if selection else "") if route == "selection" else route
            result: Grade | None = row["grades"].get(used)
            grade: str = result["grade"].replace("review", "unrated") if result else "unrated"
            answer: str = row["answers"][used]["answer"] if used else ""
            reason: str = result["reason"] if result else "尚无运行记录"
            cell_id: str = f"{identifier}-{route}"
            cells[cell_id] = {"number": identifier, "route": title, "verdict": LABELS[grade],
                "question": row["case"]["question"], "gold": row["case"]["gold"],
                "date": row["case"]["as_of"], "answer": answer, "reason": reason}
            buttons.append(f'<td><button type="button" class="grade {grade}" '
                           f'data-cell="{escape(cell_id)}">{LABELS[grade]}</button></td>')
        marker: str = "correct" if all(cells[f"{identifier}-{route}"]["verdict"] == "通过"
                                       for route in enabled_routes) else "wrong"
        body.append(f'<tr data-result="{marker}"><th scope="row"><a href="{group}/{identifier}.json">'
                    f'{escape(identifier)}</a></th>{"".join(buttons)}</tr>')
    title: str = {"holdout": "Excel 留出题", "diagnostic": "历史分歧与共同错题",
                  "confirmation": "第二批 Excel 留出题"}[group]
    payload: str = json.dumps(cells, ensure_ascii=False).replace("<", "\\u003c")
    html: str = (template.replace("<!-- CASE_TITLE --> 四路判分表", f"{title} · RAG 与 Jev 判分表")
        .replace("<!-- ROUTE_HEADERS -->", heads).replace("<!-- SCORE_ROWS -->", "\n".join(body))
        .replace("<!-- CELL_DATA -->", payload).replace('<dt>该路线答复</dt><dd id="answer"></dd>',
            '<dt>该路线答复</dt><dd id="answer"></dd><dt>判分理由</dt><dd id="reason"></dd>')
        .replace('["question", "date", "gold", "answer"]', '["question", "date", "gold", "answer", "reason"]'))
    (DIRECTORY / f"{group}-score-table.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    for group_name in ("diagnostic", "holdout", "confirmation"):
        if any(path.stem != "manifest" for path in (DIRECTORY / group_name).glob("*.json")):
            render(group_name)
