from __future__ import annotations

import json
from argparse import ArgumentParser, Namespace
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from hashlib import sha256
from html import escape
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Literal, NotRequired, TypedDict, cast

from decisionrag.jev import JEV_MODEL, _settings
from decisionrag.vectors import EMBEDDING_MODEL, _embed
from governance.build import Clause, Document, extract, save
from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import MODEL, QUERY_PREFIX, ROOT, Reply, api_key, generate_with_limit, request_model
from scripts.evaluate_jev_continuous import Evidence, URL
from scripts.evaluate_jev_gap_retrieval import ROUTES, Trace, prepare
from scripts.evaluate_traditional_jev import save_progress
from scripts.evaluate_traditional_rag import SearchIndex, build_index, retrieve_candidates
from validate import Case

HERE: Path = Path(__file__).resolve().parent
JUDGE: str = (
    "按题面限定的政策、业务分支和日期，以归档原文为准独立核对每个匿名答复。"
    "逐条核对已列出的必答点。met 表示答复有实际表述且语义满足，wrong 表示答复明确写错，"
    "missing 表示答复没有交代或只交代了一部分。每项给出 status、answer_quote、reason。"
    "met 和 wrong 必须从答复逐字摘录足以支持该判断的连续原句，禁止改写、补字、添加省略号。"
    "missing 的 answer_quote 填空字符串。禁止把题面、参考答案或政策原文中的事实算成答复已答。"
    "答对最终数字，只能覆盖结果这一项。若另有独立的上限、前提或步骤，逐项查答复是否表达。"
    "接受同义表达、等价单位和答复中清楚展示的等价运算。"
    "再看答复最终给用户的办理结论。有些答复先答对，又用另一业务分支、地域、时点或文件的条件"
    "改变、否定或附条件保留前面的结论。这类附加条件在题面指定口径下不成立或缺乏适用依据，"
    "且会改变能否办理、时间、额度、材料、顺序等结论时，记 material_error。"
    "妥当说明题面证据能够证明到什么程度，或给出不改变正确结论的补充，不扣分。"
    "直接答错题面所问的核心结论，或原文足够作答却拒绝给出核心结论，记 core_wrong。"
    "每项实质错误必须有答复的连续原句、所依据的一段归档原文的连续逐字引文，"
    "以及它如何影响该题办理结论的 reason。只引用输入的归档原文，不推测其他文件内容。"
    "仅输出 JSON 对象，以匿名编号为键。每个值含 points（按必答点顺序，每项如上）、"
    "issues（无实质错误填 []，每项含 kind、answer_quote、source_quote、reason；"
    "kind 为 core_wrong 或 material_error）及 reason（简要总结）。"
)
LABELS: dict[str, str] = {"pass": "通过", "partial": "部分正确", "fail": "错误"}


class Assessment(TypedDict):
    points: list[str]
    core_wrong: bool
    material_error: bool
    reason: str
    details: NotRequired[list[PointCheck]]
    issues: NotRequired[list[Issue]]


class PointCheck(TypedDict):
    status: Literal["met", "missing", "wrong"]
    answer_quote: str
    reason: str


class Issue(TypedDict):
    kind: Literal["core_wrong", "material_error"]
    answer_quote: str
    source_quote: str
    reason: str


class JudgeResult(TypedDict):
    points: list[PointCheck]
    issues: list[Issue]
    reason: str


class Trial(TypedDict):
    trace: Trace
    answers: dict[str, Answer]
    calls: dict[str, Reply]
    assessments: dict[str, Assessment]


def grade(item: Assessment) -> str:
    if item["core_wrong"] or item["material_error"] or "met" not in item["points"]:
        return "fail"
    return "pass" if all(point == "met" for point in item["points"]) else "partial"


def nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def exact_quote(value: object, passages: list[str]) -> bool:
    return isinstance(value, str) and bool(value.strip()) and any(value in passage for passage in passages)


def checked_assessment(raw: object, answer: str, sources: list[str], required: list[str]) -> Assessment:
    if not isinstance(raw, dict) or not nonblank(raw.get("reason")):
        raise ValueError("评审缺少总结理由")
    points: object = raw.get("points")
    issues: object = raw.get("issues")
    if not isinstance(points, list) or len(points) != len(required) or not isinstance(issues, list):
        raise ValueError("评审未按全部必答点和实质错误提供结构化结果")
    for point, check in zip(required, points, strict=True):
        if not isinstance(check, dict) or not nonblank(check.get("reason")):
            raise ValueError(f"必答点缺少理由：{point}")
        status: object = check.get("status")
        quote: object = check.get("answer_quote")
        if status == "missing" and quote == "":
            continue
        if status not in ("met", "wrong") or not exact_quote(quote, [answer]):
            raise ValueError(f"必答点状态或答复引文无效：{point}")
    for issue in issues:
        if (not isinstance(issue, dict) or issue.get("kind") not in ("core_wrong", "material_error")
                or not nonblank(issue.get("reason")) or not exact_quote(issue.get("answer_quote"), [answer])
                or not exact_quote(issue.get("source_quote"), sources)):
            raise ValueError("实质错误缺少有效的答复引文、原文引文或理由")
    result: JudgeResult = cast(JudgeResult, raw)
    return {"points": [check["status"] for check in result["points"]],
            "core_wrong": any(issue["kind"] == "core_wrong" for issue in result["issues"]),
            "material_error": any(issue["kind"] == "material_error" for issue in result["issues"]),
            "reason": result["reason"], "details": result["points"], "issues": result["issues"]}


def judge(identifier: str, case: Case, clauses: dict[str, Clause],
          answers: dict[str, Answer], key: str) -> dict[str, Assessment]:
    order: list[str] = list(answers)
    Random(identifier).shuffle(order)
    labels: dict[str, str] = {}
    unique: dict[str, str] = {}
    for route in order:
        answer: str = answers[route]["answer"]
        label: str = next((i for i, text in unique.items() if text == answer), str(len(unique) + 1))
        unique[label] = answer
        labels[route] = label
    sources: list[str] = [clauses[i]["text"] for i in dict.fromkeys(link["clause"] for link in case["evidence"])]
    query: dict[str, object] = {"题面": case["question"], "参考日": case["as_of"], "必答点": case["required"],
        "参考答案": case["gold"], "归档原文": sources, "匿名答复": unique}
    reply: Reply = request_model([{"role": "system", "content": JUDGE},
        {"role": "user", "content": json.dumps(query, ensure_ascii=False)}], key, 9000)
    result: object = json.loads(reply["content"])
    if not isinstance(result, dict) or result.keys() != unique.keys():
        raise ValueError("评审返回的匿名编号与送评答复不一致")
    assessments: dict[str, Assessment] = {label: checked_assessment(result[label], answer, sources, case["required"])
                                          for label, answer in unique.items()}
    return {route: assessments[labels[route]] for route in answers}


def run_case(identifier: str, case: Case, clauses: dict[str, Clause], pool: Evidence,
             corpus: Evidence, output: Path, key: str, jev_key: str) -> None:
    trace_path: Path = output / "retrieval" / f"{identifier}.json"
    if trace_path.exists():
        trace: Trace = json.loads(trace_path.read_bytes())
    else:
        trace = prepare({"question": case["question"], "as_of": case["as_of"], "gold": ""}, pool, corpus, jev_key)
        save_progress(trace_path, dict(trace))
    answer_path: Path = output / "generated" / f"{identifier}.json"
    if answer_path.exists():
        previous: dict[str, object] = json.loads(answer_path.read_bytes())
        answers: dict[str, Answer] = previous["answers"]
        calls: dict[str, Reply] = previous["calls"]
    else:
        answers = {}
        calls = {}
        for route, evidence in trace["evidence"].items():
            other: str | None = next((r for r in answers if trace["evidence"][r] == evidence), None)
            if other is None:
                answers[route], calls[route] = generate_with_limit(trace["case"], evidence, key, 7000)
            else:
                answers[route], calls[route] = answers[other], calls[other]
        save_progress(answer_path, {"answers": answers, "calls": calls})
    assessments: dict[str, Assessment] = judge(identifier, case, clauses, answers, key)
    result: Trial = {"trace": trace, "answers": answers, "calls": calls, "assessments": assessments}
    save_progress(output / f"{identifier}.json", dict(result))
    print(identifier, trace["gate"], trace["selected"], {r: grade(a) for r, a in assessments.items()}, flush=True)


def summarize(output: Path, cases: dict[str, Case], sources: set[str]) -> None:
    rows: dict[str, Trial] = {i: json.loads((output / f"{i}.json").read_bytes()) for i in cases}
    totals: dict[str, Counter[str]] = {route: Counter() for route in ROUTES}
    cells: dict[str, dict[str, str]] = {}
    body: list[str] = []
    decisions: list[dict[str, object]] = []
    for identifier, row in rows.items():
        trace: Trace = row["trace"]
        if any(p["来源"] not in sources for group in [*trace["pools"].values(), *trace["evidence"].values()] for p in group):
            raise ValueError("发现 11 篇原始 HTML 之外的证据")
        original: Evidence = trace["evidence"]["fusion"]
        if len(original) != 10 or any(es[:10] != original for es in trace["evidence"].values()):
            raise ValueError("两条补查路线必须保留 Fusion 前十")
        decisions.extend(call["usage"] for call in trace["jev_calls"].values())
        case: Case = cases[identifier]
        buttons: list[str] = []
        values: list[str] = []
        for route, title in ROUTES.items():
            assessment: Assessment = row["assessments"][route]
            value: str = grade(assessment)
            values.append(value)
            totals[route][value] += 1
            checks: list[PointCheck] | None = assessment.get("details")
            lines: list[str] = [assessment["reason"]]
            if checks is None:
                lines.extend(f"{point} · {status}"
                             for point, status in zip(case["required"], assessment["points"], strict=True))
            else:
                labels: dict[str, str] = {"met": "已答", "missing": "漏答或未答全", "wrong": "答错"}
                for point, check in zip(case["required"], checks, strict=True):
                    lines.append(f"{labels[check['status']]}｜{point}。{check['reason']}")
                    if check["answer_quote"]:
                        lines.append(f"答复原句｜{check['answer_quote']}")
                for issue in assessment.get("issues", []):
                    label: str = "核心结论错误" if issue["kind"] == "core_wrong" else "实质性附加错误"
                    lines.extend([f"{label}｜{issue['reason']}", f"答复原句｜{issue['answer_quote']}",
                                  f"政策原文｜{issue['source_quote']}"])
            reason: str = "\n".join(lines)
            cell: str = f"{identifier}-{route}"
            cells[cell] = {"number": identifier, "route": title, "verdict": LABELS[value], "question": case["question"],
                "date": case["as_of"], "gold": case["gold"], "answer": row["answers"][route]["answer"], "reason": reason}
            buttons.append(f'<td><button type="button" class="grade {value}" data-cell="{cell}">{LABELS[value]}</button></td>')
        marker: str = "correct" if all(v == "pass" for v in values) else "wrong"
        body.append(f'<tr data-result="{marker}"><th><a href="{identifier}.json">{escape(identifier)}</a></th>{"".join(buttons)}</tr>')
    heads: str = "".join(f"<th>{title}<small>{totals[route]['pass']}/{len(rows)}</small></th>"
                         for route, title in ROUTES.items())
    template: str = (ROOT / "scripts/evaluation_table.html").read_text(encoding="utf-8")
    page: str = (template.replace("<!-- CASE_TITLE --> 四路判分表", "11 篇 HTML 自编题 · Jev 补查对照")
        .replace("<!-- ROUTE_HEADERS -->", heads).replace("<!-- SCORE_ROWS -->", "\n".join(body))
        .replace("<!-- CELL_DATA -->", json.dumps(cells, ensure_ascii=False).replace("<", "\\u003c"))
        .replace('<dd id="answer"></dd>', '<dd id="answer"></dd><dt>逐项判分</dt><dd id="reason"></dd>')
        .replace('["question", "date", "gold", "answer"]', '["question", "date", "gold", "answer", "reason"]'))
    (output / "score-table.html").write_text(page, encoding="utf-8")
    paired: dict[str, list[str]] = {i: [grade(row["assessments"][r]) for r in ROUTES] for i, row in rows.items()}
    summary: dict[str, object] = {"questions": len(rows), "grades": totals, "paired": paired,
        "gate": Counter(row["trace"]["gate"] for row in rows.values()),
        "supplemented": [i for i, row in rows.items() if row["trace"]["selected"] is not None],
        "jev_calls": len(decisions), "jev_cost_usd": sum(
            value for usage in decisions if isinstance(value := usage.get("cost"), (float, int)))}
    save_progress(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def rejudge_case(identifier: str, case: Case, clauses: dict[str, Clause], previous: Trial,
                 output: Path, key: str) -> None:
    assessments: dict[str, Assessment] = judge(identifier, case, clauses, previous["answers"], key)
    result: Trial = {**previous, "assessments": assessments}
    save_progress(output / f"{identifier}.json", dict(result))
    print(identifier, {route: grade(item) for route, item in assessments.items()}, flush=True)


def rejudge(source: Path, output: Path, cases: dict[str, Case], clauses: dict[str, Clause],
            fingerprint: dict[str, object]) -> None:
    original: dict[str, object] = json.loads((source / "manifest.json").read_bytes())
    if any(original.get(field) != fingerprint[field] for field in ("cases", "sources", "routes")):
        raise ValueError("原评测题目、原始资料或路线与当前配置不一致")
    frozen: dict[str, bytes] = {identifier: (source / f"{identifier}.json").read_bytes() for identifier in cases}
    fingerprint["rejudge_from"] = {"path": str(source), "manifest": sha256(
        (source / "manifest.json").read_bytes()).hexdigest(),
        "trials": {identifier: sha256(data).hexdigest() for identifier, data in frozen.items()}}
    save_manifest(output, fingerprint)
    pending: list[str] = [identifier for identifier in cases if not (output / f"{identifier}.json").exists()]
    if pending:
        key: str = api_key(Path("C:/Users/user/deepseek.txt"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs: dict[Future[None], str] = {
                pool.submit(rejudge_case, identifier, cases[identifier], clauses, json.loads(frozen[identifier]),
                            output, key): identifier for identifier in pending}
            errors: list[str] = []
            for task in as_completed(jobs):
                try:
                    task.result()
                except (OSError, RuntimeError, ValueError) as error:
                    errors.append(jobs[task])
                    print(jobs[task], type(error).__name__, str(error)[:180], flush=True)
            if errors:
                raise RuntimeError(f"待补判：{'、'.join(errors)}")
    changes: dict[str, dict[str, list[str]]] = {}
    for identifier, data in frozen.items():
        before: Trial = json.loads(data)
        after: Trial = json.loads((output / f"{identifier}.json").read_bytes())
        if any(before[field] != after[field] for field in ("trace", "answers", "calls")):
            raise ValueError(f"{identifier} 的检索或原始作答记录已变化")
        routes: dict[str, list[str]] = {route: [grade(before["assessments"][route]),
                                               grade(after["assessments"][route])] for route in ROUTES}
        if any(old != new for old, new in routes.values()):
            changes[identifier] = routes
    save_progress(output / "grade-changes.json", dict(changes))


def save_manifest(output: Path, fingerprint: dict[str, object]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    manifest: Path = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != fingerprint:
        raise ValueError("配置变化，请另建输出目录")
    save_progress(manifest, fingerprint)


def main() -> None:
    parser: ArgumentParser = ArgumentParser(description="运行 11 篇 HTML 的三路评测或原答重判")
    parser.add_argument("--output", type=Path, required=True, help="新版评测结果目录")
    parser.add_argument("--rejudge-from", type=Path, help="原评测目录，仅复用检索和答复")
    args: Namespace = parser.parse_args()
    cases: dict[str, Case] = json.loads((HERE / "cases.json").read_bytes())
    docs, extracted = extract(ROOT / "raw")
    archive: list[Document] = [doc for doc in docs
        if doc["source"].startswith(("raw/gold_sources/", "raw/gold_sources_batch2/"))]
    if len(archive) != 11:
        raise ValueError("原始 HTML 数量必须为 11")
    doc_ids: set[str] = {doc["id"] for doc in archive}
    clauses: dict[str, Clause] = {clause["id"]: clause for clause in extracted if clause["document_id"] in doc_ids}
    sources: set[str] = {doc["source"] for doc in archive}
    output: Path = args.output.resolve()
    fingerprint: dict[str, object] = {"cases": sha256((HERE / "cases.json").read_bytes()).hexdigest(),
        "sources": {doc["source"]: doc["sha256"] for doc in archive}, "routes": ROUTES, "answer_model": MODEL,
        "effort": "low", "embedding": EMBEDDING_MODEL, "jev": JEV_MODEL, "judge": JUDGE, "judge_model": MODEL,
        "files": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), ROOT / "scripts/evaluate_final_answers.py", ROOT / "scripts/evaluate_jev_gap_retrieval.py",
            ROOT / "scripts/evaluate_traditional_rag.py", ROOT / "governance/build.py",
            ROOT / "governance/source.py", ROOT / "decisionrag/jev.py", ROOT / "scripts/evaluate_jev_accuracy.py")}}
    if args.rejudge_from is not None:
        source: Path = args.rejudge_from.resolve()
        if source == output:
            raise ValueError("重判结果必须写入另一目录")
        rejudge(source, output, cases, clauses, fingerprint)
        summarize(output, cases, sources)
        return
    save_manifest(output, fingerprint)
    for name in ("retrieval", "generated"):
        (output / name).mkdir(parents=True, exist_ok=True)
    pending: dict[str, Case] = {i: case for i, case in cases.items() if not (output / f"{i}.json").exists()}
    if pending:
        key: str = api_key(Path("C:/Users/user/deepseek.txt"))
        jev_key: str = _settings()["OPENROUTER_API_KEY"]
        # 用原始 HTML 即时抽取构建本轮索引，排除后来加入的文档及人工治理说明。
        with TemporaryDirectory() as temp:
            snapshot: Path = Path(temp)
            save(snapshot / "knowledge/documents.json", archive)
            save(snapshot / "knowledge/clauses.json", list(clauses.values()))
            save(snapshot / "knowledge/rules.json", [])
            index: SearchIndex = build_index(snapshot, URL)
        vectors: list[list[float]] = _embed(URL, EMBEDDING_MODEL,
                                           [QUERY_PREFIX + case["question"] for case in pending.values()])
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs: dict[Future[None], str] = {
                pool.submit(run_case, identifier, case, clauses, retrieve_candidates(case["question"], vector, index, 20),
                            index["passages"], output, key, jev_key): identifier
                for (identifier, case), vector in zip(pending.items(), vectors, strict=True)}
            for task in as_completed(jobs):
                try:
                    task.result()
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    errors.append(jobs[task])
                    print(jobs[task], type(error).__name__, str(error)[:130], flush=True)
        if errors:
            raise RuntimeError(f"待补跑：{'、'.join(errors)}")
    summarize(output, cases, sources)


if __name__ == "__main__":
    main()
