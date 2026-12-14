from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import NotRequired, TypeVar, TypedDict, cast
from urllib.error import URLError

from decisionrag.application import Decision, decide
from decisionrag.jev import JEV_MODEL, OPENROUTER_JEV_MODEL, Judgment, _settings, select_options
from decisionrag.retrieval import _terms
from decisionrag.types import Item, Rule
from decisionrag.vectors import _request
from governance.build import Clause, Document, extract
from scripts.rerun_retrieval_comparison import _retry


class Check(TypedDict):
    question: str
    expected: str
    quote: str
    quote_scope: NotRequired[str]


class Case(Check):
    clause: str
    item_ids: list[str]
    day: str


class Assessment(TypedDict):
    scope: str
    result: str
    rules: list[str]
    reason: str


class LiveReview(TypedDict):
    grade: str
    reason: str


_T = TypeVar("_T")
_DAY: str = "2026-12-10"


def read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: object) -> None:
    pending: Path = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    pending.replace(path)


def model_json(url: str, model: str, instructions: str, data: object) -> object:
    request: dict[str, object] = {
        "model": model, "stream": False, "think": False, "format": "json",
        "keep_alive": "20m", "options": {"temperature": 0, "seed": 19, "num_ctx": 16384, "num_predict": 5200},
        "messages": [{"role": "system", "content": instructions},
                     {"role": "user", "content": json.dumps(data, ensure_ascii=False, default=str)}],
    }
    response: dict[str, object] = _retry(lambda: _request(url, "/api/chat", request))
    message: dict[str, str] = cast(dict[str, str], response["message"])
    return json.loads(message["content"])


def complete(path: Path, keys: list[str], task: Callable[[str], _T], workers: int) -> dict[str, _T]:
    rows: dict[str, _T] = cast(dict[str, _T], read(path)) if path.exists() else {}
    failures: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(task, key): key for key in keys if key not in rows}
        for future in as_completed(futures):
            key: str = futures[future]
            try:
                rows[key] = future.result()
            except (ValueError, KeyError, TypeError, URLError, TimeoutError) as error:
                failures[key] = str(error)
                print(f"{path.name} {key} {type(error).__name__}", flush=True)
                continue
            if len(rows) % 5 == 0 or len(rows) == len(keys):
                write(path, rows)
                print(f"{path.name} {len(rows)}/{len(keys)}", flush=True)
    write(path, rows)
    if failures:
        write(path.with_name(path.stem + "-errors.json"), failures)
        raise RuntimeError(f"{path.name} 有 {len(failures)} 项未完成，可以续跑")
    return rows


def source_cases(clause: Clause, document: Document, owner_names: list[str], url: str, model: str) -> list[Check]:
    data: dict[str, object] = {
        "文件": document["title"], "文件日期": document["published_at"],
        "所属事项": owner_names, "原文": clause["text"],
    }
    prompt: str = (
        "你只看政策原文，编制结构化客服的核验题。输出 JSON 对象，字段 checks 为数组，"
        "每项字段 question、expected、quote 都是中文字符串，quote 必须逐字复制原文连续片段。"
        "覆盖原文中所有独立可咨询的办理分支、材料及其或/且关系、主体、数字单位、起算日、适用条件和例外。"
        "每题可合并同一分支的多个要点，但不同分支尽量分别提问。选择 1 至 5 道题。"
        "如果只有链接、热线、施行时间等，也至少问一题。"
        "加上业务语境，可能有版本差异时在题面指明文件或年份。"
        "问句避免泄露答案，规则计算可给具体数值。只按给定原文给标准答案。"
    )
    fallback: list[Check] = []
    for _ in range(2):
        raw: dict[str, list[Check]] = cast(dict[str, list[Check]], model_json(url, model, prompt, data))
        checks: list[Check] = raw["checks"]
        if checks and all(
            check["question"].strip() and check["expected"].strip() and check["quote"].strip()
            for check in checks
        ):
            verified: list[Check] = [
                check for check in checks
                if "".join(check["quote"].split()) in "".join(clause["text"].split())
            ]
            if len(verified) == len(checks):
                return verified
            fallback = [
                check if check in verified else {**check, "quote": clause["text"], "quote_scope": "整条原文"}
                for check in checks
            ]
            if verified:
                data["上一轮部分引文无法定位"] = "逐字复制，以原文字符为准"
    if fallback:
        return fallback
    raise ValueError(f"未生成可核对的题目：{clause['id']}")


def audit_cases(cases: dict[str, Case], rule_options: list[dict[str, object]], url: str,
                model: str) -> dict[str, Assessment]:
    results: dict[str, Assessment] = cast(dict[str, Assessment], model_json(url, model, (
        "对照每条原文核对点与对应事项下的规则。只返回 JSON 对象，键必须逐一使用输入的题号。"
        "每题的 scope、result 分别取 complete、partial、missing，rules 是涉及的规则 ID 数组，reason 简明中文。"
        "scope 检查 answer_scope 是否明确让这个问法有对应规则。result 检查所列规则的 result 合起来覆盖答案全部要点，"
        "允许 formula 负责计算，但不存在公式时不把复述公式或文字当作完成具体代入。"
        "严查分支、材料的或/且、份数、数值单位、起算日和例外。仅引用条款不是语义覆盖。"
        "现有规则可以分工，但不可用条件互斥的规则拼凑答案。"
        "同一问题适用于多个事项时，注意规则的事项归属，不能把一个事项专有规则视为全部事项共有。"
    ), {"核对点": cases, "规则": rule_options}))
    if results.keys() != cases.keys():
        raise ValueError("覆盖审计缺少题号")
    allowed: set[object] = {r["id"] for r in rule_options}
    for result in results.values():
        if result["scope"] not in {"complete", "partial", "missing"} or result["result"] not in {
                "complete", "partial", "missing"}:
            raise ValueError("覆盖状态无效")
        if any(rule_id not in allowed for rule_id in result["rules"]):
            raise ValueError("审计引用了不存在的规则")
    return results


def review_live(case: Case, outcome: Decision, url: str, model: str) -> LiveReview:
    if not outcome["item_id"] and not outcome.get("common_policy"):
        return {"grade": "fail", "reason": "未选定事项，结构化链路返回补问。"}
    if outcome["status"] == "需人工核查" and not outcome["evidence"]:
        return {"grade": "fail", "reason": "未选到能给出政策答复的规则。"}
    result: LiveReview = cast(LiveReview, model_json(url, model, (
        "按题面、原文标准答案和实际答复逐项核对。只输出 JSON，grade 为 pass、partial 或 fail，"
        "reason 写哪一项吻合、缺失或错误。答复结论反向、关键数字错误、材料把二选一变成均需提供，判 fail。"
        "核心正确但遗漏部分必要信息或给出可推算规则却未算出题面金额，判 partial。"
        "必要时可以追问题面确实缺失并影响结果的条件。其他政策口径只按题面指定范围判断。"
    ), {"题面及标准": case, "实际": outcome["answer"], "状态": outcome["status"]}))
    if result["grade"] not in {"pass", "partial", "fail"}:
        raise ValueError("实跑判分无效")
    return result


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("source", "audit", "live", "grade", "rule-live",
                                          "jev-audit", "jev-audit-cross", "jev-grade"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--audit-model", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--cases-file", type=Path)
    args: argparse.Namespace = parser.parse_args()
    root: Path = Path(__file__).resolve().parents[1]
    output: Path = args.output_dir
    output.mkdir(exist_ok=True)
    rules: list[Rule] = cast(list[Rule], read(root / "knowledge/rules.json"))
    items: list[Item] = cast(list[Item], read(root / "knowledge/items.json"))
    documents, extracted = extract(root / "raw")
    docs: dict[str, Document] = {doc["id"]: doc for doc in documents}
    clauses: dict[str, Clause] = {clause["id"]: clause for clause in extracted}
    refs: dict[str, list[str]] = {}
    for item in items:
        for clause_id in item["routing_evidence_ids"]:
            refs.setdefault(clause_id, []).append(item["id"])
    names: dict[str, str] = {item["id"]: item["name"] for item in items}
    metadata: dict[str, object] = {
        "day": _DAY, "audit_model": args.audit_model, "jev_model": OPENROUTER_JEV_MODEL,
        "items": names, "rule_ids": [rule["id"] for rule in rules],
        "clauses": {key: {"source": clauses[key]["source"], "heading": clauses[key]["heading"]} for key in refs},
        "rules_sha256": sha256((root / "knowledge/rules.json").read_bytes()).hexdigest(),
    }
    meta: Path = output / "manifest.json"
    if meta.exists() and read(meta) != metadata:
        raise ValueError("评测目录中的模型或规则版本已改变")
    write(meta, metadata)
    if args.phase == "rule-live":
        if _settings()["DECISIONRAG_JEV_PROVIDER"] != "openrouter":
            raise ValueError("需启用 OpenRouter Jev")
        targets: dict[str, Rule] = {rule["id"]: rule for rule in rules}

        def run_rule(key: str) -> dict[str, object]:
            rule: Rule = targets[key]
            item_id: str = rule["item_ids"][0]
            end: str | None = rule.get("effective_until")
            day: str = min(_DAY, end) if end else _DAY
            day = max(day, rule.get("effective_from", day))
            question: str = f"咨询长春市的{names[item_id]}。{rule['answer_scope'].rstrip('。')}，具体怎么规定？"
            outcome: Decision = _retry(lambda: decide(root, question, {"as_of": day}, args.url, JEV_MODEL))
            return {"question": question, "item_id": item_id, "day": day, "evidence_ids": rule["evidence_ids"],
                    "selected_target": key in outcome.get("policy_rules", ()), "result": outcome}

        complete(output / "rule-live.json", list(targets), run_rule, args.workers)
        return
    if args.phase == "source":
        def extract_checks(key: str) -> list[Check]:
            clause: Clause = clauses[key]
            return source_cases(clause, docs[clause["document_id"]], [names[i] for i in refs[key]], args.url, args.audit_model)

        checks: dict[str, list[Check]] = complete(output / "source.json", list(refs), extract_checks, args.workers)
        cases: dict[str, Case] = {}
        for key, questions in checks.items():
            for index, check in enumerate(questions, 1):
                cases[f"{key}/{index}"] = {**check, "clause": key, "item_ids": refs[key], "day": _DAY}
        write(output / "cases.json", dict(sorted(cases.items())))
        return

    loaded: dict[str, Case] = cast(dict[str, Case], read(args.cases_file or output / "cases.json"))
    if args.phase in {"audit", "jev-audit", "jev-audit-cross"}:
        prior_audit: dict[str, Assessment] = (
            cast(dict[str, Assessment], read(output / "jev-audit.json")) if args.phase == "jev-audit-cross" else {}
        )
        by_clause: dict[str, dict[str, Case]] = {}
        for case_id, case in loaded.items():
            previous_audit: Assessment | None = prior_audit.get(case_id)
            if previous_audit and previous_audit["scope"] == previous_audit["result"] == "complete":
                continue
            by_clause.setdefault(case["clause"], {})[case_id] = case

        def check_clause(key: str) -> dict[str, Assessment]:
            owners: set[str] = set(refs[key])
            related: list[Rule] = [rule for rule in rules if owners.intersection(rule["item_ids"])]
            selected: list[Rule] = [rule for rule in related if key in rule["evidence_ids"]]
            if args.phase == "jev-audit-cross":
                siblings: list[Rule] = [rule for rule in related if key not in rule["evidence_ids"]]
                extra: dict[str, Rule] = {}
                for case in by_clause[key].values():
                    terms: set[str] = set(_terms(case["question"] + case["expected"]))
                    ranked_siblings: list[tuple[int, Rule]] = [
                        (len(terms.intersection(_terms(rule["answer_scope"] + rule["result"]))), rule)
                        for rule in siblings
                    ]
                    for score, rule in sorted(ranked_siblings, key=lambda entry: -entry[0])[:4]:
                        if score:
                            extra[rule["id"]] = rule
                selected = [*selected, *extra.values()]
            candidates: list[dict[str, object]] = [
                {"id": rule["id"], "answer_scope": rule.get("answer_scope"), "result": rule["result"],
                 "formula": rule.get("formula"), "condition": rule.get("condition"), "start": rule.get("effective_from"),
                 "end": rule.get("effective_until"), "事项": rule["item_ids"]}
                for rule in selected
            ]
            if args.phase in {"jev-audit", "jev-audit-cross"}:
                context: dict[str, str] = {"规则": json.dumps(candidates, ensure_ascii=False)}
                judgments: list[Judgment] = []
                for index, case in enumerate(by_clause[key].values()):
                    name: str = f"题{index}"
                    context[name] = json.dumps(case, ensure_ascii=False)
                    for field, instructions in (
                        ("scope", "核验 answer_scope。对应事项内的范围说明能否接住所问的具体情形和范围"),
                        ("result", "核验 result 和 formula。对应事项的规则合起来能否给足原文答案及其条件、单位、分支和例外"),
                    ):
                        judgments.append({"key": f"{field}{index}", "prompt": f"对{name}，{instructions}？",
                                          "options": {"complete": "全部覆盖且适用事项一致",
                                                      "partial": "只覆盖部分必要要点或只覆盖部分适用事项",
                                                      "missing": "核心要点缺失、冲突或事项不适用"}})
                labels: dict[str, str | None] = _retry(
                    lambda: select_options(judgments, context, args.url, JEV_MODEL)
                )
                return {
                    case_id: {"scope": labels[f"scope{index}"] or "missing",
                              "result": labels[f"result{index}"] or "missing",
                              "rules": [cast(str, row["id"]) for row in candidates], "reason": "Jev 原文覆盖判断"}
                    for index, case_id in enumerate(by_clause[key])
                }
            try:
                return audit_cases(by_clause[key], candidates, args.url, args.audit_model)
            except (KeyError, TypeError, ValueError):
                return {
                    case_id: audit_cases({case_id: case}, candidates, args.url, args.audit_model)[case_id]
                    for case_id, case in by_clause[key].items()
                }

        stage: str = args.phase
        results: dict[str, dict[str, Assessment]] = complete(
            output / f"{stage}-by-clause.json", list(by_clause), check_clause, args.workers
        )
        write(output / f"{stage}.json", {case_id: row for group in results.values() for case_id, row in group.items()})
    elif args.phase == "live":
        if _settings()["DECISIONRAG_JEV_PROVIDER"] != "openrouter":
            raise ValueError("需启用 OpenRouter Jev")

        def run_case(key: str) -> Decision:
            case: Case = loaded[key]
            return _retry(lambda: decide(root, case["question"], {"as_of": case["day"]}, args.url, JEV_MODEL))

        complete(output / "live.json", list(loaded), run_case, args.workers)
    else:
        live: dict[str, Decision] = cast(dict[str, Decision], read(output / "live.json"))
        if args.phase == "jev-grade":
            def grade_jev(case_id: str) -> LiveReview:
                case: Case = loaded[case_id]
                outcome: Decision = live[case_id]
                if (not outcome["item_id"] and not outcome.get("common_policy")) or (
                    outcome["status"] == "需人工核查" and not outcome["evidence"]
                ):
                    return review_live(case, outcome, args.url, args.audit_model)
                judgment: Judgment = {"key": "grade", "prompt": "按题面和标准答案核对实际答复，严格比较条件、单位、材料关系与数字。", "options": {
                    "pass": "正确回答核心结论和所有必要要点",
                    "partial": "核心正确但遗漏必要要点，或复述正确口径但未按题面计算",
                    "fail": "核心结论错误或未作答，关键数字、材料关系、起算时间或者适用条件错误",
                }}
                context: dict[str, str] = {"题面": case["question"], "原文标准": case["expected"], "答复": outcome["answer"]}
                result: str | None = _retry(lambda: select_options([judgment], context, args.url, JEV_MODEL))["grade"]
                return {"grade": result or "fail", "reason": "Jev 原文答复核对"}

            complete(output / "jev-grades.json", [key for key in live if key in loaded], grade_jev, args.workers)
            return

        def grade_batch(key: str) -> dict[str, LiveReview]:
            results: dict[str, LiveReview] = {}
            prompt_input: dict[str, object] = {}
            for case_id in batches[key]:
                result: Decision = live[case_id]
                if (not result["item_id"] and not result.get("common_policy")) or (
                    result["status"] == "需人工核查" and not result["evidence"]
                ):
                    results[case_id] = review_live(loaded[case_id], result, args.url, args.audit_model)
                else:
                    prompt_input[case_id] = {"题面及标准": loaded[case_id], "实际": result["answer"]}
            if prompt_input:
                try:
                    graded: dict[str, LiveReview] = cast(dict[str, LiveReview], model_json(
                        args.url, args.audit_model,
                        "逐题按题面及原文标准答案核对实际答复。输出按输入题号为键的 JSON 对象，每题 grade 为 pass、partial 或 fail，reason 写缺失或错误。"
                        "结论或关键数字错误、二选一变成均需提供判 fail。漏部分要点、只复述公式未代入判 partial。",
                        prompt_input,
                    ))
                    if graded.keys() != prompt_input.keys() or any(
                        review["grade"] not in {"pass", "partial", "fail"} for review in graded.values()
                    ):
                        raise ValueError("批量实跑判分无效")
                    results.update(graded)
                except (ValueError, KeyError, TypeError):
                    results.update({
                        case_id: review_live(loaded[case_id], live[case_id], args.url, args.audit_model)
                        for case_id in prompt_input
                    })
            return results

        grade_path: Path = output / "grades.json"
        prior: dict[str, LiveReview] = cast(dict[str, LiveReview], read(grade_path)) if grade_path.exists() else {}
        keys: list[str] = sorted(key for key in live if key in loaded and key not in prior)
        groups: list[list[str]] = [keys[i:i + 8] for i in range(0, len(keys), 8)]
        batches: dict[str, list[str]] = {sha256("|".join(group).encode()).hexdigest(): group for group in groups}
        results_by_batch: dict[str, dict[str, LiveReview]] = complete(
            output / "grades-by-batch.json", list(batches), grade_batch, args.workers
        )
        for group in results_by_batch.values():
            prior.update(group)
        write(grade_path, prior)


if __name__ == "__main__":
    main()
