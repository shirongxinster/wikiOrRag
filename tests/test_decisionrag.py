from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import cast

from decisionrag.application import Decision, evaluate_request, extract_facts
from decisionrag.jev import Judgment
from decisionrag.policy import policy_judgment
from decisionrag.retrieval import load_selected, query
from decisionrag.rules import _UNKNOWN, assess_rule, evaluate_expression, formula_value
from decisionrag.types import Expression, Rule


def verify_policy_reply(root: Path) -> None:
    facts: dict[str, object] = {"as_of": "2026-12-08"}
    candidate, rules = load_selected(root, "departure", facts)
    result: Decision = evaluate_request(candidate, rules, facts, ("departure-outcome",))
    assert "封存满半年" in result["answer"] and "一次性提取" in result["answer"]
    assert {"第四条", "第十七条"} <= {source["heading"] for source in result["evidence"]}
    failed: Decision = evaluate_request(candidate, rules, {**facts, "elsewhere": True}, ("departure-outcome",))
    assert "适用条件未满足" in failed["answer"]
    interval: Decision = evaluate_request(candidate, rules, facts, ("extraction-interval",))
    assert "不适用" in interval["answer"] and interval["evidence"]
    assert extract_facts("公积金账户没有限制，账户2026年6月8日封存。", {}) == {
        "restricted": False, "sealed_at": "2026-06-08",
    }
    assert extract_facts("同一事项实际花费18600元，已获得政府临时救助7250元。", {}) == {
        "emergency_cost": "18600", "emergency_aid": "7250",
    }
    assert extract_facts("建设费分摊额41000元，剩余35000元为本户实际出资。", {}) == {"elevator_cost": "35000"}
    renovation, rules = load_selected(root, "renovation", facts)
    calculated: Decision = evaluate_request(renovation, rules, {**facts, "area": "126"}, ("renovation-cap",))
    assert "100000.00 元" in calculated["answer"] and calculated["evidence"]
    loan, rules = load_selected(root, "loan", facts)
    for day, current, expired in (("2026-10-11", "loan-old", "loan-updated"),
                                  ("2026-10-12", "loan-updated", "loan-old")):
        judgment: Judgment | None = policy_judgment(loan, rules, day)
        assert judgment is not None and current in judgment["options"] and expired not in judgment["options"]


def main() -> None:
    empty: dict[str, object] = {}
    departure: Rule = cast(Rule, {
        "id": "departure", "item_ids": ["departure"], "type": "资格", "result": "符合离职提取资格",
        "review_status": "原文核对", "evidence_ids": ["e1"],
        "condition": {"op": "and", "args": [
            {"attribute": "terminated", "op": "eq", "value": True},
            {"op": "not", "args": [{"attribute": "elsewhere", "op": "eq", "value": True}]},
            {"op": "elapsed_calendar", "start": "sealed_at", "end": "as_of",
             "comparison": "gte", "value": 6, "unit": "month"},
        ]},
    })
    assert assess_rule(departure, empty)["status"] == "信息不足"
    assert evaluate_expression(cast(Expression, {"attribute": "unseen", "op": "eq", "value": True}), empty) is _UNKNOWN
    assert evaluate_expression(cast(Expression, {"op": "and", "args": [
        {"attribute": "unseen", "op": "eq", "value": True},
        {"attribute": "terminated", "op": "eq", "value": False},
    ]}), {"terminated": True}) is False
    answers: dict[str, object] = {"terminated": True, "elsewhere": False,
                                  "sealed_at": "2025-12-08", "as_of": "2026-06-08"}
    assert assess_rule(departure, answers)["status"] == "满足"
    assert evaluate_expression(cast(Expression, departure["condition"]), {**answers, "as_of": "2026-06-07"}) is False

    eligibility: Rule = cast(Rule, {
        "id": "renovation", "item_ids": ["renovation"], "type": "资格", "result": "符合装修提取",
        "review_status": "原文核对", "evidence_ids": ["e2"],
        "condition": {"op": "and", "args": [
            {"attribute": "self_owned", "op": "eq", "value": True},
            {"attribute": "home_province", "op": "eq", "value": "吉林省"},
            {"op": "not", "args": [{"attribute": "household_unpaid", "op": "eq", "value": True}]},
            {"op": "or", "args": [
                {"op": "and", "args": [
                    {"attribute": "purchase_date", "op": "gte", "value": "2026-09-20"},
                    {"op": "elapsed_calendar", "start": "purchase_date", "end": "as_of", "comparison": "gte", "value": 6, "unit": "month"},
                    {"op": "elapsed_calendar", "start": "purchase_date", "end": "as_of", "comparison": "lte", "value": 5, "unit": "year"},
                ]},
                {"op": "elapsed_calendar", "start": "deed_start", "end": "as_of", "comparison": "gte", "value": 15, "unit": "year"},
            ]},
        ]},
        "formula": {"op": "min", "args": [
            {"op": "multiply", "args": [{"attribute": "area"}, {"value": 1000}]},
            {"value": 100000},
        ]},
    })
    renovated: dict[str, object] = {"self_owned": True, "home_province": "吉林省", "household_unpaid": False,
        "purchase_date": "2026-09-20", "as_of": "2027-03-20", "area": 95.5}
    assessed = assess_rule(eligibility, renovated)
    assert assessed["status"] == "满足"
    assert formula_value(cast(Expression, eligibility["formula"]), renovated) == Decimal("95500")
    renovated["area"] = 150
    assert formula_value(cast(Expression, eligibility["formula"]), renovated) == Decimal("100000")
    renovated["deed_start"] = "2012-03-20"
    renovated["as_of"] = "2027-03-19"
    assert evaluate_expression(cast(Expression, eligibility["condition"]), renovated) is False
    renovated["purchase_date"] = "2025-09-20"
    renovated["deed_start"] = "2011-03-19"
    renovated["as_of"] = "2026-03-19"
    assert evaluate_expression(cast(Expression, eligibility["condition"]), renovated) is True

    leap: dict[str, object] = {"start": "2024-02-29", "end": "2025-02-28"}
    assert evaluate_expression(cast(Expression, {"op": "elapsed_calendar", "start": "start", "end": "end",
        "comparison": "gte", "value": 1, "unit": "year"}), leap) is True

    root: Path = Path(__file__).resolve().parents[1]
    verify_policy_reply(root)
    result = query(root, "离职提取", empty, 5)
    assert result["candidates"][0]["item_id"] == "departure"
    assert len(result["candidates"]) == 1
    assert next(a for a in result["candidates"][0]["assessments"] if a["rule_id"] == "departure-outcome")["value"] is None
    assert "terminated" in result["missing_attributes"]
    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["evidence"]
    assert all(row["source_spans"] for row in result["candidates"][0]["evidence"])
    assert result["candidates"][0]["evidence_ids"]
    eligible_query = query(root, "装修提取", renovated, 5)
    assert eligible_query["candidates"][0]["item_id"] == "renovation"
    assert len(eligible_query["candidates"][0]["assessments"]) > 0
    colloquial = query(root, "我离职半年了，能提取公积金吗？", empty, 5)
    assert set(colloquial["candidates"][0]["matched_terms"]) >= {"离职", "半年"}
    assert query(root, "辞退取公积金", empty, 1)["candidates"][0]["item_id"] == "departure"
    assert query(root, "拿房产证取公积金", empty, 1)["candidates"][0]["item_id"] == "purchase"
    assert query(root, "装修", empty, 5)["candidates"][0]["item_id"] == "renovation"
    assert query(root, "公积金可以提取吗？", empty, 5)["candidates"] == []
    settlement = query(root, "现金结清后过了12个月还能办吗", empty, 5)
    assert any(row["item_id"] == "repayment" and row.get("rule_rank") == 1 for row in settlement["candidates"])
    print("DecisionRAG 规则、边界日期、候选检索与证据关联验证通过。")


if __name__ == "__main__":
    main()
