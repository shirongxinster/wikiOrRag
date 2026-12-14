from __future__ import annotations

from datetime import date
from calendar import monthrange
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import cast

from decisionrag.types import Expression, Rule, RuleAssessment


_UNKNOWN: object = object()


def active(rule: Rule, day: str) -> bool:
    start: str | None = rule.get("effective_from")
    end: str | None = rule.get("effective_until")
    return (start is None or start <= day) and (end is None or day <= end)


def rule_dependencies(rule_ids: tuple[str, ...], rules: dict[str, Rule]) -> list[Rule]:
    ordered: dict[str, Rule] = {}
    visiting: set[str] = set()

    def visit(rule_id: str) -> None:
        if rule_id in visiting:
            raise ValueError(f"政策规则存在循环依赖：{rule_id}")
        if rule_id in ordered:
            return
        rule: Rule = rules[rule_id]
        visiting.add(rule_id)
        for parent in rule.get("depends_on", []):
            visit(parent)
        visiting.remove(rule_id)
        ordered[rule_id] = rule

    for rule_id in rule_ids:
        visit(rule_id)
    return list(ordered.values())


def _compare(left: object, operator: str, right: object) -> bool | object:
    if left is _UNKNOWN:
        return _UNKNOWN
    if operator == "eq":
        return left == right
    if operator == "neq":
        return left != right
    if operator in {"amount_gte", "amount_multiple"}:
        left_amount: Decimal = Decimal(str(left))
        right_amount: Decimal = Decimal(str(right))
        if operator == "amount_gte":
            return left_amount >= right_amount
        return left_amount % right_amount == 0
    if operator not in {"gte", "lte", "gt", "lt"}:
        raise ValueError(f"未知比较运算符：{operator}")
    try:
        if isinstance(left, (int, float, Decimal)) and isinstance(right, (int, float, Decimal)):
            left_number: Decimal = Decimal(str(left))
            right_number: Decimal = Decimal(str(right))
            return {"gte": left_number >= right_number, "lte": left_number <= right_number,
                    "gt": left_number > right_number, "lt": left_number < right_number}[operator]
        if isinstance(left, str) and isinstance(right, str):
            left_date: date = date.fromisoformat(left)
            right_date: date = date.fromisoformat(right)
            return {"gte": left_date >= right_date, "lte": left_date <= right_date,
                    "gt": left_date > right_date, "lt": left_date < right_date}[operator]
        return _UNKNOWN
    except ValueError:
        return _UNKNOWN


def _elapsed(attributes: dict[str, object], expression: Expression) -> bool | object:
    start: str = expression["start"]
    end: str = expression["end"]
    if start not in attributes or end not in attributes:
        return _UNKNOWN
    try:
        begin: date = date.fromisoformat(cast(str, attributes[start]))
        finish: date = date.fromisoformat(cast(str, attributes[end]))
        value: int = int(cast(int, expression["value"]))
        unit: str = expression["unit"]
        if unit == "day":
            return _compare((finish - begin).days, expression["comparison"], value)
        if unit not in {"month", "year"}:
            raise ValueError(f"未知日期单位：{unit}")
        offset: int = value * (12 if unit == "year" else 1)
        year_delta, month_index = divmod(begin.month - 1 + offset, 12)
        year: int = begin.year + year_delta
        month: int = month_index + 1
        anniversary: date = date(year, month, min(begin.day, monthrange(year, month)[1]))
        return _compare(finish.isoformat(), expression["comparison"], anniversary.isoformat())
    except (TypeError, ValueError):
        return _UNKNOWN


def evaluate_expression(expression: Expression, attributes: dict[str, object]) -> bool | object:
    operator: str = expression.get("op", "")
    if operator == "and":
        values: list[bool | object] = [evaluate_expression(arg, attributes) for arg in expression["args"]]
        return False if any(value is False for value in values) else _UNKNOWN if any(value is _UNKNOWN for value in values) else True
    if operator == "or":
        values = [evaluate_expression(arg, attributes) for arg in expression["args"]]
        return True if any(value is True for value in values) else _UNKNOWN if any(value is _UNKNOWN for value in values) else False
    if operator == "not":
        value: bool | object = evaluate_expression(expression["args"][0], attributes)
        return _UNKNOWN if value is _UNKNOWN else not cast(bool, value)
    if operator == "elapsed_calendar":
        return _elapsed(attributes, expression)
    if operator == "":
        return True
    attribute: str = expression["attribute"]
    return _compare(attributes.get(attribute, _UNKNOWN), operator, expression.get("value"))


def formula_value(expression: Expression, attributes: dict[str, object]) -> Decimal | object:
    operator: str = expression.get("op", "")
    if operator == "min":
        values: list[Decimal | object] = [formula_value(arg, attributes) for arg in expression["args"]]
        return _UNKNOWN if any(value is _UNKNOWN for value in values) else min(cast(Decimal, value) for value in values)
    if operator == "subtract":
        left, right = (formula_value(arg, attributes) for arg in expression["args"])
        return _UNKNOWN if left is _UNKNOWN or right is _UNKNOWN else cast(Decimal, left) - cast(Decimal, right)
    if operator == "multiply":
        values = [formula_value(arg, attributes) for arg in expression["args"]]
        return _UNKNOWN if any(value is _UNKNOWN for value in values) else cast(Decimal, values[0]) * cast(Decimal, values[1])
    if "attribute" in expression:
        value: object = attributes.get(expression["attribute"], _UNKNOWN)
        if value is _UNKNOWN:
            return _UNKNOWN
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return _UNKNOWN
    if "value" in expression:
        try:
            return Decimal(str(expression["value"]))
        except InvalidOperation:
            return _UNKNOWN
    raise ValueError(f"未知公式表达式：{expression}")


def _missing_attributes(expression: Expression, attributes: dict[str, object]) -> list[str]:
    missing: list[str] = []
    if "attribute" in expression and expression["attribute"] not in attributes:
        missing.append(expression["attribute"])
    if expression.get("op") == "elapsed_calendar":
        if expression["start"] not in attributes:
            missing.append(expression["start"])
        if expression["end"] not in attributes:
            missing.append(expression["end"])
    for key in ("args", "formula"):
        value: object = expression.get(key)
        if isinstance(value, list):
            for child in value:
                if isinstance(child, dict):
                    missing.extend(_missing_attributes(cast(Expression, child), attributes))
    return list(dict.fromkeys(missing))


def rule_attributes(rule: Rule) -> set[str]:
    return set(_missing_attributes(rule.get("condition", {}), {})) | set(_missing_attributes(rule.get("formula", {}), {}))


def assess_rule(rule: Rule, attributes: dict[str, object]) -> RuleAssessment:
    condition: Expression = rule.get("condition", {})
    condition_result: bool | object = evaluate_expression(condition, attributes)
    status: str = "待核查" if rule["review_status"] != "原文核对" else "已关联" if not condition and "formula" not in rule else "满足" if condition_result is True else "不满足" if condition_result is False else "信息不足"
    value: object = None
    if status == "满足" and "formula" in rule:
        value = formula_value(rule["formula"], attributes)
        if isinstance(value, Decimal):
            value = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        else:
            value = None
    missing: list[str] = []
    if "condition" in rule:
        missing.extend(_missing_attributes(rule["condition"], attributes))
    if "formula" in rule:
        missing.extend(_missing_attributes(rule["formula"], attributes))
    return {"rule_id": rule["id"], "status": status, "result": rule["result"],
            "missing_attributes": list(dict.fromkeys(missing)), "value": value,
            "evidence_ids": rule["evidence_ids"]}
