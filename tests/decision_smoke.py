from pathlib import Path

from decisionrag.application import Decision, decide_with_rules, evaluate_item, extract_facts
from decisionrag.jev import JEV_MODEL
from decisionrag.retrieval import load_knowledge, query
from decisionrag.types import Candidate
from decisionrag.vectors import OLLAMA_URL


def verify_rules(root: Path) -> None:
    _, rules, _ = load_knowledge(root)
    departure: Candidate = query(root, "离职提取", {}, 1)["candidates"][0]
    facts: dict[str, object] = {
        "as_of": "2026-12-08", "terminated": True, "sealed_at": "2026-06-08",
        "elsewhere": False, "local_unpaid": False, "restricted": False,
    }
    approved: Decision = evaluate_item(departure, rules, facts)
    assert approved["status"] == "符合已核实条件" and "12 个月" in approved["answer"]
    assert evaluate_item(departure, rules, {**facts, "local_unpaid": True})["status"] == "需人工核查"
    assert evaluate_item(departure, rules, {**facts, "restricted": True})["status"] == "不符合"
    assert evaluate_item(departure, rules, {**facts, "as_of": "2026-12-07"})["status"] == "不符合"
    assert "terminated" not in extract_facts("如果离职半年了，可以取公积金吗？", {})
    renovation: Candidate = query(root, "装修提取", {}, 1)["candidates"][0]
    facts = {
        "as_of": "2027-03-20", "self_owned": True, "home_province": "吉林省",
        "household_unpaid": False, "purchase_date": "2026-09-20", "area": "95.5",
        "restricted": False, "other_home_used": False, "used_count": 0,
    }
    approved = evaluate_item(renovation, rules, facts)
    assert approved["status"] == "符合已核实条件" and "95500.00" in approved["answer"]
    blocked: Decision = evaluate_item(renovation, rules, {**facts, "used_count": 1})
    assert blocked["status"] == "不符合" and "95500.00" not in blocked["answer"]
    assert evaluate_item(renovation, rules, {**facts, "as_of": "2026-10-11"})["status"] == "需人工核查"
    beyond: Decision = evaluate_item(renovation, rules, {**facts, "as_of": "2031-09-21"})
    assert beyond["missing_attributes"] == ["deed_start"]
    older: Decision = evaluate_item(renovation, rules, {**facts, "as_of": "2031-09-21", "deed_start": "2016-09-21"})
    assert older["status"] == "符合已核实条件"


def main() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    verify_rules(root)
    result: Decision = decide_with_rules(root, "我离职半年了，能不能取公积金？", {"as_of": "2026-12-08"}, OLLAMA_URL, JEV_MODEL)
    assert result["item_id"] == "departure" and result["status"] == "需补充信息"
    assert "sealed_at" in result["missing_attributes"]
    assert "sealed_at" not in result["facts"]
    print(result["answer"])
    renovation: Decision = decide_with_rules(
        root, "我想申请装修提取，房屋在吉林省，建筑面积95.5平方米，买房合同备案于2026年9月20日。",
        {"as_of": "2027-03-20", "self_owned": True, "household_unpaid": False,
         "restricted": False, "other_home_used": False, "used_count": 0},
        OLLAMA_URL, JEV_MODEL,
    )
    assert renovation["item_id"] == "renovation" and renovation["status"] == "符合已核实条件"
    assert "95500.00" in renovation["answer"] and renovation["evidence"]
    print(renovation["answer"])


if __name__ == "__main__":
    main()
