from pathlib import Path

from decisionrag.application import Decision, evaluate_item
from decisionrag.dialogue import Dialogue, continue_dialogue
from decisionrag.dialogue import open_rule_dialogue as open_dialogue
from decisionrag.jev import JEV_MODEL
from decisionrag.retrieval import load_selected
from decisionrag.vectors import OLLAMA_URL


def evaluate(root: Path, item_id: str, facts: dict[str, object]) -> Decision:
    candidate, rules = load_selected(root, item_id, facts)
    return evaluate_item(candidate, rules, facts)


def main() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    common: dict[str, object] = {"as_of": "2026-12-08", "restricted": False, "local_unpaid": False}
    retired = evaluate(root, "retirement", {**common, "retired": True})
    assert retired["missing_attributes"] == ["sealed"]
    retired = evaluate(root, "retirement", {**common, "retired": True, "sealed": True})
    assert retired["status"] == "符合已核实条件" and "注销" in retired["answer"] and retired["evidence"]
    rent: dict[str, object] = {
        **common, "rent_no_home": True, "renting_locally": True, "rent_paid_months": 3,
        "rent_interval_met": True, "rent_type": "商品房", "rent_method": "定额", "rent_region": "长春市区",
        "rent_multi_child": False,
    }
    fixed = evaluate(root, "rent", rent)
    assert fixed["status"] == "符合已核实条件" and "24000" in fixed["answer"]
    public = evaluate(root, "rent", {**rent, "rent_type": "公租房", "rent_actual": "9600"})
    assert public["status"] == "符合已核实条件" and "9600" in public["answer"]
    blocked = evaluate(root, "rent", {**rent, "rent_paid_months": 2})
    assert blocked["status"] == "不符合"
    old = evaluate(root, "rent", {**rent, "as_of": "2025-05-06"})
    assert old["status"] == "需人工核查" and "24000" not in old["answer"]
    actual_facts: dict[str, object] = {**rent, "rent_method": "实际租金", "rent_special": True,
                                        "rent_filed": True, "rent_monthly_contribution": "1600", "rent_actual": "22000"}
    actual = evaluate(root, "rent", actual_facts)
    assert actual["status"] == "符合已核实条件" and "19200" in actual["answer"]
    assert evaluate(root, "rent", {**actual_facts, "rent_filed": False})["status"] == "不符合"
    assert "21000" in evaluate(root, "rent", {**rent, "rent_region": "其他列明地区", "rent_multi_child": True})["answer"]
    assert evaluate(root, "rent", {**rent, "rent_interval_met": False})["status"] == "不符合"
    assert evaluate(root, "retirement", {**common, "retired": True, "sealed": False})["status"] == "不符合"
    retirement: Dialogue = open_dialogue(root, "我退休了，公积金能一次取完吗？", common, OLLAMA_URL, JEV_MODEL)
    assert retirement["decision"]["item_id"] == "retirement" and retirement["pending"] == "sealed"
    retirement = continue_dialogue(root, retirement, "已经封存了", OLLAMA_URL, JEV_MODEL)
    assert "注销" in retirement["reply"] and retirement["decision"]["evidence"]
    rental: Dialogue = open_dialogue(root, "我租房住，想提公积金交房租。", common, OLLAMA_URL, JEV_MODEL)
    assert rental["decision"]["item_id"] == "rent"
    for slot, answer in (
        ("rent_no_home", "我们都没有房"), ("renting_locally", "是"), ("rent_paid_months", "三个月"),
        ("rent_interval_met", "首次"), ("rent_type", "商品房"), ("rent_method", "定额"),
        ("rent_region", "长春市区"), ("rent_multi_child", "一个孩子"),
    ):
        assert rental["pending"] == slot, rental["reply"]
        rental = continue_dialogue(root, rental, answer, OLLAMA_URL, JEV_MODEL)
    assert "24000" in rental["reply"] and rental["decision"]["evidence"]
    print("退休和租房资格、历史口径与额度通过")


if __name__ == "__main__":
    main()
