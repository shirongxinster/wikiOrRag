from pathlib import Path

from decisionrag.application import Decision, evaluate_item, extract_facts
from decisionrag.dialogue import Dialogue, continue_dialogue
from decisionrag.dialogue import open_rule_dialogue as open_dialogue
from decisionrag.jev import JEV_MODEL
from decisionrag.retrieval import load_selected
from decisionrag.vectors import OLLAMA_URL


def evaluate(root: Path, item: str, facts: dict[str, object]) -> Decision:
    candidate, rules = load_selected(root, item, facts)
    return evaluate_item(candidate, rules, facts)


def main() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    material_facts: dict[str, object] = {"as_of": "2026-12-08"}
    opening: str = "首次提取公积金用于提前部分偿还商业贷款，"
    full: Dialogue = open_dialogue(root, opening + "需要提供哪些材料？", material_facts, OLLAMA_URL, JEV_MODEL)
    assert full["decision"]["policy_rules"] == ("repayment-contract-materials", "repayment-early-materials")
    assert all(point in full["reply"] for point in ("借款合同", "入账凭证", "未来12个月"))
    assert full["decision"]["evidence"]
    extra: Dialogue = open_dialogue(root, opening + "需要额外提供哪些材料？", material_facts, OLLAMA_URL, JEV_MODEL)
    assert extra["decision"]["policy_rules"] == ("repayment-early-materials",)
    assert "入账凭证" in extra["reply"] and "借款合同" not in extra["reply"]
    assert extra["decision"]["evidence"]
    common: dict[str, object] = {"as_of": "2026-12-08", "restricted": False, "housing_eligible": True,
                                "housing_interval_met": True, "housing_local": True, "local_unpaid": False}
    purchase: dict[str, object] = {
        **common, "purchase_kind": "二手房", "purchase_paid_trade": True, "purchase_already_used": False,
        "purchase_proof_date": "2026-06-08", "purchase_cap_base": "500000",
    }
    allowed = evaluate(root, "purchase", purchase)
    assert allowed["status"] == "符合已核实条件" and "500000" in allowed["answer"] and allowed["evidence"]
    assert evaluate(root, "purchase", {**purchase, "purchase_proof_date": "2026-06-09"})["status"] == "不符合"
    assert evaluate(root, "purchase", {**purchase, "purchase_proof_date": "2024-12-07"})["status"] == "需人工核查"
    assert evaluate(root, "purchase", {**purchase, "purchase_paid_trade": False})["status"] == "不符合"
    repayment: dict[str, object] = {**common, "repay_lender": "非市公积金贷款", "repay_kind": "按年提取",
                                    "repay_months": 2, "repay_first": True, "repay_period_amount": "23880", "repay_repledged": False}
    annual = evaluate(root, "repayment", repayment)
    assert annual["status"] == "符合已核实条件" and "23880" in annual["answer"] and annual["evidence"]
    assert evaluate(root, "repayment", {**repayment, "repay_months": 1})["status"] == "不符合"
    early: dict[str, object] = {**repayment, "repay_kind": "提前部分还款", "repay_event_date": "2026-11-01",
                                "repay_cash_amount": "35000", "repay_event_used": False}
    assert "35000" in evaluate(root, "repayment", early)["answer"]
    assert "repay_kind" not in extract_facts("商贷还没有结清，怎么提公积金？", {})
    assert evaluate(root, "repayment", {**early, "repay_event_date": "2025-12-07"})["status"] == "不符合"
    assert evaluate(root, "repayment", {**early, "repay_event_used": True})["status"] == "不符合"
    assert evaluate(root, "repayment", {**early, "repay_kind": "结清"})["status"] == "需人工核查"
    assert evaluate(root, "repayment", {**early, "repay_kind": "结清", "repay_lender": "市公积金贷款",
                                        "repay_overlap": False})["status"] == "符合已核实条件"
    assert evaluate(root, "repayment", {**repayment, "repay_kind": "约定提取", "repay_linked": False})["status"] == "不符合"
    home: Dialogue = open_dialogue(root, "我买了二手房，想办购房提取公积金。", common, OLLAMA_URL, JEV_MODEL)
    assert home["decision"]["item_id"] == "purchase"
    for key, answer in (
        ("purchase_paid_trade", "实际买卖"), ("purchase_already_used", "没提过"),
        ("purchase_proof_date", "2026年6月8日"), ("purchase_cap_base", "50万元"),
    ):
        assert home["pending"] == key, home["reply"]
        home = continue_dialogue(root, home, answer, OLLAMA_URL, JEV_MODEL)
    assert "500000" in home["reply"] and home["decision"]["evidence"]
    loan: Dialogue = open_dialogue(root, "我的商业贷款想按年提取公积金还房贷。", common, OLLAMA_URL, JEV_MODEL)
    assert loan["decision"]["item_id"] == "repayment"
    for key, answer in (
        ("repay_repledged", "没有重新抵押"), ("repay_months", "2个月"), ("repay_first", "首次"),
        ("repay_period_amount", "23880元"),
    ):
        assert loan["pending"] == key, loan["reply"]
        if key == "repay_period_amount":
            assert "未来 12 个月" in loan["reply"]
        loan = continue_dialogue(root, loan, answer, OLLAMA_URL, JEV_MODEL)
    assert "23880" in loan["reply"] and loan["decision"]["evidence"]
    print("购房与还贷决策边界通过")


if __name__ == "__main__":
    main()
