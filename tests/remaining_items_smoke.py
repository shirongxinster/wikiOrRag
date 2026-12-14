from pathlib import Path

from decisionrag.application import Decision, evaluate_item
from decisionrag.dialogue import Dialogue, continue_dialogue
from decisionrag.dialogue import open_rule_dialogue as open_dialogue
from decisionrag.jev import JEV_MODEL
from decisionrag.retrieval import load_selected
from decisionrag.vectors import OLLAMA_URL


ROOT: Path = Path(__file__).resolve().parents[1]
COMMON: dict[str, object] = {"as_of": "2026-12-08", "restricted": False, "local_unpaid": False}


def evaluate(item_id: str, facts: dict[str, object]) -> Decision:
    merged: dict[str, object] = {**COMMON, **facts}
    candidate, rules = load_selected(ROOT, item_id, merged)
    return evaluate_item(candidate, rules, merged)


def disability_smoke() -> None:
    facts: dict[str, object] = {"disability_proof": True, "terminated": True, "sealed": True, "disability_termination_proof": True}
    assert evaluate("disability", facts)["status"] == "符合已核实条件"
    assert evaluate("disability", {**facts, "disability_proof": False})["status"] == "不符合"
    assert evaluate("disability", {**facts, "sealed": False})["status"] == "不符合"
    assert evaluate("disability", {**facts, "terminated": False})["status"] == "不符合"
    assert evaluate("disability", {**facts, "restricted": True})["status"] == "不符合"
    assert evaluate("disability", {**facts, "local_unpaid": True})["status"] == "需人工核查"
    assert evaluate("departure", {"terminated": True, "elsewhere": False, "sealed_at": "2026-11-08"})["status"] == "不符合"
    state: Dialogue = open_dialogue(ROOT, "因工伤完全丧失劳动能力，想把公积金取出来，刚离职", COMMON, OLLAMA_URL, JEV_MODEL)
    assert state["decision"]["item_id"] == "disability", state["decision"]
    assert state["decision"]["facts"].get("terminated") is True
    for key, answer in (("disability_proof", "已经拿到鉴定结论了"), ("disability_termination_proof", "拿到离职证明了"), ("sealed", "已经封存了")):
        assert state["pending"] == key, state["reply"]
        state = continue_dialogue(ROOT, state, answer, OLLAMA_URL, JEV_MODEL)
    assert state["decision"]["status"] == "符合已核实条件" and "注销" in state["reply"] and state["decision"]["evidence"]
    ordinary: Dialogue = open_dialogue(ROOT, "我正常辞职了，公积金现在能不能取出来？", COMMON, OLLAMA_URL, JEV_MODEL)
    assert ordinary["decision"]["item_id"] == "departure" and ordinary["pending"] == "sealed_at", ordinary["decision"]
    print("完全丧失劳动能力与普通离职对照通过")



# 后续事项的资格边界和双来源核查均走实际规则引擎
def further_rule_smoke() -> None:
    cases: list[tuple[str, dict[str, object], str]] = [
        ("emigration", {"emigration_settled": True, "emigration_proof": "定居签证或户籍注销材料", "sealed_at": "2026-11-08"}, "需人工核查"),
        ("emigration", {"emigration_settled": True, "emigration_proof": "定居签证或户籍注销材料", "sealed_at": "2026-06-08"}, "符合已核实条件"),
        ("assistance", {"assistance_active": True, "assistance_proof": True}, "符合已核实条件"),
        ("assistance", {"assistance_active": False}, "不符合"),
        ("inheritance", {"inheritance_death": True, "sealed": True, "inheritance_kind": "直系亲属收款至职工账户", "inheritance_documents": True}, "符合已核实条件"),
        ("flexible", {"flexible_worker": True, "sealed_at": "2026-06-09"}, "不符合"),
        ("flexible", {"flexible_worker": True, "sealed_at": "2026-06-08"}, "符合已核实条件"),
        ("construction", {"construction_kind": "大修", "construction_owned": True, "construction_documents": True, "construction_grade": False}, "不符合"),
        ("elevator", {"elevator_eligible_home": True, "housing_interval_met": True, "elevator_used": False, "elevator_registered": "2024-12-07"}, "不符合"),
        ("emergency", {"emergency_kind": "临时救助", "emergency_hardship": True, "emergency_date": "2025-12-07"}, "不符合"),
        ("certificate", {"certificate_local_deposit": True, "certificate_kind": "配偶代办"}, "可申请办理"),
        ("loan", {"loan_kind": "新房", "loan_disqualified": True}, "不符合"),
    ]
    for item_id, facts, expected in cases:
        decision: Decision = evaluate(item_id, facts)
        assert decision["status"] == expected, (item_id, facts, decision["status"], decision["answer"])
        assert decision["evidence"], (item_id, facts)
    conflict: Decision = evaluate("emigration", cases[0][1])
    assert any("封存满半年" in str(source["text"]) for source in conflict["evidence"])
    assert any("账户封存后" in str(source["text"]) for source in conflict["evidence"])
    passport: Decision = evaluate("emigration", {**cases[1][1], "emigration_proof": "只有外国护照"})
    assert passport["status"] == "需人工核查" and "仅持外国护照" in passport["answer"] and passport["evidence"]
    early: dict[str, object] = {"loan_kind": "提前还款", "loan_active": True, "loan_early_overdue": False,
                                "loan_early_kind": "部分还款"}
    assert evaluate("loan", {**early, "loan_early_amount": "30500"})["status"] == "不符合"
    assert evaluate("loan", {**early, "loan_early_amount": "30000"})["status"] == "符合已核实条件"
    assert evaluate("loan", {**early, "loan_early_kind": "全部结清", "loan_early_overdue": True})["status"] == "不符合"
    print("后续九项规则边界及出境定居双来源通过")



def further_dialogue_smoke() -> None:
    cases: list[tuple[str, str, dict[str, str], str, str]] = [
        ("emigration", "要移民长期住国外，长春公积金怎么拿出来？",
         {"emigration_settled": "是", "emigration_proof": "有定居签证", "sealed_at": "2026年11月8日"}, "需人工核查", "封存满半年"),
        ("assistance", "我吃城镇低保，公积金能取出来一点吗？",
         {"assistance_active": "是", "assistance_proof": "有"}, "符合已核实条件", "账户余额"),
        ("inheritance", "我爸去世了，我想提他公积金里的余额。",
         {"inheritance_kind": "直系亲属", "inheritance_death": "是", "sealed": "已经封存了",
          "inheritance_documents": "能"}, "符合已核实条件", "死亡职工名下"),
        ("flexible", "我是自己交公积金的灵活就业人员，可以销户取余额吗？",
         {"flexible_worker": "是", "sealed_at": "2026年6月8日"}, "符合已核实条件", "销户"),
        ("construction", "我家旧房被鉴定为D级，想提公积金付结构加固的大修费用。",
         {"construction_kind": "大修", "housing_interval_met": "不涉及", "construction_owned": "是",
          "construction_documents": "有", "construction_used": "没有", "construction_grade": "是",
          "construction_ready": "2024年12月8日", "construction_cost": "4.5万"}, "符合已核实条件", "45000.00"),
        ("elevator", "父母住的老楼加装电梯，我能拿公积金付我家那份吗？",
         {"housing_interval_met": "不涉及", "elevator_eligible_home": "是", "elevator_used": "没有",
          "elevator_registered": "2024年12月8日", "elevator_cost": "3万"}, "符合已核实条件", "30000.00"),
        ("emergency", "家里遭火灾突发困难，拿到政府临时救助后，能不能提公积金？",
         {"emergency_kind": "政府临时救助", "emergency_hardship": "是", "emergency_date": "2025年12月8日",
          "emergency_used": "没有", "emergency_cost": "6万元", "emergency_aid": "2万元"}, "符合已核实条件", "40000.00"),
        ("certificate", "长春缴的公积金，要去外地办房贷，媳妇能替我开缴存证明吗？",
         {"certificate_kind": "配偶代办", "certificate_local_deposit": "是"}, "可申请办理", "结婚证"),
        ("loan", "准备在长春买套二手房，想申请公积金贷款，怎么办？",
         {"loan_kind": "二手房", "loan_capacity": "是", "loan_repayment_ok": "是", "loan_down_paid": "是",
          "loan_disqualified": "没有", "loan_history_ok": "是", "loan_account_ok": "是", "loan_months": "半年",
          "loan_term": "30年", "loan_home_age": "20年", "loan_male": "是", "loan_maturity_age": "68岁"},
         "符合已核实条件", "30日内"),
        ("loan", "我正在还长春公积金贷款，想直接自费提前还一部分，该怎么办？",
         {"loan_kind": "提前还款", "loan_active": "是", "loan_early_overdue": "没有", "loan_early_kind": "部分还款",
          "loan_early_amount": "3万元"}, "符合已核实条件", "以千元为单位"),
    ]
    for item_id, opening, replies, expected, excerpt in cases:
        state: Dialogue = open_dialogue(ROOT, opening, COMMON, OLLAMA_URL, JEV_MODEL)
        assert state["decision"]["item_id"] == item_id, state["decision"]
        turns: int = 0
        while (key := state["pending"]) is not None:
            assert key in replies and turns < len(replies), (item_id, key, state["reply"])
            state = continue_dialogue(ROOT, state, replies[key], OLLAMA_URL, JEV_MODEL)
            turns += 1
        assert turns >= 1 and state["decision"]["status"] == expected and excerpt in state["reply"], state["decision"]
        assert all(source["text"] and source["source_spans"] for source in state["decision"]["evidence"])
        assert state["decision"]["evidence"]
    candidate, _ = load_selected(ROOT, "loan", COMMON)
    assert "自费提前偿还" in candidate.get("intent_description", ""), candidate["name"]
    repayment: Dialogue = open_dialogue(ROOT, "我用现金结清了商业住房贷款，想办理结清提取公积金。", COMMON, OLLAMA_URL, JEV_MODEL)
    assert repayment["decision"]["item_id"] == "repayment", repayment["decision"]
    print("后续九项真实 Jev 事项识别、补答和原文引用通过")


if __name__ == "__main__":
    disability_smoke()
    further_rule_smoke()
    further_dialogue_smoke()
