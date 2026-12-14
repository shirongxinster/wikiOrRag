from pathlib import Path

from decisionrag.dialogue import continue_dialogue
from decisionrag.dialogue import open_rule_dialogue as open_dialogue
from decisionrag.jev import JEV_MODEL
from decisionrag.vectors import OLLAMA_URL


def main() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    state = open_dialogue(root, "我离职半年了，能不能取公积金？", {"as_of": "2026-12-08"}, OLLAMA_URL, JEV_MODEL)
    assert state["pending"] == "sealed_at"
    early = continue_dialogue(root, state, "现在还在异地缴存", OLLAMA_URL, JEV_MODEL)
    assert early["decision"]["status"] == "不符合" and early["pending"] is None
    state = continue_dialogue(root, state, "6月8号", OLLAMA_URL, JEV_MODEL)
    assert "年份" in state["reply"] and "sealed_at" not in state["decision"]["facts"]
    state = continue_dialogue(root, state, "2026年", OLLAMA_URL, JEV_MODEL)
    assert state["pending"] == "elsewhere"
    state = continue_dialogue(root, state, "现在还在异地缴存", OLLAMA_URL, JEV_MODEL)
    assert state["decision"]["status"] == "不符合" and state["decision"]["evidence"]
    state = continue_dialogue(root, state, "刚说错了，没有", OLLAMA_URL, JEV_MODEL)
    assert state["decision"]["facts"]["elsewhere"] is False and state["pending"] == "local_unpaid"
    state = continue_dialogue(root, state, "有", OLLAMA_URL, JEV_MODEL)
    assert state["decision"]["status"] == "需人工核查"
    state = continue_dialogue(
        root, state, "换个问题，我想问装修提取。房屋在吉林省，合同备案于2026年9月20日，拟于2027年3月20日申请。",
        OLLAMA_URL, JEV_MODEL,
    )
    assert state["decision"]["item_id"] == "renovation"
    assert "sealed_at" not in state["decision"]["facts"]
    assert state["pending"] == "self_owned"
    for expected, answer in (
        ("self_owned", "是"), ("household_unpaid", "没有"), ("restricted", "不在限制期间"),
        ("other_home_used", "没有"), ("used_count", "零次"), ("area", "95.5平米"),
    ):
        assert state["pending"] == expected
        state = continue_dialogue(root, state, answer, OLLAMA_URL, JEV_MODEL)
    assert state["decision"]["status"] == "符合已核实条件" and state["decision"]["evidence"]
    assert "95500.00" in state["reply"]
    state = continue_dialogue(root, state, "更正一下，120平米", OLLAMA_URL, JEV_MODEL)
    assert "100000.00" in state["reply"]
    print("多轮追问、更正、规则提前结束及切换事项通过")


if __name__ == "__main__":
    main()
