from __future__ import annotations

from pathlib import Path

from decisionrag.application import Decision, decide
from decisionrag.jev import JEV_MODEL
from decisionrag.vectors import OLLAMA_URL
from scripts.evaluate_new_cases import Case, load_cases


def main() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    cases: dict[str, Case] = load_cases(root / "evaluation/2026-12-10-new-cases.txt")
    expected: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
        ("E18", "30", "cl-84a883146054b8db9dda", ("不能", "超过", "超出", "不符合")),
        ("E19", "40", "cl-3bd79b54934016d9ca18", ("可以", "合规", "允许", "符合", "未超过", "不超过")),
    )
    for key, maximum, clause_id, conclusions in expected:
        case: Case = cases[key]
        result: Decision = decide(root, case["turns"][0], {}, OLLAMA_URL, JEV_MODEL)
        answer: str = result["answer"]
        print(key, result["status"], answer, [entry["id"] for entry in result["evidence"]], flush=True)
        assert result["facts"]["as_of"] == case["as_of"], key
        assert result["status"] == "政策答复", key
        assert "35" in answer and any(word in answer for word in conclusions), key
        if key == "E18":
            assert maximum in answer, key
        assert clause_id in {entry["id"] for entry in result["evidence"]}, key


if __name__ == "__main__":
    main()
