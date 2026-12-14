from pathlib import Path

from decisionrag.retrieval import load_knowledge, query, query_hybrid
from decisionrag.types import Candidate, DecisionResponse, Item
from decisionrag.vectors import OLLAMA_URL, VectorIndex, load_index, vector_scores


def main() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    question: str = "已经不在原公司上班了，账上的钱可以拿走吗？"
    index: VectorIndex = load_index(root, OLLAMA_URL)
    lexical: DecisionResponse = query(root, question, {}, 5)
    hybrid: DecisionResponse = query_hybrid(root, question, {}, 5, index, OLLAMA_URL)
    items, _, _ = load_knowledge(root)
    assert set(index["vectors"]) == {item["id"] for item in items}
    assert lexical["candidates"] == []
    best: Candidate = hybrid["candidates"][0]
    assert best["item_id"] == "departure"
    assert best["vector_rank"] == 1
    assert best["lexical_rank"] is None
    assert best["evidence"] and best["assessments"]
    explicit: DecisionResponse = query_hybrid(root, "装修提取", {}, 3, index, OLLAMA_URL)
    assert explicit["candidates"][0]["item_id"] == "renovation"
    assert explicit["candidates"][0]["lexical_rank"] == 1
    changed: list[Item] = [{**items[0], "description": items[0]["description"] + "已修改"}, *items[1:]]
    try:
        vector_scores(question, changed, index, OLLAMA_URL)
    except ValueError as error:
        assert "重新构建" in str(error)
    else:
        raise AssertionError("事项内容变化后仍使用了旧索引")
    print("词项召回", [item["item_id"] for item in lexical["candidates"]])
    print("混合召回", [(item["item_id"], item["lexical_rank"], item["vector_rank"]) for item in hybrid["candidates"]])


if __name__ == "__main__":
    main()
