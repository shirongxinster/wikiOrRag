from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict, cast
from urllib.request import Request, urlopen

from decisionrag.types import Item


OLLAMA_URL: str = "http://127.0.0.1:11434"
EMBEDDING_MODEL: str = "qwen3-embedding:8b-2k"
INDEX_PATH: str = "knowledge/item_vectors.json"
INPUT_FORMAT: int = 1
QUERY_INSTRUCTION: str = "Instruct: Given a Chinese housing provident fund question, retrieve the relevant service item.\nQuery: "


class VectorIndex(TypedDict):
    input_format: int
    model: str
    model_digest: str
    items_digest: str
    vectors: dict[str, list[float]]


def _request(url: str, route: str, body: dict[str, object] | None) -> dict[str, object]:
    payload: bytes | None = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    request: Request = Request(url.rstrip("/") + route, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return cast(dict[str, object], json.load(response))


def _model_digest(url: str, model: str) -> str:
    entries: list[dict[str, object]] = cast(list[dict[str, object]], _request(url, "/api/tags", None)["models"])
    for entry in entries:
        if entry["name"] == model and "embedding" in cast(list[str], entry.get("capabilities", ["embedding"])):
            return cast(str, entry["digest"])
    raise ValueError(f"Ollama 缺少指定的嵌入模型 {model}")


def _embed(url: str, model: str, inputs: list[str]) -> list[list[float]]:
    response: dict[str, object] = _request(url, "/api/embed", {"model": model, "input": inputs, "truncate": False})
    vectors: list[list[float]] = cast(list[list[float]], response["embeddings"])
    if len(vectors) != len(inputs):
        raise ValueError("Ollama 返回的向量数与请求不符")
    return [_normalize(vector) for vector in vectors]


def _normalize(vector: list[float]) -> list[float]:
    length: float = math.hypot(*vector)
    if not math.isfinite(length) or length == 0:
        raise ValueError("向量为空、为零或包含非有限数值")
    return [value / length for value in vector]


def _passages(items: list[Item]) -> dict[str, str]:
    return {
        item["id"]: "\n".join((item["name"], "、".join(item["aliases"]), item["description"]))
        for item in sorted(items, key=lambda item: item["id"])
    }


def _items_digest(passages: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(passages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _read_items(root: Path) -> list[Item]:
    return cast(list[Item], json.loads((root / "knowledge/items.json").read_text(encoding="utf-8")))


def build_index(root: Path, url: str, model: str) -> VectorIndex:
    passages: dict[str, str] = _passages(_read_items(root))
    if not passages:
        raise ValueError("事项清单为空")
    digest: str = _model_digest(url, model)
    vectors: dict[str, list[float]] = dict(zip(passages, _embed(url, model, list(passages.values())), strict=True))
    if len({len(vector) for vector in vectors.values()}) != 1:
        raise ValueError("事项向量的维度不一致")
    if _model_digest(url, model) != digest or _passages(_read_items(root)) != passages:
        raise ValueError("索引构建期间模型或事项内容发生变化，请重新构建")
    index: VectorIndex = {"input_format": INPUT_FORMAT, "model": model, "model_digest": digest,
                          "items_digest": _items_digest(passages), "vectors": vectors}
    target: Path = root / INDEX_PATH
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as stream:
        temporary: Path = Path(stream.name)
        try:
            json.dump(index, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return index


def load_index(root: Path, url: str) -> VectorIndex:
    target: Path = root / INDEX_PATH
    if not target.is_file():
        raise FileNotFoundError("请先运行 python -m decisionrag.vectors 构建事项向量索引")
    index: VectorIndex = cast(VectorIndex, json.loads(target.read_text(encoding="utf-8")))
    if index["model_digest"] != _model_digest(url, index["model"]):
        raise ValueError("嵌入模型已变更，请重新构建事项向量索引")
    return index


def vector_scores(text: str, items: list[Item], index: VectorIndex, url: str) -> dict[str, float]:
    passages: dict[str, str] = _passages(items)
    vectors: dict[str, list[float]] = index["vectors"]
    if index["input_format"] != INPUT_FORMAT or index["items_digest"] != _items_digest(passages) or vectors.keys() != passages.keys():
        raise ValueError("事项或输入格式已变更，请重新构建事项向量索引")
    question: list[float] = _embed(url, index["model"], [QUERY_INSTRUCTION + text])[0]
    return {
        item_id: math.fsum(left * right for left, right in zip(question, vector, strict=True))
        for item_id, vector in vectors.items()
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="构建公积金事项向量索引")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--model", default=EMBEDDING_MODEL)
    args: argparse.Namespace = parser.parse_args()
    index: VectorIndex = build_index(Path(__file__).resolve().parents[1], args.ollama_url, args.model)
    print(f"已索引 {len(index['vectors'])} 个事项，模型 {index['model']}，维度 {len(next(iter(index['vectors'].values())))}")


if __name__ == "__main__":
    main()
