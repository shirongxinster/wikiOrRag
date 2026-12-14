from __future__ import annotations

import json
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from governance.build import Clause, Document, extract


class Evidence(TypedDict):
    clause: str
    anchor: str


class Case(TypedDict):
    question: str
    as_of: str
    gold: str
    required: list[str]
    evidence: list[Evidence]


def main() -> None:
    directory: Path = Path(__file__).resolve().parent
    root: Path = directory.parents[1]
    dataset: Path = directory / "cases.json"
    cases: dict[str, Case] = json.loads(dataset.read_bytes().decode("utf-8"))
    docs, clauses = extract(root / "raw")
    sources: tuple[str, str] = ("raw/gold_sources/", "raw/gold_sources_batch2/")
    archive: dict[str, Document] = {item["id"]: item for item in docs if item["source"].startswith(sources)}
    if len(archive) != 11:
        raise ValueError(f"预期 11 份原始 HTML，实际 {len(archive)}")
    permitted: dict[str, Clause] = {item["id"]: item for item in clauses if item["document_id"] in archive}
    cited: Counter[str] = Counter()
    for identifier, case in cases.items():
        reference_date: date = date.fromisoformat(case["as_of"])
        if not case["question"].strip() or not case["gold"].strip() or not case["evidence"] or not case["required"]:
            raise ValueError(f"{identifier} 缺少题面、标准答案、必答点或依据")
        for link in case["evidence"]:
            clause: Clause = permitted[link["clause"]]
            if link["anchor"] not in clause["text"]:
                raise ValueError(f"{identifier} 的核对短句未出现在原文条款")
            document: Document = archive[clause["document_id"]]
            if date.fromisoformat(document["published_at"]) > reference_date:
                raise ValueError(f"{identifier} 引用了参考日之后发布的文件")
            cited[document["id"]] += 1
    if cited.keys() != archive.keys():
        raise ValueError(f"尚未覆盖原始文档：{archive.keys() - cited.keys()}")
    record: dict[str, object] = {
        "case_count": len(cases), "cases_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "sources": {doc["source"]: {"sha256": doc["sha256"], "reference_count": cited[i]}
                    for i, doc in archive.items()},
    }
    (directory / "source-manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"通过：{len(cases)} 道题，{len(archive)} 份原始 HTML，{cited.total()} 个原文锚点。")


if __name__ == "__main__":
    main()
