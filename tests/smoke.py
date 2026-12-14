from __future__ import annotations

import hashlib
import json
import re
from html import unescape
from pathlib import Path
from typing import cast
from urllib.parse import unquote

from governance.build import Clause, Document
from governance.curate import Item, PublishedRelation, PublishedRule
from governance.source import normalise


def main() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    out: Path = root / "knowledge"
    docs: list[Document] = cast(list[Document], json.loads((out / "documents.json").read_text(encoding="utf-8")))
    clauses: list[Clause] = cast(list[Clause], json.loads((out / "clauses.json").read_text(encoding="utf-8")))
    rules: list[PublishedRule] = cast(list[PublishedRule], json.loads((out / "rules.json").read_text(encoding="utf-8")))
    items: list[Item] = cast(list[Item], json.loads((out / "items.json").read_text(encoding="utf-8")))
    relations: list[PublishedRelation] = cast(list[PublishedRelation], json.loads((out / "relations.json").read_text(encoding="utf-8")))
    coverage: dict[str, object] = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    wiki_evidence: dict[str, list[str]] = cast(dict[str, list[str]], coverage["wiki_direct_evidence_ids"])
    assert len(docs) >= 11
    clause_by_id: dict[str, Clause] = {clause["id"]: clause for clause in clauses}
    assert len(clause_by_id) == len(clauses)
    sources: dict[str, str] = {}
    for doc in docs:
        raw: bytes = (root / doc["source"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == doc["sha256"]
        sources[doc["id"]] = raw.decode("utf-8-sig")
    for clause in clauses:
        original: str = sources[clause["document_id"]]
        for block in clause["blocks"]:
            for span in block["spans"] + block["context_spans"]:
                assert 0 <= span["start"] < span["end"] <= len(original)
            if block["kind"] != "table_row":
                reconstructed: str = normalise("".join(unescape(original[s["start"]:s["end"]]) for s in block["spans"]))
                assert reconstructed == block["text"]
    assert any("跨行继承单元格" in block["table_context"] and "序号" in block["table_context"]
               for clause in clauses for block in clause["blocks"])
    assert all(r["evidence_ids"] and set(r["evidence_ids"]) <= clause_by_id.keys() for r in rules)
    assert all(r["evidence_ids"] and set(r["evidence_ids"]) <= clause_by_id.keys() for r in relations)
    for item in items:
        wiki: Path = out / "wiki" / (item["id"] + ".md")
        page: str = wiki.read_text(encoding="utf-8")
        assert all(f'id="{identifier}"' in page for identifier in item["evidence_ids"])
        assert all(page.count(f'id="{identifier}"') == 1 for identifier in wiki_evidence.get(item["id"], []))
        assert all((wiki.parent / unquote(href)).is_file() for href in re.findall(r"\[归档 HTML\]\(([^)]+)\)", page))
    purchase_page: str = (out / "wiki" / "purchase.md").read_text(encoding="utf-8")
    loan_page: str = (out / "wiki" / "loan.md").read_text(encoding="utf-8")
    assert 'id="cl-3b41cf42b4d350d0b52c"' in purchase_page
    assert all(f'id="{identifier}"' in loan_page for identifier in (
        "cl-8270a5ae44f5d60d1a40", "cl-4355917d2dfab3be59dd", "cl-3703ef4c1e5ffa3dbe56",
        "cl-d64d0d010cbba235ce8a", "cl-462926f4f400bf063084",
    ))
    examples: dict[str, PublishedRule] = {rule["id"]: rule for rule in rules}
    assert examples["departure-eligibility"]["condition"]["op"] == "and"
    assert examples["departure-interval"]["exception_to"] == ["extraction-interval"]
    assert len({clause_by_id[i]["document_id"] for i in next(item["evidence_ids"] for item in items if item["id"] == "departure")}) >= 2
    assert examples["renovation-eligibility"]["effective_from"] == "2026-10-12"
    assert examples["renovation-cap"]["formula"]["op"] == "min"
    assert examples["renovation-material-gap"]["review_status"] == "待核查"
    for artifact in [*out.rglob("*.json"), *out.rglob("*.md")]:
        content: bytes = artifact.read_bytes()
        assert not content.startswith(b"\xef\xbb\xbf") and "\ufffd" not in content.decode("utf-8")
    print(f"冒烟验证通过：{len(docs)} 份原文、{len(clauses)} 条结构记录、{len(items)} 个 Wiki，引用和原文区间一致。")


if __name__ == "__main__":
    main()
