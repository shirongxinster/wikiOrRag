from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from datetime import date as calendar_date
from pathlib import Path
from typing import TypedDict, cast

from governance.curate import curate
from governance.source import clean_document, SourceSpan, TextBlock


class Document(TypedDict):
    id: str
    title: str
    source: str
    sha256: str
    published_at: str
    doc_number: str | None
    publisher: str | None
    source_url: str | None
    metadata: dict[str, str | bool]
    warnings: list[str]
    effective_at: str | None
    effective_until: str | None
    links: list[dict[str, str]]


class Clause(TypedDict):
    id: str
    document_id: str
    heading: str
    section_path: list[str]
    text: str
    source: str
    blocks: list[TextBlock]
    spans: list[SourceSpan]


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def archive(source: Path, destination: Path) -> None:
    for batch in ("gold_sources", "gold_sources_batch2"):
        folder: Path = source / batch / "公积金"
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        target: Path = destination / batch / "公积金"
        target.mkdir(parents=True, exist_ok=True)
        for file in sorted(folder.iterdir()):
            if file.is_file():
                shutil.copyfile(file, target / file.name)


def extract(root: Path) -> tuple[list[Document], list[Clause]]:
    docs: list[Document] = []
    clauses: list[Clause] = []
    for file in sorted(root.glob("*/公积金/*.html")):
        doc = clean_document(file, root.parent)
        doc_id: str = file.parent.parent.name + "/" + file.stem
        blocks: list[TextBlock] = [b for b in doc["blocks"] if b["status"] == "kept" and b["text"].strip()]
        sidecar: Path = file.with_suffix(".meta.json")
        metadata: dict[str, str | bool] = cast(dict[str, str | bool], json.loads(sidecar.read_text(encoding="utf-8"))) if sidecar.exists() else {}
        url: Path = file.with_suffix(".url.txt")
        source_url: str | None = cast(str | None, metadata.get("source_url")) or (url.read_text(encoding="utf-8").strip() if url.exists() else None)
        date: str = calendar_date.fromisoformat(file.stem[-10:]).isoformat()
        source: str = file.read_bytes().decode("utf-8-sig")
        number: re.Match[str] | None = next((re.fullmatch(r"长住金管规字〔\d+〕\s*\d+\s*号", b["text"].strip()) for b in blocks if re.fullmatch(r"长住金管规字〔\d+〕\s*\d+\s*号", b["text"].strip())), None)
        publisher: re.Match[str] | None = re.search(r'<meta\s+name="ContentSource"\s+content="([^"]+)"', source, re.I)
        effective: re.Match[str] | None = re.search(r"自(\d{4})年(\d{1,2})月(\d{1,2})日起施行", " ".join(b["text"] for b in blocks))
        effective_at: str | None = cast(str | None, metadata.get("effective_at"))
        if effective:
            effective_at = "-".join(part.zfill(2) for part in effective.groups())
        elif any("自公布之日起施行" in b["text"] for b in blocks):
            effective_at = date
        links: list[dict[str, str]] = [link for offset, link in doc["links"]
                                       if any(region["start"] <= offset < region["end"] for region in doc["regions"])]
        docs.append({"id": doc_id, "title": doc["title"], "source": doc["source"],
                     "sha256": doc["sha256"], "published_at": cast(str, metadata.get("published_at", date)),
                     "doc_number": cast(str | None, metadata.get("doc_number", number.group() if number else None)),
                     "publisher": cast(str | None, metadata.get("publisher")) or (publisher.group(1) if publisher else "长春市住房公积金管理委员会" if "管理办法" in file.stem or "通知" in file.stem else "长春市住房公积金管理中心"),
                     "source_url": source_url, "metadata": metadata, "warnings": doc["warnings"],
                     "effective_at": effective_at, "effective_until": None, "links": links})
        section: str = ""
        heading: str = "正文"
        groups: list[tuple[str, str, list[TextBlock]]] = []
        for block in blocks:
            value: str = block["text"].strip()
            if re.match(r"^(初审|复审|终审)[:：]", value):
                continue
            chapter: re.Match[str] | None = re.match(r"^第[一二三四五六七八九十百]+章", value)
            article: re.Match[str] | None = re.match(r"^第[一二三四五六七八九十百]+条", value)
            if chapter:
                section = value
                heading = value
                groups.append((section, heading, [block]))
            elif article:
                heading = article.group()
                groups.append((section, heading, [block]))
            elif re.match(r"^(本通知自|上述政策自)", value):
                heading = "施行与衔接"
                section = ""
                groups.append((section, heading, [block]))
            elif re.match(r"^[一二三四五六七八九十]+、|^★|^办理(须知|地点)[:：]", value) or (
                "GJJ-008_" in file.name and re.match(r"^\d+[．.、]", value)
            ):
                heading = value[:80]
                section = heading
                groups.append((section, heading, [block]))
            elif block["kind"] == "table_row":
                groups.append((section, "表格行", [block]))
            elif groups and groups[-1][1] == heading and groups[-1][2][-1]["kind"] != "table_row":
                groups[-1][2].append(block)
            else:
                groups.append((section, heading, [block]))
        occurrences: Counter[str] = Counter()
        for chapter_name, label, parts in groups:
            body: str = "\n".join(b["text"].strip() for b in parts)
            spans: list[SourceSpan] = [s for b in parts for s in b["spans"]]
            locator: str = hashlib.sha256((doc_id + "\n" + chapter_name + "\n" + label + "\n" + body).encode()).hexdigest()[:20]
            occurrences[locator] += 1
            suffix: str = f"-{occurrences[locator]}" if occurrences[locator] > 1 else ""
            clauses.append({"id": "cl-" + locator + suffix, "document_id": doc_id, "heading": label,
                            "section_path": list(dict.fromkeys(v for v in (chapter_name, label) if v)), "text": body,
                            "source": doc["source"], "blocks": parts, "spans": spans})
    return docs, clauses


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args: argparse.Namespace = parser.parse_args()
    project: Path = Path(__file__).resolve().parents[1]
    if args.source is not None:
        archive(args.source, project / "raw")
    docs, clauses = extract(project / "raw")
    if not docs:
        raise ValueError("未发现政策 HTML")
    outputs: dict[str, object] = {"documents.json": docs, "clauses.json": clauses, **curate(project, docs, clauses)}
    for name, value in outputs.items():
        target: Path = project / "knowledge" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, str):
            target.write_text(value, encoding="utf-8")
        else:
            save(target, value)
    print(f"归档文档 {len(docs)}，完整条款及表格行 {len(clauses)}")


if __name__ == "__main__":
    main()
