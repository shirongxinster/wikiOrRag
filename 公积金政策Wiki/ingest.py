"""将 raw/ 中的公积金 HTML 导入本地 Wiki 来源页。"""

from __future__ import annotations

import json
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import TypedDict


PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
WIKI_ROOT: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from governance.build import Clause, Document, extract


class SourceEntry(TypedDict):
    id: str
    title: str
    webpage_title: str
    source: str
    sha256: str
    size_bytes: int
    published_at: str
    effective_at: str | None
    effective_until: str | None
    publisher: str | None
    doc_number: str | None
    source_url: str | None
    clause_ids: list[str]
    warnings: list[str]


class TitleParser(HTMLParser):
    """读取 HTML 的网页 title。"""

    def __init__(self) -> None:
        super().__init__()
        self.in_title: bool = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "title":
            self.in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.parts.append(data.strip())


def markdown_quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def page_path(entry: SourceEntry) -> Path:
    batch: str
    stem: str
    batch, stem = entry["id"].split("/", maxsplit=1)
    return Path("pages") / batch / f"{stem}.md"


def needs_review(entry: SourceEntry) -> bool:
    parse_warnings: list[str] = [warning for warning in entry["warnings"]
                                 if not warning.startswith("包含外部附件")]
    return bool(parse_warnings) or entry["source_url"] is None or entry["effective_at"] is None


def render_clause(clause: Clause, source_entry: SourceEntry) -> list[str]:
    source_target: str = "../../../" + clause["source"]
    lines: list[str] = [
        f'<a id="{clause["id"]}"></a>',
        f'### {markdown_quote(clause["heading"])} · `{clause["id"]}`',
        "",
        f'来源文件：[{markdown_quote(source_entry["title"])}]({source_target})',
        f'字符位置：{clause["spans"][0]["start"]}–{clause["spans"][-1]["end"]}',
        "",
    ]
    for block in clause["blocks"]:
        if block["kind"] == "table_row":
            context: str = block["table_context"]
            if context:
                lines.extend([f"表格上下文：{markdown_quote(context)}", ""])
            cells: list[str] = [markdown_quote(cell["text"]) for cell in block["cells"]]
            if cells:
                lines.append("| " + " | ".join(cells) + " |")
                lines.append("| " + " | ".join("---" for _ in cells) + " |")
            else:
                lines.append(markdown_quote(block["text"]))
        else:
            lines.append(markdown_quote(block["text"]))
        lines.append("")
    return lines


def render_source_page(document: Document, entry: SourceEntry, clauses: list[Clause]) -> str:
    source_target: str = "../../../" + document["source"]
    lines: list[str] = [
        f'# {markdown_quote(document["title"])}',
        "",
        f'网页标题：{markdown_quote(entry["webpage_title"] or "原文件未提供")}',
        f'发布机构：{markdown_quote(document["publisher"] or "原文件未注明")}',
        f'发布日期：{document["published_at"]}',
        f'生效日期：{document["effective_at"] or "原文件元数据未确认"}',
        f'发文字号：{markdown_quote(document["doc_number"] or "原文件未注明")}',
        f'来源 HTML：[{markdown_quote(document["source"])}]({source_target})',
        f'来源网页：{document["source_url"] or "原归档未提供 URL"}',
        f'SHA-256：`{document["sha256"]}`',
        "",
        "> 本页是原始 HTML 的结构化摘录，不构成政策解释。请通过条款位置和归档链接核对原文。",
        "",
        "## 原文结构",
        "",
    ]
    for clause in clauses:
        lines.extend(render_clause(clause, entry))
    return "\n".join(lines).rstrip() + "\n"


def render_index(entries: list[SourceEntry], warning_entries: list[SourceEntry]) -> str:
    lines: list[str] = [
        "# 长春住房公积金政策 Wiki",
        "",
        "本 Wiki 收录项目归档的公积金政策 HTML，并按来源文件提供可定位的结构化原文摘录。结论性主题整理将在原文核对后追加。",
        "",
        "## 来源文件",
        "",
        "| 政策文件 | 发布日期 | 生效日期 | 结构块 | 复核状态 |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for entry in entries:
        page_target: str = page_path(entry).as_posix()
        effective: str = entry["effective_at"] or "待核对"
        status: str = "需复核" if needs_review(entry) else "已导入"
        lines.append(
            f'| [{markdown_quote(entry["title"])}]({page_target}) | {entry["published_at"]} | '
            f'{effective} | {len(entry["clause_ids"])} | {status} |'
        )
    lines.extend(["", "## 复核入口", "", "- [待复核事项](review/待复核.md)", "- [完整来源清单](sources/来源清单.json)", "- [条款索引](sources/条款索引.json)", ""])
    if warning_entries:
        lines.extend(["## 需要补充核对的来源", ""])
        lines.extend(f'- [{markdown_quote(entry["title"])}]({page_path(entry).as_posix()})' for entry in warning_entries)
        lines.append("")
    return "\n".join(lines)


def render_review(entries: list[SourceEntry]) -> str:
    lines: list[str] = [
        "# 待复核事项",
        "",
        "以下内容来自 HTML 解析器的结构告警或当前归档元数据缺口，不能视为已经核实。",
        "",
    ]
    for entry in entries:
        if needs_review(entry):
            lines.extend([f'## {markdown_quote(entry["title"])}', "", f'- 来源文件：`{entry["source"]}`'])
            if entry["source_url"] is None:
                lines.append("- 原归档未提供来源网页 URL。")
            if entry["effective_at"] is None:
                lines.append("- 生效日期未从当前归档元数据或正文中识别，需核对原文。")
            lines.extend(
                f"- 解析告警：{markdown_quote(warning)}" for warning in entry["warnings"]
                if not warning.startswith("包含外部附件")
            )
            lines.append("")
    lines.extend([
        "## 本次导入范围",
        "",
        "本次生成来源级原文页面和机器可读条款索引。主题性政策解释和跨文件口径裁定尚未复核。",
        "",
        "## 附件处理",
        "",
        "用户确认政策 PDF 附件与 HTML 正文相同，本 Wiki 忽略附件副本，不另行复核。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    documents, clauses = extract(PROJECT_ROOT / "raw")
    html_files: list[Path] = sorted((PROJECT_ROOT / "raw").rglob("*.html"))
    if len(documents) != 11 or len(html_files) != 11:
        raise ValueError(f"预期导入 11 个 HTML，解析到 {len(documents)} 个文档和 {len(html_files)} 个文件")

    grouped_clauses: dict[str, list[Clause]] = {document["id"]: [] for document in documents}
    for clause in clauses:
        grouped_clauses[clause["document_id"]].append(clause)

    entries: list[SourceEntry] = []
    for document in documents:
        source_path: Path = PROJECT_ROOT / document["source"]
        parser: TitleParser = TitleParser()
        parser.feed(source_path.read_bytes().decode("utf-8-sig", errors="strict"))
        entry: SourceEntry = {
            "id": document["id"],
            "title": document["title"],
            "webpage_title": " ".join(part for part in parser.parts if part),
            "source": document["source"],
            "sha256": document["sha256"],
            "size_bytes": source_path.stat().st_size,
            "published_at": document["published_at"],
            "effective_at": document["effective_at"],
            "effective_until": document["effective_until"],
            "publisher": document["publisher"],
            "doc_number": document["doc_number"],
            "source_url": document["source_url"],
            "clause_ids": [clause["id"] for clause in grouped_clauses[document["id"]]],
            "warnings": document["warnings"],
        }
        entries.append(entry)
        target_path: Path = WIKI_ROOT / page_path(entry)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(render_source_page(document, entry, grouped_clauses[document["id"]]), encoding="utf-8", newline="\n")

    source_dir: Path = WIKI_ROOT / "sources"
    review_dir: Path = WIKI_ROOT / "review"
    source_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "来源清单.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    clause_index: dict[str, dict[str, object]] = {}
    for clause in clauses:
        clause_index[clause["id"]] = {
            "document_id": clause["document_id"],
            "source": clause["source"],
            "heading": clause["heading"],
            "section_path": clause["section_path"],
            "text": clause["text"],
            "spans": clause["spans"],
        }
    (source_dir / "条款索引.json").write_text(json.dumps(clause_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    warning_entries: list[SourceEntry] = [entry for entry in entries if needs_review(entry)]
    (WIKI_ROOT / "index.md").write_text(render_index(entries, warning_entries), encoding="utf-8", newline="\n")
    (review_dir / "待复核.md").write_text(render_review(entries), encoding="utf-8", newline="\n")
    clause_counts: Counter[str] = Counter(clause["document_id"] for clause in clauses)
    print(f"导入完成：{len(documents)} 个来源，{len(clauses)} 个条款或结构块，{sum(clause_counts.values())} 个索引项")


if __name__ == "__main__":
    main()
