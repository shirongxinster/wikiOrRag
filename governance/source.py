"""保存源字符区间的保守 HTML 清洗，不覆盖原始文件。"""

from __future__ import annotations

import hashlib
import re
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import TypedDict



class SourceSpan(TypedDict):
    start: int
    end: int


class TextBlock(TypedDict):
    text: str
    spans: list[SourceSpan]
    kind: str
    status: str
    reason: str
    cells: list[dict[str, str]]
    table_context: str
    context_spans: list[SourceSpan]


class CleanDocument(TypedDict):
    id: str
    title: str
    domain: str
    source: str
    sha256: str
    blocks: list[TextBlock]
    warnings: list[str]
    links: list[tuple[int, dict[str, str]]]
    regions: list[SourceSpan]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class SourceParser(HTMLParser):
    """HTML 外部格式适配器，原文位置使用解码后字符偏移。"""

    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=False)
        self.source: str = source
        self.line_starts: list[int] = [0] + [match.end() for match in re.finditer("\n", source)]
        self.stack: list[tuple[str, str, str]] = []
        self.blocks: list[TextBlock] = []
        self.regions: list[SourceSpan] = []
        self.pending: list[SourceSpan] = []
        self.pending_status: tuple[str, str] = ("kept", "正文")
        self.kind: str = "text"
        self.warnings: list[str] = []
        self.links: list[tuple[int, dict[str, str]]] = []
        self.row_starts: list[int] = []
        self.rows: list[SourceSpan] = []
        self.table_starts: list[int] = []
        self.tables: list[SourceSpan] = []

    def source_offset(self) -> int:
        line: int
        column: int
        line, column = self.getpos()
        return self.line_starts[line - 1] + column

    def flush(self) -> None:
        if self.pending:
            value: str = normalise("".join(unescape(self.source[span["start"]:span["end"]]) for span in self.pending))
            self.blocks.append({"text": value, "spans": list(self.pending), "kind": self.kind,
                                "status": self.pending_status[0] if value else "removed",
                                "reason": self.pending_status[1] if value else "空白", "cells": [], "table_context": "", "context_spans": []})
            self.pending.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values: dict[str, str] = {key: value or "" for key, value in attrs}
        if tag == "tr":
            self.row_starts.append(self.source_offset())
        if tag == "table":
            self.table_starts.append(self.source_offset())
        names: set[str] = set(values.get("class", "").lower().split())
        ignored: str = ""
        if tag in ("script", "style", "noscript", "head"):
            ignored = "脚本、样式或页面头部"
        elif tag in ("nav", "footer") or names.intersection({"top_nav", "x_box_lnav", "breadcrumb", "crumb", "nav", "navigation"}):
            ignored = "网页导航或页脚"
        region: str = ""
        if values.get("id", "").lower() in {"ucap-content", "article-content", "articlecontent", "zoom_1", "zoom", "content"} or names.intersection({"c_box_r4", "trs_editor", "article-content", "article_content", "pages_content", "contents_div", "zlyxwz_t2", "zlyxwz_t2a", "content_info", "info-cont", "nr", "zxts-table"}):
            region = str(self.source_offset())
        if tag in {"div", "p", "li", "tr", "h1", "h2", "h3", "h4", "section", "article", "br"} or ignored:
            self.flush()
            self.kind = "table_row" if tag == "tr" else tag
        if tag in {"td", "th"} and self.pending:
            # 单元格边界保留在文本中，原始列关系仍可从来源查看。
            self.flush()
            self.kind = tag
        if tag == "img" and any(item[2] for item in self.stack):
            self.warnings.append("包含图片，未执行 OCR：" + values.get("src", ""))
        if tag == "a" and values.get("href"):
            self.links.append((self.source_offset(), {"href": values["href"], "title": values.get("title", "")}))
        if tag == "a" and any(item[2] for item in self.stack) and re.search(r"\.(pdf|docx?|xlsx?|zip)(?:[?#]|$)", values.get("href", ""), re.I):
            self.warnings.append("包含外部附件，未抽取：" + values["href"])
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}:
            self.stack.append((tag, ignored, region))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if self.stack and self.stack[-1][0] == tag:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "tr" and self.row_starts:
            self.rows.append({"start": self.row_starts.pop(), "end": self.source_offset()})
        if tag == "table" and self.table_starts:
            self.tables.append({"start": self.table_starts.pop(), "end": self.source_offset()})
        index: int = next((i for i in range(len(self.stack) - 1, -1, -1) if self.stack[i][0] == tag), -1)
        if index < 0:
            return
        if tag in {"div", "p", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "section", "article"} or self.stack[index][1]:
            self.flush()
        for _, _, region in self.stack[index:]:
            if region:
                self.regions.append({"start": int(region), "end": self.source_offset()})
        del self.stack[index:]

    def append_text(self, length: int) -> None:
        reason: str = next((item[1] for item in self.stack if item[1]), "正文")
        status: tuple[str, str] = ("removed", reason) if reason != "正文" else ("kept", reason)
        if status != self.pending_status:
            self.flush()
        self.pending_status = status
        self.pending.append({"start": self.source_offset(), "end": self.source_offset() + length})

    def handle_data(self, data: str) -> None:
        self.append_text(len(data))

    def handle_entityref(self, name: str) -> None:
        match: re.Match[str] | None = re.match(r"&" + re.escape(name) + r";?", self.source[self.source_offset():])
        if match is not None:
            self.append_text(len(match.group()))

    def handle_charref(self, name: str) -> None:
        match: re.Match[str] | None = re.match(r"&#" + re.escape(name) + r";?", self.source[self.source_offset():])
        if match is not None:
            self.append_text(len(match.group()))


def clean_document(path: Path, project_root: Path) -> CleanDocument:
    raw: bytes = path.read_bytes()
    source: str = raw.decode("utf-8-sig", errors="strict")
    parser: SourceParser = SourceParser(source)
    parser.feed(source)
    parser.close()
    parser.flush()
    for _, _, region in parser.stack:
        if region:
            parser.regions.append({"start": int(region), "end": len(source)})
    blocks: list[TextBlock] = []
    for block in parser.blocks:
        inside: bool = any(region["start"] <= block["spans"][0]["start"] < region["end"] for region in parser.regions)
        blocks.append({**block, "status": "removed", "reason": "正文容器之外"} if parser.regions and not inside and block["status"] == "kept" else block)
    blocks = merge_table_rows(blocks, parser.rows, source)
    for table in parser.tables:
        table_rows: list[TextBlock] = [block for block in blocks if block["kind"] == "table_row" and table["start"] <= block["spans"][0]["start"] < table["end"]]
        if table_rows:
            header: TextBlock = next(
                (row for row in table_rows if any(cell["tag"] == "th" for cell in row["cells"])
                 or (len(row["cells"]) > 1 and row["cells"][0]["text"].strip() == "序号")),
                table_rows[0],
            )
            context: str = "表格表头或首行：" + header["text"]
            active: dict[int, tuple[str, int, list[SourceSpan]]] = {}
            for row in table_rows:
                inherited: list[tuple[str, list[SourceSpan]]] = [(value[0], value[2]) for _, value in sorted(active.items())]
                occupied: set[int] = set(active)
                next_active: dict[int, tuple[str, int, list[SourceSpan]]] = {column: (value, remaining - 1, spans) for column, (value, remaining, spans) in active.items() if remaining > 1}
                column: int = 0
                for cell in row["cells"]:
                    while column in occupied:
                        column += 1
                    colspan: int = int(cell["colspan"])
                    rowspan: int = int(cell["rowspan"])
                    if rowspan > 1:
                        for cell_column in range(column, column + colspan):
                            next_active[cell_column] = (cell["text"], rowspan - 1, row["spans"])
                    column += colspan
                active = next_active
                inherited_text: str = "；".join(dict.fromkeys(value for value, _ in inherited))
                row_context: str = context + ("\n跨行继承单元格：" + inherited_text if inherited_text else "")
                context_spans: list[SourceSpan] = header["spans"] + [span for _, spans in inherited for span in spans]
                blocks = [{**block, "table_context": row_context, "context_spans": context_spans} if block is row else block for block in blocks]
    title: str = re.sub(r"^[A-Z]{2,5}[A-Z0-9-]*_", "", path.stem)
    title = re.sub(r"_\d{4}-\d{2}-\d{2}$", "", title).replace("_", " ")
    warnings: list[str] = list(dict.fromkeys(parser.warnings))
    if not parser.regions:
        warnings.append("未识别正文容器：保守保留非导航文本，需人工复核")
    if not any(block["status"] == "kept" for block in blocks):
        warnings.append("正文为空，需人工复核")
    if any("\ufffd" in block["text"] for block in blocks):
        warnings.append("原文件含替换字符，需人工复核")
    return {"id": path.stem, "title": title, "domain": path.parent.name, "source": path.relative_to(project_root).as_posix(),
            "sha256": digest(raw), "blocks": blocks, "warnings": warnings, "links": parser.links, "regions": parser.regions}


def merge_table_rows(blocks: list[TextBlock], rows: list[SourceSpan], source: str) -> list[TextBlock]:
    # 只合并完整保留的行；不跨越排除区间，嵌套表保守保留原块。
    replacements: dict[int, tuple[TextBlock, set[int]]] = {}
    for row in sorted(rows, key=lambda item: item["start"]):
        indices: list[int] = [i for i, block in enumerate(blocks) if block["spans"] and row["start"] <= block["spans"][0]["start"] < row["end"]]
        if not indices or any(blocks[i]["status"] != "kept" and blocks[i]["text"] for i in indices):
            continue
        if any(row["start"] < other["start"] < row["end"] for other in rows):
            continue
        cells: list[dict[str, str]] = []
        for match in re.finditer(r"<(td|th)\b([^>]*)>(.*?)</\1\s*>", source[row["start"]:row["end"]], re.I | re.S):
            start: int = row["start"] + match.start(3)
            end: int = row["start"] + match.end(3)
            cell_blocks: list[TextBlock] = [blocks[i] for i in indices if any(start <= span["start"] < end for span in blocks[i]["spans"])]
            attributes: str = match.group(2)
            rowspan: re.Match[str] | None = re.search(r"rowspan\s*=\s*['\"]?(\d+)", attributes, re.I)
            colspan: re.Match[str] | None = re.search(r"colspan\s*=\s*['\"]?(\d+)", attributes, re.I)
            cells.append({"text": " ".join(block["text"] for block in cell_blocks), "tag": match.group(1).lower(),
                          "rowspan": rowspan.group(1) if rowspan else "1", "colspan": colspan.group(1) if colspan else "1"})
        if not cells:
            continue
        combined: TextBlock = {"text": " | ".join(cell["text"] for cell in cells), "spans": [span for i in indices for span in blocks[i]["spans"]],
                               "kind": "table_row", "status": "kept", "reason": "表格行：保留单元格顺序及跨行跨列元数据", "cells": cells, "table_context": "", "context_spans": []}
        replacements[indices[0]] = (combined, set(indices[1:]))
    removed: set[int] = set().union(*(value[1] for value in replacements.values())) if replacements else set()
    return [replacements[i][0] if i in replacements else block for i, block in enumerate(blocks) if i not in removed]


