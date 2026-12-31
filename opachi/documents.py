"""Turn files people actually have (markdown, Word, PDF) into plain text the model can read.

Markdown and Word (.docx) need nothing extra. PDF needs the optional, pure-Python `pypdf` package (pip install pypdf).
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

MARKDOWN = (".md", ".markdown", ".mdown", ".mkd")


class DocumentError(ValueError):
    """A file that can't be read, with a message that says what to do."""


_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_RULE = re.compile(r"^\s{0,3}([-*_]\s*){3,}$|^\s*(=+|-+)\s*$")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)|\[([^\]]+)\]\[[^\]]*\]")
_FOOTNOTE = re.compile(r"\[\^[^\]]+\]")
_URL = re.compile(r"<?https?://\S+>?")
_EMPHASIS = re.compile(r"(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1")
_TAG = re.compile(r"</?[A-Za-z][^>]*>|<!--.*?-->")
_END = (".", "!", "?", ":", ";", '"', "'", ")")


def _inline(text: str) -> str:
    """Remove inline markup, keeping the words."""
    text = _IMAGE.sub(lambda m: m.group(1), text)
    text = _LINK.sub(lambda m: m.group(1) or m.group(2), text)
    text = _FOOTNOTE.sub("", text)
    text = _URL.sub("", text)
    text = _TAG.sub("", text)
    for _ in range(2):  # **bold _and italic_**
        text = _EMPHASIS.sub(lambda m: m.group(2), text)
    text = text.replace("`", "")
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|>~])", r"\1", text)
    return " ".join(text.split())


def _cells(row: str) -> list[str]:
    return [_inline(c) for c in row.strip().strip("|").split("|")]


def markdown_to_text(md: str) -> str:
    """Plain paragraphs from markdown: no symbols, bullets become sentences, tables become rows of facts."""
    lines = md.replace("\r\n", "\n").lstrip("﻿").split("\n")
    if lines and lines[0].strip() == "---":  # front matter
        for i in range(1, len(lines)):
            if lines[i].strip() in ("---", "..."):
                lines = lines[i + 1:]
                break
    out: list[str] = []
    para: list[str] = []
    item = False  # is `para` a bullet item (it may wrap onto indented lines)
    in_code = False

    def flush() -> None:
        nonlocal item
        if para:
            text = _inline(" ".join(para))
            if item:
                if len(text.split()) >= 3:
                    out.append(text if text.endswith(_END) else text + ".")
            elif text:
                out.append(text)
            para.clear()
        item = False

    i = 0
    while i < len(lines):
        raw = lines[i]
        i += 1
        if _FENCE.match(raw):
            flush()
            in_code = not in_code
            continue
        if in_code:
            continue
        line = raw.strip()
        if not line:
            flush()
        elif _HEADING.match(raw) or _RULE.match(raw):
            flush()
        elif line.startswith("|"):  # a table: header row, separator, then rows
            flush()
            header = _cells(line)
            if i < len(lines) and _TABLE_SEP.match(lines[i]):
                i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = _cells(lines[i])
                i += 1
                if row and row[0]:
                    pairs = [f"{h} {c}" for h, c in zip(header[1:], row[1:]) if c and h]
                    out.append(f"{row[0]}: " + ", ".join(pairs) + "." if pairs else row[0] + ".")
        elif _BULLET.match(raw):
            flush()
            item = True
            para.append(_BULLET.sub("", raw, count=1).strip())
        elif raw.startswith(("    ", "\t")) and not para:
            continue  # an indented code block
        else:
            if line.startswith(">"):
                line = line.lstrip("> ").strip()
            if line:
                para.append(line)
    flush()
    return "\n".join(out)


def unwrap(text: str) -> str:
    """Join lines broken at the page margin and undo hyphenation: "exam-\\nple" -> "example"."""
    paragraphs, current = [], []
    for line in text.replace("\r\n", "\n").split("\n"):
        line = line.strip()
        if not line:
            if current:
                paragraphs.append(current)
                current = []
            continue
        current.append(line)
    if current:
        paragraphs.append(current)
    out = []
    for lines in paragraphs:
        merged = ""
        for line in lines:
            if merged.endswith("-") and merged[-2:-1].isalpha() and line[:1].islower():
                merged = merged[:-1] + line
            else:
                merged = f"{merged} {line}" if merged else line
        out.append(merged)
    return "\n".join(out)


def pdf_to_text(data: bytes) -> str:
    """The text of a PDF (needs pypdf). Page numbers and headers repeated on most pages are dropped."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise DocumentError("Reading PDFs needs the pypdf package: run  pip install pypdf  (in Termux: "
                            "pip install pypdf), then try again.") from None
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("That PDF is password-protected.")
        pages = [(page.extract_text() or "") for page in reader.pages]
    except DocumentError:
        raise
    except Exception as e:  # pypdf raises many kinds of errors for damaged files
        raise DocumentError(f"I couldn't open that PDF ({type(e).__name__}).") from None
    if not any(p.strip() for p in pages):
        raise DocumentError("That PDF has no text I can read (it may be a scan; that needs OCR).")
    # lines repeated on at least a third of the pages (and 3+ pages) are headers, footers or page numbers
    seen = Counter(line.strip() for p in pages for line in set(p.split("\n")) if line.strip())
    common = {line for line, n in seen.items() if len(pages) >= 3 and n >= max(3, len(pages) / 3)}
    kept = []
    for p in pages:
        lines = [ln for ln in p.split("\n") if ln.strip() not in common and not re.fullmatch(r"\s*(page\s+)?\d{1,4}\s*", ln, re.I)]
        kept.append("\n".join(lines))
    return unwrap("\n\n".join(kept))


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_DOCX = 50_000_000  # bytes of text markup once unpacked


def docx_to_text(data: bytes) -> str:
    """The text of a Word document: its paragraphs, and each table row as one line. Standard library only."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.getinfo("word/document.xml").file_size > MAX_DOCX:
                raise DocumentError("That Word document is too big.")
            xml = z.read("word/document.xml")
        if b"<!DOCTYPE" in xml[:2000]:  # Word never writes one; it could be used to blow up the reader
            raise DocumentError("That Word document looks damaged.")
        body = ET.fromstring(xml).find(_W + "body")
    except (zipfile.BadZipFile, KeyError, ET.ParseError, RuntimeError, NotImplementedError):
        raise DocumentError("I couldn't open that Word document. It may be damaged or password-protected.") from None

    def words(paragraph) -> str:
        out = []
        for e in paragraph.iter():
            if e.tag == _W + "t":
                out.append(e.text or "")
            elif e.tag in (_W + "tab", _W + "br", _W + "cr"):
                out.append(" ")
        return " ".join("".join(out).split())

    def blocks(parent) -> list[str]:
        lines = []
        for e in parent:
            if e.tag == _W + "p":
                lines.append(words(e))
            elif e.tag == _W + "tbl":
                for row in e.iter(_W + "tr"):
                    cells = [" ".join(filter(None, map(words, c.iter(_W + "p")))) for c in row.findall(_W + "tc")]
                    lines.append(": ".join(c for c in cells if c))
            elif e.tag in (_W + "sdt", _W + "sdtContent"):
                lines += blocks(e)
        return lines

    # a heading or a list item has no full stop: give it one, so it isn't glued to the next line
    lines = [line if line.endswith(_END) else line + "." for line in (blocks(body) if body is not None else []) if line]
    text = "\n\n".join(lines)
    if not text:
        raise DocumentError("That Word document has no text I can read.")
    return text


def decode_text(name: str, data: bytes | str) -> str:
    """A text file's contents. A photo, recording or other file that isn't text is refused, not learned as noise."""
    if isinstance(data, bytes):
        if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
            data = data.decode("utf-16", errors="replace")  # how Windows may save "Unicode" text
        else:
            data = data.decode("utf-8-sig", errors="replace")
    start = data[:20000]
    odd = sum(c == "\ufffd" or (c < " " and c not in "\t\n\r\f") for c in start)
    if "\0" in start or odd > 0.1 * max(1, len(start)):
        raise DocumentError(f"I can't read {name}. I read text, Word (.docx), PDF, CSV and JSON files, "
                            "not photos, recordings or older .doc files.")
    return data


def extract(name: str, data: bytes | str) -> str:
    """Plain text for a file of any kind we understand. Text and markdown come as text or bytes; PDF and Word as bytes."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        if isinstance(data, str):
            raise DocumentError("A PDF has to be read from the file itself, not from text.")
        return pdf_to_text(data)
    if lower.endswith(".docx"):
        if isinstance(data, str):
            raise DocumentError("A Word document has to be read from the file itself, not from text.")
        return docx_to_text(data)
    text = decode_text(name, data)
    if lower.endswith(MARKDOWN):
        return markdown_to_text(text)
    return text
