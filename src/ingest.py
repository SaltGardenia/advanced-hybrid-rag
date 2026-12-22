import hashlib
import io
import json
import logging
import os
import re
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings

logger = logging.getLogger(__name__)

MAX_XML_ENTRY_BYTES = 20 * 1024 * 1024  # 20 MB guard against compressed XML bombs
# Cap on records per JSON document group, so one large array does not become a single Document.
MAX_JSON_RECORDS_PER_DOCUMENT = 200


def _format_table_as_markdown(table_data: list[list[str | None]]) -> str:
    """Converts a 2D list of extracted table cells into a Markdown table."""
    if not table_data or not table_data[0]:
        return ""

    cleaned_rows = []
    for row in table_data:
        cleaned_rows.append([re.sub(r"\s+", " ", str(cell or "").strip()) for cell in row])

    col_count = max(len(r) for r in cleaned_rows)
    for row in cleaned_rows:
        while len(row) < col_count:
            row.append("")

    header = cleaned_rows[0]
    separator = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in cleaned_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _read_zip_xml_safely(zf: zipfile.ZipFile, member: str):
    """Safely parses an XML entry inside an OOXML archive using defusedxml and decompression caps."""
    from defusedxml import ElementTree as DefusedET

    info = zf.getinfo(member)
    if info.file_size > MAX_XML_ENTRY_BYTES:
        raise ValueError(f"Archive entry '{member}' exceeds safe XML size limit ({MAX_XML_ENTRY_BYTES} bytes).")
    raw = zf.read(member)
    if len(raw) > MAX_XML_ENTRY_BYTES:
        raise ValueError(f"Decompressed XML '{member}' exceeds safe size limit.")
    return DefusedET.fromstring(raw)


def _col_letters_to_index(cell_ref: str) -> int:
    """Converts Excel column letters (e.g. 'AA12' -> 26) into a zero-based column index."""
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _ocr_pdf_page(page: Any) -> str:
    """Optional OCR fallback for scanned image-only PDF pages."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        logger.warning(
            "ENABLE_OCR_FALLBACK is enabled, but pytesseract or Pillow is unavailable; skipping OCR on blank page."
        )
        return ""

    try:
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return (pytesseract.image_to_string(img) or "").strip()
    except Exception as exc:
        logger.warning("OCR extraction failed on scanned page: %s", exc)
        return ""


def compute_file_hash(file_path: str | os.PathLike[str]) -> str:
    """Computes a quick SHA-256 hash of a file for identification and caching."""
    resolved_path = os.path.normpath(str(file_path))
    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(f"File not found: {resolved_path}")
    hasher = hashlib.sha256()
    with open(resolved_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def _format_json_record(record: Any) -> str:
    """Renders one decoded JSON value as indented ``key: value`` lines for retrieval."""
    if not isinstance(record, dict):
        return json.dumps(record, ensure_ascii=False, sort_keys=True)
    lines = []
    for key, value in record.items():
        if isinstance(value, str):
            rendered = value
        else:
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines)


class DocumentIngestor:
    """Handles parsing and table-preserving chunking across PDF, Office, text, and tabular files."""

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
    ):
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be zero or greater.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def load_pdf(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads a PDF with table extraction and optional OCR fallback for scanned pages."""
        import pymupdf as fitz

        resolved_path = os.path.normpath(str(file_path))
        path = Path(resolved_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF files are supported: {path}")

        doc_hash = compute_file_hash(resolved_path)
        pdf = fitz.open(resolved_path)
        if pdf.is_encrypted:
            pdf.close()
            raise ValueError(f"Password-protected PDF files are not supported: {path.name}")
        documents: list[Document] = []
        try:
            page_count = pdf.page_count
            for page_index in range(page_count):
                page = pdf[page_index]
                page_text = (page.get_text("text") or "").strip()
                used_ocr = False
                if not page_text and settings.ENABLE_OCR_FALLBACK:
                    page_text = _ocr_pdf_page(page)
                    used_ocr = bool(page_text)

                # Extract tabular data if present
                tables_md = []
                try:
                    tab_finder = page.find_tables()
                    for tab in tab_finder.tables:
                        extracted = tab.extract()
                        if extracted and len(extracted) > 1:
                            md_tab = _format_table_as_markdown(extracted)
                            if md_tab:
                                tables_md.append(md_tab)
                except Exception as exc:
                    logger.debug("Table extraction skipped on page %s: %s", page_index + 1, exc)

                combined_parts = []
                if page_text:
                    combined_parts.append(page_text)
                if tables_md:
                    combined_parts.append("\n\n### Extracted Tables:\n" + "\n\n".join(tables_md))

                full_content = "\n\n".join(combined_parts).strip()
                if not full_content:
                    continue

                documents.append(
                    Document(
                        page_content=full_content,
                        metadata={
                            "source": str(path),
                            "source_file": path.name,
                            "doc_id": doc_hash,
                            "page": page_index,
                            "total_pages": page_count,
                            "ocr": used_ocr,
                        },
                    )
                )
        finally:
            pdf.close()

        logger.info("Loaded %s pages from %s (hash: %s)", len(documents), path.name, doc_hash)
        return documents

    def load_text(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads a plain text, markdown, or JSON document."""
        resolved_path = os.path.normpath(str(file_path))
        path = Path(resolved_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        doc_hash = compute_file_hash(resolved_path)
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1")

        if not content.strip():
            return []

        return [
            Document(
                page_content=content.strip(),
                metadata={
                    "source": str(path),
                    "source_file": path.name,
                    "doc_id": doc_hash,
                    "page": 0,
                    "total_pages": 1,
                    "format": path.suffix.lower().lstrip("."),
                },
            )
        ]

    def load_csv(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads a CSV or TSV file and formats rows as a structured Markdown table."""
        import csv

        resolved_path = os.path.normpath(str(file_path))
        path = Path(resolved_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        doc_hash = compute_file_hash(resolved_path)
        rows: list[list[str]] = []
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with open(resolved_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                if row:
                    rows.append(row)

        if not rows:
            return []

        md_table = _format_table_as_markdown(rows)
        summary_header = f"### Structured Dataset: {path.name} ({len(rows)} rows)\n\n"
        return [
            Document(
                page_content=summary_header + md_table,
                metadata={
                    "source": str(path),
                    "source_file": path.name,
                    "doc_id": doc_hash,
                    "page": 0,
                    "total_pages": 1,
                    "format": "csv",
                },
            )
        ]

    def load_json(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads a JSON file, formatting its objects or array elements as readable records."""
        resolved_path = os.path.normpath(str(file_path))
        path = Path(resolved_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        doc_hash = compute_file_hash(resolved_path)
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1")

        if not content.strip():
            return []
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {path.name}: {exc.msg} (line {exc.lineno}, column {exc.colno})."
            ) from exc

        records = payload if isinstance(payload, list) else [payload]
        return self._json_records_to_documents(path, records, doc_hash, "json")

    def load_jsonl(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads a JSON Lines file line by line, so a large file is never held in memory at once."""
        resolved_path = os.path.normpath(str(file_path))
        path = Path(resolved_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        doc_hash = compute_file_hash(resolved_path)
        return self._json_records_to_documents(path, self._iter_jsonl_records(path), doc_hash, "jsonl")

    def _iter_jsonl_records(self, path: Path) -> Iterator[Any]:
        """Streams decoded JSON Lines records, rejecting malformed lines with their line number."""
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line_number, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    yield json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {path.name}: {exc.msg} (column {exc.colno})."
                    ) from exc

    def _json_records_to_documents(
        self,
        path: Path,
        records: Iterable[Any],
        doc_hash: str,
        document_format: str,
    ) -> list[Document]:
        """Groups JSON records into bounded Documents that keep their record range in metadata."""
        documents: list[Document] = []
        group: list[str] = []
        group_start = 1
        group_chars = 0

        def flush(record_end: int) -> None:
            nonlocal group, group_start, group_chars
            if not group:
                return
            header = f"### JSON records {group_start}-{record_end} of {path.name}\n\n"
            documents.append(
                Document(
                    page_content=header + "\n\n".join(group),
                    metadata={
                        "source": str(path),
                        "source_file": path.name,
                        "doc_id": doc_hash,
                        "page": len(documents),
                        "record_group": len(documents) + 1,
                        "record_start": group_start,
                        "record_end": record_end,
                        "format": document_format,
                    },
                )
            )
            group = []
            group_chars = 0
            group_start = record_end + 1

        record_count = 0
        for record in records:
            record_count += 1
            rendered = _format_json_record(record)
            group.append(rendered)
            group_chars += len(rendered)
            if len(group) >= MAX_JSON_RECORDS_PER_DOCUMENT or group_chars >= self.chunk_size:
                flush(record_count)
        flush(record_count)

        for doc in documents:
            doc.metadata["total_pages"] = len(documents)
            doc.metadata["total_records"] = record_count

        logger.info("Loaded %s JSON records from %s into %s groups", record_count, path.name, len(documents))
        return documents

    def load_docx(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads paragraphs and tables from a Word (.docx) OOXML document safely."""
        resolved_path = os.path.normpath(str(file_path))
        path = Path(resolved_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        doc_hash = compute_file_hash(resolved_path)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        sections: list[str] = []

        with zipfile.ZipFile(resolved_path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                raise ValueError(f"Invalid DOCX archive (missing word/document.xml): {path.name}")
            root = _read_zip_xml_safely(zf, "word/document.xml")
            body = root.find("w:body", ns)
            if body is None:
                return []

            for child in body:
                tag = child.tag.rsplit("}", 1)[-1]
                if tag == "p":
                    para_text = "".join(t.text or "" for t in child.findall(".//w:t", ns)).strip()
                    if para_text:
                        sections.append(para_text)
                elif tag == "tbl":
                    table_rows: list[list[str | None]] = []
                    for tr in child.findall("./w:tr", ns):
                        row_cells: list[str | None] = []
                        for tc in tr.findall("./w:tc", ns):
                            cell_text = " ".join(
                                "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                                for p in tc.findall(".//w:p", ns)
                            ).strip()
                            row_cells.append(cell_text)
                        if any(row_cells):
                            table_rows.append(row_cells)
                    if table_rows:
                        sections.append(_format_table_as_markdown(table_rows))

        content = "\n\n".join(part for part in sections if part).strip()
        if not content:
            return []

        return [
            Document(
                page_content=content,
                metadata={
                    "source": str(path),
                    "source_file": path.name,
                    "doc_id": doc_hash,
                    "page": 0,
                    "total_pages": 1,
                    "format": "docx",
                },
            )
        ]

    def load_xlsx(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads worksheets from an Excel (.xlsx) workbook as structured Markdown tables."""
        resolved_path = os.path.normpath(str(file_path))
        path = Path(resolved_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        doc_hash = compute_file_hash(resolved_path)
        documents: list[Document] = []

        with zipfile.ZipFile(resolved_path, "r") as zf:
            names = set(zf.namelist())
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                sst = _read_zip_xml_safely(zf, "xl/sharedStrings.xml")
                for si in sst:
                    text = "".join(node.text or "" for node in si.iter() if node.tag.endswith("}t"))
                    shared_strings.append(text)

            sheet_names: list[str] = []
            if "xl/workbook.xml" in names:
                wb = _read_zip_xml_safely(zf, "xl/workbook.xml")
                for elem in wb.iter():
                    if elem.tag.endswith("}sheet") and elem.attrib.get("name"):
                        sheet_names.append(elem.attrib["name"])

            sheet_files = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            if not sheet_files:
                return []

            total_sheets = len(sheet_files)
            for idx, sheet_file in enumerate(sheet_files):
                sheet_root = _read_zip_xml_safely(zf, sheet_file)
                sheet_title = sheet_names[idx] if idx < len(sheet_names) else f"Sheet {idx + 1}"
                parsed_rows: list[list[str | None]] = []

                for elem in sheet_root.iter():
                    if elem.tag.endswith("}row"):
                        row_map: dict[int, str] = {}
                        for cell in elem:
                            if not cell.tag.endswith("}c"):
                                continue
                            col_idx = _col_letters_to_index(cell.attrib.get("r", "A1"))
                            cell_type = cell.attrib.get("t", "")
                            value = ""
                            if cell_type == "inlineStr":
                                value = "".join(n.text or "" for n in cell.iter() if n.tag.endswith("}t"))
                            else:
                                v_node = next((n for n in cell if n.tag.endswith("}v")), None)
                                raw_val = v_node.text if v_node is not None and v_node.text is not None else ""
                                if cell_type == "s" and raw_val.isdigit():
                                    s_idx = int(raw_val)
                                    value = shared_strings[s_idx] if s_idx < len(shared_strings) else raw_val
                                else:
                                    value = raw_val
                            row_map[col_idx] = value

                        if row_map:
                            max_col = max(row_map.keys()) + 1
                            parsed_rows.append([row_map.get(c, "") for c in range(max_col)])

                if parsed_rows:
                    md_table = _format_table_as_markdown(parsed_rows)
                    header = f"### Worksheet: {sheet_title} ({len(parsed_rows)} rows)\n\n"
                    documents.append(
                        Document(
                            page_content=header + md_table,
                            metadata={
                                "source": str(path),
                                "source_file": path.name,
                                "doc_id": doc_hash,
                                "page": idx,
                                "total_pages": total_sheets,
                                "sheet": sheet_title,
                                "format": "xlsx",
                            },
                        )
                    )

        return documents

    def load_document(self, file_path: str | os.PathLike[str]) -> list[Document]:
        """Loads a document of any supported format (.pdf, .txt, .md, .json, .jsonl, .csv, .tsv, .docx, .xlsx)."""
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext == ".pdf":
            return self.load_pdf(file_path)
        elif ext in (".txt", ".md"):
            return self.load_text(file_path)
        elif ext == ".json":
            return self.load_json(file_path)
        elif ext == ".jsonl":
            return self.load_jsonl(file_path)
        elif ext in (".csv", ".tsv"):
            return self.load_csv(file_path)
        elif ext == ".docx":
            return self.load_docx(file_path)
        elif ext == ".xlsx":
            return self.load_xlsx(file_path)
        else:
            raise ValueError(
                f"Unsupported file format: {ext}. "
                "Supported formats: .pdf, .txt, .md, .json, .jsonl, .csv, .tsv, .docx, .xlsx"
            )

    def load_documents(self, file_paths: list[str | os.PathLike[str]]) -> list[Document]:
        """Loads multiple documents across diverse formats into a unified document collection.

        Files with identical contents are loaded once: a repeated path, or a copy
        saved under another name, reuses the first file's chunks. The digest is
        checked before parsing, so a duplicate is never chunked or stored twice.
        """
        all_docs: list[Document] = []
        seen_hashes: set[str] = set()
        for fp in file_paths:
            doc_hash = compute_file_hash(fp)
            if doc_hash in seen_hashes:
                logger.info("Skipping duplicate document %s (hash: %s)", fp, doc_hash)
                continue
            seen_hashes.add(doc_hash)
            all_docs.extend(self.load_document(fp))
        return all_docs

    def _split_text_preserving_tables(self, text: str) -> list[str]:
        """Splits prose with RecursiveCharacterTextSplitter while keeping Markdown tables intact."""
        lines = text.splitlines()
        segments: list[tuple[bool, str]] = []
        buf: list[str] = []
        in_table = False

        for line in lines:
            is_table_line = line.strip().startswith("|") and "|" in line.strip()[1:]
            if is_table_line != in_table:
                if buf:
                    segments.append((in_table, "\n".join(buf).strip()))
                buf = [line]
                in_table = is_table_line
            else:
                buf.append(line)
        if buf:
            segments.append((in_table, "\n".join(buf).strip()))

        output_chunks: list[str] = []
        max_atomic_table = max(int(self.chunk_size * 1.6), 1600)

        for is_table, seg_text in segments:
            if not seg_text:
                continue
            if not is_table:
                output_chunks.extend(self.text_splitter.split_text(seg_text))
            elif len(seg_text) <= max_atomic_table:
                output_chunks.append(seg_text)
            else:
                # Split oversized table by rows while repeating header + separator in every chunk
                t_lines = seg_text.splitlines()
                header_block = t_lines[:2] if len(t_lines) >= 2 and "---" in t_lines[1] else []
                body_lines = t_lines[len(header_block) :]
                cur_lines = list(header_block)
                for row_line in body_lines:
                    candidate = "\n".join(cur_lines + [row_line])
                    if len(candidate) > self.chunk_size and len(cur_lines) > len(header_block):
                        output_chunks.append("\n".join(cur_lines))
                        cur_lines = list(header_block) + [row_line]
                    else:
                        cur_lines.append(row_line)
                if cur_lines:
                    output_chunks.append("\n".join(cur_lines))

        return output_chunks

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """Splits documents preserving tables, page/source metadata, and adjacent neighbor context."""
        if not documents:
            return []

        chunks: list[Document] = []
        for doc in documents:
            base_meta = dict(doc.metadata or {})
            pieces = self._split_text_preserving_tables(doc.page_content or "")
            for piece in pieces:
                if piece.strip():
                    chunks.append(Document(page_content=piece, metadata=dict(base_meta)))

        for idx, chunk in enumerate(chunks):
            metadata = dict(chunk.metadata or {})
            source_value = metadata.get("source") or metadata.get("source_file") or "Unknown"
            metadata["chunk_id"] = idx
            metadata["source_file"] = os.path.basename(str(source_value))
            metadata["page_number"] = int(metadata.get("page", 0) or 0) + 1
            metadata["doc_id"] = metadata.get("doc_id", "default")
            chunk.metadata = metadata

        # Attach bounded neighbor snippets for parent-context continuity when sharing the same file
        for idx, chunk in enumerate(chunks):
            cur_file = chunk.metadata["source_file"]
            if idx > 0 and chunks[idx - 1].metadata["source_file"] == cur_file:
                prev_text = chunks[idx - 1].page_content.strip()
                chunk.metadata["prev_chunk_snippet"] = prev_text[-220:]
            if idx + 1 < len(chunks) and chunks[idx + 1].metadata["source_file"] == cur_file:
                next_text = chunks[idx + 1].page_content.strip()
                chunk.metadata["next_chunk_snippet"] = next_text[:220]

        logger.info("Created %s text chunks.", len(chunks))
        return chunks
