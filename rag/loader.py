"""Recursive document loading for PDF, Markdown, and plain text files."""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .text_utils import normalize_text

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".md", ".markdown", ".txt"}
)


class DocumentLoadError(RuntimeError):
    """Raised when a supported file cannot be parsed."""


class UnsupportedFileError(DocumentLoadError):
    """Raised for a file extension outside the supported set."""


class EmptyDocumentError(DocumentLoadError):
    """Raised when a document contains no extractable text."""


@dataclass(frozen=True, slots=True)
class Page:
    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    path: Path
    relative_path: str
    file_name: str
    file_type: str
    pages: tuple[Page, ...]
    size_bytes: int
    sha256: str


def _decode_text(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _load_pdf(raw: bytes, path: Path) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            # Many "protected" PDFs use an empty user password.
            if reader.decrypt("") == 0:
                raise DocumentLoadError(
                    f"{path.name}: PDF is encrypted and cannot be read"
                )
        pages: list[Page] = []
        for index, pdf_page in enumerate(reader.pages, start=1):
            try:
                extracted = pdf_page.extract_text() or ""
            except Exception as exc:  # pypdf can raise parser-specific errors
                raise DocumentLoadError(
                    f"{path.name}: failed to extract page {index}: {exc}"
                ) from exc
            text = normalize_text(extracted)
            if text:
                pages.append(Page(page_number=index, text=text))
        return pages
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"{path.name}: invalid PDF: {exc}") from exc


def load_document(path: Path, docs_root: Path) -> LoadedDocument:
    """Parse one document into page-aware text and content hash."""
    path = path.resolve()
    docs_root = docs_root.resolve()
    try:
        relative_path = path.relative_to(docs_root).as_posix()
    except ValueError as exc:
        raise DocumentLoadError(f"{path} is outside {docs_root}") from exc

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(f"Unsupported file type: {path.suffix}")

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"{path.name}: cannot read file: {exc}") from exc

    digest = hashlib.sha256(raw).hexdigest()

    if suffix == ".pdf":
        pages = _load_pdf(raw, path)
    else:
        text = normalize_text(_decode_text(raw))
        pages = [Page(page_number=1, text=text)] if text else []

    if not pages:
        raise EmptyDocumentError(
            f"{relative_path}: no extractable text "
            "(scanned PDFs need OCR before ingestion)"
        )

    return LoadedDocument(
        path=path,
        relative_path=relative_path,
        file_name=path.name,
        file_type="markdown" if suffix in {".md", ".markdown"} else suffix[1:],
        pages=tuple(pages),
        size_bytes=len(raw),
        sha256=digest,
    )


def scan_document_paths(docs_root: Path) -> list[Path]:
    """Recursively find supported, non-hidden documents in deterministic order."""
    docs_root = docs_root.resolve()
    if not docs_root.exists():
        return []

    paths: list[Path] = []
    for path in docs_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(docs_root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        paths.append(path)

    return sorted(paths, key=lambda item: item.relative_to(docs_root).as_posix().lower())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
