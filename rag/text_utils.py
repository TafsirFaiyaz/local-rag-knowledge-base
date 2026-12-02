"""Text normalization, tokenization, sentence splitting, and citation helpers."""

from __future__ import annotations

import re
from typing import Iterable

# A compact English stop-word list keeps BM25 focused on content terms without
# pulling in a corpus download.
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can can't cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's i i'd i'll i'm i've
    if in into is isn't it it's its itself let's me more most mustn't my myself
    no nor not of off on once only or other ought our ours ourselves out over
    own same shan't she she'd she'll she's should shouldn't so some such than
    that that's the their theirs them themselves then there there's these they
    they'd they'll they're they've this those through to too under until up
    very was wasn't we we'd we'll we're we've were weren't what what's when
    when's where where's which while who who's whom why why's with won't would
    wouldn't you you'd you'll you're you've your yours yourself yourselves
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._+-][a-z0-9]+)*")
_INLINE_CITATION_RE = re.compile(
    r"\s*\[[^\[\]\r\n]*\bp\.\s*\d+\][.!?]?", re.IGNORECASE
)
_SOURCE_ID_RE = re.compile(r"\s*\[S\d+\]", re.IGNORECASE)
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9])"
)
_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "fig.",
        "no.",
        "inc.",
        "ltd.",
        "u.s.",
        "u.k.",
        "approx.",
        "dept.",
        "est.",
        "min.",
        "max.",
    }
)

CITATION_RE = re.compile(r"\[[^\[\]\r\n]+,\s*p\.\s*\d+\]")
ENDS_WITH_CITATION_RE = re.compile(
    r"(?:\[[^\[\]\r\n]+,\s*p\.\s*\d+\])+\s*$"
)


def normalize_text(value: str) -> str:
    """Normalize line endings and collapse whitespace without losing paragraphs."""
    text = value.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Lowercase lexical tokens with stop-words removed, used by BM25."""
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def stem_token(token: str) -> str:
    """Conservative suffix stripping for lightweight lexical matching.

    This is deliberately small: it handles the plural and verb forms that
    commonly separate a user's question from a document's wording without
    pulling in a corpus or a full stemming dependency.
    """
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def _ends_with_abbreviation(sentence: str) -> bool:
    match = re.search(r"([A-Za-z.]+)$", sentence.strip())
    return bool(match and match.group(1).lower() in _ABBREVIATIONS)


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences while respecting common abbreviations.

    The splitter intentionally favours under-splitting: a citation attached to
    the end of a sentence remains attached to that sentence.
    """
    normalized = normalize_text(text).replace("\n", " ")
    if not normalized:
        return []

    parts = _SENTENCE_BOUNDARY_RE.split(normalized)
    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def ensure_terminal_punctuation(sentence: str) -> str:
    sentence = sentence.strip()
    if not sentence:
        return ""
    if sentence[-1] not in ".!?":
        return f"{sentence}."
    return sentence


def strip_inline_citations(text: str) -> str:
    """Remove model-generated citation markers before canonical formatting."""
    cleaned = _INLINE_CITATION_RE.sub("", text)
    cleaned = _SOURCE_ID_RE.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def format_citation(file_name: str, page_number: int) -> str:
    safe_name = re.sub(r"[\[\]\r\n]+", " ", str(file_name)).strip()
    if not safe_name:
        safe_name = "unknown"
    try:
        page = int(page_number)
    except (TypeError, ValueError):
        page = 1
    return f"[{safe_name}, p. {page}]"


def citation_contract_ok(text: str) -> bool:
    """True when every non-empty line ends with one or more valid citations."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    return all(ENDS_WITH_CITATION_RE.search(line) for line in lines)


def extract_citations(text: str) -> list[tuple[str, int]]:
    """Extract canonical (file, page) pairs from text, in order of appearance."""
    citations: list[tuple[str, int]] = []
    for match in CITATION_RE.finditer(text):
        inner = match.group(0)[1:-1]
        file_part, _, page_part = inner.rpartition(",")
        file_name = file_part.strip()
        page_match = re.search(r"p\.\s*(\d+)", page_part, re.IGNORECASE)
        if file_name and page_match:
            citations.append((file_name, int(page_match.group(1))))
    return citations


def unique_preserving_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate on a word boundary and mark the omission."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{clipped}..."
