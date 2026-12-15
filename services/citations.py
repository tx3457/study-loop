"""Server-side evidence registry and citation-ID validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable

from models.citation import CitationView


_CHUNK_INDEX_RE = re.compile(r"_chunk_(\d+)$")


@dataclass(frozen=True)
class EvidenceChunk:
    chunk_id: str
    document_id: str
    text: str
    rank: int
    page_number: int | None = None


@dataclass(frozen=True)
class CitationResolution:
    citations: list[CitationView]
    invalid_ids: list[str]


EvidenceRegistry = dict[str, EvidenceChunk]


def collect_search_evidence(
    result: str,
    registry: EvidenceRegistry,
    *,
    expected_document_id: str | None = None,
) -> int:
    """Add aligned ``chunks/chunk_ids`` from a search observation.

    Malformed payloads fail closed and leave the registry unchanged.  The
    caller may still expose the tool error to the model, but it cannot become
    citation evidence.
    """

    try:
        payload = json.loads(result)
    except (TypeError, json.JSONDecodeError):
        return 0
    if not isinstance(payload, dict):
        return 0

    document_id = payload.get("document_id")
    chunks = payload.get("chunks")
    chunk_ids = payload.get("chunk_ids")
    page_numbers = payload.get("page_numbers")
    if page_numbers is None and isinstance(chunk_ids, list):
        page_numbers = [None] * len(chunk_ids)
    if (
        not isinstance(document_id, str)
        or not document_id.strip()
        or (expected_document_id is not None and document_id != expected_document_id)
        or not isinstance(chunks, list)
        or not isinstance(chunk_ids, list)
        or len(chunks) != len(chunk_ids)
        or any(not isinstance(chunk, str) or not chunk.strip() for chunk in chunks)
        or any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in chunk_ids
        )
        or len(set(chunk_ids)) != len(chunk_ids)
        or not isinstance(page_numbers, list)
        or len(page_numbers) != len(chunk_ids)
        or any(
            page is not None
            and (not isinstance(page, int) or isinstance(page, bool) or page < 1)
            for page in page_numbers
        )
    ):
        return 0

    additions = {
        chunk_id: EvidenceChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            text=chunk,
            rank=rank,
            page_number=page,
        )
        for rank, (chunk_id, chunk, page) in enumerate(
            zip(chunk_ids, chunks, page_numbers), 1
        )
    }
    for chunk_id, evidence in additions.items():
        existing = registry.get(chunk_id)
        if existing is not None and (
            existing.document_id != evidence.document_id
            or existing.text != evidence.text
        ):
            return 0
    for chunk_id, evidence in additions.items():
        registry.setdefault(chunk_id, evidence)
    return len(additions)


def resolve_citations(
    requested_ids: Iterable[str] | None,
    registry: EvidenceRegistry,
    *,
    observed_ids: Iterable[str] | None = None,
) -> CitationResolution:
    """Resolve only IDs observed in this run; deduplicate in model order.

    When ``observed_ids`` is provided, citations require the intersection of
    ``registry`` and ``observed_ids`` so evidence never shown in full to the
    model cannot be cited merely because it was registered earlier.
    """
    allowed_observed = set(observed_ids) if observed_ids is not None else None
    citations: list[CitationView] = []
    invalid_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in requested_ids or []:
        if not isinstance(raw_id, str) or raw_id in seen:
            continue
        seen.add(raw_id)
        evidence = registry.get(raw_id)
        if evidence is None or (
            allowed_observed is not None and raw_id not in allowed_observed
        ):
            invalid_ids.append(raw_id)
            continue
        index_match = _CHUNK_INDEX_RE.search(evidence.chunk_id)
        citations.append(CitationView(
            chunk_id=evidence.chunk_id,
            document_id=evidence.document_id,
            chunk_index=int(index_match.group(1)) if index_match else None,
            page_number=evidence.page_number,
            rank=evidence.rank,
            snippet=evidence.text[:240],
        ))
    return CitationResolution(citations=citations, invalid_ids=invalid_ids)
