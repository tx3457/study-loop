"""Stage G: Per-subject, per-document stable concept identity with reversible merge/split.

Invariants:
- Concept identities are scoped strictly to ``(subject, document_id)``. Cross-document
  automatic merging is forbidden; graph candidates are returned read-only as hints.
- Light whitespace normalization only: math notation, programming-language symbols, and
  case-sensitive tokens (e.g. ``O(N)`` vs ``O(n)``, ``C`` vs ``C++``) are never folded.
- Resolution priority:
  1. Verified trusted question ``concept_id`` inside the same document.
  2. Explicitly confirmed alias in ``alias_index``.
  3. Exact light-normalized text inside the same document (blocked for 40-char stem fallback).
  4. Independent point (never auto-merged on weak similarity).
- Raw source observations are never mutated; merge/split update only the reversible mapping
  and recompute occurrences, unresolved counts, and Stage C SM-2 schedules after deduplicating
  by ``observation_id``.
- Missing historical observation IDs block automatic merging.
- Stage F ignore state follows the conservative union when merging until explicitly confirmed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from typing import Any

import services.memory as memory
from services.srs import is_low_confidence_stem_fallback, recompute_schedule_item

CONCEPT_IDENTITY_BANK = "concept_identity"
_WHITESPACE_RE = re.compile(r"\s+")


class ConceptIdentityError(ValueError):
    """Domain validation or invariant failure during concept mapping/merge/split."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        self.code = code
        self.detail = detail or code
        super().__init__(self.detail)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def light_normalize_text(text: str) -> str:
    """Trim leading/trailing whitespace and collapse internal whitespace runs only.

    Preserves case, mathematical notation, and programming language names verbatim.
    """
    if not isinstance(text, str):
        return ""
    return _WHITESPACE_RE.sub(" ", text.strip())


def make_concept_id(subject: str, document_id: str, canonical_text: str) -> str:
    """Stable deterministic concept_id scoped to (subject, document_id, normalized text)."""
    norm = light_normalize_text(canonical_text)
    payload = json.dumps(
        [subject, document_id, norm],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"cid_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _alias_key(document_id: str, normalized_text: str) -> str:
    return json.dumps(
        [document_id, normalized_text],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def empty_concept_state() -> dict[str, Any]:
    return {
        "version": 0,
        "concepts": {},
        "alias_index": {},
        "merge_history": [],
        "updated_at": None,
    }


async def get_concept_identity_state(user_id: str) -> dict[str, Any]:
    state = await memory.read_bank_state(user_id, CONCEPT_IDENTITY_BANK)
    if not isinstance(state, dict):
        return empty_concept_state()
    return state


def get_concept_identity_state_sync(user_id: str) -> dict[str, Any]:
    state = memory._read_bank_state_sync(user_id, CONCEPT_IDENTITY_BANK)
    if not isinstance(state, dict):
        return empty_concept_state()
    return state


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def resolve_confirmed_point(
    state: dict[str, Any] | None,
    *,
    document_id: str | None,
    point: str,
    stem_text: str | None = None,
) -> tuple[str | None, str]:
    """Resolve a point to ``(concept_id, canonical_name)`` ONLY when a same-document confirmed alias exists."""
    clean = (point or "").strip()
    if not clean or not document_id or not isinstance(state, dict):
        return None, clean
    norm = light_normalize_text(clean)
    if stem_text and is_low_confidence_stem_fallback(norm, stem_text):
        return None, clean
    concepts = state.get("concepts") or {}
    alias_index = state.get("alias_index") or {}
    cid = alias_index.get(_alias_key(document_id, norm))
    if cid and cid in concepts:
        entry = concepts[cid]
        if isinstance(entry, dict) and entry.get("document_id") == document_id:
            canonical = light_normalize_text(str(entry.get("canonical_name") or "")) or clean
            return str(cid), canonical
    return None, clean


def equivalent_point_names(
    state: dict[str, Any] | None,
    *,
    document_id: str | None,
    point: str,
) -> set[str]:
    """Return all confirmed equivalent names for ``(document_id, point)`` (always includes ``point.strip()``)."""
    clean = (point or "").strip()
    if not clean:
        return set()
    names = {clean}
    if not document_id or not isinstance(state, dict):
        return names
    norm = light_normalize_text(clean)
    concepts = state.get("concepts") or {}
    alias_index = state.get("alias_index") or {}
    cid = alias_index.get(_alias_key(document_id, norm))
    entry = concepts.get(cid) if cid else None
    if isinstance(entry, dict) and entry.get("document_id") == document_id:
        for raw in [entry.get("canonical_name") or "", *(entry.get("aliases") or [])]:
            alias = light_normalize_text(str(raw))
            if alias:
                names.add(alias)
    return names


def resolve_concept_identity(
    state: dict[str, Any] | None,
    *,
    subject: str,
    document_id: str,
    raw_text: str,
    trusted_concept_id: str | None = None,
    stem_text: str | None = None,
    graph_candidates: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Resolve text to a stable per-document concept identity without unsafe auto-merging."""
    norm = light_normalize_text(raw_text)
    concepts = (state or {}).get("concepts") or {}
    alias_index = (state or {}).get("alias_index") or {}
    candidates = [light_normalize_text(c) for c in (graph_candidates or ()) if light_normalize_text(c)]

    # 1. Trusted question binding (highest priority, strictly within same document)
    if trusted_concept_id and trusted_concept_id in concepts:
        entry = concepts[trusted_concept_id]
        if isinstance(entry, dict) and entry.get("document_id") == document_id:
            return {
                "concept_id": trusted_concept_id,
                "canonical_name": entry.get("canonical_name") or norm,
                "document_id": document_id,
                "match_source": "trusted_question",
                "candidates": candidates,
            }

    # Low-confidence 40-char stem fallback must NEVER collapse distinct questions into one concept!
    if stem_text and is_low_confidence_stem_fallback(norm, stem_text):
        return {
            "concept_id": None,
            "canonical_name": norm,
            "document_id": document_id,
            "match_source": "stem_fallback_isolated",
            "candidates": candidates,
        }

    if not norm:
        return {
            "concept_id": None,
            "canonical_name": "",
            "document_id": document_id,
            "match_source": "empty",
            "candidates": candidates,
        }

    # 2. Explicitly confirmed alias in the same document
    akey = _alias_key(document_id, norm)
    mapped_cid = alias_index.get(akey)
    if mapped_cid and mapped_cid in concepts:
        entry = concepts[mapped_cid]
        if isinstance(entry, dict) and entry.get("document_id") == document_id:
            canonical = str(entry.get("canonical_name") or norm)
            source = "exact_text" if light_normalize_text(canonical) == norm else "confirmed_alias"
            return {
                "concept_id": mapped_cid,
                "canonical_name": canonical,
                "document_id": document_id,
                "match_source": source,
                "candidates": candidates,
            }

    # 3. Exact light-normalized text inside same document (never auto-merged via graph_candidates)
    deterministic_cid = make_concept_id(subject, document_id, norm)
    return {
        "concept_id": deterministic_cid,
        "canonical_name": norm,
        "document_id": document_id,
        "match_source": "exact_text",
        "candidates": candidates,
    }


async def register_confirmed_alias(
    user_id: str,
    *,
    document_id: str,
    canonical_name: str,
    alias_text: str,
    source: str = "confirmed_alias",
) -> dict[str, Any]:
    """Register or update a confirmed per-document concept and reversible alias mapping."""
    clean_doc = (document_id or "").strip()
    clean_canonical = light_normalize_text(canonical_name)
    clean_alias = light_normalize_text(alias_text)
    if not clean_doc or not clean_canonical or not clean_alias:
        raise ConceptIdentityError("invalid_concept_alias", "document_id, canonical_name, and alias_text are required")
    if (
        len(clean_doc) > 512
        or len(clean_canonical) > 200
        or len(clean_alias) > 200
        or _has_control_chars(clean_doc)
        or _has_control_chars(clean_canonical)
        or _has_control_chars(clean_alias)
    ):
        raise ConceptIdentityError("invalid_concept_alias", "invalid length or control characters in concept alias")

    now_iso = _utc_now_iso()
    cid = make_concept_id(user_id, clean_doc, clean_canonical)

    def _mutate(current: dict | None) -> tuple[dict, dict[str, Any]]:
        state = copy.deepcopy(current) if isinstance(current, dict) else empty_concept_state()
        new_ver = int(state.get("version", 0)) + 1
        concepts = dict(state.get("concepts") or {})
        alias_index = dict(state.get("alias_index") or {})

        entry = dict(concepts.get(cid) or {})
        aliases = list(entry.get("aliases") or [])
        for candidate in (clean_canonical, clean_alias):
            akey = _alias_key(clean_doc, candidate)
            prev_cid = alias_index.get(akey)
            if prev_cid and prev_cid != cid and isinstance(concepts.get(prev_cid), dict):
                prev_entry = dict(concepts[prev_cid])
                prev_entry["aliases"] = [a for a in (prev_entry.get("aliases") or []) if a != candidate]
                concepts[prev_cid] = prev_entry
            if candidate not in aliases:
                aliases.append(candidate)
            alias_index[akey] = cid

        entry.update(
            {
                "concept_id": cid,
                "subject": user_id,
                "document_id": clean_doc,
                "canonical_name": clean_canonical,
                "aliases": aliases,
                "source": source,
                "version": new_ver,
                "created_at": entry.get("created_at") or now_iso,
                "updated_at": now_iso,
            }
        )
        concepts[cid] = entry
        state["version"] = new_ver
        state["concepts"] = concepts
        state["alias_index"] = alias_index
        state["updated_at"] = now_iso
        return state, copy.deepcopy(entry)

    result = await memory.mutate_bank_state(user_id, CONCEPT_IDENTITY_BANK, _mutate)
    await memory.ensure_durable_memory_persistence()
    return result


async def remove_confirmed_alias(
    user_id: str,
    *,
    document_id: str,
    alias_text: str,
) -> dict[str, Any]:
    """Reversibly remove a confirmed alias in one document without mutating raw learning events."""
    clean_doc = (document_id or "").strip()
    clean_alias = light_normalize_text(alias_text)
    if not clean_doc or not clean_alias or _has_control_chars(clean_doc) or _has_control_chars(clean_alias):
        raise ConceptIdentityError("invalid_concept_alias", "valid document_id and alias_text are required")

    now_iso = _utc_now_iso()

    def _mutate(current: dict | None) -> tuple[dict, dict[str, Any]]:
        state = copy.deepcopy(current) if isinstance(current, dict) else empty_concept_state()
        concepts = dict(state.get("concepts") or {})
        alias_index = dict(state.get("alias_index") or {})
        akey = _alias_key(clean_doc, clean_alias)
        cid = alias_index.get(akey)
        entry = concepts.get(cid) if cid else None
        if not isinstance(entry, dict) or entry.get("document_id") != clean_doc:
            raise ConceptIdentityError("alias_not_found", f"confirmed alias {clean_alias!r} not found")

        new_ver = int(state.get("version", 0)) + 1
        canonical = light_normalize_text(str(entry.get("canonical_name") or ""))
        if clean_alias == canonical:
            for alias in [canonical, *(entry.get("aliases") or [])]:
                norm_a = light_normalize_text(str(alias))
                if norm_a:
                    alias_index.pop(_alias_key(clean_doc, norm_a), None)
            concepts.pop(cid, None)
            remaining: list[str] = []
        else:
            alias_index.pop(akey, None)
            remaining = [a for a in (entry.get("aliases") or []) if light_normalize_text(str(a)) != clean_alias]
            non_canonical = [a for a in remaining if light_normalize_text(str(a)) != canonical]
            if not non_canonical:
                if canonical:
                    alias_index.pop(_alias_key(clean_doc, canonical), None)
                concepts.pop(cid, None)
                remaining = []
            else:
                entry = dict(entry)
                entry["aliases"] = remaining
                entry["version"] = new_ver
                entry["updated_at"] = now_iso
                concepts[cid] = entry

        state["version"] = new_ver
        state["concepts"] = concepts
        state["alias_index"] = alias_index
        state["updated_at"] = now_iso
        return state, {
            "document_id": clean_doc,
            "concept_id": cid,
            "removed_alias": clean_alias,
            "remaining_aliases": remaining,
            "version": new_ver,
        }

    result = await memory.mutate_bank_state(user_id, CONCEPT_IDENTITY_BANK, _mutate)
    await memory.ensure_durable_memory_persistence()
    return result


async def list_confirmed_aliases(
    user_id: str,
    *,
    document_id: str | None = None,
) -> list[dict[str, Any]]:
    """List confirmed per-document concept alias mappings for ``user_id``."""
    state = await get_concept_identity_state(user_id)
    concepts = state.get("concepts") or {}
    items = [
        copy.deepcopy(entry)
        for entry in concepts.values()
        if isinstance(entry, dict)
        and (document_id is None or entry.get("document_id") == document_id)
    ]
    items.sort(key=lambda item: (str(item.get("document_id") or ""), str(item.get("canonical_name") or "")))
    return items


def _validate_observations_for_recompute(observations: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate observations by observation_id; reject missing observation IDs."""
    deduped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for obs in observations:
        if not isinstance(obs, dict):
            raise ConceptIdentityError("insufficient_observation_evidence", "observation must be a dict")
        obs_id = obs.get("observation_id")
        if not isinstance(obs_id, str) or not obs_id.strip():
            raise ConceptIdentityError(
                "insufficient_observation_evidence",
                "historical observation is missing observation_id; refusing unsafe merge",
            )
        clean_id = obs_id.strip()
        if clean_id in seen_ids:
            continue
        seen_ids.add(clean_id)
        deduped.append(obs)
    return deduped


def recompute_concept_metrics(
    state: dict[str, Any],
    *,
    concept_id: str,
    observations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Recompute occurrences, unresolved count, and Stage C SM-2 schedule for one concept_id."""
    concepts = (state or {}).get("concepts") or {}
    entry = concepts.get(concept_id)
    if not isinstance(entry, dict):
        raise ConceptIdentityError("concept_not_found", f"concept {concept_id} not found")
    doc_id = str(entry["document_id"])
    valid_aliases = {
        light_normalize_text(a)
        for a in [entry.get("canonical_name") or "", *(entry.get("aliases") or [])]
        if light_normalize_text(a)
    }

    deduped = _validate_observations_for_recompute(observations)
    matched: list[dict[str, Any]] = []
    for obs in deduped:
        if obs.get("document_id") != doc_id:
            continue
        obs_cid = obs.get("concept_id")
        obs_point = light_normalize_text(str(obs.get("point") or ""))
        if obs_cid == concept_id or (obs_point and obs_point in valid_aliases):
            matched.append(obs)

    unresolved_count = sum(
        1 for obs in matched if not bool(obs.get("resolved")) and not bool(obs.get("passed"))
    )
    schedule_inputs = [
        {
            "schedule_key": concept_id,
            "kind": "concept",
            "point": entry["canonical_name"],
            "document_id": doc_id,
            "source_error_id": None,
            "session_id": str(obs.get("session_id") or ""),
            "observed_at": str(obs.get("observed_at") or ""),
            "review_date": str(obs.get("review_date") or str(obs.get("observed_at") or "")[:10]),
            "min_question_index": int(obs.get("min_question_index", 0) or 0),
            "passed": bool(obs.get("passed")),
            "quality": int(obs.get("quality", 4 if obs.get("passed") else 1)),
        }
        for obs in matched
        if obs.get("review_date") or obs.get("observed_at")
    ]
    schedule = recompute_schedule_item(None, schedule_inputs) if schedule_inputs else None
    return {
        "concept_id": concept_id,
        "canonical_name": entry["canonical_name"],
        "document_id": doc_id,
        "occurrences": len(matched),
        "unresolved_count": unresolved_count,
        "observation_ids": [str(obs["observation_id"]) for obs in matched],
        "schedule": schedule,
    }


async def merge_concepts(
    user_id: str,
    *,
    document_id: str,
    target_concept_id: str,
    source_concept_id: str,
    observations: Sequence[dict[str, Any]],
    ignored_points: Iterable[tuple[str | None, str]] | None = None,
    confirm_ignore_override: bool = False,
) -> dict[str, Any]:
    """Reversibly merge ``source_concept_id`` into ``target_concept_id`` within one document."""
    if target_concept_id == source_concept_id:
        raise ConceptIdentityError("same_concept_merge", "cannot merge a concept into itself")
    # Validate observation evidence up front before mutating any state!
    _validate_observations_for_recompute(observations)
    ignored_set = {
        (doc, light_normalize_text(pt))
        for doc, pt in (ignored_points or ())
        if light_normalize_text(pt)
    }
    now_iso = _utc_now_iso()
    merge_id = f"mrg_{uuid.uuid4().hex[:12]}"

    def _mutate(current: dict | None) -> tuple[dict, dict[str, Any]]:
        state = copy.deepcopy(current) if isinstance(current, dict) else empty_concept_state()
        concepts = dict(state.get("concepts") or {})
        alias_index = dict(state.get("alias_index") or {})
        merge_history = list(state.get("merge_history") or [])

        target = concepts.get(target_concept_id)
        source = concepts.get(source_concept_id)
        if not isinstance(target, dict) or not isinstance(source, dict):
            raise ConceptIdentityError("concept_not_found", "target or source concept missing")
        if target.get("document_id") != document_id or source.get("document_id") != document_id:
            raise ConceptIdentityError(
                "cross_document_merge_forbidden",
                "automatic or manual cross-document concept merge is not allowed",
            )

        prev_target = copy.deepcopy(target)
        prev_source = copy.deepcopy(source)

        new_ver = int(state.get("version", 0)) + 1
        combined_aliases = list(target.get("aliases") or [])
        for alias in [source.get("canonical_name") or "", *(source.get("aliases") or [])]:
            norm_a = light_normalize_text(alias)
            if norm_a and norm_a not in combined_aliases:
                combined_aliases.append(norm_a)
            if norm_a:
                alias_index[_alias_key(document_id, norm_a)] = target_concept_id

        target["aliases"] = combined_aliases
        target["version"] = new_ver
        target["updated_at"] = now_iso
        concepts[target_concept_id] = target
        concepts.pop(source_concept_id, None)

        # Conservative Stage F ignore propagation: if either side is ignored, keep ignored unless confirmed
        all_names = [
            prev_target.get("canonical_name") or "",
            *(prev_target.get("aliases") or []),
            prev_source.get("canonical_name") or "",
            *(prev_source.get("aliases") or []),
        ]
        any_ignored = any(
            (document_id, light_normalize_text(name)) in ignored_set
            or (None, light_normalize_text(name)) in ignored_set
            for name in all_names
            if light_normalize_text(name)
        )
        effective_ignored = False if confirm_ignore_override else any_ignored

        merge_record = {
            "merge_id": merge_id,
            "version": new_ver,
            "document_id": document_id,
            "target_concept_id": target_concept_id,
            "source_concept_id": source_concept_id,
            "previous_target": prev_target,
            "previous_source": prev_source,
            "reverted": False,
            "created_at": now_iso,
        }
        merge_history.append(merge_record)

        state["version"] = new_ver
        state["concepts"] = concepts
        state["alias_index"] = alias_index
        state["merge_history"] = merge_history
        state["updated_at"] = now_iso

        metrics = recompute_concept_metrics(
            state, concept_id=target_concept_id, observations=observations
        )
        return state, {
            "merge_id": merge_id,
            "version": new_ver,
            "target_concept_id": target_concept_id,
            "effective_ignored": effective_ignored,
            "metrics": metrics,
        }

    out = await memory.mutate_bank_state(user_id, CONCEPT_IDENTITY_BANK, _mutate)
    await memory.ensure_durable_memory_persistence()
    return out


async def split_concept(
    user_id: str,
    *,
    document_id: str,
    merge_id: str,
    observations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Reversibly undo a merge without losing any original observations or schedules."""
    _validate_observations_for_recompute(observations)
    now_iso = _utc_now_iso()

    def _mutate(current: dict | None) -> tuple[dict, dict[str, Any]]:
        state = copy.deepcopy(current) if isinstance(current, dict) else empty_concept_state()
        concepts = dict(state.get("concepts") or {})
        alias_index = dict(state.get("alias_index") or {})
        merge_history = list(state.get("merge_history") or [])

        rec = next(
            (
                item
                for item in reversed(merge_history)
                if isinstance(item, dict)
                and item.get("merge_id") == merge_id
                and item.get("document_id") == document_id
                and not item.get("reverted")
            ),
            None,
        )
        if rec is None:
            raise ConceptIdentityError("merge_not_found", f"active merge {merge_id} not found")

        new_ver = int(state.get("version", 0)) + 1
        prev_target = copy.deepcopy(rec["previous_target"])
        prev_source = copy.deepcopy(rec["previous_source"])
        target_cid = str(rec["target_concept_id"])
        source_cid = str(rec["source_concept_id"])

        prev_target["version"] = new_ver
        prev_target["updated_at"] = now_iso
        prev_source["version"] = new_ver
        prev_source["updated_at"] = now_iso

        concepts[target_cid] = prev_target
        concepts[source_cid] = prev_source

        # Rebuild exact alias_index entries for both restored concepts
        for a in [prev_target.get("canonical_name") or "", *(prev_target.get("aliases") or [])]:
            norm_a = light_normalize_text(a)
            if norm_a:
                alias_index[_alias_key(document_id, norm_a)] = target_cid
        for a in [prev_source.get("canonical_name") or "", *(prev_source.get("aliases") or [])]:
            norm_a = light_normalize_text(a)
            if norm_a:
                alias_index[_alias_key(document_id, norm_a)] = source_cid

        rec["reverted"] = True
        rec["reverted_at"] = now_iso

        state["version"] = new_ver
        state["concepts"] = concepts
        state["alias_index"] = alias_index
        state["merge_history"] = merge_history
        state["updated_at"] = now_iso

        target_metrics = recompute_concept_metrics(
            state, concept_id=target_cid, observations=observations
        )
        restored_metrics = recompute_concept_metrics(
            state, concept_id=source_cid, observations=observations
        )
        return state, {
            "merge_id": merge_id,
            "version": new_ver,
            "target_metrics": target_metrics,
            "restored_metrics": restored_metrics,
        }

    out = await memory.mutate_bank_state(user_id, CONCEPT_IDENTITY_BANK, _mutate)
    await memory.ensure_durable_memory_persistence()
    return out


def dual_read_weak_points(
    state: dict[str, Any] | None,
    *,
    subject: str,
    document_id: str,
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Dual-read new concept_id records and legacy text-only weak points compatibly."""
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        raw_point = str(rec.get("point") or "")
        res = resolve_concept_identity(
            state,
            subject=subject,
            document_id=document_id,
            raw_text=raw_point,
            trusted_concept_id=rec.get("concept_id"),
            stem_text=rec.get("stem_text"),
        )
        key = res["concept_id"] or f"raw:{light_normalize_text(raw_point)}"
        occ = int(rec.get("occurrences", 1) or 1)
        if key not in grouped:
            order.append(key)
            grouped[key] = {
                "concept_id": res["concept_id"],
                "display_name": res["canonical_name"],
                "document_id": document_id,
                "occurrences": occ,
                "match_source": res["match_source"],
            }
        else:
            grouped[key]["occurrences"] += occ
    return [grouped[k] for k in order]
