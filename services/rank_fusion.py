"""Pure rank fusion shared by the retriever and offline benchmarks."""


def weighted_rrf(
    ranked_lists: list[tuple[float, list[str], list[str]]], limit: int, k: int = 60
) -> tuple[list[str], list[str]]:
    """Fuse (weight, ids, docs) rankings by weighted reciprocal rank.

    Each list adds weight / (k + rank) for rank starting at 1. Ties keep the order
    in which ids were first seen, so equal weights reproduce plain RRF exactly.
    """
    scores: dict[str, float] = {}
    id_to_doc: dict[str, str] = {}
    for weight, ids, docs in ranked_lists:
        if weight == 0:
            continue
        for rank, (doc_id, doc) in enumerate(zip(ids, docs, strict=True)):
            scores[doc_id] = scores.get(doc_id, 0) + weight / (k + rank + 1)
            id_to_doc.setdefault(doc_id, doc)
    top_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
    return top_ids, [id_to_doc[doc_id] for doc_id in top_ids]
