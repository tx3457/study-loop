"""Compute local BGE-M3 and cross-encoder scores for the frozen retrieval cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "fixtures" / "retrieval.json"


def _weight_digest(path: Path) -> str:
    for name in ("model.safetensors", "pytorch_model.bin"):
        weights = path / name
        if weights.is_file():
            digest = hashlib.sha256()
            with weights.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()
    raise ValueError("Expected a local, single-file BGE checkpoint")


def score(cases_path: Path, encoder_dir: Path, reranker_dir: Path) -> dict:
    """Keep ranking and gold labels outside both inference calls."""
    import torch
    import transformers
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    raw = cases_path.read_bytes()
    data = json.loads(raw)
    texts = [d["text"] for d in data["documents"]]
    queries = data["queries"]
    if not queries or not texts or len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Expected documents and unique queries")
    model_hash = _weight_digest(encoder_dir)
    reranker_hash = _weight_digest(reranker_dir)
    torch.set_num_threads(1)
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(encoder_dir, **kwargs)
    encoder = AutoModel.from_pretrained(encoder_dir, weights_only=True, **kwargs).cpu().eval()

    @torch.inference_mode()
    def embed(sentences, encoder, tokenizer):
        embeddings = []
        for i in range(0, len(sentences), 8):
            inputs = tokenizer(sentences[i : i + 8], padding=True, return_tensors="pt")
            cls = encoder(**inputs).last_hidden_state[:, 0]
            embeddings.append(torch.nn.functional.normalize(cls, dim=1))
        return torch.cat(embeddings)

    start = perf_counter()
    corpus = embed(texts, encoder, tokenizer)
    index_ms = (perf_counter() - start) * 1000
    scores, times = {}, {}
    for q in queries:
        row, elapsed = {}, {}
        for name, text in (("dense", q["question"]), ("rewrite_dense", q["rewrite"])):
            start = perf_counter()
            row[name] = (embed([text], encoder, tokenizer) @ corpus.T)[0].tolist()
            elapsed[name] = round((perf_counter() - start) * 1000, 3)
        scores[q["id"]] = row
        times[q["id"]] = elapsed
    del encoder, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(reranker_dir, **kwargs)
    if not callable(tokenizer):
        raise ValueError("Missing local reranker tokenizer")
    ranker = (
        AutoModelForSequenceClassification.from_pretrained(
            reranker_dir, weights_only=True, **kwargs
        )
        .cpu()
        .eval()
    )
    with torch.inference_mode():
        for q in queries:
            start = perf_counter()
            values = []
            for i in range(0, len(texts), 8):
                batch = texts[i : i + 8]
                pairs = tokenizer(
                    [q["question"]] * len(batch), batch, padding=True, return_tensors="pt"
                )
                logits = ranker(**pairs).logits
                if logits.shape != (len(batch), 1):
                    raise ValueError("Expected one relevance logit per pair")
                values.extend(logits[:, 0].tolist())
            scores[q["id"]]["rerank"] = values
            times[q["id"]]["rerank_all"] = round((perf_counter() - start) * 1000, 3)
    return {
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "model": "BAAI/bge-m3",
        "reranker": "BAAI/bge-reranker-v2-m3",
        "weight_sha256": {"model": model_hash, "reranker": reranker_hash},
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "threads": 1,
            "batch_size": 8,
        },
        "index_ms": round(index_ms, 3),
        "inference_ms": times,
        "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--bge-m3", type=Path, required=True)
    parser.add_argument("--bge-reranker-v2-m3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
    )
    report = score(args.cases, args.bge_m3, args.bge_reranker_v2_m3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
