"""Verify that orjson is excluded and replaced by meteorjson at runtime."""

from __future__ import annotations

import importlib
import sys
from importlib import metadata

REQUIRED_DISTRIBUTIONS = (
    "meteorjson",
    "meteorjson-orjson",
    "fastapi",
    "pypdf",
    "chromadb",
    "langsmith",
    "langgraph-checkpoint-postgres",
)


def main() -> None:
    try:
        metadata.distribution("orjson")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise SystemExit(
            "ERROR: orjson is installed. Rebuild a clean environment with "
            "uv pip install --excludes requirements-excludes.txt -r requirements.txt"
        )

    missing = []
    for name in REQUIRED_DISTRIBUTIONS:
        try:
            metadata.distribution(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        raise SystemExit(
            "ERROR: required production distributions are missing from target environment: "
            + ", ".join(missing)
        )

    meteorjson = importlib.import_module("meteorjson")
    orjson = importlib.import_module("orjson")
    if orjson is not meteorjson:
        raise SystemExit(
            "ERROR: orjson did not resolve to meteorjson "
            f"(orjson={orjson!r}, meteorjson={meteorjson!r})."
        )

    round_trip = orjson.loads(orjson.dumps({"ok": True}))
    if round_trip != {"ok": True}:
        raise SystemExit(
            f"ERROR: meteorjson compatibility round-trip failed: {round_trip!r}"
        )

    print(
        f"Verified JSON runtime ({sys.executable}): "
        "orjson absent from metadata, import orjson is meteorjson, "
        f"and {len(REQUIRED_DISTRIBUTIONS)} required distributions present."
    )


if __name__ == "__main__":
    main()
