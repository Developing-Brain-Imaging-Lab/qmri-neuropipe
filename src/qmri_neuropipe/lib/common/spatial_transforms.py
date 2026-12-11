from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


def normalize_transform_chain(transform: dict | list[dict] | None) -> list[dict]:
    if transform is None:
        return []
    if isinstance(transform, list):
        return [deepcopy(item) for item in transform if isinstance(item, dict)]
    if isinstance(transform, dict):
        return [deepcopy(transform)]
    return []


def append_transform(chain: dict | list[dict] | None, transform: dict | None) -> list[dict]:
    out = normalize_transform_chain(chain)
    if isinstance(transform, dict):
        out.append(deepcopy(transform))
    return out


def latest_usable_linear_transform(chain: dict | list[dict] | None) -> dict | None:
    for item in reversed(normalize_transform_chain(chain)):
        if item.get("usable_for_gnl_mapping") and item.get("type") == "linear":
            return item
    return None


def write_transform_chain_to_sidecar(json_path: Path | None, chain: dict | list[dict] | None) -> None:
    if not json_path:
        return
    json_path = Path(json_path)
    if not json_path.exists():
        return
    payload = json.loads(json_path.read_text())
    # Some producers (notably ``mrconvert -json_export`` when the source has
    # no JSON metadata) emit the valid JSON value ``null``.  Treat that as an
    # empty sidecar so provenance can still be attached.
    if payload is None:
        payload = {}
    elif not isinstance(payload, dict):
        raise TypeError(
            f"Expected a JSON object in sidecar {json_path}, "
            f"got {type(payload).__name__}"
        )
    payload["SpatialTransformChain"] = normalize_transform_chain(chain)
    with json_path.open("w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
