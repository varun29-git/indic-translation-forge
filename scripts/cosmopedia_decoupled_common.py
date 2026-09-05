#!/usr/bin/env python3
"""Shared immutable protocol for decoupled Cosmopedia CPU/GPU workers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

from botocore.exceptions import ClientError


LANGUAGES = ("hin_Deva", "ben_Beng", "pan_Guru", "guj_Gujr", "tam_Taml", "tel_Telu")
PREPARED_MARKER = "prepared/_READY.json"
TRANSLATED_MARKER = "translated/_SUCCESS.json"
FINAL_MARKER = "_SUCCESS.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri!r}")
    return parsed.netloc, parsed.path.strip("/").rstrip("/")


def get_json(client, bucket: str, key: str) -> dict[str, object] | None:
    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise
    return json.loads(response["Body"].read().decode("utf-8"))


def put_json(client, bucket: str, key: str, payload: dict[str, object]) -> None:
    """Write a marker idempotently; never replace conflicting state."""
    existing = get_json(client, bucket, key)
    if existing is not None:
        if canonical_json(existing) == canonical_json(payload):
            return
        raise RuntimeError(f"conflicting marker: s3://{bucket}/{key}")
    try:
        client.put_object(
            Bucket=bucket, Key=key, Body=canonical_json(payload),
            ContentType="application/json", IfNoneMatch="*",
        )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
            raise
        existing = get_json(client, bucket, key)
        if existing is None or canonical_json(existing) != canonical_json(payload):
            raise RuntimeError(f"concurrent conflicting marker: s3://{bucket}/{key}") from error


def artifact_manifest(root: Path, names: tuple[str, ...]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for name in names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        result[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    return result


def upload_artifacts(client, bucket: str, prefix: str, root: Path, artifacts: dict[str, dict[str, object]]) -> None:
    for name, expected in sorted(artifacts.items()):
        path = root / name
        if path.stat().st_size != int(expected["bytes"]) or sha256(path) != expected["sha256"]:
            raise RuntimeError(f"local artifact changed before upload: {path}")
        client.upload_file(str(path), bucket, f"{prefix}/{name}")


def download_artifacts(client, bucket: str, prefix: str, root: Path, artifacts: dict[str, dict[str, object]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in sorted(artifacts.items()):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.stat().st_size != int(expected["bytes"]) or sha256(path) != expected["sha256"]:
            path.unlink(missing_ok=True)
            client.download_file(bucket, f"{prefix}/{name}", str(path))
        if path.stat().st_size != int(expected["bytes"]) or sha256(path) != expected["sha256"]:
            raise RuntimeError(f"downloaded artifact identity mismatch: s3://{bucket}/{prefix}/{name}")


def checkpoint_identity(
    source_uri: str, source_sha256: str, source_bytes: int, row_start: int,
    row_end: int, language: str, source_index: int, chunk_index: int,
) -> tuple[dict[str, object], str]:
    identity: dict[str, object] = {
        "uri": source_uri, "sha256": source_sha256, "bytes": source_bytes,
        "row_start": row_start, "row_end": row_end, "target_language": language,
        "source_index": source_index, "chunk_index": chunk_index,
    }
    checkpoint = hashlib.sha256(canonical_json(identity)).hexdigest()
    return identity, checkpoint


def task_prefix(stage_prefix: str, identity: dict[str, object], checkpoint: str) -> str:
    return (
        f"{stage_prefix}/language={identity['target_language']}/"
        f"source={identity['sha256']}/chunk={checkpoint}"
    )


def final_prefix(destination_prefix: str, run_id: str, identity: dict[str, object], checkpoint: str) -> str:
    return (
        f"{destination_prefix}/{run_id}/language={identity['target_language']}/"
        f"source={identity['sha256']}/chunk={checkpoint}"
    )


def list_marker_keys(client, bucket: str, prefix: str, suffix: str) -> list[str]:
    paginator = client.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(str(item["Key"]) for item in page.get("Contents", []) if str(item["Key"]).endswith(suffix))
    return sorted(keys)


def marker_task_root(marker_key: str, suffix: str) -> str:
    if not marker_key.endswith(suffix):
        raise ValueError(f"marker does not end with {suffix}: {marker_key}")
    return marker_key[: -len(suffix)].rstrip("/")


def marker_matches(marker: dict[str, object], status: str, identity: dict[str, object]) -> bool:
    return marker.get("status") == status and marker.get("source_identity") == identity
