#!/usr/bin/env python3
"""Deterministic unit checks for the decoupled stage/commit protocol."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

from botocore.exceptions import ClientError

from cosmopedia_decoupled_common import (
    PREPARED_MARKER, TRANSLATED_MARKER, artifact_manifest, checkpoint_identity,
    download_artifacts, get_json, marker_task_root, put_json, task_prefix, upload_artifacts,
)


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def get_object(self, Bucket: str, Key: str):
        try:
            value = self.objects[(Bucket, Key)]
        except KeyError as error:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject") from error
        return {"Body": io.BytesIO(value)}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_: object):
        if (Bucket, Key) in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.objects[(Bucket, Key)] = Body

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])


def main() -> None:
    identity, checkpoint = checkpoint_identity(
        "s3://source/train.parquet", "a" * 64, 1234, 0, 25000, "hin_Deva", 0, 0,
    )
    repeated_identity, repeated_checkpoint = checkpoint_identity(
        "s3://source/train.parquet", "a" * 64, 1234, 0, 25000, "hin_Deva", 0, 0,
    )
    assert identity == repeated_identity and checkpoint == repeated_checkpoint
    _, next_checkpoint = checkpoint_identity(
        "s3://source/train.parquet", "a" * 64, 1234, 25000, 50000, "hin_Deva", 0, 1,
    )
    assert next_checkpoint != checkpoint
    root = task_prefix("stage/run", identity, checkpoint)
    assert marker_task_root(f"{root}/{PREPARED_MARKER}", PREPARED_MARKER) == root
    assert marker_task_root(f"{root}/{TRANSLATED_MARKER}", TRANSLATED_MARKER) == root

    fake = FakeS3()
    payload = {"status": "prepared", "source_identity": identity}
    put_json(fake, "bucket", "marker.json", payload)
    put_json(fake, "bucket", "marker.json", payload)
    assert get_json(fake, "bucket", "marker.json") == payload
    try:
        put_json(fake, "bucket", "marker.json", {"status": "conflict"})
    except RuntimeError:
        pass
    else:
        raise AssertionError("conflicting marker was overwritten")

    with tempfile.TemporaryDirectory(prefix="decoupled-protocol-") as temporary:
        source, target = Path(temporary) / "source", Path(temporary) / "target"
        source.mkdir(); (source / "artifact.bin").write_bytes(b"immutable-stage-artifact")
        artifacts = artifact_manifest(source, ("artifact.bin",))
        upload_artifacts(fake, "bucket", "task/prepared/files", source, artifacts)
        download_artifacts(fake, "bucket", "task/prepared/files", target, artifacts)
        assert (target / "artifact.bin").read_bytes() == b"immutable-stage-artifact"
    print(json.dumps({"status": "passed", "checkpoint": checkpoint}))


if __name__ == "__main__":
    main()
