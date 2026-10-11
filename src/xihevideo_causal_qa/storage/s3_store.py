"""S3-compatible immutable objects using real boto3 conditional requests."""

from __future__ import annotations

import base64
import hashlib
import os
from urllib.parse import urlsplit

from xihevideo_causal_qa.storage.filesystem_store import (
    DEFAULT_MAX_OBJECT_BYTES, _CHUNK_BYTES, _check_limit, _check_payload, _key_parts,
)


class S3ObjectStore:
    """Explicit settings override S3_ENDPOINT_URL/S3_BUCKET and AWS credentials.

    With credentials omitted boto3 uses its standard AWS credential chain. A
    server must implement If-None-Match; unsupported conditions fail visibly.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        bucket: str | None = None,
        *,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        session_token: str | None = None,
        region_name: str | None = None,
        max_object_bytes: int = DEFAULT_MAX_OBJECT_BYTES,
    ) -> None:
        import boto3
        from botocore.config import Config

        _check_limit(max_object_bytes)
        self.bucket = bucket if bucket is not None else os.environ.get("S3_BUCKET")
        if not isinstance(self.bucket, str) or not self.bucket.strip() or "/" in self.bucket:
            raise ValueError("S3 bucket must be configured")
        endpoint = endpoint if endpoint is not None else os.environ.get("S3_ENDPOINT_URL")
        if endpoint is not None:
            parsed = urlsplit(endpoint)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError("S3 endpoint must be an HTTP(S) URL without credentials")
        if (access_key_id is None) != (secret_access_key is None):
            raise ValueError("S3 access key and secret must be provided together")
        self.max_object_bytes = max_object_bytes
        self._client = boto3.client(
            "s3", endpoint_url=endpoint,
            aws_access_key_id=access_key_id, aws_secret_access_key=secret_access_key,
            aws_session_token=session_token,
            region_name=region_name or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1",
            config=Config(connect_timeout=5, read_timeout=30, retries={"mode": "standard", "total_max_attempts": 3}, s3={"addressing_style": "path"}),
        )

    @staticmethod
    def _missing(exc: Exception) -> bool:
        return exc.response.get("Error", {}).get("Code") in {"NoSuchKey", "NotFound", "404"}

    def check_available(self) -> None:
        self._client.head_bucket(Bucket=self.bucket)

    def put(self, storage_key: str, payload: bytes) -> None:
        from botocore.exceptions import ClientError

        _key_parts(storage_key)
        _check_payload(payload, self.max_object_bytes)
        digest = hashlib.sha256(payload)
        checksum = base64.b64encode(digest.digest()).decode("ascii")
        for attempt in range(3):
            try:
                result = self._client.put_object(
                    Bucket=self.bucket, Key=storage_key, Body=payload,
                    Metadata={"sha256": digest.hexdigest()}, ChecksumSHA256=checksum,
                    IfNoneMatch="*",
                )
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                if code in {"PreconditionFailed", "412"}:
                    try:
                        existing = self.read(storage_key)
                    except FileNotFoundError:
                        if attempt < 2:
                            continue
                        raise
                    if existing != payload:
                        raise FileExistsError("immutable S3 object already exists with different bytes") from exc
                    return
                if code == "ConditionalRequestConflict" and attempt < 2:
                    continue
                raise
            returned = result.get("ChecksumSHA256")
            if returned is not None and returned != checksum:
                raise ValueError("S3 upload checksum integrity failure")
            return

    def read(self, storage_key: str) -> bytes:
        from botocore.exceptions import ClientError

        _key_parts(storage_key)
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=storage_key, ChecksumMode="ENABLED")
        except ClientError as exc:
            if self._missing(exc):
                raise FileNotFoundError(storage_key) from exc
            raise
        body = response["Body"]
        try:
            size = response.get("ContentLength")
            if not isinstance(size, int) or size < 0 or size > self.max_object_bytes:
                raise ValueError("S3 object size is missing or exceeds configured limit")
            chunks = []
            total = 0
            while True:
                chunk = body.read(min(_CHUNK_BYTES, size - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > size:
                    raise ValueError("S3 object size integrity failure")
                chunks.append(chunk)
            payload = b"".join(chunks)
            if total != size:
                raise ValueError("S3 object size integrity failure")
            digest = hashlib.sha256(payload)
            metadata_digest = response.get("Metadata", {}).get("sha256")
            checksum = response.get("ChecksumSHA256")
            if not metadata_digest and not checksum:
                raise ValueError("S3 object has no SHA256 integrity checksum")
            if metadata_digest and metadata_digest != digest.hexdigest():
                raise ValueError("S3 metadata checksum integrity failure")
            if checksum and checksum != base64.b64encode(digest.digest()).decode("ascii"):
                raise ValueError("S3 response checksum integrity failure")
            return payload
        finally:
            body.close()

    def delete(self, storage_key: str) -> None:
        from botocore.exceptions import ClientError

        _key_parts(storage_key)
        try:
            self._client.delete_object(Bucket=self.bucket, Key=storage_key)
        except ClientError as exc:
            if not self._missing(exc):
                raise


__all__ = ["S3ObjectStore"]
