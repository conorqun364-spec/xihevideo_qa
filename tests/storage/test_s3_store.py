from __future__ import annotations

import base64
import hashlib
import importlib
import os
import uuid
from io import BytesIO

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from botocore.stub import Stubber

from xihevideo_causal_qa.storage.object_store import ObjectStorePort


BUCKET = "test-artifacts"
KEY = "runtime/object.json"
PAYLOAD = b'{"observed":true}'
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
CHECKSUM = base64.b64encode(hashlib.sha256(PAYLOAD).digest()).decode("ascii")


@pytest.fixture
def adapter():
    return importlib.import_module("xihevideo_causal_qa.storage.s3_store")


@pytest.fixture
def store(adapter, monkeypatch):
    client = boto3.client("s3", endpoint_url="http://127.0.0.1:9000", aws_access_key_id="test", aws_secret_access_key="test-secret", region_name="us-east-1")
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    instance = adapter.S3ObjectStore(endpoint="http://127.0.0.1:9000", bucket=BUCKET, access_key_id="test", secret_access_key="test-secret")
    with Stubber(client) as stubber:
        yield instance, stubber
        stubber.assert_no_pending_responses()
    client.close()


def put_request():
    return dict(Bucket=BUCKET, Key=KEY, Body=PAYLOAD, IfNoneMatch="*", Metadata={"sha256": DIGEST}, ChecksumSHA256=CHECKSUM)


def response(payload=PAYLOAD, **overrides):
    raw = BytesIO(payload)
    result = dict(Body=StreamingBody(raw, len(payload)), ContentLength=len(payload), Metadata={"sha256": DIGEST}, ChecksumSHA256=CHECKSUM)
    result.update(overrides)
    return result, raw


def test_actual_conditional_put_read_and_delete(store):
    instance, stubber = store
    assert isinstance(instance, ObjectStorePort)
    stubber.add_response("put_object", {"ChecksumSHA256": CHECKSUM}, put_request())
    result, raw = response()
    stubber.add_response("get_object", result, {"Bucket": BUCKET, "Key": KEY, "ChecksumMode": "ENABLED"})
    stubber.add_response("delete_object", {}, {"Bucket": BUCKET, "Key": KEY})
    instance.put(KEY, PAYLOAD)
    assert instance.read(KEY) == PAYLOAD
    assert raw.closed
    instance.delete(KEY)


@pytest.mark.parametrize("existing,collision", [(PAYLOAD, False), (b"other content", True)])
def test_conditional_collision_compares_verified_existing_bytes(store, existing, collision):
    instance, stubber = store
    stubber.add_client_error("put_object", "PreconditionFailed", http_status_code=412, expected_params=put_request())
    digest = hashlib.sha256(existing)
    result, raw = response(existing, Metadata={"sha256": digest.hexdigest()}, ChecksumSHA256=base64.b64encode(digest.digest()).decode("ascii"))
    stubber.add_response("get_object", result, {"Bucket": BUCKET, "Key": KEY, "ChecksumMode": "ENABLED"})
    if collision:
        with pytest.raises(FileExistsError):
            instance.put(KEY, PAYLOAD)
    else:
        instance.put(KEY, PAYLOAD)
    assert raw.closed


def test_conflicting_write_retries_conditionally(store):
    instance, stubber = store
    stubber.add_client_error("put_object", "ConditionalRequestConflict", http_status_code=409, expected_params=put_request())
    stubber.add_response("put_object", {}, put_request())
    instance.put(KEY, PAYLOAD)


def test_conditional_conflict_retry_is_bounded(store):
    instance, stubber = store
    for _ in range(3):
        stubber.add_client_error("put_object", "ConditionalRequestConflict", http_status_code=409, expected_params=put_request())
    with pytest.raises(ClientError):
        instance.put(KEY, PAYLOAD)


@pytest.mark.parametrize("overrides", [
    {"Metadata": {"sha256": "0" * 64}},
    {"ChecksumSHA256": base64.b64encode(bytes(32)).decode("ascii")},
    {"ContentLength": len(PAYLOAD) + 1},
    {"Metadata": {}, "ChecksumSHA256": ""},
])
def test_download_integrity_failure_always_closes_stream(store, overrides):
    instance, stubber = store
    result, raw = response(**overrides)
    stubber.add_response("get_object", result, {"Bucket": BUCKET, "Key": KEY, "ChecksumMode": "ENABLED"})
    with pytest.raises(ValueError, match="integrity|checksum|size"):
        instance.read(KEY)
    assert raw.closed


@pytest.mark.parametrize("code", ["NoSuchKey", "404", "NotFound"])
def test_missing_key_is_not_a_fake_empty_object(store, code):
    instance, stubber = store
    stubber.add_client_error("get_object", code, http_status_code=404, expected_params={"Bucket": BUCKET, "Key": KEY, "ChecksumMode": "ENABLED"})
    with pytest.raises(FileNotFoundError):
        instance.read(KEY)


@pytest.mark.parametrize("code,status", [("AccessDenied", 403), ("NoSuchBucket", 404), ("InternalError", 500)])
@pytest.mark.parametrize("operation", ["read", "delete", "put"])
def test_service_failures_are_not_hidden_as_missing_objects(store, operation, code, status):
    instance, stubber = store
    sdk_method = {"read": "get_object", "delete": "delete_object", "put": "put_object"}[operation]
    expected = put_request() if operation == "put" else {"Bucket": BUCKET, "Key": KEY}
    if operation == "read":
        expected["ChecksumMode"] = "ENABLED"
    stubber.add_client_error(sdk_method, code, http_status_code=status, expected_params=expected)
    with pytest.raises(ClientError) as error:
        if operation == "put":
            instance.put(KEY, PAYLOAD)
        else:
            getattr(instance, operation)(KEY)
    assert error.value.response["Error"]["Code"] == code


def test_constructor_configuration_and_bounded_io(adapter, monkeypatch):
    captured = {}

    def client(service, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(boto3, "client", client)
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://env.invalid")
    monkeypatch.setenv("S3_BUCKET", "env-bucket")
    instance = adapter.S3ObjectStore(endpoint="http://127.0.0.1:9000", bucket=BUCKET, access_key_id="explicit", secret_access_key="secret", session_token="token", max_object_bytes=4)
    assert captured["endpoint_url"] == "http://127.0.0.1:9000"
    assert captured["aws_access_key_id"] == "explicit"
    assert captured["aws_secret_access_key"] == "secret"
    assert captured["aws_session_token"] == "token"
    assert 0 < captured["config"].connect_timeout <= 10
    assert 0 < captured["config"].read_timeout <= 60
    with pytest.raises(ValueError, match="size|limit"):
        instance.put(KEY, PAYLOAD)
    with pytest.raises(TypeError):
        instance.put(KEY, "text")
    for key in ("", "../x", "/absolute", "NUL", "a:stream"):
        with pytest.raises(ValueError):
            instance.read(key)


def test_environment_configuration_uses_aws_credential_chain(adapter, monkeypatch):
    captured = {}
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://127.0.0.1:9000")
    monkeypatch.setenv("S3_BUCKET", BUCKET)

    def client(service, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(boto3, "client", client)
    adapter.S3ObjectStore()
    assert captured["endpoint_url"] == "http://127.0.0.1:9000"
    assert not captured.get("aws_access_key_id")
    assert not captured.get("aws_secret_access_key")


def test_missing_delete_is_idempotent(store):
    instance, stubber = store
    stubber.add_client_error("delete_object", "NoSuchKey", http_status_code=404, expected_params={"Bucket": BUCKET, "Key": KEY})
    instance.delete(KEY)


def test_upload_integrity_error_is_not_success(store):
    instance, stubber = store
    stubber.add_response("put_object", {"ChecksumSHA256": "incorrect"}, put_request())
    with pytest.raises(ValueError, match="checksum"):
        instance.put(KEY, PAYLOAD)


def test_unsupported_condition_never_falls_back_to_unconditional_put(store):
    instance, stubber = store
    stubber.add_client_error("put_object", "NotImplemented", http_status_code=501, expected_params=put_request())
    with pytest.raises(ClientError):
        instance.put(KEY, PAYLOAD)


def test_large_download_is_rejected_and_stream_closed(store):
    instance, stubber = store
    result, raw = response(ContentLength=instance.max_object_bytes + 1)
    stubber.add_response("get_object", result, {"Bucket": BUCKET, "Key": KEY, "ChecksumMode": "ENABLED"})
    with pytest.raises(ValueError, match="size"):
        instance.read(KEY)
    assert raw.closed


def test_stream_failure_closes_http_response(store):
    instance, stubber = store

    class FailingStream(BytesIO):
        def read(self, *args):
            raise OSError("network interrupted")

    raw = FailingStream(PAYLOAD)
    result, unused = response(Body=StreamingBody(raw, len(PAYLOAD)))
    unused.close()
    stubber.add_response("get_object", result, {"Bucket": BUCKET, "Key": KEY, "ChecksumMode": "ENABLED"})
    with pytest.raises(OSError, match="interrupted"):
        instance.read(KEY)
    assert raw.closed


def test_precondition_then_concurrent_delete_retries_conditionally(store):
    instance, stubber = store
    stubber.add_client_error("put_object", "PreconditionFailed", http_status_code=412, expected_params=put_request())
    stubber.add_client_error("get_object", "NoSuchKey", http_status_code=404, expected_params={"Bucket": BUCKET, "Key": KEY, "ChecksumMode": "ENABLED"})
    stubber.add_response("put_object", {}, put_request())
    instance.put(KEY, PAYLOAD)


@pytest.mark.skipif(not os.environ.get("XIHEVIDEO_TEST_S3_BUCKET"), reason="optional real S3 test bucket not configured")
def test_live_s3_roundtrip_collision_and_delete(adapter):
    store = adapter.S3ObjectStore(endpoint=os.environ.get("XIHEVIDEO_TEST_S3_ENDPOINT"), bucket=os.environ["XIHEVIDEO_TEST_S3_BUCKET"])
    key = "adapter-tests/" + uuid.uuid4().hex
    try:
        store.put(key, PAYLOAD)
        store.put(key, PAYLOAD)
        assert store.read(key) == PAYLOAD
        with pytest.raises(FileExistsError):
            store.put(key, b"different")
    finally:
        store.delete(key)
    with pytest.raises(FileNotFoundError):
        store.read(key)
