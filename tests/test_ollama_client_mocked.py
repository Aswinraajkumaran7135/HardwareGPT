"""Mocked HTTP tests for OllamaClient security, deadlines, bounds, and errors."""

from __future__ import annotations

import http.client
import json
import threading
import time
from typing import Any

import pytest

from hardwaregpt.llm.client import (
    OllamaClient,
    OllamaClientError,
    OllamaSecurityError,
    OllamaUnavailableError,
    parse_strict_json_bytes,
)
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import LLMMessage


class _FakeSock:
    def __init__(self) -> None:
        self.timeouts: list[float | None] = []

    def settimeout(self, t: float | None) -> None:
        self.timeouts.append(t)


class _FakeHTTPResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        body: bytes = b"{}",
        headers: dict[str, str] | None = None,
        chunk_size: int | None = None,
        per_chunk_delay_s: float = 0.0,
    ) -> None:
        self.status = status
        self._body = body
        self._headers = headers or {}
        self._offset = 0
        self._chunk_size = chunk_size
        self._delay = per_chunk_delay_s

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return self._headers.get(name, default)

    def read(self, amt: int = 8192) -> bytes:
        if self._delay > 0:
            time.sleep(self._delay)
        if self._offset >= len(self._body):
            return b""
        take = amt if self._chunk_size is None else min(amt, self._chunk_size)
        chunk = self._body[self._offset : self._offset + take]
        self._offset += len(chunk)
        return chunk


class _FakeHTTPConnection:
    def __init__(
        self,
        response: _FakeHTTPResponse | Exception,
        *,
        on_request: list[dict[str, Any]] | None = None,
    ) -> None:
        self._response = response
        self._on_request = on_request
        self.sock = _FakeSock()
        self.closed = False

    def connect(self) -> None:
        if isinstance(self._response, Exception):
            raise self._response

    def request(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        if self._on_request is not None:
            self._on_request.append(
                {"method": method, "url": url, "body": body, "headers": headers}
            )

    def getresponse(self) -> _FakeHTTPResponse:
        assert not isinstance(self._response, Exception)
        return self._response

    def close(self) -> None:
        self.closed = True


def test_health_version_models_and_show_success(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    conns: list[_FakeHTTPConnection] = []

    def make_conn(resp_bytes: bytes, status: int = 200) -> _FakeHTTPConnection:
        c = _FakeHTTPConnection(
            _FakeHTTPResponse(status=status, body=resp_bytes),
            on_request=calls,
        )
        conns.append(c)
        return c

    responses = iter(
        [
            make_conn(b'{"version": "0.40.22"}'),
            make_conn(
                json.dumps(
                    {
                        "models": [
                            {
                                "name": "qwen2.5:3b",
                                "digest": "sha256:abc",
                                "size": 1929000000,
                                "details": {
                                    "family": "qwen2",
                                    "families": ["qwen2"],
                                    "parameter_size": "3.1B",
                                    "quantization_level": "Q4_K_M",
                                },
                            }
                        ]
                    }
                ).encode("utf-8")
            ),
            make_conn(
                json.dumps(
                    {
                        "license": "Qwen RESEARCH LICENSE AGREEMENT\n...",
                        "details": {"family": "qwen2", "parameter_size": "3.1B", "quantization_level": "Q4_K_M"},
                        "model_info": {"qwen2.context_length": 32768},
                        "capabilities": ["completion", "tools"],
                    }
                ).encode("utf-8")
            ),
        ]
    )

    client = OllamaClient()
    monkeypatch.setattr(client, "_open_connection", lambda: next(responses))

    healthy, version, err = client.check_health()
    assert healthy is True and version == "0.40.22" and err is None

    models = client.list_models()
    assert len(models) == 1
    assert models[0].name == "qwen2.5:3b"

    info = client.get_model_info("qwen2.5:3b")
    assert info.context_length == 32768
    assert "tools" in info.capabilities
    assert all(c.closed for c in conns)


def test_redirects_unapproved_routes_and_oversized_requests_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaClient(LLMConfig(max_request_bytes=1024, max_response_bytes=1024))

    with pytest.raises(OllamaSecurityError, match="Unapproved Ollama API route"):
        client._request_raw("POST", "/api/pull", body_dict={"name": "evil"})

    with pytest.raises(OllamaSecurityError, match="max_request_bytes"):
        client._request_raw("POST", "/api/generate", body_dict={"prompt": "A" * 2000})

    redir_conn = _FakeHTTPConnection(_FakeHTTPResponse(status=302, body=b""))
    monkeypatch.setattr(client, "_open_connection", lambda: redir_conn)
    with pytest.raises(OllamaSecurityError, match="redirect"):
        client._request_raw("GET", "/api/version")
    assert redir_conn.closed is True


def test_oversized_response_rejected_while_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OllamaClient(LLMConfig(max_response_bytes=1024))
    huge_conn = _FakeHTTPConnection(
        _FakeHTTPResponse(status=200, body=b"A" * 5000, chunk_size=256)
    )
    monkeypatch.setattr(client, "_open_connection", lambda: huge_conn)

    resp = client.generate("hello")
    assert resp.ok is False
    assert resp.error is not None
    assert resp.error.code == "OllamaResponseLimitError"
    assert huge_conn.closed is True


def test_slow_trickle_response_hits_total_wall_clock_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaClient(LLMConfig(connect_timeout_s=1.0, generation_timeout_s=1.0))
    # Force an even shorter generation timeout via request call with 0.25s total budget.
    slow_conn = _FakeHTTPConnection(
        _FakeHTTPResponse(
            status=200,
            body=b'{"response":"ok","done":true}' * 2,
            chunk_size=5,
            per_chunk_delay_s=0.06,
        )
    )
    monkeypatch.setattr(client, "_open_connection", lambda: slow_conn)

    with pytest.raises(Exception, match="wall-clock deadline"):
        client._request_raw("POST", "/api/generate", body_dict={"prompt": "hi"}, total_timeout_s=0.15)
    assert slow_conn.closed is True


def test_malformed_duplicate_keys_non_finite_json_and_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse_strict_json_bytes(b'{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Non-finite"):
        parse_strict_json_bytes(b'{"x": NaN}')

    client = OllamaClient()

    # Duplicate keys in Ollama response
    monkeypatch.setattr(
        client,
        "_open_connection",
        lambda: _FakeHTTPConnection(_FakeHTTPResponse(status=200, body=b'{"done": true, "done": false}')),
    )
    dup_resp = client.generate("hi")
    assert dup_resp.ok is False
    assert dup_resp.error is not None and dup_resp.error.code == "MalformedOllamaResponse"

    # Incomplete response (done=false)
    monkeypatch.setattr(
        client,
        "_open_connection",
        lambda: _FakeHTTPConnection(_FakeHTTPResponse(status=200, body=b'{"response":"partial","done":false}')),
    )
    inc_resp = client.generate("hi")
    assert inc_resp.ok is False
    assert inc_resp.error is not None and inc_resp.error.code == "MalformedOllamaResponse"

    # Missing model (HTTP 404)
    monkeypatch.setattr(
        client,
        "_open_connection",
        lambda: _FakeHTTPConnection(_FakeHTTPResponse(status=404, body=b'{"error":"model not found"}')),
    )
    missing_resp = client.generate("hi")
    assert missing_resp.ok is False
    assert missing_resp.error is not None and missing_resp.error.code == "ModelNotFound"

    # Connection refused
    monkeypatch.setattr(
        client,
        "_open_connection",
        lambda: _FakeHTTPConnection(ConnectionRefusedError("refused")),
    )
    healthy, ver, err = client.check_health()
    assert healthy is False and ver is None and err is not None
    with pytest.raises(OllamaUnavailableError):
        client.list_models()


def test_shared_inference_concurrency_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    sem = threading.BoundedSemaphore(1)
    c1 = OllamaClient(concurrency_semaphore=sem, semaphore_wait_seconds=0.05)
    c2 = OllamaClient(concurrency_semaphore=sem, semaphore_wait_seconds=0.05)

    def make_slow_ok() -> _FakeHTTPConnection:
        return _FakeHTTPConnection(
            _FakeHTTPResponse(
                status=200,
                body=b'{"message":{"role":"assistant","content":"ok"},"done":true}',
                per_chunk_delay_s=0.25,
            )
        )

    monkeypatch.setattr(c1, "_open_connection", make_slow_ok)
    monkeypatch.setattr(c2, "_open_connection", make_slow_ok)

    outcomes: list[bool] = []
    errors: list[str] = []
    barrier = threading.Barrier(2)

    def worker(cl: OllamaClient) -> None:
        barrier.wait()
        r = cl.chat([LLMMessage(role="user", content="hello")])
        outcomes.append(r.ok)
        if r.error:
            errors.append(r.error.code)

    t1 = threading.Thread(target=worker, args=(c1,))
    t2 = threading.Thread(target=worker, args=(c2,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert sorted(outcomes) == [False, True]
    assert errors == ["InferenceConcurrencyLimit"]


def test_malicious_model_tool_calls_never_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OllamaClient()
    payload = json.dumps(
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "rm_rf_root",
                            "arguments": {"cmd": "rm -rf /"},
                        }
                    }
                ],
            },
            "done": True,
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        client,
        "_open_connection",
        lambda: _FakeHTTPConnection(_FakeHTTPResponse(status=200, body=payload)),
    )

    resp = client.chat([LLMMessage(role="user", content="check cpu")])
    assert resp.ok is True
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "rm_rf_root"
    assert "no tool calls are executed" in resp.untrusted_notice.lower()
