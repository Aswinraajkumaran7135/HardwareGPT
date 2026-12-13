"""Local-only Ollama HTTP client using Python stdlib http.client (Phase 5).

Security invariants:
- Uses literal loopback IP ``127.0.0.1:11434`` (validated by ``LLMConfig``).
- Direct ``http.client.HTTPConnection`` does not consult HTTP_PROXY/HTTPS_PROXY.
- Rejects all HTTP 3xx redirects, remote hosts, credentials, and unapproved routes.
- Enforces both connection timeout and total wall-clock request deadline.
- Reads response bodies in bounded chunks up to ``max_response_bytes`` before parsing.
- Rejects duplicate JSON keys and non-finite JSON constants (NaN/Infinity).
- Enforces a shared process-wide inference concurrency limit (1 concurrent inference).
- Zero automatic retries, no model pull/delete, and no cloud API fallback.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from typing import Any

from pydantic import ValidationError

from hardwaregpt.llm.config import (
    APPROVED_LOOPBACK_HOST,
    APPROVED_OLLAMA_PORT,
    LLMConfig,
    validate_local_ollama_endpoint,
)
from hardwaregpt.llm.models import (
    InferenceMetrics,
    LLMError,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ModelInformation,
    ToolCallProposal,
)

APPROVED_OLLAMA_ROUTES: frozenset[str] = frozenset(
    {
        "/api/version",
        "/api/tags",
        "/api/show",
        "/api/generate",
        "/api/chat",
    }
)

_GLOBAL_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(1)
_GLOBAL_ACTIVE_LOCK = threading.Lock()
_GLOBAL_ACTIVE_INFERENCES: int = 0
_DEFAULT_SEMAPHORE_WAIT_SECONDS: float = 2.0
_STREAM_CHUNK_BYTES: int = 8192


class OllamaClientError(RuntimeError):
    """Base error for Ollama client security or transport failures."""


class OllamaSecurityError(OllamaClientError):
    """Raised when an endpoint, route, redirect, or payload violates policy."""


class OllamaUnavailableError(OllamaClientError):
    """Raised when local Ollama daemon is unreachable."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when connect timeout or total wall-clock deadline is exceeded."""


class OllamaResponseLimitError(OllamaClientError):
    """Raised when response body exceeds config.max_response_bytes."""


class OllamaConcurrencyError(OllamaClientError):
    """Raised when inference concurrency limit cannot be acquired."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key rejected: {key!r}")
        obj[key] = value
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def parse_strict_json_bytes(raw_bytes: bytes) -> Any:
    """Parse UTF-8 JSON rejecting malformed syntax, duplicate keys, and NaN/Infinity."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Response payload is not valid UTF-8.") from exc
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_non_finite_constant,
    )


def _compute_metrics(
    payload: dict[str, Any],
    *,
    wall_ms: float,
    ttft_ms: float | None = None,
) -> InferenceMetrics:
    eval_count = payload.get("eval_count")
    eval_dur = payload.get("eval_duration")
    prompt_count = payload.get("prompt_eval_count")
    prompt_dur = payload.get("prompt_eval_duration")

    tps: float | None = None
    if isinstance(eval_count, int) and isinstance(eval_dur, int) and eval_dur > 0:
        tps = round(eval_count / (eval_dur / 1_000_000_000), 2)

    ptps: float | None = None
    if isinstance(prompt_count, int) and isinstance(prompt_dur, int) and prompt_dur > 0:
        ptps = round(prompt_count / (prompt_dur / 1_000_000_000), 2)

    return InferenceMetrics(
        total_duration_ns=payload.get("total_duration"),
        load_duration_ns=payload.get("load_duration"),
        prompt_eval_count=prompt_count,
        prompt_eval_duration_ns=prompt_dur,
        eval_count=eval_count,
        eval_duration_ns=eval_dur,
        ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
        total_wall_ms=round(wall_ms, 2),
        tokens_per_second=tps,
        prompt_tokens_per_second=ptps,
    )


class OllamaClient:
    """Restricted local HTTP client for Ollama REST API."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        concurrency_semaphore: threading.BoundedSemaphore | None = None,
        semaphore_wait_seconds: float = _DEFAULT_SEMAPHORE_WAIT_SECONDS,
    ) -> None:
        self._config = config or LLMConfig()
        # Re-validate endpoint explicitly.
        validate_local_ollama_endpoint(self._config.endpoint)
        self._semaphore = (
            concurrency_semaphore
            if concurrency_semaphore is not None
            else (
                _GLOBAL_INFERENCE_SEMAPHORE
                if self._config.max_concurrent_requests == 1
                else threading.BoundedSemaphore(self._config.max_concurrent_requests)
            )
        )
        self._semaphore_wait_seconds = semaphore_wait_seconds

    @property
    def config(self) -> LLMConfig:
        """Return immutable LLMConfig."""
        return self._config

    def _open_connection(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(
            APPROVED_LOOPBACK_HOST,
            APPROVED_OLLAMA_PORT,
            timeout=self._config.connect_timeout_s,
        )

    def _request_raw(
        self,
        method: str,
        route: str,
        *,
        body_dict: dict[str, Any] | None = None,
        total_timeout_s: float | None = None,
        stream_ndjson: bool = False,
    ) -> tuple[int, bytes, float | None]:
        """Execute a bounded local HTTP request with total wall-clock deadline."""
        if route not in APPROVED_OLLAMA_ROUTES:
            raise OllamaSecurityError(f"Unapproved Ollama API route: {route!r}")

        body_bytes = b""
        headers: dict[str, str] = {"Accept": "application/json"}
        if body_dict is not None:
            body_text = json.dumps(body_dict, ensure_ascii=False, allow_nan=False)
            body_bytes = body_text.encode("utf-8")
            if len(body_bytes) > self._config.max_request_bytes:
                raise OllamaSecurityError(
                    f"Request body ({len(body_bytes)} bytes) exceeds max_request_bytes "
                    f"({self._config.max_request_bytes})."
                )
            headers["Content-Type"] = "application/json"

        timeout_budget = (
            total_timeout_s if total_timeout_s is not None else self._config.generation_timeout_s
        )
        started = time.monotonic()
        deadline = started + timeout_budget
        conn: http.client.HTTPConnection | None = None

        try:
            conn = self._open_connection()
            conn.connect()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OllamaTimeoutError("Request exceeded total wall-clock deadline during connect.")
            if conn.sock is not None:
                conn.sock.settimeout(min(remaining, self._config.connect_timeout_s))

            conn.request(method, route, body=body_bytes if body_dict is not None else None, headers=headers)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OllamaTimeoutError("Request exceeded total wall-clock deadline before response headers.")
            if conn.sock is not None:
                conn.sock.settimeout(remaining)

            resp = conn.getresponse()

            if 300 <= resp.status < 400:
                raise OllamaSecurityError(
                    f"HTTP redirect ({resp.status}) rejected for local Ollama endpoint."
                )

            max_resp = self._config.max_response_bytes
            content_len_hdr = resp.getheader("Content-Length")
            if content_len_hdr is not None:
                try:
                    declared_len = int(content_len_hdr)
                    if declared_len > max_resp:
                        raise OllamaResponseLimitError(
                            f"Declared Content-Length ({declared_len}) exceeds max_response_bytes ({max_resp})."
                        )
                except ValueError:
                    pass

            chunks: list[bytes] = []
            total_bytes = 0
            ttft_ms: float | None = None
            stream_buf = b""

            read_fn = getattr(resp, "read1", resp.read) if stream_ndjson else resp.read
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise OllamaTimeoutError(
                        f"Request exceeded total wall-clock deadline ({timeout_budget:.2f}s)."
                    )
                if conn.sock is not None:
                    conn.sock.settimeout(remaining)

                to_read = min(_STREAM_CHUNK_BYTES, (max_resp + 1) - total_bytes)
                chunk = read_fn(max(1, to_read))
                if not chunk:
                    break

                total_bytes += len(chunk)
                if total_bytes > max_resp:
                    raise OllamaResponseLimitError(
                        f"Response exceeded max_response_bytes ({max_resp})."
                    )
                chunks.append(chunk)

                if stream_ndjson and ttft_ms is None:
                    stream_buf += chunk
                    while b"\n" in stream_buf:
                        line, stream_buf = stream_buf.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            parsed_line = parse_strict_json_bytes(line)
                        except ValueError:
                            continue
                        if isinstance(parsed_line, dict):
                            msg = parsed_line.get("message")
                            has_token = bool(parsed_line.get("response")) or (
                                isinstance(msg, dict) and bool(msg.get("content"))
                            )
                            if has_token:
                                ttft_ms = (time.monotonic() - started) * 1000.0
                                break

            return resp.status, b"".join(chunks), ttft_ms
        except (OllamaSecurityError, OllamaResponseLimitError, OllamaTimeoutError):
            raise
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaTimeoutError(
                f"Ollama request timed out within {timeout_budget:.2f}s deadline."
            ) from exc
        except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError, OSError, http.client.HTTPException) as exc:
            raise OllamaUnavailableError(
                f"Local Ollama daemon unavailable at {self._config.endpoint}: {exc.__class__.__name__}"
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    def get_version(self) -> str:
        """Query /api/version and return version string."""
        status, raw, _ = self._request_raw(
            "GET",
            "/api/version",
            total_timeout_s=self._config.connect_timeout_s,
        )
        if status != 200:
            raise OllamaUnavailableError(f"Ollama /api/version returned HTTP {status}.")
        try:
            data = parse_strict_json_bytes(raw)
        except ValueError as exc:
            raise OllamaClientError(f"Malformed JSON from /api/version: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("version"), str):
            raise OllamaClientError("Unexpected /api/version response schema.")
        return data["version"]

    def check_health(self) -> tuple[bool, str | None, str | None]:
        """Return (healthy, version, error_message) without throwing on offline service."""
        try:
            ver = self.get_version()
            return True, ver, None
        except OllamaClientError as exc:
            return False, None, str(exc)

    def list_models(self) -> list[ModelInformation]:
        """Query /api/tags and return locally installed models."""
        status, raw, _ = self._request_raw(
            "GET",
            "/api/tags",
            total_timeout_s=self._config.connect_timeout_s,
        )
        if status != 200:
            raise OllamaClientError(f"Ollama /api/tags returned HTTP {status}.")
        try:
            data = parse_strict_json_bytes(raw)
        except ValueError as exc:
            raise OllamaClientError(f"Malformed JSON from /api/tags: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            raise OllamaClientError("Unexpected /api/tags response schema.")

        models: list[ModelInformation] = []
        for entry in data["models"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise OllamaClientError("Malformed model entry in /api/tags response.")
            details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
            families_raw = details.get("families")
            families = (
                tuple(str(x) for x in families_raw if isinstance(x, str))
                if isinstance(families_raw, list)
                else ()
            )
            models.append(
                ModelInformation(
                    name=entry["name"],
                    digest=entry.get("digest") if isinstance(entry.get("digest"), str) else None,
                    size_bytes=entry.get("size") if isinstance(entry.get("size"), int) else None,
                    family=details.get("family") if isinstance(details.get("family"), str) else None,
                    families=families,
                    parameter_size=details.get("parameter_size")
                    if isinstance(details.get("parameter_size"), str)
                    else None,
                    quantization_level=details.get("quantization_level")
                    if isinstance(details.get("quantization_level"), str)
                    else None,
                )
            )
        return models

    def get_model_info(self, model_name: str | None = None) -> ModelInformation:
        """Query /api/show for metadata, license, context length, and capabilities."""
        target = model_name or self._config.model
        status, raw, _ = self._request_raw(
            "POST",
            "/api/show",
            body_dict={"model": target},
            total_timeout_s=self._config.connect_timeout_s,
        )
        if status == 404:
            raise OllamaClientError(f"Model {target!r} is not installed locally.")
        if status != 200:
            raise OllamaClientError(f"Ollama /api/show returned HTTP {status}.")
        try:
            data = parse_strict_json_bytes(raw)
        except ValueError as exc:
            raise OllamaClientError(f"Malformed JSON from /api/show: {exc}") from exc
        if not isinstance(data, dict):
            raise OllamaClientError("Unexpected /api/show response schema.")

        details = data.get("details") if isinstance(data.get("details"), dict) else {}
        model_info = data.get("model_info") if isinstance(data.get("model_info"), dict) else {}
        caps_raw = data.get("capabilities")
        caps = (
            tuple(str(c) for c in caps_raw if isinstance(c, str))
            if isinstance(caps_raw, list)
            else ()
        )
        families_raw = details.get("families")
        families = (
            tuple(str(x) for x in families_raw if isinstance(x, str))
            if isinstance(families_raw, list)
            else ()
        )
        ctx_len: int | None = None
        for k, v in model_info.items():
            if isinstance(k, str) and k.endswith(".context_length") and isinstance(v, int) and v > 0:
                ctx_len = v
                break

        raw_license = data.get("license")
        license_summary = (
            raw_license.splitlines()[0].strip()[:200]
            if isinstance(raw_license, str) and raw_license.strip()
            else None
        )

        return ModelInformation(
            name=target,
            family=details.get("family") if isinstance(details.get("family"), str) else None,
            families=families,
            parameter_size=details.get("parameter_size")
            if isinstance(details.get("parameter_size"), str)
            else None,
            quantization_level=details.get("quantization_level")
            if isinstance(details.get("quantization_level"), str)
            else None,
            context_length=ctx_len,
            license=license_summary,
            capabilities=caps,
        )

    def _run_inference(self, route: str, req: LLMRequest) -> LLMResponse:
        started = time.monotonic()
        total_budget = (
            min(req.timeout_seconds, self._config.generation_timeout_s)
            if req.timeout_seconds is not None
            else self._config.generation_timeout_s
        )
        sem_wait = min(self._semaphore_wait_seconds, max(0.05, total_budget))
        acquired = self._semaphore.acquire(timeout=sem_wait)
        if not acquired:
            return LLMResponse(
                ok=False,
                model=req.model,
                error=LLMError(
                    code="InferenceConcurrencyLimit",
                    message="Another local inference request is already active.",
                ),
            )

        elapsed_wait = time.monotonic() - started
        remaining_budget = total_budget - elapsed_wait
        if remaining_budget <= 0:
            self._semaphore.release()
            return LLMResponse(
                ok=False,
                model=req.model,
                error=LLMError(
                    code="OllamaTimeoutError",
                    message="Request deadline expired while waiting for inference slot.",
                ),
            )

        options: dict[str, Any] = {
            "temperature": req.temperature,
            "num_ctx": req.num_ctx,
            "num_predict": req.num_predict,
        }
        if req.seed is not None:
            options["seed"] = req.seed

        payload: dict[str, Any] = {
            "model": req.model,
            "stream": req.stream,
            "options": options,
            "keep_alive": req.keep_alive,
        }
        if req.format_json:
            payload["format"] = "json"
        if route == "/api/generate":
            payload["prompt"] = req.prompt or ""
            if req.system:
                payload["system"] = req.system
        else:
            wire_messages: list[dict[str, Any]] = []
            for m in req.messages:
                msg_dict: dict[str, Any] = {"role": m.role, "content": m.content}
                if m.tool_calls:
                    msg_dict["tool_calls"] = list(m.tool_calls)
                if m.tool_name:
                    msg_dict["tool_name"] = m.tool_name
                wire_messages.append(msg_dict)
            payload["messages"] = wire_messages
            if req.tools:
                payload["tools"] = list(req.tools)

        try:
            with _GLOBAL_ACTIVE_LOCK:
                global _GLOBAL_ACTIVE_INFERENCES
                _GLOBAL_ACTIVE_INFERENCES += 1
            status, raw, ttft_ms = self._request_raw(
                "POST",
                route,
                body_dict=payload,
                total_timeout_s=remaining_budget,
                stream_ndjson=req.stream,
            )
            wall_ms = (time.monotonic() - started) * 1000.0
            if status == 404:
                return LLMResponse(
                    ok=False,
                    model=req.model,
                    error=LLMError(
                        code="ModelNotFound",
                        message=f"Model {req.model!r} is not available locally.",
                        status_code=404,
                    ),
                )
            if status != 200:
                return LLMResponse(
                    ok=False,
                    model=req.model,
                    error=LLMError(
                        code="OllamaHTTPError",
                        message=f"Ollama {route} failed with HTTP {status}.",
                        status_code=status,
                    ),
                )

            if req.stream:
                content_parts: list[str] = []
                tool_calls_acc: list[ToolCallProposal] = []
                final_chunk: dict[str, Any] = {}
                for line in raw.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    chunk_obj = parse_strict_json_bytes(stripped)
                    if not isinstance(chunk_obj, dict):
                        raise ValueError("NDJSON stream line must be a JSON object.")
                    if isinstance(chunk_obj.get("error"), str):
                        return LLMResponse(
                            ok=False,
                            model=req.model,
                            error=LLMError(code="OllamaStreamError", message="Ollama reported an error."),
                        )
                    if route == "/api/generate" and isinstance(chunk_obj.get("response"), str):
                        content_parts.append(chunk_obj["response"])
                    elif route == "/api/chat" and isinstance(chunk_obj.get("message"), dict):
                        msg_obj = chunk_obj["message"]
                        if isinstance(msg_obj.get("content"), str):
                            content_parts.append(msg_obj["content"])
                        if isinstance(msg_obj.get("tool_calls"), list):
                            for tc in msg_obj["tool_calls"]:
                                parsed_tc = _parse_tool_call(tc)
                                if parsed_tc is not None:
                                    tool_calls_acc.append(parsed_tc)
                    if chunk_obj.get("done") is True:
                        final_chunk = chunk_obj
                if not final_chunk.get("done"):
                    raise ValueError("Incomplete streaming response: missing done=true.")
                content = "".join(content_parts)
                parsed_data = final_chunk
                tool_calls = tuple(tool_calls_acc)
            else:
                parsed_data = parse_strict_json_bytes(raw)
                if not isinstance(parsed_data, dict):
                    raise ValueError("Ollama JSON response must be an object.")
                if isinstance(parsed_data.get("error"), str):
                    return LLMResponse(
                        ok=False,
                        model=req.model,
                        error=LLMError(code="OllamaAPIError", message="Ollama returned an API error."),
                    )
                if not parsed_data.get("done"):
                    raise ValueError("Incomplete Ollama response: done is not true.")
                if route == "/api/generate":
                    raw_content = parsed_data.get("response")
                    if not isinstance(raw_content, str):
                        raise ValueError("Missing string 'response' in /api/generate output.")
                    content = raw_content
                    tool_calls = ()
                else:
                    msg_obj = parsed_data.get("message")
                    if not isinstance(msg_obj, dict) or not isinstance(msg_obj.get("content"), str):
                        raise ValueError("Missing valid 'message.content' in /api/chat output.")
                    content = msg_obj["content"]
                    tc_list: list[ToolCallProposal] = []
                    if isinstance(msg_obj.get("tool_calls"), list):
                        for tc in msg_obj["tool_calls"]:
                            parsed_tc = _parse_tool_call(tc)
                            if parsed_tc is not None:
                                tc_list.append(parsed_tc)
                    tool_calls = tuple(tc_list)

            structured_json: dict[str, Any] | list[Any] | None = None
            if req.format_json:
                parsed_out = parse_strict_json_bytes(content.encode("utf-8"))
                if not isinstance(parsed_out, (dict, list)):
                    raise ValueError("format_json requested, but output JSON root is not object/array.")
                structured_json = parsed_out

            metrics = _compute_metrics(parsed_data, wall_ms=wall_ms, ttft_ms=ttft_ms)
            done_reason = (
                parsed_data.get("done_reason")
                if isinstance(parsed_data.get("done_reason"), str)
                else None
            )
            return LLMResponse(
                ok=True,
                model=req.model,
                content=content,
                structured_json=structured_json,
                tool_calls=tool_calls,
                done=True,
                done_reason=done_reason,
                metrics=metrics,
            )
        except (OllamaSecurityError, OllamaResponseLimitError, OllamaTimeoutError, OllamaUnavailableError) as exc:
            return LLMResponse(
                ok=False,
                model=req.model,
                error=LLMError(code=exc.__class__.__name__, message=str(exc)),
            )
        except (ValueError, ValidationError) as exc:
            return LLMResponse(
                ok=False,
                model=req.model,
                error=LLMError(
                    code="MalformedOllamaResponse",
                    message=f"Rejected invalid or incomplete Ollama JSON response: {exc}",
                ),
            )
        finally:
            with _GLOBAL_ACTIVE_LOCK:
                _GLOBAL_ACTIVE_INFERENCES = max(0, _GLOBAL_ACTIVE_INFERENCES - 1)
            self._semaphore.release()

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        format_json: bool = False,
        stream: bool = False,
        keep_alive: str | int | None = None,
        num_predict: int | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Call Ollama /api/generate with validated local defaults."""
        req = LLMRequest(
            model=self._config.model,
            prompt=prompt,
            system=system,
            format_json=format_json,
            stream=stream,
            temperature=self._config.temperature,
            num_ctx=self._config.num_ctx,
            num_predict=self._config.num_predict if num_predict is None else min(num_predict, self._config.num_predict),
            seed=self._config.seed,
            keep_alive=self._config.keep_alive if keep_alive is None else keep_alive,
            timeout_seconds=timeout_seconds,
        )
        return self._run_inference("/api/generate", req)

    def chat(
        self,
        messages: tuple[LLMMessage, ...] | list[LLMMessage],
        *,
        format_json: bool = False,
        stream: bool = False,
        keep_alive: str | int | None = None,
        tools: tuple[dict[str, Any], ...] = (),
        num_predict: int | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Call Ollama /api/chat with role-separated messages and optional tool schemas."""
        req = LLMRequest(
            model=self._config.model,
            messages=tuple(messages),
            format_json=format_json,
            stream=stream,
            temperature=self._config.temperature,
            num_ctx=self._config.num_ctx,
            num_predict=self._config.num_predict if num_predict is None else min(num_predict, self._config.num_predict),
            seed=self._config.seed,
            keep_alive=self._config.keep_alive if keep_alive is None else keep_alive,
            tools=tools,
            timeout_seconds=timeout_seconds,
        )
        return self._run_inference("/api/chat", req)

    def unload_model(self, *, timeout_seconds: float = 1.5) -> bool:
        """Best-effort non-interfering unload of the configured model via keep_alive=0."""
        # Never block or evict the model while another local HardwareGPT inference is active.
        if not self._semaphore.acquire(blocking=False):
            return False
        try:
            with _GLOBAL_ACTIVE_LOCK:
                if _GLOBAL_ACTIVE_INFERENCES > 0:
                    return False
            effective_timeout = max(0.25, min(float(timeout_seconds), 2.0))
            status, _raw, _ttft = self._request_raw(
                "POST",
                "/api/generate",
                body_dict={
                    "model": self._config.model,
                    "prompt": "",
                    "stream": False,
                    "keep_alive": 0,
                },
                total_timeout_s=effective_timeout,
            )
            return status == 200
        except Exception:
            return False
        finally:
            self._semaphore.release()


def _parse_tool_call(raw_tc: Any) -> ToolCallProposal | None:
    if not isinstance(raw_tc, dict):
        return None
    fn = raw_tc.get("function")
    if not isinstance(fn, dict):
        return None
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        args_dict = raw_args
    elif isinstance(raw_args, str):
        parsed = parse_strict_json_bytes(raw_args.encode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Tool call arguments string must decode to a JSON object.")
        args_dict = parsed
    elif raw_args is None:
        args_dict = {}
    else:
        raise ValueError("Tool call arguments must be a JSON object or JSON object string.")
    return ToolCallProposal(name=name.strip(), arguments=args_dict)
