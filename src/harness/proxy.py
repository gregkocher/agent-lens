"""Lightweight reverse proxy for capturing API requests and responses.

Sits between the Claude Agent SDK and the real API to capture:
- System prompt (Claude Code's built-in + user's appended)
- Tool definitions (JSON schemas for Read, Write, Bash, etc.)
- Context management events (applied_edits from response)
- Per-request token usage with cache breakdown
- Compaction events (when message count drops, captures summarized messages)
- Sampling parameters (model, temperature, max_tokens)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

logger = logging.getLogger(__name__)


def _hash(obj: object) -> str:
    """Stable SHA-256 hash of a JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


# Claude Code embeds a volatile per-request token (cch=<hex>) in its system prompt;
# hashing the raw prompt would make every request look like a brand-new agent context.
_VOLATILE_SYSTEM_TOKEN = re.compile(r"cch=[0-9a-fA-F]+")


def _ctx_hash(obj: object) -> str | None:
    """_hash with volatile per-request tokens normalized out; None stays None."""
    if obj is None:
        return None
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    raw = _VOLATILE_SYSTEM_TOKEN.sub("cch=", raw)
    return f"sha256:{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def _parse_sse_response(body: bytes) -> dict:
    """Parse SSE events from a streaming response to extract metadata.

    Extracts from message_start: usage, model
    Extracts from message_delta: context_management, final usage
    """
    result: dict = {}
    text = body.decode("utf-8", errors="replace")

    for block in text.split("\n\n"):
        lines = block.strip().split("\n")
        event_type = None
        data_str = None
        for line in lines:
            if line.startswith("event: "):
                event_type = line[7:].strip()
            elif line.startswith("data: "):
                data_str = line[6:]

        if not data_str:
            continue

        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if event_type == "message_start":
            msg = data.get("message", {})
            usage = msg.get("usage")
            if usage:
                result["usage_start"] = usage
            if msg.get("model"):
                result["response_model"] = msg["model"]

        elif event_type == "message_delta":
            usage = data.get("usage")
            if usage:
                result["usage_delta"] = usage
            ctx = data.get("context_management")
            if ctx:
                result["context_management"] = ctx
            delta = data.get("delta") or {}
            if delta.get("stop_reason"):
                result["finish_reason"] = delta["stop_reason"]

    return result


def _parse_openai_responses_sse(body: bytes) -> dict:
    """Parse SSE events from an OpenAI Responses API streaming response.

    Extracts model + usage from the terminal ``response.completed`` (and
    ``response.incomplete``) events, whose ``response`` object carries the
    final ``usage`` block.
    """
    result: dict = {}
    text = body.decode("utf-8", errors="replace")

    for block in text.split("\n\n"):
        data_str = None
        for line in block.strip().split("\n"):
            if line.startswith("data: "):
                data_str = line[6:]
        if not data_str or data_str == "[DONE]":
            continue
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        etype = data.get("type", "")
        if etype in ("response.completed", "response.incomplete"):
            resp = data.get("response", {})
            if resp.get("model"):
                result["response_model"] = resp["model"]
            usage = resp.get("usage")
            if usage:
                result["openai_usage"] = usage
            reason = (resp.get("incomplete_details") or {}).get("reason")
            finish = reason or resp.get("status")
            if finish:
                result["finish_reason"] = finish

    return result


# Client-executed tool types; anything else in a request's tool list runs on the
# provider's side (web_search, code_interpreter, file_search, ...).
_CLIENT_TOOL_TYPES = {"function", "namespace", "custom", None}


def _server_tool_types(tools: object, api_format: str | None) -> set[str]:
    if not isinstance(tools, list):
        return set()
    found: set[str] = set()
    for t in tools:
        if not isinstance(t, dict):
            continue
        ttype = t.get("type")
        if api_format == "openai_responses":
            if ttype not in _CLIENT_TOOL_TYPES:
                found.add(str(ttype))
        elif ttype and ttype != "custom":  # Anthropic server tools are typed (web_search_2025...)
            found.add(str(ttype))
    return found


def _detect_api_format(path: str) -> str | None:
    """Classify an API request path. Returns the format key or None."""
    if "/messages" in path:
        return "anthropic"
    if "/responses" in path:
        return "openai_responses"
    return None


def apply_sampling(request_data: dict, sampling: dict) -> None:
    """Set temperature/top_p and fill a missing reasoning effort / summary (Responses API body)."""
    for k in ("temperature", "top_p"):
        if sampling.get(k) is not None:
            request_data[k] = sampling[k]
    for key, field in (("reasoning_effort", "effort"), ("reasoning_summary", "summary")):
        value = sampling.get(key)
        if not value:
            continue
        r = request_data.get("reasoning")
        r = dict(r) if isinstance(r, dict) else {}
        if not r.get(field):
            r[field] = value
            request_data["reasoning"] = r


_RETRY_STATUSES = {429, 503}
_MAX_UPSTREAM_RETRIES = 30


def _retry_wait(body: bytes, headers, attempt: int) -> float:
    """Seconds to wait before retrying a throttled request: the provider's hint if any
    (OpenRouter's metadata.retry_after_seconds or a Retry-After header), else exponential
    backoff; capped at 60 s, with jitter so concurrent runs don't retry in lockstep."""
    hint = None
    try:
        meta = (json.loads(body or b"{}").get("error") or {}).get("metadata") or {}
        hint = meta.get("retry_after_seconds")
    except Exception:
        pass
    if hint is None:
        try:
            hint = float(headers.get("Retry-After"))
        except (TypeError, ValueError):
            hint = None
    base = max(float(hint or 0), min(60.0, 2.0 ** attempt))
    return min(60.0, base) * random.uniform(1.0, 1.5)



_IMAGE_NOTE = "[image omitted: this model does not accept image input]"


def _strip_images(obj) -> int:
    """Replace every {"type": "input_image" | "image_url" | "image", ...} item in a request with a text note, in place.
    Returns how many were replaced."""
    n = 0
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, dict) and v.get("type") in ("input_image", "image_url", "image"):
                obj[i] = {"type": "input_text", "text": _IMAGE_NOTE}; n += 1
            else:
                n += _strip_images(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            n += _strip_images(v)
    return n

class CaptureProxy:
    """Reverse proxy that logs API request/response metadata to JSONL.

    Supports both the Anthropic Messages API (Claude Code engine) and the
    OpenAI Responses API (Codex engine), detected per-request by path.
    """

    def __init__(self, raw_dump_count: int = 0, inject: dict | None = None, intercept=None,
                 sampling: dict | None = None) -> None:
        # Optional async ``intercept(request_data, request_index) -> bytes | None``: may edit
        # the request in place (forwarded as edited) or answer it itself by returning a
        # full SSE response body, in which case upstream is not called (branch rollouts).
        self._intercept = intercept
        # Top-level fields set on every API request body (e.g. OpenRouter's
        # ``provider`` routing object, so a run is pinned to one provider).
        self._inject = dict(inject or {})
        # Responses-API sampling applied to every request (harness.model_limits.
        # resolve_sampling): temperature/top_p set outright, reasoning effort filled in
        # when the client didn't ask for one.
        self._sampling = {k: v for k, v in (sampling or {}).items()
                          if k in ("temperature", "top_p", "reasoning_effort", "reasoning_summary")
                          and v is not None}
        # Server-side tool types seen in requests. On OpenRouter a server tool in the
        # tool list makes it drop all prior reasoning items, so this is surfaced.
        self.server_tools_seen: set[str] = set()
        # Throttled upstream responses retried by the proxy (see _RETRY_STATUSES).
        self.upstream_retries = 0
        self._target_url: str = ""
        self._log_path: Path | None = None
        self._site: web.TCPSite | None = None
        self._runner: web.AppRunner | None = None
        self._request_index = 0
        self._raw_dump_count = raw_dump_count  # dump full req/resp for first N requests
        # Per-agent-context tracking (keyed by system_prompt_hash)
        self._main_system_hash: str | None = None
        self._per_agent_prev_count: dict[str | None, int] = {}
        self._seen_system_hashes: set[str | None] = set()
        self._seen_tools_hashes: set[str | None] = set()

    async def start(self, target_url: str, log_path: Path) -> int:
        """Start the proxy server. Returns the assigned port."""
        self._target_url = target_url.rstrip("/")
        self._log_path = log_path
        self._request_index = 0
        self._main_system_hash = None
        self._per_agent_prev_count = {}
        self._seen_system_hashes = set()
        self._seen_tools_hashes = set()

        # Large ceiling: thrashing agents send the full growing conversation each
        # turn, which blows past aiohttp's 1 MB default and 413s the turn (silently
        # truncating long "unconstrained" runs). 64 MB comfortably covers deep runs.
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_route("*", "/{path:.*}", self._handle)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()

        # Get the actual assigned port
        assert self._site._server is not None
        port = self._site._server.sockets[0].getsockname()[1]
        logger.info("Capture proxy started on port %d -> %s", port, self._target_url)
        return port

    async def stop(self) -> None:
        """Stop the proxy server."""
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
            self._site = None
            logger.info("Capture proxy stopped")

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        """Forward request to target, log Messages API calls."""
        t0 = time.perf_counter()
        target = f"{self._target_url}/{request.match_info['path']}"
        body = await request.read()

        # Detect capturable API requests (Anthropic Messages or OpenAI Responses)
        api_format = (
            _detect_api_format(request.path) if request.method == "POST" else None
        )
        is_api = api_format is not None

        # Parse request body (but don't log yet — wait for response)
        request_data: dict | None = None
        # Capture this request's index NOW: the counter may be incremented by a
        # concurrent request while we await the response stream below, and the
        # request_NNN/response_NNN pairing must use this request's own index.
        request_index: int | None = None
        if is_api and body:
            try:
                request_data = json.loads(body)
                self._request_index += 1
                request_index = self._request_index
                # Reasoning capture for OpenRouter models: Codex hard-codes
                # wire_api=responses and sends `reasoning: null` for custom-provider
                # models it has no profile for (kimi/qwen/gemini via OpenRouter), so
                # their chain-of-thought is dropped. OpenRouter's /responses endpoint
                # DOES return a reasoning item when the request asks for one. Inject the
                # effort here (opt-in via AGENTLENS_INJECT_REASONING=minimal|low|medium|
                # high) when the model didn't already request reasoning.
                if self._inject:
                    request_data.update(self._inject)
                    body = json.dumps(request_data).encode()
                # Text-only models (e.g. amazon/ergo-1.0 on OpenRouter) 404 on any image input, which kills the
                # run when the agent uses Codex's view_image tool. With AGENTLENS_STRIP_IMAGES=1, replace each image
                # item with a short text note so the agent sees a normal tool result and can carry on.
                if os.environ.get("AGENTLENS_STRIP_IMAGES") == "1" and _strip_images(request_data):
                    body = json.dumps(request_data).encode()
                if self._sampling and api_format == "openai_responses":
                    apply_sampling(request_data, self._sampling)
                    body = json.dumps(request_data).encode()
                server = _server_tool_types(request_data.get("tools"), api_format)
                if server - self.server_tools_seen:
                    logger.warning(
                        "Request carries server-side tool(s) %s: on OpenRouter these make "
                        "prior reasoning get dropped from the request", sorted(server))
                self.server_tools_seen |= server
                if self._intercept is not None:
                    try:
                        answered = await self._intercept(request_data, request_index)
                    except Exception as exc:
                        # Never fall through to forwarding the request unedited (for a
                        # branch rollout that would skip the edited step and leak the
                        # resume marker): fail it, and the client retries the same request.
                        logger.exception("request intercept failed; returning 502")
                        return web.json_response(
                            {"error": {"message": f"intercept failed: {exc!r}"[:500], "code": 502}}, status=502)
                    body = json.dumps(request_data).encode()
                    if answered is not None:
                        return await self._answer_locally(
                            request, request_data, body, answered, api_format, request_index, t0)
                effort = os.environ.get("AGENTLENS_INJECT_REASONING")
                if (
                    effort
                    and api_format == "openai_responses"
                    and not request_data.get("reasoning")
                ):
                    request_data["reasoning"] = {"effort": effort}
                    body = json.dumps(request_data).encode()
            except Exception:
                logger.exception("Failed to parse API request body")

        # Forward headers (drop host, it'll be set by aiohttp)
        headers = {
            k: v for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length", "transfer-encoding")
        }

        # Raw dump for first N requests
        should_dump_raw = (
            request_index is not None
            and self._raw_dump_count > 0
            and request_index <= self._raw_dump_count
            and self._log_path
        )

        # aiohttp's default ClientTimeout is total=300 s, which cut every model call that streams for over 5 min
        # (long generations on slower providers) and killed the run. No total cap; only a long read-idle cap.
        async with ClientSession(timeout=ClientTimeout(total=None, sock_connect=60, sock_read=900)) as session:
            # Transient upstream throttling (e.g. OpenRouter's "temporarily rate-limited
            # upstream" 429 from a provider's shared pool) is retried HERE, invisibly to
            # the agent: the engine's own few retries would otherwise give up and truncate
            # the run. Only the final response is passed through and recorded.
            retries = 0
            while True:
                resp = await session.request(request.method, target, headers=headers, data=body)
                if resp.status not in _RETRY_STATUSES or retries >= _MAX_UPSTREAM_RETRIES:
                    break
                wait = _retry_wait(await resp.read(), resp.headers, retries)
                resp.release()
                retries += 1
                logger.warning("upstream %s on request %s; retry %d in %.1fs",
                               resp.status, request_index, retries, wait)
                await asyncio.sleep(wait)
            self.upstream_retries += retries
            async with resp:
                # Build response, preserving status and safe headers
                response = web.StreamResponse(status=resp.status)
                for k, v in resp.headers.items():
                    if k.lower() not in (
                        "content-length", "transfer-encoding", "content-encoding",
                    ):
                        response.headers[k] = v
                await response.prepare(request)

                # Stream response body; collect for capturable API requests.
                # Codex frequently closes the SSE connection the instant it has the
                # data it needs — before we finish writing/closing the stream — which
                # surfaces as ClientConnectionResetError ("Cannot write to closing
                # transport"). That is harmless: keep draining upstream so the captured
                # response stays complete, but stop writing back once the client is gone.
                response_chunks: list[bytes] = []
                client_gone = False
                async for chunk in resp.content.iter_any():
                    if is_api:
                        response_chunks.append(chunk)
                    if not client_gone:
                        try:
                            await response.write(chunk)
                        except (ConnectionResetError, ConnectionError) as exc:
                            client_gone = True
                            logger.debug("client closed early, dropping write-back: %s", exc)

                if not client_gone:
                    try:
                        await response.write_eof()
                    except (ConnectionResetError, ConnectionError) as exc:
                        logger.debug("client closed before write_eof: %s", exc)

                # Log combined request + response metadata
                if request_data is not None:
                    try:
                        resp_body = b"".join(response_chunks)
                        if api_format == "openai_responses":
                            response_meta = _parse_openai_responses_sse(resp_body)
                        else:
                            response_meta = _parse_sse_response(resp_body)
                        self._log_exchange(
                            request_data, response_meta, api_format, request_index,
                            status_code=resp.status,
                            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                            upstream_retries=retries,
                        )
                    except Exception:
                        logger.exception("Failed to log API exchange")

                # Save raw dump
                if should_dump_raw and self._log_path:
                    raw_dir = self._log_path.parent / "raw_dumps"
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    idx = request_index
                    # Request
                    req_path = raw_dir / f"request_{idx:03d}.json"
                    with open(req_path, "wb") as f:
                        f.write(body)
                    # Request headers (strip auth)
                    safe_headers = {
                        k: v for k, v in headers.items()
                        if k.lower() not in ("x-api-key", "authorization")
                    }
                    hdr_path = raw_dir / f"request_{idx:03d}_headers.json"
                    with open(hdr_path, "w") as f:
                        json.dump(
                            {"method": request.method, "path": request.path,
                             "target": target, "headers": safe_headers},
                            f, indent=2,
                        )
                    # Response
                    resp_dump = b"".join(response_chunks)
                    resp_path = raw_dir / f"response_{idx:03d}.txt"
                    with open(resp_path, "wb") as f:
                        f.write(resp_dump)
                    # Response headers
                    resp_hdr_path = raw_dir / f"response_{idx:03d}_headers.json"
                    with open(resp_hdr_path, "w") as f:
                        json.dump(
                            {"status": resp.status,
                             "headers": dict(resp.headers)},
                            f, indent=2,
                        )
                    logger.info("Raw dump saved: request/response %d", idx)

                return response

    async def _answer_locally(self, request: web.Request, request_data: dict, body: bytes,
                              answer: bytes, api_format: str | None, request_index: int,
                              t0: float) -> web.Response:
        """Return an intercept-provided response, captured exactly like a forwarded one."""
        meta = (_parse_openai_responses_sse(answer) if api_format == "openai_responses"
                else _parse_sse_response(answer))
        self._log_exchange(request_data, meta, api_format, request_index, status_code=200,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 1))
        if self._log_path and self._raw_dump_count and request_index <= self._raw_dump_count:
            raw_dir = self._log_path.parent / "raw_dumps"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"request_{request_index:03d}.json").write_bytes(body)
            (raw_dir / f"request_{request_index:03d}_headers.json").write_text(json.dumps(
                {"method": request.method, "path": request.path, "target": "local:intercept"}, indent=2))
            (raw_dir / f"response_{request_index:03d}.txt").write_bytes(answer)
            (raw_dir / f"response_{request_index:03d}_headers.json").write_text(json.dumps(
                {"status": 200, "headers": {"content-type": "text/event-stream"}}, indent=2))
        return web.Response(body=answer, content_type="text/event-stream")

    def _log_exchange(
        self,
        request_data: dict,
        response_meta: dict,
        api_format: str | None = None,
        request_index: int | None = None,
        status_code: int | None = None,
        latency_ms: float | None = None,
        upstream_retries: int = 0,
    ) -> None:
        """Log combined request + response metadata to JSONL.

        Normalizes both the Anthropic Messages API and the OpenAI Responses API
        onto a common entry schema (system_prompt, tools, messages, usage).
        """
        if not self._log_path:
            return
        if request_index is None:
            request_index = self._request_index

        if api_format == "openai_responses":
            # OpenAI Responses API field names differ from Anthropic's.
            system = request_data.get("instructions")
            tools = request_data.get("tools")
            messages = request_data.get("input", [])
        else:
            system = request_data.get("system")
            tools = request_data.get("tools")
            messages = request_data.get("messages", [])
        if not isinstance(messages, list):
            messages = []
        message_count = len(messages)

        # ctx-hash: volatile per-request tokens (cch=...) are normalized out, so agent
        # classification, compaction tracking, and dedup aren't broken by token churn.
        system_hash = _ctx_hash(system)
        tools_hash = _hash(tools) if tools else None

        # Classify agent context
        if system is None and (not tools or len(tools) == 0):
            agent_context = "sdk_internal"
        elif self._main_system_hash is None:
            # First request with a system prompt establishes the main agent
            self._main_system_hash = system_hash
            agent_context = "main"
        elif system_hash == self._main_system_hash:
            agent_context = "main"
        else:
            agent_context = "subagent"

        # Per-context compaction detection
        context_key = system_hash
        prev_count = self._per_agent_prev_count.get(context_key, 0)
        is_compaction = (
            message_count < prev_count
            and prev_count > 0
            and agent_context != "sdk_internal"
        )
        self._per_agent_prev_count[context_key] = message_count

        # Build log entry
        entry: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_index": request_index,
            "agent_context": agent_context,
            "api_format": api_format or "anthropic",
            "status_code": status_code,
            "latency_ms": latency_ms,
            "finish_reason": response_meta.get("finish_reason"),
            "model": request_data.get("model"),
            "sampling_params": {
                k: request_data.get(k)
                for k in (
                    "temperature", "max_tokens", "max_output_tokens", "top_p", "top_k"
                )
                if request_data.get(k) is not None
            },
            "message_count": message_count,
        }
        if upstream_retries:
            entry["upstream_retries"] = upstream_retries

        # System prompt: full on first appearance, hash-only on repeat
        if system_hash not in self._seen_system_hashes:
            entry["system_prompt"] = system
            entry["system_prompt_hash"] = system_hash
            self._seen_system_hashes.add(system_hash)
        else:
            entry["system_prompt_hash"] = system_hash

        # Tools: full on first appearance, hash-only on repeat
        if tools_hash not in self._seen_tools_hashes:
            entry["tools"] = tools
            entry["tools_hash"] = tools_hash
            self._seen_tools_hashes.add(tools_hash)
        else:
            entry["tools_hash"] = tools_hash

        # Compaction: capture the summarized messages
        entry["is_compaction"] = is_compaction
        if is_compaction:
            entry["compacted_messages"] = messages
            logger.info(
                "Compaction detected (context=%s): message count %d -> %d",
                agent_context, prev_count, message_count,
            )

        # Response metadata
        if response_meta.get("context_management"):
            entry["context_management"] = response_meta["context_management"]
            applied = response_meta["context_management"].get("applied_edits", [])
            if applied:
                logger.info(
                    "Context management: %d applied edits", len(applied),
                )

        # Per-request token usage from response
        openai_usage = response_meta.get("openai_usage")
        if openai_usage:
            entry["usage"] = {
                "input_tokens": openai_usage.get("input_tokens"),
                "output_tokens": openai_usage.get("output_tokens"),
                "cache_read_input_tokens": (
                    (openai_usage.get("input_tokens_details") or {}).get("cached_tokens")
                ),
                "reasoning_output_tokens": (
                    (openai_usage.get("output_tokens_details") or {}).get("reasoning_tokens")
                ),
            }
        else:
            usage_start = response_meta.get("usage_start", {})
            usage_delta = response_meta.get("usage_delta", {})
            if usage_start or usage_delta:
                entry["usage"] = {
                    "input_tokens": usage_start.get("input_tokens"),
                    "output_tokens": usage_delta.get("output_tokens"),
                    "cache_creation_input_tokens": usage_start.get("cache_creation_input_tokens"),
                    "cache_read_input_tokens": usage_start.get("cache_read_input_tokens"),
                    "cache_creation": usage_start.get("cache_creation"),
                    "service_tier": usage_start.get("service_tier"),
                }

        # Append to JSONL
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")


def get_target_url(provider: str, base_url: str | None) -> str:
    """Resolve the real API URL for a given provider."""
    if base_url:
        return base_url
    if provider == "openrouter":
        return "https://openrouter.ai/api"
    # Default to Anthropic API for all other providers.
    # For bedrock/vertex, Claude Code may or may not route through
    # ANTHROPIC_BASE_URL — if it doesn't, the proxy will simply
    # receive no requests and api_captures.jsonl will be empty.
    return "https://api.anthropic.com"
