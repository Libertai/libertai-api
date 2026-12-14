import asyncio
import json
import time
import uuid
from http import HTTPStatus
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Body, Cookie, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from src import tee
from src.aleph import aleph_service
from src.api_keys import KeysManager
from src.auth import extract_api_key
from src.config import config
from src.constants import (
    FREE_GATE_MAX_WAIT,
    FREE_GATE_POLL_INTERVAL,
    FREE_REJECT_LOG_INTERVAL,
)
from src.errors import invalid_key_response, model_overloaded_response
from src.health import server_health_monitor
from src.image_stripping import IMAGE_STRIP_PATHS, strip_images
from src.load_tracker import (
    LEASE_REFRESH_INTERVAL,
    get_model_loads,
)
from src.load_tracker import (
    acquire as load_acquire,
)
from src.load_tracker import (
    release as load_release,
)
from src.logger import setup_logger
from src.metrics import (
    gate_rejections_total,
    gate_wait_seconds,
    requests_total,
    set_request_model,
    upstream_failures_total,
    upstream_request_duration_seconds,
)
from src.ssl_trust import SSL_CONTEXT
from src.thinking import disable_thinking, request_thinking
from src.x402 import (
    FacilitatorUnavailable,
    accepted_matches,
    decode_payment_header,
    outlives_settlement,
    reserve_payment,
    x402_manager,
)

router = APIRouter(tags=["Proxy"])

# vLLM refuses an over-long prompt at admission with a 400; the surrounding wording
# changes between versions, so match on the phrase that has stayed constant.
_CONTEXT_LENGTH_MARKER = "maximum context length"


def _is_context_length_error(body: bytes) -> bool:
    """True when a 400 body says the prompt exceeds the server's context window."""
    return _CONTEXT_LENGTH_MARKER in body.decode("utf-8", "replace").lower()


def _pool_load(model: str, loads: dict[str, int]) -> int:
    """Aggregate inflight requests across the model's configured servers."""
    return sum(loads.get(s, 0) for s in set(config.MODELS.get(model, [])))


# Module-level aliases so tests can patch the sleeper/clock for the gate below
# without patching the stdlib modules globally (httpx/anyio internals included).
_sleep = asyncio.sleep
_monotonic = time.monotonic

# Throttle state for _log_rejection: per resolved model, last log time +
# rejections suppressed since. Keyed on the configured model name (not the
# client-supplied spelling) so a burst on one model cannot hide another model's
# warnings or grow an unbounded entry per casing variant.
_reject_log_state: dict[str, dict[str, float | int]] = {}


def _log_rejection(model: str, model_name: str, pool_load: int) -> None:
    """Warning-log a hard-load rejection at most once per interval, per model.

    Shedding is expected behavior under load, so a burst would otherwise produce
    one warning line per request; suppressed rejections are counted into the
    next line, with the state bounded by the configured model set via the
    resolved model key.
    """
    state = _reject_log_state.setdefault(model, {"last": 0.0, "suppressed": 0})
    now = _monotonic()
    if now - state["last"] < FREE_REJECT_LOG_INTERVAL:
        state["suppressed"] += 1
        return
    suppressed = state["suppressed"]
    state["suppressed"] = 0
    state["last"] = now
    more = f" (+{suppressed} more since last log)" if suppressed else ""
    logger.warning(
        f"Free-tier request to '{model_name}' rejected at hard load "
        f"(pool load={pool_load} >= {config.FREE_HARD_LOAD}){more}"
    )


def _reject_overloaded(model: str, model_name: str, pool_load: int) -> JSONResponse:
    gate_rejections_total.labels(model).inc()
    _log_rejection(model, model_name, pool_load)
    return model_overloaded_response(model_name)


def _request_tier(api_key: str | None) -> Literal["x402", "unknown", "free", "paid"]:
    """Classify a request for metrics and the gate: x402, unknown, free, or paid.

    Mirrors the gate's membership rules: keys inside the valid set with an
    explicit (case-insensitive) "free" tier are gated; everything else fails
    open. "unknown" keeps sync skew observable in metrics instead of hiding it
    among paid requests.
    """
    if api_key is None:
        return "x402"
    if not keys_manager.key_exists(api_key):
        return "unknown"
    if str(keys_manager.tier(api_key) or "").lower() == "free":
        return "free"
    return "paid"


async def _free_tier_gate(
    model: str,
    model_name: str,
    tier: Literal["x402", "unknown", "free", "paid"],
    loads: dict[str, int],
) -> tuple[dict[str, int], JSONResponse | None]:
    """Admission control for free-tier keys.

    Returns the (possibly refreshed) loads snapshot plus an optional hard-load
    rejection response. Paid tiers bypass the gate entirely; unknown keys
    (sync skew, missing tier entry) fail open rather than over-shed. Free keys
    below the soft threshold proceed immediately; between soft and hard they
    wait (bounded) for the pool to drain; at the hard threshold they are
    rejected with the OpenAI-shaped 503 openai-node actually displays.

    The cap is advisory, not strict: the request's own inflight lease is only
    acquired in the forwarding loop below, so N concurrent free arrivals just
    under the hard threshold all pass at once, and replicas gate independently.
    Bounded overshoot is expected for a tunable heuristic.
    """
    # Only the free tier is gated; everything else (x402, unknown, paid) fails
    # open. The tier is computed once in proxy_request and passed in so that the
    # gate decision and the requests_total/gate_rejections_total counters always
    # agree, even when a keys sync lands during the soft-load wait.
    if tier != "free":
        return loads, None

    pool_load = _pool_load(model, loads)
    if pool_load >= config.FREE_HARD_LOAD:
        return loads, _reject_overloaded(model, model_name, pool_load)

    deadline = _monotonic() + FREE_GATE_MAX_WAIT
    wait_started: float | None = None
    while pool_load >= config.FREE_SOFT_LOAD and _monotonic() < deadline:
        if wait_started is None:
            wait_started = _monotonic()
            logger.info(f"Free-tier request to '{model_name}' waiting for pool drain under soft load")
        await _sleep(FREE_GATE_POLL_INTERVAL)
        # Re-fetch only this model's servers: waiters poll every 0.5s, so the
        # per-model pipeline keeps the Redis traffic proportional to the pool
        # being waited on.
        loads = await get_model_loads(model)
        pool_load = _pool_load(model, loads)
        if pool_load >= config.FREE_HARD_LOAD:
            _observe_gate_wait(wait_started, model)
            return loads, _reject_overloaded(model, model_name, pool_load)
    _observe_gate_wait(wait_started, model)
    return loads, None


def _observe_gate_wait(wait_started: float | None, model: str) -> None:
    """Record how long a request waited in the soft-load gate."""
    if wait_started is not None:
        gate_wait_seconds.labels(model).observe(_monotonic() - wait_started)


keys_manager = KeysManager()


timeout = httpx.Timeout(
    connect=3.0,  # Connection timeout (fast failover)
    read=600.0,  # Read timeout (10 minutes for long inference)
    write=10.0,  # Write timeout (text prompts only)
    pool=3.0,  # Pool connection timeout (fail fast under saturation instead of queuing)
)
limits = httpx.Limits(
    max_connections=500,  # Max total concurrent connections
    max_keepalive_connections=100,  # Max idle connections to keep alive
    # Backends are behind a forward proxy: a new connection costs a CONNECT bounded by the read
    # timeout above, not connect. Idle tunnels are reused rather than re-established every 5s.
    keepalive_expiry=120.0,
)
client = httpx.AsyncClient(timeout=timeout, limits=limits, verify=SSL_CONTEXT)


async def close_http_client() -> None:
    await client.aclose()


logger = setup_logger(__name__)


class ProxyRequest(BaseModel):
    model: str

    class Config:
        extra = "allow"  # Allow extra fields


# Documented operations for the main endpoints, so the OpenAPI schema shows their request bodies and
# the x402 402. They behave exactly like the catch-all below, which serves every other path.
X402_RESPONSES: dict[int | str, dict] = {
    402: {
        "description": (
            "Payment required (x402 v2), when no API key is sent. The payment requirements are in the "
            "base64 `PAYMENT-REQUIRED` header and the body; retry with a `PAYMENT-SIGNATURE` header. "
            "The price depends on `model` and the request, so the body must name a model."
        ),
        "headers": {"PAYMENT-REQUIRED": {"description": "Base64 JSON PaymentRequired", "schema": {"type": "string"}}},
    },
}
DOCUMENTED_ENDPOINTS: dict[str, tuple[str, dict]] = {
    "v1/chat/completions": (
        "Chat completion",
        {"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 256},
    ),
    "v1/embeddings": ("Embeddings", {"model": "bge-m3", "input": "The quick brown fox"}),
    "v1/images/generations": (
        "Image generation",
        {"model": "z-image-turbo", "prompt": "A lighthouse at sunset", "n": 1, "size": "1024x1024"},
    ),
    "v1/audio/speech": ("Text to speech", {"model": "kokoro-82m", "input": "Hello from LibertAI!"}),
}


def _documented_endpoint(path: str, summary: str, example: dict):
    body = Body(openapi_examples={"default": {"summary": summary, "value": example}})

    async def endpoint(
        request: Request,
        proxy_request_data: Annotated[ProxyRequest, body],
        preferred_instances: str = Cookie(default="{}"),
    ):
        return await proxy_request(path, request, proxy_request_data, preferred_instances)

    return endpoint


for _path, (_summary, _example) in DOCUMENTED_ENDPOINTS.items():
    router.add_api_route(
        f"/{_path}",
        _documented_endpoint(_path, _summary, _example),
        methods=["POST"],
        summary=_summary,
        operation_id=_path.replace("/", "_"),
        responses=X402_RESPONSES,
    )


@router.post("/{full_path:path}", summary="Other OpenAI-compatible endpoints", responses=X402_RESPONSES)
async def proxy_request(
    full_path: str,
    request: Request,
    proxy_request_data: ProxyRequest,
    preferred_instances: str = Cookie(default="{}"),  # JSON-encoded map
):
    # Get model from request
    model_name = proxy_request_data.model

    logger.debug(f"Received proxy request to {full_path} for model {model_name}")

    try:
        preferred_instances_map = json.loads(preferred_instances)
    except json.JSONDecodeError:
        preferred_instances_map = {}

    model = model_name.lower()
    # Resolve model redirections (e.g. deprecated model names)
    model = aleph_service.resolve(model)
    if model != model_name.lower():
        logger.debug(f"Redirected model '{model_name}' -> '{model}'")

    # Handle thinking model variants
    thinking_requested = False
    if model.endswith("-thinking"):
        base_model = model.removesuffix("-thinking")
        # Resolve redirections on the base model too (e.g. old-model-thinking -> new-model)
        resolved_base = aleph_service.resolve(base_model)
        if aleph_service.is_reasoning_model(resolved_base):
            thinking_requested = True
            model = resolved_base
            logger.debug(f"Thinking variant requested for model '{model}'")
        # If base model isn't a reasoning model, let it fall through to 404

    preferred_server: str | None = preferred_instances_map.get(model)
    if model not in config.MODELS or not config.MODELS[model]:
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND,
            detail=f"Model '{model_name}' not found",
        )
    # Model-scoped metrics: the canonical model is known now; the payment tier is
    # filled in once the auth branch resolves it (invalid-key rejections stay
    # "unknown" and x402 challenges are counted as x402).
    set_request_model(request, model, "unknown")

    # Get the original request body & headers
    headers = dict(request.headers)
    body = await request.body()

    # Strip image content for text-only models (avoids upstream errors on non-vision models)
    should_strip_images = full_path in IMAGE_STRIP_PATHS and not aleph_service.is_vision_model(model)

    # Update request body if model changed, needs thinking kwargs, or needs image stripping
    needs_body_update = (model != model_name.lower()) or aleph_service.is_reasoning_model(model) or should_strip_images
    if needs_body_update:
        try:
            body_json = json.loads(body)
            body_json["model"] = model
            # Reasoning models: disable thinking by default, enable only with -thinking suffix
            if aleph_service.is_reasoning_model(model):
                if thinking_requested:
                    body_json = request_thinking(model, body_json)
                else:
                    body_json = disable_thinking(model, body_json)
            # Non-vision models: drop any image parts so the upstream doesn't reject the request
            if should_strip_images:
                body_json, stripped = strip_images(full_path, body_json)
                if stripped:
                    logger.debug(f"Stripped image content for non-vision model '{model}' on {full_path}")
            body = json.dumps(body_json).encode()
            headers["content-length"] = str(len(body))
        except json.JSONDecodeError:
            pass

    # Clean up headers
    headers.pop("host", None)

    # Transparent compression passthrough: only let the upstream compress with what the
    # client accepts. If the client sent no Accept-Encoding, force identity so httpx
    # doesn't inject its own (gzip/br) — otherwise we'd forward a body encoded with
    # something the client never asked for. The response is streamed back raw (still
    # encoded) below, with the upstream Content-Encoding header left intact.
    if "accept-encoding" not in headers:
        headers["accept-encoding"] = "identity"

    # Conditional auth: if no API key at all, use x402 payment flow
    api_key = extract_api_key(request.headers)
    tier: Literal["x402", "unknown", "free", "paid"]
    if api_key:
        # Known-but-blocked key: answer with the reason instead of forwarding
        # to a box that would return a generic 401. Unknown keys still fall
        # through to the box check (avoids api/box sync-skew 401s here).
        # Valid set wins over the invalid map (lists are disjoint by
        # construction; matches auth/check and the box-side check).
        if not keys_manager.key_exists(api_key):
            invalid_info = keys_manager.key_invalid_info(api_key)
            if invalid_info is not None:
                return invalid_key_response(invalid_info)
        # Boxes authenticate on Authorization, so an x-api-key-only client (any
        # Anthropic SDK) needs its key moved onto that header before forwarding.
        headers["authorization"] = f"Bearer {api_key}"
        tier = _request_tier(api_key)
        set_request_model(request, model, tier)
    else:
        tier = "x402"
        set_request_model(request, model, tier)
        try:
            body_json = json.loads(body)
        except json.JSONDecodeError:
            body_json = {}

        priced = await x402_manager.compute_price(model, body_json)
        if priced is None:
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND,
                detail=f"Model '{model_name}' not available for x402 payments",
            )
        price, scheme = priced

        resource_url = f"{config.PUBLIC_BASE_URL}/{full_path}" if config.PUBLIC_BASE_URL else str(request.url)
        description = f"Pay-per-use inference for {model_name}"

        requirements = await x402_manager.build_requirements(scheme, price)
        if requirements is None:
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                detail="x402 payments temporarily unavailable",
            )

        payment_header = request.headers.get("payment-signature")
        if not payment_header:
            return x402_manager.build_402_response(requirements, resource_url, description)

        payment = decode_payment_header(payment_header)
        if payment is None or not accepted_matches(
            payment["accepted"], requirements, facilitators=x402_manager.facilitator_signers
        ):
            return x402_manager.build_402_response(
                requirements, resource_url, description, error="Payment does not match the requirements"
            )
        if not outlives_settlement(payment):
            return x402_manager.build_402_response(
                requirements, resource_url, description, error="Payment authorization expires too soon"
            )

        try:
            invalid_reason = await x402_manager.verify_payment(payment)
        except FacilitatorUnavailable as e:
            logger.error(str(e))
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                detail="x402 payments temporarily unavailable",
            )
        if invalid_reason is not None:
            return x402_manager.build_402_response(requirements, resource_url, description, error=invalid_reason)

        try:
            reserved = await reserve_payment(payment)
        except Exception as e:
            logger.error(f"x402 payment reservation failed: {e}", exc_info=True)
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                detail="x402 payments temporarily unavailable",
            )
        if not reserved:
            return x402_manager.build_402_response(
                requirements, resource_url, description, error="Payment already used"
            )

        # The model server passes these through to its usage report, from which
        # the backend settles the payment at the actual cost.
        headers["authorization"] = f"Bearer {config.X402_API_KEY}"
        headers["x-payment"] = payment_header
        headers["x-payment-requirements"] = json.dumps(payment["accepted"])

    # Build ordered server pool: healthy first, then capable, then remaining
    healthy_servers = server_health_monitor.healthy_model_urls.get(model, [])
    capable_servers = server_health_monitor.capable_model_urls.get(model, [])
    all_servers = config.MODELS.get(model, [])

    if not all_servers:
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND,
            detail=f"No server configured for model {model_name}",
        )

    # Snapshot inflight request counts from Redis once for sorting (per-model:
    # only this model's servers are read, not every model's)
    loads = await get_model_loads(model)

    # Free-tier admission control: wait (bounded) under soft load, reject at hard
    # load. Paid tiers and unknown keys bypass; the possibly-refreshed snapshot
    # keeps the sorting below accurate. The tier is resolved once, before the
    # gate, so the rejection and request counters stay consistent with it.
    loads, gate_response = await _free_tier_gate(model, model_name, tier, loads)
    requests_total.labels(model, tier).inc()
    if gate_response is not None:
        return gate_response

    # Tiered ordering: healthy > capable > unknown. Sort BY LOAD within each tier, not
    # across tiers — otherwise a known-bad server with zero inflight load gets tried
    # first over an actually-healthy server that happens to be busy.
    healthy_set = set(healthy_servers)
    capable_set = set(capable_servers)
    unknown_servers = [s for s in all_servers if s not in healthy_set and s not in capable_set]

    def by_load(urls: list[str]) -> list[str]:
        # Tiered by saturation: inflight // per-server capacity (default 1).
        # Servers still below their capacity tie at 0 and keep models.json order,
        # so the first configured server is the primary until it is genuinely
        # full — not merely busy. Counting raw inflight made one active request
        # on a server that parallels dozens (a B200) look "busier" than an idle
        # slow replica, spilling every overlapping request to the slow box.
        # NB: loads are snapshotted once per request, so simultaneous arrivals in
        # an idle window all pick the primary before their leases register; the
        # lease snapshot self-corrects at typical concurrency. Saturation is
        # refreshed per request just the same.
        return sorted(urls, key=lambda s: loads.get(s, 0) // config.SERVER_CAPACITY.get(s, 1))

    tiered = [*by_load(healthy_servers), *by_load(capable_servers), *by_load(unknown_servers)]

    # Deduplicate preserving tier order
    seen: set[str] = set()
    servers_to_try: list[str] = []
    for s in tiered:
        if s not in seen:
            seen.add(s)
            servers_to_try.append(s)

    # Cookie stickiness (KV cache locality) — promote to front only if currently in the pool
    # and not a known-bad server; otherwise ignore the cookie and let tier ordering pick first.
    if (
        preferred_server
        and preferred_server in servers_to_try
        and (preferred_server in healthy_set or preferred_server in capable_set)
    ):
        servers_to_try.remove(preferred_server)
        servers_to_try.insert(0, preferred_server)

    logger.debug(
        f"Load balancing for {model}: servers_to_try={[f'{s}(load={loads.get(s, 0)})' for s in servers_to_try]}, "
        f"preferred={'yes' if preferred_server and preferred_server in servers_to_try else 'no'}"
    )

    last_error: Exception | None = None
    upstream_start = _monotonic()

    # Try each server with automatic failover
    for attempt, server in enumerate(servers_to_try, 1):
        # `server` stays the identity used for load bookkeeping: a tee:// entry
        # keeps the same name across reboots, while its address does not.
        try:
            base, http = await tee.target(server, client)
        except RuntimeError as e:
            logger.warning(f"Skipping {server} (attempt {attempt}/{len(servers_to_try)}): {e}")
            last_error = e
            upstream_failures_total.labels(model, server, tier).inc()
            continue
        url = f"{base}/{full_path}"

        # Release is best-effort (cancelled cleanup, uncancelled non-streaming
        # disconnects, killed process) — the lease deadline is the real leak guard.
        request_id = uuid.uuid4().hex
        owned = False
        try:
            logger.debug(f"Attempt {attempt}/{len(servers_to_try)}: Forwarding to {url}")
            req = http.build_request("POST", url, content=body, headers=headers, params=request.query_params)
            await load_acquire(server, request_id)
            owned = True
            response = await http.send(req, stream=True)

            # Retry on server errors (5xx) — upstream is broken, try next server
            if response.status_code >= 500:
                await response.aclose()
                logger.warning(
                    f"Server error {response.status_code} from {url} (attempt {attempt}/{len(servers_to_try)})"
                )
                last_error = Exception(f"HTTP {response.status_code} from {server}")
                upstream_failures_total.labels(model, server, tier).inc()
                continue

            # A box only knows the keys libertai-api last pushed to it, and loses them
            # on restart. A 401 for a key valid here is that box lagging, not the client.
            if (
                response.status_code == HTTPStatus.UNAUTHORIZED
                and api_key
                and keys_manager.key_exists(api_key)
                and attempt < len(servers_to_try)
            ):
                await response.aclose()
                logger.warning(
                    f"401 for a valid key from {url} (attempt {attempt}/{len(servers_to_try)}); "
                    f"box keys out of sync, retrying on another server"
                )
                last_error = Exception(f"HTTP 401 from {server}")
                upstream_failures_total.labels(model, server, tier).inc()
                continue

            # Replicas run different --max-model-len, so a prompt one refuses for length
            # can still fit on a larger one. The body is small and the response ends here
            # either way, so read it eagerly to classify.
            bad_request_body: bytes | None = None
            if response.status_code == HTTPStatus.BAD_REQUEST:
                bad_request_body = await response.aread()
                if _is_context_length_error(bad_request_body) and attempt < len(servers_to_try):
                    await response.aclose()
                    logger.warning(
                        f"Context-length rejection from {url} (attempt {attempt}/{len(servers_to_try)}); "
                        f"retrying on another server"
                    )
                    last_error = Exception(f"HTTP 400 context length from {server}")
                    upstream_failures_total.labels(model, server, tier).inc()
                    continue

            # Success! Update the preferred instances map and create the cookie header
            preferred_instances_map[model] = server
            updated_cookie_value = json.dumps(preferred_instances_map)

            # Build the Set-Cookie header string manually
            cookie_header = (
                f"preferred_instances={updated_cookie_value}; Max-Age=600; Path=/; HttpOnly; Secure; SameSite=Lax"
            )

            # Copy original headers and add the Set-Cookie header
            response_headers = dict(response.headers)
            response_headers["set-cookie"] = cookie_header

            is_streaming_response = "text/event-stream" in response.headers.get("content-type", "")

            if is_streaming_response:

                async def generate_chunks(_server=server, _rid=request_id, _url=url, _response=response):
                    last_refresh = time.monotonic()
                    try:
                        # aiter_raw (not aiter_bytes) so we forward the body exactly as the
                        # upstream encoded it, matching the Content-Encoding header we pass on.
                        async for chunk in _response.aiter_raw():
                            now = time.monotonic()
                            # Refresh the lease so streams outlasting LEASE_TTL stay counted.
                            if now - last_refresh >= LEASE_REFRESH_INTERVAL:
                                await load_acquire(_server, _rid)
                                last_refresh = now
                            yield chunk
                    except asyncio.CancelledError:
                        raise  # client disconnect — normal
                    except Exception as e:
                        # Headers already sent; end the stream instead of raising into ASGI.
                        logger.warning(f"Stream from {_url} interrupted: {type(e).__name__}: {e}")
                    finally:
                        await _response.aclose()
                        await load_release(_server, _rid)

                owned = False  # generator's finally now owns the release
                upstream_request_duration_seconds.labels(model, tier).observe(_monotonic() - upstream_start)
                return StreamingResponse(
                    content=generate_chunks(),
                    status_code=response.status_code,
                    headers=response_headers,
                    media_type=response.headers.get("Content-Type", ""),
                )
            elif bad_request_body is not None:
                # aread() already decoded any Content-Encoding, so the headers must not
                # keep claiming the body is still encoded.
                response_headers.pop("content-encoding", None)
                response_headers.pop("content-length", None)
                await response.aclose()
                upstream_request_duration_seconds.labels(model, tier).observe(_monotonic() - upstream_start)
                return Response(
                    content=bad_request_body,
                    status_code=response.status_code,
                    headers=response_headers,
                    media_type=response.headers.get("Content-Type", ""),
                )
            else:
                # Raw bytes, still encoded — kept consistent with the Content-Encoding header.
                response_bytes = b"".join([chunk async for chunk in response.aiter_raw()])
                await response.aclose()
                upstream_request_duration_seconds.labels(model, tier).observe(_monotonic() - upstream_start)
                return Response(
                    content=response_bytes,
                    status_code=response.status_code,
                    headers=response_headers,
                    media_type=response.headers.get("Content-Type", ""),
                )

        except (httpx.ConnectTimeout, httpx.ConnectError, httpx.TimeoutException, httpx.ProxyError) as e:
            # Connection error (incl. upstream HTTP-proxy failures) - try next server.
            # For an enclave this is also what a reboot looks like, so drop what
            # was proved: the new boot serves a new certificate on a new port.
            await tee.invalidate(server)
            logger.warning(
                f"Connection failed to {url} (attempt {attempt}/{len(servers_to_try)}): {type(e).__name__}: {e}"
            )
            last_error = e
            upstream_failures_total.labels(model, server, tier).inc()
            continue

        except Exception as e:
            # Other errors - log and fail immediately. Deliberately not counted
            # in upstream_failures_total: this is a proxy-side abort (e.g. a
            # mid-forward ReadError), not a per-server abandonment in favor of
            # failover — the transport counter records the resulting 500.
            logger.error(f"Error forwarding request to {url}: {type(e).__name__}: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error forwarding request: {type(e).__name__}: {e!s}")

        finally:
            if owned:
                await load_release(server, request_id)

    # All servers failed
    logger.error(
        f"All {len(servers_to_try)} servers failed for model {model_name}. Last error: {type(last_error).__name__}: {last_error}"
    )
    raise HTTPException(
        status_code=HTTPStatus.SERVICE_UNAVAILABLE, detail=f"All servers unavailable for model {model_name}"
    )
