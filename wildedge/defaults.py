"""Process-wide default client and the module-level tracking API.

One client per process is the common case: `wildedge run` installs one before
user code loads, `wildedge.init()` creates or reuses one, and the module-level
functions below (`wildedge.trace`, `wildedge.span`, ...) delegate to whichever
client is current. Application code never has to thread a client instance
through call sites.
"""

from __future__ import annotations

import os
import threading
from copy import deepcopy
from typing import Any

from wildedge import constants
from wildedge.client import LOG_CONFIG_STRICT_DEPRECATED, SpanContextManager, WildEdge
from wildedge.events.span import SpanKind, SpanStatus
from wildedge.hubs.registry import supported_hubs
from wildedge.integrations.registry import supported_integrations
from wildedge.logging import logger
from wildedge.model import ModelHandle
from wildedge.sdk_config import UNREGISTERED_CONFIG, SDKConfig, register_schema
from wildedge.settings import parse_hub_list, parse_integration_list
from wildedge.tracing import trace_context

_lock = threading.Lock()
_default_client: WildEdge | None = None
_pending_config: SDKConfig | None = UNREGISTERED_CONFIG
_strict_warned_without_client = False


def _install_client(client: WildEdge | None) -> None:
    """Apply a pending schema before publishing a client. Caller holds _lock."""
    global _default_client, _pending_config
    if (
        client is not None
        and _pending_config is not UNREGISTERED_CONFIG
        and client._sdk_config is UNREGISTERED_CONFIG
    ):
        client._sdk_config = _pending_config
    _default_client = client
    _pending_config = UNREGISTERED_CONFIG


def set_default_client(client: WildEdge | None) -> None:
    """Register ``client`` as the process default; ``None`` clears it."""
    with _lock:
        _install_client(client)


def peek_default_client() -> WildEdge | None:
    """Return the process default client without creating one."""
    return _default_client


def get_client() -> WildEdge:
    """
    Return the process default client, creating one from the environment on
    first use.

    The lazily created client reads ``WILDEDGE_DSN`` exactly like a directly
    constructed ``WildEdge`` (without a DSN it is a no-op) and enables only
    the integrations and hubs named in ``WILDEDGE_INTEGRATIONS`` and
    ``WILDEDGE_HUBS``. When those variables are unset nothing is patched:
    auto-instrumentation stays opt-in.
    """
    with _lock:
        client = _default_client
        if client is None:
            client = _client_from_env()
            _install_client(client)
        return client


def _config_client(*, defaults_only: bool = False) -> WildEdge | None:
    """Keep lazy client initialization failures out of the config API."""
    if defaults_only:
        return peek_default_client()
    try:
        return get_client()
    except Exception as exc:
        logger.warning("wildedge: config client unavailable (%s)", type(exc).__name__)
        return None


def set_config_schema(json_schema: dict[str, Any] | str) -> None:
    """Install a bundled schema or warn and retain the last valid schema."""
    global _pending_config
    client = _config_client()
    if client is None:
        # Validate and log outside the client lock. Initialization may have
        # recovered by the time the schema is ready.
        previous = _pending_config
        config = register_schema(json_schema, previous)
        if config is previous:
            return
        with _lock:
            client = _default_client
            if client is None:
                _pending_config = config
                return
    client.set_config_schema(json_schema)


def _pending_defaults() -> dict[str, Any]:
    config = _pending_config
    # A concurrent initialization may have already moved the schema.
    if config is UNREGISTERED_CONFIG:
        client = peek_default_client()
        if client is not None:
            return client.get_config(defaults_only=True)
    return deepcopy(config.defaults) if config is not None else {}


def get_config(
    defaults_only: bool = False, *, strict: bool | None = None
) -> dict[str, Any]:
    """Return validated settings or the default client's bundled defaults.

    Use get_config_with_status() to check whether remote settings were used.
    Set defaults_only=True to skip the request. The strict keyword is
    deprecated and ignored.
    """
    global _strict_warned_without_client
    client = _config_client(defaults_only=defaults_only)
    if client is None:
        if strict is not None and not _strict_warned_without_client:
            _strict_warned_without_client = True
            logger.warning(LOG_CONFIG_STRICT_DEPRECATED)
        return _pending_defaults()
    return client.get_config(defaults_only=defaults_only, strict=strict)


def get_config_with_status(
    defaults_only: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Return (settings, is_remote_config_valid) for one default-client read.

    Failed or skipped fetches return bundled defaults and False.
    """
    client = _config_client(defaults_only=defaults_only)
    if client is None:
        return _pending_defaults(), False
    return client.get_config_with_status(defaults_only=defaults_only)


def _client_from_env() -> WildEdge:
    client = WildEdge()
    raw_integrations = os.environ.get(constants.ENV_INTEGRATIONS)
    raw_hubs = os.environ.get(constants.ENV_HUBS)
    integrations = (
        parse_integration_list(raw_integrations, sorted(supported_integrations()))
        if raw_integrations
        else []
    )
    hubs = parse_hub_list(raw_hubs, sorted(supported_hubs())) if raw_hubs else []

    targets: list[tuple[str | None, list[str] | None]] = []
    if integrations:
        targets = [(integration, hubs or None) for integration in integrations]
    elif hubs:
        targets = [(None, hubs)]
    # A bad environment value must not break the caller that triggered lazy
    # creation, so failures downgrade to a warning here; explicit init() with
    # the same names would raise.
    for integration, target_hubs in targets:
        try:
            client.instrument(integration, hubs=target_hubs)
        except Exception as exc:
            logger.warning(
                "wildedge: instrument(%r) from environment failed: %s",
                integration,
                exc,
            )
    return client


# A trace sets correlation contextvars and emits nothing, so it needs no
# client; the module-level name is the context manager itself.
trace = trace_context


def span(
    *,
    kind: SpanKind,
    name: str,
    status: SpanStatus = "ok",
    model_id: str | None = None,
    input_summary: str | None = None,
    output_summary: str | None = None,
    attributes: dict[str, Any] | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_span_id: str | None = None,
    run_id: str | None = None,
    agent_id: str | None = None,
    step_index: int | None = None,
    conversation_id: str | None = None,
    context: dict[str, Any] | None = None,
) -> SpanContextManager:
    """``WildEdge.span`` on the default client."""
    return get_client().span(
        kind=kind,
        name=name,
        status=status,
        model_id=model_id,
        input_summary=input_summary,
        output_summary=output_summary,
        attributes=attributes,
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        run_id=run_id,
        agent_id=agent_id,
        step_index=step_index,
        conversation_id=conversation_id,
        context=context,
    )


def track_span(
    *,
    kind: SpanKind,
    name: str,
    duration_ms: int,
    status: SpanStatus = "ok",
    model_id: str | None = None,
    input_summary: str | None = None,
    output_summary: str | None = None,
    attributes: dict[str, Any] | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_span_id: str | None = None,
    run_id: str | None = None,
    agent_id: str | None = None,
    step_index: int | None = None,
    conversation_id: str | None = None,
    context: dict[str, Any] | None = None,
) -> str:
    """``WildEdge.track_span`` on the default client."""
    return get_client().track_span(
        kind=kind,
        name=name,
        duration_ms=duration_ms,
        status=status,
        model_id=model_id,
        input_summary=input_summary,
        output_summary=output_summary,
        attributes=attributes,
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        run_id=run_id,
        agent_id=agent_id,
        step_index=step_index,
        conversation_id=conversation_id,
        context=context,
    )


def register_model(
    model_obj: object,
    *,
    model_id: str | None = None,
    source: str | None = None,
    family: str | None = None,
    version: str | None = None,
    quantization: str | None = None,
    auto_instrument: bool = True,
) -> ModelHandle:
    """``WildEdge.register_model`` on the default client."""
    return get_client().register_model(
        model_obj,
        model_id=model_id,
        source=source,
        family=family,
        version=version,
        quantization=quantization,
        auto_instrument=auto_instrument,
    )


def flush(timeout: float = 5.0) -> None:
    """Flush the default client's queued events."""
    get_client().flush(timeout=timeout)
