from __future__ import annotations

import os
import time
import uuid
import weakref
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, ClassVar
from urllib.parse import urlparse

from wildedge import constants
from wildedge.attachments import (
    Attachment,
    AttachmentManager,
    AttachmentStore,
    AttachmentTransmitter,
    AttachmentUploader,
)
from wildedge.consumer import Consumer
from wildedge.dead_letters import DeadLetterStore
from wildedge.events import SpanEvent
from wildedge.events.span import SpanKind, SpanStatus
from wildedge.hubs.base import BaseHubTracker
from wildedge.hubs.registry import HUB_SPECS, supported_hubs
from wildedge.instrumentation import (
    ClientRoute,
    InstrumentationOwnedError,
    claim_instrumentation,
    has_other_live_owner,
    strict_ownership,
)
from wildedge.integrations.base import BaseExtractor
from wildedge.integrations.registry import (
    INTEGRATION_SPECS,
    canonical_integration,
    find_extractor,
    noop_integrations,
    supported_integrations,
)
from wildedge.loading import lazy_callable
from wildedge.logging import enable_debug, logger
from wildedge.model import ModelHandle, ModelInfo, ModelRegistry
from wildedge.paths import (
    default_attachment_dir,
    default_dead_letter_dir,
    default_model_registry_path,
    default_pending_queue_dir,
)
from wildedge.platforms import detect_device, start_sampler, stop_sampler
from wildedge.platforms.device_info import DeviceInfo
from wildedge.queue import EventQueue, QueuePolicy
from wildedge.sdk_config import ConfigError, SDKConfig
from wildedge.settings import read_client_env, resolve_app_identity
from wildedge.timing import Timer, elapsed_ms
from wildedge.tracing import (
    SpanContext,
    _merge_correlation_fields,
    _reset_span_context,
    _set_span_context,
    get_span_context,
    trace_context,
)
from wildedge.transmitter import Transmitter

DSN_FORMAT = "'https://<project-secret>@ingest.wildedge.dev/<project-key>'"
ERROR_DSN_MISSING_SECRET = f"DSN must include a project secret: {DSN_FORMAT}"
ERROR_DSN_REQUIRED = (
    f"DSN is required. Pass dsn= or set {constants.ENV_DSN}. Format: {DSN_FORMAT}"
)
ERROR_BATCH_SIZE_RANGE = f"batch_size must be between {constants.BATCH_SIZE_MIN} and {constants.BATCH_SIZE_MAX}"
ERROR_FLUSH_INTERVAL_RANGE = (
    "flush_interval_sec must be between "
    f"{constants.FLUSH_INTERVAL_MIN} and {constants.FLUSH_INTERVAL_MAX}"
)
ERROR_MAX_QUEUE_SIZE_RANGE = (
    "max_queue_size must be between "
    f"{constants.MAX_QUEUE_SIZE_MIN} and {constants.MAX_QUEUE_SIZE_MAX}"
)
ERROR_MAX_EVENT_AGE = "max_event_age_sec must be greater than 0"
ERROR_MAX_DEAD_LETTER_BATCHES = "max_dead_letter_batches must be >= 0"
ERROR_UNKNOWN_INTEGRATION = (
    "Unknown integration {integration!r}. Available integrations: {integrations}; "
    "available hubs: {hubs}"
)
LOG_REGISTERED_MODEL = "wildedge: registered model id=%s format=%s"
LOG_CONFIG_STRICT_DEPRECATED = (
    "wildedge: get_config() keyword 'strict' is deprecated and ignored. "
    "Check is_remote_config_valid after calling get_config() instead."
)
LOG_INSTRUMENT_TORCH_KERAS = (
    "wildedge: instrument(%r) - inference hooks fire automatically "
    "on register_model(); use client.load() for load/unload tracking"
)


class _NoopConsumer:
    def flush(self, timeout: float = 0) -> None:
        return None

    def close(self, timeout: float | None = None) -> None:
        return None


def parse_dsn(dsn: str) -> tuple[str, str, str]:
    """Parse DSN into (secret, host, project_key)."""
    parsed = urlparse(dsn)
    if not parsed.username:
        raise ValueError(ERROR_DSN_MISSING_SECRET)
    project_key = parsed.path.lstrip("/").split("/", 1)[0]
    if not project_key:
        raise ValueError(f"DSN must include a project key path: {DSN_FORMAT}")
    host = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        host += f":{parsed.port}"
    return parsed.username, host, project_key


# One informative log line per process for the intentional no-DSN mode.
_noop_notice_logged = False

# Clients without a bundled schema accept arbitrary config objects. Keep this
# distinct from a caller explicitly registering the permissive schema {}.
_UNREGISTERED_CONFIG = SDKConfig({})


class SpanContextManager:
    def __init__(
        self,
        client: WildEdge,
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
    ):
        self._client = client
        self.kind = kind
        self.name = name
        self.status = status
        self.model_id = model_id
        self.input_summary = input_summary
        self.output_summary = output_summary
        self.attributes = attributes
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.run_id = run_id
        self.agent_id = agent_id
        self.step_index = step_index
        self.conversation_id = conversation_id
        self.context = context
        self._t0: float | None = None
        self._span_token = None

    def __enter__(self):
        self._t0 = time.perf_counter()
        if self.span_id is None:
            self.span_id = str(uuid.uuid4())
        if self.parent_span_id is None:
            current = get_span_context()
            self.parent_span_id = current.span_id if current else None
        self._span_token = _set_span_context(
            SpanContext(
                span_id=self.span_id,
                parent_span_id=self.parent_span_id,
                step_index=self.step_index,
                attributes=self.context,
            )
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._t0 is None:
            return False
        duration_ms = elapsed_ms(self._t0)
        status = "error" if exc_type else self.status
        # Restore parent span context before emitting, so _merge_correlation_fields
        # sees the parent context rather than this span (which would make the span
        # appear as its own parent).
        if self._span_token is not None:
            _reset_span_context(self._span_token)
            self._span_token = None
        self._client.track_span(
            kind=self.kind,
            name=self.name,
            duration_ms=duration_ms,
            status=status,
            model_id=self.model_id,
            input_summary=self.input_summary,
            output_summary=self.output_summary,
            attributes=self.attributes,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            run_id=self.run_id,
            agent_id=self.agent_id,
            step_index=self.step_index,
            conversation_id=self.conversation_id,
            context=self.context,
        )
        return False

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)

    def set_attributes(self, **attributes: Any) -> None:
        """Merge ``attributes`` into the span's attribute dict."""
        if self.attributes is None:
            self.attributes = {}
        self.attributes.update(attributes)

    def fail(self, detail: str | None = None) -> None:
        """Mark the span as failed; ``detail`` becomes the output summary."""
        self.status = "error"
        if detail is not None:
            self.output_summary = detail


class WildEdge:
    """
    WildEdge on-device ML monitoring client.

    Usage::

        client = WildEdge(dsn="https://<secret>@ingest.wildedge.dev/<key>", app_version="1.0.0")
        session = ort.InferenceSession("model.onnx")
        handle = client.register_model(session)
        # inference is now tracked automatically
    """

    # Framework integrations: patch ML runtime constructors for inference tracking.
    SUPPORTED_INTEGRATIONS = supported_integrations()
    NOOP_INTEGRATIONS = noop_integrations()
    PATCH_INSTALLERS: ClassVar[dict[str, Callable[[object], None]]] = {
        spec.name: lazy_callable(spec.installer)
        for spec in INTEGRATION_SPECS
        if spec.installer is not None
    }

    # Hub trackers: record download provenance (where models came from).
    SUPPORTED_HUBS = supported_hubs()
    HUB_TRACKER_CLASSES: ClassVar[dict[str, Callable[[], BaseHubTracker]]] = {
        spec.name: lazy_callable(spec.tracker) for spec in HUB_SPECS
    }

    def __init__(
        self,
        *,
        dsn: str | None = None,
        app_version: str | None = None,
        device: DeviceInfo | None = None,
        queue_policy: QueuePolicy = QueuePolicy.OPPORTUNISTIC,
        max_queue_size: int = constants.DEFAULT_MAX_QUEUE_SIZE,
        batch_size: int = constants.DEFAULT_BATCH_SIZE,
        flush_interval_sec: float = constants.DEFAULT_FLUSH_INTERVAL_SEC,
        debug: bool | None = None,
        max_event_age_sec: float = constants.DEFAULT_MAX_EVENT_AGE_SEC,
        enable_offline_persistence: bool = constants.DEFAULT_ENABLE_OFFLINE_PERSISTENCE,
        app_identity: str | None = None,
        offline_queue_dir: str | None = None,
        enable_dead_letter_persistence: bool = (
            constants.DEFAULT_ENABLE_DEAD_LETTER_PERSISTENCE
        ),
        dead_letter_dir: str | None = None,
        max_dead_letter_batches: int = constants.DEFAULT_MAX_DEAD_LETTER_BATCHES,
        on_delivery_failure: Callable[[str, int, int], None] | None = None,
        sampling_interval_s: float | None = constants.DEFAULT_SAMPLING_INTERVAL_S,
        attachments_enabled: bool | None = None,
        max_attachments_per_inference: int = (
            constants.DEFAULT_MAX_ATTACHMENTS_PER_INFERENCE
        ),
        max_attachment_size_bytes: int = constants.DEFAULT_MAX_ATTACHMENT_SIZE_BYTES,
        attachment_storage_strategy: str = (
            constants.DEFAULT_ATTACHMENT_STORAGE_STRATEGY
        ),
        attachment_filter: Callable[[list[Attachment]], list[Attachment]] | None = None,
        attachment_dir: str | None = None,
    ):
        env = read_client_env(dsn=dsn, debug=debug, app_identity=app_identity)
        dsn = env.dsn
        debug = env.debug
        self.noop = False
        self._sdk_config: SDKConfig | None = _UNREGISTERED_CONFIG
        self._is_remote_config_valid = False
        self._config_strict_warned = False
        # (secret, host, project_key), so init(dsn=...) can tell when a
        # requested destination matches this client. None for a no-op client.
        self.destination: tuple[str, str, str] | None = None
        if not dsn:
            self._init_noop(debug=debug, device=device)
            return
        api_key, host, project_key = parse_dsn(dsn)
        self.destination = (api_key, host, project_key)
        app_identity = resolve_app_identity(
            explicit=env.app_identity,
            project_key=project_key,
        )

        # Validate configuration ranges
        if not (constants.BATCH_SIZE_MIN <= batch_size <= constants.BATCH_SIZE_MAX):
            raise ValueError(ERROR_BATCH_SIZE_RANGE)
        if not (
            constants.FLUSH_INTERVAL_MIN
            <= flush_interval_sec
            <= constants.FLUSH_INTERVAL_MAX
        ):
            raise ValueError(ERROR_FLUSH_INTERVAL_RANGE)
        if not (
            constants.MAX_QUEUE_SIZE_MIN
            <= max_queue_size
            <= constants.MAX_QUEUE_SIZE_MAX
        ):
            raise ValueError(ERROR_MAX_QUEUE_SIZE_RANGE)
        if max_event_age_sec <= 0:
            raise ValueError(ERROR_MAX_EVENT_AGE)
        if max_dead_letter_batches < 0:
            raise ValueError(ERROR_MAX_DEAD_LETTER_BATCHES)

        self.api_key = api_key
        self.debug = debug
        self.closed = False

        if debug:
            enable_debug()
            logger.debug("wildedge: debug mode enabled")

        self.device = device or detect_device(api_key=api_key, app_version=app_version)
        self.session_id = str(uuid.uuid4())
        self.created_at = datetime.now(timezone.utc)
        resolved_offline_queue_dir = offline_queue_dir or str(
            default_pending_queue_dir(app_identity)
        )
        resolved_dead_letter_dir = dead_letter_dir or str(
            default_dead_letter_dir(app_identity)
        )
        resolved_model_registry_path = str(default_model_registry_path(app_identity))
        self.queue = EventQueue(
            max_size=max_queue_size,
            policy=queue_policy,
            persist_to_disk=enable_offline_persistence,
            disk_dir=resolved_offline_queue_dir,
        )
        if debug and self.queue.length() > 0:
            logger.debug(
                "wildedge: loaded %d offline event(s) from previous session",
                self.queue.length(),
            )
        self.registry = ModelRegistry(
            persist_path=resolved_model_registry_path
            if enable_offline_persistence
            else None
        )
        self.transmitter = Transmitter(api_key=api_key, host=host)
        self.dead_letter_store = DeadLetterStore(
            enabled=enable_dead_letter_persistence,
            directory=resolved_dead_letter_dir,
            max_batches=max_dead_letter_batches,
        )
        self.consumer = Consumer(
            queue=self.queue,
            transmitter=self.transmitter,
            device=self.device,
            get_models=self.registry.snapshot,
            session_id=self.session_id,
            batch_size=batch_size,
            flush_interval_sec=flush_interval_sec,
            debug=debug,
            max_event_age_sec=max_event_age_sec,
            dead_letter_store=self.dead_letter_store,
            on_delivery_failure=on_delivery_failure,
        )

        if sampling_interval_s:
            start_sampler(interval_s=sampling_interval_s)

        if attachments_enabled is None:
            attachments_enabled = (
                env.attachments_enabled
                if env.attachments_enabled is not None
                else constants.DEFAULT_ATTACHMENTS_ENABLED
            )
        self.attachment_manager: AttachmentManager | None = None
        self.attachment_uploader: AttachmentUploader | None = None
        if attachments_enabled:
            resolved_attachment_dir = attachment_dir or str(
                default_attachment_dir(app_identity)
            )
            attachment_store = AttachmentStore(
                directory=resolved_attachment_dir,
                strategy=attachment_storage_strategy,
            )
            self.attachment_manager = AttachmentManager(
                attachment_store,
                max_per_inference=max_attachments_per_inference,
                max_size_bytes=max_attachment_size_bytes,
                attachment_filter=attachment_filter,
                debug=debug,
            )
            self.attachment_uploader = AttachmentUploader(
                attachment_store,
                AttachmentTransmitter(api_key=api_key, host=host),
                on_feature_disabled=self.attachment_manager.disable,
                debug=debug,
            )
            self.attachment_uploader.start()

        self.auto_loaded: set[str] = set()
        # Stores the active weakref.finalize for each auto-loaded model so that
        # when a wrapping object (e.g. a Pipeline) supersedes the inner model, the
        # original finalizer can be detached and re-registered on the outer object.
        self._auto_load_finalizers: dict[str, weakref.ref] = {}
        # Active hub trackers keyed by hub name. Populated by _activate_hub()
        # when instrument() is called with a hub name.
        self.hub_trackers: dict[str, BaseHubTracker] = {}

        if hasattr(os, "register_at_fork"):
            os.register_at_fork(
                before=self.consumer._pause,
                after_in_child=self.consumer._resume,
                after_in_parent=self.consumer._resume,
            )
            if self.attachment_uploader is not None:
                os.register_at_fork(
                    before=self.attachment_uploader._pause,
                    after_in_child=self.attachment_uploader._resume,
                    after_in_parent=self.attachment_uploader._resume,
                )

        if debug:
            logger.debug("wildedge: client initialized (session=%s)", self.session_id)

    def _init_noop(self, *, debug: bool, device: DeviceInfo | None) -> None:
        global _noop_notice_logged
        self.noop = True
        self.debug = debug
        self.closed = True
        # Running without a DSN is a supported mode (dev, CI), not a fault:
        # say so once per process at info, then stay quiet.
        message = (
            "wildedge: no DSN configured; client is disabled (events will be dropped)"
        )
        if _noop_notice_logged:
            logger.debug(message)
        else:
            logger.info(message)
            _noop_notice_logged = True
        self.api_key = None
        self.device = device
        self.session_id = str(uuid.uuid4())
        self.created_at = datetime.now(timezone.utc)
        self.queue = EventQueue(
            max_size=1,
            policy=QueuePolicy.OPPORTUNISTIC,
            persist_to_disk=False,
        )
        self.registry = ModelRegistry(persist_path=None)
        self.transmitter = None
        self.dead_letter_store = None
        self.consumer = _NoopConsumer()
        self.auto_loaded = set()
        self._auto_load_finalizers = {}
        self.hub_trackers = {}
        self.attachment_manager = None
        self.attachment_uploader = None

    def set_config_schema(self, json_schema: dict[str, Any] | str) -> None:
        """Install a bundled schema or warn and retain the last valid schema."""
        try:
            self._sdk_config = SDKConfig(json_schema)
        except ConfigError as exc:
            # A failed first registration must not allow unchecked remote values.
            if self._sdk_config is _UNREGISTERED_CONFIG:
                self._sdk_config = None
                self._is_remote_config_valid = False
            logger.warning(
                "wildedge: invalid bundled config schema (%s), %s",
                exc,
                "remote config disabled until a valid schema is registered"
                if self._sdk_config is None
                else "keeping the previous schema and defaults",
            )
        else:
            self._is_remote_config_valid = False

    @property
    def is_remote_config_valid(self) -> bool:
        """Whether the last get_config() read used validated remote settings."""
        return self._is_remote_config_valid

    def get_config(
        self, defaults_only: bool = False, *, strict: bool | None = None
    ) -> dict[str, Any]:
        """Return validated settings or bundled defaults if the fetch fails or is skipped.

        Check is_remote_config_valid after the call to see whether remote
        settings were used. The strict keyword is deprecated and ignored.
        """
        if strict is not None and not self._config_strict_warned:
            self._config_strict_warned = True
            logger.warning(LOG_CONFIG_STRICT_DEPRECATED)
        config = self._sdk_config
        if config is None:
            return {}
        if not defaults_only and self.destination and not self.closed:
            _, host, project_key = self.destination
            try:
                settings = config.fetch(host, project_key)
            except ConfigError as exc:
                logger.warning("wildedge: %s, using bundled defaults", exc)
            except Exception as exc:
                # Unexpected transport errors may contain sensitive request details.
                logger.warning(
                    "wildedge: config fetch failed (%s), using bundled defaults",
                    type(exc).__name__,
                )
            else:
                if self._sdk_config is config:
                    self._is_remote_config_valid = True
                return settings
        if self._sdk_config is config:
            self._is_remote_config_valid = False
        return deepcopy(config.defaults)

    def publish(self, event_dict: dict) -> None:
        if self.closed or self.noop:
            if (
                not self.noop
                and event_dict.get("event_type") in ("inference", "error")
                and not getattr(self, "_closed_publish_warned", False)
            ):
                self._closed_publish_warned = True
                logger.warning(
                    "wildedge: event belongs to a closed SDK client; recreate models after initializing its replacement"
                )
            return

        if self.debug:
            logger.debug(
                "wildedge: queuing event type=%s model=%s",
                event_dict.get("event_type"),
                event_dict.get("model_id"),
            )
        event_dict.setdefault("__we_first_queued_at", time.time())
        event_dict.setdefault("__we_attempts", 0)
        self.queue.add(event_dict)

    def register_model(
        self,
        model_obj: object,
        *,
        model_id: str | None = None,
        source: str | None = None,
        family: str | None = None,
        version: str | None = None,
        quantization: str | None = None,
        model_format: str | None = None,
        auto_instrument: bool = True,
    ) -> ModelHandle:
        """
        Register a model and return a handle for tracking events.

        Auto-extracts metadata from ONNX Runtime and GGUF/llama.cpp objects.
        User-supplied kwargs override extracted values. ``model_format``
        applies when no extractor matches (e.g. ``"api"`` for remote models).
        """
        overrides = {
            k: v
            for k, v in {
                "id": model_id,
                "source": source,
                "family": family,
                "version": version,
                "quantization": quantization,
                "format": model_format,
            }.items()
            if v is not None
        }

        extractor = self._find_extractor(model_obj)

        if extractor is not None:
            model_id, info = extractor.extract_info(model_obj, overrides)
        else:
            # No extractor matched - require explicit id
            model_id = overrides.pop("id", None)
            model_name = (
                overrides.pop("model_name", None)
                or model_id
                or str(type(model_obj).__name__)
            )
            info = ModelInfo(
                model_name=model_name,
                model_version=overrides.pop("version", "unknown"),
                model_source=overrides.pop("source", "local"),
                model_format=overrides.pop("format", "unknown"),
                model_family=overrides.pop("family", None),
                quantization=overrides.pop("quantization", None),
            )

        if model_id is None:
            raise ValueError(
                "Could not auto-derive a stable model_id for this model type. "
                "Pass id='your-model-id' to register_model()."
            )

        capture_attachments = (
            self.attachment_manager.capture
            if self.attachment_manager is not None
            else None
        )
        handle, is_new = self.registry.register(
            model_id, info, self.publish, capture_attachments
        )

        if not is_new:
            logger.debug(
                "wildedge: model '%s' already registered - returning existing handle",
                model_id,
            )
            return handle

        if auto_instrument and extractor is not None:
            extractor.install_hooks(model_obj, handle)

        if self.debug:
            logger.debug(
                LOG_REGISTERED_MODEL,
                model_id,
                info.model_format,
            )

        return handle

    def trace(
        self,
        *,
        trace_id: str | None = None,
        run_id: str | None = None,
        agent_id: str | None = None,
        conversation_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ):
        """Context manager that sets trace correlation fields."""
        return trace_context(
            trace_id=trace_id,
            run_id=run_id,
            agent_id=agent_id,
            conversation_id=conversation_id,
            attributes=attributes,
        )

    def span(
        self,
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
        """Context manager that times and emits a span event."""
        return SpanContextManager(
            self,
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
        self,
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
        """Emit a span event for agentic workflows and tooling."""
        correlation = _merge_correlation_fields(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            run_id=run_id,
            agent_id=agent_id,
            step_index=step_index,
            conversation_id=conversation_id,
            context=context,
        )
        if correlation["span_id"] is None:
            correlation["span_id"] = str(uuid.uuid4())
        event = SpanEvent(
            kind=kind,
            name=name,
            duration_ms=duration_ms,
            status=status,
            model_id=model_id,
            input_summary=input_summary,
            output_summary=output_summary,
            attributes=attributes,
            **correlation,
        )
        self.publish(event.to_dict())
        return correlation["span_id"]

    def _find_extractor(self, model_obj: object) -> BaseExtractor | None:
        return find_extractor(model_obj)

    def _memory_bytes_for(self, model_obj: object) -> int | None:
        extractor = self._find_extractor(model_obj)
        if extractor is None:
            return None
        return extractor.memory_bytes(model_obj)

    def _activate_hub(self, hub_name: str) -> None:
        """Instantiate and install the patch for a hub tracker (idempotent)."""
        if hub_name in self.hub_trackers:
            return
        tracker = self.HUB_TRACKER_CLASSES[hub_name]()
        if not tracker.can_install():
            logger.warning(
                "wildedge: hub '%s' library not installed; skipping", hub_name
            )
            return
        route = self._claim_instrumentation("hub:" + hub_name)
        if route is None:
            return
        tracker.install_patch(route)
        self.hub_trackers[hub_name] = tracker
        if self.debug:
            logger.debug("wildedge: hub tracker '%s' activated", hub_name)

    def _claim_instrumentation(self, name: str) -> ClientRoute | None:
        """Claim process-wide instrumentation, or warn and skip if owned."""
        try:
            return claim_instrumentation(self, name)
        except InstrumentationOwnedError:
            if strict_ownership():
                raise
            logger.warning(
                "wildedge: another WildEdge client (for example the one "
                "`wildedge run` installed) already owns automatic tracking, so "
                "'%s' events keep going to that client's project. Call "
                "wildedge.init() without dsn to reuse that client, or close it "
                "before enabling integrations on this one.",
                name,
            )
            return None

    def _snapshot_hub_caches(self) -> dict[str, dict[str, int]]:
        """Return a before-snapshot of all active hub cache directories."""
        return {
            name: tracker.scan_cache() for name, tracker in self.hub_trackers.items()
        }

    def _diff_hub_caches(
        self, before: dict[str, dict[str, int]], load_ms: int
    ) -> list[dict]:
        """
        Compute download records from a before/after hub cache diff.

        Calls each active hub tracker's ``diff_to_records`` against its
        corresponding before snapshot, merging all results.
        """
        records: list[dict] = []
        for name, tracker in self.hub_trackers.items():
            after = tracker.scan_cache()
            records.extend(
                tracker.diff_to_records(before.get(name, {}), after, load_ms)
            )
        return records

    def _drain_hub_trackers(self) -> list[dict]:
        """Drain and return thread-local download records from all active hub trackers."""
        records: list[dict] = []
        for tracker in self.hub_trackers.values():
            records.extend(tracker.drain())
        return records

    def instrument(
        self, integration: str | None, *, hubs: list[str] | None = None
    ) -> None:
        """
        Activate auto-tracking for a framework integration, hub trackers, or both.

        Framework integrations patch ML runtime constructors so that models
        created afterwards are registered and timed automatically.  Hub trackers
        record download provenance (where the model came from, cache hits,
        bandwidth).

        Framework + hub tracking
        ------------------------
        Pass ``hubs=`` alongside a framework name to activate download provenance
        tracking for the hub(s) your code downloads from::

            client.instrument("llama_cpp", hubs=["huggingface"])
            client.instrument("onnx", hubs=["huggingface"])
            client.instrument("timm", hubs=["huggingface", "torchhub"])

        Hub tracking only (no framework)
        ---------------------------------
        Pass ``None`` as the integration to activate hub trackers without
        instrumenting any framework::

            client.instrument(None, hubs=["huggingface"])
            client.instrument(None, hubs=["torchhub"])

        Supported framework integrations
        ---------------------------------
        ``"llama_cpp"`` (``"gguf"`` remains a compatibility alias)
            Patches ``llama_cpp.Llama.__init__``. Requires ``llama-cpp-python``.
        ``"onnx"``
            Replaces ``ort.InferenceSession`` with a timed subclass.
            Requires ``onnxruntime``.
        ``"mlx_whisper"`` / ``"faster_whisper"``
            Tracks local speech recognition, including lazy segment consumption.
        ``"timm"``
            Patches ``timm.create_model``. Requires ``timm``.
        ``"tensorflow"``
            Patches ``tf.keras.models.load_model`` and ``tf.saved_model.load``.
            Requires ``tensorflow``.
        ``"transformers"``
            Patches ``transformers.pipeline`` and
            ``PreTrainedModel.from_pretrained`` (covers all ``AutoModel.*``
            calls). Requires ``transformers``.
        ``"ultralytics"``
            Patches ``ultralytics.YOLO.__init__``. Requires ``ultralytics``.
            Emits a download event on first load if weights were fetched from
            the ultralytics CDN.
        ``"torch"`` / ``"keras"``
            No global constructor to patch; models are user-defined subclasses.
            Inference is tracked automatically once a model is registered;
            use ``client.load(MyModel)`` for load/unload timing.

        Supported hubs
        --------------
        ``"huggingface"``
            Patches ``hf_hub_download`` and ``snapshot_download`` for
            thread-local download tracking.  Also enables filesystem-diff
            support for timm models that pull from HuggingFace Hub.
            Requires ``huggingface-hub``.
        ``"torchhub"``
            Patches ``torch.hub.load`` and scans the torch hub cache for
            files downloaded via ``torch.hub.download_url_to_file``.
            Requires ``torch``.

        Each integration or hub tracker is installed at most once per process
        regardless of how many times ``instrument()`` is called.
        """
        if self.noop:
            if self.debug:
                logger.debug("wildedge: instrument skipped (no DSN configured)")
            return
        if self.closed:
            raise RuntimeError("Cannot instrument with a closed WildEdge client")
        if integration is None:
            if not hubs:
                raise ValueError(
                    "instrument(None) requires hubs= to be non-empty; "
                    "pass the hub name(s) you want to activate, "
                    "e.g. instrument(None, hubs=['huggingface'])"
                )
            unknown = [h for h in hubs if h not in self.SUPPORTED_HUBS]
            if unknown:
                raise ValueError(
                    f"Unknown hub(s): {unknown}. "
                    f"Available hubs: {sorted(self.SUPPORTED_HUBS)}"
                )
            for hub_name in hubs:
                self._activate_hub(hub_name)
            return

        integration = canonical_integration(integration)
        if integration in self.SUPPORTED_HUBS:
            raise ValueError(
                f"{integration!r} is a hub, not a framework integration. "
                f"Use instrument(None, hubs=[{integration!r}]) to activate it."
            )
        if integration not in self.SUPPORTED_INTEGRATIONS:
            raise ValueError(
                ERROR_UNKNOWN_INTEGRATION.format(
                    integration=integration,
                    integrations=sorted(self.SUPPORTED_INTEGRATIONS),
                    hubs=sorted(self.SUPPORTED_HUBS),
                )
            )
        if hubs:
            unknown = [h for h in hubs if h not in self.SUPPORTED_HUBS]
            if unknown:
                raise ValueError(
                    f"Unknown hub(s): {unknown}. "
                    f"Available hubs: {sorted(self.SUPPORTED_HUBS)}"
                )
        if integration in self.NOOP_INTEGRATIONS:
            # Models are user-defined subclasses; no global constructor to patch.
            # Inference is tracked automatically once a model is registered via
            # client.load() or register_model(); load/unload requires client.load().
            if self.debug:
                logger.debug(LOG_INSTRUMENT_TORCH_KERAS, integration)
        else:
            installer = self.PATCH_INSTALLERS[integration]
            route = self._claim_instrumentation(integration)
            if route is not None:
                installer(route)
        for hub_name in hubs or []:
            self._activate_hub(hub_name)

    def _on_model_auto_loaded(
        self,
        obj: object,
        *,
        load_ms: int,
        downloads: list[dict] | None = None,
        model_id: str | None = None,
        load_kwargs: dict | None = None,
        reload: bool = False,
    ) -> None:
        """Callback invoked by auto-patches after a model is constructed.

        A model ID seen before normally means a wrapper around a model that is
        already loaded, so no second load event is sent. ``reload=True`` says
        the weights were loaded again and records the load anyway.
        """
        if self.closed:
            return
        # Always drain thread-local hub buffers to keep them clean.
        # Prefer caller-supplied downloads (timm/torchhub filesystem diff) over
        # thread-local records. If both exist, the diff wins and thread records
        # are discarded to avoid double-reporting.
        thread_records = self._drain_hub_trackers()
        if downloads is None and thread_records:
            downloads = thread_records

        handle = self.register_model(obj, model_id=model_id)
        already_tracked = handle.model_id in self.auto_loaded and not reload
        self.auto_loaded.add(handle.model_id)

        if already_tracked:
            # A wrapping object (e.g. Pipeline) is superseding the inner model
            # that was already registered (e.g. via from_pretrained). Wire up
            # hooks on the new object so inference is tracked, transfer the
            # unload finalizer so only one unload event fires, and skip
            # duplicate download/load events.
            extractor = self._find_extractor(obj)
            if extractor is not None:
                extractor.install_hooks(obj, handle)
            prev_fin = self._auto_load_finalizers.pop(handle.model_id, None)
            if prev_fin is not None:
                prev_fin.detach()
            loaded_at = time.perf_counter()

            def _on_unload_superseded() -> None:
                handle.track_unload(
                    duration_ms=0, reason="gc", uptime_ms=elapsed_ms(loaded_at)
                )

            fin = weakref.finalize(obj, _on_unload_superseded)
            self._auto_load_finalizers[handle.model_id] = fin
            return

        memory = self._memory_bytes_for(obj)

        # Emit one download event per repo_id, aggregating per-file records.
        if downloads:
            repos: dict[str, list[dict]] = {}
            for rec in downloads:
                repos.setdefault(rec["repo_id"], []).append(rec)
            for repo_id, recs in repos.items():
                total_size = sum(r["size"] for r in recs)
                total_duration = sum(r["duration_ms"] for r in recs)
                all_cached = all(r["cache_hit"] for r in recs)
                source_type = recs[0].get("source_type", "huggingface")
                source_url = recs[0].get("source_url", f"hf://{repo_id}")
                bps_vals = [r["bandwidth_bps"] for r in recs if r.get("bandwidth_bps")]
                bandwidth_bps = int(sum(bps_vals) / len(bps_vals)) if bps_vals else None
                handle.track_download(
                    source_url=source_url,
                    source_type=source_type,
                    file_size_bytes=total_size,
                    downloaded_bytes=0 if all_cached else total_size,
                    duration_ms=total_duration,
                    bandwidth_bps=bandwidth_bps,
                    network_type="unknown",
                    resumed=False,
                    cache_hit=all_cached,
                    success=True,
                )

        handle.track_load(
            duration_ms=load_ms, memory_bytes=memory, **(load_kwargs or {})
        )

        loaded_at = time.perf_counter()

        def _on_unload() -> None:
            handle.track_unload(
                duration_ms=0, reason="gc", uptime_ms=elapsed_ms(loaded_at)
            )

        fin = weakref.finalize(obj, _on_unload)
        self._auto_load_finalizers[handle.model_id] = fin

    def load(self, model_class: type, *args: Any, **kwargs: Any) -> object:
        """
        Instantiate a model, register it, and track load/unload automatically.

        For GGUF (llama.cpp) and timm models the WildEdge client patches the
        constructor/factory at initialisation time, so plain ``Llama(...)`` or
        ``timm.create_model(...)`` calls are tracked without using this method.
        ``load()`` is intended for other model types (e.g. custom PyTorch modules).

        Usage::

            model = client.load(MyTorchModel)
            session = client.load(ort.InferenceSession, "model.onnx")
        """
        with Timer() as t:
            obj = model_class(*args, **kwargs)
        load_ms = t.elapsed_ms

        handle = self.register_model(obj)

        # If an auto-patch already registered and tracked this model's load
        # (e.g. the user called client.load(Llama, ...) despite the patch being
        # active), skip the duplicate tracking.
        if handle.model_id in self.auto_loaded:
            return obj

        memory = self._memory_bytes_for(obj)

        handle.track_load(duration_ms=load_ms, memory_bytes=memory)

        loaded_at = time.perf_counter()

        def _on_unload() -> None:
            handle.track_unload(
                duration_ms=0, reason="gc", uptime_ms=elapsed_ms(loaded_at)
            )

        weakref.finalize(obj, _on_unload)

        return obj

    def flush(self, timeout: float = 5.0) -> None:
        """Block until queued events and attachments are sent or timeout expires.

        Events go first; buffered attachments use the time that is left.
        """
        deadline = time.monotonic() + timeout
        self.consumer.flush(timeout=timeout)
        self._drain_attachments(deadline)

    def close(self, timeout: float | None = None) -> None:
        """Best-effort shutdown; pass timeout to attempt bounded flush first.

        With a timeout, buffered attachments are uploaded in the time left after
        the event flush. Without one, they stay on disk for the next start.
        """
        if self.closed:
            return
        self.closed = True
        if not self.noop and not has_other_live_owner(self):
            stop_sampler()
        if self.attachment_uploader is not None:
            self.attachment_uploader.stop()
        if timeout is None:
            self.consumer.close()
        else:
            deadline = time.monotonic() + timeout
            self.consumer.close(timeout=timeout)
            self._drain_attachments(deadline)

    def _drain_attachments(self, deadline: float) -> None:
        if self.attachment_uploader is None:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        try:
            self.attachment_uploader.drain(remaining)
        except Exception as exc:
            logger.warning("wildedge: attachment upload on flush failed: %s", exc)

    def pending_count(self) -> int:
        """Return the number of events currently buffered."""
        return self.queue.length()

    def __enter__(self) -> WildEdge:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
