"""WildEdge Python SDK."""

from wildedge.attachments import Attachment
from wildedge.client import SpanContextManager, WildEdge
from wildedge.convenience import init
from wildedge.decorators import track
from wildedge.defaults import (
    flush,
    get_client,
    get_config,
    get_config_with_status,
    register_model,
    set_config_schema,
    set_default_client,
    span,
    trace,
    track_span,
)
from wildedge.events import (
    AdapterDownload,
    AdapterLoad,
    AudioInputMeta,
    ClassificationOutputMeta,
    DetectionOutputMeta,
    EmbeddingOutputMeta,
    ErrorCode,
    FeedbackType,
    GenerationConfig,
    GenerationOutputMeta,
    ImageInputMeta,
    SpanEvent,
    TextInputMeta,
)
from wildedge.events.span import SpanKind, SpanStatus
from wildedge.llm_api import LLMCall, llm_api
from wildedge.platforms import capture_hardware
from wildedge.platforms.device_info import DeviceInfo
from wildedge.platforms.hardware import HardwareContext, ThermalContext
from wildedge.queue import QueuePolicy
from wildedge.sdk_config import ConfigError
from wildedge.timing import Timer
from wildedge.tracing import (
    SpanContext,
    TraceContext,
    get_span_context,
    get_trace_context,
    span_context,
)

__all__ = [
    "AdapterDownload",
    "AdapterLoad",
    "Attachment",
    "AudioInputMeta",
    "ClassificationOutputMeta",
    "ConfigError",
    "DetectionOutputMeta",
    "DeviceInfo",
    "EmbeddingOutputMeta",
    "ErrorCode",
    "FeedbackType",
    "GenerationConfig",
    "GenerationOutputMeta",
    "HardwareContext",
    "ImageInputMeta",
    "LLMCall",
    "QueuePolicy",
    "SpanContext",
    "SpanContextManager",
    "SpanEvent",
    "SpanKind",
    "SpanStatus",
    "TextInputMeta",
    "ThermalContext",
    "Timer",
    "TraceContext",
    "WildEdge",
    "capture_hardware",
    "flush",
    "get_client",
    "get_config",
    "get_config_with_status",
    "get_span_context",
    "get_trace_context",
    "init",
    "llm_api",
    "register_model",
    "set_config_schema",
    "set_default_client",
    "span",
    "span_context",
    "trace",
    "track",
    "track_span",
]
