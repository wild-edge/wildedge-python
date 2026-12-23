"""Fetch SDK Configs and validate the dashboard's portable JSON Schema subset."""

from __future__ import annotations

import json
import math
import urllib.request
from copy import deepcopy
from http.client import HTTPException
from typing import Any
from uuid import UUID

from wildedge import constants
from wildedge.logging import logger


class ConfigError(ValueError):
    """Invalid bundled schema or failure to fetch and validate SDK settings."""


def _integer(value: Any) -> bool:
    # JSON Schema accepts 2.0 as an integer, but Python also treats True as 1.
    return type(value) is int or (isinstance(value, float) and value.is_integer())


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(s, str) for s in value)


_TYPES = {
    "object": lambda x: isinstance(x, dict),
    "array": lambda x: isinstance(x, list),
    "string": lambda x: isinstance(x, str),
    "number": lambda x: type(x) in (int, float),
    "integer": _integer,
    "boolean": lambda x: isinstance(x, bool),
    "null": lambda x: x is None,
}
_BOUNDS = {"minimum": _TYPES["number"], "maximum": _TYPES["number"]}
_RULES = {
    "object": {
        "properties": lambda x: isinstance(x, dict) and "__proto__" not in x,
        "additionalProperties": _TYPES["boolean"],
        "required": lambda x: _strings(x) and len(set(x)) == len(x),
    },
    "array": {"items": _TYPES["object"]},
    "string": {
        "enum": lambda x: _strings(x) and bool(x),
        "minLength": lambda x: _integer(x) and x >= 0,
        "maxLength": lambda x: _integer(x) and x >= 0,
    },
    "number": _BOUNDS,
    "integer": _BOUNDS,
}


def _check_schema(field: Any, path: str = "$", depth: int = 0) -> None:
    """Reject unsupported types and malformed rules before installing a schema."""
    if depth > 16 or not isinstance(field, dict):
        raise ConfigError(f"{path}: expected a schema object at most 16 levels deep")
    if depth == 0 and not field:
        return
    kind = field.get("type")
    if not isinstance(kind, str) or kind not in _TYPES:
        raise ConfigError(f"{path}: expected a single JSON type")
    rules = {"title": _TYPES["string"], "description": _TYPES["string"]}
    rules.update(_RULES.get(kind, {}))
    if depth == 0:
        if kind != "object":
            raise ConfigError("Expected an object schema")
        rules["$schema"] = lambda x: x == "https://json-schema.org/draft/2020-12/schema"
        rules["x-wildedge"] = _TYPES["object"]
    for key, value in field.items():
        if key == "type" or (depth == 1 and key == "default"):
            continue
        if key not in rules:
            raise ConfigError(f"{path}: unsupported SDK schema keyword {key!r}")
        if not rules[key](value):
            raise ConfigError(f"{path}: invalid {key}")
    for name, child in field.get("properties", {}).items():
        _check_schema(child, f"{path}.{name}", depth + 1)
    if "items" in field:
        _check_schema(field["items"], f"{path}[]", depth + 1)


def _validate(field: dict, value: Any, path: str = "$") -> Any:
    """Check a decoded value, report the first invalid path and normalize integers."""
    if not field:
        return value
    kind = field["type"]
    if not _TYPES[kind](value):
        raise ConfigError(f"{path}: expected {kind}")
    if kind == "object":
        properties = field.get("properties", {})
        for name in field.get("required", []):
            if name not in value:
                raise ConfigError(f"{path}.{name}: required field missing")
        for name, child in value.items():
            if name in properties:
                value[name] = _validate(properties[name], child, f"{path}.{name}")
            elif not field.get("additionalProperties", True):
                raise ConfigError(f"{path}[{name!r}]: additional property is forbidden")
    elif kind == "array" and "items" in field:
        for i, item in enumerate(value):
            value[i] = _validate(field["items"], item, f"{path}[{i}]")
    elif kind == "string":
        if "enum" in field and value not in field["enum"]:
            raise ConfigError(f"{path}: value outside enum")
        if len(value) < field.get("minLength", 0):
            raise ConfigError(f"{path}: shorter than minLength")
        if "maxLength" in field and len(value) > field["maxLength"]:
            raise ConfigError(f"{path}: longer than maxLength")
    elif kind in ("integer", "number"):
        if "minimum" in field and value < field["minimum"]:
            raise ConfigError(f"{path}: below minimum")
        if "maximum" in field and value > field["maximum"]:
            raise ConfigError(f"{path}: above maximum")
        if kind == "integer":
            return int(value)
    return value


def _fill_defaults(settings: dict, defaults: dict) -> None:
    """Fill omitted keys in a fresh response. Explicit values, including null, win."""
    for key, default in defaults.items():
        if key not in settings:
            settings[key] = deepcopy(default)
        elif isinstance(default, dict) and isinstance(settings[key], dict):
            _fill_defaults(settings[key], default)


def _finite_float(token: str) -> float:
    """Reject NaN, Infinity and overflowing numbers like 1e999 even with schema {}."""
    value = float(token)
    if not math.isfinite(value):
        raise ConfigError("Non-finite JSON number")
    return value


def _parse(raw: str | bytes | dict) -> dict:
    """Decode a schema or response as a JSON object."""
    try:
        if isinstance(raw, dict):
            raw = json.dumps(raw, allow_nan=False)
        data = json.loads(raw, parse_float=_finite_float, parse_constant=_finite_float)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ConfigError("Invalid JSON") from exc
    if not isinstance(data, dict):
        raise ConfigError("Expected a JSON object")
    return data


def _project_uuid(project_key: str) -> UUID:
    """Read the project key UUID from the parsed DSN, rejecting legacy names."""
    try:
        return UUID(project_key)
    except ValueError as exc:
        raise ConfigError("SDK Configs require a project key UUID") from exc


def _fetch(host: str, project_uuid: UUID) -> dict:
    """Download published settings from the public endpoint without credentials."""
    if not host.startswith(("http://", "https://")):
        raise ConfigError("SDK Configs require an HTTP or HTTPS DSN")
    url = f"{host}/api/sdk-configs/{project_uuid}"
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": constants.SDK_VERSION}
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            raw = response.read()
    except (OSError, HTTPException, ValueError) as exc:
        raise ConfigError(f"Config request failed ({type(exc).__name__})") from exc
    payload = _parse(raw)
    if not isinstance(payload.get("config"), dict):
        raise ConfigError("Expected a config object in the response")
    return payload


class SDKConfig:
    """One client's bundled schema and validated offline defaults."""

    def __init__(self, schema: dict[str, Any] | str):
        self.schema = _parse(schema)
        _check_schema(self.schema)
        defaults = {
            name: field["default"]
            for name, field in self.schema.get("properties", {}).items()
            if "default" in field
        }
        # Reject defaults that cannot be copied safely on an offline read.
        try:
            self.defaults = deepcopy(defaults)
        except RecursionError as exc:
            raise ConfigError("SDK defaults are nested too deeply") from exc
        _validate(self.schema, self.defaults)

    def fetch(self, host: str, project_key: str) -> dict[str, Any]:
        """Validate the published settings against the app's bundled schema."""
        payload = _fetch(host, _project_uuid(project_key))
        revision = self.schema.get("x-wildedge", {}).get("updated_at")
        if revision and payload.get("updated_at", revision) != revision:
            logger.debug("wildedge: remote and bundled SDK config revisions differ")
        settings = payload["config"]
        _fill_defaults(settings, self.defaults)
        return _validate(self.schema, settings)


# Distinguish no registration from an explicitly registered permissive schema.
UNREGISTERED_CONFIG = SDKConfig({})


def register_schema(
    schema: dict[str, Any] | str, previous: SDKConfig | None
) -> SDKConfig | None:
    """Keep the last valid schema, blocking unchecked reads if the first fails."""
    try:
        return SDKConfig(schema)
    except ConfigError as exc:
        if previous is UNREGISTERED_CONFIG:
            previous = None
        logger.warning(
            "wildedge: invalid bundled config schema (%s), %s",
            exc,
            "remote config disabled until a valid schema is registered"
            if previous is None
            else "keeping the previous schema and defaults",
        )
        return previous
