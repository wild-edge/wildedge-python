"""Fetch SDK Configs and validate the dashboard's portable JSON Schema subset."""

from __future__ import annotations

import json
import math
import urllib.request
from copy import deepcopy
from http.client import HTTPException
from typing import Any
from uuid import UUID

from wildedge.logging import logger

_KEYWORDS = {
    "object": {"properties", "required", "additionalProperties"},
    "array": {"items"},
    "string": {"enum", "minLength", "maxLength"},
    "integer": {"minimum", "maximum"},
    "number": {"minimum", "maximum"},
    "boolean": set(),
    "null": set(),
}
_DIALECT = "https://json-schema.org/draft/2020-12/schema"


class ConfigError(ValueError):
    """Invalid bundled schema or failure to fetch and validate SDK settings."""


def _number(value: Any) -> bool:
    return type(value) is int or (isinstance(value, float) and math.isfinite(value))


def _integer(value: Any) -> bool:
    return _number(value) and (isinstance(value, int) or value.is_integer())


def _check_schema(field: Any, path: str = "$", depth: int = 0) -> None:
    if depth > 16 or not isinstance(field, dict):
        raise ConfigError(f"{path}: expected a schema object at most 16 levels deep")
    if not depth and not field:
        return
    kind = field.get("type")
    if not isinstance(kind, str) or kind not in _KEYWORDS:
        raise ConfigError(f"{path}: expected a single JSON type")
    allowed = _KEYWORDS[kind] | {"type", "title", "description"}
    if depth == 0:
        if kind != "object" or field.get("$schema", _DIALECT) != _DIALECT:
            raise ConfigError("Expected a Draft 2020-12 object schema")
        allowed.update({"$schema", "x-wildedge"})
        if not isinstance(field.get("x-wildedge", {}), dict):
            raise ConfigError("Expected an x-wildedge metadata object")
    if depth == 1:
        allowed.add("default")
    for key in field:
        if key not in allowed:
            raise ConfigError(f"{path}: unsupported SDK schema keyword {key!r}")
    for key in ("title", "description"):
        if key in field and not isinstance(field[key], str):
            raise ConfigError(f"{path}: {key} must be a string")
    for key in ("minimum", "maximum"):
        if key in field and not _number(field[key]):
            raise ConfigError(f"{path}: {key} must be a number")
    for key in ("minLength", "maxLength"):
        if key in field and (not _integer(field[key]) or field[key] < 0):
            raise ConfigError(f"{path}: {key} must be a nonnegative integer")
    for key in ("required", "enum"):
        if key in field:
            values = field[key]
            if not isinstance(values, list) or not all(
                isinstance(v, str) for v in values
            ):
                raise ConfigError(f"{path}: {key} must be a list of strings")
            if key == "enum" and not values:
                raise ConfigError(f"{path}: enum must not be empty")
            if key == "required" and len(set(values)) != len(values):
                raise ConfigError(f"{path}: duplicate required field")
    if not isinstance(field.get("additionalProperties", True), bool):
        raise ConfigError(f"{path}: additionalProperties must be a boolean")
    properties = field.get("properties", {})
    if not isinstance(properties, dict) or "__proto__" in properties:
        raise ConfigError(f"{path}: expected a properties object without __proto__")
    for name, child in properties.items():
        _check_schema(child, f"{path}.{name}", depth + 1)
    if "items" in field:
        _check_schema(field["items"], f"{path}[]", depth + 1)


def _validate(field: dict, value: Any, path: str = "$") -> Any:
    """Return checked settings with JSON Schema integers represented as Python ints."""
    kind = field.get("type")
    if kind is None:  # {} accepts any config object.
        return value
    if kind == "object" and isinstance(value, dict):
        properties = field.get("properties", {})
        for name in field.get("required", []):
            if name not in value:
                raise ConfigError(f"{path}.{name}: required field missing")
        checked = value.copy()
        for name, child in value.items():
            if name in properties:
                checked[name] = _validate(properties[name], child, f"{path}.{name}")
            elif not field.get("additionalProperties", True):
                raise ConfigError(f"{path}[{name!r}]: additional property is forbidden")
        return checked
    if kind == "array" and isinstance(value, list):
        if "items" in field:
            return [
                _validate(field["items"], item, f"{path}[{index}]")
                for index, item in enumerate(value)
            ]
    elif kind == "string" and isinstance(value, str):
        if "enum" in field and value not in field["enum"]:
            raise ConfigError(f"{path}: value outside enum")
        if len(value) < field.get("minLength", 0):
            raise ConfigError(f"{path}: shorter than minLength")
        if "maxLength" in field and len(value) > field["maxLength"]:
            raise ConfigError(f"{path}: longer than maxLength")
    elif (kind == "integer" and _integer(value)) or (
        kind == "number" and _number(value)
    ):
        if "minimum" in field and value < field["minimum"]:
            raise ConfigError(f"{path}: below minimum")
        if "maximum" in field and value > field["maximum"]:
            raise ConfigError(f"{path}: above maximum")
        if kind == "integer":
            return int(value)
    elif (kind == "boolean" and isinstance(value, bool)) or (
        kind == "null" and value is None
    ):
        return value
    else:
        raise ConfigError(f"{path}: expected {kind}")
    return value


def _merge(defaults: dict, overrides: dict) -> dict:
    merged = defaults.copy()
    for key, value in overrides.items():
        base = defaults.get(key)
        merged[key] = (
            _merge(base, value)
            if isinstance(base, dict) and isinstance(value, dict)
            else value
        )
    return merged


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ConfigError("Non-finite JSON number")
    return value


def _parse(raw: str | bytes) -> dict:
    try:
        data = json.loads(raw, parse_float=_finite_float, parse_constant=_finite_float)
    except (ValueError, RecursionError) as exc:
        raise ConfigError("Invalid JSON") from exc
    if not isinstance(data, dict):
        raise ConfigError("Expected a JSON object")
    return data


def _copy_settings(settings: dict) -> dict:
    try:
        return deepcopy(settings)
    except RecursionError as exc:
        raise ConfigError("SDK settings are nested too deeply") from exc


def _fetch(host: str, project_key: str) -> dict:
    try:
        key_id = UUID(project_key)
    except ValueError as exc:
        raise ConfigError("SDK Configs require a project key UUID") from exc
    if not host.startswith(("http://", "https://")):
        raise ConfigError("SDK Configs require an HTTP or HTTPS DSN")
    # This is a public endpoint. Do not send telemetry headers or credentials.
    url = f"{host}/api/sdk-configs/{key_id}"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            raw = response.read()
    except (OSError, HTTPException, ValueError) as exc:
        raise ConfigError(f"Config request failed ({type(exc).__name__})") from exc
    payload = _parse(raw)
    if not isinstance(payload.get("config"), dict):
        raise ConfigError("Expected a config object in the response")
    return payload


class SDKConfig:
    """One client's bundled schema, offline defaults and active settings."""

    def __init__(self, schema: dict[str, Any] | str):
        if isinstance(schema, dict):
            try:
                schema = json.dumps(schema, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ConfigError("Expected a JSON schema") from exc
        if not isinstance(schema, str):
            raise ConfigError("Expected a schema dictionary or JSON string")
        self.schema = _parse(schema)
        _check_schema(self.schema)
        defaults = {
            name: field["default"]
            for name, field in self.schema.get("properties", {}).items()
            if "default" in field
        }
        self.defaults = _validate(self.schema, defaults)
        self.current = _copy_settings(self.defaults)

    def local(self, *, defaults_only: bool = False) -> dict[str, Any]:
        return _copy_settings(self.defaults if defaults_only else self.current)

    def refresh(self, host: str, project_key: str, *, strict: bool) -> dict[str, Any]:
        try:
            payload = _fetch(host, project_key)
            revision = self.schema.get("x-wildedge", {}).get("updated_at")
            if (
                revision
                and payload.get("updated_at")
                and revision != payload["updated_at"]
            ):
                logger.debug("wildedge: remote and bundled SDK config revisions differ")
            merged = _validate(self.schema, _merge(self.defaults, payload["config"]))
            result = _copy_settings(merged)
        except ConfigError as exc:
            self.current = self.defaults
            if strict:
                raise
            logger.warning("wildedge: %s, using bundled defaults", exc)
            return _copy_settings(self.defaults)
        self.current = merged
        logger.debug("wildedge: remote SDK config passed validation")
        return result
