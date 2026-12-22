"""Public SDK Configs API and dashboard schema compatibility."""

import io
import json
import re
import sys
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

import wildedge
from wildedge import constants

KEY = "4cc25bbb-ef10-4d74-b143-a123456789ab"
HOST = "https://ingest.example:8443"
DSN = f"https://secret@ingest.example:8443/{KEY}"
REVISION = "2026-10-01T10:00:00Z"


@pytest.fixture
def urlopen(monkeypatch):
    monkeypatch.setenv("WILDEDGE_DSN", DSN)
    monkeypatch.delenv("WILDEDGE_INTEGRATIONS", raising=False)
    monkeypatch.delenv("WILDEDGE_HUBS", raising=False)
    with (
        patch("wildedge.client.detect_device"),
        patch("wildedge.client.start_sampler"),
        patch("wildedge.client.Consumer"),
        patch("urllib.request.urlopen") as mock,
    ):
        yield mock


def response(config, revision=REVISION):
    return io.BytesIO(json.dumps({"config": config, "updated_at": revision}).encode())


@pytest.fixture
def schema():
    return {
        "type": "object",
        "x-wildedge": {"updated_at": REVISION},
        "properties": {
            "benchmark_params": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "delay_seconds": {"type": "integer", "minimum": 0, "maximum": 10},
                    "steps": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["a", "b"]},
                    },
                    "model": {"type": "object"},
                },
                "required": ["delay_seconds"],
                "default": {
                    "enabled": True,
                    "delay_seconds": 2,
                    "steps": ["a"],
                    "model": {"size": "tiny"},
                },
                "additionalProperties": False,
            },
        },
        "required": ["benchmark_params"],
    }


@pytest.mark.parametrize(
    ("bundled_revision", "size"), [(REVISION, "tiny"), ("older", "small")]
)
def test_full_config_wins_online_and_preserves_offline_defaults(
    urlopen, schema, bundled_revision: str, size: str
) -> None:
    schema["x-wildedge"]["updated_at"] = bundled_revision
    defaults = schema["properties"]["benchmark_params"]["default"]
    defaults["model"]["size"] = size
    client = wildedge.WildEdge(dsn=DSN)
    client.set_config_schema(schema)

    published = {
        "benchmark_params": {
            "enabled": False,
            "delay_seconds": 0,
            "steps": [],
            "model": {"size": "large", "provider": "local"},
        }
    }
    urlopen.side_effect = [response(published), OSError("offline")]

    assert client.get_config(strict=True) == published
    assert client.get_config() == {"benchmark_params": defaults}
    assert client.get_config(defaults_only=True) == {"benchmark_params": defaults}
    assert urlopen.call_count == 2


def test_partial_response_fills_missing_fields_without_sending_secret(
    urlopen, schema, caplog
):
    wildedge.set_config_schema(json.dumps(schema))
    urlopen.return_value = response(
        {
            "benchmark_params": {
                "enabled": False,
                "steps": [],
                "model": {"provider": "local"},
            }
        },
        "newer",
    )
    with caplog.at_level("DEBUG", logger="wildedge"):
        params = wildedge.get_config(strict=True)["benchmark_params"]
    assert params == {
        "enabled": False,
        "delay_seconds": 2,
        "steps": [],
        "model": {"size": "tiny", "provider": "local"},
    }
    assert "revisions differ" in caplog.text
    urlopen.assert_called_once()
    request = urlopen.call_args.args[0]
    assert request.full_url == f"{HOST}/api/sdk-configs/{KEY}"
    assert request.get_method() == "GET"
    assert dict(request.header_items()) == {"User-agent": constants.SDK_VERSION}
    assert urlopen.call_args.kwargs == {"timeout": 5}


def test_defaults_are_independent_of_caller_and_previous_responses(urlopen, schema):
    client = wildedge.init(dsn=DSN)
    client.set_config_schema(schema)
    original = client.get_config(defaults_only=True)
    schema["properties"]["benchmark_params"]["default"].clear()
    wildedge.get_config(defaults_only=True)["benchmark_params"].clear()
    urlopen.assert_not_called()
    urlopen.side_effect = [
        response({"benchmark_params": {"delay_seconds": 0.0}}),
        response({}),
        response({"benchmark_params": {}}),
    ]
    delay = client.get_config()["benchmark_params"]["delay_seconds"]
    assert type(delay) is int
    assert delay == 0
    client.get_config(strict=True)["benchmark_params"]["steps"].clear()
    assert wildedge.get_config() == original
    assert client.get_config(defaults_only=True, strict=True) == original
    assert urlopen.call_count == 3


def test_same_response_can_pass_one_local_schema_and_fail_another(urlopen, schema):
    current = wildedge.WildEdge(dsn=DSN)
    current.set_config_schema(schema)
    older = wildedge.WildEdge(dsn=DSN)
    params = schema["properties"]["benchmark_params"]
    params["properties"]["delay_seconds"] = {"type": "string"}
    params["default"]["delay_seconds"] = "local"
    older.set_config_schema(schema)

    published = {"benchmark_params": {"delay_seconds": 5}}
    urlopen.side_effect = [response(published), response(published)]
    assert current.get_config(strict=True)["benchmark_params"]["delay_seconds"] == 5
    with pytest.raises(
        wildedge.ConfigError,
        match=r"^\$\.benchmark_params\.delay_seconds: expected string$",
    ):
        older.get_config(strict=True)
    assert older.get_config(defaults_only=True) == {
        "benchmark_params": params["default"]
    }


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"delay_seconds": None}, ".delay_seconds: expected integer"),
        ({"delay_seconds": True}, ".delay_seconds: expected integer"),
        ({"delay_seconds": 2.5}, ".delay_seconds: expected integer"),
        ({"delay_seconds": -1}, ".delay_seconds: below minimum"),
        ({"delay_seconds": 11}, ".delay_seconds: above maximum"),
        ({"steps": ["a", False]}, ".steps[1]: expected string"),
        ({"steps": ["bad"]}, ".steps[0]: value outside enum"),
        ({"extra": 1}, "['extra']: additional property is forbidden"),
    ],
)
def test_bad_update_rejects_all_overrides_and_next_fetch_recovers(
    urlopen, schema, changes, error
):
    wildedge.set_config_schema(schema)
    bad = {"benchmark_params": {"enabled": False, **changes}}
    good = {"benchmark_params": {"enabled": False}}
    urlopen.side_effect = [response(bad, "newer"), response(bad), response(good)]
    message = re.escape(f"$.benchmark_params{error}")
    with pytest.raises(wildedge.ConfigError, match=f"^{message}$"):
        wildedge.get_config(strict=True)
    defaults = wildedge.get_config(defaults_only=True)
    assert wildedge.get_config() == defaults
    assert defaults["benchmark_params"]["enabled"] is True
    assert wildedge.get_config(strict=True)["benchmark_params"]["enabled"] is False


@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ({"type": "number"}, 0.5, True),
        ({"type": "boolean"}, True, 1),
        ({"type": "string", "minLength": 2}, "ab", "a"),
        ({"type": "string", "maxLength": 2}, "ab", "abc"),
        ({"type": "object", "required": ["a"]}, {"a": 1}, {}),
        ({"type": "null"}, None, False),
    ],
)
def test_field_rules(urlopen, field, valid, invalid):
    wildedge.set_config_schema({"type": "object", "properties": {"x": field}})
    urlopen.side_effect = [response({"x": valid}), response({"x": invalid})]
    assert wildedge.get_config(strict=True) == {"x": valid}
    with pytest.raises(wildedge.ConfigError, match=r"^\$\.x"):
        wildedge.get_config(strict=True)


def test_invalid_defaults_leave_previous_schema_installed(urlopen, schema):
    wildedge.set_config_schema(schema)
    schema["properties"]["benchmark_params"]["default"]["delay_seconds"] = -1
    with pytest.raises(
        wildedge.ConfigError,
        match=r"^\$\.benchmark_params\.delay_seconds: below minimum$",
    ):
        wildedge.set_config_schema(schema)
    assert (
        wildedge.get_config(defaults_only=True)["benchmark_params"]["delay_seconds"]
        == 2
    )
    urlopen.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        "invalid",
        "[]",
        None,
        {"type": "string"},
        {"type": ["object"]},
        {"properties": {"x": False}},
        {"properties": {"x": {"type": "integer", "minimum": "1"}}},
        {"properties": {"x": {"type": "string", "enum": []}}},
        {"required": ["missing"]},
        {"additionalProperties": {}},
        {"$ref": "external"},
        {"value": float("nan")},
    ],
)
def test_rejects_invalid_schemas(urlopen, bad):
    with pytest.raises(wildedge.ConfigError):
        wildedge.set_config_schema(
            {"type": "object", **bad} if isinstance(bad, dict) else bad
        )
    urlopen.assert_not_called()


def test_rejects_defaults_too_deep_to_copy(urlopen):
    depth = sys.getrecursionlimit() * 3 // 4
    nested = "[" * depth + "]" * depth
    schema = (
        '{"type":"object","properties":{"a":{"type":"array","default":' + nested + "}}}"
    )
    with pytest.raises(wildedge.ConfigError):
        wildedge.set_config_schema(schema)
    urlopen.assert_not_called()


def test_empty_schema_accepts_arbitrary_settings(urlopen):
    wildedge.set_config_schema({})
    data = {"free": [1, False, None, {"x": "hello"}]}
    urlopen.return_value = response(data)
    assert wildedge.get_config(strict=True) == data


@pytest.mark.parametrize(
    "bad",
    [
        b"oops",
        b"[]",
        b"{}",
        b'{"config":[]}',
        b'{"config":{"x":NaN}}',
        b'{"config":{"x":1e999}}',
        TimeoutError(),
        HTTPError("", 404, "", {}, None),
    ],
)
def test_fetch_errors_even_with_empty_schema(urlopen, bad):
    if isinstance(bad, bytes):
        urlopen.side_effect = [io.BytesIO(bad), io.BytesIO(bad)]
    else:
        urlopen.side_effect = bad
    with pytest.raises(wildedge.ConfigError):
        wildedge.get_config(strict=True)
    assert wildedge.get_config() == {}


@pytest.mark.parametrize(
    "dsn",
    ["", "https://secret@ingest.example/old-key", f"ftp://secret@example.org/{KEY}"],
)
def test_unusable_dsn_skips_network(urlopen, monkeypatch, schema, dsn):
    monkeypatch.setenv("WILDEDGE_DSN", dsn)
    with patch("wildedge.defaults._client_from_env") as create:
        assert wildedge.get_config(defaults_only=True) == {}
        create.assert_not_called()
    wildedge.set_config_schema(schema)
    assert wildedge.get_config() == wildedge.get_config(defaults_only=True)
    with pytest.raises(wildedge.ConfigError):
        wildedge.get_config(strict=True)
    urlopen.assert_not_called()
