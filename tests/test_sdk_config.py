"""Public SDK Configs API and dashboard schema compatibility."""

import io
import json
import re
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

import wildedge

KEY = "4cc25bbb-ef10-4d74-b143-a123456789ab"
DSN = f"https://ingest-secret@ingest.example:8443/{KEY}"
DEFAULTS = {"detection": {"max_results": 3, "min_confidence": 0.8}}
SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "detection": {
            "type": "object",
            "properties": {
                "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                "min_confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "default": DEFAULTS["detection"],
        }
    },
    "additionalProperties": False,
    "x-wildedge": {"updated_at": "2026-10-01T10:00:00Z"},
}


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


def response(config, updated_at="2026-10-01T10:00:00Z"):
    return io.BytesIO(json.dumps({"config": config, "updated_at": updated_at}).encode())


def test_module_api_from_environment(urlopen, caplog):
    wildedge.set_config_schema(json.dumps(SCHEMA))
    assert wildedge.get_config(offline_only=True) == DEFAULTS
    urlopen.assert_not_called()

    urlopen.return_value = response({"detection": {"max_results": 5}}, "later")
    with caplog.at_level("DEBUG", logger="wildedge"):
        settings = wildedge.get_config()
    assert "revisions differ" in caplog.text
    assert settings == {"detection": {"max_results": 5}}
    settings["detection"]["max_results"] = 100
    assert wildedge.get_config(offline_only=True) == DEFAULTS
    urlopen.assert_called_once_with(
        f"https://ingest.example:8443/api/sdk-configs/{KEY}", timeout=5
    )


def test_offline_only_without_schema_skips_client_initialization(urlopen):
    with patch("wildedge.defaults._client_from_env") as create_client:
        assert wildedge.get_config(offline_only=True) == {}
        create_client.assert_not_called()
    urlopen.assert_not_called()


def test_offline_only_always_returns_fresh_defaults_after_a_fetch(urlopen):
    client = wildedge.init(dsn=DSN)
    client.set_config_schema(SCHEMA)
    assert wildedge.get_config(offline_only=True) == DEFAULTS
    urlopen.assert_not_called()

    urlopen.return_value = response({"detection": {"max_results": 5}})
    current = wildedge.get_config(strict=True)
    assert current["detection"]["max_results"] == 5

    defaults = wildedge.get_config(offline_only=True)
    assert defaults == DEFAULTS
    defaults["detection"].clear()
    assert client.get_config(offline_only=True) == DEFAULTS
    assert client.get_config(offline_only=True, strict=True) == DEFAULTS
    assert current["detection"]["max_results"] == 5
    urlopen.assert_called_once()


def test_each_fetch_returns_only_published_fields(urlopen):
    client = wildedge.init(dsn=DSN)
    wildedge.set_config_schema(SCHEMA)
    urlopen.side_effect = [
        response({"detection": {"max_results": 5}}),
        response({"detection": {"min_confidence": 0.9}}),
        response({"detection": {}}),
        response({}),
    ]
    assert client.get_config() == {"detection": {"max_results": 5}}
    assert wildedge.get_config(offline_only=False) == {
        "detection": {"min_confidence": 0.9}
    }
    assert client.get_config() == {"detection": {}}
    assert client.get_config(strict=True) == {}
    assert client.get_config(offline_only=True) == DEFAULTS
    assert urlopen.call_count == 4


@pytest.mark.parametrize(
    ("published", "missing"),
    [
        ({}, "$.detection"),
        ({"detection": {"max_results": 5}}, "$.detection.min_confidence"),
    ],
)
def test_local_defaults_cannot_mask_missing_required_fields(
    urlopen, published, missing
):
    schema = json.loads(json.dumps(SCHEMA))
    schema["required"] = ["detection"]
    schema["properties"]["detection"]["required"] = ["min_confidence"]
    wildedge.set_config_schema(schema)
    urlopen.side_effect = [response(published), response(published)]

    with pytest.raises(
        wildedge.ConfigError, match=rf"^{re.escape(missing)}: required field missing$"
    ):
        wildedge.get_config(strict=True)

    assert wildedge.get_config() == DEFAULTS
    assert wildedge.get_config(offline_only=True) == DEFAULTS


def test_empty_schema_and_client_isolation(urlopen):
    data = {"free": [1, False, None, {"x": "hello"}]}
    first = wildedge.WildEdge(dsn=DSN)
    second = wildedge.WildEdge(dsn=DSN)
    first.set_config_schema({})
    urlopen.return_value = response(data)
    assert first.get_config() == data
    assert second.get_config(offline_only=True) == {}
    first.set_config_schema(SCHEMA)
    assert first.get_config(offline_only=True) == DEFAULTS


def test_schema_and_settings_are_defensively_copied(urlopen):
    schema = json.loads(json.dumps(SCHEMA))
    wildedge.set_config_schema(schema)
    schema["properties"]["detection"]["default"].clear()
    wildedge.get_config(offline_only=True)["detection"].clear()
    assert wildedge.get_config(offline_only=True) == DEFAULTS
    urlopen.assert_not_called()


@pytest.mark.parametrize(
    "override",
    [
        {"detection": None},
        {"detection": {"max_results": True}},
        {"detection": {"max_results": 0}},
        {"detection": {"max_results": 3.5}},
        {"detection": {"min_confidence": False}},
        {"detection": {"min_confidence": 1.1}},
        {"unknown": "secret-value"},
    ],
)
def test_invalid_override_rejected_even_with_matching_revision(
    urlopen, override, caplog
):
    wildedge.set_config_schema(SCHEMA)
    urlopen.side_effect = [response(override), response(override)]
    with caplog.at_level("WARNING", logger="wildedge"):
        assert wildedge.get_config() == DEFAULTS
    assert "using bundled defaults" in caplog.text
    assert "secret-value" not in caplog.text
    with pytest.raises(wildedge.ConfigError, match=r"^\$"):
        wildedge.get_config(strict=True)


def test_strict_error_identifies_invalid_field(urlopen):
    wildedge.set_config_schema(SCHEMA)
    urlopen.return_value = response({"detection": {"max_results": 11}})
    with pytest.raises(
        wildedge.ConfigError, match=r"\$.detection.max_results: above maximum"
    ):
        wildedge.get_config(strict=True)


@pytest.fixture
def benchmark_schema():
    return {
        "type": "object",
        "x-wildedge": {"updated_at": "2026-10-01T10:00:00Z"},
        "properties": {
            "benchmark_params": {
                "type": "object",
                "default": {
                    "benchmark_enabled": False,
                    "delay_seconds": 2,
                    "benchmark_steps": ["speech_to_text", "text_to_tool"],
                },
                "properties": {
                    "benchmark_enabled": {"type": "boolean"},
                    "delay_seconds": {"type": "integer", "minimum": 0},
                    "benchmark_steps": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["speech_to_text", "text_to_tool"],
                        },
                    },
                },
                "additionalProperties": False,
            },
        },
    }


def test_same_remote_config_can_pass_one_local_schema_and_fail_another(
    urlopen, benchmark_schema
):
    current_app = wildedge.WildEdge(dsn=DSN)
    current_app.set_config_schema(benchmark_schema)

    older_app = wildedge.WildEdge(dsn=DSN)
    benchmark_schema["x-wildedge"]["updated_at"] = "2026-09-01T10:00:00Z"
    params = benchmark_schema["properties"]["benchmark_params"]
    params["properties"]["delay_seconds"] = {"type": "string"}
    params["default"]["delay_seconds"] = "local"
    older_app.set_config_schema(benchmark_schema)

    published = {"benchmark_params": {"benchmark_enabled": True, "delay_seconds": 2}}
    urlopen.side_effect = [response(published), response(published)]
    accepted = current_app.get_config(strict=True)
    assert accepted == published

    with pytest.raises(
        wildedge.ConfigError,
        match=r"^\$\.benchmark_params\.delay_seconds: expected string$",
    ):
        older_app.get_config(strict=True)

    assert older_app.get_config(offline_only=True) == {
        "benchmark_params": params["default"]
    }
    assert (
        current_app.get_config(offline_only=True)["benchmark_params"]["delay_seconds"]
        == 2
    )
    assert urlopen.call_count == 2


@pytest.mark.parametrize(
    ("changed", "error"),
    [
        pytest.param(
            {"delay_seconds": "fast"},
            ".delay_seconds: expected integer",
            id="changed-type",
        ),
        pytest.param(
            {"delay_seconds": -1}, ".delay_seconds: below minimum", id="negative-delay"
        ),
        pytest.param(
            {"benchmark_steps": ["speech_to_text", False]},
            ".benchmark_steps[1]: expected string",
            id="invalid-step-type",
        ),
        pytest.param(
            {"benchmark_steps": ["unknown"]},
            ".benchmark_steps[0]: value outside enum",
            id="unsupported-step",
        ),
        pytest.param(
            {"new_option": True},
            "['new_option']: additional property is forbidden",
            id="unexpected-key",
        ),
    ],
)
def test_incompatible_revision_restores_all_local_defaults(
    urlopen, benchmark_schema, changed, error
):
    wildedge.set_config_schema(benchmark_schema)
    defaults = benchmark_schema["properties"]["benchmark_params"]["default"]
    newer = "2026-10-02T10:00:00Z"
    incompatible = {"benchmark_params": {"benchmark_enabled": True, **changed}}
    urlopen.side_effect = [
        response({"benchmark_params": {"delay_seconds": 5}}, newer),
        response(incompatible, newer),
        response(incompatible, newer),
        response({"benchmark_params": {"benchmark_enabled": True}}, newer),
    ]
    assert wildedge.get_config(strict=True)["benchmark_params"]["delay_seconds"] == 5

    message = re.escape(f"$.benchmark_params{error}")
    with pytest.raises(wildedge.ConfigError, match=f"^{message}$"):
        wildedge.get_config(strict=True)

    expected = {"benchmark_params": defaults}
    assert wildedge.get_config(offline_only=True) == expected
    assert wildedge.get_config() == expected
    assert wildedge.get_config(strict=True) == {
        "benchmark_params": {"benchmark_enabled": True}
    }


def test_invalid_bundled_default_fails_before_any_request(urlopen, benchmark_schema):
    benchmark_schema["properties"]["benchmark_params"]["default"]["delay_seconds"] = -1

    with pytest.raises(
        wildedge.ConfigError,
        match=r"^\$\.benchmark_params\.delay_seconds: below minimum$",
    ):
        wildedge.set_config_schema(benchmark_schema)

    urlopen.assert_not_called()


def test_integer_settings_are_safe_to_use_as_python_counts(urlopen):
    wildedge.set_config_schema(
        {
            "type": "object",
            "properties": {
                "counts": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "default": [1.0],
                }
            },
        }
    )
    urlopen.return_value = response({"counts": [2.0]})
    assert type(wildedge.get_config(offline_only=True)["counts"][0]) is int
    assert type(wildedge.get_config(strict=True)["counts"][0]) is int


@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ({"type": "array", "items": {"type": "integer"}}, [1, 2.0], [1, True]),
        ({"type": "string", "enum": ["fast", "slow"]}, "fast", "medium"),
        ({"type": "string", "minLength": 2}, "ab", "a"),
        ({"type": "string", "maxLength": 2}, "ab", "abc"),
        ({"type": "object", "required": ["a"]}, {"a": 1}, {}),
        ({"type": "boolean"}, True, 1),
        ({"type": "null"}, None, False),
    ],
)
def test_field_rules(urlopen, field, valid, invalid):
    wildedge.set_config_schema({"type": "object", "properties": {"x": field}})
    urlopen.side_effect = [response({"x": valid}), response({"x": invalid})]
    assert wildedge.get_config(strict=True) == {"x": valid}
    assert wildedge.get_config() == {}


@pytest.mark.parametrize(
    "schema",
    [
        "bad JSON",
        "[]",
        {"type": "object", "required": ["missing"]},
        {"type": "object", "additionalProperties": {}},
        {"type": "object", "properties": {"x": {"type": "integer", "default": False}}},
        {"type": "object", "properties": {"x": {"type": "string", "pattern": "x"}}},
        {"type": "object", "properties": {"x": {"type": "string", "enum": []}}},
        {"type": "object", "properties": {"x": {"type": "integer", "minimum": "1"}}},
        {"type": "object", "$ref": "https://example.com/schema"},
    ],
)
def test_invalid_schema_leaves_previous_settings_intact(urlopen, schema):
    wildedge.set_config_schema(SCHEMA)
    with pytest.raises(wildedge.ConfigError):
        wildedge.set_config_schema(schema)
    assert wildedge.get_config(offline_only=True) == DEFAULTS
    urlopen.assert_not_called()


@pytest.mark.parametrize(
    "raw",
    [
        b"oops",
        b"[]",
        b"{}",
        b'{"config":[]}',
        b'{"config":{"x":NaN}}',
        b'{"config":{"x":1e999}}',
    ],
)
def test_malformed_responses(urlopen, raw):
    urlopen.side_effect = [io.BytesIO(raw), io.BytesIO(raw)]
    assert wildedge.get_config() == {}
    with pytest.raises(wildedge.ConfigError):
        wildedge.get_config(strict=True)


@pytest.mark.parametrize("error", [TimeoutError(), HTTPError("", 404, "", {}, None)])
def test_network_fallback(urlopen, error):
    wildedge.set_config_schema(SCHEMA)
    urlopen.side_effect = error
    assert wildedge.get_config() == DEFAULTS
    with pytest.raises(wildedge.ConfigError, match="request failed"):
        wildedge.get_config(strict=True)


@pytest.mark.parametrize("dsn", ["", "https://secret@ingest.example/old-key"])
def test_missing_dsn_or_legacy_key(urlopen, monkeypatch, dsn):
    monkeypatch.setenv("WILDEDGE_DSN", dsn)
    wildedge.set_config_schema(SCHEMA)
    assert wildedge.get_config() == DEFAULTS
    with pytest.raises(wildedge.ConfigError):
        wildedge.get_config(strict=True)
    urlopen.assert_not_called()
