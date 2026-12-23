"""Public SDK Configs API and dashboard schema compatibility."""

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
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

    assert client.get_config_with_status() == (published, True)
    assert client.get_config_with_status() == ({"benchmark_params": defaults}, False)
    assert client.get_config_with_status(defaults_only=True) == (
        {"benchmark_params": defaults},
        False,
    )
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
        settings, remote_valid = wildedge.get_config_with_status()
    assert remote_valid is True
    assert settings["benchmark_params"] == {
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
    original, remote_valid = client.get_config_with_status(defaults_only=True)
    assert remote_valid is False
    schema["properties"]["benchmark_params"]["default"].clear()
    local = wildedge.get_config(defaults_only=True)
    local["benchmark_params"].clear()
    urlopen.assert_not_called()
    urlopen.side_effect = [
        response({"benchmark_params": {"delay_seconds": 0.0}}),
        response({}),
        response({"benchmark_params": {}}),
    ]
    settings, remote_valid = client.get_config_with_status()
    assert remote_valid is True
    delay = settings["benchmark_params"]["delay_seconds"]
    assert type(delay) is int
    assert delay == 0
    settings = client.get_config(strict=True)
    settings["benchmark_params"]["steps"].clear()
    assert wildedge.get_config_with_status() == (original, True)
    assert client.get_config(defaults_only=True, strict=True) == original
    assert urlopen.call_count == 3


def test_plain_get_config_preserves_dictionary_api(urlopen):
    client = wildedge.init(dsn=DSN)
    urlopen.side_effect = [response({"enabled": True}), response({"enabled": False})]
    settings = wildedge.get_config()
    assert type(settings) is dict
    assert settings["enabled"] is True
    assert client.get_config()["enabled"] is False
    assert urlopen.call_count == 2


def test_overlapping_reads_pair_status_with_their_own_settings(urlopen, schema):
    client = wildedge.init(dsn=DSN)
    client.set_config_schema(schema)
    defaults = {"benchmark_params": schema["properties"]["benchmark_params"]["default"]}
    first_started = Event()
    resume_first = Event()

    def fetch(*args, **kwargs):
        if not first_started.is_set():
            first_started.set()
            if not resume_first.wait(timeout=5):
                raise TimeoutError
            return response({"benchmark_params": {"enabled": False}})
        return response({"benchmark_params": {"enabled": "invalid"}})

    urlopen.side_effect = fetch
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(wildedge.get_config_with_status)
        try:
            assert first_started.wait(timeout=5)
            second = client.get_config_with_status()
        finally:
            resume_first.set()
        settings, valid = first.result(timeout=5)

    assert valid is True
    assert settings["benchmark_params"]["enabled"] is False
    assert second == (defaults, False)
    assert urlopen.call_count == 2


def test_in_flight_fetch_uses_schema_at_start_of_read(urlopen, schema):
    client = wildedge.WildEdge(dsn=DSN)

    def replace_schema(*args, **kwargs):
        client.set_config_schema(schema)
        return response({"benchmark_params": "old"})

    urlopen.side_effect = replace_schema
    assert client.get_config_with_status() == ({"benchmark_params": "old"}, True)
    defaults = {"benchmark_params": schema["properties"]["benchmark_params"]["default"]}
    assert client.get_config_with_status(defaults_only=True) == (defaults, False)
    urlopen.assert_called_once()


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
    settings, remote_valid = current.get_config_with_status()
    assert remote_valid is True
    assert settings["benchmark_params"]["delay_seconds"] == 5
    assert older.get_config_with_status() == (
        {"benchmark_params": params["default"]},
        False,
    )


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
    urlopen, schema, changes, error, caplog
):
    wildedge.set_config_schema(schema)
    bad = {"benchmark_params": {"enabled": False, **changes}}
    good = {"benchmark_params": {"enabled": False}}
    urlopen.side_effect = [response(bad, "newer"), response(bad), response(good)]
    defaults = {"benchmark_params": schema["properties"]["benchmark_params"]["default"]}
    with caplog.at_level("WARNING", logger="wildedge"):
        fallback, remote_valid = wildedge.get_config_with_status()
    assert remote_valid is False
    assert fallback == defaults
    assert f"$.benchmark_params{error}" in caplog.text
    fallback["benchmark_params"]["steps"].clear()
    assert wildedge.get_config(strict=True) == defaults
    settings, remote_valid = wildedge.get_config_with_status()
    assert remote_valid is True
    assert settings["benchmark_params"]["enabled"] is False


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
    assert wildedge.get_config_with_status() == ({"x": valid}, True)
    assert wildedge.get_config_with_status() == ({}, False)


def test_invalid_defaults_leave_previous_schema_installed(urlopen, schema, caplog):
    wildedge.set_config_schema(schema)
    schema["properties"]["benchmark_params"]["default"]["delay_seconds"] = -1
    with caplog.at_level("WARNING", logger="wildedge"):
        wildedge.set_config_schema(schema)
    assert "$.benchmark_params.delay_seconds: below minimum" in caplog.text
    assert "keeping the previous schema" in caplog.text
    settings, remote_valid = wildedge.get_config_with_status(defaults_only=True)
    assert remote_valid is False
    assert settings["benchmark_params"]["delay_seconds"] == 2
    urlopen.assert_not_called()
    urlopen.return_value = response({"benchmark_params": {"delay_seconds": 4}})
    settings, remote_valid = wildedge.get_config_with_status()
    assert remote_valid is True
    assert settings["benchmark_params"]["delay_seconds"] == 4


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
def test_invalid_first_schema_warns_and_blocks_unchecked_settings(urlopen, bad, caplog):
    with caplog.at_level("WARNING", logger="wildedge"):
        wildedge.set_config_schema(
            {"type": "object", **bad} if isinstance(bad, dict) else bad
        )
    assert "invalid bundled config schema" in caplog.text
    assert "remote config disabled" in caplog.text
    assert wildedge.get_config_with_status() == ({}, False)
    assert wildedge.get_config_with_status(defaults_only=True) == ({}, False)
    urlopen.assert_not_called()


def test_rejects_defaults_too_deep_to_copy(urlopen, caplog):
    depth = sys.getrecursionlimit() * 3 // 4
    nested = "[" * depth + "]" * depth
    schema = (
        '{"type":"object","properties":{"a":{"type":"array","default":' + nested + "}}}"
    )
    with caplog.at_level("WARNING", logger="wildedge"):
        wildedge.set_config_schema(schema)
    assert "invalid bundled config schema" in caplog.text
    assert wildedge.get_config_with_status() == ({}, False)
    urlopen.assert_not_called()


def test_valid_registration_recovers_after_invalid_schema(urlopen, schema):
    client = wildedge.WildEdge(dsn=DSN)
    client.set_config_schema("invalid")
    client.set_config_schema("still invalid")
    assert client.get_config_with_status() == ({}, False)
    urlopen.assert_not_called()
    client.set_config_schema(schema)
    urlopen.return_value = response({})
    defaults = {"benchmark_params": schema["properties"]["benchmark_params"]["default"]}
    assert client.get_config_with_status() == (defaults, True)


@pytest.mark.parametrize("strict", [True, False])
def test_explicit_strict_warns_once_per_client(urlopen, strict, caplog):
    client = wildedge.init(dsn=DSN)
    with caplog.at_level("WARNING", logger="wildedge"):
        assert wildedge.get_config_with_status(defaults_only=True) == ({}, False)
        assert not caplog.records
        assert wildedge.get_config(defaults_only=True, strict=strict) == {}
        assert "'strict' is deprecated" in caplog.text
        assert client.get_config(defaults_only=True, strict=strict) == {}
    assert caplog.text.count("'strict' is deprecated") == 1
    urlopen.assert_not_called()


def test_strict_warns_without_starting_a_client(monkeypatch, caplog):
    monkeypatch.setattr("wildedge.defaults._strict_warned_without_client", False)
    with (
        patch("wildedge.defaults._client_from_env") as create,
        caplog.at_level("WARNING", logger="wildedge"),
    ):
        assert wildedge.get_config_with_status(defaults_only=True) == ({}, False)
        assert not caplog.records
        assert wildedge.get_config(defaults_only=True, strict=True) == {}
        assert "'strict' is deprecated" in caplog.text
        assert "get_config_with_status()" in caplog.text
        assert wildedge.get_config(defaults_only=True, strict=False) == {}
        assert len(caplog.records) == 1
        create.assert_not_called()


def test_empty_schema_accepts_arbitrary_settings(urlopen):
    wildedge.set_config_schema({})
    wildedge.set_config_schema("invalid")
    data = {"free": [1, False, None, {"x": "hello"}]}
    urlopen.return_value = response(data)
    assert wildedge.get_config_with_status() == (data, True)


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
        RuntimeError("unexpected transport error"),
    ],
)
def test_fetch_errors_even_with_empty_schema(urlopen, bad):
    if isinstance(bad, bytes):
        urlopen.side_effect = [io.BytesIO(bad), io.BytesIO(bad)]
    else:
        urlopen.side_effect = bad
    assert wildedge.get_config_with_status() == ({}, False)
    assert wildedge.get_config(strict=True) == {}


@pytest.mark.parametrize(
    "dsn",
    ["", "https://secret@ingest.example/old-key", f"ftp://secret@example.org/{KEY}"],
)
def test_unusable_dsn_skips_network(urlopen, monkeypatch, schema, dsn):
    monkeypatch.setenv("WILDEDGE_DSN", dsn)
    with patch("wildedge.defaults._client_from_env") as create:
        assert wildedge.get_config_with_status(defaults_only=True) == ({}, False)
        create.assert_not_called()
    wildedge.set_config_schema(schema)
    defaults = {"benchmark_params": schema["properties"]["benchmark_params"]["default"]}
    assert wildedge.get_config_with_status() == (defaults, False)
    assert wildedge.get_config(strict=True) == defaults
    urlopen.assert_not_called()


def test_invalid_environment_dsn_does_not_break_config_api(
    urlopen, monkeypatch, caplog
):
    monkeypatch.setenv("WILDEDGE_DSN", "invalid")
    with caplog.at_level("WARNING", logger="wildedge"):
        wildedge.set_config_schema({})
    assert "config client unavailable" in caplog.text
    assert wildedge.get_config() == {}
    assert wildedge.get_config_with_status() == ({}, False)
    urlopen.assert_not_called()


@pytest.mark.parametrize("explicit_init", [False, True])
def test_schema_survives_default_client_initialization_failure(
    urlopen, monkeypatch, explicit_init
):
    monkeypatch.setenv("WILDEDGE_DSN", "invalid")
    wildedge.set_config_schema(
        {"type": "object", "properties": {"limit": {"type": "integer", "default": 5}}}
    )
    defaults = wildedge.get_config(defaults_only=True)
    assert defaults == {"limit": 5}
    defaults.clear()
    assert wildedge.get_config_with_status() == ({"limit": 5}, False)
    urlopen.assert_not_called()

    monkeypatch.setenv("WILDEDGE_DSN", DSN)
    if explicit_init:
        wildedge.init(dsn=DSN)
    urlopen.side_effect = [response({"limit": "bad"}), response({"limit": 7})]
    assert wildedge.get_config_with_status() == ({"limit": 5}, False)
    assert wildedge.get_config_with_status() == ({"limit": 7}, True)
    assert urlopen.call_count == 2


def test_invalid_schema_still_blocks_fetch_after_client_recovery(urlopen, monkeypatch):
    monkeypatch.setenv("WILDEDGE_DSN", "invalid")
    wildedge.set_config_schema("invalid")
    monkeypatch.setenv("WILDEDGE_DSN", DSN)
    assert wildedge.get_config_with_status() == ({}, False)
    urlopen.assert_not_called()


def test_closed_client_returns_defaults_without_fetching(urlopen, schema):
    client = wildedge.WildEdge(dsn=DSN)
    client.set_config_schema(schema)
    client.close()
    defaults = {"benchmark_params": schema["properties"]["benchmark_params"]["default"]}
    assert client.get_config_with_status() == (defaults, False)
    assert client.get_config(strict=True) == defaults
    urlopen.assert_not_called()
