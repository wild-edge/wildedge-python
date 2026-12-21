"""Schema-derived dictionary completions without runtime models."""

import json
import runpy

import pytest

import wildedge
from wildedge import cli
from wildedge.config_hints import generate_config_hints


def test_cli_hints_preserve_plain_get_config(tmp_path, capsys, monkeypatch):
    schema = {
        "type": "object",
        "properties": {
            "benchmark_params": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "steps": {"type": "array", "items": {"type": "string"}},
                    "mode": {"type": "string", "enum": ["fast", "slow"]},
                },
                "required": ["enabled"],
                "default": {"enabled": False, "steps": ["test"], "extra": 3},
            }
        },
    }
    source = tmp_path / "schema.json"
    source.write_text(json.dumps(schema), encoding="utf-8")
    assert cli.main(["config-hints", str(source)]) == 0
    code = capsys.readouterr().out
    assert "'enabled': bool" in code
    assert "'steps': t.NotRequired[list[str]]" in code
    assert "'mode': t.NotRequired[t.Literal['fast', 'slow']]" in code
    assert "'extra': t.NotRequired[t.Any]" in code

    module = tmp_path / "config_hints.py"
    module.write_text(code, encoding="utf-8")
    namespace = runpy.run_path(str(module))
    assert namespace["get_config"] is wildedge.get_config
    assert "_Config1" not in namespace
    monkeypatch.delenv("WILDEDGE_DSN", raising=False)
    wildedge.set_config_schema(schema)
    result = namespace["get_config"](offline_only=True)
    assert type(result) is dict
    assert result["benchmark_params"]["steps"] == ["test"]


def test_hints_for_array_items_ignore_defaults_and_escape_field_names():
    key = "a'b\nkey"
    code = generate_config_hints(
        {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {key: {"type": "number"}},
                    },
                    "default": [{key: 1}],
                },
            },
        }
    )
    compile(code, "<config_hints>", "exec")
    assert f"{key!a}: float" in code
    assert "total=False" in code
    assert "'rows': list[_Config1]" in code


def test_empty_schema_hints_allow_any_dictionary():
    assert "-> dict[str, t.Any]" in generate_config_hints({})


@pytest.mark.parametrize(
    "source", ["invalid JSON", '{"type":"object","required":["missing"]}']
)
def test_cli_rejects_bad_schema_without_generating_hints(tmp_path, capsys, source):
    path = tmp_path / "schema.json"
    path.write_text(source, encoding="utf-8")
    assert cli.main(["config-hints", str(path)]) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "Cannot generate config hints" in output.err
