# Configuration

Full reference for all `WildEdge` client parameters. For runtime behavior
(no-DSN mode, strict mode and exit codes, forking servers), see
[Deployment](deployment.md).

## Core

| Parameter | Default | Env var | Description |
|---|---|---|---|
| `dsn` | - | `WILDEDGE_DSN` | `https://<secret>@ingest.wildedge.dev/<key>`. If unset, the client is a no-op. |
| `app_version` | `None` | - | Your app's version string |
| `app_identity` | `<project_key>` | `WILDEDGE_APP_IDENTITY` | Namespace for offline persistence. Set per-app in multi-process workloads |
| `enable_offline_persistence` | `true` | - | Persist unsent events to disk and replay on restart |
| `sampling_interval_s` | `30.0` | `WILDEDGE_SAMPLING_INTERVAL_S` | Seconds between background hardware snapshots. Set to `0` or `None` to disable |

## SDK Configs

Set `WILDEDGE_DSN` or call `wildedge.init(dsn=...)` first. Bundle the JSON
Schema downloaded from the dashboard and register it as a dictionary or JSON
string. The same functions are available on individual `WildEdge` clients.

```python
from pathlib import Path

import wildedge

wildedge.set_config_schema(Path("schema.json").read_text(encoding="utf-8"))
config, is_remote_config_valid = wildedge.get_config_with_status()
if not is_remote_config_valid:
    print("Using bundled defaults")
```

Use `get_config()` when you only need the settings dictionary.
`get_config_with_status()` returns that dictionary and a boolean in one
call. The boolean is `True` when the remote settings passed validation,
even if they match the defaults. Each result carries its own status, so
concurrent calls on the same client cannot overwrite each other's flag.

Each online call fetches `/api/sdk-configs/<project-key-uuid>` on the DSN
host with a five-second timeout. The request omits the ingestion secret.
Anyone with the URL can read the settings, so keep secrets out of them.

The server returns the full current config in `config`, alongside `updated_at`.
It combines the published schema defaults with remote overrides. Objects
merge recursively. An override replaces an entire array or scalar value.

For example, the published default for `detection` is
`{"max_results": 3, "min_confidence": 0.8}`. With only `max_results` overridden
to `5`, a successful fetch sets `is_remote_config_valid` to `True` and gives
you this `config` dictionary.

```json
{"detection": {"max_results": 5, "min_confidence": 0.8}}
```

Even an app bundled with a threshold of `0.6` gets `0.8` online if its schema
accepts the response. The SDK fills only missing keys from bundled defaults
before validating the result. Explicit values such as `false`, `0`, and `null`
take precedence when valid. A different `updated_at` alone does not invalidate
a response.

### Offline fallback

If SDK Configs is disabled on your WildEdge instance, the instance is
unavailable, or the device has no internet access, both functions return
the bundled defaults. `get_config_with_status()` also returns `False`. If any field fails
validation, the SDK discards the entire response, logs the field path and
returns the same fallback. Without a registered schema, the defaults are `{}`.

Choose defaults that work on first launch. The SDK never caches remote
settings, and the next online call tries to fetch them again.

Pass `defaults_only=True` to skip the request. `get_config()` returns the
bundled defaults and `get_config_with_status()` returns `(defaults, False)`.

### Upgrading from 0.4.0

In 0.4.0, if someone accidentally published an invalid remote config,
`get_config(strict=True)` raised `wildedge.ConfigError`. An app that didn't
catch the exception could crash on its next config read.

To prevent that crash, 0.4.1 removed strict mode from `wildedge.get_config()`
and `WildEdge.get_config()`. When a fetch or validation fails, the SDK logs
a warning and returns the bundled defaults, even with `strict=True`.

Existing dictionary access continues to work. Where you previously caught
`wildedge.ConfigError`, call `get_config_with_status()` and check the
returned boolean. For compatibility, `get_config()` still accepts the
deprecated `strict` keyword. Passing
either `True` or `False` logs a warning once per client and leaves the result
unchanged.

### Schema and editor hints

The SDK checks the dashboard's portable JSON Schema Draft 2020-12 subset.
Use one type per field, up to 16 levels deep. Put `default` on top-level
fields, including the complete default object for each group.

If the schema or its defaults are invalid, `set_config_schema()` logs a
warning and keeps the last successfully registered schema and defaults.
If the first registration fails, both functions skip the request until you
register a valid schema. `get_config()` returns `{}` and
`get_config_with_status()` returns `({}, False)`.
Apps that never register a schema or explicitly register `{}` accept any
config object and have empty defaults.

| Type | Supported constraints |
|---|---|
| Object | `properties`, `required`, boolean `additionalProperties` |
| Array | `items` |
| Number and integer | `minimum`, `maximum` |
| String | `enum`, `minLength`, `maxLength` |
| Boolean and null | Type check |

For optional key completions, run
`wildedge config-hints schema.json > config_hints.py` and use
`from config_hints import get_config, get_config_with_status`. Regenerate
older hints to include the new function. The command exits with an error for an
invalid schema, so you can also use it to check schemas in CI. Regenerate
the file when changing the bundled schema.
The hints include defaults and required keys. Declare
each field's type in `properties` to validate it and avoid an `Any` hint.

## Advanced

| Parameter | Default | Env var | Description |
|---|---|---|---|
| `batch_size` | `10` | - | Events per transmission (1-100) |
| `flush_interval_sec` | `60` | - | Max seconds between flushes (1-3600) |
| `max_queue_size` | `200` | - | In-memory buffer limit (10-10000) |
| `max_event_age_sec` | `900` | - | Max age in seconds before an event is dropped |
| `enable_dead_letter_persistence` | `false` | - | Persist dropped batches to disk for later inspection |
| `debug` | `false` | `WILDEDGE_DEBUG` | Log SDK internals to console |

## Attachments

Opt-in upload of raw inference inputs and outputs alongside telemetry. Off by
default, and requires the attachments feature to be enabled on your project.
Bytes are buffered to disk and uploaded in the background via presigned URLs;
event flushes never block on an upload.

| Parameter | Default | Env var | Description |
|---|---|---|---|
| `attachments_enabled` | `false` | `WILDEDGE_ATTACHMENTS_ENABLED` | Enable raw input/output upload |
| `max_attachments_per_inference` | `10` | - | Cap on attachments buffered per inference event |
| `max_attachment_size_bytes` | `10485760` | - | Per-attachment size limit (10 MB); larger ones are dropped |
| `attachment_storage_strategy` | `"file"` | - | `"file"` (bytes on disk) or `"inline"` (small blobs embedded in the record) |
| `attachment_filter` | `None` | - | `Callable[[list[Attachment]], list[Attachment]]` to redact/drop before buffering |
| `attachment_dir` | per `app_identity` | - | Override the local buffer directory |

`attachments_enabled=True` permits uploads of attachments explicitly supplied to
`track_inference(attachments=[...])`. Automatic integrations do not attach raw
inputs or outputs.

See [Track attachments](manual-tracking.md#track-attachments) for usage.

### When ML libraries are imported

`import wildedge` does not import any ML framework or API client. The SDK imports a library only when you use it:

- activating an integration (`wildedge.init(integrations=[...])`, `client.instrument(...)` or `wildedge run`) imports that library;
- registering a model imports the library the model came from, and nothing else. For example, registering a PyTorch model does not import timm (unless it is a 1000-class classifier, for which timm supplies the ImageNet labels), and registering a Keras model does not import TensorFlow.

Which integrations are activated by default is unchanged. `wildedge.init()` activates only the ones you list, while `wildedge run` activates every installed one unless you pass `--integrations`.
