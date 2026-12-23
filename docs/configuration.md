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
string. Both functions also work on individual `WildEdge` clients.

```python
from pathlib import Path

import wildedge

wildedge.set_config_schema(Path("schema.json").read_text(encoding="utf-8"))
settings = wildedge.get_config()
if not wildedge.is_remote_config_valid:
    print("Using bundled defaults")
```

`get_config()` returns a dictionary. To check its source, read
`wildedge.is_remote_config_valid` after the call. It starts as `False` and
is `True` only when the latest call fetched and validated remote settings,
even if they match the defaults. Installing a new schema resets it to `False`.

The module attribute follows the current default client. Read it through
`wildedge` each time because `from wildedge import is_remote_config_valid`
captures the value at import time. For an individual client, check
`client.is_remote_config_valid`. Calls sharing a client share its latest
status. Reading the flag never starts a client or makes a request.

Each online call fetches `/api/sdk-configs/<project-key-uuid>` on the DSN
host with a five-second timeout. The request omits the ingestion secret.
Anyone with the URL can read the settings, so keep secrets out of them.

The server returns the full current config in `config`, alongside `updated_at`.
It combines the published schema defaults with remote overrides. Objects
merge recursively. An override replaces an entire array or scalar value.

For example, the published default for `detection` is
`{"max_results": 3, "min_confidence": 0.8}`. With only `max_results` overridden
to `5`, a successful fetch sets `is_remote_config_valid` to `True` and gives
you this `settings` dictionary.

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
unavailable, or the device has no internet access, `get_config()` automatically
returns the bundled defaults and sets the flag to `False`. If any field fails
validation, the SDK discards the entire response, logs the field path and
returns the same fallback. Without a registered schema, the defaults are `{}`.

Choose defaults that work on first launch. The SDK never caches remote
settings, and the next call to `get_config()` tries to fetch them again.

Use `get_config(defaults_only=True)` to skip the request. This returns the
bundled defaults and sets the flag to `False`.

### Upgrading from 0.4.0

In 0.4.0, if someone accidentally published an invalid remote config,
`get_config(strict=True)` raised `wildedge.ConfigError`. An app that didn't
catch the exception could crash on its next config read.

To prevent that crash, 0.4.1 removed strict mode from `wildedge.get_config()`
and `WildEdge.get_config()`. When a fetch or validation fails, the SDK logs
a warning and returns the bundled defaults, even with `strict=True`.

Existing dictionary access continues to work. Remove the `strict` argument
and check `wildedge.is_remote_config_valid` where you previously caught
`wildedge.ConfigError`.
For compatibility, the SDK still accepts the deprecated keyword. Passing
either `True` or `False` logs a warning once per client and leaves the result
unchanged.

### Schema and editor hints

The SDK checks the dashboard's portable JSON Schema Draft 2020-12 subset.
Use one type per field, up to 16 levels deep. Put `default` on top-level
fields, including the complete default object for each group.

If the schema or its defaults are invalid, `set_config_schema()` logs a
warning and keeps the last successfully registered schema and defaults.
If the first registration fails, `get_config()` skips the request and returns
`{}` with the flag set to `False` until you register a valid schema.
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
`from config_hints import get_config`. The command exits with an error for an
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
