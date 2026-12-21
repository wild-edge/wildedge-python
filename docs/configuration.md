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

Set `WILDEDGE_DSN` or call `wildedge.init(dsn=...)` first. Use a project DSN
ending in a project key UUID. The SDK fetches `/api/sdk-configs/<uuid>` on
the DSN host with a five-second timeout and omits the ingestion secret.
Anyone with the URL can read the settings. Keep secrets out of published values.

Pass the dashboard's downloaded JSON Schema as a dictionary or JSON string.
For example, the following schema supplies two defaults for a camera app.

```python
import wildedge

wildedge.set_config_schema({
    "type": "object",
    "properties": {
        "detection": {
            "type": "object",
            "properties": {
                "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                "min_confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "default": {"max_results": 3, "min_confidence": 0.8},
        },
    },
    "additionalProperties": False,
})

defaults = wildedge.get_config(offline_only=True)
settings = wildedge.get_config()

# This app applies published camera fields over its own defaults.
detection = defaults["detection"] | settings.get("detection", {})
limit = detection["max_results"]
```

Both `wildedge.get_config()` and `client.get_config()` return `dict[str, Any]`.
Keys are strings and values depend on the project's schema.

Each online call validates the response's `config` object as received.
If the server publishes only `{"detection": {"max_results": 5}}`, that is
the entire result. An empty published object returns `{}` when the schema
allows it. The example above uses Python's dictionary union operator to
keep the local confidence threshold of `0.8`. Your app can choose its own
policy for missing fields.

If a required field is missing or the server sends an invalid value such
as a limit of `50`, the SDK rejects the whole response. By default, a
failed fetch or validation returns the bundled defaults. Without a DSN,
the SDK returns the defaults locally.

`get_config(offline_only=True)` skips the network and returns a fresh copy
of the bundled defaults. The camera limit is always `3` in this mode, even
after a successful fetch returned `5`. Before you register a schema, the
defaults are `{}`. Keep the dictionary returned by `get_config()` if you
want to reuse fetched settings without another request.

Use `strict=True` to handle failures in your app. Fetch and validation
failures raise `wildedge.ConfigError`. A validation error includes the
failing path, such as `$.detection.max_results`.

```python
try:
    settings = wildedge.get_config(strict=True)
except wildedge.ConfigError as error:
    print(error)
    settings = wildedge.get_config(offline_only=True)
```

### Dictionary key hints

For editor completions and static checks, generate a Python module from
the same schema file that you bundle with your app. This runs offline.

```bash
wildedge config-hints schema.json > config_hints.py
```

```python
from pathlib import Path

import wildedge
from config_hints import get_config

wildedge.set_config_schema(Path("schema.json").read_text(encoding="utf-8"))
settings = get_config()
if "detection" in settings and "max_results" in settings["detection"]:
    limit = settings["detection"]["max_results"]  # int
```

The generated module exposes dictionary keys and value types to editors
through `TypedDict` under `TYPE_CHECKING`. At runtime it imports the original
`wildedge.get_config` function and returns ordinary dictionaries. Regenerate
the module when you change the bundled schema. Remote updates alone never
change the hints.

Only keys listed in `required` are guaranteed within their object. Keys
with defaults can still be absent online. When targeting Python 3.10, type checkers
treat all keys in a group with mixed optional and required keys as optional.
Keys that appear only in defaults have type `Any`. Declare their types in
`properties` to validate remote changes.

### Keeping remote changes compatible

The public endpoint returns values. The app validates them against its own
bundled schema. A newer revision can still be compatible. Removed optional
fields disappear from the result. A single incompatible value rejects the entire update.
For example, if the dashboard changes a limit from an integer to a string,
older clients keep their local defaults when they receive that string.

Give each setting the app relies on a default and a declared type. Set
`additionalProperties` to `false` on each object where unexpected keys should
reject an update. Use numeric bounds for counts and delays and string enums
for supported operations. A type check alone will accept a negative integer
or an unknown operation name.

### Supported schema rules

The SDK uses the standard library to check the dashboard's portable subset
of JSON Schema Draft 2020-12. The initial schema is `{}`, which accepts any
config object. Use `set_config_schema({})` to restore this behavior.

| Type | Supported constraints |
|---|---|
| Object | `properties`, `required`, boolean `additionalProperties` |
| Array | `items` |
| Number and integer | `minimum`, `maximum` |
| String | `enum`, `minLength`, `maxLength` |
| Boolean and null | Type check |

Use one type per field and up to 16 levels of nesting. Put `default` on
top-level fields, including a complete default object for each group.
Defaults must satisfy all required fields. Unsupported keywords and invalid
defaults raise `wildedge.ConfigError` when you install the schema, leaving
the previous settings intact. The SDK checks every response even when
its `updated_at` matches the schema's `x-wildedge.updated_at`.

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
