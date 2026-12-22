"""Command-line entry point for WildEdge."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from wildedge import constants
from wildedge.batch import build_batch
from wildedge.client import parse_dsn
from wildedge.config_hints import generate_config_hints
from wildedge.events.span import SpanEvent
from wildedge.hubs.registry import HUBS_BY_NAME, supported_hubs
from wildedge.integrations.registry import (
    INTEGRATIONS_BY_NAME,
    canonical_integration,
    supported_integrations,
)
from wildedge.paths import default_dead_letter_dir, default_pending_queue_dir
from wildedge.platforms import detect_device, get_device_id_path
from wildedge.sdk_config import ConfigError
from wildedge.settings import read_client_env, resolve_app_identity
from wildedge.transmitter import TransmitError, Transmitter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wildedge")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser(
        "run", help="Run a Python program with WildEdge runtime enabled."
    )
    run.add_argument("--dsn", default=None, help="DSN override for this command.")
    run.add_argument(
        "--app-version",
        default=None,
        help="App version to report in device metadata.",
    )
    run.add_argument(
        "--integrations",
        default="all",
        help="Comma-separated framework integrations to enable (llama_cpp, onnx, timm, …). Default: all.",
    )
    run.add_argument(
        "--hubs",
        default="none",
        help="Comma-separated hub trackers to enable (huggingface, torchhub). Default: none.",
    )
    run.add_argument(
        "--sampling-interval",
        type=float,
        default=constants.DEFAULT_SAMPLING_INTERVAL_S,
        help="Hardware sampling interval in seconds. 0 to disable. Default: 30.",
    )
    run.add_argument(
        "--flush-timeout",
        type=float,
        default=constants.DEFAULT_SHUTDOWN_FLUSH_TIMEOUT_SEC,
        help="Flush timeout (seconds) for shutdown.",
    )
    run.add_argument(
        "--attachments",
        action="store_true",
        help="Enable opt-in raw input/output attachment upload (paid feature).",
    )
    run.add_argument(
        "--debug",
        action="store_true",
        help="Enable WildEdge debug logging in child process.",
    )
    run.add_argument(
        "--print-startup-report",
        action="store_true",
        help="Print runtime startup diagnostics before target execution.",
    )
    run.add_argument(
        "--strict-integrations",
        action="store_true",
        help="Fail startup if any requested integration cannot be instrumented.",
    )
    run.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Exit instead of running untracked when bootstrap fails "
            "(120 config error, 122 internal error). Default: warn and run."
        ),
    )
    propagation = run.add_mutually_exclusive_group()
    propagation.add_argument(
        "--propagate",
        dest="propagate",
        action="store_true",
        default=True,
        help="Propagate runtime env vars to nested child processes (default).",
    )
    propagation.add_argument(
        "--no-propagate",
        dest="propagate",
        action="store_false",
        help="Do not propagate runtime env vars to nested child processes.",
    )
    run.add_argument(
        "command_args",
        nargs=argparse.REMAINDER,
        help="Command to run, e.g. -- gunicorn myapp.wsgi:app or -- python app.py",
    )

    doctor = sub.add_parser("doctor", help="Validate local WildEdge runtime readiness.")
    doctor.add_argument(
        "--dsn", default=None, help="DSN to validate (or use WILDEDGE_DSN)."
    )
    doctor.add_argument(
        "--integrations",
        default="all",
        help="Comma-separated framework integrations to validate imports for. Default: all.",
    )
    doctor.add_argument(
        "--hubs",
        default="none",
        help="Comma-separated hub trackers to validate imports for (huggingface, torchhub). Default: none.",
    )
    doctor.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format.",
    )
    doctor.add_argument(
        "--network-check",
        action="store_true",
        help="Attempt TCP reachability check to DSN host:port.",
    )
    doctor.add_argument(
        "--send-test-event",
        action="store_true",
        help="Send one test span event to the ingest endpoint and report the result.",
    )
    doctor.add_argument(
        "--sampling-interval",
        type=float,
        default=constants.DEFAULT_SAMPLING_INTERVAL_S,
        help="Validate intended hardware sampling interval (seconds). 0 to disable.",
    )
    doctor.add_argument(
        "--batch-size",
        type=int,
        default=constants.DEFAULT_BATCH_SIZE,
        help="Validate intended batch size against SDK limits.",
    )
    doctor.add_argument(
        "--flush-interval",
        type=float,
        default=constants.DEFAULT_FLUSH_INTERVAL_SEC,
        help="Validate intended flush interval against SDK limits.",
    )
    doctor.add_argument(
        "--max-queue-size",
        type=int,
        default=constants.DEFAULT_MAX_QUEUE_SIZE,
        help="Validate intended queue size against SDK limits.",
    )
    doctor.add_argument(
        "--max-event-age-sec",
        type=float,
        default=constants.DEFAULT_MAX_EVENT_AGE_SEC,
        help="Validate queued event age cap (seconds).",
    )
    doctor.add_argument(
        "--max-dead-letter-batches",
        type=int,
        default=constants.DEFAULT_MAX_DEAD_LETTER_BATCHES,
        help="Validate dead-letter retention cap (batch files).",
    )
    doctor.add_argument(
        "--offline-queue-dir",
        default=None,
        help="Offline queue persistence directory.",
    )
    doctor.add_argument(
        "--dead-letter-dir",
        default=None,
        help="Dead-letter directory.",
    )
    doctor.add_argument(
        "--app-identity",
        default=None,
        help="Namespace for offline/dead-letter paths (defaults to DSN project key).",
    )
    offline_persistence = doctor.add_mutually_exclusive_group()
    offline_persistence.add_argument(
        "--offline-persistence",
        dest="offline_persistence",
        action="store_true",
        default=constants.DEFAULT_ENABLE_OFFLINE_PERSISTENCE,
        help="Enable offline queue persistence checks.",
    )
    offline_persistence.add_argument(
        "--no-offline-persistence",
        dest="offline_persistence",
        action="store_false",
        help="Disable offline queue persistence checks.",
    )
    dead_letter_persistence = doctor.add_mutually_exclusive_group()
    dead_letter_persistence.add_argument(
        "--dead-letter-persistence",
        dest="dead_letter_persistence",
        action="store_true",
        default=constants.DEFAULT_ENABLE_DEAD_LETTER_PERSISTENCE,
        help="Enable dead-letter persistence checks.",
    )
    dead_letter_persistence.add_argument(
        "--no-dead-letter-persistence",
        dest="dead_letter_persistence",
        action="store_false",
        help="Disable dead-letter persistence checks.",
    )
    hints = sub.add_parser(
        "config-hints", help="Print Python dictionary hints for a bundled SDK schema."
    )
    hints.add_argument("schema", type=Path, help="Local JSON Schema file.")
    return parser


def parse_run_args(tokens: list[str]) -> tuple[str, list[str]]:
    args = list(tokens)
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        raise ValueError(
            "missing command after `wildedge run`; "
            "use: wildedge run -- gunicorn myapp.wsgi:app"
        )
    return args[0], args[1:]


def run_command(parsed: argparse.Namespace) -> int:
    try:
        executable, exec_args = parse_run_args(parsed.command_args)
    except ValueError as exc:
        print(f"wildedge: {exc}", file=sys.stderr)
        return 2

    resolved = shutil.which(executable)
    if resolved is None:
        # If it's an existing file (e.g. a .py script passed directly), run it
        # with the current Python interpreter.
        if Path(executable).is_file():
            exec_args = [executable, *exec_args]
            resolved = sys.executable
        else:
            print(f"wildedge: command not found: {executable!r}", file=sys.stderr)
            return 127

    env = os.environ.copy()
    env[constants.WILDEDGE_AUTOLOAD] = "1"
    if parsed.dsn:
        env[constants.ENV_DSN] = parsed.dsn
    if parsed.app_version:
        env[constants.ENV_APP_VERSION] = parsed.app_version
    if parsed.debug:
        env[constants.ENV_DEBUG] = "1"
    env[constants.ENV_INTEGRATIONS] = parsed.integrations
    env[constants.ENV_HUBS] = parsed.hubs
    env[constants.ENV_SAMPLING_INTERVAL] = str(parsed.sampling_interval)
    env[constants.ENV_FLUSH_TIMEOUT] = str(parsed.flush_timeout)
    if parsed.attachments:
        env[constants.ENV_ATTACHMENTS_ENABLED] = "1"
    env[constants.ENV_PROPAGATE] = "1" if parsed.propagate else "0"
    env[constants.ENV_STRICT_INTEGRATIONS] = "1" if parsed.strict_integrations else "0"
    env[constants.ENV_STRICT] = "1" if parsed.strict else "0"
    env[constants.ENV_PRINT_STARTUP_REPORT] = (
        "1" if parsed.print_startup_report else "0"
    )

    # Prepend the autoload dir to PYTHONPATH so Python's import machinery picks
    # up sitecustomize.py before any user code, wiring in the SDK automatically.
    autoload_dir = str(Path(__file__).parent / "autoload")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{autoload_dir}{os.pathsep}{existing}" if existing else autoload_dir
    )

    # Replace the current process image with the target command.
    # The autoload sitecustomize.py runs inside the new process at startup.
    os.execle(resolved, resolved, *exec_args, env)
    return 0  # unreachable


def integration_list(value: str | None) -> list[str]:
    if not value or value == "all":
        return sorted(supported_integrations())
    return list(
        dict.fromkeys(
            canonical_integration(item.strip())
            for item in value.split(",")
            if item.strip()
        )
    )


def hub_list(value: str | None) -> list[str]:
    if not value or value == "none":
        return []
    if value == "all":
        return sorted(supported_hubs())
    return [item.strip() for item in value.split(",") if item.strip()]


def check_writable_dir(path: Path) -> tuple[bool, str]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".wildedge_doctor_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True, str(path)
    except Exception as exc:
        return False, f"{path} ({exc})"


def validate_runtime_config(parsed: argparse.Namespace) -> tuple[bool, str]:
    if not (constants.BATCH_SIZE_MIN <= parsed.batch_size <= constants.BATCH_SIZE_MAX):
        return False, "batch_size out of range"
    if not (
        constants.FLUSH_INTERVAL_MIN
        <= parsed.flush_interval
        <= constants.FLUSH_INTERVAL_MAX
    ):
        return False, "flush_interval out of range"
    if not (
        constants.MAX_QUEUE_SIZE_MIN
        <= parsed.max_queue_size
        <= constants.MAX_QUEUE_SIZE_MAX
    ):
        return False, "max_queue_size out of range"
    if parsed.max_event_age_sec <= 0:
        return False, "max_event_age_sec must be > 0"
    if parsed.max_dead_letter_batches < 0:
        return False, "max_dead_letter_batches must be >= 0"
    if parsed.sampling_interval < 0:
        return False, "sampling_interval must be >= 0 (0 = disabled)"
    return True, "OK"


def ingest_round_trip(dsn: str) -> tuple[bool, str]:
    """Send one minimal span event through the real pipeline; (ok, detail)."""
    api_key, host_url, _ = parse_dsn(dsn)
    event = SpanEvent(kind="eval", name="doctor", duration_ms=0, status="ok")
    batch = build_batch(
        device=detect_device(api_key, None),
        models={},
        events=[event.to_dict()],
        session_id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
    )
    try:
        response = Transmitter(api_key=api_key, host=host_url).send(batch)
    except TransmitError as exc:
        return False, str(exc)
    if response.status == "accepted" and response.events_accepted >= 1:
        return True, f"accepted (batch {response.batch_id})"
    return False, (
        f"{response.status} (accepted={response.events_accepted}, "
        f"rejected={response.events_rejected})"
    )


def environment_report() -> dict:
    autoload_dir = str(Path(__file__).parent / "autoload")
    pythonpath = os.environ.get("PYTHONPATH", "")
    return {
        "dsn_set": bool(os.environ.get(constants.ENV_DSN)),
        "autoload_env": os.environ.get(constants.WILDEDGE_AUTOLOAD, ""),
        "autoload_on_pythonpath": autoload_dir in pythonpath.split(os.pathsep),
        "integrations": os.environ.get(constants.ENV_INTEGRATIONS, ""),
        "hubs": os.environ.get(constants.ENV_HUBS, ""),
        "strict": os.environ.get(constants.ENV_STRICT, ""),
        "strict_integrations": os.environ.get(constants.ENV_STRICT_INTEGRATIONS, ""),
        "propagate": os.environ.get(constants.ENV_PROPAGATE, ""),
    }


def network_reachability_check(host_url: str) -> tuple[bool, str]:
    parsed = urlparse(host_url)
    host = parsed.hostname
    if not host:
        return False, "missing host"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=2):
            return True, f"{host}:{port}"
    except OSError as exc:
        return False, f"{host}:{port} ({exc})"


def doctor_report(parsed: argparse.Namespace) -> dict:
    report: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "checks": [],
        "integrations": [],
        "hubs": [],
    }
    checks: list[dict[str, str]] = report["checks"]  # type: ignore[assignment]
    integrations: list[dict[str, str]] = report["integrations"]  # type: ignore[assignment]
    hubs: list[dict[str, str]] = report["hubs"]  # type: ignore[assignment]

    ok = True
    connectivity_ok: bool | None = None
    report["environment"] = environment_report()
    client_env = read_client_env(dsn=parsed.dsn)
    dsn = client_env.dsn

    project_key = "default"
    if not dsn:
        ok = False
        checks.append(
            {
                "name": "dsn",
                "status": "FAIL",
                "detail": "missing WILDEDGE_DSN or --dsn",
            }
        )
    else:
        try:
            _, host_url, project_key = parse_dsn(dsn)
            checks.append({"name": "dsn", "status": "OK", "detail": host_url})
            if parsed.network_check:
                reachable, detail = network_reachability_check(host_url)
                checks.append(
                    {
                        "name": "network",
                        "status": "OK" if reachable else "FAIL",
                        "detail": detail,
                    }
                )
                connectivity_ok = reachable
            if parsed.send_test_event:
                sent, detail = ingest_round_trip(dsn)
                checks.append(
                    {
                        "name": "ingest",
                        "status": "OK" if sent else "FAIL",
                        "detail": detail,
                    }
                )
                connectivity_ok = (
                    sent if connectivity_ok is None else (connectivity_ok and sent)
                )
        except Exception as exc:
            ok = False
            checks.append({"name": "dsn", "status": "FAIL", "detail": str(exc)})

    app_identity = resolve_app_identity(
        explicit=parsed.app_identity,
        project_key=project_key,
    )
    resolved_offline_queue_dir = parsed.offline_queue_dir or str(
        default_pending_queue_dir(app_identity)
    )
    resolved_dead_letter_dir = parsed.dead_letter_dir or str(
        default_dead_letter_dir(app_identity)
    )

    temp_ok, temp_detail = check_writable_dir(Path(tempfile.gettempdir()))
    checks.append(
        {
            "name": "writable_tempdir",
            "status": "OK" if temp_ok else "FAIL",
            "detail": temp_detail,
        }
    )
    ok = ok and temp_ok

    config_ok, config_detail = validate_runtime_config(parsed)
    checks.append(
        {
            "name": "runtime_config",
            "status": "OK" if config_ok else "FAIL",
            "detail": config_detail,
        }
    )
    ok = ok and config_ok

    device_dir_ok, device_dir_detail = check_writable_dir(get_device_id_path().parent)
    checks.append(
        {
            "name": "writable_device_config_dir",
            "status": "OK" if device_dir_ok else "FAIL",
            "detail": device_dir_detail,
        }
    )
    ok = ok and device_dir_ok

    checks.append(
        {
            "name": "offline_queue_capacity",
            "status": "OK",
            "detail": f"max_queue_size={parsed.max_queue_size}; max_event_age_sec={parsed.max_event_age_sec}",
        }
    )
    checks.append(
        {
            "name": "dead_letter_capacity",
            "status": "OK",
            "detail": f"max_dead_letter_batches={parsed.max_dead_letter_batches}",
        }
    )

    if parsed.offline_persistence:
        offline_ok, offline_detail = check_writable_dir(
            Path(resolved_offline_queue_dir)
        )
        checks.append(
            {
                "name": "writable_offline_queue_dir",
                "status": "OK" if offline_ok else "FAIL",
                "detail": offline_detail,
            }
        )
        ok = ok and offline_ok
    else:
        checks.append(
            {
                "name": "writable_offline_queue_dir",
                "status": "SKIP",
                "detail": f"disabled ({resolved_offline_queue_dir})",
            }
        )

    if parsed.dead_letter_persistence:
        dl_ok, dl_detail = check_writable_dir(Path(resolved_dead_letter_dir))
        checks.append(
            {
                "name": "writable_dead_letter_dir",
                "status": "OK" if dl_ok else "FAIL",
                "detail": dl_detail,
            }
        )
        ok = ok and dl_ok
    else:
        checks.append(
            {
                "name": "writable_dead_letter_dir",
                "status": "SKIP",
                "detail": f"disabled ({resolved_dead_letter_dir})",
            }
        )

    for integration in integration_list(parsed.integrations):
        spec = INTEGRATIONS_BY_NAME.get(integration)
        if spec is None:
            ok = False
            integrations.append(
                {"name": integration, "status": "FAIL", "detail": "unknown integration"}
            )
            continue
        missing = [
            m for m in spec.required_modules if importlib.util.find_spec(m) is None
        ]
        if missing:
            ok = False
            integrations.append(
                {
                    "name": integration,
                    "status": "FAIL",
                    "detail": f"missing modules: {', '.join(missing)}",
                }
            )
        else:
            integrations.append({"name": integration, "status": "OK", "detail": ""})

    for hub_name in hub_list(parsed.hubs):
        spec = HUBS_BY_NAME.get(hub_name)
        if spec is None:
            ok = False
            hubs.append({"name": hub_name, "status": "FAIL", "detail": "unknown hub"})
            continue
        missing = [
            m for m in spec.required_modules if importlib.util.find_spec(m) is None
        ]
        if missing:
            ok = False
            hubs.append(
                {
                    "name": hub_name,
                    "status": "FAIL",
                    "detail": f"missing modules: {', '.join(missing)}",
                }
            )
        else:
            hubs.append({"name": hub_name, "status": "OK", "detail": ""})

    report["config_status"] = "PASS" if ok else "FAIL"
    report["connectivity_status"] = (
        "SKIP" if connectivity_ok is None else ("PASS" if connectivity_ok else "FAIL")
    )
    report["status"] = "PASS" if ok and connectivity_ok is not False else "FAIL"
    return report


def print_doctor_text(report: dict) -> None:
    print(f"python: {report['python']}")
    print(f"platform: {report['platform']}")
    for key, value in report["environment"].items():
        print(f"environment[{key}]: {value}")
    for check in report["checks"]:
        name = check["name"]
        status = check["status"]
        detail = check["detail"]
        if detail:
            print(f"{name}: {status} ({detail})")
        else:
            print(f"{name}: {status}")
    for integration in report["integrations"]:
        name = integration["name"]
        status = integration["status"]
        detail = integration["detail"]
        if detail:
            print(f"integration[{name}]: {status} ({detail})")
        else:
            print(f"integration[{name}]: {status}")
    for hub in report["hubs"]:
        name = hub["name"]
        status = hub["status"]
        detail = hub["detail"]
        if detail:
            print(f"hub[{name}]: {status} ({detail})")
        else:
            print(f"hub[{name}]: {status}")
    print(f"config: {report['config_status']}")
    print(f"connectivity: {report['connectivity_status']}")
    print(f"doctor: {report['status']}")


def doctor(parsed: argparse.Namespace) -> int:
    """Exit codes: 0 all pass, 1 config/dependency failure, 2 connectivity failure."""
    report = doctor_report(parsed)
    if parsed.format == "json":
        print(json.dumps(report, sort_keys=True))
    else:
        print_doctor_text(report)
    if report["config_status"] != "PASS":
        return 1
    if report["connectivity_status"] == "FAIL":
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(argv)
    if parsed.command == "run":
        return run_command(parsed)
    if parsed.command == "doctor":
        return doctor(parsed)
    if parsed.command == "config-hints":
        try:
            print(
                generate_config_hints(parsed.schema.read_text(encoding="utf-8")), end=""
            )
        except (OSError, UnicodeError, ConfigError) as exc:
            print(f"Cannot generate config hints: {exc}", file=sys.stderr)
            return 1
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
