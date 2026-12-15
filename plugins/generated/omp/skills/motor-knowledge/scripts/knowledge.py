# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host-agnostic bridge for explicit Motor knowledge calls.

Supports MindIE Agent v0.2.0 (`mindie-agent kb ... --json`) as the primary
backend with `node_prefix=motor`, and retains optional fallback to legacy
v0.1.x `<host>.json` + `mindie_harness.mcp.knowledge_rpc` when explicitly
configured. Uses the host-exported chat identity and the caller's actual cwd.
Never starts an agent, grants consent, scans transcripts, or writes public targets.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

MAX_BYTES = 2 * 1024 * 1024

SESSION_ENV_VARS = (
    "MINDIE_SESSION_ID",
    "REMOTE_DEV_SESSION_ID",
)

HOST_SESSION_ENV_VARS = {
    "agy": ("ANTIGRAVITY_CONVERSATION_ID", "AGY_CONVERSATION_ID"),
    "cursor": ("CURSOR_CONVERSATION_ID", "CURSOR_SESSION_ID"),
    "cc": ("CLAUDE_SESSION_ID",),
    "codex": ("CODEX_THREAD_ID",),
}

HOST_DATA_DEFAULTS = {
    "codex": ("CODEX_HOME", ".codex", ("plugins", "data", "mindie-agent-mindie-agent")),
    "agy": ("AGY_CONFIG_DIR", ".gemini/config", ("plugins", "mindie-agent")),
    "cursor": ("CURSOR_CONFIG_DIR", ".cursor", ("plugins", "mindie-agent")),
    "cc": ("CLAUDE_CONFIG_DIR", ".claude", ("plugins", "mindie-agent")),
}


def load_object(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def resolve_host(explicit_host: str | None = None) -> str | None:
    if explicit_host and explicit_host.strip():
        return explicit_host.strip().lower()
    env_host = os.environ.get("MINDIE_HOST", "").strip().lower()
    if env_host:
        return env_host
    if (
        os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
        or os.environ.get("ANTIGRAVITY_AGENT")
        or os.environ.get("AGY_CONVERSATION_ID")
        or os.environ.get("AGY_CONFIG_DIR")
    ):
        return "agy"
    # Native per-host process markers take precedence over ambient conversation
    # IDs exported by another editor or terminal integration.
    if os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_HOME"):
        return "codex"
    if (
        os.environ.get("CURSOR_CONVERSATION_ID")
        or os.environ.get("CURSOR_SESSION_ID")
        or os.environ.get("CURSOR_AGENT")
        or os.environ.get("CURSOR_CONFIG_DIR")
    ):
        return "cursor"
    if os.environ.get("CLAUDE_SESSION_ID") or os.environ.get("CLAUDE_CONFIG_DIR"):
        return "cc"
    return None


def resolve_session_id(explicit_session: str | None = None) -> str | None:
    if explicit_session and explicit_session.strip():
        return explicit_session.strip()
    # Explicit MindIE session overrides all inferred host conversation markers.
    mindie_session = os.environ.get("MINDIE_SESSION_ID", "").strip()
    if mindie_session:
        return mindie_session
    host = resolve_host()
    for key in HOST_SESSION_ENV_VARS.get(host, ()):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    for key in SESSION_ENV_VARS:
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


def legacy_adapter_config(host: str | None) -> Path | None:
    explicit = os.environ.get("MINDIE_AGENT_CONFIG", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    if not host:
        return None
    base = os.environ.get("MINDIE_CONFIG_HOME", "").strip()
    if base:
        return Path(base).expanduser() / f"{host}.json"
    config_base = (
        Path(os.environ.get("APPDATA", str(Path.home() / "AppData/Roaming")))
        if os.name == "nt"
        else Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    )
    return config_base / "mindie-agent" / f"{host}.json"


def resolve_data_dir(host: str | None) -> str:
    for env_key in ("MINDIE_DATA_HOME", "PLUGIN_DATA"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return str(Path(val).expanduser())
    if host and host in HOST_DATA_DEFAULTS:
        env_var, default_rel, subparts = HOST_DATA_DEFAULTS[host]
        root = Path(os.environ.get(env_var) or (Path.home() / default_rel)).expanduser()
        return str(root.joinpath(*subparts))
    base = (
        Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        if os.name == "nt"
        else Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    )
    return str(base / "mindie-agent")


def _v2_cli_command() -> list[str] | None:
    exe = shutil.which("mindie-agent")
    if exe:
        return [exe]
    if importlib.util.find_spec("mindie_agent.knowledge") is not None:
        return [sys.executable, "-m", "mindie_agent"]
    return None


def _run_v2(
    operation: str,
    arguments: dict,
    *,
    kb_root: str | None,
    feeds_root: str | None,
    config_home: str | None,
) -> int:
    base_cmd = _v2_cli_command()
    if base_cmd is None:
        raise RuntimeError("MindIE Agent v0.2.0 CLI (`mindie-agent`) is unavailable")
    cmd = [*base_cmd, "kb"]
    common_flags: list[str] = []
    if kb_root:
        common_flags.extend(["--kb-root", kb_root])
    if feeds_root and operation in {"query", "explain"}:
        common_flags.extend(["--feeds-root", feeds_root])
    if config_home and operation in {"distill", "doctor"}:
        common_flags.extend(["--config-home", config_home])

    stdin_payload: str | None = None
    timeout_sec = 450 if operation in {"sync", "distill"} else 35

    if operation == "query":
        query = str(arguments.get("query") or "").strip()
        if not query:
            raise ValueError("query requires non-empty `query`")
        cmd.extend(["query", query, "--node-prefix", str(arguments.get("node_prefix") or "motor")])
        if isinstance(arguments.get("conditions"), dict):
            cmd.extend(["--conditions", json.dumps(arguments["conditions"], ensure_ascii=False)])
        if arguments.get("intent"):
            cmd.extend(["--intent", str(arguments["intent"])])
        if arguments.get("mode"):
            cmd.extend(["--mode", str(arguments["mode"])])
        if arguments.get("navigation_only") is False:
            cmd.append("--full")
        if arguments.get("token_budget") is not None:
            cmd.extend(["--token-budget", str(int(arguments["token_budget"]))])
        for ref in arguments.get("known_refs") or ():
            cmd.extend(["--known-ref", str(ref)])
        cmd.extend([*common_flags, "--json"])
    elif operation == "explain":
        refs = arguments.get("refs") or []
        if not isinstance(refs, list) or not refs:
            raise ValueError("explain requires non-empty `refs` list")
        cmd.extend(["explain", *(str(r) for r in refs)])
        if isinstance(arguments.get("conditions"), dict):
            cmd.extend(["--conditions", json.dumps(arguments["conditions"], ensure_ascii=False)])
        if arguments.get("intent"):
            cmd.extend(["--intent", str(arguments["intent"])])
        if arguments.get("token_budget") is not None:
            cmd.extend(["--token-budget", str(int(arguments["token_budget"]))])
        for ref in arguments.get("known_refs") or ():
            cmd.extend(["--known-ref", str(ref)])
        cmd.extend([*common_flags, "--json"])
    elif operation == "sync":
        cmd.append("sync")
        if arguments.get("source"):
            cmd.extend(["--source", str(arguments["source"])])
        if arguments.get("offline_bundle"):
            cmd.extend(["--offline-bundle", str(arguments["offline_bundle"])])
        if arguments.get("bundle_url"):
            cmd.extend(["--bundle-url", str(arguments["bundle_url"])])
        cmd.extend([*common_flags, "--json"])
    elif operation == "distill":
        if not isinstance(arguments.get("proposal"), dict):
            raise ValueError("Provide the current Agent's foreground proposal; no background agent is started")
        cmd.extend(["distill", "--stdin", "--workspace-root", str(Path.cwd().resolve()), *common_flags, "--json"])
        stdin_payload = json.dumps(arguments, ensure_ascii=False)
    elif operation == "feedback":
        raise ValueError(
            "MindIE Agent v0.2.0 records feedback via `kb distill` / local state; "
            "pass `--legacy-config <host.json>` only when targeting a v0.1.x runtime"
        )
    else:
        raise ValueError(f"Unsupported operation: {operation}")

    try:
        completed = subprocess.run(
            cmd,
            input=stdin_payload,
            capture_output=True,
            text=True,
            timeout=timeout_sec + 30,
        )
    except subprocess.TimeoutExpired:
        print(
            json.dumps(
                dict(
                    isError=True,
                    structuredContent=dict(
                        stage="v2_kb_cli",
                        submission_state="uncertain",
                        automatic_retry=False,
                        message="MindIE KB CLI timed out; inspect local/remote receipts before retrying",
                    ),
                )
            )
        )
        return 2

    stdout = completed.stdout.strip()
    if stdout:
        try:
            parsed = json.loads(stdout)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
            succeeded = parsed.get("ok") is True or (
                parsed.get("is_error") is False and parsed.get("outcome") == "succeeded"
            )
            return 0 if succeeded else 2
    print(
        json.dumps(
            dict(
                isError=True,
                structuredContent=dict(
                    stage="v2_kb_cli",
                    submission_state="uncertain",
                    automatic_retry=False,
                    message=f"MindIE KB CLI returned no valid JSON receipt (exit {completed.returncode})",
                    stderr=completed.stderr.strip()[:500],
                ),
            ),
            ensure_ascii=False,
        )
    )
    return 2


def _run_legacy_v1(operation: str, arguments: dict, *, host: str, config_path: Path, session: str) -> int:
    adapter = load_object(config_path)
    engine_path = Path(adapter["domain_configs"]["motor"])
    if not engine_path.is_absolute():
        raise ValueError("Motor engine path must be absolute")
    engine = load_object(engine_path)
    if engine.get("domain") != "motor":
        raise ValueError("Registered engine does not declare motor")
    settings = load_object(Path(engine["community_config"]))
    repository, branch = settings.get("repository"), settings.get("branch", "main")
    feeds = engine.get("feeds")
    if not repository or not isinstance(feeds, list) or not feeds or any(
        feed.get("domain") != "motor"
        or feed.get("repository") != repository
        or feed.get("ref", "main") != branch
        for feed in feeds
    ):
        raise ValueError("Motor read feeds and contribution target must agree")
    python = Path(adapter["python"])
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Installed MindIE Python is unavailable")
    if operation in {"distill", "feedback"}:
        scanner = Path(engine.get("redactor_executable", ""))
        if operation == "distill" and (not scanner.is_file() or not os.access(scanner, os.X_OK)):
            raise ValueError(
                "Configured secret scanner is unavailable; install it through the existing framework before distilling"
            )
        current = Path.cwd().resolve()
        roots = [Path(root).resolve() for root in settings.get("project_roots", []) if Path(root).is_absolute()]
        if not any(current.is_relative_to(root) for root in roots):
            raise ValueError("Current cwd is outside the authorized Motor project roots")
        metadata = json.loads(
            subprocess.run(
                ["gh", "repo", "view", repository, "--json", "isPrivate,nameWithOwner"],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
        )
        if metadata.get("isPrivate") is not True or metadata.get("nameWithOwner", "").lower() != repository.lower():
            raise ValueError("Motor publication target must be a verified private repository")
    request = dict(
        operation="knowledge_" + operation,
        arguments=arguments,
        host=host,
        plugin_root=os.environ.get("PLUGIN_ROOT") or str(Path(__file__).resolve().parents[3]),
        config_path=str(config_path),
        data_dir=resolve_data_dir(host),
        session_id=session,
        cwd=str(Path.cwd().resolve()),
        timeout_sec=450 if operation in {"sync", "distill"} else 35,
    )
    try:
        completed = subprocess.run(
            [str(python), "-I", "-X", "utf8", "-m", "mindie_harness.mcp.knowledge_rpc"],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=request["timeout_sec"] + 65,
        )
    except subprocess.TimeoutExpired:
        print(
            json.dumps(
                dict(
                    isError=True,
                    structuredContent=dict(
                        stage="shared_dispatch",
                        submission_state="uncertain",
                        automatic_retry=False,
                        message="Shared dispatcher timed out; inspect the existing local/remote receipt before retrying",
                    ),
                )
            )
        )
        return 2
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith("MINDIE_KRPC_JSON:"):
            result = json.loads(line.removeprefix("MINDIE_KRPC_JSON:"))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2 if result.get("isError") else 0
    print(
        json.dumps(
            dict(
                isError=True,
                structuredContent=dict(
                    stage="shared_dispatch",
                    submission_state="uncertain",
                    automatic_retry=False,
                    message=f"Shared dispatcher returned no valid receipt (exit {completed.returncode}); inspect existing state",
                ),
            )
        )
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["query", "explain", "sync", "distill", "feedback"])
    parser.add_argument("--host", default=None, help="Explicit MindIE host id (e.g. codex, agy, cursor, cc).")
    parser.add_argument("--session-id", default=None, help="Explicit host chat/session identifier.")
    parser.add_argument("--kb-root", default=os.environ.get("MINDIE_KB_HOME"))
    parser.add_argument("--feeds-root", default=os.environ.get("MINDIE_KB_FEEDS_ROOT"))
    parser.add_argument("--config-home", default=os.environ.get("MINDIE_CONFIG_HOME"))
    parser.add_argument("--legacy-config", default=None, help="Explicit v0.1.x <host>.json config path.")
    options = parser.parse_args(argv)

    raw = sys.stdin.buffer.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Selected input exceeds 2 MiB")
    arguments = json.loads(raw or b"{}")
    if not isinstance(arguments, dict) or any(str(key).startswith("_") for key in arguments):
        raise ValueError("Arguments must be an object without internal identity fields")
    if arguments.get("domain", "motor") != "motor":
        raise ValueError("This bridge only selects the motor domain")
    arguments["domain"] = "motor"
    if options.operation == "distill" and not isinstance(arguments.get("proposal"), dict):
        raise ValueError("Provide the current Agent's foreground proposal; no background agent is started")

    host = resolve_host(options.host)
    legacy_path = Path(options.legacy_config).expanduser() if options.legacy_config else legacy_adapter_config(host)
    use_legacy = (
        options.legacy_config is not None
        or (
            _v2_cli_command() is None
            and legacy_path is not None
            and legacy_path.is_file()
        )
    )
    if use_legacy:
        if legacy_path is None or not legacy_path.is_file():
            raise ValueError("Legacy adapter config is unavailable; specify --legacy-config or install mindie-agent v0.2.0")
        if not host:
            host = str(load_object(legacy_path).get("host") or "").strip().lower()
        if not host:
            raise ValueError("Host identifier is required for legacy dispatch (pass --host or MINDIE_HOST)")
        session = resolve_session_id(options.session_id)
        if not session:
            raise ValueError("No host-exported chat identity; pass --session-id or run inside the Agent")
        return _run_legacy_v1(options.operation, arguments, host=host, config_path=legacy_path.resolve(strict=True), session=session)

    if options.operation == "distill":
        session = resolve_session_id(options.session_id)
        if not session:
            raise ValueError("No host-exported chat identity; pass --session-id or run inside the Agent")
    return _run_v2(
        options.operation,
        arguments,
        kb_root=options.kb_root,
        feeds_root=options.feeds_root,
        config_home=options.config_home,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(
            json.dumps(dict(isError=True, bridge_error=str(error), automatic_retry=False), ensure_ascii=False),
            file=sys.stderr,
        )
        raise SystemExit(2)
