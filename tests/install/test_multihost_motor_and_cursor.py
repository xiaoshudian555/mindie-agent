# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract tests for v0.2.0 monorepo multi-host Motor skills, AGY, and Cursor adapters."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

from mindie_agent.core.api import Deadline, OutcomeState
from mindie_agent.diagnostics.bundle_doctor import SUPPORTED_HOSTS
from mindie_agent.install import hosts, plugins_gen, shim
from mindie_agent.install._ssot_compiled import HOST_PROFILES, resolve_host_config_dir
from mindie_agent.install.api import ALL_HOST_IDS
from mindie_agent.mcp.host_detect import EXPLICIT_HOST_MAP, resolve_host_session

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cursor_registered_across_ssot_mcp_install_and_doctor() -> None:
    assert "cursor" in ALL_HOST_IDS
    assert "agy" in ALL_HOST_IDS
    assert "codex" in ALL_HOST_IDS
    assert "cursor" in HOST_PROFILES
    assert "cursor" in EXPLICIT_HOST_MAP
    assert "cursor" in SUPPORTED_HOSTS

    # Layer-1 explicit --host cursor
    s1 = resolve_host_session(cli_host="cursor")
    assert s1.host_id == "cursor"
    assert s1.family == "canonical"
    assert s1.dialect == "cursor"
    assert s1.resolution_source == "cli_flag"

    # Layer-2 MCP initialize clientInfo detection
    s2 = resolve_host_session(client_info={"name": "cursor-vscode", "version": "3.27.22"})
    assert s2.host_id == "cursor"
    assert s2.family == "canonical"
    assert s2.resolution_source == "client_info"

    # Config dir resolution via CURSOR_CONFIG_DIR and default ~/.cursor
    assert resolve_host_config_dir("cursor", env={"CURSOR_CONFIG_DIR": "/tmp/custom-cursor"}) == "/tmp/custom-cursor"
    assert resolve_host_config_dir("cursor", home="/tmp/u", platform_name="linux", env={}).endswith("/.cursor")


def test_plugins_gen_zero_drift_and_motor_skills_parity_across_codex_agy_cursor() -> None:
    assert plugins_gen.compile_ssot_module(check_only=True) is True
    report = plugins_gen.compile_all_plugins(check_only=True)
    assert report.ok is True, f"drift={report.drifted_files} extra={report.extra_files}"
    assert len(plugins_gen.MOTOR_SKILL_NAMES) == 15

    bundles = {hid: plugins_gen.compile_host_plugin(hid) for hid in ("codex", "agy", "cursor")}
    prefixes = {
        "codex": "plugins/mindie-agent/skills/",
        "agy": "plugins/mindie-agent/skills/",
        "cursor": "skills/",
    }

    # Verify all 15 motor skills present in all 3 target hosts and shared files byte-identical
    for sname in plugins_gen.MOTOR_SKILL_NAMES:
        digests: dict[str, str] = {}
        for hid in ("codex", "agy", "cursor"):
            key = f"{prefixes[hid]}{sname}/SKILL.md"
            assert key in bundles[hid], f"{hid} missing {key}"
            digests[hid] = hashlib.sha256(bundles[hid][key].encode("utf-8")).hexdigest()
        assert len(set(digests.values())) == 1, f"{sname}/SKILL.md diverged across hosts: {digests}"

    # Only Codex emits agents/openai.yaml for motor skills
    for sname in plugins_gen.MOTOR_SKILL_NAMES:
        assert f"plugins/mindie-agent/skills/{sname}/agents/openai.yaml" in bundles["codex"]
        assert f"plugins/mindie-agent/skills/{sname}/agents/openai.yaml" not in bundles["agy"]
        assert f"skills/{sname}/agents/openai.yaml" not in bundles["cursor"]

    # Host-family-specific transport-surface.md injected cleanly
    assert "remote_exec_command" in bundles["codex"]["plugins/mindie-agent/skills/motor-deploy/references/transport-surface.md"]
    assert "remote_run_command" in bundles["agy"]["plugins/mindie-agent/skills/motor-deploy/references/transport-surface.md"]
    assert "remote_manage_task" in bundles["agy"]["plugins/mindie-agent/skills/motor-deploy/references/transport-surface.md"]
    assert "remote_bash" in bundles["cursor"]["skills/motor-deploy/references/transport-surface.md"]
    assert "remote_job" in bundles["cursor"]["skills/motor-deploy/references/transport-surface.md"]

    # Cursor manifest structure
    cursor_plugin = json.loads(bundles["cursor"][".cursor-plugin/plugin.json"])
    assert cursor_plugin["name"] == "mindie-agent"
    assert cursor_plugin["mcpServers"] == "./mcp.json"
    assert "./skills/motor-deploy" in cursor_plugin["skills"]
    cursor_mcp = json.loads(bundles["cursor"]["mcp.json"])
    assert "--host" in cursor_mcp["mcpServers"]["mindie-agent"]["args"]
    assert "cursor" in cursor_mcp["mcpServers"]["mindie-agent"]["args"]


def test_cursor_host_installer_plan_apply_verify_and_uninstall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cursor-cfg"
    data_dir = tmp_path / "mindie-data"
    shim_path = data_dir / "current" / "mindie_shim.py"
    shim_path.parent.mkdir(parents=True, exist_ok=True)
    shim_path.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    shim_path.chmod(0o755)

    monkeypatch.setenv("CURSOR_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_dir))

    drv = hosts.get_host_installer("cursor")
    assert isinstance(drv, hosts.CursorHostInstaller)

    det_before = drv.detect()
    assert det_before.host_id == "cursor"
    assert drv.verify_readonly(det_before).status == "not_installed"

    plan = drv.plan(det_before, shim_path=shim_path, signed_python=shim.resolve_signed_python())
    assert plan.hooks_count == 0
    assert plan.host_id == "cursor"
    assert not (cfg_dir / "mcp.json").exists()

    receipt = drv.apply(plan, deadline=Deadline.from_timeout(30.0))
    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
    assert receipt.verified is True
    assert (cfg_dir / "mcp.json").is_file()
    assert (cfg_dir / "skills" / "motor-deploy" / "references" / "transport-surface.md").is_file()
    assert (cfg_dir / "skills" / "motor-config-edit" / "scripts" / "recipes.py").is_file()
    assert not (cfg_dir / "skills" / "motor-deploy" / "agents" / "openai.yaml").exists()

    health = drv.verify_readonly(drv.detect())
    assert health.status == "healthy", health.details
    assert hosts.read_registered_surface(drv.detect(), data_home=data_dir) == "all"

    un = drv.uninstall(drv.detect())
    assert un.outcome is OutcomeState.SUCCEEDED
    assert drv.verify_readonly(drv.detect()).status == "not_installed"


def test_motor_scripts_host_agnostic_session_and_host_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Clear all host env vars first
    for k in (
        "MINDIE_HOST",
        "MINDIE_SESSION_ID",
        "ANTIGRAVITY_CONVERSATION_ID",
        "ANTIGRAVITY_AGENT",
        "AGY_CONVERSATION_ID",
        "AGY_CONFIG_DIR",
        "CURSOR_CONVERSATION_ID",
        "CURSOR_SESSION_ID",
        "CURSOR_AGENT",
        "CURSOR_CONFIG_DIR",
        "CLAUDE_SESSION_ID",
        "CLAUDE_CONFIG_DIR",
        "CODEX_THREAD_ID",
        "CODEX_HOME",
        "REMOTE_DEV_SESSION_ID",
    ):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.syspath_prepend(str(REPO_ROOT / "skills" / "motor-resources" / "scripts"))
    kb = _load_script_module(REPO_ROOT / "skills" / "motor-knowledge" / "scripts" / "knowledge.py", "motor_kb_mod")
    rq = _load_script_module(REPO_ROOT / "skills" / "motor-resources" / "scripts" / "resource_queue.py", "motor_rq_mod")

    assert kb.resolve_host() is None
    assert kb.resolve_session_id() is None
    assert rq.default_session_id() is None

    # Real Antigravity env var
    monkeypatch.setenv("ANTIGRAVITY_CONVERSATION_ID", "agy-real-conv-123")
    assert kb.resolve_host() == "agy"
    assert kb.resolve_session_id() == "agy-real-conv-123"
    assert rq.default_session_id() == "agy-real-conv-123"

    # Real Cursor env var
    monkeypatch.delenv("ANTIGRAVITY_CONVERSATION_ID")
    monkeypatch.setenv("CURSOR_CONVERSATION_ID", "cursor-real-conv-456")
    assert kb.resolve_host() == "cursor"
    assert kb.resolve_session_id() == "cursor-real-conv-456"
    assert rq.default_session_id() == "cursor-real-conv-456"

    # Explicit MINDIE_SESSION_ID takes precedence over host vars
    monkeypatch.setenv("MINDIE_SESSION_ID", "explicit-mindie-789")
    assert kb.resolve_session_id() == "explicit-mindie-789"
    assert rq.default_session_id() == "explicit-mindie-789"

    # Real v0.2.0 knowledge.py query returns exit 0 on mindie.result/1 outcome=succeeded
    import subprocess
    run = subprocess.run(
        [sys.executable, str(REPO_ROOT / "skills" / "motor-knowledge" / "scripts" / "knowledge.py"), "query"],
        input=json.dumps({"query": "motor readiness", "domain": "motor"}),
        capture_output=True,
        text=True,
        timeout=30,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), *(p for p in sys.path if p)]),
            "MINDIE_DATA_HOME": str(tmp_path / "data"),
        },
    )
    assert run.returncode == 0, run.stderr or run.stdout
    parsed = json.loads(run.stdout)
    assert parsed["schema"] == "mindie.result/1"
    assert parsed["outcome"] == "succeeded"
    assert parsed["is_error"] is False


def test_mixed_cursor_and_codex_environment_prefers_codex_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k in (
        "MINDIE_HOST",
        "MINDIE_SESSION_ID",
        "ANTIGRAVITY_CONVERSATION_ID",
        "ANTIGRAVITY_AGENT",
        "AGY_CONVERSATION_ID",
        "AGY_CONFIG_DIR",
        "CURSOR_CONVERSATION_ID",
        "CURSOR_SESSION_ID",
        "CURSOR_AGENT",
        "CURSOR_CONFIG_DIR",
        "CLAUDE_SESSION_ID",
        "CLAUDE_CONFIG_DIR",
        "CODEX_THREAD_ID",
        "CODEX_HOME",
        "REMOTE_DEV_SESSION_ID",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CURSOR_CONVERSATION_ID", "cursor-stale-conversation")
    monkeypatch.setenv("CODEX_THREAD_ID", "codex-current-thread")

    monkeypatch.syspath_prepend(str(REPO_ROOT / "skills" / "motor-resources" / "scripts"))
    kb = _load_script_module(REPO_ROOT / "skills" / "motor-knowledge" / "scripts" / "knowledge.py", "mixed_kb_mod")
    rq = _load_script_module(REPO_ROOT / "skills" / "motor-resources" / "scripts" / "resource_queue.py", "mixed_rq_mod")

    assert kb.resolve_host() == "codex"
    assert kb.resolve_session_id() == "codex-current-thread"
    assert rq.default_session_id() == "codex-current-thread"


def test_wheel_bundles_motor_skills_without_portal_default_and_queue_auth_optional_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    build_release = _load_script_module(REPO_ROOT / "scripts" / "release" / "build_release.py", "build_release_mod")
    whl = build_release._build_wheel_pure_stdlib(REPO_ROOT, tmp_path / "whl")
    audit = build_release.validate_wheel(whl)
    assert audit.version

    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(whl) as zf:
        members = set(zf.namelist())
        assert not any(m.endswith("portal-default.json") for m in members)
        for sname in plugins_gen.MOTOR_SKILL_NAMES:
            assert f"mindie_agent/install/_bundled/skills/{sname}/SKILL.md" in members
        for member in members:
            if member.startswith("mindie_agent/install/_bundled/skills/"):
                zf.extract(member, extract_dir)

    bundled_skills = extract_dir / "mindie_agent" / "install" / "_bundled" / "skills"
    loaded = plugins_gen.load_motor_skills(bundled_skills)
    assert set(loaded.keys()) == set(plugins_gen.MOTOR_SKILL_NAMES)
    assert "scripts/portal-default.json" not in loaded["motor-resources"]

    qa = _load_script_module(bundled_skills / "motor-resources" / "scripts" / "queue_auth.py", "bundled_queue_auth")
    monkeypatch.delenv("MOTOR_QUEUE_URL", raising=False)
    monkeypatch.delenv("MOTOR_QUEUE_CA_FILE", raising=False)
    with pytest.raises(ValueError, match="MOTOR_QUEUE_URL"):
        qa.Client()
    monkeypatch.setenv("MOTOR_QUEUE_URL", "https://queue.example")
    client = qa.Client()
    assert client.url == "https://queue.example"
