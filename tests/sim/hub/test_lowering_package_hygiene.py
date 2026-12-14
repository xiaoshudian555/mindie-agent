# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural hygiene, LOC cap, DAG acyclicity, and facade parity guards for ``hub/lowering/``."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from typing import Final

import pytest

pytestmark = pytest.mark.tier0

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_LOWERING_DIR: Final[Path] = _REPO_ROOT / "mindie_agent" / "sim" / "hub" / "lowering"
_LEGACY_MONOLITH: Final[Path] = _REPO_ROOT / "mindie_agent" / "sim" / "hub" / "lowering.py"
_MAX_MODULE_LOC: Final[int] = 850
_MAX_UPSTREAM_BLOCKED_RECIPE_REFS: Final[int] = 0
_QUERY_PORTS_RX: Final[re.Pattern[str]] = re.compile(r"query_ports\b")
_RECIPE_TOKEN_RX: Final[re.Pattern[str]] = re.compile(r"\.recipe\b|\bsource_recipe\b|\brecipe=")
_FORBIDDEN_LAYER_PREFIXES: Final[tuple[str, ...]] = (
    "mindie_agent.sim.hub.rewrite",
    "mindie_agent.sim.hub.optimization",
    "mindie_agent.sim.hub.spine",
    "mindie_agent.sim.export",
    "mindie_agent.sim.public",
)
_FORBIDDEN_CALLS: Final[frozenset[str]] = frozenset({"getattr", "hasattr"})
_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset({"Any", "object"})


def test_lowering_package_loc_cap_layer5_acyclicity_and_hygiene() -> None:
    assert not _LEGACY_MONOLITH.exists(), "monolithic hub/lowering.py must remain dismantled"
    module_files = sorted(_LOWERING_DIR.glob("*.py"))
    assert module_files, "hub/lowering/ package must contain Python submodules"

    modules = {path.stem for path in module_files}
    edges: dict[str, set[str]] = {name: set() for name in modules}
    oversized: list[tuple[str, int]] = []
    local_query_ports_defs: list[tuple[str, int, str]] = []
    query_ports_refs: list[tuple[str, int]] = []
    source_recipe_hits: list[tuple[str, int]] = []
    recipe_hits: list[tuple[str, int]] = []
    layer_violations: list[tuple[str, int, str]] = []
    typing_violations: list[tuple[str, int, str]] = []

    for path in module_files:
        text = path.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        if line_count > _MAX_MODULE_LOC:
            oversized.append((path.name, line_count))
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _QUERY_PORTS_RX.search(line):
                query_ports_refs.append((path.name, lineno))
            if _RECIPE_TOKEN_RX.search(line):
                source_recipe_hits.append((path.name, lineno))

        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.endswith("_query_ports"):
                local_query_ports_defs.append((path.name, node.lineno, node.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 and node.module:
                    target = node.module.split(".")[0]
                    if target in modules:
                        edges[path.stem].add(target)
                elif node.module and any(
                    node.module == prefix or node.module.startswith(f"{prefix}.")
                    for prefix in _FORBIDDEN_LAYER_PREFIXES
                ):
                    layer_violations.append((path.name, node.lineno, node.module))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == prefix or alias.name.startswith(f"{prefix}.")
                        for prefix in _FORBIDDEN_LAYER_PREFIXES
                    ):
                        layer_violations.append((path.name, node.lineno, alias.name))
            elif isinstance(node, ast.Attribute):
                if node.attr == "source_recipe":
                    source_recipe_hits.append((path.name, node.lineno))
                elif node.attr == "recipe":
                    recipe_hits.append((path.name, node.lineno))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in _FORBIDDEN_CALLS
            ):
                typing_violations.append((path.name, node.lineno, node.func.id))
            elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
                typing_violations.append((path.name, node.lineno, node.id))

    color: dict[str, int] = {name: 0 for name in modules}
    cycles: list[list[str]] = []

    def _visit(node_name: str, stack: list[str]) -> None:
        color[node_name] = 1
        for dep in sorted(edges[node_name]):
            if color[dep] == 1:
                cycles.append([*stack[stack.index(dep):], dep])
            elif color[dep] == 0:
                _visit(dep, [*stack, dep])
        color[node_name] = 2

    for name in sorted(modules):
        if color[name] == 0:
            _visit(name, [name])

    assert not oversized, f"hub/lowering modules exceed {_MAX_MODULE_LOC} LOC: {oversized}"
    assert not local_query_ports_defs, f"local def *_query_ports must stay deleted: {local_query_ports_defs}"
    assert not query_ports_refs, f"query_ports references must stay zero in hub/lowering/: {query_ports_refs}"
    assert not source_recipe_hits, f".source_recipe dispatches must stay zero: {source_recipe_hits}"
    assert len(recipe_hits) <= _MAX_UPSTREAM_BLOCKED_RECIPE_REFS, (
        f".recipe refs exceeded ratchet ({len(recipe_hits)} > {_MAX_UPSTREAM_BLOCKED_RECIPE_REFS}): {recipe_hits}"
    )
    assert not cycles, f"internal cycles in hub/lowering/: {cycles}"
    assert not layer_violations, f"Layer-5 boundary violations in hub/lowering/: {layer_violations}"
    assert not typing_violations, f"forbidden Any/object/getattr/hasattr in hub/lowering/: {typing_violations}"


def test_lowering_package_facade_reexports_all_callers() -> None:
    pkg = importlib.import_module("mindie_agent.sim.hub.lowering")
    pkg_namespace = vars(pkg)
    exported = set(pkg.__all__)
    missing_attr: list[tuple[str, str]] = []
    missing_all: list[tuple[str, str]] = []

    for root in (_REPO_ROOT / "mindie_agent", _REPO_ROOT / "tests"):
        for path in root.rglob("*.py"):
            if _LOWERING_DIR in path.parents:
                continue
            source = path.read_text(encoding="utf-8")
            if "hub.lowering" not in source:
                continue
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "mindie_agent.sim.hub.lowering":
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name not in pkg_namespace:
                            missing_attr.append((str(path.relative_to(_REPO_ROOT)), alias.name))
                        if alias.name not in exported:
                            missing_all.append((str(path.relative_to(_REPO_ROOT)), alias.name))

    assert not missing_attr, f"missing attributes on mindie_agent.sim.hub.lowering: {missing_attr}"
    assert not missing_all, f"symbols imported by callers missing from __all__: {missing_all}"
