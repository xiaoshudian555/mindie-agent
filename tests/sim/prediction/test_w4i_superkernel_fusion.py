# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock tests for capability-gated CANN SuperKernel scope fusion."""
from __future__ import annotations

from dataclasses import replace

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.config import replace_declarations
from mindie_agent.sim.hub.abi_resolver import SUPERKERNEL_FAMILY, SuperKernelAbiBinding
from mindie_agent.sim.ir.total_values import JsonNull
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.step import StepRequest


def _eval(model: str, sku: str, options: dict[str, object], *, cann: str, enable_sk: bool):
    case = compose_case(model, sku, options={**options, "admission_mode": SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE})
    raw = declared_field(case.runtime.metadata, "single_spine").value_or(JsonNull.NULL)
    assert isinstance(raw, dict)
    inputs, req_opts = dict(raw["contract_inputs"]), dict(raw["contract_inputs"]["requested_options"])
    if enable_sk:
        req_opts.update(enable_super_kernel=True, additional_config={"ascend_compilation_config": {"enable_npugraph_ex": True, "enable_static_kernel": True, "enable_super_kernel": True}})
    case = replace(case, runtime=replace(case.runtime, metadata=replace_declarations(case.runtime.metadata, {"cann_version": cann, "single_spine": {**raw, "contract_inputs": {**inputs, "requested_options": req_opts}}})))
    ev = evaluate_step(case, StepRequest(phase="decode", tokens=1, sequences=4, context=4096, scope="model", admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE))
    ev.physical_plan.validate_executable_abis()
    return ev.physical_plan


def test_superkernel_disabled_and_enabled_p253_vs_rc1() -> None:
    off = _eval("deepseek-v3.2", "Ascend910_9362", {"tp": 2, "dp": 2, "ep": 4, "pp": 1, "sp": True, "layers": 4, "quant": "w8a8_dynamic", "multistream_overlap_shared_expert": False, "enable_npugraph_ex": True, "stack_version": "vllm-ascend:0.15.0rc1-cann9.3.0.P257"}, cann="9.3.0.P257", enable_sk=False)
    assert not any(isinstance(k.abi_binding, SuperKernelAbiBinding) for k in off.kernels_by_rank[0][1])
    base = {"tp": 2, "dp": 2, "ep": 4, "pp": 1, "sp": True, "layers": 4, "quant": "w8a8c8", "kv_cache_dtype": "int8", "multistream_overlap_shared_expert": True, "enable_shared_expert_dp": True, "enable_npugraph_ex": True}
    rc1, p253 = _eval("glm-5.2", "Ascend910_9382", {**base, "stack_version": "vllm-ascend:0.15.0rc1-cann9.3.0.P257"}, cann="9.3.0.P257", enable_sk=True), _eval("glm-5.2", "Ascend910_9382", {**base, "stack_version": "vllm-ascend:0.15.0.dev0-cann9.3.0.P253"}, cann="9.3.0.P253", enable_sk=True)
    for plan in (rc1, p253):
        sks = [k for k in plan.kernels_by_rank[0][1] if isinstance(k.abi_binding, SuperKernelAbiBinding)]
        assert sks and all(k.family == SUPERKERNEL_FAMILY for k in sks) and {k.occurrence_key for k in sks} <= dict(plan.sealed_region_programs).keys() and not any("sk_scope_kernel" in s for k in plan.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion)
    assert "MatMulV3" in {s for k in p253.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion} and "MatMulV3" not in {s for k in rc1.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion}


def test_b2a_rewriter_ssa_cores_zero_recipe_and_stage4_purity() -> None:
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    owned_sources = (
        "mindie_agent/sim/hub/graph_rewrite.py",
        "mindie_agent/sim/prediction/fusion_regions.py",
        "mindie_agent/sim/prediction/rewrite_mhc_rules.py",
        "mindie_agent/sim/prediction/transforms.py",
        "mindie_agent/sim/prediction/superkernel_fusion.py",
        "mindie_agent/sim/prediction/frontend/moe_ffn_rewrite.py",
        "mindie_agent/sim/prediction/frontend/norm_quant_rewrite.py",
        "mindie_agent/sim/prediction/frontend/mla_resource_fusion.py",
        "mindie_agent/sim/prediction/frontend/moe_fusion.py",
        "mindie_agent/sim/prediction/frontend/moe_fusion_declarations.py",
        "mindie_agent/sim/prediction/frontend/expert_overlap.py",
    )
    superkernel_src = (root / "mindie_agent/sim/prediction/superkernel_fusion.py").read_text(encoding="utf-8")
    assert "OpSpec" not in superkernel_src
    assert not any(
        isinstance(n, ast.Attribute) and n.attr == "recipe"
        for n in ast.walk(ast.parse(superkernel_src, filename="superkernel_fusion.py"))
    )
    graph_rewrite_src = (root / "mindie_agent/sim/hub/graph_rewrite.py").read_text(encoding="utf-8")
    assert "hc_query_ports" not in graph_rewrite_src
    moe_ffn_src = (root / "mindie_agent/sim/prediction/frontend/moe_ffn_rewrite.py").read_text(encoding="utf-8")
    assert "_GROUPED_SWIGLU_RECIPE" not in moe_ffn_src and "GROUPED_SWIGLU_RECIPE" in moe_ffn_src

    bridge_converters = {"bridge_op_to_logical", "bridge_ops_to_logical"}
    for rel in owned_sources:
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and (node.name.endswith("_logical") or node.name == "retarget_layer_node"):
                assert not any(isinstance(sub, ast.Attribute) and sub.attr == "recipe" for sub in ast.walk(node)), (
                    f"{rel}:{node.name} must not read .recipe in pure SSA core"
                )
                if node.name not in bridge_converters:
                    assert not any(isinstance(sub, ast.Name) and sub.id == "OpSpec" for sub in ast.walk(node)), (
                        f"{rel}:{node.name} must not reference OpSpec in pure SSA core"
                    )
