# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for sealed physical candidates and SDK receipt projection."""

import json
from collections import defaultdict
from dataclasses import fields, replace

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import analyze_network_efficiency, api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    L2AccessIdentity,
    PortName,
    canonical_json_value,
    canonical_sha256,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.optimization.framework_solver import (
    FrameworkSolveBudget,
    apply_physical_contractions,
    contract_physical_region,
    private_l2_trial,
    replay_physical_trial,
)
from mindie_agent.sim.prediction.network.analysis import _receipt_graph_report
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.step import NS_PER_MS, ReplayOptions, StepRequest
from mindie_agent.sim.templates.fuse_region import compile_private_l2_edge

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_SKU = "Ascend950DT_9582"


def _reconstruct(plan):
    return PhysicalKernelPlan(**{
        field.name: getattr(plan, field.name) for field in fields(PhysicalKernelPlan) if field.init
    })


def _stamp_versioned_access(leaf, direction: str, identity: L2AccessIdentity, size: int, *, ensure_ub: bool = False):
    def update_stage(stage):
        return replace(stage, hbm_accesses=tuple(
            replace(access, access_identity=Slot.of(identity))
            if access.direction == direction and access.logical_bytes == size else access
            for access in stage.hbm_accesses
        ))

    stages = tuple(update_stage(stage) for stage in leaf.stages)
    waves = tuple(
        replace(wave, phases=tuple(
            replace(phase, stages=tuple(update_stage(stage) for stage in phase.stages))
            for phase in wave.phases
        ))
        for wave in leaf.tile_waves
    )
    delta = (
        replace(leaf.memory_delta, ub_peak_bytes=max(leaf.memory_delta.ub_peak_bytes, size))
        if ensure_ub else leaf.memory_delta
    )
    return replace(leaf, stages=stages, tile_waves=waves, memory_delta=delta)


def test_private_l2_candidate_replays_from_sealed_leaf_programs():
    case = api.compose_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1, "quant": "w8a8"})
    request = StepRequest("decode", admission_mode=_PROBE, context=64)
    baseline = api.evaluate_step(case, request)
    # Unversioned leaves without L2AccessIdentity must fail closed under private_l2_trial.
    assert private_l2_trial(baseline, allow_stream_fences=True).sealed_leaf_programs == ()
    assert baseline.physical_plan.sealed_leaf_programs == ()
    wire = canonical_json_value(baseline.physical_plan)
    assert isinstance(wire, dict)
    assert ["sealed_leaf_programs", {"$tuple": []}] in wire["fields"]

    spine = CanonicalOriginSpine(case)
    hw = baseline.physical_plan.hardware_env
    rank, kernels = baseline.physical_plan.kernels_by_rank[0]
    producer, consumer = kernels[0], kernels[1]
    output, = producer.output_ports
    size = output.physical_bytes
    identity = L2AccessIdentity(
        rank, PortName(output.port_name), producer.outputs[0].name, 0, size, version=0, access_kind="write",
    )
    producer_leaf = _stamp_versioned_access(spine.lower_kernel(producer, hw).source, "write", identity, size)
    consumer_leaf = _stamp_versioned_access(
        spine.lower_kernel(consumer, hw).source, "read", replace(identity, access_kind="read"), size,
    )
    die = case.machine.dies[rank]
    bound = compile_private_l2_edge(
        producer_leaf, consumer_leaf, size,
        usable_bytes=int(die.physical_mechanisms.memory_hierarchy.effective_l2_bytes),
        memory_access=datapath_for_die(die).memory_access,
    )
    assert bound.present
    sealed_leaves = ((producer.occurrence_key, bound.value[0]), (consumer.occurrence_key, bound.value[1]))
    candidate = replace(
        baseline.physical_plan,
        sealed_leaf_programs=sealed_leaves,
        rewrite_plan_digest=canonical_sha256((
            baseline.physical_plan.rewrite_plan_digest,
            tuple((key, leaf.program_sha256) for key, leaf in sealed_leaves),
        )),
    )
    assert candidate.sealed_leaf_programs
    assert candidate.physical_plan_sha256 != replace(candidate, sealed_leaf_programs=()).physical_plan_sha256

    trial = replay_physical_trial(baseline, candidate, baseline.pipelines, ReplayOptions(), FrameworkSolveBudget(1))
    replay = spine.evaluate(_reconstruct(candidate), request.scope)
    assert replay.receipt_sha256 == trial.evaluated_origin.receipt_sha256

    (occurrence, program), *remaining = candidate.sealed_leaf_programs
    delayed = replace(program, floor=replace(program.floor, minimum_ms=1.0))
    changed = replace(candidate, sealed_leaf_programs=((occurrence, delayed), *remaining))
    delayed_replay = spine.evaluate(_reconstruct(changed), request.scope)
    assert changed.physical_plan_sha256 != candidate.physical_plan_sha256
    delayed_kernel = next(kernel for kernel in delayed_replay.kernels if kernel.occurrence_key == occurrence)
    assert delayed_kernel.duration_ns >= NS_PER_MS
    assert delayed_replay.summary.step_span_us > replay.summary.step_span_us


def test_contracted_region_replays_from_sealed_phases():
    case = api.compose_case("qwen3-8b", _SKU, options={
        "admission_mode": _PROBE,
        "layers": 1, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })
    request = StepRequest("decode", admission_mode=_PROBE, context=128, scope="model")
    baseline = api.evaluate_step(case, request)
    spine = CanonicalOriginSpine(case)
    hw = baseline.physical_plan.hardware_env
    rank, kernels = baseline.physical_plan.kernels_by_rank[0]
    by_id = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    producer, consumer = by_id["s0.l0.gate_up"], by_id["s0.l0.swiglu"]
    output, = producer.output_ports
    size = output.physical_bytes
    identity = L2AccessIdentity(
        rank, PortName(output.port_name), producer.outputs[0].name, 0, size, version=0, access_kind="write",
    )
    leaves = {
        producer: _stamp_versioned_access(
            spine.lower_kernel(producer, hw).source, "write", identity, size, ensure_ub=True,
        ),
        consumer: _stamp_versioned_access(
            spine.lower_kernel(consumer, hw).source, "read", replace(identity, access_kind="read"), size,
        ),
    }
    users = defaultdict(list)
    users[producer.occurrence_key[-1], output.port_name].extend(
        (consumer.occurrence_key[-1], port)
        for port in consumer.input_ports if port.producer_op_id == producer.occurrence_key[-1]
    )
    contraction = (contract_physical_region(
        (producer, consumer), users, leaves.__getitem__, hw, datapath_for_die(case.machine.dies[rank]),
        active_parallelism="TP1", boundaries=(), layouts=("bound_tensor_ports",),
    ),)
    candidate, pipelines = apply_physical_contractions(baseline.physical_plan, contraction)
    assert candidate.sealed_region_programs
    assert candidate.physical_plan_sha256 != replace(candidate, sealed_region_programs=()).physical_plan_sha256
    for (_, program), item in zip(candidate.sealed_region_programs, contraction, strict=True):
        assert program.phase_handoffs_ms.value == item.program.handoff_ms

    trial = replay_physical_trial(baseline, candidate, pipelines, ReplayOptions(), FrameworkSolveBudget(1))
    replay = CanonicalOriginSpine(case).evaluate(_reconstruct(candidate), request.scope)
    assert replay.receipt_sha256 == trial.evaluated_origin.receipt_sha256


def test_network_overlays_preserve_modeled_work_without_receipt_identity():
    case = api.compose_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1, "runtime_stack": "vllm_ascend"})
    step = api.evaluate_step(case, StepRequest("decode", admission_mode=_PROBE, context=64, scope="model"))
    origin = step.evaluated_origin
    baseline = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model")
    kernel = next(row for row in baseline["operators"] if row["operator_kind"] == "cv_fused")
    op_id = kernel["op_id"]
    overlay = analyze_network_efficiency(
        case, admission_mode=_PROBE, context=64, scope="model",
        observed_durations_ms={op_id: 0.25},
        pmu_by_op={op_id: {"aic_mac_time_us": 4.0, "aiv_vec_time_us": 4.0, "compute_span_us": 5.0}},
    )
    observed = next(row for row in overlay["operators"] if row["op_id"] == op_id)
    assert observed["duration_ms"] == 0.25
    assert observed["cv_overlap_ratio"] == 0.75
    assert baseline["receipt_sha256"] == origin.receipt_sha256
    assert baseline["physical_plan_sha256"] == origin.physical_plan_sha256
    assert baseline["graph_duration_ms"] == origin.summary.step_span_us / US_PER_MS
    assert "receipt_sha256" not in overlay
    assert "physical_plan_sha256" not in overlay
    assert overlay["graph_duration_ms"] == overlay["operator_sum_ms"]
    assert overlay["network_mbu"] == origin.summary.mbu
    assert overlay["total_hbm_bytes"] == sum(kernel.hbm_total_bytes for kernel in origin.kernels)
    assert overlay["critical_path_roofline_ms"] == origin.summary.l_star_critical_path_us / US_PER_MS
    assert overlay["physical_resource_cut_ms"] == origin.summary.l_star_resource_cut_us / US_PER_MS
    assert overlay["occurrence_dag"] == baseline["occurrence_dag"]
    assert overlay["attribution"]["span_ms"] == baseline["graph_duration_ms"]
    assert json.loads(json.dumps(overlay, allow_nan=False)) == overlay


def test_network_external_graph_cannot_claim_canonical_receipt():
    case = api.compose_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1})
    request = StepRequest("decode", admission_mode=_PROBE, context=64, scope="model")
    step = api.evaluate_step(case, request)
    origin = step.evaluated_origin
    baseline = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model")
    graph = _receipt_graph_report(step.physical_plan, origin, None)
    first, *_ = graph["timeline"]
    truncated_graph = {**graph, "timeline": [first], "duration_ms": first["complete_ms"]}

    external = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model", graph_report=truncated_graph)

    assert baseline["receipt_sha256"] == origin.receipt_sha256
    assert baseline["physical_plan_sha256"] == origin.physical_plan_sha256
    assert len(baseline["occurrence_dag"]["nodes"]) > 1
    assert len(external["occurrence_dag"]["nodes"]) == 1
    assert external["critical_path_nodes"] == [first["id"]]
    assert external["graph_duration_ms"] == external["attribution"]["span_ms"] == first["complete_ms"]
    assert "receipt_sha256" not in external
    assert "physical_plan_sha256" not in external
