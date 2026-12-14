# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure SSA LogicalOpNode contract assembly and single-point OpSpec bridge.

[Role] Derive all strongly-typed ``ir/`` sub-contracts (``ports``, ``quant``,
  ``sharding``, ``execution``, ``capture``, ``stage``, ``requests``, ``stream``,
  ``source_boundary``) directly onto native ``LogicalOpNode`` records emitted by
  ``LogicalGraphBuilder``, and provide a thin ``# TEMP_B3_TO_B3B_BRIDGE``
  ``LogicalOpNode -> OpSpec`` projection for incremental Step 3a leaf migration.
[Invariants] ``_build_logical_node`` constructs zero ``OpSpec`` records, computes
  zero parallel legacy shapes or precomputed scalar budgets, ignores ``recipe``,
  and emits zero deprecated ``ports.input_shape``/``ports.output_shape`` slots.
[Timeouts & Locks] Pure O(nodes) construction and projection; no I/O or locks.
[Side-Effect Policy] No mutable state.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from mindie_agent.sim.ir import (
    leaf_specs,
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
    op_semantics,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    LogicalRole,
    SourceBoundaryKind,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import bridge_logical_to_op
from mindie_agent.sim.prediction.ssa.infer import _align_shape, _expand_sharded_shape
from mindie_agent.sim.prediction.ssa.params import (
    _DYNAMIC_QUANT_OPS_PER_ELEMENT,
    _NORM_OPS_PER_ELEMENT,
    _PAYLOAD_PORT,
    _RESIDUAL_NORM_OPS_PER_ELEMENT,
    _SINGLE_BLOCK_LAUNCH_SHAPE,
    _WEIGHT_PORT,
    AttentionMetadataParams,
    AttentionParams,
    CacheStoreParams,
    CollectiveParams,
    DynamicQuantParams,
    GroupedMatmulParams,
    MatmulParams,
    MoeRoutingParams,
    MoeTransportParams,
    NativeVectorParams,
    NormParams,
    RecurrentParams,
    SparseIndexerParams,
    SsaBridgePhase,
    VectorSsaParams,
    _EmittedRecord,
    _logical_bytes,
)
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorValue


def _ssa_role(phase: SsaBridgePhase) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    return phase


def _tensor_geometry(port: PortName, value: TensorValue) -> op_domain_contracts.TensorGeometry:
    lay = value.layout
    decl = op_domain_contracts.TensorLayoutDeclaration(
        Slot.of(lay.shape), lay.strides,
        Slot.of(lay.storage_shape) if lay.storage_shape else EMPTY_SLOT, offset=lay.offset,
    )
    return op_domain_contracts.TensorGeometry(
        port, Slot.of(value.dtype), Slot.of(lay.shape), Slot.of(decl),
        producer=Slot.of(NodeId(value.producer)) if value.producer else EMPTY_SLOT,
        producer_port=Slot.of(PortName(str(value.output))),
    )


def _lowering_from_native_call(
    native_call: Slot[op_domain_contracts.NativeCallDeclaration],
) -> op_execution_contracts.OpLoweringContract:
    if not native_call.present:
        return op_execution_contracts.OpLoweringContract()
    call = native_call.value
    abi_symbol = Slot.of(SymbolName(call.abi_id.value)) if call.abi_id.present and call.abi_id.value else EMPTY_SLOT
    nat_kind = Slot.of(SymbolName(call.native_kinds[0])) if call.native_kinds else abi_symbol
    return op_execution_contracts.OpLoweringContract(
        aclnn_symbol=abi_symbol, native_kind=nat_kind, native_kinds=tuple(SymbolName(k) for k in call.native_kinds),
        implementation=call.implementation, native_source=call.source, native_implementation=native_call,
    )


def _matmul_contracts(
    record: _EmittedRecord, mm: MatmulParams,
) -> tuple[op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract]:
    in_dtype = record.inputs[0][1].dtype
    out_dtype = record.node.logical_outputs[0].dtype
    w_dtype = mm.weight_dtype.value_or(in_dtype)
    compute_dt = mm.compute_dtype.value_or(in_dtype)
    quant = op_contracts.OpQuantContract(
        input_dtype=Slot.of(in_dtype), weight_dtype=Slot.of(w_dtype), output_dtype=Slot.of(out_dtype),
        compute_dtype=Slot.of(compute_dt), accum_dtype=Slot.of(mm.accum_dtype),
        input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_dtype.value)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype.value)),
    )
    execution = op_execution_contracts.OpExecutionContract(
        lowering=op_execution_contracts.OpLoweringContract(program_kind=Slot.of("matmul")),
        matrix=Slot.of(op_extended_contracts.MatrixExecutionDeclaration(b_transposed=Slot.of(mm.transpose_b))),
    )
    return quant, execution


def _grouped_matmul_contracts(
    record: _EmittedRecord, gm: GroupedMatmulParams, shape: tuple[int, ...],
) -> tuple[
    op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract,
    tuple[op_domain_contracts.TensorGeometry, ...],
]:
    in_val, out_dtype = record.inputs[0][1], record.node.logical_outputs[0].dtype
    in_dtype, w_dtype = in_val.dtype, gm.weight_dtype.value_or(in_val.dtype)
    compute_dt = gm.compute_dtype.value_or(in_dtype)
    m_dim = math.prod(in_val.layout.shape[:-1]) if len(in_val.layout.shape) > 1 else 1
    k_dim, n_dim = in_val.layout.shape[-1], shape[-1]
    active_groups = sum(1 for r in gm.group_rows if r > 0) if gm.group_rows else gm.weight_shape[0]
    weight_bytes = active_groups * _logical_bytes(gm.weight_shape[1:], w_dtype)
    quant = op_contracts.OpQuantContract(
        input_dtype=Slot.of(in_dtype), weight_dtype=Slot.of(w_dtype), output_dtype=Slot.of(out_dtype),
        compute_dtype=Slot.of(compute_dt), accum_dtype=Slot.of(gm.accum_dtype),
        activation_format=Slot.of(in_dtype),
        input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_dtype.value)),
        weight_layout=Slot.of(gm.weight_layout),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype.value)),
        compute_format=Slot.of(op_enums.parse_numeric_format(compute_dt.value)),
        packed_weight_bytes=Slot.of(weight_bytes),
        matrix_epilogue=gm.epilogue,
    )
    allocated = gm.capacity_rows.value_or(m_dim)
    grouped_params = leaf_specs.GroupedMatrixParams(
        group_rows=gm.group_rows, group_list=gm.group_rows if gm.group_list_encoding == "count" else (),
        group_list_type=gm.group_list_encoding if gm.group_rows else "none", allocated_rows=allocated,
    )
    execution = op_execution_contracts.OpExecutionContract(
        lowering=op_execution_contracts.OpLoweringContract(
            program_kind=Slot.of("matmul"), matrix_groups=Slot.of(active_groups),
            matrix_group_rows=gm.group_rows, matrix_weight_bank_groups=Slot.of(gm.weight_shape[0]),
        ),
        matrix=Slot.of(op_extended_contracts.MatrixExecutionDeclaration(
            variant=Slot.of("grouped_gemm"), b_transposed=Slot.of(gm.transpose_b),
            expert_rows=Slot.of(gm.group_rows) if gm.group_rows else EMPTY_SLOT,
            matrix_capacity_rows=gm.capacity_rows,
            matrix_input_capacity_shape=Slot.of((gm.capacity_rows.value, k_dim)) if gm.capacity_rows.present else EMPTY_SLOT,
            matrix_output_capacity_shape=Slot.of((gm.capacity_rows.value, n_dim)) if gm.capacity_rows.present else EMPTY_SLOT,
            group_list_values=Slot.of(gm.group_rows) if gm.group_rows else EMPTY_SLOT,
            grouped=Slot.of(grouped_params), mx_quant=gm.mx_quant,
        )),
    )
    w_storage = gm.weight_storage_shape.value_or(gm.weight_shape)
    weight_geom = op_domain_contracts.TensorGeometry(
        _WEIGHT_PORT, Slot.of(w_dtype), Slot.of(gm.weight_shape),
        Slot.of(op_domain_contracts.TensorLayoutDeclaration(
            shape=Slot.of(gm.weight_shape), storage_shape=Slot.of(w_storage), format=gm.weight_layout,
        )),
    )
    return quant, execution, (weight_geom,)


def _attention_contracts(
    record: _EmittedRecord, attn: AttentionParams, shape: tuple[int, ...],
    tensor_inputs: tuple[op_domain_contracts.TensorGeometry, ...],
) -> tuple[
    op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract,
    tuple[op_domain_contracts.TensorGeometry, ...],
]:
    attn_geom = (
        attn.attention_contract.value.geometry if attn.attention_contract.present
        else attn.attention_spec.value if attn.attention_spec.present else None
    )
    attn_heads = (
        Slot.of(attn_geom.num_q_heads) if attn_geom is not None and attn_geom.num_q_heads > 0
        else Slot.of(attn.semantics.value.q_heads_local) if attn.semantics.present
        else Slot.of(shape[-2]) if len(shape) >= 3 else EMPTY_SLOT
    )
    attn_head_dim = (
        Slot.of(attn_geom.head_dim) if attn_geom is not None and attn_geom.head_dim > 0
        else Slot.of(record.inputs[0][1].layout.shape[-1]) if record.inputs else EMPTY_SLOT
    )
    attn_v_dim = (
        Slot.of(attn.v_head_dim) if attn.v_head_dim > 0
        else Slot.of(attn_geom.v_head_dim) if attn_geom is not None and attn_geom.v_head_dim > 0
        else Slot.of(shape[-1]) if len(shape) >= 3 else EMPTY_SLOT
    )
    k_val = next((v for p, v in record.inputs if p.value in {"k", "key"}), None)
    context_rows = (
        attn.global_kv_rows if attn.global_kv_rows.present
        else Slot.of(k_val.layout.shape[0]) if k_val is not None and k_val.layout.shape
        else EMPTY_SLOT
    )
    if attn.physical_kv_rows.present:
        phys_kv = attn.physical_kv_rows.value
        updated_inputs: list[op_domain_contracts.TensorGeometry] = []
        for geom_in in tensor_inputs:
            if geom_in.port.value in {"k", "key"} and geom_in.shape.present and geom_in.shape.value:
                k_shape = geom_in.shape.value
                if phys_kv < k_shape[0]:
                    raise ModelingError(f"ssa_attention_physical_kv_rows_below_logical:{phys_kv}<{k_shape[0]}")
                k_storage = (phys_kv, *k_shape[1:])
                base_layout = (
                    geom_in.layout.value if geom_in.layout.present
                    else op_domain_contracts.TensorLayoutDeclaration(shape=Slot.of(k_shape))
                )
                geom_in = replace(geom_in, layout=Slot.of(replace(base_layout, storage_shape=Slot.of(k_storage))))
            updated_inputs.append(geom_in)
        tensor_inputs = tuple(updated_inputs)
    lowering = (
        op_execution_contracts.OpLoweringContract(native_kind=Slot.of(attn.attention_contract.value.abi))
        if attn.attention_contract.present else op_execution_contracts.OpLoweringContract()
    )
    execution = op_execution_contracts.OpExecutionContract(
        attention=op_execution_contracts.OpAttentionContract(
            attention_contract=attn.attention_contract, kv_layout=Slot.of(attn.kv_layout),
            query_rows=Slot.of(record.inputs[0][1].layout.shape[0]),
            context_rows=context_rows, physical_query_rows=attn.physical_query_rows,
            heads=attn_heads, head_dim=attn_head_dim, v_head_dim=attn_v_dim,
        ),
        lowering=lowering,
    )
    quant = (
        op_contracts.OpQuantContract(
            query_dtype=Slot.of(attn_geom.query_dtype), kv_cache_dtype=Slot.of(attn_geom.kv_dtype),
            output_dtype=Slot.of(attn_geom.output_dtype),
        )
        if attn_geom is not None else op_contracts.EMPTY_OP_QUANT_CONTRACT
    )
    return quant, execution, tensor_inputs


def _vector_contracts(
    vec: VectorSsaParams, out_dtype: DTypeCode,
) -> tuple[op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract]:
    quant = (
        op_contracts.OpQuantContract(output_dtype=Slot.of(out_dtype), compute_dtype=vec.compute_dtype)
        if vec.compute_dtype.present else op_contracts.EMPTY_OP_QUANT_CONTRACT
    )
    execution = (
        op_execution_contracts.OpExecutionContract(lowering=_lowering_from_native_call(vec.native_call))
        if vec.native_call.present else op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT
    )
    return quant, execution


def _build_logical_node(
    record: _EmittedRecord,
    *,
    stage: int,
    requests: tuple[str, ...],
    role: LogicalRole,
    layer_idx: int | None = None,
    stream: str = "",
) -> LogicalOpNode:
    """Assemble one complete, strongly-typed SSA ``LogicalOpNode`` directly from ``record``."""
    node = record.node
    primary_out = node.logical_outputs[0]
    primary_val = record.outputs[0]
    shape = primary_out.shape
    storage_shape = primary_val.layout.storage_shape if primary_val.layout.storage_shape else shape
    input_bindings = tuple(dict.fromkeys(
        op_contracts.PortBindingRecord(NodeId(v.producer), PortName(str(v.output)))
        for _, v in record.inputs if v.producer
    ))
    control_edges = tuple(op_contracts.ControlEdgeRecord(NodeId(dep)) for dep in node.control_deps)
    tensor_inputs = tuple(_tensor_geometry(p, v) for p, v in record.inputs)
    tensor_outputs = tuple(_tensor_geometry(PortName(str(v.output)), v) for v in record.outputs)
    primary_port: Slot[PortName] = EMPTY_SLOT
    quant = op_contracts.EMPTY_OP_QUANT_CONTRACT
    sharding = op_contracts.EMPTY_OP_SHARDING_CONTRACT
    execution = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT
    source_boundary: SourceBoundaryKind = ""
    if record.params.present:
        match record.params.value:
            case MatmulParams() as mm:
                quant, execution = _matmul_contracts(record, mm)
            case GroupedMatmulParams() as gm:
                quant, execution, extra_in = _grouped_matmul_contracts(record, gm, shape)
                tensor_inputs = (*tensor_inputs, *extra_in)
            case CollectiveParams() as comm:
                assembled = Slot.of(_expand_sharded_shape(shape, comm.sharding_spec)) if comm.sharding_spec.present else EMPTY_SLOT
                sharding = op_contracts.OpShardingContract(
                    group_axis=Slot.of(AxisName(comm.axis)), comm_axis=Slot.of(AxisName(comm.axis)),
                    collective=Slot.of(comm.kind), comm_group_size=Slot.of(comm.group_size),
                    assembled_shape=assembled,
                )
            case DynamicQuantParams() as dq:
                in_dtype, scale_spec = record.inputs[0][1].dtype, node.logical_outputs[1]
                tensor_outputs, primary_port = (), Slot.of(_PAYLOAD_PORT)
                quant = op_contracts.OpQuantContract(
                    input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)),
                    output_format=Slot.of(op_enums.parse_numeric_format(dq.payload_dtype.value)),
                    activation_group_size=Slot.of(shape[-1] if dq.group == 0 else dq.group),
                    activation_scale_shape=Slot.of(scale_spec.shape),
                    activation_scale_format=Slot.of(op_enums.parse_scale_format(dq.scale_dtype.value)),
                    activation_scale_bytes=Slot.of(float(scale_spec.logical_bytes)),
                )
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=op_execution_contracts.OpLoweringContract(
                        native_kind=Slot.of(SymbolName("DynamicMxQuant" if dq.mx_block else "DynamicQuant")),
                    ),
                )
            case NormParams() as nm:
                norm_label: op_enums.NormKind = (
                    "layernorm" if nm.kind == "layernorm"
                    else "gated_rmsnorm" if nm.kind == "gated_rmsnorm" else "rmsnorm"
                )
                execution = op_execution_contracts.OpExecutionContract(pointwise=op_execution_contracts.OpPointwiseContract(
                    norm_type=Slot.of(norm_label), norm_eps=nm.eps, norm_weight_offset=Slot.of(nm.gamma_offset),
                    norm_has_weight=Slot.of(nm.has_weight), norm_has_bias=Slot.of(nm.has_norm_bias),
                    hidden_size=Slot.of(shape[-1]) if shape else EMPTY_SLOT,
                ))
            case VectorSsaParams() as vec:
                quant, execution = _vector_contracts(vec, primary_out.dtype)
                if vec.sharding_spec.present:
                    sharding = op_contracts.OpShardingContract(
                        assembled_shape=Slot.of(_expand_sharded_shape(shape, vec.sharding_spec)),
                    )
            case AttentionParams() as attn:
                quant, execution, tensor_inputs = _attention_contracts(record, attn, shape, tensor_inputs)
            case SparseIndexerParams() as idx:
                spec = idx.spec
                quant = op_contracts.OpQuantContract(
                    query_dtype=Slot.of(spec.query_dtype), kv_cache_dtype=Slot.of(spec.cache_dtype),
                    weight_dtype=Slot.of(spec.head_weight_dtype), output_dtype=Slot.of(primary_out.dtype),
                    selection_output_dtype=Slot.of(primary_out.dtype) if spec.fused_topk else EMPTY_SLOT,
                )
                execution = op_execution_contracts.OpExecutionContract(
                    attention=op_execution_contracts.OpAttentionContract(
                        query_rows=Slot.of(spec.query_tokens), heads=Slot.of(spec.index_heads),
                        head_dim=Slot.of(spec.index_dim), sel_topk=Slot.of(spec.topk_items),
                        compress_ratio=Slot.of(spec.compress_ratio),
                        page_size=Slot.of(spec.page_size) if spec.page_size else EMPTY_SLOT,
                    ),
                    lowering=_lowering_from_native_call(idx.native_call),
                    kernels=Slot.of(op_extended_contracts.KernelExecutionDeclarations(sparse_indexer=Slot.of(spec))),
                )
            case AttentionMetadataParams() as meta:
                call = meta.metadata_call
                tensor_inputs = call.inputs if call.inputs else tensor_inputs
                tensor_outputs = call.outputs
                source_boundary = "kernel"
                nat_sym = (
                    Slot.of(SymbolName(call.abi_id.value)) if call.abi_id.present and call.abi_id.value
                    else Slot.of(SymbolName(call.native_kinds[0])) if call.native_kinds else EMPTY_SLOT
                )
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=op_execution_contracts.OpLoweringContract(
                        kernel=nat_sym, native_kind=nat_sym, implementation=call.implementation,
                        execution_core=Slot.of("aicpu"), invocation_class=Slot.of("aicpu"),
                        metadata_schedule=meta.schedule, source=call.source, metadata_call=Slot.of(call),
                        metadata_batch=call.batch,
                    ),
                    attention=op_execution_contracts.OpAttentionContract(
                        heads=Slot.of(meta.heads), head_dim=Slot.of(meta.head_dim),
                        sel_topk=Slot.of(meta.sel_topk) if meta.sel_topk else EMPTY_SLOT,
                        physical_query_rows=call.query_rows, sequences=meta.sequences,
                        region_csa=Slot.of(True) if meta.region_csa else EMPTY_SLOT,
                    ),
                )
            case CacheStoreParams() as cs:
                execution = op_execution_contracts.OpExecutionContract(
                    attention=op_execution_contracts.OpAttentionContract(
                        cache_format=cs.cache_format, cache_kind=cs.cache_kind,
                        direct_cache_write=Slot.of(cs.direct_cache_write),
                        kv_plane_count=cs.kv_plane_count, kv_layout=Slot.of(cs.kv_layout),
                    ),
                    memory=op_execution_contracts.OpMemoryContract(
                        cache_row_bytes=Slot.of(float(cs.row_bytes.value)) if cs.row_bytes.present else EMPTY_SLOT,
                    ),
                )
            case MoeTransportParams() as mt:
                if mt.world_size > 1:
                    coll: op_contracts.CollectiveKind = "alltoallv" if mt.kind == "alltoallv" else "alltoall"
                    sharding = op_contracts.OpShardingContract(
                        group_axis=Slot.of(AxisName(mt.axis)), comm_axis=Slot.of(AxisName(mt.axis)),
                        comm_group_size=Slot.of(mt.world_size), collective=Slot.of(coll),
                    )
                if mt.megamoe_geometry.present:
                    source_boundary = "kernel"
                transport_decl = (
                    Slot.of(op_extended_contracts.TransportExecutionDeclaration(moe_dispatch=mt.dispatch_spec))
                    if mt.dispatch_spec.present else EMPTY_SLOT
                )
                execution = op_execution_contracts.OpExecutionContract(
                    moe=op_execution_contracts.OpMoeContract(
                        megamoe_geometry=mt.megamoe_geometry, routing_realization=mt.routing,
                    ),
                    transport=transport_decl,
                )
            case MoeRoutingParams() as mr:
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=_lowering_from_native_call(mr.native_call),
                    kernels=Slot.of(op_extended_contracts.KernelExecutionDeclarations(routing=mr.routing_spec)) if mr.routing_spec.present else EMPTY_SLOT,
                )
            case RecurrentParams() as rec:
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=_lowering_from_native_call(rec.native_call),
                    kernels=Slot.of(op_extended_contracts.KernelExecutionDeclarations(recurrent=rec.recurrent_spec)) if rec.recurrent_spec.present else EMPTY_SLOT,
                )
            case NativeVectorParams() as nv:
                if nv.sharding_spec.present:
                    sharding = op_contracts.OpShardingContract(
                        assembled_shape=Slot.of(_expand_sharded_shape(shape, nv.sharding_spec)),
                    )
                execution = op_execution_contracts.OpExecutionContract(lowering=_lowering_from_native_call(nv.native_call))
    out_layout_decl = (
        Slot.of(op_domain_contracts.TensorLayoutDeclaration(
            shape=Slot.of(shape), strides=primary_val.layout.strides,
            storage_shape=Slot.of(storage_shape), offset=primary_val.layout.offset,
        ))
        if storage_shape != shape else EMPTY_SLOT
    )
    ports = op_contracts.OpPortContract(
        input_bindings=Slot.of(input_bindings) if input_bindings else EMPTY_SLOT,
        control_edges=Slot.of(control_edges) if control_edges else EMPTY_SLOT,
        primary_output=primary_port, tensor_inputs=tensor_inputs, tensor_outputs=tensor_outputs,
        output_layout=out_layout_decl, affine_realizations=record.realizations,
        component_exit=Slot.of(True) if node.is_component_exit else EMPTY_SLOT,
        published_call_output=Slot.of(PortName(node.published_call_output_port.value)) if node.published_call_output_port.present else EMPTY_SLOT,
        materialized=Slot.of(False) if node.semantic_kind == "view" else EMPTY_SLOT,
    )
    eff_layer = node.layer_idx if layer_idx is None else layer_idx
    eff_stream = record.stream if record.stream else stream
    return replace(
        node, layer_idx=eff_layer, role=role, ports=ports, quant=quant, sharding=sharding,
        execution=execution, capture=record.capture, stage=stage, requests=requests,
        stream=eff_stream, source_boundary=source_boundary,
    )


# ---------------------------------------------------------------------------
# TEMP_B3_TO_B3B_BRIDGE: Single-point LogicalOpNode -> OpSpec projection
# ---------------------------------------------------------------------------


def _project_node_to_op(
    node: LogicalOpNode, *, phase: SsaBridgePhase | None, recipe: str,
) -> OpSpec:
    """# TEMP_B3_TO_B3B_BRIDGE: project one typed LogicalOpNode onto OpSpec via fusion_regions."""
    eff_phase: str = node.role if phase is None else phase
    base = bridge_logical_to_op(node, default_phase=eff_phase)
    shape = node.logical_outputs[0].shape if node.logical_outputs else base.local_shape
    out_lay = node.ports.output_layout
    storage_shape = (
        out_lay.value.storage_shape.value
        if out_lay.present and out_lay.value.storage_shape.present else shape
    )
    sem_shape = local_shape = shape
    padded_shape = launch_shape = storage_shape
    in_bytes = float(sum(s.logical_bytes for s in node.logical_inputs))
    out_bytes = float(sum(s.logical_bytes for s in node.logical_outputs))
    flops, vector_ops, link_bytes = 0.0, 0.0, 0.0
    mte2_bytes, mte3_bytes = in_bytes, out_bytes
    dtype_str = base.dtype
    layout_str = node.execution.attention.kv_layout.value if node.execution.attention.kv_layout.present else "ND"
    is_sparse_idx = node.execution.kernels.present and node.execution.kernels.value.sparse_indexer.present
    is_attn_meta = node.execution.lowering.metadata_call.present
    is_grouped = node.execution.matrix.present and node.execution.matrix.value.variant == Slot.of("grouped_gemm")
    is_dense_mm = (
        node.execution.lowering.program_kind == Slot.of("matmul")
        and not is_grouped and not node.execution.moe.megamoe_geometry.present
        and bool(node.logical_inputs) and bool(node.logical_inputs[0].shape)
        and bool(node.logical_outputs) and bool(node.logical_outputs[0].shape)
    )
    if is_dense_mm:
        in_spec, out_spec = node.logical_inputs[0], node.logical_outputs[0]
        m_dim = math.prod(in_spec.shape[:-1]) if len(in_spec.shape) > 1 else 1
        k_dim, eff_n = in_spec.shape[-1], out_spec.shape[-1]
        n_dim = storage_shape[-1] if storage_shape else eff_n
        local_shape = (m_dim, n_dim, k_dim)
        sem_shape = (m_dim, eff_n, k_dim)
        if storage_shape[:-1] != out_spec.shape[:-1]:
            storage_m = math.prod(storage_shape[:-1]) if len(storage_shape) > 1 else 1
            padded_shape = launch_shape = (storage_m, n_dim, k_dim)
        else:
            padded_shape = launch_shape = local_shape
        flops = float(2 * m_dim * eff_n * k_dim)
        w_dtype = node.quant.weight_dtype.value_or(in_spec.dtype)
        mte2_bytes = in_bytes + float(_logical_bytes((n_dim, k_dim), w_dtype))
        mte3_bytes = float(_logical_bytes((*in_spec.shape[:-1], n_dim), out_spec.dtype))
        if node.quant.compute_dtype.present:
            dtype_str = node.quant.compute_dtype.value.value
    elif is_grouped and node.logical_inputs and node.logical_inputs[0].shape and shape:
        in_spec = node.logical_inputs[0]
        m_dim = math.prod(in_spec.shape[:-1]) if len(in_spec.shape) > 1 else 1
        k_dim, n_dim = in_spec.shape[-1], shape[-1]
        sem_shape = local_shape = (m_dim, n_dim, k_dim)
        cap = node.execution.matrix.value.matrix_capacity_rows
        padded_shape = launch_shape = (cap.value, n_dim, k_dim) if cap.present else local_shape
        flops = float(2 * m_dim * n_dim * k_dim)
        if node.quant.matrix_epilogue.present:
            vector_ops = node.quant.matrix_epilogue.value.operations_per_output * m_dim * n_dim
        mte2_bytes = in_bytes + float(node.quant.packed_weight_bytes.value_or(0))
        if node.quant.compute_dtype.present:
            dtype_str = node.quant.compute_dtype.value.value
    elif node.execution.moe.megamoe_geometry.present:
        geom = node.execution.moe.megamoe_geometry.value
        if node.sharding.comm_group_size.value_or(1) > 1:
            link_bytes = float(geom.dispatch_link_bytes + geom.combine_link_bytes)
        flops = float(geom.projection_flops(
            geom.base.width.value_or(shape[-1] if shape else 0), ungated=False, mode_one=False,
        ))
    elif node.sharding.collective.present and node.quant_role == "collective" and node.logical_inputs and node.logical_outputs:
        mte2_bytes = mte3_bytes = 0.0
        coll = node.sharding.collective.value
        gs = node.sharding.comm_group_size.value_or(1)
        base_b = node.logical_inputs[0].logical_bytes if coll != "reduce_scatter" else node.logical_outputs[0].logical_bytes
        if coll == "allreduce":
            link_bytes = float((2 * (gs - 1) / gs) * base_b)
        elif coll == "alltoall":
            link_bytes = float(((gs - 1) / gs) * base_b)
        elif coll == "alltoallv":
            link_bytes = float(max(base_b, node.logical_outputs[0].logical_bytes))
        else:
            link_bytes = float((gs - 1) * base_b)
    elif node.semantic_kind == "quantize" and node.ports.primary_output == Slot.of(_PAYLOAD_PORT) and node.logical_inputs:
        dtype_str = node.logical_inputs[0].dtype.value
        vector_ops = float(math.prod(shape) * _DYNAMIC_QUANT_OPS_PER_ELEMENT)
    elif node.semantics.present and isinstance(node.semantics.value, op_semantics.NormPointwiseSemantics):
        has_res = node.semantics.value.residual_order != "none"
        vector_ops = float(math.prod(shape) * (_RESIDUAL_NORM_OPS_PER_ELEMENT if has_res else _NORM_OPS_PER_ELEMENT))
    elif node.semantics.present and isinstance(node.semantics.value, op_semantics.VectorSemantics):
        vector_ops = float(sum(term.operations for term in node.semantics.value.terms))
    elif is_attn_meta:
        call = node.execution.lowering.metadata_call.value
        if call.batch.present and call.query_rows.present:
            sem_shape = local_shape = padded_shape = launch_shape = (call.batch.value, call.query_rows.value)
        mte3_bytes = float(sum(
            g.storage_bytes.value if g.storage_bytes.present else _logical_bytes(g.shape.value, g.dtype.value)
            for g in node.ports.tensor_outputs if g.shape.present and g.dtype.present
        ))
    elif node.execution.memory.cache_row_bytes.present and shape:
        mte3_bytes = float(shape[0] * node.execution.memory.cache_row_bytes.value)
    elif node.semantic_kind == "prefix_sum":
        launch_shape = _SINGLE_BLOCK_LAUNCH_SHAPE
    elif node.semantic_kind == "view":
        mte2_bytes = mte3_bytes = 0.0

    if node.sharding.assembled_shape.present and not is_dense_mm and not is_grouped:
        sem_shape = node.sharding.assembled_shape.value

    ports = node.ports
    if not is_sparse_idx and not is_attn_meta:
        in_shape_slot = (
            ports.input_shape if ports.input_shape.present
            else Slot.of(node.logical_inputs[0].shape) if node.logical_inputs else EMPTY_SLOT
        )
        out_shape_slot = (
            ports.output_shape if ports.output_shape.present
            else Slot.of(shape) if node.logical_outputs else EMPTY_SLOT
        )
        if in_shape_slot is not ports.input_shape or out_shape_slot is not ports.output_shape:
            ports = replace(ports, input_shape=in_shape_slot, output_shape=out_shape_slot)
    return replace(
        base, phase=eff_phase, semantic_shape=sem_shape, local_shape=local_shape,
        padded_shape=padded_shape, launch_shape=launch_shape, flops=flops,
        hbm_bytes=mte2_bytes + mte3_bytes, mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes,
        vector_ops=vector_ops, link_bytes=link_bytes, recipe=recipe, dtype=dtype_str,
        layout=layout_str, ports=ports,
    )


def logical_nodes_to_ops_bridge(
    nodes: Sequence[LogicalOpNode],
    *,
    phase: SsaBridgePhase | None = None,
    recipes: Mapping[str, str] | None = None,
) -> list[OpSpec]:
    """# TEMP_B3_TO_B3B_BRIDGE: single-point ``LogicalOpNode`` sequence to ``OpSpec`` bridge."""
    return [
        _project_node_to_op(
            node, phase=phase,
            recipe=recipes[node.op_id] if recipes is not None and node.op_id in recipes else "",
        )
        for node in nodes
    ]


def _apply_record_bridge_hints(op: OpSpec, record: _EmittedRecord) -> OpSpec:
    """# TEMP_B3_TO_B3B_BRIDGE: apply OpSpec-only record hints during Step 3a migration."""
    if not record.params.present:
        return op
    match record.params.value:
        case MatmulParams() as mm if mm.tile_alignment > 1:
            return replace(op, padded_shape=_align_shape(op.local_shape, mm.tile_alignment), launch_shape=op.local_shape)
        case GroupedMatmulParams() as gm if not gm.capacity_rows.present and gm.tile_alignment > 1:
            return replace(op, padded_shape=_align_shape(op.local_shape, gm.tile_alignment), launch_shape=op.local_shape)
        case AttentionMetadataParams() as meta if not meta.batch_query_grid:
            shape = record.node.logical_outputs[0].shape
            storage = record.outputs[0].layout.storage_shape if record.outputs[0].layout.storage_shape else shape
            return replace(op, semantic_shape=shape, local_shape=shape, padded_shape=storage, launch_shape=storage)
        case MoeTransportParams() as mt if mt.megamoe_geometry.present:
            geom = mt.megamoe_geometry.value
            width = geom.base.width.value_or(op.local_shape[-1] if op.local_shape else 0)
            return replace(op, flops=float(geom.projection_flops(width, ungated=mt.ungated, mode_one=mt.mode_one)))
        case MoeRoutingParams() as mr if mr.single_block_launch.present:
            launch = _SINGLE_BLOCK_LAUNCH_SHAPE if mr.single_block_launch.value else op.padded_shape
            return replace(op, launch_shape=launch)
        case _:
            return op
