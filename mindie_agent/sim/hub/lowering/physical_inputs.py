# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical operand materialization, persistent buffer roles, and local producer tracing.

[Role] Resolve physical input operands, KV cache write destinations, native operand declarations,
       and executable local producer edges for compiled rank kernels.
[Invariants] Strictly pure projections over prepared rank values and typed IR contracts.
[Timeouts & Locks] Synchronous in-memory projections with no locks.
[Side-Effect Policy] Returns immutable operand tuples and TensorPortContract values.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.hub.graph_rewrite import (
    bound_operand as _bound_operand,
)
from mindie_agent.sim.hub.graph_rewrite import (
    hc_physical_inputs,
)
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.quant_indexer_builders import bind_indexer_v2_operands
from mindie_agent.sim.prediction.frontend.shared_expert_builders import (
    shared_gate_inputs,
    shared_swiglu_inputs,
    swiglu_boundary,
)
from mindie_agent.sim.prediction.values.typed import LoweringValue
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

from .affine import _RankInputs
from .geometry import _cache_write_bytes
from .semantics import _semantic_kind
from .types import (
    _AGMM_KINDS,
    _ATTN_RES_INPUTS,
    _INDEXER_FAMILIES,
    _PAIRED_MLA_BUFFER_PREFIX,
    _SCALE_OUTPUTS,
    _SCATTER_CACHE_NATIVE_KIND,
    _WEIGHTED_NORMS,
    _abi_dtype,
    _Edges,
    _is_attn_res,
    _is_hc_native_op,
    _is_paired_mla_pool_anchor,
    _kernels,
    _native_tensor_port,
    _RankOpsById,
    _text,
    _Values,
    _ValuesById,
)

_PA_NZ_LANE_BYTES_1B: Final[int] = 32
_PA_NZ_LANE_BYTES_2B: Final[int] = 16

_PERSISTENT_PORT_ROLES: Final[Mapping[str, str]] = MappingProxyType({
    "weight": "embedding_weight", "gamma": "norm_gamma", "k": "kv_cache", "k_descale": "kv_cache",
    "key_cache": "kv_cache", "value_cache": "kv_cache", "scale_cache": "kv_cache", "cos_sin_table": "rope_coefficients",
})


def _persistent_port_role(port_name: str, producer: str, rank: int) -> str | None:
    if producer.startswith(f"r{rank}:{_PAIRED_MLA_BUFFER_PREFIX}") and port_name in {"src", "k_cache", "ckv_cache"}:
        return "kv_cache"
    return _PERSISTENT_PORT_ROLES.get(port_name)


def _value_cache_source(
    op: OpSpec, inputs: _Values, by_id: _RankOpsById, values: _ValuesById,
    edges: Mapping[str, _Edges],
) -> LoweringValue:
    named = next((value for value in inputs if value["output"] in {"value", "v"}), None)
    if named is not None:
        return named
    payloads = tuple(value for value in inputs if value["output"] not in _SCALE_OUTPUTS)
    if len(payloads) == 2:
        return payloads[1]
    # Fused rotary can publish Q and K while V remains a view of the packed QKV.
    pending = [inputs[0]["producer"]]
    visited: set[str] = set()
    while pending:
        producer = pending.pop()
        if producer in visited or producer not in by_id:
            continue
        visited.add(producer)
        available = values[producer]
        named = next((value for value in available if value["output"] in {"value", "v"}), None)
        if named is not None:
            return named
        source = by_id[producer]
        packed_qkv = source.family == "qkv_projection" or (
            source.family in _AGMM_KINDS and any(
                origin.family.present and origin.family.value.value == "qkv_projection"
                for origin in source.execution.fusion.fused_origin_scopes
            )
        )
        if packed_qkv and available:
            return available[0]
        pending.extend(reversed(edges[producer][0]))
    raise ModelingError(f"cache_write_value_producer_required:{op.op_id}")


def _cache_write_operands(
    op: OpSpec, inputs: _Values, graph: LogicalModelGraph,
    rank: int, requests: tuple[RequestView, ...], by_id: _RankOpsById, prepared: _RankInputs,
) -> _Values:
    if not inputs or op.family not in {"cache_store", "kv_cache_write"}:
        return inputs
    planes = tuple((plane.port.value, plane.heads, plane.width, plane.dtype.value) for plane in op.ports.kv_ports)
    rows = op.local_shape[0]
    kind = op.execution.attention.cache_kind.text_or("")
    if not planes:
        write_bytes = _cache_write_bytes(op, by_id=by_id)
        is_scatter = (
            _text(op.execution.attention.cache_epilog) == _SCATTER_CACHE_NATIVE_KIND
            or _text(op.execution.lowering.native_kind) == _SCATTER_CACHE_NATIVE_KIND
        )
        if (
            (kind not in {"mla", "latent", "swa", "index_store", "index_scale_store"} and not is_scatter)
            or not rows or (not write_bytes and kind not in {"index_store", "index_scale_store"})
        ):
            return inputs
        width = (
            ceil(write_bytes / (rows * dtype_bytes(op.dtype)))
            if write_bytes else max(1, prod(op.local_shape[1:]))
        )
        planes = (("key", 1, width, op.dtype),)
    cache = graph.checkpoint_quant.cache_state_abi
    block = cache.kv_block_size_tokens
    blocks = sum(ceil((view.context + view.logical_q_len) / block) for view in requests if not view.padding)
    blocks = max(1, blocks, ceil(rows / block))
    if kind in {"index_store", "index_scale_store"} and cache.kv_pool_num_blocks.value_or(0) > 0:
        blocks = cache.kv_pool_num_blocks.value
    view = op.ports.kv_ports
    sources: _Values = (inputs[0],)
    if len(planes) == 2:
        sources += (_value_cache_source(op, inputs, by_id, prepared.values, prepared.edges),)
    prefix = "draft." if op.phase.startswith("draft") else ""
    if kind in {"index_store", "index_scale_store"} or (op.family == "kv_cache_write" and not view):
        prefix += "index.scale." if kind == "index_scale_store" else "index."
    payloads: list[LoweringValue] = list(inputs) if len(planes) == 1 else []
    destinations: list[LoweringValue] = []
    for (role, heads, width, dtype), source in zip(planes, sources, strict=True):
        if len(planes) == 2:
            payloads.append({
                **_bound_operand(role, source["dtype"], (rows, heads, width),
                                 producer=source["producer"], output=str(source["output"])),
                "value_id": source["value_id"],
            })
        name = f"{role}_cache"
        layout = op.execution.attention.kv_layout.value_or(cache.kv_layout)
        state_shape = (blocks, block, heads, width)
        if layout in {"NZ", "PA_NZ"}:
            lane = _PA_NZ_LANE_BYTES_1B if dtype_bytes(dtype) == 1 else _PA_NZ_LANE_BYTES_2B
            storage = (blocks, ceil(heads * width / lane), block, lane)
            layout = "PA_NZ"
        else:
            storage = state_shape
        destinations.append(_bound_operand(
            name, dtype, state_shape, producer=f"r{rank}:{prefix}l{op.layer}.{name}",
            layout=layout, storage_shape=storage,
        ))
    slot = op.quant.slot_dtype
    slot_dtype = _text(slot, "int64" if len(planes) == 1 else "int32")
    slots = _bound_operand("slot_mapping", slot_dtype, (rows,))
    return (*payloads, *destinations, slots)


def _is_norm_gamma_shift(op: OpSpec) -> bool:
    return (
        op.family == "elementwise" and not op.deps
        and op.quant.weight_offset.value_or(0.0) != 0.0
    )


def _declared_native_inputs(
    op: OpSpec, declaration: NativeCallDeclaration, inputs: _Values, by_id: _RankOpsById, values: _ValuesById,
    *, rank: int,
) -> _Values:
    positional = len(inputs) == len(declaration.inputs) and not any(port.producer.present for port in declaration.inputs)
    native_operands: list[LoweringValue] = []
    for index, geometry in enumerate(declaration.inputs):
        port = _native_tensor_port(geometry, op.dtype)
        producer = _text(geometry.producer)
        output = _text(geometry.producer_port)
        if producer and producer in values:
            source = next((value for value in values[producer] if not output or value["output"] == output), None)
            if source is None:
                raise ModelingError(f"native_operand_producer_port_missing:{op.op_id}:{producer}:{output}")
        elif producer:
            source = next((
                value for value in inputs if value["producer"] in by_id
                and producer in by_id[value["producer"]].contraction_source_ids
            ), None)
            if source is None:
                raise ModelingError(f"native_operand_producer_missing:{op.op_id}:{producer}")
        else:
            source = next((value for value in inputs if (
                ("consumer_field" in value and value["consumer_field"] == port.role)
                or value["output"] == port.role
            )), inputs[index] if positional else None)
        dtype, shape = port.dtype, port.shape
        if source is not None:
            producer, output = source["producer"], str(source["output"])
            if _abi_dtype(source["dtype"]) != dtype and geometry.producer_port.present:
                # Native byte views retain the producer's storage type on the physical edge.
                storage_shape = tuple(source["storage_shape"])
                if prod(storage_shape) * dtype_bytes(source["dtype"]) != prod(shape) * dtype_bytes(dtype):
                    raise ModelingError(f"native_operand_view_size_mismatch:{op.op_id}:{port.role}")
                dtype, shape = source["dtype"], storage_shape
        elif not producer and op.family == "indexer_quant_cache" and port.role in {"key_cache", "scale_cache"}:
            prefix = "draft." if op.phase.startswith("draft") else ""
            prefix += "index.scale." if port.role == "scale_cache" else "index."
            producer = f"r{rank}:{prefix}l{op.layer}.{port.role}"
            output = port.role
        native_operands.append(_bound_operand(port.role, dtype, shape, layout=port.layout, producer=producer, output=output))
    return tuple(native_operands)


def _physical_inputs(
    op: OpSpec, inputs: _Values, graph: LogicalModelGraph,
    rank: int, vocab_size: int, hidden_size: int, requests: tuple[RequestView, ...],
    by_id: _RankOpsById, prepared: _RankInputs, *, embedding_tp: int, ideal: bool,
) -> _Values:
    if _is_attn_res(op):
        geometry = {port.port.value: port for port in op.ports.tensor_inputs}
        operands: list[LoweringValue] = []
        for role in _ATTN_RES_INPUTS:
            port = geometry.get(role)
            if port is None or not port.shape.present:
                continue
            source_id = port.producer.value.value if port.producer.present else ""
            source_port = port.producer_port.value.value if port.producer_port.present else ""
            if source_id and source_id != "analysis_input" and source_id not in by_id:
                resolved = next((
                    value for value in inputs
                    if (parent := by_id.get(value["producer"])) is not None
                    and source_id in parent.contraction_source_ids
                ), None)
                if resolved is None:
                    raise ModelingError(f"attn_res_operand_producer_missing:{op.op_id}:{role}:{source_id}")
                source_id, source_port = resolved["producer"], str(resolved["output"])
            if source_id and source_id != "analysis_input" and not source_port:
                source_op = by_id[source_id]
                source_port = (
                    "prefix_out" if role == "prefix_sum" and _is_attn_res(source_op)
                    else str(prepared.values[source_id][0]["output"])
                )
            operands.append(_bound_operand(
                role, port.dtype.value_or(DTypeCode(op.dtype)).value, port.shape.value,
                producer=source_id, output=source_port,
            ))
        return tuple(operands)
    if _text(op.execution.lowering.native_kind) == cann_symbols.KvRmsNormRopeCacheV2:
        inputs_by_role = {field: value for value in inputs if (field := value.get("consumer_field")) is not None}
        rope, latent = (inputs_by_role[name] for name in ("k_cache", "ckv_cache"))
        projection = next(value for value in inputs if value["producer"].endswith(".kv_a"))
        rows = op.local_shape[0]
        latent_width, rope_width = latent["logical_shape"][-1], rope["logical_shape"][-1]
        model_input = _bound_operand(
            "kv", op.dtype, (rows, 1, 1, latent_width + rope_width),
            producer=projection["producer"], output=str(projection["output"]),
        )
        plane_inputs = []
        for plane in (rope, latent):
            anchor = by_id[plane["producer"]]
            plane_inputs.append(
                {**plane, "producer": f"r{rank}:{_PAIRED_MLA_BUFFER_PREFIX}{anchor.ports.alias_of.value.value}"}
                if _is_paired_mla_pool_anchor(anchor) else plane
            )
        coeff_shape = (rows, 1, 1, rope_width)
        return (
            model_input,
            _bound_operand("gamma", op.dtype, (latent_width,),
                           producer=f"r{rank}:{projection['producer'].removesuffix('.kv_a')}.kv_norm.gamma"),
            _bound_operand("cos", op.dtype, coeff_shape),
            _bound_operand("sin", op.dtype, coeff_shape),
            _bound_operand("index", "int64", (rows,)),
            *plane_inputs,
        )
    if (indexer := _kernels(op).sparse_indexer).present and indexer.value.quant_v2_reduction.present:
        return bind_indexer_v2_operands(op, inputs, prepared.values, rank)
    if _is_hc_native_op(op):
        return hc_physical_inputs(op, inputs, by_id, rank=rank)
    if op.family in {"silu", "activation"} and len(inputs) == 1:
        rebound = hc_physical_inputs(op, inputs, by_id, rank=rank)
        if rebound is not inputs:
            return rebound
    boundary = swiglu_boundary(op).text_or()
    if boundary == "shared_dequant":
        return shared_swiglu_inputs(op, inputs)
    if boundary == "shared_accumulator":
        return shared_gate_inputs(op, inputs)
    if boundary == "grouped_epilogue":
        return tuple({**value, "layout_name": "FRACTAL_NZ"} if value["role"] == "weight" else value for value in inputs)
    if op.phase == "decode" and _semantic_kind(op) == "attention":
        inputs = tuple(
            {**value, "consumer_field": "kv_cache"}
            if value["output"] == "output" and (producer := by_id.get(value["producer"])) is not None
            and producer.family == "cache_store" else value
            for value in inputs
        )
    if op.family in _INDEXER_FAMILIES:
        prefix = "draft." if op.phase.startswith("draft") else ""
        inputs = tuple(
            {
                **value,
                "producer": f"r{rank}:{prefix}{'index.scale.' if value['output'] == 'scale_cache' else 'index.'}l{op.layer}.{value['output']}",
            }
            if value["output"] in {"key_cache", "scale_cache"}
            and (producer := by_id.get(value["producer"])) is not None
            and producer.family == "indexer_quant_cache"
            else value
            for value in inputs
        )
    if op.family == "embedding":
        width = op.local_shape[-1] if len(op.local_shape) > 1 else hidden_size
        rows = prod(op.local_shape) // width
        vocab = vocab_parallel_rows(vocab_size, 1 if op.sharding.replicated.value_or(False) else embedding_tp)
        buffer_id = (
            f"r{rank}:embedding_weight" if op.execution.token_work.embedding_role == Slot.of("vocab")
            else f"r{rank}:{op.op_id}.embedding_weight"
        )
        ids = next((value for value in inputs if value["dtype"] in {"int32", "int64"}), None)
        token_ids = (_bound_operand("token_ids", "int64", (rows,)) if ids is None else {**ids, "consumer_field": "token_ids"})
        return _bound_operand("weight", op.dtype, (vocab, width), producer=buffer_id), token_ids
    if op.execution.pointwise.vocab_mask.value_or(False):
        return (*inputs, _bound_operand("mask", "bool", (op.local_shape[0], 1)))
    if _is_norm_gamma_shift(op):
        return (*inputs, _bound_operand(
            "gamma", op.dtype, op.local_shape, producer=f"r{rank}:{op.op_id.removesuffix('.gamma_shift')}.gamma",
            output="weight",
        ))
    if op.family in _WEIGHTED_NORMS:
        inputs = tuple(
            {**value, "consumer_field": "gamma"}
            if ((source := by_id.get(value["producer"])) is not None and _is_norm_gamma_shift(source))
            else value for value in inputs
        )
        if not inputs and not graph.nodes_by_rank:
            # Isolated replay times producer events separately from this call.
            dtype = op.quant.input_format.text_or(op.dtype)
            roles = ("x1", "x2") if op.family in {"add_rmsnorm", "add_rmsnorm_quant"} else ("x",)
            inputs = tuple(_bound_operand(role, dtype, op.local_shape) for role in roles)
    if (
        op.family in _WEIGHTED_NORMS and op.execution.pointwise.norm_has_weight.value_or(True)
        and not any(value.get("consumer_field", value["output"]) in {"gamma", "weight"} for value in inputs)
    ):
        width = op.execution.pointwise.reduction_width.value_or(op.execution.pointwise.hidden_size.value_or(op.local_shape[-1]))
        dtype = _text(op.quant.norm_parameter_dtype) or _text(op.quant.norm_weight_dtype) or op.dtype
        inputs = (*inputs, _bound_operand("gamma", dtype, (width,), producer=f"r{rank}:{op.op_id}.gamma", output="weight"))
    native = op.execution.lowering.native_implementation
    if not ideal and native.present and native.value.abi_id.present and native.value.inputs and native.value.outputs:
        return _declared_native_inputs(op, native.value, inputs, by_id, prepared.values, rank=rank)
    return _cache_write_operands(op, inputs, graph, rank, requests, by_id, prepared)


def _local_producer(
    port: TensorPortContract, op: OpSpec, rank: int, by_id: _RankOpsById, prepared: _RankInputs,
) -> TensorPortContract:
    producer = port.producer_op_id
    if not producer or (_persistent_port_role(port.port_name, producer, rank) and producer.startswith(f"r{rank}:")):
        return port
    if producer == "analysis_input":
        # Body replay schedules this input externally, without a rank-local launch.
        return replace(port, producer_op_id="")
    source = by_id.get(producer)
    if source is None:
        raise ModelingError(f"input_port_producer_required:{op.op_id}:{port.port_name}:{producer}")
    if source.stage != op.stage:
        # Pipeline payloads arrive from a peer rank, outside this rank's kernel graph.
        return replace(port, producer_op_id="")
    if producer in prepared.executable_edges:
        return port

    # A structural view has no launch. Follow its data edges to the
    # allocation that the view references, leaving ABI shapes untouched.
    parents = prepared.edges[producer][0]
    if not parents:
        return replace(port, producer_op_id="")
    parent = next(
        (dep for dep in parents if any(value["output"] == port.producer_port_name for value in prepared.values[dep])),
        parents[0],
    )
    result = next((value["output"] for value in prepared.values[parent] if value["output"] == port.producer_port_name), None)
    if result is None and prepared.values[parent]:
        result = str(prepared.values[parent][0]["output"])
    return _local_producer(
        replace(port, producer_op_id=parent, producer_port_name=result or port.producer_port_name),
        op, rank, by_id, prepared,
    )
