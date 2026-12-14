# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile frontend graph occurrences into hub IR.

[Role] Re-export the Layer-5 hub lowering API from cohesive domain submodules.
[Invariants] Preserve graph lineage, strict acyclic internal DAG, and verified kernel ABI signatures.
[Timeouts & Locks] No blocking operations or locks in lowering.
[Side-Effect Policy] Read graph and ABI inputs and construct immutable IR records.
"""
from __future__ import annotations

from mindie_agent.sim.schema.step import RankOps

from .abi_ports_native import _bind_vector_native_abi
from .abi_query import _abi_query
from .affine import _communication_group, _rank_inputs
from .companions import (
    _kernel_companions,
    _symmetric_receive_buffers,
    _uses_1d_text_rope,
    companion_parent_id,
)
from .compile import _compile_rank, compile_logical_program, compile_plan
from .contractions import _bind_situ_mx
from .geometry import (
    _matrix_transposes,
    _typed_attention_geometry_tuple,
    _typed_rows_width,
)
from .kernel_spec import (
    _bind_triton_profile,
    _kernel_spec,
    validate_standalone_leaf_family,
)
from .logical import (
    _logical_attributes,
    logical_nodes,
    logical_program_nodes,
    logical_rank_nodes,
)
from .seal import (
    SealedSuperKernelProgram,
    SuperKernelTransaction,
    _superkernel_dcci_phase,
    seal_die_physics,
    seal_execution,
    seal_request_view,
    seal_superkernel_region,
)
from .specs_domain import _collective_spec, _uniform_moe_routing
from .specs_matrix_attn import (
    _attention_sequences,
    _attention_spec,
    _matrix_spec,
    _routing_link,
    _sparse_indexer_spec,
)
from .types import (
    ROPE_PRECOMPUTE_SYMBOL,
    PlanAbiResolver,
    _abi_dtype,
    _declared_abi_port,
    _same_rank_value,
)
from .values import _abi_ports, _layouts, _ordered_edges, _produced

__all__ = (
    "PlanAbiResolver",
    "ROPE_PRECOMPUTE_SYMBOL",
    "RankOps",
    "SealedSuperKernelProgram",
    "SuperKernelTransaction",
    "_abi_dtype",
    "_abi_ports",
    "_abi_query",
    "_attention_sequences",
    "_attention_spec",
    "_bind_situ_mx",
    "_bind_triton_profile",
    "_bind_vector_native_abi",
    "_collective_spec",
    "_communication_group",
    "_compile_rank",
    "_declared_abi_port",
    "_kernel_companions",
    "_kernel_spec",
    "_layouts",
    "_logical_attributes",
    "_matrix_spec",
    "_matrix_transposes",
    "_ordered_edges",
    "_produced",
    "_rank_inputs",
    "_routing_link",
    "_same_rank_value",
    "_sparse_indexer_spec",
    "_superkernel_dcci_phase",
    "_symmetric_receive_buffers",
    "_typed_attention_geometry_tuple",
    "_typed_rows_width",
    "_uniform_moe_routing",
    "_uses_1d_text_rope",
    "companion_parent_id",
    "compile_logical_program",
    "compile_plan",
    "logical_nodes",
    "logical_program_nodes",
    "logical_rank_nodes",
    "seal_die_physics",
    "seal_execution",
    "seal_request_view",
    "seal_superkernel_region",
    "validate_standalone_leaf_family",
)
