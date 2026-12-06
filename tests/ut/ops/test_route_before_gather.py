#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""CPU unit tests for route-before-gather.

The production helpers are dependency-free (torch only), so this file also runs
on a host without vLLM installed by loading the module from its path.
"""

import importlib.util
import os
import pathlib
import sys
import unittest
from unittest.mock import patch

import torch

_MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops" / "fused_moe" / "route_before_gather.py"
)


def _load_helpers():
    try:
        from vllm_ascend.ops.fused_moe import route_before_gather as helpers
    except ModuleNotFoundError:
        # CPU-only dev hosts may not have vllm installed; the helper module has
        # no package-internal imports, so load it straight from disk.
        spec = importlib.util.spec_from_file_location("_rbg_helpers_ut", _MODULE_PATH)
        helpers = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = helpers
        spec.loader.exec_module(helpers)
    return helpers


rbg = _load_helpers()


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    if t.shape[0] >= rows:
        return t
    pad = torch.zeros(rows - t.shape[0], *t.shape[1:], dtype=t.dtype)
    return torch.cat([t, pad], dim=0)


def _prepare_layout(local_payload, local_hidden, dp_size, pcp_size):
    """Mirror PrepareAndFinalizeWithAllGather._prepare_with_dp_group.

    DP level: pad each local shard to the step-wide max and all-gather over the
    DP group. PCP level: pad each DP block to max_tokens_across_pcp and
    all-gather over the PCP group. Returns the global rows plus each rank's
    true row offset, which the implementation never assumes.
    """
    dp_max = max(local_hidden[d, p].shape[0] for d in range(dp_size) for p in range(pcp_size))
    dp_blocks = {}
    for p in range(pcp_size):
        payload_blocks = [_pad_rows(local_payload[d, p], dp_max) for d in range(dp_size)]
        hidden_blocks = [_pad_rows(local_hidden[d, p], dp_max) for d in range(dp_size)]
        dp_blocks[p] = (torch.cat(payload_blocks, 0), torch.cat(hidden_blocks, 0))

    # max_tokens_across_pcp is the local token count on a real step; with
    # dp_size > 1 the DP block (dp_size * dp_max) is already larger.
    pcp_max = max(local_hidden[d, p].shape[0] for d in range(dp_size) for p in range(pcp_size))
    block_rows = max(pcp_max, dp_size * dp_max)
    global_payload = torch.cat([_pad_rows(dp_blocks[p][0], block_rows) for p in range(pcp_size)], 0)
    global_hidden = torch.cat([_pad_rows(dp_blocks[p][1], block_rows) for p in range(pcp_size)], 0)

    offsets = {
        (d, p): (p * block_rows + d * dp_max, local_hidden[d, p].shape[0])
        for d in range(dp_size)
        for p in range(pcp_size)
    }
    return global_payload, global_hidden, offsets, block_rows, dp_max


class TestPackUnpack(unittest.TestCase):
    def test_roundtrip_bit_exact(self):
        torch.manual_seed(0)
        ids = torch.randint(0, 384, (17, 6), dtype=torch.int32)
        weights = torch.randn(17, 6, dtype=torch.float32)
        # Cover signed zeros / inf / nan so the bit lanes, not just values, match.
        weights[0, 0] = -0.0
        weights[1, 0] = float("inf")
        weights[2, 0] = float("nan")
        weights[3, 0] = -1.5e-38

        payload, num_topk = rbg.pack_router_topk(ids, weights)
        self.assertEqual(payload.dtype, torch.int32)
        self.assertEqual(tuple(payload.shape), (17, 12))
        self.assertEqual(num_topk, 6)
        self.assertTrue(torch.equal(payload[:, :6], ids))
        self.assertTrue(torch.equal(payload[:, 6:].view(torch.float32).view(torch.int32), weights.view(torch.int32)))

        out_ids, out_weights = rbg.unpack_router_topk(payload, num_topk)
        self.assertEqual(out_ids.dtype, torch.int32)
        self.assertEqual(out_weights.dtype, torch.float32)
        self.assertTrue(torch.equal(out_ids, ids))
        self.assertTrue(torch.equal(out_weights.view(torch.int32), weights.view(torch.int32)))

    def test_roundtrip_from_noncontiguous_inputs(self):
        ids = torch.arange(24, dtype=torch.int32).reshape(4, 6)[:, ::2]
        weights = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        payload, num_topk = rbg.pack_router_topk(ids, weights)
        out_ids, out_weights = rbg.unpack_router_topk(payload, num_topk)
        self.assertTrue(torch.equal(out_ids, ids))
        self.assertTrue(torch.equal(out_weights, weights))

    def test_pack_rejects_unsafe_dtypes_and_shapes(self):
        ids = torch.zeros(2, 3, dtype=torch.int64)
        weights = torch.zeros(2, 3, dtype=torch.float32)
        with self.assertRaises(TypeError):
            rbg.pack_router_topk(ids, weights)
        with self.assertRaises(TypeError):
            rbg.pack_router_topk(ids.to(torch.int32), weights.to(torch.bfloat16))
        with self.assertRaises(ValueError):
            rbg.pack_router_topk(torch.zeros(2, 3, dtype=torch.int32), torch.zeros(3, 3))
        with self.assertRaises(ValueError):
            rbg.unpack_router_topk(torch.zeros(2, 5, dtype=torch.int32), 3)


class TestLayout(unittest.TestCase):
    def _make_rank_payloads(self, dp_size, pcp_size):
        local_payload, local_hidden, expected = {}, {}, {}
        for d in range(dp_size):
            for p in range(pcp_size):
                rows = 11 - 2 * ((d * pcp_size + p) % 3)
                gen = torch.Generator().manual_seed(1000 + d * pcp_size + p)
                ids = torch.randint(0, 384, (rows, 6), generator=gen, dtype=torch.int32)
                weights = torch.randn(rows, 6, generator=gen, dtype=torch.float32)
                hidden = torch.randn(rows, 8, generator=gen, dtype=torch.bfloat16)
                payload, k = rbg.pack_router_topk(ids, weights)
                self.assertEqual(k, 6)
                local_payload[d, p] = payload
                local_hidden[d, p] = hidden
                expected[d, p] = (ids, weights, hidden)
        return local_payload, local_hidden, expected

    def _check_layout(self, dp_size, pcp_size):
        local_payload, local_hidden, expected = self._make_rank_payloads(dp_size, pcp_size)
        global_payload, global_hidden, offsets, _, _ = _prepare_layout(
            local_payload, local_hidden, dp_size, pcp_size
        )

        # Packing commutes with prepare's pad+gather: row i of the gathered
        # payload belongs to row i of the gathered hidden states.
        self.assertEqual(global_payload.shape[0], global_hidden.shape[0])

        for (d, p), (ids, weights, hidden) in expected.items():
            offset, rows = offsets[(d, p)]
            own_payload = global_payload[offset : offset + rows]
            self.assertTrue(torch.equal(own_payload, local_payload[d, p]))
            self.assertTrue(torch.equal(global_hidden[offset : offset + rows], hidden))

            # What the consumer unpacks is the *global* payload, so unpacking
            # it row-aligned with the gathered hidden states is always right.
            out_ids, out_weights = rbg.unpack_router_topk(global_payload, 6)
            self.assertTrue(torch.equal(out_ids[offset : offset + rows], ids))
            self.assertTrue(
                torch.equal(out_weights[offset : offset + rows].view(torch.int32), weights.view(torch.int32))
            )

        # Rows outside every rank's slice are prepare padding: zero ids/weights.
        covered = torch.zeros(global_payload.shape[0], dtype=torch.bool)
        for d in range(dp_size):
            for p in range(pcp_size):
                offset, rows = offsets[(d, p)]
                covered[offset : offset + rows] = True
        if not bool(covered.all()):
            pad_rows = global_payload[~covered]
            self.assertTrue(torch.equal(pad_rows, torch.zeros_like(pad_rows)))

        # Document the layout finding: only rank (0, 0) owns rows [:T]. The
        # implementation must not read local rows at [0:T] after prepare.
        self.assertEqual(offsets[(0, 0)][0], 0)
        if dp_size * pcp_size > 1:
            self.assertTrue(any(off != 0 for off, _ in offsets.values()))

    def test_dp1_pcp8(self):
        self._check_layout(dp_size=1, pcp_size=8)

    def test_dp2_pcp8(self):
        self._check_layout(dp_size=2, pcp_size=8)

    def test_dp2_pcp1(self):
        self._check_layout(dp_size=2, pcp_size=1)


class TestEnableSwitch(unittest.TestCase):
    def setUp(self):
        rbg.route_before_gather_enabled.cache_clear()
        self.addCleanup(rbg.route_before_gather_enabled.cache_clear)

    def _eligibility(self):
        return rbg.should_route_before_gather(
            comm_is_allgather=True, has_router=True, is_sequence_parallel=False
        )

    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rbg.ROUTE_BEFORE_GATHER_ENV, None)
            rbg.route_before_gather_enabled.cache_clear()
            self.assertFalse(self._eligibility())

    def test_explicit_off_values(self):
        for value in ("0", "false", "", "no"):
            with patch.dict(os.environ, {rbg.ROUTE_BEFORE_GATHER_ENV: value}):
                rbg.route_before_gather_enabled.cache_clear()
                self.assertFalse(self._eligibility(), value)

    def test_enabled_requires_allgather_non_sp_with_router(self):
        with patch.dict(os.environ, {rbg.ROUTE_BEFORE_GATHER_ENV: "1"}):
            rbg.route_before_gather_enabled.cache_clear()
            self.assertTrue(self._eligibility())
            self.assertFalse(
                rbg.should_route_before_gather(
                    comm_is_allgather=False, has_router=True, is_sequence_parallel=False
                )
            )
            self.assertFalse(
                rbg.should_route_before_gather(
                    comm_is_allgather=True, has_router=False, is_sequence_parallel=False
                )
            )
            self.assertFalse(
                rbg.should_route_before_gather(
                    comm_is_allgather=True, has_router=True, is_sequence_parallel=True
                )
            )

    def test_env_read_is_cached(self):
        with patch.dict(os.environ, {rbg.ROUTE_BEFORE_GATHER_ENV: "1"}):
            rbg.route_before_gather_enabled.cache_clear()
            self.assertTrue(rbg.route_before_gather_enabled())
            # Flipping the env without clearing the cache must not re-read it.
            os.environ[rbg.ROUTE_BEFORE_GATHER_ENV] = "0"
            self.assertTrue(rbg.route_before_gather_enabled())


if __name__ == "__main__":
    unittest.main()
