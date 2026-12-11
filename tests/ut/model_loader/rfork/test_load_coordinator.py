# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed import parallel_state

from vllm_ascend.model_loader.rfork import rfork_loader


@pytest.mark.parametrize(
    ("draft", "mrv2", "pp_size", "sizes", "engram", "expected_groups", "expected_size"),
    [
        (True, True, 2, (2, 1, 2), True, ("tp", "dp"), 4),
        (True, True, 2, (2, 2, 2), True, ("tp", "pcp", "dp"), 8),
        (True, True, 2, (1, 1, 1), True, (), 1),
        (True, True, 1, (2, 1, 2), True, ("world",), 4),
        (False, True, 2, (2, 1, 2), True, ("world",), 8),
        (True, False, 2, (2, 1, 2), True, ("world",), 8),
        (True, True, 2, (2, 1, 2), False, (), 1),
    ],
)
def test_load_coordinator_groups(
    monkeypatch, draft, mrv2, pp_size, sizes, engram, expected_groups, expected_size
):
    tp, pcp, dp = sizes
    for name, size in zip(("tp", "pcp", "dp", "world"), (tp, pcp, dp, tp * pcp * dp * pp_size)):
        group = SimpleNamespace(world_size=size, cpu_group=name)
        monkeypatch.setattr(parallel_state, f"get_{name}_group", lambda group=group: group)
    monkeypatch.setattr(rfork_loader, "get_pp_group", lambda: SimpleNamespace(world_size=pp_size))
    # EP need not exist: the draft cohort is independent of model architecture.
    monkeypatch.setattr(rfork_loader, "get_ep_group", Mock(side_effect=AssertionError("no EP group")))
    model = SimpleNamespace(runner_type="draft" if draft else "generate")
    config = SimpleNamespace(
        engram_config=object() if engram else None,
        use_v2_model_runner=mrv2,
        model_config=model,
    )
    coordinator = rfork_loader._RForkLoadCoordinator(config, model)
    assert tuple(coordinator.groups) == expected_groups
    assert coordinator.size == expected_size
    rfork_loader.get_ep_group.assert_not_called()


@pytest.mark.parametrize("op", [torch.distributed.ReduceOp.MAX, torch.distributed.ReduceOp.SUM])
def test_load_coordinator_reduce_each_axis(monkeypatch, op):
    coordinator = object.__new__(rfork_loader._RForkLoadCoordinator)
    coordinator.groups = ["tp", "pcp", "dp"]
    coordinator.size = 8
    calls = []

    def all_reduce(status, *, op, group):
        calls.append((group, op, status.item()))
        # A sum of uniform ones doubles along each two-rank dimension.
        if op == torch.distributed.ReduceOp.SUM:
            status.mul_(2)
        else:
            status.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert coordinator._reduce(1, op) == (8 if op == torch.distributed.ReduceOp.SUM else 2)
    assert [group for group, _, _ in calls] == coordinator.groups
    assert all(reduce_op == op for _, reduce_op, _ in calls)
    if op == torch.distributed.ReduceOp.SUM:
        assert [value for _, _, value in calls] == [1, 2, 4]
