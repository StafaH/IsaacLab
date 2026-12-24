# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Check geometry, event order and reward accounting for hand-supported climbing."""

import numpy as np
import pytest
import torch
from course_support import ClimbSupport, ledges, placements


def test_ledges_are_measured_from_supporting_faces_after_a_turn():
    layout = {
        "boxes": [
            {"centre": [0, 0, 0.05], "size": [10, 10, 0.1], "yaw": 0},
            {"centre": [2, 1, 0.3], "size": [1, 2, 0.6], "yaw": np.pi / 2},
            {"centre": [2, 3, 0.6], "size": [2, 2, 1.2], "yaw": 0},
        ]
    }
    poses = np.zeros((4, 7))
    poses[:, 6] = 1
    poses[:, :2] = [[0, 0], [2, 1], [2, 1.2], [2, 3]]
    poses[2:, 5:7] = 2**-0.5
    edges = ledges(layout, poses)
    np.testing.assert_allclose(edges[1], [1, 1, 0.6, 1, 0, 0.5], atol=1e-6)
    np.testing.assert_allclose(edges[2:, 5], [0, 0.6], atol=1e-6)
    np.testing.assert_allclose(edges[3, :5], [2, 2, 1.2, 0, 1], atol=1e-6)


def test_placement_needs_upward_load_on_the_target_top():
    points = torch.tensor([[[0.11, 0.19, 0.04], [0.11, -0.19, 0.04], [-0.4, 0.0, 0.0], [0.1, 0.0, -0.5]]])
    edge = torch.tensor([[0.0, 0.0, 0.0, 1, 0, 0.5]])
    forces = torch.tensor([[50.0, -60.0, 90.0, 90.0]])
    reach, pad, foot = placements(points, edge, forces)
    torch.testing.assert_close(reach, torch.ones_like(reach))
    assert pad.tolist() == [[True, False]] and not foot.item()
    points[0, 0, 0] = -0.01
    points[0, 1, 2] = -0.02
    points[0, 3, 2] = 0.03
    _, pad, foot = placements(points, edge, forces.abs())
    assert not pad.any() and foot.item()


def test_climb_budget_requires_the_same_hand_before_the_first_foot_and_resets_each_leg():
    table = torch.tensor([[0, 0, 0, 1, 0, 0.5], [0, 0, 0, 1, 0, 0.3]], dtype=torch.float32)
    support = ClimbSupport(table, 1, delay=0)
    links = torch.zeros(1, 4, 7)
    links[..., 6] = 1
    links[0, :2, :3] = torch.tensor([[0.0685, 0.187, 0.04], [0.0685, -0.187, 0.04]])

    def step(left=0.0, right=0.0, foot=0.0, *, advanced=False, reset=False, frame=0):
        forces = torch.tensor([[left, right, foot, 0.0]])
        scale, gain = support.step(
            torch.tensor([frame]), torch.zeros(1, 3), links, forces, torch.tensor([reset]), torch.tensor([advanced])
        )
        return scale.item(), gain.item()

    total = 0
    for pair in [(60, 0), (0, 60), (60, 0), (60, 60)]:
        scale, gain = step(*pair)
        assert scale == 0
        total += gain
    scale, gain = step(60, 60)
    assert scale == pytest.approx(1 / 3)
    total += gain + step(60, 60)[1]
    assert total + 2 * scale == pytest.approx(2)
    assert step(60, 60, 80) == pytest.approx((1 / 3, 0))
    assert step(60, 60, 80, advanced=True) == (0, 0)
    assert all(step(60, 60) == (0, 0) for _ in range(4))
    assert step(reset=True) == (1, 0)
    assert step(frame=1) == (1, 0)
    assert support.log()["both"] == 1
    assert support.log()["eligible"] == 0


def test_survival_delay_never_pays_a_new_episode_for_previous_contact():
    support = ClimbSupport(torch.tensor([[0.0, 0, 0, 1, 0, 0.5]]), 1, delay=2)
    links = torch.zeros(1, 4, 7)
    links[..., 6] = 1
    args = (torch.tensor([0]), torch.zeros(1, 3), links, torch.zeros(1, 4))
    gains = [
        support.step(*args, torch.tensor([reset]), torch.tensor([False]))[1].item()
        for reset in (False, True, False, False, False)
    ]
    assert gains[:4] == [0, 0, 0, 0]
    assert gains[-1] > 0
