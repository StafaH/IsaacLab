# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Check geometry, event order and reward accounting for hand-supported climbing."""

import numpy as np
import pytest
import torch
from ablate_g1_wrist import active_colliders, isolate
from course_relay import LedgeRelay
from course_support import (
    APPROACH_FRAMES,
    ApproachMatch,
    ClimbSupport,
    SupportHistory,
    TrackingSupport,
    TrialSupport,
    approach_state,
    ledges,
    placements,
    progress_to_edge,
)
from score_hand_support import first_attempt, foot_transfer, measure_leg, ordered_support, push_motion, source_edge
from score_motion import sequences

from pxr import Usd, UsdGeom, UsdPhysics


@pytest.mark.parametrize("keep", ["pad", "mesh", "none", "no_forearm"])
def test_wrist_ablation_preserves_mass_and_accounts_for_instanced_colliders(keep):
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Robot", "Xform")
    stage.SetDefaultPrim(root)
    stage.DefinePrim("/Mesh", "Xform")
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, "/Mesh/box").GetPrim())
    for side in ("left", "right"):
        path = f"/Robot/{side}_wrist_yaw_link"
        link = stage.DefinePrim(path, "Xform")
        UsdPhysics.MassAPI.Apply(link).CreateMassAttr(0.18)
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Sphere.Define(stage, path + "/rubber_hand").GetPrim())
        mesh = stage.DefinePrim(path + "/collisions")
        mesh.GetReferences().AddInternalReference("/Mesh")
        mesh.SetInstanceable(True)
        assert mesh.IsInstance()
        for joint in ("wrist_pitch", "wrist_roll", "elbow"):
            other = stage.DefinePrim(f"/Robot/{side}_{joint}_link", "Xform")
            UsdPhysics.MassAPI.Apply(other).CreateMassAttr(0.18)
            UsdPhysics.CollisionAPI.Apply(
                UsdGeom.Cube.Define(stage, other.GetPath().AppendChild("collisions")).GetPrim()
            )
    isolate(stage, keep)
    for link in root.GetChildren():
        names = {p.name for p in active_colliders(link)}
        if link.GetName().endswith("wrist_yaw_link"):
            assert names == {"pad": {"rubber_hand"}, "mesh": {"box"}, "none": set(), "no_forearm": set()}[keep]
        else:
            assert names == (set() if keep == "no_forearm" else {"collisions"})
        assert UsdPhysics.MassAPI(link).GetMassAttr().Get() == pytest.approx(0.18)


def test_foot_transfer_keeps_one_pose_match_across_joints_and_requires_a_full_window():
    # Matching the knee separately to the second clip would hide half of its error.
    poses = np.tile([0.0, 0.2], (49, 1))
    bank = np.concatenate([sequences(np.zeros_like(poses)), sequences(np.full_like(poses, 0.3))])
    names = ["shoulder", "knee"]
    limits = np.array([[-1, 1], [-0.1, 0.1]])
    transfer = foot_transfer(poses, 24, bank, names, limits)
    assert transfer["worst_joint"] == "knee"
    assert transfer["mean_rms_deg"] == pytest.approx(np.rad2deg(0.2 / np.sqrt(2)))
    assert transfer["max_excess_deg"] == pytest.approx(np.rad2deg(0.1))
    # A short leg starting 20 frames into the episode has enough motion on either side of frame four.
    assert foot_transfer(poses, 4, bank, names, limits, leg_start=20) == transfer
    for frame in (None, 23, 25):
        assert foot_transfer(poses, frame, bank, names) is None


def test_source_attempt_excludes_reset_pose_and_later_success():
    done = np.array([False, True, False, True])
    goal = np.array([False, False, False, True])
    assert first_attempt(done, goal) == (1, False)
    assert first_attempt(done[1:], goal[1:]) == (0, False)
    assert first_attempt(done[2:], goal[2:]) == (1, True)
    with pytest.raises(ValueError, match="video_steps"):
        first_attempt(done[:1], goal[:1])


def test_arrival_frame_rejects_backpedaling_at_the_requested_speed():
    from make_ledge_practice import arrival_frame

    walk = np.zeros((17, 36))
    walk[:, 5:7] = np.sqrt(0.5)
    walk[:, 1] = np.abs(np.arange(len(walk)) - 8) / 30
    assert arrival_frame(walk, 1.0) > 8
    walk[:, 1] = -np.arange(len(walk)) / 30
    with pytest.raises(ValueError, match="No forward"):
        arrival_frame(walk, 1.0)


def test_walking_arrival_preserves_speed_and_measures_the_actual_step():
    from make_ledge_practice import approach_window, ledge_task

    walk = np.zeros((11, 36))
    walk[:, 5:7] = np.sqrt(0.5)
    walk[:, 1] = 2 + np.arange(len(walk)) / 30
    walk[:, 2] = 0.84
    walk[:, 7] = np.arange(len(walk))
    original = walk.copy()
    approach = approach_window(walk, 5, 1.25)
    np.testing.assert_allclose(approach[2, :3], [-1.25, 0, 0.84])
    np.testing.assert_allclose(np.diff(approach[:, :2], axis=0) * 30, np.tile([1, 0], (4, 1)), atol=1e-12)
    np.testing.assert_array_equal(approach[:, 7:], original[3:8, 7:])
    np.testing.assert_array_equal(walk, original)
    rows, scene = ledge_task(approach, walk[5], 0.52, 1.8, 1.4)
    route = scene["course"]
    poses = rows[route["first"] :: route["stride"]]
    assert scene["frames"] == len(rows) and len(poses) == route["waypoints"] == 2
    np.testing.assert_allclose(ledges(scene, poses)[1], [0, 0, 0.594, 1, 0, 0.52], atol=1e-6)
    np.testing.assert_allclose(poses[1, :3], [0.45, 0, 0.594 + 0.84])
    with pytest.raises(ValueError, match="five finite"):
        approach_window(walk, 10, 1.25)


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
        assert not support.pressing.item()
        total += gain
    scale, gain = step(60, 60)
    assert scale == pytest.approx(1 / 3)
    assert support.pressing.item()
    total += gain + step(0, 60)[1]
    assert support.pressing.item()
    step()
    assert not support.pressing.item()
    assert total + 2 * scale == pytest.approx(2)
    assert step(60, 60, 80) == pytest.approx((1 / 3, 0))
    assert step(60, 60, 80, advanced=True) == (0, 0)
    assert not support.pressing.item()
    assert all(step(60, 60) == (0, 0) for _ in range(4))
    assert step(reset=True) == (1, 0)
    assert step(frame=1) == (1, 0)
    assert support.log()["both"] == 1
    assert support.log()["eligible"] == 0


def test_foot_transfer_requires_continuous_pressure_and_pays_once_per_leg():
    support = ClimbSupport(torch.tensor([[0.0, 0, 0.5, 1, 0, 0.5]]), 1, delay=0, transfer=True)
    links = torch.zeros(1, 4, 7)
    links[..., 6] = 1
    links[0, :2, :3] = torch.tensor([[0.0685, 0.187, 0.54], [0.0685, -0.187, 0.54]])

    def step(height, load=70.0, foot=0.0, new=False):
        links[0, 2, 2] = height
        multiplier, gain = support.step(
            torch.tensor([0]),
            torch.zeros(1, 3),
            links,
            torch.tensor([[load, load, foot, 0.0]]),
            torch.tensor([False]),
            torch.tensor([new]),
        )
        assert multiplier.item() == 0
        return gain.item()

    assert sum(step(0.1) for _ in range(3)) == pytest.approx(4 / 3)
    assert step(0.35) == pytest.approx(0.5 / 3)
    assert step(0.1) == 0 and step(0.35) == 0
    assert step(0.6, load=0.0) == 0
    assert sum(step(0.6) for _ in range(3)) == 0
    assert step(0.6, foot=100) == pytest.approx(1 / 3)
    assert step(0.6, foot=100) == 0
    assert step(0.1, new=True) > 0
    for _ in range(2):
        step(0.1)
    assert step(0.6, foot=100) == pytest.approx(2 / 3)
    log = support.log()
    assert log["swing_fraction_sum"] == pytest.approx(1.5)
    assert log["upper_loaded"] == 2


def test_forward_progress_and_lift_must_belong_to_one_ankle_and_one_frame():
    initial = torch.tensor([[-0.5, -0.4], [-0.5, 0.0], [-0.5, 0.1]])
    forward = torch.tensor([[-0.7, 0.0], [-0.2, -0.1], [0.1, 0.1]])
    lift = torch.tensor([[1.0, 0.0], [0.8, 1.0], [0.8, 1.2]])
    expected = torch.tensor([[0.0, 0.0], [0.6, 0.0], [0.8, 1.0]])
    torch.testing.assert_close(progress_to_edge(forward, initial, lift), expected)


def test_foot_approach_follows_ledge_normal_and_restarts_with_hand_support():
    # The ledge points along +Y. A large side kick toward +X makes no progress.
    table = torch.tensor([[2.0, 0.5, 0.5, 0.0, 1.0, 0.5]])
    support = ClimbSupport(table, 1, delay=0, transfer=True, toward_edge=True)
    links = torch.zeros(1, 4, 7)
    links[..., 6] = 1
    links[0, :2, :3] = torch.tensor([[1.7685, 0.607, 0.54], [2.1485, 0.613, 0.54]])
    still = torch.tensor([False])

    def step(y, z, load=75.0):
        links[0, 2, :3] = torch.tensor([2.4, y, z])
        force = torch.tensor([[load, load, 0.0, 0.0]])
        return support.step(torch.tensor([0]), torch.zeros(1, 3), links, force, still, still)[1].item()

    for _ in range(3):
        step(0.0, 0.1)
    assert step(-0.25, 0.6) == 0
    assert step(0.25, 0.1) == 0
    assert step(0.25, 0.6) == pytest.approx(0.5 / 3)
    assert step(0.5, 0.6, 0.0) == 0
    for _ in range(3):
        assert step(0.5, 0.6) == 0
    assert step(0.51, 0.61) == 0


def test_supported_clearance_only_restores_withheld_foot_credit_after_survival():
    from course_support import SupportedClearance

    delayed = SupportedClearance(2, 4, "cpu")
    score = torch.tensor([1.0, 2.0, 3.0, 4.0])
    pressing = torch.tensor([True, True, False, True])
    reset = torch.tensor([False, False, False, True])
    upright = torch.tensor([False, True, False, False])
    idle = torch.zeros_like(pressing)
    blank = torch.zeros_like(score)
    torch.testing.assert_close(delayed.restore(score, pressing, idle, idle), blank)
    torch.testing.assert_close(delayed.restore(blank, idle, reset, idle), blank)
    restored = delayed.restore(blank, idle, idle, upright)
    torch.testing.assert_close(restored, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(delayed.restore(blank, idle, idle, idle), blank)
    assert delayed.log() == {"survived": 3.0, "restored": 1.0}
    assert delayed.log() == {"survived": 0.0, "restored": 0.0}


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


def test_recorded_support_excludes_late_hand_placement_and_double_counting_rise():
    hands = np.array([[1, 1], [1, 1], [1, 1], [1, 0], [0, 0], [0, 1], [0, 1], [0, 1]], dtype=bool)
    feet = np.arange(8) >= 3
    height = np.array([1.0, 1.2, 1.1, 1.3, 1.3, 1.4, 1.5, 1.6])
    result = ordered_support(hands, feet, height, hands * 70.0)
    assert result["bilateral"] and result["first_foot"] == 3
    assert result["support_intervals"] == 3
    assert result["supported_rise_m"] == pytest.approx(0.3)
    feet[2] = True
    early = ordered_support(hands, feet, height, hands * 70.0)
    assert early["touched"] and not early["supported"] and early["supported_rise_m"] == 0


def test_recorded_hand_load_requires_the_destination_face_and_an_upward_reaction():
    edge = np.array([3.0, 2, 1, 0, 1, 0.5])
    points = np.zeros((4, 4, 3))
    points[:, 0] = [3.18, 2.1, 1.04]
    points[:, 1] = [2.82, 1.9, 1.04]
    forces = np.tile([-90.0, 80, 0, 0], (4, 1))
    height = np.linspace(0.8, 1.1, 4)
    assert not measure_leg(edge, points, forces, height)["touched"]
    result = measure_leg(edge, points, np.abs(forces), height)
    assert result["supported"] and not result["bilateral"]
    assert result["first_hand"] == 0 and result["first_foot"] is None


def test_approach_frame_uses_the_first_placement_edge_and_clears_both_surfaces():
    from course_starts import align, approach

    box = {"centre": [2, 1, 0.3], "size": [1, 2, 0.6], "yaw": np.pi / 2}
    pads = np.tile([[1.15, 0.8, 0.64], [1.15, 1.2, 0.64]], (6, 1, 1))
    pads[:3, :, 2] += 0.2
    first, source = approach(box, 0.0, pads)
    assert first == 3
    np.testing.assert_allclose(source, [1, 1, 0.6, 0, 0.6], atol=1e-6)
    target = torch.tensor([[2.0, 3, 1.4, 0, 1, 0.57], [2.0, 3, 1.4, 0, 1, 0.63]])
    shift = align(torch.tensor(source, dtype=torch.float32).expand(2, -1), target)
    # Turn east to north. A shorter step must clear its higher starting surface.
    expected = torch.tensor([[3.0, 2, 0.84, np.pi / 2], [3.0, 2, 0.81, np.pi / 2]])
    torch.testing.assert_close(shift, expected)
    pads[:, 1, 2] = 1.0
    assert approach(box, 0.0, pads) is None


def test_practice_starts_exclude_full_courses_tracking_evaluation_and_incompatible_heights():
    from course_starts import PracticeStarts

    # Two compatible source clips, only the second has tracking probability.
    clips = [(0, 21, 35, 0, 0, 0.55, 0, 0.55, 36), (1, 70, 75, 0, 0, 0.55, 0, 0.55, 72)]
    geometry = torch.tensor([[0.0, 0, 0.6, 1, 0, 0.52], [0.0, 0, 1.0, 1, 0, 0.65]])
    output = torch.zeros(300, 5)
    starts = PracticeStarts(output, clips, geometry, count=256, full=64, seed=41)
    dest = torch.zeros(256, dtype=torch.long)
    dest[160:192] = 1
    starts.draw(dest, torch.arange(256) < 192, torch.tensor([0.0, 1.0]))
    selected = torch.where(output[:, 0] > 0)[0]
    assert len(selected) > 0 and (selected >= 64).all() and (selected < 160).all()
    assert ((output[selected, 0] >= 71) & (output[selected, 0] <= 75)).all()
    torch.testing.assert_close(output[256:], torch.zeros_like(output[256:]))
    # Only an actual simulator reset consumes the proposal.
    starts.start(torch.arange(256) == selected[0])
    assert starts.running.sum() == 1
    log = starts.log()
    assert log["resets"] == [0, 1]
    assert log["lift_resets"] == [0, int(output[selected[0], 0] >= 73)]
    assert starts.log()["lift_resets"] == [0, 0]


def test_lift_practice_ends_before_either_ankle_reaches_the_upper_surface():
    from course_starts import before_upper_foot

    edge = (3, 1, 0.6, np.pi / 2, 0.5)
    ankles = np.tile([3.0, 0.7, 0.1], (10, 2, 1))
    ankles[3:, 0, 2] = 0.7
    ankles[5:, 1, 1] = 1.1
    ankles[7:, 1, 2] = 0.7
    assert before_upper_foot(ankles, edge, 2) == 7
    with pytest.raises(ValueError, match="reach followed"):
        before_upper_foot(ankles, edge, 8)


def test_trial_scores_require_every_planned_rise_and_drop_pressure_from_previous_blocks():
    table = torch.tensor([[0, 0, 0.5, 1, 0, 0.5], [1, 0, 1.0, 1, 0, 0.5], [1, 0, 0.6, 1, 0, 0.1]])
    trial = TrialSupport(table, 6)
    first = torch.zeros(6, dtype=torch.long)
    goal = torch.tensor([0, 0, 0, 1, 1, 1])
    origin = torch.tensor([[2.0, -1.0, 0.0]]).expand(6, -1)
    trial.prepare(first, goal, origin)
    links = torch.zeros(6, 4, 7)
    links[:, :, 6] = 1
    live = torch.ones(6, dtype=torch.bool)
    force = torch.zeros(6, 4)
    held = torch.ones(1, 2, 3, dtype=torch.bool)
    held[0, 0, 2] = False
    for stage in (0, 1):
        links[:, :, :3] = torch.tensor([2.1 + stage, -1.0, 0.54 + 0.5 * stage])
        force[:, 0] = 120.0
        force[1, 2] = 200.0  # Foot first, despite reaching the goal.
        force[4 + stage, 0] = 0.0  # Each of these continuing copies misses one required rise.
        for _ in range(3):
            trial.observe(live, first + stage, links, force, torch.ones(6))
        live[:3] = False
    assert trial.score(held).tolist() == [[[True, False, False], [True, False, False]]]
    assert trial.log()["stop"] == [3, 2, 2, 1]
    assert trial.log()["continue"] == [3, 3, 1, 1]
    trial.prepare(first, goal, origin)
    assert not trial.score(held).any()
    trial.prepare(first + 2, goal.fill_(2), origin)
    assert torch.equal(trial.score(held), held)


def test_tracking_support_counts_only_pre_reach_starts_and_keeps_policy_roles_separate():
    library = torch.tensor([[2, 4, 19, 0.0, 0.0, 0.6, 0.0, 0.6, 20]])
    audit = TrackingSupport(library, 4, 4)
    tasks = torch.tensor([2, 2, 2, 1])
    starts = torch.tensor([10, 20, 10, 0])
    origin = torch.tensor([[1.0, -2.0, 0.1]]).expand(4, -1)
    links = torch.zeros(4, 4, 7)
    links[:, :, :3] = torch.tensor([1.1, -2.0, 0.74])
    links[:, :, 6] = 1
    force = torch.full((4, 4), 90.0)
    force[:, 2:] = 0
    force[0, 2] = 120  # The course actor puts a foot up first.
    for t in range(4):
        if t == 3:
            force[:, 2] = 120
        audit.observe(tasks, starts, origin, links, force, torch.ones(4))
        audit.record(torch.full((4,), t == 3))
        if t == 1:
            assert audit.log()["tracker"][0] == [0] * 6
    result = audit.log()
    assert result["student"] == [[1, 0, 0, 0, 1, 0]]
    assert result["tracker"] == [[1, 1, 1, 1, 1, 1]]
    audit.observe(tasks, starts, origin, links, force.zero_(), torch.ones(4))
    audit.record(torch.ones(4, dtype=torch.bool))
    assert audit.log()["tracker"] == [[1, 0, 0, 0, 0, 0]]


def test_streamed_load_history_matches_independent_windows_across_legs_and_after_reset():
    # Include simultaneous, staggered and interrupted support, with upper foot loads
    # closing the window at different times. Only the first episode may contribute.
    count, steps = 32, 28
    history = SupportHistory(count, 2, "cpu")
    rng = np.random.default_rng(36)
    hands = rng.random((count, steps, 2)) < 0.72
    feet = rng.random((count, steps)) < 0.08
    height = rng.normal(size=(count, steps)).cumsum(1).astype(np.float32)
    edge = torch.tensor([[0, 0, 0, 1, 0, 0.5]]).expand(count, -1)
    links = torch.zeros(count, 4, 7)
    links[:, :, 0] = 0.1
    links[:, :, 2] = 0.04
    links[:, :, 6] = 1
    force = torch.zeros(count, 4)
    live = torch.ones(count, dtype=torch.bool)
    for t in range(steps):
        force[:, :2] = torch.from_numpy(hands[:, t]) * 70.0
        force[:, 2] = torch.from_numpy(feet[:, t]) * 200.0
        history.observe(live, torch.full((count,), t // 14), edge, links, force, torch.from_numpy(height[:, t]))
    for _ in range(5):
        history.observe(~live, torch.zeros(count), edge, links, force.fill_(90.0), torch.zeros(count))
    assert history.previous.eq(1).all()
    for i in range(count):
        for leg in range(2):
            window = slice(14 * leg, 14 * (leg + 1))
            pads = hands[i, window]
            expected = ordered_support(pads, feet[i, window], height[i, window], pads * 70.0)
            assert history.reloaded[i, leg] == pytest.approx(expected["rise_with_reloads_m"], abs=1e-5)
            actual = history.values[i, leg]
            for j, key in enumerate(
                ("touched", "supported", "bilateral", "support_intervals", "supported_rise_m", "peak_hand_n"), 1
            ):
                assert actual[j] == pytest.approx(float(expected[key]), abs=1.0e-5)


def test_renewed_wrist_load_keeps_the_hand_first_requirement_and_excludes_unloaded_lift():
    hands = np.zeros((9, 2), dtype=bool)
    hands[:3, 0] = True
    hands[5:, 1] = True
    height = np.array([0, 0.02, 0.03, 0.15, 0.19, 0.2, 0.26, 0.28, 0.31])
    feet = np.arange(9) >= 3
    result = ordered_support(hands, feet, height, hands * 70.0)
    assert result["supported_rise_m"] == pytest.approx(0.03)
    assert result["rise_with_reloads_m"] == pytest.approx(0.14)
    feet[1] = True
    assert ordered_support(hands, feet, height, hands * 70.0)["rise_with_reloads_m"] == 0


def test_push_window_reaches_peak_pelvis_height_with_a_pad_on_the_box():
    from course_starts import reach_and_push

    height = np.arange(150, dtype=float)
    close = np.zeros((150, 2), dtype=bool)
    close[24:116, 0] = True
    close[30:90, 1] = True
    close[70:75] = False
    height[110] = 120
    selected = reach_and_push(close, height)
    np.testing.assert_array_equal(selected[:APPROACH_FRAMES], np.arange(24 - APPROACH_FRAMES, 24))
    push = selected[APPROACH_FRAMES:]
    assert len(push) == APPROACH_FRAMES and np.all(np.diff(push) > 0)
    assert push[0] == 24 and push[-1] == 110 and close[push].any(1).all()
    with pytest.raises(ValueError, match="Incomplete push"):
        reach_and_push(close[:31], height[:31])


def test_approach_alignment_is_invariant_to_course_heading_and_translation():
    edges = torch.tensor([[0, 0, 0, 1, 0, 0.5], [1, 2, 3, 0, 1, 0.5]])
    pads = torch.tensor([[[0.1, 0.2, 0.04], [0.1, -0.2, 0.04]], [[0.8, 2.1, 3.04], [1.2, 2.1, 3.04]]])
    hips = torch.tensor([[-0.3, 0.0, 0.2], [1.0, 1.7, 3.2]])
    velocity = torch.tensor([[0.3, 0.0, 0.1], [0.0, 0.3, 0.1]])
    state = approach_state(edges, pads, hips, velocity)
    torch.testing.assert_close(state[0], state[1])
    torch.testing.assert_close(state[0, 3], torch.tensor(0.1))


def test_approach_match_requires_time_and_load_and_cannot_pay_twice():
    path = torch.zeros(1, 2 * APPROACH_FRAMES, 12)
    match = ApproachMatch(path, 3)
    fresh = torch.zeros(3, dtype=torch.bool)
    pose = torch.zeros(3, 12)
    pressing = torch.tensor([[False, False], [False, True], [True, True]])
    first = match.step(pose, fresh, ~fresh, torch.zeros_like(pressing))
    torch.testing.assert_close(first, torch.full_like(first, 1 / (2 * APPROACH_FRAMES)))
    for _ in range(APPROACH_FRAMES + 2):
        match.step(pose, fresh, ~fresh, torch.zeros_like(pressing))
    torch.testing.assert_close(match.best, torch.full_like(first, 0.5))
    for _ in range(APPROACH_FRAMES):
        match.step(pose, fresh, fresh, pressing)
    expected = torch.tensor([0.5, 0.75, 1.0])
    torch.testing.assert_close(match.best, expected)
    torch.testing.assert_close(match.step(pose, fresh, fresh, pressing), torch.zeros_like(first))
    match.step(pose, torch.tensor([False, True, False]), fresh, torch.zeros_like(pressing))
    torch.testing.assert_close(match.best, torch.tensor([0.5, 0.0, 1.0]))


def test_approach_match_preserves_order_and_cannot_splice_incompatible_recordings():
    paths = torch.zeros(2, 2 * APPROACH_FRAMES, 12)
    paths[0, :, 0] = torch.arange(2 * APPROACH_FRAMES) * 3
    paths[1, :, 0] = paths[0, :, 0] + 200
    match = ApproachMatch(paths, 3)
    fresh = torch.zeros(3, dtype=torch.bool)
    for i in range(APPROACH_FRAMES):
        state = torch.stack((paths[0, i], paths[0, APPROACH_FRAMES - 1 - i], paths[i % 2, i]))
        match.step(state, fresh, ~fresh, torch.zeros(3, 2, dtype=torch.bool))
    torch.testing.assert_close(match.best, torch.tensor([0.5, 1 / (2 * APPROACH_FRAMES), 0.25]))


def test_required_support_terminates_foot_first_and_skipped_legs_without_leaking_into_resets():
    table = torch.tensor([[0, 0, 0, 1, 0, 0.5], [0, 0, 0, 1, 0, 0.3]], dtype=torch.float32)
    missed = torch.zeros(5)
    state = ClimbSupport(table, 5, delay=10, missed=missed)
    links = torch.zeros(5, 4, 7)
    links[..., 6] = 1
    links[:, 0, :3] = torch.tensor([0.07, 0.19, 0.04])
    frame = torch.tensor([0, 0, 0, 0, 1])
    force = torch.zeros(5, 4)
    reset = torch.zeros(5, dtype=torch.bool)
    advance = reset.clone()
    # World 0 plants the hand in time. World 1 waits until the foot lands.
    force[0, 0] = 65
    for _ in range(3):
        state.step(frame, torch.zeros(5, 3), links, force, reset, advance)
    assert not missed.any()
    force[1, 0] = 90
    force[:, 2] = 100
    reset[2] = True
    # World 3 advanced directly onto a lower step, skipping the hand requirement.
    frame[3] = 1
    advance[3] = True
    state.step(frame, torch.zeros(5, 3), links, force, reset, advance)
    assert missed.tolist() == [0, 1, 0, 1, 0]
    state.step(frame, torch.zeros(5, 3), links, force, ~torch.zeros_like(reset), advance)
    assert not missed.any()


def test_ledge_relay_retains_the_previous_command_during_stand_and_clears_on_reset():
    relay = LedgeRelay(
        2, "cpu", {"root_height": slice(0, 1), "goal": slice(1, 6)}, command="turn", brake=True, stand=True, mask=False
    )
    obs = torch.ones(2, 9)
    root = torch.zeros(2, 7)
    root[:, 2] = 0.84
    root[:, 5:7] = np.sqrt(0.5)
    edge = torch.tensor([[0.0, 1.0, 0.59, 0.0, 1.0, 0.52]]).repeat(2, 1)
    vel = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.2, 0.0]])
    frame = torch.ones(2)
    fresh = torch.zeros(2, dtype=torch.bool)
    active, climb, brake, walk = relay.inputs(obs, root, vel, frame, edge, fresh)
    assert active.tolist() == [False, True] and brake.all()
    assert climb.shape == (2, 6)
    torch.testing.assert_close(climb[0], torch.tensor([0.82932584, 1.3, 0.0, 0.54, 0.0, 1.0]), atol=1e-6, rtol=0)
    assert not walk[:, -3:].any() and walk[0, 1] < 0
    # Latch both, cross the waypoint, then reset just the first world.
    active, *_ = relay.inputs(obs, root, vel * 0, frame, edge, fresh)
    assert active.all()
    lower = edge.clone()
    lower[:, 5] = -0.52
    root[:, 2] = 1.37
    for step in range(6):
        fresh[0] = step == 0
        active, *_ = relay.inputs(obs, root, vel, frame + 1, lower, fresh)
        assert active.tolist() == [False, step < 5]
    assert (obs == 1).all()


def test_settled_approach_uses_the_walkers_radius_without_carrying_dwell_across_resets():
    relay = LedgeRelay(
        4,
        "cpu",
        {"root_height": slice(0, 1), "goal": slice(1, 6)},
        command="turn",
        brake=True,
        stand=True,
        mask=False,
        arrival_radius=0.30,
    )
    obs = torch.ones(4, 9)
    root = torch.tensor([[0.0, 0.0, 0.84, 0.0, 0.0, 0.0, 1.0]]).repeat(4, 1)
    edge = torch.tensor([[1.27, 0.0, 0.59, 1.0, 0.0, 0.52]]).repeat(4, 1)
    edge[1, 1] = 0.25
    velocity = torch.zeros(4, 3)
    velocity[2, 1] = 0.5
    fresh = torch.zeros(4, dtype=torch.bool)
    for step in range(7):
        fresh[3] = step == 4
        active, *_ = relay.inputs(obs, root, velocity, torch.ones(4), edge, fresh)
        assert active.tolist() == [step == 6, False, False, False]


def test_ledge_mask_only_changes_the_climber_scan_behind_the_source_depth():
    columns = {"root_height": slice(0, 1), "goal": slice(1, 6), "height_scan": slice(6, 279)}
    relay = LedgeRelay(1, "cpu", columns, command="course", brake=False, stand=False, mask=True)
    root = torch.tensor([[0.0, 0.0, 0.87, 0.0, 0.0, 0.0, 1.0]])
    edge = torch.tensor([[0.0, 0.0, 0.59, 1.0, 0.0, 0.52]])
    obs = torch.full((1, 282), -0.52)
    active, climb, brake, walk = relay.inputs(obs, root, root[:, :3], torch.ones(1), edge, torch.tensor([True]))
    assert active.item() and not brake.item()
    scan = climb[0, 6:].view(13, 21)
    assert (scan[:, :18] == -0.52).all()
    torch.testing.assert_close(scan[:, 18:], torch.zeros(13, 3), atol=1e-6, rtol=0)
    assert (climb[0, 1:6] == -0.52).all()
    assert (walk == -0.52).all()


def test_depth_intervention_keeps_rotated_approach_face_and_slab_fixed():
    from make_ledge_practice import extend_platform

    slab = {"centre": [0, 0, 0.05], "size": [4, 4, 0.1], "yaw": 0.0}
    box = {"centre": [1, 2, 0.3], "size": [1.5, 0.8, 0.6], "yaw": np.pi / 2}
    original = {"boxes": [slab, box]}
    changed = extend_platform(original, [-0.5, 2], 2.4)
    floor, new = changed["boxes"]
    assert floor == slab and new["size"] == [1.5, 2.4, 0.6]
    assert box["centre"] == [1, 2, 0.3] and box["size"] == [1.5, 0.8, 0.6]
    np.testing.assert_allclose(new["centre"], [1.8, 2, 0.3])
    poses = np.array([[-0.5, 2, 0.9, 0, 0, 0, 1], [1, 2, 1.4, 0, 0, 0, 1]])
    np.testing.assert_allclose(ledges(changed, poses), ledges(original, poses), atol=1e-6)
    with pytest.raises(ValueError, match="single face"):
        extend_platform(original, [1, 2], 2.4)


def test_source_scoring_does_not_depend_on_demonstrated_hand_contact():
    layout = {
        "boxes": [
            {"centre": [0, 0, 0.03], "size": [4, 4, 0.06], "yaw": 0},
            {"centre": [0, 1, 0.255], "size": [1.6, 0.8, 0.51], "yaw": 0},
        ]
    }
    edge = source_edge(layout, [0, -1])
    np.testing.assert_allclose(edge, [0, 0.6, 0.51, 0, 1, 0.45])
    np.testing.assert_allclose(source_edge(layout, [0, 2]), [0, 1.4, 0.51, 0, -1, 0.45])
    result = measure_leg(edge, np.zeros((5, 4, 3)), np.zeros((5, 4)), np.zeros(5))
    assert not result["supported"] and not result["bilateral"]


def test_push_motion_requires_transfer_and_scores_limits_without_clipping_poses():
    poses = np.zeros((90, 2))
    limits = np.array([[-1, 1], [-1, 1]])
    poses[18, 0] = 2  # Outside the comparison interval.
    poses[31, 1] = -1.1
    assert push_motion(poses, poses, limits, None, 42) is None
    assert push_motion(poses, poses, limits, 31, 24) is None
    same = push_motion(poses, poses[19:55], limits, 31, 42)
    assert same["frames"] == 36
    assert same["mean_rms_deg"] == pytest.approx(0, abs=1e-6)
    assert same["limit_frames_over_0.01_rad"] == 1
    assert same["max_excess_deg"] == pytest.approx(np.rad2deg(0.1))
    assert push_motion(poses, np.zeros_like(poses), limits, 31, 42)["mean_rms_deg"] > 0


def test_landing_resets_keep_approach_draws_and_only_use_training_top_frames():
    from course_starts import PracticeStarts

    examples = [(0, 21, 35, 0, 0, 0.55, 0, 0.55, 36), (1, 70, 75, 0, 0, 0.55, 0, 0.55, 72)]
    # A lower previous step should shift the standing pose down, not leave it floating.
    table = torch.tensor([[3, 2, 0.46, 0, 1, 0.46], [2, 4, 1.0, 1, 0, 0.54], [4, 2, 0.1, 1, 0, -0.9]])
    departure = torch.zeros(256, dtype=torch.long)
    departure[144:] = 2
    dest = torch.ones_like(departure)
    dest[96:192] = 2
    weights = torch.tensor([0.5, 0.5])
    eligible = torch.arange(256) < 192
    control = torch.zeros(300, 5)
    output = torch.zeros_like(control)
    PracticeStarts(control, examples, table, 256, 64, 15).draw(dest, eligible, weights)
    starts = PracticeStarts(output, examples, table, 256, 64, 15, exits=torch.tensor([-1, 88]))
    starts.draw(dest, eligible, weights, departure=departure)
    landed = torch.where(output[:, 0] == 89)[0]
    assert len(landed) > 0 and (landed >= 64).all() and (landed < 144).all()
    assert (control[landed, 0] == 0).all()
    unchanged = output[:, 0] != 89
    torch.testing.assert_close(output[unchanged], control[unchanged])
    torch.testing.assert_close(output[landed[0], 1:], torch.tensor([3.0, 2.0, -0.08, np.pi / 2]))
    starts.start(torch.arange(256) == landed[0])
    log = starts.log()
    assert log["landing_resets"] == [0, 1] and log["lift_resets"] == [0, 0]
    starts.draw(dest, eligible, torch.tensor([1.0, 0.0]), departure=departure)
    assert not (output[:, 0] == 89).any()
