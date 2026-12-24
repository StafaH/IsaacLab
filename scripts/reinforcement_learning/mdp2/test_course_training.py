# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""CPU checks for credit assignment when one learner serves several parkour objectives."""

import hashlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import run_parkour_study as study
import torch
from course_matching import HeightMatching, MotionSupport, clip_step, g1_posture, pelvis_motion
from course_outcomes import (
    DropHistory,
    FinishClock,
    FinishHistory,
    FinishMotion,
    completed_goal,
    course_with_finish_clock,
    link_linear_velocity,
    set_drop_targets,
    stillness,
)
from course_transfer import (
    CourseLadder,
    CourseTransfer,
    preserve_walk_share,
    shuffle_allocation,
    tournament,
    vary_landings,
    vary_walk_distance,
)
from hybrid_ppo import HybridPPO
from make_course_walks import walk_window
from parkour_clips import Descent
from probe_course_exits import (
    balanced_indices,
    branch_order,
    corrections,
    descent_windows,
    project_action,
    summarize_exits,
)
from probe_motion_dynamics import BODY, JOINTS, STEPS, interventions, split_frames
from score_courses import contact_regions, finish_speeds, mixed_losses, score_arrival_pair, score_drops
from score_identity import verify_goal_practice
from score_landings import CURVE_CM, approach, contrasts, interpolated_stops
from score_motion import approach_length, backward_lean, sequence_error, sequences
from score_practice import curriculum, descent_starts
from score_soles import finish_movement, loaded_speeds, penetration
from score_study import (
    allocation_effects,
    check_method,
    combined_outcomes,
    hold_rates,
    read_family,
    verify_clip_failures,
    verify_matching,
    verify_uniform_practice,
)
from torch.nn import functional as F

pytestmark = pytest.mark.unit


def test_finish_movement_excludes_approach_and_keeps_opposite_foot_speeds():
    pose = np.zeros((31, 9))
    t = np.arange(30) / 30
    pose[0] = 100
    pose[1:, 1] = 0.5 * t
    pose[1:, 7] = -3 * t
    feet = np.zeros((31, 2, 4, 3))
    feet[1:, 0, :, 0] = t[:, None]
    feet[1:, 1, :, 0] = -t[:, None]
    result = finish_movement(pose, feet, 1 / 30)
    assert result == pytest.approx(dict(pelvis_m_s=0.5, foot_m_s=1.0, joint_rad_s=1.5))
    with pytest.raises(ValueError, match="at least 30"):
        finish_movement(pose[2:], feet[2:], 1 / 30)


def test_walk_share_preserves_failure_odds_and_excludes_unavailable_references():
    weights = torch.tensor([1.0, 3.0, 2.0, 8.0, 1.0, 9.0, 2.0, 6.0])
    eligible = torch.tensor([True] * 6 + [False] * 2)
    walk = torch.tensor([True, True, False, False, False, False, True, False])
    p = preserve_walk_share(weights, eligible, walk)
    torch.testing.assert_close(p, torch.tensor([1 / 12, 3 / 12, 2 / 30, 8 / 30, 1 / 30, 9 / 30, 0, 0]))
    config = dict(allocation="deficit", allocation_role="clips", shuffle_allocation=False, share=0.25)
    check_method("deficit_clips_balanced", dict(config, preserve_walk_share=True))
    with pytest.raises(ValueError, match="preserve_walk_share"):
        check_method("deficit_clips_balanced", config)


def test_tracking_shuffle_keeps_goal_probabilities_and_uses_remaining_waypoints(tmp_path):
    config = dict(allocation="deficit", allocation_role="both", shuffle_allocation=True, share=0.25)
    with pytest.raises(ValueError, match="shuffle_tracking_only"):
        check_method("deficit_tracking_shuffled", config)
    check_method("deficit_tracking_shuffled", dict(config, shuffle_tracking_only=True))
    for number in (1, 2):
        (tmp_path / f"climb_{number}_z0.8.json").write_text(json.dumps({"course": {"waypoints": 5}}))

    def block(i, goals):
        return {
            "iteration": i,
            "terrain_levels": [0, 0],
            "task_shares": [goals, [1, 0, 0]],
            "eval/episodes": [[1] * 5] * 3,
            "eval/tasks": [[0, 0, 0, 0, 1], [0] * 5, [0] * 5],
            "eval/waypoints": [[0] * 5, [2, 1.5, 1, 0.5, 2], [0] * 5],
        }

    run = {
        "args": dict(
            gate=False,
            course_credit="waypoints",
            interval=1,
            log_interval=1,
            smooth=0.5,
            course_offsets="0",
            full_courses="1,2",
        ),
        "tasks": ["a walk", "climb_1 z0.8 course", "climb_2 z0.8 course"],
        "seen": [True] * 3,
        "history": [block(1, [1 / 3] * 3), block(2, [0.55 / 2.4, 0.8 / 2.4, 1.05 / 2.4])],
    }
    verify_goal_practice(run, tmp_path)
    run["history"][1]["task_shares"][0].reverse()
    with pytest.raises(ValueError, match="adaptive goal weights at update 2"):
        verify_goal_practice(run, tmp_path)


def test_clip_only_shuffling_preserves_uniform_practice_and_excludes_reserved_tasks():
    config = dict(allocation="deficit", allocation_role="clips", shuffle_allocation=True, share=0.25)
    check_method("deficit_clips_shuffled", config)
    row = {"iteration": 100, "terrain_levels": [0, 1], "task_shares": [[1 / 6] * 6 + [0, 0]]}
    run = {
        "args": dict(course_offsets="100,200,0", full_courses="1,2"),
        "tasks": ["a walk"] + [f"{i} course" for i in range(7)],
        "history": [row],
    }
    held = np.arange(8) == 7
    verify_uniform_practice(run, held)
    row["task_shares"][0] = [1 / 6] * 5 + [0, 0, 1 / 6]
    with pytest.raises(ValueError, match="uniform practice"):
        verify_uniform_practice(run, held)


def test_clip_effect_interaction_preserves_seed_and_layout_pairing():
    values = dict(uniform=np.zeros((2, 2)), deficit_practice=np.ones((2, 2)) * 0.5)
    values["deficit_clips"] = np.array([[0.2, 0], [0, 0]])
    values["deficit"] = np.array([[0.5, 0.5], [0.5, 0.8]])
    np.testing.assert_allclose(dict(allocation_effects(values))["interaction"], [[-0.2, 0], [0, 0.3]])


def test_drop_approach_uses_rotated_far_face_and_counts_early_overshoot_only():
    box = dict(centre=[0, 2, 0], size=[1, 2, 1], yaw=np.pi / 2)
    xy = np.zeros((61, 2))
    xy[:4, 1] = [2.25, 2.35, 2.45, 2.55]
    xy[4:, 1] = 3.02
    xy[60, 1] = 3.5
    speed, crossed = approach(xy, box, 0.52, 0.3)
    assert speed == pytest.approx(3.0) and not crossed
    xy[59, 1] = 3.5
    assert approach(xy, box, 0.52, 0.3)[1]
    speed, crossed = approach(xy[:3], box, 0.52, 0.3)
    assert np.isnan(speed) and not crossed


def test_interpolation_excludes_original_target_and_preserves_footprint_pairs():
    rates = np.ones((3, 2, len(CURVE_CM), 2, 24, 3))
    for cm in (37, 52, 67, 82):
        rates[:, :, CURVE_CM.index(cm), 1, :, 2] = 0
    rates[2, 0, CURVE_CM.index(37), 1, 23, 2] = 0.5
    rates[1, 1, CURVE_CM.index(82), 1, 5, 2] = 1
    expected = np.zeros((3, 2, 24))
    expected[2, 0, 23] = 0.125
    expected[1, 1, 5] = 0.25
    np.testing.assert_array_equal(interpolated_stops(rates), expected)
    with pytest.raises(ValueError, match="full distance"):
        interpolated_stops(rates[:, :, :-1])


def test_landing_contrasts_use_paired_differences_before_averaging():
    base = np.zeros((3, 2, 2))
    base[0, 0, 0] = 0.25
    varied = base.copy()
    varied[0, 0, 0] += 0.5
    varied[1, 1, 0] += 0.25
    result = dict(contrasts(base, varied))
    np.testing.assert_allclose(result["mean change"], [[0.5 / 3, 0], [0.25 / 3, 0]])
    np.testing.assert_allclose(result["varied deficit minus deficit_practice"], [[0.75, 0], [-0.25, 0]])
    np.testing.assert_allclose(result["interaction vs deficit_practice"], [[0.5, 0], [-0.25, 0]])
    with pytest.raises(ValueError, match="matched methods"):
        dict(contrasts(base, varied[:, :, :1]))


def test_landing_variation_rotates_across_levels_and_layouts_and_preserves_other_poses():
    poses = torch.zeros(5, 11, 5, 7)
    poses[:, :, :, 1] = torch.arange(11)[:, None] * 1.5
    poses[:, :, :, 2:] = torch.arange(5)
    before = poses.clone()
    first = torch.tensor([[2, 57], [112, 167]])
    vary_landings(poses.view(-1, 7), first, torch.full_like(first, 5), torch.full_like(first, 10), 0.3)
    # Four lines directed along positive Y. The fifth is reserved for evaluation.
    expected = torch.linspace(0.3, 0.9, 5)
    for line, roll in enumerate((0, 1, 1, 2)):
        beyond = poses[line, 2::2, :, 1] - before[line, 1::2, :, 1] - 0.6
        torch.testing.assert_close(beyond, expected.roll(-roll)[:, None].expand(-1, 5))
    torch.testing.assert_close(poses[4], before[4])
    torch.testing.assert_close(poses[:, 0], before[:, 0])
    torch.testing.assert_close(poses[:, 1::2], before[:, 1::2])
    torch.testing.assert_close(poses[..., [0, 2, 3, 4, 5, 6]], before[..., [0, 2, 3, 4, 5, 6]])


def test_clip_weights_use_only_prior_completed_goal_episodes_on_training_references():
    def block(i, weights, count):
        return {
            "iteration": i,
            "task_shares": [[0.5, 0.5, 0, 0], weights],
            "eval/episodes": [[count] * 5] * 4,
            "eval/tasks": [[1, 1, 1, 1, 0], [0, 0, 0, 0, 1], [1] * 5, [0] * 5],
        }

    weights = [0.55 / 1.6, 1.05 / 1.6, 0, 0]
    run = {
        "args": {"interval": 1, "log_interval": 1, "smooth": 0.5, "shuffle_allocation": False},
        "tasks": ["a up", "b down", "c course", "d walk"],
        "history": [block(1, [0.5, 0.5, 0, 0], 1), block(2, weights, 0), block(3, weights, 1)],
    }
    held = np.array([False, False, False, True])
    verify_clip_failures(run, held)
    run["history"][2]["task_shares"][1] = [0.5, 0.5, 0, 0]
    with pytest.raises(ValueError, match="prior goal trials at update 3"):
        verify_clip_failures(run, held)
    run["args"]["preserve_walk_share"] = True
    run["tasks"][1] = "b walk"
    with pytest.raises(ValueError, match="prior goal trials at update 2"):
        verify_clip_failures(run, held)
    run["history"][1]["task_shares"][1] = [0.5, 0.5, 0, 0]
    verify_clip_failures(run, held)


def test_rotated_drop_targets_preserve_other_poses_and_facing():
    poses = torch.arange(28, dtype=torch.float32).reshape(4, 7)
    goals = torch.tensor([1, 3])
    geometry = torch.tensor([[1.0, 2.0, 0.1, 0.0, 1.0], [2.0, 0.0, 0.1, -0.8, 0.6]])
    poses[goals, :2] = torch.tensor([[1.0, 2.9], [1.28, 0.54]])
    expected = poses.clone()
    expected[goals, :2] = torch.tensor([[1.0, 2.11], [1.912, 0.066]])
    set_drop_targets(poses, goals, geometry, 0.11)
    torch.testing.assert_close(poses, expected)
    with pytest.raises(ValueError, match="90 cm"):
        set_drop_targets(poses, goals, geometry, 0.52)


def test_lost_holds_include_all_starts_in_the_denominator_and_respect_paired_outcomes():
    row = {"eval/settled": [[32, 0, 0, 0, 16]], "eval/lost_finish": [[8, 0, 0, 0, 8]]}
    hits, stable = np.array([24, 10]), np.array([22, 8])
    assert hold_rates(row, 0, hits, stable) == [0.75, 0.25]
    # The same aggregate losses cannot be shifted to the displaced starts.
    row["eval/lost_finish"] = [[7, 0, 0, 0, 9]]
    with pytest.raises(ValueError, match="Inconsistent hold outcomes"):
        hold_rates(row, 0, hits, stable)


def test_finish_clock_handles_two_overlapping_waypoints_in_one_step():
    from isaaclab_tasks.mdp2.parkour.mdp.quantities import course

    compute = course_with_finish_clock(course.torch.compute)
    clock = FinishClock(torch.tensor([4, 0]), segment=12, worlds=2)
    # Consecutive tower targets are 50 cm apart, each with radius 30 cm.
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 0.0, 0.0], [4.0, 0.0, 0.0]])
    episode = torch.zeros(2, 16)
    episode[:, 2] = 4
    episode[:, 7] = 23
    episode[:, 11] = 1
    episode[:, 12] = torch.tensor([-12, 12])
    task = torch.arange(2)
    stage = torch.ones(2)
    advanced = torch.zeros(2)
    origin = torch.zeros(2, 3)
    position = torch.tensor([[2.25, 0.0, 0.0]]).repeat(2, 1)
    elapsed = torch.full((2,), 18, dtype=torch.int32)
    clock.check(episode, task, stage)
    for expected in ([30, 30], [48, 30], [48, 30]):
        compute(episode, positions, origin, position, stage, advanced, elapsed, radius=0.3, height_tolerance=0.15)
        assert episode[:, 7].tolist() == expected
    assert stage.tolist() == [3, 3]
    for _ in range(13):
        clock.check(episode, task, stage)
        clock.observe(torch.tensor([True, True]))
    assert clock.read() == {"final_steps": 13, "extra_steps": 1, "extra_held": 1, "multiple_advances": 1}
    episode[0, 7] += 1
    clock.check(episode, task, stage)
    with pytest.raises(RuntimeError, match="Incorrect course deadline"):
        clock.read()


def test_reset_lead_counts_only_frames_strictly_before_landing_and_outside_grace():
    motion = Descent(begin=12, stop=14, landing=16, goal=18, drop=0.5, clearance=0, start_angle=0, end_angle=0)
    history = [
        {"down_tracking_starts": {"down": [1, 0, 2, 1, 3, 0]}},
        {"down_tracking_starts": {"down": [0, 1, 0, 0, 0, 1]}},
    ]
    stats = descent_starts(history, "down", motion, grace=2)
    assert stats == {"drop_m": 0.5, "total": 9, "during_stand": 2, "before_landing": 5, "lead_exceeds_grace": 2}
    assert descent_starts(history, "down", motion, grace=10)["lead_exceeds_grace"] == 0


def test_curriculum_preserves_censored_families_and_distinguishes_flat_coverage_from_promotion():
    config = {"course_offsets": "10000,0", "log_interval": 100, "interval": 100, "steps": 10, "num_envs": 64}
    history = [
        {"iteration": 100, "terrain_levels": [0, 0], "full/progress": [0.5, 0.2], "full/episodes": [2, 4]},
        {"iteration": 200, "terrain_levels": [1, 0], "full/progress": [0.1, 0.4], "full/episodes": [3, 4]},
    ]
    stats = curriculum({"args": config, "history": history})
    assert stats["flat_half_coverage"] == [100, None]
    assert stats["first_block_at_full_height"] == [200, None]
    assert stats["updates_observed"] == 200
    assert stats["training_steps_per_update"] == 640


def test_sustained_penetration_requires_the_same_sphere_inside_a_face_after_grace():
    box = {"centre": [2, 3, 0.25], "size": [1, 2, 0.5], "yaw": np.pi / 2}
    feet = np.tile([2.8, 3.0, 0.5], (28, 2, 1))
    feet[:13, 0, 2] -= 0.03
    feet[14:17, 0, 2] -= 0.03
    feet[17:19, 1, 2] -= 0.03
    feet[19:21, 0, 2] -= 0.03
    # Moving beside the platform with the foot below its top is valid.
    feet[21:] = [2.99, 3.0, 0.0]
    deep, sustained = penetration(feet, [box])
    assert np.flatnonzero(deep).tolist() == [11, 12, 14, 15, 16, 17, 18, 19]
    assert np.flatnonzero(sustained).tolist() == [15]


def test_loaded_speed_matches_the_same_foot_and_corner_on_a_single_surface():
    box = {"centre": [2, 0, 0.25], "size": [1, 2, 0.5], "yaw": 0}
    feet = np.zeros((4, 2, 2, 3))
    feet[:2, 0, :, 0] = [[0, 0], [0.03, -0.01]]
    feet[2:, 0, :, 0] = [[2, 2], [2.04, 2.5]]
    feet[2:, 0, :, 2] = 0.5
    # Both left corners move on the floor, only one stays on the box. The right foot
    # alternates between swing and support. No interval can span the step up.
    loads = np.array([[150, 150], [150, 0], [150, 150], [150, 0]])
    np.testing.assert_allclose(loaded_speeds(feet, loads, [box], 0.1), [0.2, 0.4])
    feet[:2, 0, :, 2] = [[0, 0.02], [0.02, 0]]
    np.testing.assert_allclose(loaded_speeds(feet, loads, [box], 0.1), [0.4])
    assert not len(loaded_speeds(feet, loads * 0, [box], 0.1))
    with pytest.raises(ValueError, match="load"):
        loaded_speeds(feet, -loads, [box], 0.1)


def test_solid_boxes_use_each_origin_once_and_keep_the_recorded_layout(tmp_path):
    from course_boxes import course_boxes

    path = tmp_path / "clip.json"
    obstacle = {"centre": [0.5, -0.5, 0.3], "size": [2.0, 1.0, 0.6], "yaw": 0.4}
    path.write_text(json.dumps({"boxes": [obstacle]}))
    clips = {key: SimpleNamespace(files=[path]) for key in ("up", "down", "other")}
    terrain = SimpleNamespace(sub_terrains=clips, num_rows=1, size=(24.0, 24.0))
    origins = np.array([[[24, 0, 0], [24, 0, 0], [0, -24, 0]]])
    first, second, floor = course_boxes(terrain, origins)
    np.testing.assert_allclose(first[0], [24.5, -0.5, 0.3])
    np.testing.assert_allclose(second[0], [0.5, -24.5, 0.3])
    assert first[1:] == second[1:] == (obstacle["size"], obstacle["yaw"])
    assert floor[0][2] + 0.5 * floor[1][2] == 0
    assert min(floor[1][:2]) / 2 >= 36


def test_control_names_must_match_the_training_recipe():
    config = dict(allocation="progress", allocation_role="both", shuffle_allocation=False, share=0.25)
    check_method("progress", config)
    check_method("progress_goal", dict(config, share=0))
    check_method("progress_clips", dict(config, allocation_role="clips"))
    check_method("progress_stop", dict(config, quiet_finish=True))
    check_method("progress_walk", dict(config, vary_walk_distance=True))
    check_method("height_shuffled", dict(config, allocation="height", shuffle_allocation=True))
    check_method("height_static", dict(config, allocation="height", fixed_walk=True))
    with pytest.raises(ValueError, match="Incorrect fixed_walk"):
        check_method("height_static", dict(config, allocation="height"))
    with pytest.raises(ValueError, match="Incorrect share"):
        check_method("progress_goal", config)
    with pytest.raises(ValueError, match="Incorrect allocation_role"):
        check_method("progress_practice", config)
    with pytest.raises(ValueError, match="Incorrect shuffle_allocation"):
        check_method("progress_shuffled", config)


def test_walk_practice_shortens_only_eligible_segments_and_keeps_target_outside_reach():
    segment = torch.tensor([[3.0, 4.0], [0.0, -1.5], [0.0, 0.0], [1.0, 1.0]])
    offset = torch.zeros(4, 3)
    offset[3] = torch.tensor([0.2, -0.1, 0.6])
    eligible = torch.tensor([True, True, True, False])
    actual = vary_walk_distance(offset, eligible, segment, torch.tensor([0.5, 0.99, 0.9, 0.3]), 0.4)
    torch.testing.assert_close(actual[0], torch.tensor([1.38, 1.84, 0.0]))
    torch.testing.assert_close(actual[1], torch.tensor([0.0, -1.089, 0.0]))
    torch.testing.assert_close(actual[2:], offset[2:])
    assert ((segment[:2] - actual[:2, :2]).norm(dim=-1) > 0.4).all()


def test_tower_contact_regions_allow_overlap_and_exclude_crossings():
    names = ["unsafe_contact", "unsafe_trunk", "unsafe_hip", "unsafe_knee", "unsafe_shoulder"]
    flags = np.zeros((9, 5), int)
    flags[1] = [3, 0, 0, 3, 0]
    flags[6] = [2, 0, 1, 2, 0]
    flags[-1] = [1, 1, 0, 0, 0]
    after = np.zeros_like(flags)
    after[-1] = flags[-1]
    early, late = contact_regions(names, flags, after)
    assert early == {"unsafe_trunk": 0, "unsafe_hip": 1, "unsafe_knee": 2, "unsafe_shoulder": 0}
    assert late["unsafe_trunk"] == sum(late.values()) == 1
    flags[6, 0] = 4
    with pytest.raises(ValueError, match="Regional flags"):
        contact_regions(names, flags, after)


def test_combined_course_losses_count_only_attempts_reaching_each_leg():
    # The first layout loses everyone on the approach. The second has one descent timeout,
    # two tower failures on different legs, and one finish.
    ends = np.zeros((2, 14, 3), dtype=int)
    ends[0, 0, 2] = 4
    ends[1, 1, 1] = ends[1, 6, 2] = ends[1, 11, 2] = ends[1, 12, 0] = 1
    hits = np.array([0, 1])
    losses, exposed = mixed_losses(ends, hits, 4)
    np.testing.assert_array_equal(losses.sum(0), [4, 1, 0, 0, 0, 0, 2])
    np.testing.assert_array_equal(exposed.sum(0), [8, 4, 3, 3, 3, 3, 3])
    outcomes = combined_outcomes(ends, hits, np.array([0, 1]), 4)
    np.testing.assert_allclose(outcomes, [[1, 0, 0, 0, 0], [0, 0.25, 0.25, 0.25, 0.25]])
    with pytest.raises(ValueError, match="tower losses"):
        combined_outcomes(ends, hits, np.array([1, 0]), 4)
    ends[1, 12, 0], ends[1, 5, 0] = 0, 1
    with pytest.raises(ValueError, match="Inconsistent"):
        mixed_losses(ends, hits, 4)


def test_completion_requires_the_goal_and_an_uncontested_deadline():
    # The goal term can fire together with a foot impact on the final transition.
    goal = torch.tensor([20, 20, 20, 0, 20])
    flags = torch.tensor([[0, 1], [1, 1], [1, 0], [0, 1], [0, 1]], dtype=torch.bool)
    truncated = torch.tensor([False, False, False, False, True])
    assert completed_goal(goal, flags, 1, truncated).tolist() == [True, False, False, False, False]


def test_continuous_finish_cannot_span_an_excursion_or_a_reset():
    history = FinishHistory(torch.zeros(4, 3), steps=2, height_tolerance=0.15, min_upright=0.9)
    pose = torch.zeros(4, 7)
    pose[:, 6] = 1
    radius = torch.full((4,), 0.3)
    all_worlds = torch.ones(4, dtype=torch.bool)
    history.observe(pose, all_worlds, radius)
    history.finish(~all_worlds, torch.tensor([False, True, False, False]))
    pose[2, 2] = 0.2
    history.observe(pose, torch.tensor([True, True, True, False]), radius)
    assert history.finish(all_worlds, all_worlds).tolist() == [True, False, False, False]


def test_stillness_discounts_marching_even_with_a_stationary_pelvis():
    velocity = torch.zeros(3, 3, 3)
    velocity[1, 1:, 0] = 0.3
    velocity[2, :, 1] = -0.3
    torch.testing.assert_close(stillness(velocity, 0.3), torch.tensor([1.0, 0.6, 0.5]))


def test_link_speed_uses_current_com_state_and_rotates_offset_into_world():
    com = torch.zeros(3, 2, 6)
    pose = torch.zeros(3, 2, 7)
    pose[..., 6] = 1
    offset = torch.zeros(3, 2, 3)
    data = SimpleNamespace(
        body_com_vel_w=SimpleNamespace(torch=com),
        body_link_pose_w=SimpleNamespace(torch=pose),
        body_com_pos_b=SimpleNamespace(torch=offset),
    )
    # The local x offset points along world y after a quarter turn about z.
    pose[2, 1, 5:7] = 0.5**0.5
    offset[2, 1, 0] = 0.25
    com[2, 1, 5] = 2
    expected = torch.zeros(2, 1, 3)
    expected[1, 0, 0] = 0.5
    torch.testing.assert_close(link_linear_velocity(data, slice(1, None), [1]), expected)
    com[2, 1, 0] = -0.5
    assert link_linear_velocity(data, slice(None), slice(None)).abs().max() < 1e-6


def test_finish_speeds_pool_held_episodes_and_exclude_earlier_motion():
    history = FinishMotion(2, steps=2, device="cpu")
    velocity = torch.zeros(2, 3, 3)
    history.observe(velocity + 100)
    velocity[0, :, 0] = torch.tensor([1.0, 2.0, -4.0])
    velocity[1] = torch.nan
    history.observe(velocity)
    history.observe(-velocity)
    speeds = history.finish(torch.tensor([True, False]))
    torch.testing.assert_close(speeds, torch.tensor([[1.0, 3.0], [0.0, 0.0]]))
    values = np.zeros((1, 5, 2))
    values[0, 0] = speeds[0].numpy()
    row = {"eval/held_speed_sum": values}
    assert "root 0.250, ankles 0.750" in finish_speeds(row, [0], np.array([[1, 3]]))
    with pytest.raises(ValueError, match="without a held finish"):
        finish_speeds(row, [0], np.array([[0, 3]]))


def test_a_previous_hold_can_be_lost_before_the_deadline():
    history = FinishHistory(torch.zeros(2, 3), steps=2, height_tolerance=0.15, min_upright=0.9)
    pose = torch.zeros(2, 7)
    pose[:, 6] = 1
    radius = torch.full((2,), 0.3)
    both = torch.ones(2, dtype=torch.bool)
    history.observe(pose, both, radius)
    history.observe(pose, both, radius)
    pose[0, 0] = 1.0
    history.observe(pose, both, radius)
    assert history.settled.tolist() == [True, True]
    assert not history.finish(~both, torch.tensor([True, False])).any()
    assert history.settled.tolist() == [False, True]


def test_drop_support_requires_load_on_the_lower_foot_beyond_the_edge():
    # Approach along -y. The left ankle has passed the edge and the right foot still supports the robot on top.
    history = DropHistory(torch.tensor([[1.0, 3.0]]), torch.tensor([[0.0, -1.0]]), torch.tensor([0.1]))
    feet = torch.tensor([[[1.0, 2.9, 0.14], [1.0, 3.1, 0.64]]])
    load = torch.tensor([[0.0, 300.0]])
    history.observe(feet, load.flip(1), torch.tensor([False]))
    history.observe(feet, load, torch.tensor([True]))
    assert history.passed.tolist() == [[True, False]]
    history.observe(feet, load.flip(1), torch.tensor([True]))
    assert history.passed.tolist() == [[True, True]]


def test_drop_arrival_marks_only_the_first_on_box_command_per_world():
    history = DropHistory(torch.zeros(3, 2), torch.zeros(3, 2), torch.zeros(3))
    first = torch.tensor([True, False, False])
    both = torch.tensor([True, True, False])
    assert torch.equal(history.enter(first), first)
    assert not history.enter(torch.zeros_like(first)).any()
    assert history.enter(both).tolist() == [False, True, False]
    assert torch.equal(history.arrived, both)


@pytest.fixture
def drop_report():
    tasks = [f"climb_{i} z0.8 course" for first in (8500, 8600) for i in range(first, first + 24)]
    args = dict(
        frozen=True,
        first_episode=True,
        ladder="0,1",
        levels="0.8",
        segment=12,
        deadline="segment",
        drop_probe="matched",
        load="policy.pt",
        eval_envs=96,
    )
    row = {"eval/episodes": [[1, 1, 0, 0, 0]] * 48, "eval/tasks": [[1, 0]] * 48, "eval/drop_arrivals": [1] * 48}
    return dict(args=args, tasks=tasks, history=[row], seen=[False] * 48, ends=[[[0, 0, 0], [1, 0, 1]]] * 48)


def test_reserved_pair_uses_frozen_weights_and_isolates_drop_commands(tmp_path, monkeypatch):
    policy = tmp_path / "braking/scratch/deficit_s222.pt"
    policy.parent.mkdir(parents=True)
    policy.write_bytes(b"last")
    manifest = {str(policy.relative_to(tmp_path)): hashlib.sha256(policy.read_bytes()).hexdigest()}
    (tmp_path / "frozen.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("DROP_DISTANCE", "0.7")
    monkeypatch.setenv("FINE_PHYSICS", "1")
    monkeypatch.setenv("VARY_LANDINGS", "1")
    monkeypatch.setenv("MOTION_COST", "8")
    calls = []

    def record(command, *, env, **kwargs):
        assert str(policy) in command
        assert not {"FINE_PHYSICS", "VARY_LANDINGS", "MOTION_COST"}.intersection(env)
        calls.append((env["REPLICATION"], env.get("DROP_DISTANCE")))

    monkeypatch.setattr(study.subprocess, "run", record)
    study.evaluate(tmp_path, "braking", "deficit", 222, True)
    assert calls == [
        ("3", None),
        ("mixed_test", None),
        ("mixed_near_test", None),
        ("drops_test", None),
        ("drops_test", "0.52"),
        ("drops_test", "0.11"),
    ]
    policy.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed checkpoint"):
        study.evaluate(tmp_path, "braking", "deficit", 222, True)


@pytest.mark.parametrize(
    ("followup", "control", "count", "splits"),
    [
        ("walking", "deficit_clips_balanced", 12, ("walk_test", "walk_mixed_test")),
        ("identity", "deficit_tracking_shuffled", 9, ("identity", "identity_near")),
    ],
)
def test_followup_reuses_controls_on_separate_frozen_routes(tmp_path, monkeypatch, followup, control, count, splits):
    jobs = study.jobs(followup)
    assert len(set(jobs)) == len(jobs) == count
    assert [(m, s) for _, m, s in jobs[:3]] == [(control, seed) for seed in (222, 223, 224)]
    assert set(jobs[3:]) <= set(study.JOBS)
    group, method, seed = jobs[3]
    checkpoint = tmp_path / group / "scratch" / f"{method}_s{seed}.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"original")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    key = str(checkpoint.relative_to(tmp_path))
    (tmp_path / f"frozen_{followup}.json").write_text(json.dumps({key: digest}))
    calls = []

    def record(command, *, env, **kwargs):
        assert str(checkpoint) in command
        split = env["REPLICATION"]
        assert command[-1] == str(checkpoint.with_suffix(f".{split}.json"))
        assert ("COURSE_TRACE" in env) == (split != "walk_test")
        calls.append(split)

    monkeypatch.setattr(study.subprocess, "run", record)
    study.evaluate(tmp_path, group, method, seed, True, followup=followup)
    assert tuple(calls) == splits


def test_fine_diagnostic_cannot_replace_standard_course_evaluation(tmp_path):
    path = tmp_path / "fine.json"
    path.write_text(json.dumps(dict(args={}, physics_dt=1 / 240, step_dt=1 / 30)))
    with pytest.raises(ValueError, match="frequency"):
        read_family(path, "policy.pt", set(), range(1))
    path.write_text(json.dumps(dict(args={}, physics_dt=1 / 240, step_dt=1 / 60)))
    with pytest.raises(ValueError, match="frequency"):
        read_family(path, "policy.pt", set(), range(1), fine=True)


def test_reserved_drops_reject_development_footprints_and_restarted_clocks(tmp_path, drop_report):
    path = tmp_path / "held.json"
    drop_report["args"]["seed"] = 212
    path.write_text(json.dumps(drop_report))
    with pytest.raises(ValueError, match="reserved drop seed and total deadline"):
        score_drops(path, confirmation=True)
    drop_report["args"].update(drop_probe=None, deadline="total")
    path.write_text(json.dumps(drop_report))
    with pytest.raises(ValueError, match="climb_9000"):
        score_drops(path, confirmation=True)
    drop_report["tasks"] = [f"climb_{i} z0.8 course" for first in (9000, 9100) for i in range(first, first + 24)]
    path.write_text(json.dumps(drop_report))
    _, rates = score_drops(path, confirmation=True)
    np.testing.assert_array_equal(rates.mean((0, 1)), [1, 1, 0])


def test_drop_probe_requires_a_matched_deadline_and_every_arrival(tmp_path, drop_report):
    path = tmp_path / "probe.json"
    report = drop_report
    args, row = report["args"], report["history"][0]
    path.write_text(json.dumps(report))
    _, rates = score_drops(path)
    np.testing.assert_array_equal(rates.mean((0, 1)), [1, 1, 0])
    row["eval/drop_arrivals"][0] = 0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="arrival counts"):
        score_drops(path)
    args["deadline"] = "total"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="segment deadline"):
        score_drops(path)


def test_arrival_pair_uses_unconditional_floor_outcomes_and_the_same_policy(tmp_path, drop_report):
    matched, clear = tmp_path / "matched.json", tmp_path / "clear.json"
    matched.write_text(json.dumps(drop_report))
    drop_report["args"]["drop_probe"] = "clear"
    # One robot reaches the platform and falls. Another never gets up. Both are floor losses.
    drop_report["history"][0]["eval/tasks"][:2] = [[0, 0], [0, 0]]
    drop_report["history"][0]["eval/drop_arrivals"][1] = 0
    drop_report["ends"][:2] = [[[0, 0, 0], [0, 0, 2]], [[0, 0, 1], [0, 0, 1]]]
    clear.write_text(json.dumps(drop_report))
    change = score_arrival_pair([clear, matched])
    np.testing.assert_array_equal(change.sum(1), [[-1, -2, 0], [0, 0, 0]])
    drop_report["args"]["load"] = "other.pt"
    clear.write_text(json.dumps(drop_report))
    with pytest.raises(ValueError, match="Unmatched policy"):
        score_arrival_pair([matched, clear])


def test_reset_changes_only_future_discounts_and_advantage_groups():
    kinds = torch.tensor([0, 1])
    learner = HybridPPO(2, 1, 2, "cpu", hidden=(4,), steps=3, epochs=0, kinds=kinds, lam=1.0)
    learner.gamma = torch.tensor([0.5, 0.75])
    with torch.no_grad():
        for parameter in learner.agent.parameters():
            parameter.zero_()
    obs = torch.zeros(2, 2)
    for t, reward in enumerate([[0.0, 1.0], [2.0, 4.0], [5.0, 7.0]]):
        learner.act(obs)
        learner.record(torch.tensor(reward), torch.full((2,), t >= 1), torch.zeros(2, dtype=torch.bool))
        if t == 1:
            kinds.copy_(1 - kinds)
            learner.gamma.copy_(torch.tensor([0.75, 0.5]))
    learner.update(obs)
    stats = learner.agent.returns
    returns = learner.flat["returns"] * stats.var.sqrt() + stats.mean
    torch.testing.assert_close(returns, torch.tensor([1.0, 4.0, 2.0, 4.0, 5.0, 7.0]))
    for group in ([0, 2, 5], [1, 3, 4]):
        advantage = learner.flat["advantages"][group]
        torch.testing.assert_close(advantage.mean(), torch.tensor(0.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(advantage.square().mean(), torch.tensor(1.0))


def test_practice_scores_match_autograd_with_imitation_and_changing_tasks():
    """Differentiate the actual actor head for each transition independently of the batched contraction."""
    torch.manual_seed(31)
    kinds = torch.tensor([0] * 6 + [1] * 2)
    learner = HybridPPO(5, 3, 8, "cpu", hidden=(8,), steps=2, epochs=0, kinds=kinds, imitation=True)
    transfer = CourseTransfer(learner, torch.tensor([0, 1]), torch.tensor([False, True]), 6)
    transfer.sources.copy_(torch.tensor([[0, 1, 2, 3, 10, 11], [1, 0, 3, 2, 11, 10]]))
    behavior_means = []
    for shift in (0.0, 4.0):
        obs = torch.randn(8, 5) + shift
        learner.act(obs, targets=torch.randn(8, 3), target_weights=kinds.float())
        # Keep the actual action-time normalization in the independent autograd calculation.
        behavior_means.append(learner.policy(obs))
        learner.record(torch.randn(8), torch.zeros(8, dtype=torch.bool), torch.zeros(8, dtype=torch.bool))
    learner.update(obs, transfer=transfer)
    flat = learner.flat
    policy = torch.distributions.Normal(torch.cat(behavior_means), learner.agent.log_std.exp())
    objective = policy.log_prob(flat["actions"]).sum(-1) * flat["advantages"]
    objective -= flat["target_weights"] * (policy.mean - flat["targets"]).square().sum(-1)

    def direction(loss):
        gradients = torch.autograd.grad(loss, list(learner.agent.actor[-1].parameters()), retain_graph=True)
        return F.normalize(torch.cat([g.flatten() for g in gradients]), dim=0)

    reference = F.normalize(direction(objective[0::8].sum()) + direction(objective[1::8].sum()), dim=0)
    scores = transfer.read().flatten()
    for task in transfer.sources.unique():
        rows = (transfer.sources == task).nonzero()
        cosines = [direction(objective[t * 8 + j + 2]) @ reference for t, j in rows]
        torch.testing.assert_close(scores[task], torch.stack(cosines).mean(), atol=1e-6, rtol=1e-5)


def test_motion_matching_excludes_outside_frames_and_pairs_pose_with_its_own_velocity():
    # Frames 0 and 3 are exact matches outside the training window. Inside it the two
    # frames match either the pose or the velocity, at squared costs of 1 and 4.
    tasks = torch.tensor([[0, 1, 2, 3]])
    pose = torch.tensor([[0.0], [0.0], [2.0], [0.0]])
    velocity = torch.tensor([[0.0], [10.0], [0.0], [0.0]])
    support = MotionSupport(tasks, pose, velocity, horizon=0.1)
    actual = support.error(pose, velocity, torch.tensor([True, True, True, False]))
    torch.testing.assert_close(actual, torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_g1_posture_resolves_all_three_waist_rotations_in_the_pelvis_frame():
    from scipy.spatial.transform import Rotation

    joint = torch.zeros(2, 29)
    joint[:, 12:15] = torch.tensor([[0.5, -0.3, 0.2], [-0.2, 0.1, 0.3]])
    root = Rotation.from_euler("XYZ", [[0.1, 0.2, 1.1], [0.3, -0.4, -2.0]])
    torso = root * Rotation.from_euler("ZXY", joint[:, 12:15].numpy())
    pose = torch.zeros(2, 7)
    pose[:, 3:] = torch.from_numpy(root.as_quat())
    body = g1_posture(joint, pelvis_motion(pose, torch.zeros(2, 6), 0.1))
    np.testing.assert_allclose(body[:, -3:], torso.inv().apply([0, 0, 1]), atol=1e-6)


def test_posture_envelope_catches_compounded_lean_and_excludes_held_out_extremes_and_resets():
    # Training includes a 30 degree lean at either joint separately. Only a held-out
    # frame leans at both. The combined 60 degree torso tilt crosses the demonstrated range.
    task = torch.tensor([[0, 0, 1, 2]])
    joint = torch.zeros(3, 29)
    joint[[0, 2], 14] = -torch.pi / 6
    pelvis = torch.zeros(3, 9)
    pelvis[0, 2] = 2
    pelvis[1:, 0] = 1
    pelvis[1:, 2] = 3**0.5
    velocity = torch.zeros_like(joint)
    base = MotionSupport(task, joint, velocity, 0.1, pelvis)
    bounded = MotionSupport(task, joint, velocity, 0.1, pelvis, envelope=True)
    valid = torch.tensor([True, True, True])
    # The largest deviation here is in the forward and vertical components of up.
    delta = bounded.error(joint, velocity, valid, pelvis) - base.error(joint, velocity, valid, pelvis)
    torch.testing.assert_close(delta, torch.tensor([0.0, 0.0, ((3**0.5 - 1) / 2) ** 2]))
    joint[2, 5] = 0.8
    delta = bounded.error(joint, velocity, valid, pelvis) - base.error(joint, velocity, valid, pelvis)
    torch.testing.assert_close(delta, torch.tensor([0.0, 0.0, 0.64]))
    valid[2] = False
    assert bounded.error(joint, velocity, valid, pelvis)[2] == 0


def test_motion_audit_compares_whole_intervals_and_separates_arrival_from_the_hold():
    # These clips have the same set of poses. Playing one backwards must cost more than an exact match.
    poses = np.deg2rad(np.arange(13)[:, None])
    forward = sequences(poses)
    backward = sequences(poses[::-1])
    np.testing.assert_allclose(sequence_error(np.vstack((forward, backward)), forward), [0, np.sqrt(72)])
    assert not len(sequences(poses[:-1]))

    # The root passes the last target early on a different leg and later arrives tipped over.
    frames = np.zeros((4, 37))
    frames[:, 36] = [0, 1, 1, 1]
    frames[1, 3] = 1
    frames[3, 0] = 1
    assert approach_length(frames, np.zeros((3, 3))) == 2


def test_motion_audit_distinguishes_leaning_back_from_bowing_and_turning():
    # Twenty degrees backward at two headings, then a bow and a turn on the spot.
    c, s = np.cos(np.deg2rad(10)), np.sin(np.deg2rad(10))
    rotations = np.array([[0, -s, 0, c], [s, 0, c, 0], [0, s, 0, c], [0, 0, 1, 0]])
    assert backward_lean(rotations[:2]) == 1.0
    assert backward_lean(rotations[2:]) == 0.0


def test_dynamics_probe_keeps_recordings_together_and_excludes_reset_transitions():
    tasks = torch.tensor([[0, 0, 5, 7], [1, 7, 12, 14], [1, 12, 16, 19], [2, 19, 25, 26]])
    names = ["climb_05 z0.8 up", "climb_00 z0.8 up", "climb_00 z0.8 down", "climb_6400 z0.8 course"]
    train, test = split_frames(tasks, names, torch.tensor([True, True, True, False]))
    assert train.tolist() == [[0, 0]]
    assert test.tolist() == [[1, 7], [2, 12]]


def test_exit_replays_keep_only_available_approaches_and_do_not_reweight_missing_layouts():
    valid = torch.tensor([False, True, False, True, True, False, False, True, False])
    picks, used = balanced_indices(valid, layouts=3, capacity=6)
    assert used == 3
    assert picks[:used].tolist() == [3, 1, 4]
    assert len(picks) == 6 and valid[picks].all()


def test_exit_scoring_keeps_interrupted_trials_for_success_and_weights_layouts_equally():
    interrupted = torch.zeros(3, 2, 4, dtype=torch.bool)
    interrupted[0, 0, 1] = True
    error = torch.ones(3, 2, 4)
    error[0] = 100
    error[1:, :, 1] = 0.5
    stopped = torch.zeros_like(interrupted)
    stopped[:, 0, 0] = True
    stopped[1:, 0, 1] = True
    stopped[1:, 0, 3] = True
    data = {
        "approaches": 12,
        "eligible": 3,
        "layouts": [8200, 8201, 8201],
        "branches": ["nominal", "gradient", "opposite", "repeat"],
        "interrupted": interrupted.tolist(),
        "tracking_error": error.tolist(),
        "stopped": stopped.tolist(),
        "continued": stopped.tolist(),
    }
    score = summarize_exits({"exits": data, "args": {"probe_dynamics": "full"}})
    assert score["interrupted"] == 1 and score["relative_tracking_error"][1] == 0.5
    assert score["stopped"]["effect"] == -0.25
    assert score["stopped"]["repeat_disagreement"] == pytest.approx(1 / 3)
    assert score["continued"]["effect"] == 0


def test_descent_match_ends_at_the_first_midpoint_and_skips_short_approaches():
    tasks = torch.tensor([[0, 0, 11, 12], [1, 12, 23, 24]])
    height = torch.tensor([1.5] * 8 + [1.0, 1.1, 0.9, 0.5] + [1.2] * 4 + [0.6] * 8)
    sequence = torch.arange(24).view(24, 1)
    frames, bank = descent_windows(tasks, torch.tensor([True, True]), sequence, height)
    assert frames.tolist() == [2]
    assert bank.flatten().tolist() == list(range(2, 9))


def test_exit_projection_preserves_linearized_terminal_state_and_keeps_unrelated_actions():
    actions = torch.zeros(2, STEPS, JOINTS, requires_grad=True)
    terminal = actions[:, -1, :1] + actions[:, -1, 1:2]
    direction = torch.ones_like(actions)
    direction[:, -1, 1] = 0
    projected = project_action(direction, terminal, actions)
    torch.testing.assert_close(projected[:, -1, :2].sum(1), torch.zeros(2), atol=1.0e-6, rtol=0)
    torch.testing.assert_close(projected[:, -1, 0], torch.full((2,), 0.5))
    torch.testing.assert_close(projected[:, :-1], direction[:, :-1])


def test_exit_correction_replays_the_same_action_sequence_for_stopping_and_continuing():
    tasks = torch.tensor([[0, 0, 5, 7], [1, 7, 12, 14]])
    sequence = torch.zeros(14, BODY)
    sequence[8:, 0] = 1.0
    frames, bank = descent_windows(tasks, torch.tensor([False, True]), sequence)

    def model(state, command):
        return torch.nn.functional.pad(command, (0, BODY - JOINTS))

    nominal = torch.zeros(1, STEPS, JOINTS)
    controls, future, match = corrections(model, torch.zeros(1, BODY), nominal, bank)
    assert frames[match].item() == 7 and future[0, :, 0].eq(1).all()
    torch.testing.assert_close(controls[:8], controls[8:])
    order, inverse = branch_order(len(controls), controls.device)
    torch.testing.assert_close(controls[order][inverse], controls)
    assert (order[:8] < 8).all() and (order[8:] >= 8).all()
    torch.testing.assert_close(controls[5], nominal[0])
    assert controls[6, :, 0].gt(0).all()
    torch.testing.assert_close(controls[0], controls[3])
    assert controls[1, :, 0].gt(0).all() and controls[2, :, 0].lt(0).all()


def test_model_intervention_has_the_right_sign_and_matches_the_control_budget():
    # A joint setpoint moves the first joint immediately and persists for later frames.
    def integrator(state, command):
        return torch.nn.functional.pad(command.cumsum(1), (0, BODY - JOINTS))

    nominal = torch.zeros(2, STEPS, JOINTS)
    reference = torch.zeros(2, STEPS, BODY)
    reference[:, -1, 0] = torch.tensor([1.0, -1.0])
    branch = interventions((integrator, integrator), None, nominal, reference)
    assert (branch[0, 1, :, 0] > 0).all() and (branch[1, 1, :, 0] < 0).all()
    torch.testing.assert_close(branch[:, 0], nominal)
    torch.testing.assert_close(branch[:, -1], nominal)
    torch.testing.assert_close(branch[:, 1:-1:2], -branch[:, 2:-1:2])
    torch.testing.assert_close(branch[:, 1:-1].square().mean((-2, -1)).sqrt(), torch.full((2, 6), 0.025))


def test_pelvis_matching_is_invariant_to_course_heading_but_detects_a_backward_lean():
    # Same forward movement along +x and +y, then a backward lean with the same local forward velocity.
    half = 0.5**0.5
    pose = torch.zeros(3, 7)
    pose[:, 3:] = torch.tensor([[0, 0, 0, 1], [0, 0, half, half], [0, -half, 0, half]])
    pose[1, :3] = torch.tensor([2, 3, 4])
    velocity = torch.zeros(3, 6)
    velocity[:, :3] = torch.eye(3)
    features = pelvis_motion(pose, velocity, 0.1)
    torch.testing.assert_close(features[0], features[1])
    torch.testing.assert_close(features[0, 3:], features[2, 3:])
    assert not torch.allclose(features[0, :3], features[2, :3])


def test_height_matching_counts_each_loss_once_and_forgets_the_previous_interval():
    # A flat start, two drops and a rise. The last row is ineligible for tracking.
    steps = torch.tensor([[0.0, -0.58, -0.34, 0.4]]).expand(5, -1)
    clips = torch.tensor([0.4, 0.6, -0.35, -0.6, 0.0])
    matcher = HeightMatching(steps, clips, clips != 0)
    matcher.record(torch.full((4,), 4), torch.tensor([0, 1, 1, 2]), torch.tensor([True, True, True, False]))
    # The two ascents tie for last when the robot falls from 58 cm. Among the
    # sixteen ordered pairs, the near descent wins seven and the far one five.
    uniform = torch.tensor([0.25, 0.25, 0.25, 0.25, 0.0])
    dropped = torch.tensor([2, 2, 5, 7, 0]) / 16
    torch.testing.assert_close(matcher.read(), (uniform + 2 * dropped) / 3)
    torch.testing.assert_close(matcher.read(), uniform)
    matcher.record(torch.tensor([4]), torch.tensor([3]), torch.tensor([True]))
    torch.testing.assert_close(matcher.read(), torch.tensor([7, 5, 2, 2, 0]) / 16)


def test_walk_window_uses_the_initial_heading_and_preserves_the_source():
    poses = np.zeros((160, 36))
    poses[:, 5:7] = np.sqrt(0.5)
    poses[:, 1] = 2 * np.clip((np.arange(160) - 33) / 90, 0, 1)
    original = poses.copy()
    assert walk_window(poses) == 18
    np.testing.assert_array_equal(poses, original)


def test_matching_prefers_walks_for_flat_legs_without_sampling_the_course_as_a_walk():
    tracking = torch.tensor([True, True, True, False])
    clips = torch.tensor([0.4, -0.4, 0.0, 0.0])
    steps = torch.zeros((4, 1))
    matcher = HeightMatching(steps, clips, tracking)
    matcher.record(torch.tensor([3]), torch.tensor([0]), torch.tensor([True]))
    weights = matcher.read()
    torch.testing.assert_close(weights, torch.tensor([2, 2, 5, 0]) / 9)
    first = {
        "iteration": 100,
        "full/step_heights": steps.tolist(),
        "clip/step_heights": clips.tolist(),
        "task_shares": [[0, 0, 0, 1], [1 / 3, 1 / 3, 1 / 3, 0]],
        "full/episodes": [1, 0],
        "full/completion": [0, 0],
        "full/failed_legs": [[0], [0], [0], [1]],
    }
    second = dict(first, iteration=200, task_shares=[[0, 0, 0, 1], weights.tolist()])
    config = dict(interval=100, log_interval=100, shuffle_allocation=False)
    run = dict(args=config, tasks=["a up", "b down", "c walk", "d course"], history=[first, second])
    verify_matching(run, np.zeros(4, dtype=bool))


def test_fixed_walk_preference_survives_downhill_losses_and_empty_intervals():
    tracking = torch.tensor([True, True, True, False])
    clips = torch.tensor([0.4, -0.4, 0.0, 0.0])
    steps = torch.tensor([[0.0], [0.0], [0.0], [-0.4]])
    matcher = HeightMatching(steps, clips, tracking)
    matcher.record(torch.tensor([3]), torch.tensor([0]), torch.tensor([True]))
    weights = matcher.read(fixed_walk=True)
    torch.testing.assert_close(weights, torch.tensor([2, 2, 5, 0]) / 9)
    assert not matcher.failures.any()
    torch.testing.assert_close(matcher.read(fixed_walk=True), weights)
    first = {
        "iteration": 100,
        "full/step_heights": steps.tolist(),
        "clip/step_heights": clips.tolist(),
        "task_shares": [[0, 0, 0, 1], [1 / 3, 1 / 3, 1 / 3, 0]],
        "full/episodes": [1, 0],
        "full/completion": [0, 0],
        "full/failed_legs": [[0], [0], [0], [1]],
    }
    second = dict(first, iteration=200, task_shares=[[0, 0, 0, 1], weights.tolist()])
    config = dict(interval=100, log_interval=100, shuffle_allocation=False, fixed_walk=True)
    run = dict(args=config, tasks=["a up", "b down", "c walk", "d course"], history=[first, second])
    held = np.zeros(4, dtype=bool)
    verify_matching(run, held)
    config["fixed_walk"] = False
    with pytest.raises(ValueError, match="prior failures at update 200"):
        verify_matching(run, held)


def test_matching_audit_uses_the_prior_interval_and_checks_shuffled_weights():
    first = {
        "iteration": 100,
        "full/step_heights": [[0], [0], [-0.58]],
        "clip/step_heights": [0.4, -0.58, 0],
        "task_shares": [[0, 0, 1], [0.5, 0.5, 0]],
        "full/episodes": [2, 0],
        "full/completion": [0.5, 0],
        "full/failed_legs": [[0], [0], [1]],
    }
    second = dict(first, iteration=200, task_shares=[[0, 0, 1], [0.25, 0.75, 0]])
    config = dict(interval=100, log_interval=100, shuffle_allocation=False)
    run = dict(args=config, tasks=["a up", "b down", "c course"], history=[first, second])
    held = np.zeros(3, dtype=bool)
    verify_matching(run, held)
    second["task_shares"][1] = [0.75, 0.25, 0]
    with pytest.raises(ValueError, match="prior failures at update 200"):
        verify_matching(run, held)
    config["shuffle_allocation"] = True
    verify_matching(run, held)
    second["full/failed_legs"] = [[0], [0], [2]]
    with pytest.raises(ValueError, match="failed leg counts"):
        verify_matching(run, held)


def test_tournament_excludes_held_out_winner_and_splits_ties():
    scores = torch.tensor([[0.0, 1.0, 1.0, 5.0]])
    eligible = torch.tensor([[True, True, True, False]])
    torch.testing.assert_close(tournament(scores, eligible), torch.tensor([[1.0, 4.0, 4.0, 0.0]]) / 9)


def test_shuffled_allocation_keeps_role_budgets_and_exclusions():
    weights = torch.tensor([[0.0, 0.1, 0.6, 0.3, 0.0], [0.1, 0.0, 0.2, 0.4, 0.3]])
    eligible = weights > 0
    rng = torch.Generator().manual_seed(14)
    state = torch.random.get_rng_state()
    draws = torch.stack([shuffle_allocation(weights, eligible, rng) for _ in range(8)])
    torch.testing.assert_close(draws.sort(-1).values, weights.sort(-1).values.expand_as(draws))
    assert not draws[:, ~eligible].any()
    assert (draws != weights).any(0).any(1).all()
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.fixture
def courses(tmp_path, monkeypatch):
    """Generate courses from standing poses at floor and platform level."""
    source, out = tmp_path / "source", tmp_path / "courses"
    source.mkdir()
    poses = np.zeros((148, 7))
    poses[:, 6] = 1
    poses[0, 2], poses[-1, 2] = 0.84, 1.6
    for level in ("0.6", "0.7", "0.8", "0.9", "1.0", "1.1", "1.2"):
        stem = f"climb_26_z{level}"
        np.savetxt(source / f"{stem}.csv", poses, delimiter=",")
        boxes = [{"size": [2, 2, 0.84]}, {"size": [4, 4, 0.06]}]
        (source / f"{stem}.json").write_text(json.dumps({"fps": 30, "boxes": boxes}))
    generator = Path(__file__).with_name("make_long_courses.py")

    def generate(sets):
        monkeypatch.setattr(sys, "argv", [str(generator), str(source), str(out), "24", sets])
        runpy.run_path(str(generator))
        return out

    return generate


def test_height_matching_uses_the_supporting_surface_and_only_training_files(courses):
    out = courses("drop@0.58+200:8400-8400,lines@0.0+10000:6000-6000")
    names = ["climb_26 z0.8 up", "climb_8600 z0.8 course", "climb_16000 z0.8 course", "unread z0.8 course"]
    matching = HeightMatching.from_layouts(
        out, names, torch.tensor([[2], [1]]), torch.tensor([True, False, False, False]), 10
    )
    torch.testing.assert_close(matching.clips, torch.tensor([0.78, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(matching.steps[1, :2], torch.tensor([0.58, -0.58]))
    assert matching.steps[2:].count_nonzero() == 0
    stairs = {"boxes": [{"size": [1, 1, 0.56]}, {"size": [1, 1, 0.27]}]}
    assert clip_step(stairs, "down") == pytest.approx(-0.29)


def test_course_preserves_stance_height_above_each_surface(courses):
    """The source clip and course have different floor thicknesses."""
    out = courses("lines1:6400-6400")
    data = json.loads((out / "climb_6400_z0.8.json").read_text())
    slab, box = [b["size"][2] for b in data["boxes"]]
    course = data["course"]
    frames = np.loadtxt(out / "climb_6400_z0.8.csv", delimiter=",")
    height = frames[course["first"] :: course["stride"], 2]
    np.testing.assert_allclose(height - [slab, box, slab], [0.78, 0.76, 0.78], atol=1.0e-6)


def test_tower_leaves_room_for_perturbed_start(courses):
    """A U-turn used to put the fourth platform around the initial pose on the floor."""
    out = courses("towers:4115-4115")
    start = np.loadtxt(out / "climb_4115_z0.8.csv", delimiter=",")[0, :2]
    platforms = json.loads((out / "climb_4115_z0.8.json").read_text())["boxes"][1:]
    assert len(platforms) == 4
    for box in platforms:
        gap = np.abs(start - box["centre"][:2]) - np.asarray(box["size"][:2]) / 2
        assert gap.max() > 0.5


def test_nearer_landings_preserve_mixed_obstacles_starts_and_tower_goals(courses):
    out = courses("mixed:8200-8200,mixed_near@0.52+100:8200-8200")
    original, near = [out / f"climb_{n}_z0.8" for n in (8200, 8300)]
    layout = json.loads(Path(f"{original}.json").read_text())
    assert layout == json.loads(Path(f"{near}.json").read_text())
    a, b = [np.loadtxt(f"{p}.csv", delimiter=",").reshape(-1, 5, 7) for p in (original, near)]
    for i, box in enumerate(layout["boxes"][1:4], start=1):
        forward = np.array([np.cos(box["yaw"]), np.sin(box["yaw"])])
        edge = box["centre"][:2] + 0.5 * box["size"][0] * forward
        for poses, distance in ((a, 0.9), (b, 0.52)):
            np.testing.assert_allclose((poses[2 * i, :, :2] - edge) @ forward, distance, atol=1e-6)
        a[2 * i, :, :2] -= 0.38 * forward
    np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)


def test_matched_drop_changes_only_the_box_height_and_top_pose(courses):
    out = courses("drop@0.45+100:8400-8400,drop@0.58+200:8400-8400")
    starts = []
    for number, height in ((8500, 0.45), (8600, 0.58)):
        data = json.loads((out / f"climb_{number}_z0.8.json").read_text())
        floor, box = data["boxes"]
        assert box["size"][2] - floor["size"][2] == pytest.approx(height)
        course = data["course"]
        frames = np.loadtxt(out / f"climb_{number}_z0.8.csv", delimiter=",")
        start, top, finish = frames[course["first"] :: course["stride"]]
        top[2] -= height
        starts.append((box, np.stack((start, top, finish))))
    (low, first), (high, second) = starts
    np.testing.assert_allclose(first, second)
    assert low["centre"][:2] == high["centre"][:2]
    assert low["size"][:2] == high["size"][:2]
    assert low["yaw"] == high["yaw"]


def test_course_ladder_advances_each_family_only_from_its_current_routes():
    # The six courses are matched line/tower pairs at three heights. The last task is held out.
    routes = torch.tensor([[0, 1], [2, 3], [4, 5]])
    eligible = torch.tensor([[True] * 6 + [False], [False] * 7])
    ladder = CourseLadder(routes, torch.tensor([False] * 5 + [True, False]), eligible)
    assert ladder.height_fraction().item() == 0
    torch.testing.assert_close(ladder.routes(), torch.tensor([0, 1]))
    assert ladder.mask()[0].tolist() == [True, True, True, True, False, False, False]
    ladder.record(ladder.routes(), torch.ones(2), torch.tensor([0.5, 0.25]))
    ladder.advance()
    torch.testing.assert_close(ladder.routes(), torch.tensor([2, 1]))
    assert ladder.height_fraction().item() == 0.25
    assert ladder.mask()[0].tolist() == [True, True, True, True, True, False, False]
    # A late finish at level zero and an unfinished tower episode cannot promote either family.
    ladder.record(routes[0], torch.tensor([1.0, 0.0]), torch.ones(2))
    ladder.advance()
    torch.testing.assert_close(ladder.routes(), torch.tensor([2, 1]))
    for _ in range(3):
        ladder.record(ladder.routes(), torch.ones(2), torch.ones(2))
        ladder.advance()
    assert ladder.height_fraction().item() == 1
