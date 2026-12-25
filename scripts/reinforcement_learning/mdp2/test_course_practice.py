# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU contracts for the paired G1 motion-allocation experiment."""

import numpy as np
import pytest
import torch
from course_practice import (
    COMMAND_RMS,
    MotionUpdates,
    PairedPractice,
    TrackingSplit,
    correction,
    feedback_targets,
    filtered_change,
    filtered_features,
    head_directions,
    normalize_directions,
    paired_effects,
    practice_weights,
    priorities,
    route_preview,
    sequence_bank,
)
from hybrid_ppo import HybridPPO
from probe_motion_dynamics import BODY, JOINTS, STEPS
from score_paired_practice import check_support_gap, check_weights


@pytest.mark.parametrize("preview", [0, 3])
def test_tracking_labels_use_the_student_state_and_skip_episode_and_preview(preview):
    # Five sensor entries, two actions, three episode entries and a four-entry reference.
    split = TrackingSplit(16, 7 + preview, 14 + preview, 4, 2, preview)
    critic = torch.arange(16 * (14 + preview), dtype=torch.float32).view(16, -1)
    assert split.student == slice(0, 14)
    assert split.labels == slice(12, 14)
    assert split.tracker == slice(14, 16)
    inputs = split.inputs(critic, split.labels)
    assert inputs.shape == (2, split.width)
    torch.testing.assert_close(inputs, critic[12:14, [0, 1, 2, 3, 4, 10, 11, 12, 13]])
    # Recover the reference plus the correction after the course actuator's scale and offset.
    default = torch.tensor([0.8, -0.2])
    scale = torch.tensor([0.5, 0.25])
    residual = torch.tensor([0.3, 0.6])
    correction = torch.tensor([[1.0, -1.0], [-0.5, 0.25]])
    for rows in (split.labels, split.tracker):
        action = split.actions(critic, rows, [2, 0], correction, residual, default, scale)
        torch.testing.assert_close(action * scale + default, critic[rows, [12, 10]] + correction * residual)


def test_tracking_split_rejects_partial_roles_and_unknown_critic_layouts():
    with pytest.raises(ValueError, match="eight"):
        TrackingSplit(12, 7, 14, 4, 2, 0)
    with pytest.raises(ValueError, match="observations"):
        TrackingSplit(16, 7, 15, 4, 2, 0)


def test_single_box_control_can_give_equal_budgets_to_goal_imitation_and_tracker():
    split = TrackingSplit(12, 7, 14, 4, 2, 0, tracking_worlds=8)
    assert split.student == slice(0, 8)
    assert split.labels == slice(4, 8)
    assert split.tracker == slice(8, 12)
    for count in (0, 7, 12):
        with pytest.raises(ValueError, match="two equal sets"):
            TrackingSplit(12, 7, 14, 4, 2, 0, tracking_worlds=count)


def test_audit_distinguishes_a_uniform_warmup_tied_priorities_and_misassigned_credit():
    priority = np.array([-1, 0, 0])
    verified = np.array([1, 4, 4]) / 9
    shuffled = np.array([4, 4, 1]) / 9
    check_weights("verified", verified, priority)
    check_weights("shuffled", shuffled, priority)
    with pytest.raises(ValueError, match="preceding"):
        check_weights("verified", shuffled, priority)
    with pytest.raises(ValueError, match="preceding"):
        check_weights("verified", verified, None)


def test_support_gap_prefers_higher_tracker_rates_and_preserves_mass_in_shuffled_control():
    from course_support import TrackingSupport

    library = torch.zeros(4, 9)
    library[:, 0] = torch.tensor([1, 3, 4, 6])
    audit = TrackingSupport(library, 7, 4)
    tasks = torch.tensor([6, 4, 2, 1, 3])
    for role, pairs in enumerate(([(8, 2), (2, 1), (2, 1), (0, 0)], [(2, 1), (6, 2), (4, 2), (1, 1)])):
        for task, (attempts, successes) in zip(audit.ids, pairs):
            audit.totals[task + role * 7] = torch.tensor([attempts] * 5 + [successes])
    scores = audit.gap(tasks)
    torch.testing.assert_close(scores, torch.tensor([0.0, 0.0, 0.0, 1.0, -1.0]))
    report = audit.log()
    check_support_gap(report, tasks.tolist(), scores.numpy())
    with pytest.raises(ValueError, match="transfer gap"):
        check_support_gap(report, tasks.tolist(), -scores.numpy())
    assert not audit.gap(tasks).any()
    generator = torch.Generator().manual_seed(223)
    for rule in ("support_gap", "shuffled_gap"):
        weights = practice_weights(rule, scores, None, generator)
        check_weights(rule, weights.numpy(), scores.numpy())


def test_preview_rotates_the_next_leg_and_hides_motion_and_terminal_frames():
    poses = torch.zeros(5, 7)
    poses[2, 5:7] = 0.5**0.5
    poses[4, :3] = torch.tensor([0.0, 1.5, 0.4])
    episode = torch.zeros(4, 16)
    episode[:, 2] = torch.tensor([4, 4, 2, 4])
    episode[:3, 11] = 2
    preview = route_preview(poses, episode, torch.tensor([0, 1, 0, 0]))
    torch.testing.assert_close(preview[0], torch.tensor([1.5, 0, 0.4]))
    assert not preview[1:].any()


def test_virtual_head_matches_backpropagation_through_the_command_filter():
    hidden = torch.tensor([[[2.0], [1.0]], [[1.0], [3.0]], [[-1.0], [-1.0]]])
    fresh = torch.tensor([True, False, False])
    derivative = torch.tensor([[[1.0], [2.0]], [[-1.0], [-2.0]], [[1.0], [1.0]]])
    sources = torch.tensor([8, 5, 8])
    eligible = torch.tensor([5, 8, 9])
    features = filtered_features(hidden, fresh, 0.25)
    updates = head_directions(derivative, features, sources, eligible)
    # Independent parameter for each clip, including a bias. The second row continues a previous command.
    parameters = torch.zeros(10, 2, requires_grad=True)
    raw = parameters[sources, :1] * hidden[:, :, 0] + parameters[sources, 1:]
    first = torch.where(fresh, raw[:, 0], 0.75 + raw[:, 0] * 0.25)
    second = 0.75 * first + 0.25 * raw[:, 1]
    (torch.stack([first, second], dim=1) * derivative.squeeze(-1)).sum().backward()
    torch.testing.assert_close(updates[:, 0], -parameters.grad[eligible])
    normalized = normalize_directions(updates, hidden[:, 0])
    response = normalized[:, 0, :1] * hidden[:, 0, 0] + normalized[:, 0, 1:]
    torch.testing.assert_close(response.square().mean(1).sqrt(), torch.tensor([0.025, 0.025, 0.0]))


def test_action_correction_is_bounded_and_matches_autograd_with_and_without_filter_history():
    raw = torch.zeros(3, STEPS, JOINTS, requires_grad=True)
    gradient = torch.randn_like(raw)
    gradient[2] = 0
    fresh = torch.tensor([True, False, True])
    filtered = filtered_change(raw, fresh, 0.35)
    (exact,) = torch.autograd.grad((filtered * gradient).sum(), raw)
    update = correction(gradient, fresh, 0.35)
    norm = exact.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-12)
    torch.testing.assert_close(update, -COMMAND_RMS * exact / norm)
    assert not update[2].any()


def test_action_feedback_requires_a_usable_window_reliable_motion_and_estimated_improvement():
    # The alternative predicts the command itself. Only its change may be added to
    # the physical trajectory. Absolute predictions have a systematic bias here.
    def model(initial, commands):
        return commands

    states = torch.ones(4, STEPS + 1, 1)
    states[:, 0] = 0
    commands = torch.full((4, STEPS, 1), 0.8)
    commands[1] = -1.0
    target = states[:, 1:] + 0.2
    target[2] = 0.95
    valid = torch.tensor([True, True, True, False])
    delta, accepted, stats = feedback_targets(
        model, states, commands, commands, target, commands - target, valid, torch.ones_like(valid), 1.0
    )
    assert accepted.tolist() == [True, False, False, False]
    torch.testing.assert_close(delta[0], torch.full_like(delta[0], COMMAND_RMS))
    assert not delta[1:].any()
    assert stats[:3].tolist() == [3, 2, 1]
    assert stats[3].item() == pytest.approx(0.2**2 - (0.2 - COMMAND_RMS) ** 2)


def test_reset_crossings_cannot_contribute_to_clip_updates_or_reference_sequences():
    learner = HybridPPO(3, JOINTS, 5, "cpu", (4,), STEPS, kinds=torch.tensor([0, 0, 1, 1, 1]))
    reference = torch.randn(24, BODY)
    ids = torch.tensor([0, 1, 2])
    tasks = torch.tensor([[0, 0, 7, 8], [1, 8, 15, 16], [2, 16, 23, 24], [3, 1, 18, 21]])
    bank = sequence_bank(tasks, ids, reference)
    assert bank.shape == (6, 3 * BODY)
    torch.testing.assert_close(bank[2], reference[[8, 11, 14]].flatten())
    trial = MotionUpdates(learner, reference, ids, 3, 0.5)
    learner.head_inputs.fill_(1.0)
    episode = torch.zeros(5, 16)
    episode[2:, :2] = tasks[:3, [1, 3]].float()
    trial.begin(ids, episode, torch.tensor([0, 0, 0, 0, 2]), torch.randn(5, BODY))
    for t in range(STEPS):
        trial.observe(t, torch.randn(5, BODY), torch.randn(5, JOINTS))
    learner.buffer["done"][1, 3] = 1
    trial.fit(learner)
    assert trial.stats[1:].tolist() == [4, 1, 1]
    proposal = trial.propose(learner.head_inputs[0, :2])
    assert proposal[0].abs().max() > 0 and not proposal[1:].any()


def test_paired_effects_retain_task_losses_and_score_motion_only_on_shared_successes():
    success = torch.tensor([[[True, False, True], [True, True, True]], [[True, False, False], [True, True, True]]])
    error = torch.tensor([[[5, 2, 3], [3, 1, 2]], [[3, 4, 6], [4, 6, 5]]])
    assigned = torch.tensor([[1, 1], [2, 2]])
    results = paired_effects(success, error, assigned)
    assert results.tolist() == [
        [[-1, 0, 0, 0], [0, 1, 1, 0]],
        [[-0.5, 0, 0, 1], [0, 0, 1, 0]],
    ]


def test_harm_overrides_benefit_and_unsupported_exits_remain_neutral():
    effect = torch.zeros(4, 2, 4)
    effect[0, 0] = torch.tensor([4, 0, 4, 0])
    effect[0, 1] = torch.tensor([-4, 0, 4, 0])
    effect[1, 0] = torch.tensor([0, 4, 0, 4])
    effect[2, 0] = torch.tensor([1, 0, 1, 0])
    counts = torch.tensor([[4, 4], [4, 4], [1, 0], [0, 0]])
    score = priorities(effect, counts)
    assert score.tolist() == [-1.0, 0.5, 0.0, 0.0]
    generator = torch.Generator().manual_seed(7)
    fixed = torch.tensor([0.1, 0.1, 0.3, 0.5])
    weights = practice_weights("verified", score, fixed, generator)
    assert weights[1] > weights[2] == weights[3] > weights[0] > 0
    shuffled = practice_weights("shuffled", score, fixed, generator)
    torch.testing.assert_close(weights.sort().values, shuffled.sort().values)
    torch.testing.assert_close(practice_weights("deficit", score, fixed, generator), fixed)
    torch.testing.assert_close(practice_weights("uniform", score, fixed, generator), torch.full((4,), 0.25))


def test_failed_copy_cannot_win_on_a_later_reset_and_continuing_requires_the_first_target():
    tasks = torch.tensor([[0, 0, 7, 8], [1, 8, 15, 16], [2, 16, 23, 24], [3, 24, 26, 27]])
    poses = torch.zeros(27, 7)
    poses[:, 6] = 1
    poses[25:, 0] = torch.tensor([1.0, 2.0])
    learner = HybridPPO(3, JOINTS, 4, "cpu", (4,), STEPS, kinds=torch.tensor([0, 1, 1, 1]))
    updates = MotionUpdates(learner, torch.randn(27, BODY), torch.arange(3), 3, 0.5)
    trials = PairedPractice(
        slice(4, 10), 2, updates, tasks, torch.tensor([0, 0, 0, 1]), poses, torch.tensor([-1, 0, 1]), torch.ones(JOINTS)
    )
    index, task, frame = trials.prepare(torch.tensor([3]), torch.ones(3, JOINTS, 5), torch.zeros(4, 3))
    assert index.eq(3).all() and frame.eq(24).all() and task[:, 2].tolist() == [25, 25, 25, 26, 26, 26]
    pose = poses[task[:, 2]]
    stage = torch.tensor([0, 0, 0, 1, 1, 1])
    stage[trials.treated[1]] = 0
    done = torch.zeros(6, dtype=torch.bool)
    done[trials.treated[0]] = True
    trials.record(pose, stage, done)
    for _ in range(30):
        trials.record(pose, stage, torch.zeros_like(done))
    trials.finish()
    log = trials.log()
    assert log["trials"] == [[0, 0], [1, 1], [0, 0]]
    assert [row[0] for row in log["totals"][1]] == [-1, -1]
