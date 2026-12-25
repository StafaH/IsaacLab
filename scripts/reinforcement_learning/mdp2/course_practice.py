# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test a motion's proposed policy update in paired training worlds before allocating more tracking resets.

The predictor and the proposed last-layer updates use only the current run. Temporary
updates act only in physical trials. Optional action feedback uses tracking windows
in the training batch. At deployment the actor needs only the additional route command.
"""

import torch
from course_transfer import shuffle_allocation, tournament
from probe_motion_dynamics import BODY, JOINTS, STEPS, Predictor
from torch.nn import functional as F

COPIES = 6  # Two exits, each with one intervention and two controls.
BLOCK = 25  # 250 control steps, including a common reset at the end.
COMMAND_RMS = 0.025  # radians
GAP_RULES = ("support_gap", "shuffled_gap")


class TrackingSplit:
    """Divide the tracking worlds between two on-policy learners in one simulation.

    The course actor drives its own tracking rows and gets simultaneous, detached
    action labels there. Only the residual tracker sees the next reference frame.
    Training the same tracker in the reference and disabled controls keeps the
    environment and optimization budgets matched.
    """

    def __init__(
        self, worlds, policy_width, critic_width, reference_width, actions, preview_width, tracking_worlds=None
    ):
        if tracking_worlds is None and (worlds % 8 or worlds < 8):
            raise ValueError("Splitting the tracking quarter requires a multiple of eight worlds")
        tracking_worlds = worlds // 4 if tracking_worlds is None else tracking_worlds
        if not 0 < tracking_worlds < worlds or tracking_worlds % 2:
            raise ValueError("Expected two equal sets of tracking worlds and at least one goal world")
        if critic_width != policy_width + 3 + reference_width:
            raise ValueError("Expected full observations followed by episode, reference and optional preview")
        half = tracking_worlds // 2
        self.student = slice(0, worlds - half)
        self.labels = slice(worlds - 2 * half, worlds - half)
        self.tracker = slice(worlds - half, worlds)
        full = policy_width - preview_width
        self.sensors = slice(0, full - actions)
        self.reference = slice(full + 3, full + 3 + reference_width)
        self.width = full - actions + reference_width

    def inputs(self, critic, rows):
        """Remove previous actions, episode metadata and preview before appending the reference."""
        return torch.cat((critic[rows, self.sensors], critic[rows, self.reference]), dim=1)

    def actions(self, critic, rows, moved, correction, residual, default, scale):
        """Convert residuals into the course actuator's coordinates before the shared low-pass filter."""
        joints = critic[rows, self.reference][:, moved]
        return (joints + residual * correction - default) / scale


def route_preview(poses, episode, stage):
    """Return the displacement after the current target in its heading frame, zero on the final leg."""
    stride = episode[:, 11].long()
    goal = episode[:, 2].long()
    current = torch.minimum(episode[:, 0].long() + stride * (stage.long() + 1), goal)
    after = torch.minimum(current + stride, goal)
    target = poses[current]
    delta = poses[after, :3] - target[:, :3]
    x, y, z, w = target[:, 3:7].unbind(1)
    heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    c, s = heading.cos(), heading.sin()
    dx, dy, dz = delta.unbind(1)
    return torch.stack((c * dx + s * dy, c * dy - s * dx, dz), dim=1)


def filtered_change(features, fresh, ema):
    """Effect on commands of a change to raw outputs, holding earlier control history fixed."""
    history = [features[:, 0] * torch.where(fresh[:, None], 1.0, ema)]
    for current in features[:, 1:].unbind(1):
        history.append(torch.lerp(history[-1], current, ema))
    return torch.stack(history, dim=1)


def filtered_features(features, fresh, ema):
    """Jacobian of filtered commands with respect to an affine update, including the bias."""
    return filtered_change(F.pad(features, (0, 1), value=1.0), fresh, ema)


def correction(gradient, fresh, ema):
    """Backpropagate a command gradient through the low-pass filter and bound the raw position change."""
    carry = torch.zeros_like(gradient[:, 0])
    reverse = []
    for current in reversed(gradient.unbind(1)):
        carry = current + (1 - ema) * carry
        reverse.append(carry * ema)
    reverse[-1] = torch.where(fresh[:, None], carry, reverse[-1])
    direction = torch.stack(reverse[::-1], dim=1)
    rms = direction.square().mean((1, 2), keepdim=True).sqrt()
    return -COMMAND_RMS * direction / rms.clamp_min(1e-12)


@torch.no_grad()
def feedback_targets(model, states, commands, prediction, reference, gradient, valid, fresh, ema):
    """Gate a local action correction using the physical trajectory before training the predictor on it.

    Require predictive value over repeating the initial state. Estimate only the effect of
    changing the controls with the model. Anchor the baseline motion to simulator observations.
    This is a local prediction, not a measured outcome of executing the alternative actions.
    """
    step = correction(gradient, fresh, ema)
    alternative = model(states[:, 0], commands + filtered_change(step, fresh, ema))
    observed = states[:, 1:]
    persistence = (observed - states[:, :1]).square().mean((1, 2))
    error = (observed - prediction).square().mean((1, 2))
    reliable = valid & (error < persistence)
    residual = observed - reference
    change = alternative - prediction
    reduction = (residual.square() - (residual + change).square()).mean((1, 2))
    accepted = reliable & (reduction > 0) & torch.isfinite(reduction)
    stats = torch.stack((valid.sum(), reliable.sum(), accepted.sum(), torch.where(accepted, reduction, 0.0).sum()))
    return torch.where(accepted[:, None, None], step, 0.0), accepted, stats


def head_directions(derivative, features, sources, eligible):
    """Sum the descent directions for each clip over its valid tracking windows."""
    mask = sources[None] == eligible[:, None]
    gradients = derivative[None] * mask[:, :, None, None]
    return -(gradients.flatten(1, 2).mT @ features.flatten(0, 1))


def normalize_directions(directions, features, magnitude=COMMAND_RMS):
    """Give each virtual update the same RMS command budget in radians over sampled course states."""
    design = F.pad(features, (0, 1), value=1.0)
    response = design @ directions.mT
    rms = response.square().mean((1, 2), keepdim=True).sqrt()
    return directions * (magnitude / rms.clamp_min(1.0e-8))


class MotionUpdates:
    """Differentiate through short, open-loop, on-policy dynamics.

    Fit from all training roles. Only tracking windows supply gradients. Use
    features recorded before acting and hold pre-window filter history fixed.
    """

    def __init__(self, learner, reference, eligible, count, ema, feedback_scale=None):
        self.feedback_scale = feedback_scale
        self.feedback_stats = reference.new_zeros(4)
        self.reference = reference
        self.eligible = eligible
        self.count = count
        self.ema = ema
        learner.capture_head_inputs()
        self.model = None
        self.direction = reference.new_zeros(len(eligible), JOINTS, learner.head_inputs.shape[2] + 1)
        self.stats = reference.new_zeros(4)
        self.states = reference.new_empty(learner.num_envs, STEPS + 1, BODY)
        self.control = reference.new_empty(learner.num_envs, STEPS, JOINTS)

    def begin(self, task, episode, length, state):
        """The last count rows of the training block have a fixed tracking role."""
        self.source = task[-self.count :].clone()
        first = episode[-self.count :, 0].long() + length[-self.count :].long()
        self.fresh = length[-self.count :] == 0
        self.index = first[:, None] + torch.arange(1, STEPS + 1, device=first.device)
        self.inside = self.index[:, -1] < episode[-self.count :, 1]
        self.states[:, 0].copy_(state)

    def observe(self, step, state, command):
        self.states[:, step + 1].copy_(state)
        self.control[:, step].copy_(command)

    def fit(self, learner):
        """Use predictions made before fitting this batch. Never differentiate through a reset."""
        if self.feedback_scale is not None:
            # These buffers also cover course rows and steps outside the prediction horizon.
            learner.buffer["targets"].zero_()
            learner.buffer["target_weights"].zero_()
        valid = ~learner.buffer["done"][:STEPS].bool().any(0)
        valid &= torch.isfinite(self.states).all((1, 2)) & torch.isfinite(self.control).all((1, 2))
        if self.model is None:
            if int(valid.sum()) < 2:
                return
            # Initializing the predictor must not change the policy exploration stream.
            devices = [self.states.device] if self.states.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                self.model = Predictor(self.states[valid])
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)

        tracked = slice(-self.count, None)
        use = valid[tracked] & self.inside
        command = self.control.masked_fill(~valid[:, None, None], 0.0).requires_grad_(True)
        states = self.states.masked_fill(~valid[:, None, None], 0.0)
        predicted = self.model(states[:, 0], command)
        reference = self.reference[self.index.masked_fill(~use[:, None], 0)]
        error = (predicted[tracked] - reference).square().mean((1, 2))
        (grad,) = torch.autograd.grad((error * use).sum(), command, retain_graph=True)
        hidden = learner.head_inputs[:STEPS, tracked].transpose(0, 1)
        features = filtered_features(hidden, self.fresh, self.ema)
        self.direction.add_(head_directions(grad[tracked], features, self.source, self.eligible))
        if self.feedback_scale is not None:
            step, accepted, stats = feedback_targets(
                self.model,
                states[tracked],
                command[tracked],
                predicted[tracked],
                reference,
                grad[tracked],
                use,
                self.fresh,
                self.ema,
            )
            self.feedback_stats += stats
            # A correction to a Gaussian policy shifts its mean. Never imitate its sampled exploration noise.
            means = learner.buffer["means"][:STEPS, tracked]
            learner.buffer["targets"][:STEPS, tracked].copy_(means + step.transpose(0, 1) / self.feedback_scale)
            learner.buffer["target_weights"][:STEPS, tracked].copy_(accepted[None])

        loss = ((predicted - states[:, 1:]) / self.model.scale).square().mean((1, 2))
        objective = (loss * valid).sum() / valid.sum().clamp_min(1)
        self.optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.stats.add_(torch.stack((objective.detach(), valid.sum(), use.sum(), objective.new_ones(()))))

    def propose(self, course_features):
        """Freeze a block's proposals until the paired rollouts finish."""
        proposal = normalize_directions(self.direction, course_features)
        self.direction.zero_()
        return proposal


def paired_effects(success, error, changed):
    """Compare the assigned update with both controls for each exit, retaining failures.

    Use movement comparisons only when all three succeeded. Lower movement error is better.
    """
    treated = changed.long().unsqueeze(-1)
    successes = success.float()
    outcome = successes.gather(-1, treated)
    difference = (outcome * 3 - successes.sum(-1, keepdim=True)).squeeze(-1) / 2
    movement = (error - error.gather(-1, treated)).sign().sum(-1) / 2
    unanimous = success.all(-1)
    disagreement = (successes.sum(-1) - outcome.squeeze(-1)) == 1
    return torch.stack((difference, movement * unanimous, unanimous.float(), disagreement.float()), dim=-1)


def priorities(effects, counts):
    """Use separate stop and continue estimates. One estimated standard error is a sampling heuristic.

    The four entries are sums and sums of squares of the success and motion comparisons.
    Evidence of task harm vetoes a preference for the same clip on the other exit.
    """
    n = counts[..., None].clamp_min(1)
    mean = effects[..., :2] / n
    variance = (effects[..., 2:] / n - mean.square()).clamp_min(0)
    uncertainty = (variance / (n - 1).clamp_min(1)).sqrt()
    supported = counts >= 2
    gain, motion = (mean > uncertainty).unbind(-1)
    harm = (mean[..., 0] < -uncertainty[..., 0]) & supported
    useful = supported & (gain | (motion & (mean[..., 0] >= 0)))
    return torch.where(harm.any(-1), -1.0, useful.float().mean(-1))


def practice_weights(rule, scores, failure, generator):
    """Keep the same probe overhead in all arms. Only the clip sampling distribution changes."""
    eligible = torch.ones_like(scores, dtype=torch.bool)[None]
    if rule == "deficit":
        return failure
    if rule == "uniform":
        return torch.full_like(scores, 1 / len(scores))
    weights = tournament(scores[None], eligible)
    if rule in ("shuffled", "shuffled_gap"):
        weights = shuffle_allocation(weights, eligible, generator)
    return weights[0]


def candidate_trials(routes, tasks, stride, poses, families, groups, rng):
    """Draw an adjacent pair of legs on the active training frontier and a compatible reference."""
    device = tasks.device
    choice = torch.randint(len(routes), (groups,), device=device, generator=rng)
    route = routes[choice]
    task = tasks[route]
    gap = stride[route]
    legs = (task[:, 2] - task[:, 1]) // gap
    start = task[:, 1] + gap * (torch.rand(groups, device=device, generator=rng) * (legs - 1)).long()
    first = start + gap
    step = poses[first, 2] - poses[start, 2]
    kind = (step > 0.06).long() - (step < -0.06).long()
    compatible = kind[:, None] == families[None]
    draw = torch.rand(compatible.shape, device=device, generator=rng)
    selected = draw.masked_fill(~compatible, -1).argmax(1)
    return route, start, first, selected


def sequence_bank(tasks, eligible, reference):
    """Three frames of one reference trajectory, spanning 200 ms and confined to training clips."""
    ranges = [torch.arange(begin, end - STEPS, device=tasks.device) for _, begin, _, end in tasks[eligible].tolist()]
    indices = torch.cat(ranges).unique()
    if not len(indices):
        raise ValueError("No complete motion sequences for paired trials")
    return reference[indices[:, None] + torch.arange(0, STEPS + 1, 3, device=tasks.device)].flatten(1)


class PairedPractice:
    """Test a clip update on both stopping and continuing from a common waypoint state.

    The last rows in the simulator are reserved for these trials. Each block begins
    with a synchronized time limit across these rows. A failed branch stays failed
    through the end of its block, irrespective of later automatic resets.
    """

    def __init__(self, rows, seed, updates, tasks, stride, poses, families, scale):
        self.rows = rows
        self.groups = (rows.stop - rows.start) // COPIES
        self.device = tasks.device
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 17001)
        self.shuffle = torch.Generator(device=self.device).manual_seed(seed + 17002)
        self.updates = updates
        self.tasks = tasks
        self.stride = stride
        self.poses = poses
        self.families = families
        self.scale = scale
        self.ids = torch.arange(rows.start, rows.stop, device=self.device)
        self.copies = torch.arange(len(self.ids), device=self.device) % COPIES
        bank = sequence_bank(tasks, updates.eligible, updates.reference)
        self.bank = bank.T.contiguous()
        self.bias = bank.square().sum(1)
        self.running = False
        self.support = None
        self.support_gap = None
        self.effects = bank.new_zeros(len(families), 2, 4)
        self.counts = bank.new_zeros(len(families), 2)
        self.summary = bank.new_zeros(len(families), 2, 6)
        self.batches = 0
        self.scores = bank.new_zeros(len(families))
        if set(families.tolist()) != {-1, 0, 1}:
            raise ValueError("Paired trials require walks, climbs and descents")

    @torch.no_grad()
    def prepare(self, routes, proposal, tile_origin):
        """Prepare the next reset after scoring the previous block. Do not touch policy parameters."""
        route, start, first, self.clip = candidate_trials(
            routes, self.tasks, self.stride, self.poses, self.families, self.groups, self.generator
        )
        self.changed = torch.randint(3, (self.groups, 2), device=self.device, generator=self.generator)
        selected = self.changed + 3 * torch.arange(2, device=self.device)
        self.treated = (COPIES * torch.arange(self.groups, device=self.device)[:, None] + selected).flatten()
        self.delta = proposal[self.clip].repeat_interleave(2, dim=0)
        self.available = self.delta.flatten(1).norm(dim=1).view(-1, 2) > 0
        index = route.repeat_interleave(COPIES)
        task = self.tasks[index].clone()
        first = first.repeat_interleave(COPIES)
        task[:, 2] = first + self.stride[index] * (self.copies >= 3)
        origin = tile_origin[task[:, 0]]
        if self.support is not None:
            self.support.prepare(first, task[:, 2], origin)
        self.landing = self.poses[first, :3] + origin
        self.goal = self.poses[task[:, 2], :3] + origin
        self.live = torch.ones_like(self.ids, dtype=torch.bool)
        self.active = self.live.clone()
        self.held = torch.zeros_like(self.ids)
        self.error = self.goal.new_zeros(len(self.ids))
        self.history = []
        return index, task, start.repeat_interleave(COPIES)

    @torch.no_grad()
    def start(self, robot, policy, done):
        """Share one reset's joint noise between copies before the first action and observation."""
        if not done[self.rows].all():
            raise RuntimeError("Incomplete paired reset")
        source = self.ids - self.copies
        data = robot.data
        position = data.joint_pos.torch[source]
        velocity = data.joint_vel.torch[source]
        robot.write_joint_state_to_sim_index(position=position, velocity=velocity, env_ids=self.ids)
        for value in (data.joint_pos, data.joint_vel, data.root_link_pose_w, data.root_com_vel_w):
            if not torch.allclose(value.torch[self.rows], value.torch[source], atol=1.0e-5, rtol=0):
                raise RuntimeError("Paired reset left different physical states")
        # The full actor receives no episode metadata. Attach the varying preview after synchronization.
        policy[self.rows] = policy[source]
        self.running = True

    @torch.no_grad()
    def intervene(self, learner, observations, actions):
        """Apply only the selected virtual head update, stopping at entry to the landing region."""
        slots = self.rows.start + self.treated
        features = learner.encoder(learner.agent.obs(observations[slots]))
        change = torch.bmm(self.delta, F.pad(features, (0, 1), value=1.0).unsqueeze(-1)).squeeze(-1)
        actions[slots] += self.active[self.treated, None] * change / self.scale

    @torch.no_grad()
    def record(self, pose, stage, done, body=None):
        """Require a final one-second hold. Compare motion over simultaneous approach frames only."""
        self.live &= ~done
        first = pose[:, :3] - self.landing
        passed = (first[:, :2].norm(dim=1) < 0.4) & (first[:, 2].abs() < 0.3)
        self.active &= self.live & ~passed & (stage == 0)
        offset = pose[:, :3] - self.goal
        near = (offset[:, :2].norm(dim=1) < 0.30) & (offset[:, 2].abs() < 0.15)
        upright = pose[:, 3:5].square().sum(1) < 0.05
        final = (self.copies < 3) | (stage >= 1)
        self.held = (self.held + 1) * (self.live & final & near & upright)
        if body is not None:
            self.history.append(body)
            if len(self.history) == 3:
                values = torch.cat(self.history, dim=1)
                self.history = [body]
                distance = torch.addmm(self.bias, values, self.bank, alpha=-2).amin(1)
                common = self.active.view(-1, 3).all(1).repeat_interleave(3)
                self.error += torch.where(common, (values.square().sum(1) + distance).clamp_min(0), 0.0)

    def finish(self):
        """Store assigned outcomes in their source clip, even after failure and reset."""
        success = (self.held >= 30).view(-1, 2, 3)
        if self.support is not None:
            success = self.support.score(success)
        result = paired_effects(success, self.error.view(-1, 2, 3), self.changed)
        difference = result[..., :2] * self.available[..., None]
        self.effects.index_add_(0, self.clip, torch.cat((difference, difference.square()), dim=-1))
        self.counts.index_add_(0, self.clip, self.available.float())
        updated = success.gather(-1, self.changed[..., None]).float()
        original = (success.float().sum(-1, keepdim=True) - updated) / 2
        report = torch.cat((result, original, updated), dim=-1)
        self.summary.index_add_(0, self.clip, report * self.available[..., None])
        self.batches += 1

    def log(self):
        """Report raw totals before the scheduler consumes them, in tracking-task order and then by exit."""
        trials = priorities(self.effects, self.counts).tolist()
        return {
            "tasks": self.updates.eligible.tolist(),
            "support": self.support.log() if self.support is not None else None,
            "blocks": self.batches,
            "trials": self.counts.tolist(),
            "totals": self.summary.tolist(),
            "fields": ["success_effect", "motion_rank", "all_succeed", "disagree", "nominal", "updated"],
            "priority": self.support_gap.tolist() if self.support_gap is not None else trials,
            "trial_priority": trials,
            "model": self.updates.stats.tolist(),
            "model_fields": ["loss_sum", "fit_windows", "tracking_windows", "updates"],
            "feedback": self.updates.feedback_stats.tolist(),
            "feedback_fields": ["windows", "beats_persistence", "accepted", "predicted_reduction_sum"],
        }

    def allocate(self, weights, rule):
        """Change tracking reset shares only. An unsupported comparison receives neutral priority."""
        eligible = self.updates.eligible
        if rule in GAP_RULES and self.support_gap is None:
            raise ValueError("Missing support rates from the two tracking cohorts")
        self.scores = self.support_gap if rule in GAP_RULES else priorities(self.effects, self.counts)
        self.support_gap = None
        weights[eligible] = practice_weights(rule, self.scores, weights[eligible], self.shuffle)
        self.effects.zero_()
        self.counts.zero_()
        self.summary.zero_()
        self.updates.stats.zero_()
        self.updates.feedback_stats.zero_()
        if self.support is not None:
            self.support.totals.zero_()
        self.batches = 0
