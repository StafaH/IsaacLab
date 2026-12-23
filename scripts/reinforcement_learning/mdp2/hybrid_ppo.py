# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO for worlds of several kinds, whose advantages are normalized per kind."""

import torch
from ppo import PPO


class HybridPPO(PPO):
    """PPO whose environments have a kind each, in ``kinds``, with a discount per environment in ``gamma``.

    The advantages of a kind are normalized over the steps of its environments, so that a kind with rare rewards
    counts as much in the policy loss as one with a reward every step.
    """

    def __init__(self, *args, kinds, num_kinds=2, kind_norm=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.kinds, self.num_kinds, self.kind_norm = kinds, num_kinds, kind_norm

        self.buffer["kind"] = kinds.new_empty(self.steps, self.num_envs)
        self.buffer["discount"] = torch.empty_like(self.buffer["rewards"])
        self.head_inputs = None

    def capture_head_inputs(self):
        """Store the features used to sample each training action, before observation statistics change."""
        self.encoder = self.agent.actor[:-1]
        self.head_inputs = self.buffer["obs"].new_empty(self.steps, self.num_envs, self.agent.actor[-1].in_features)

    def _rollout_mean(self, normalized):
        if self.head_inputs is None:
            return super()._rollout_mean(normalized)
        hidden = self.encoder(normalized)
        self.head_inputs[self.t].copy_(hidden)
        return self.agent.actor[-1](hidden)

    def record(self, reward, terminated, truncated):
        """Keep the objective in force when acting, before a reset can change the world's role."""
        self.buffer["kind"][self.t] = self.kinds
        self.buffer["discount"][self.t] = self.gamma
        super().record(reward, terminated, truncated)

    def update(self, obs, critic_obs=None, *, transfer=None):
        agent, buffer, flat, steps = self.agent, self.buffer, self.flat, self.steps
        with torch.no_grad():
            buffer["values"][steps] = self._value(agent.obs(obs), critic_obs)
            advantages = torch.zeros_like(buffer["rewards"])
            last = torch.zeros_like(buffer["rewards"][0])
            for t in reversed(range(steps)):
                running = 1.0 - buffer["done"][t]
                discount = buffer["discount"][t]
                delta = buffer["rewards"][t] + discount * buffer["values"][t + 1] * running - buffer["values"][t]
                last = delta + discount * self.lam * running * last
                advantages[t] = last
            returns = (advantages + buffer["values"][:steps]).reshape(self.batch)
            agent.returns.update(returns)
            flat["returns"].copy_((returns - agent.returns.mean) / agent.returns.var.sqrt())

            if self.kind_norm:
                kinds = buffer["kind"].flatten()
                values = advantages.flatten()
                group = torch.nn.functional.one_hot(kinds, self.num_kinds).float()
                count = group.sum(0).clamp(min=1.0)
                centered = values - ((values @ group) / count)[kinds]
                deviation = ((centered.square() @ group) / count).sqrt()
                advantages = centered / (deviation[kinds] + 1.0e-8)
            else:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
            flat["advantages"].copy_(advantages.reshape(self.batch))
            self.old_std.copy_(agent.log_std.exp())
            if transfer is not None:
                transfer.observe(self)
            self.perms.copy_(torch.rand(self.epochs, self.batch, device=obs.device).argsort(dim=-1))
        self.t = 0

        self.calls += 1
        if self.graph is not None:
            self.graph.replay()
        elif self.calls < 3:
            self._update()
        else:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._update()
