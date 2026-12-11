"""PPO with a clipped objective, discrete actions, GAE."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from nets import mlp


class PPO:
    def __init__(self, n_inputs, n_actions, hidden=64, gamma=0.99, lam=0.95, clip=0.2,
                 entropy=0.01, batch=64, epochs=6, lr=1e-3, anneal=1.5e6):
        g = 3**0.5
        self.actor = mlp((n_inputs, hidden, hidden, n_actions), nn.Tanh, (g, g, g * 0.01))
        self.critic = mlp((n_inputs, hidden, hidden, 1), nn.Tanh)
        self.opts = [torch.optim.Adam(m.parameters(), lr, eps=1e-5)
                     for m in (self.actor, self.critic)]
        self.gamma, self.lam, self.clip, self.entropy = gamma, lam, clip, entropy
        self.batch, self.epochs, self.lr, self.anneal = batch, epochs, lr, anneal
        self.steps = 0

    @torch.inference_mode()
    def sample(self, state):
        s = torch.from_numpy(state)
        dist = Categorical(logits=self.actor(s))
        action = dist.sample()
        return int(action), float(dist.log_prob(action)), float(self.critic(s))

    @torch.inference_mode()
    def value(self, state):
        return float(self.critic(torch.from_numpy(state)))

    @torch.inference_mode()
    def best(self, state):
        return int(self.actor(torch.from_numpy(state)).argmax())

    def update(self, states, actions, log_probs, values, rewards, next_values, ends):
        adv, running = np.empty(len(rewards), np.float32), 0.0
        for i in reversed(range(len(rewards))):
            if ends[i]:
                running = 0.0
            delta = rewards[i] + self.gamma * next_values[i] - values[i]
            running = delta + self.gamma * self.lam * running
            adv[i] = running
        returns = torch.from_numpy(adv + np.array(values, np.float32))
        adv = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8))
        states = torch.from_numpy(np.stack(states))
        actions = torch.tensor(actions)
        old = torch.tensor(log_probs)

        self.steps += len(rewards)
        for opt in self.opts:
            opt.param_groups[0]["lr"] = self.lr * max(0.1, 1 - self.steps / self.anneal)

        for _ in range(self.epochs):
            for idx in torch.randperm(len(rewards)).split(self.batch):
                dist = Categorical(logits=self.actor(states[idx]))
                ratio = (dist.log_prob(actions[idx]) - old[idx]).exp()
                clipped = ratio.clamp(1 - self.clip, 1 + self.clip)
                actor_loss = -torch.min(ratio * adv[idx], clipped * adv[idx]).mean()
                actor_loss -= self.entropy * dist.entropy().mean()
                v = self.critic(states[idx]).squeeze(1)
                critic_loss = 0.5 * (v - returns[idx]).pow(2).mean()
                for opt in self.opts:
                    opt.zero_grad(set_to_none=True)
                (actor_loss + critic_loss).backward()
                for opt in self.opts:
                    opt.step()
