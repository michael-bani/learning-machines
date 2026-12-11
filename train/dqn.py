"""DQN with replay memory and target network. Optional double DQN."""
import copy

import numpy as np
import torch
from torch.nn import functional as F


class Replay:
    def __init__(self, size, n_inputs):
        self.s = np.empty((size, n_inputs), np.float32)
        self.s2 = np.empty((size, n_inputs), np.float32)
        self.a = np.empty(size, np.int64)
        self.r = np.empty(size, np.float32)
        self.done = np.empty(size, np.float32)
        self.size, self.len, self.pos = size, 0, 0

    def push(self, s, a, r, s2):
        i = self.pos
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.done[i] = s2 is None
        self.s2[i] = 0 if s2 is None else s2
        self.pos = (i + 1) % self.size
        self.len = min(self.len + 1, self.size)

    def sample(self, n):
        i = np.random.randint(self.len, size=n)
        return [torch.from_numpy(x[i]) for x in (self.s, self.a, self.r, self.s2, self.done)]


class DQN:
    def __init__(self, net, n_inputs, memory, gamma, lr, clip, double=False, sync=250):
        self.net, self.target = net, copy.deepcopy(net)
        self.memory = Replay(memory, n_inputs)
        self.opt = torch.optim.Adam(net.parameters(), lr)
        self.gamma, self.clip, self.double, self.sync = gamma, clip, double, sync
        self.updates = 0

    @torch.inference_mode()
    def act(self, state):
        return int(self.net(torch.from_numpy(state)).argmax())

    def train(self, batch):
        s, a, r, s2, done = self.memory.sample(batch)
        with torch.no_grad():
            q2 = self.target(s2)
            if self.double:
                q2 = q2.gather(1, self.net(s2).argmax(1, keepdim=True)).squeeze(1)
            else:
                q2 = q2.max(1).values
            y = r + self.gamma * q2 * (1 - done)
        q = self.net(s).gather(1, a[:, None]).squeeze(1)
        loss = F.huber_loss(q, y, delta=self.clip)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.updates += 1
        if self.updates % self.sync == 0:
            self.target.load_state_dict(self.net.state_dict())
