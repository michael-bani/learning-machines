"""Arm with a five-finger hand, controlled one joint at a time.

Every turn (0.1 s) the network picks one of four states for each joint.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

XML = str(Path(__file__).resolve().parent.parent / "braccio.xml")
RELAX, HOLD, CONTRACT, EXTEND = range(4)
TASKS = ("touch", "push", "lift")


class ArmEnv(gym.Env):
    PHYSICS_STEPS = 20  # 20 x 5 ms = 0.1 s per turn
    MAX_TURNS = 60

    def __init__(self, task="touch"):
        assert task in TASKS
        self.task = task
        self.model = mujoco.MjModel.from_xml_path(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n = m.nu
        joint = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[joint]
        self.vadr = m.jnt_dofadr[joint]
        self.lo, self.hi = m.jnt_range[joint].T.copy()
        self.speed = np.array([1.5] * 4 + [2.5] * 2 + [4.0] * (self.n - 6))  # rad/s
        self.grip = m.site("presa").id
        self.goal = m.site("meta").id
        self.cube_body = m.body("cubo").id
        self.cube_geom = m.geom("cubo").id
        self.cube_q = m.jnt_qposadr[m.body_jntadr[self.cube_body]]
        hand = m.body("mano").id
        self.hand_geoms = {g for g in range(m.ngeom) if self._descends(m.geom_bodyid[g], hand)}
        self.action_space = spaces.MultiDiscrete([4] * self.n)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.n * 3 + 16,), np.float32)

    def _descends(self, body, ancestor):
        while body:
            if body == ancestor:
                return True
            body = self.model.body_parentid[body]
        return False

    def touching(self):
        for c in self.data.contact[: self.data.ncon]:
            a, b = c.geom1, c.geom2
            if (a == self.cube_geom and b in self.hand_geoms) or (
                    b == self.cube_geom and a in self.hand_geoms):
                return True
        return False

    def _observe(self):
        d = self.data
        grip, cube, goal = d.site_xpos[self.grip], d.xpos[self.cube_body], d.site_xpos[self.goal]
        return np.concatenate([
            d.qpos[self.qadr], d.qvel[self.vadr] * 0.1, self.target - d.qpos[self.qadr],
            grip, cube, cube - grip, goal - cube, d.cvel[self.cube_body][3:],
            [float(self.touching())],
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        rng, d = self.np_random, self.data
        d.qpos[self.qadr] = np.clip([0, -0.3, 0, 1.0, 0.3, 0] + [0] * (self.n - 6), self.lo, self.hi)
        d.qpos[self.qadr] += rng.uniform(-0.05, 0.05, self.n)
        angle, dist = rng.uniform(-0.7, 0.7), rng.uniform(0.32, 0.48)
        d.qpos[self.cube_q:self.cube_q + 3] = dist * np.cos(angle), dist * np.sin(angle), 0.026
        while True:  # goal at least 12 cm from the cube
            angle, dist = rng.uniform(-0.9, 0.9), rng.uniform(0.30, 0.48)
            xy = np.array([dist * np.cos(angle), dist * np.sin(angle)])
            if np.linalg.norm(xy - d.qpos[self.cube_q:self.cube_q + 2]) > 0.12:
                break
        self.model.site_pos[self.goal][:2] = xy
        self.target = d.qpos[self.qadr].copy()
        mujoco.mj_forward(self.model, d)
        self.turns = 0
        return self._observe(), {}

    def step(self, action, on_physics_step=None):
        action = np.asarray(action)
        d = self.data
        hold = action == HOLD
        self.target[hold] = d.qpos[self.qadr][hold]
        direction = (action == CONTRACT).astype(float) - (action == EXTEND)
        # one step at a time when rendering, blocks of 4 when training
        block = 1 if on_physics_step else 4
        for _ in range(self.PHYSICS_STEPS // block):
            q = d.qpos[self.qadr]
            self.target += direction * self.speed * self.model.opt.timestep * block
            # keep the target close to the real joint
            self.target = np.clip(self.target, np.maximum(self.lo, q - 0.4), np.minimum(self.hi, q + 0.4))
            self.target = np.where(action == RELAX, q, self.target)
            d.ctrl[:] = self.target
            mujoco.mj_step(self.model, d, nstep=block)
            if on_physics_step:
                on_physics_step()
        mujoco.mj_forward(self.model, d)
        self.turns += 1

        grip, cube, goal = d.site_xpos[self.grip], d.xpos[self.cube_body], d.site_xpos[self.goal]
        distance = float(np.linalg.norm(cube - grip))
        contact = self.touching()
        reward = (1 - np.tanh(5 * distance)) + 0.5 * contact
        success = contact
        if self.task == "push":
            to_goal = float(np.linalg.norm(goal[:2] - cube[:2]))
            reward += 2 * (1 - np.tanh(6 * to_goal))
            success = to_goal < 0.05
        elif self.task == "lift":
            height = max(0.0, float(cube[2]) - 0.025)
            reward += 20 * min(height, 0.15) * contact
            success = height > 0.08 and contact
        lost = bool(np.linalg.norm(cube[:2]) > 0.8)
        truncated = self.turns >= self.MAX_TURNS
        return self._observe(), float(reward), lost, truncated, {"is_success": bool(success)}
