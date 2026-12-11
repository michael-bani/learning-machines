"""Braccio con mano comandato un'articolazione alla volta, come in Toribash.

A ogni "turno" (0,1 s) la rete sceglie per OGNI articolazione uno di 4 stati:
0 = rilassa, 1 = blocca, 2 = contrai (angolo +), 3 = estendi (angolo -)
"""
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

XML = str(Path(__file__).resolve().parent.parent / "braccio.xml")
RILASSA, BLOCCA, CONTRAI, ESTENDI = range(4)


class BraccioEnv(gym.Env):
    PASSI_FISICI = 20          # 20 x 5 ms = 0,1 s per turno
    TURNI_MAX = 60             # episodio di 6 secondi

    def __init__(self, compito="tocca"):
        assert compito in ("tocca", "sposta", "solleva")
        self.compito = compito
        self.model = mujoco.MjModel.from_xml_path(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n = m.nu
        joint = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[joint]
        self.vadr = m.jnt_dofadr[joint]
        self.lo, self.hi = m.jnt_range[joint].T.copy()
        # velocita' di movimento (rad/s): dita piu' rapide del braccio
        self.vel = np.array([1.5] * 4 + [2.5] * 2 + [4.0] * (self.n - 6))
        self.presa = m.site("presa").id
        self.meta = m.site("meta").id
        self.cubo_body = m.body("cubo").id
        self.cubo_geom = m.geom("cubo").id
        self.cubo_q = m.jnt_qposadr[m.body_jntadr[self.cubo_body]]
        mano = m.body("mano").id
        self.geom_mano = {g for g in range(m.ngeom) if self._discende(m.geom_bodyid[g], mano)}
        self.action_space = spaces.MultiDiscrete([4] * self.n)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self._osserva_dim(),), np.float32)

    def _discende(self, body, antenato):
        while body:
            if body == antenato:
                return True
            body = self.model.body_parentid[body]
        return False

    def _osserva_dim(self):
        return self.model.nu * 3 + 3 * 5 + 1

    def tocca_cubo(self):
        for c in self.data.contact[: self.data.ncon]:
            a, b = c.geom1, c.geom2
            if (a == self.cubo_geom and b in self.geom_mano) or (b == self.cubo_geom and a in self.geom_mano):
                return True
        return False

    def _osserva(self):
        d = self.data
        mano, cubo, meta = d.site_xpos[self.presa], d.xpos[self.cubo_body], d.site_xpos[self.meta]
        return np.concatenate([
            d.qpos[self.qadr], d.qvel[self.vadr] * 0.1, self.bersaglio - d.qpos[self.qadr],
            mano, cubo, cubo - mano, meta - cubo, d.cvel[self.cubo_body][3:],
            [float(self.tocca_cubo())],
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        r, d = self.np_random, self.data
        d.qpos[self.qadr] = np.clip([0, -0.3, 0, 1.0, 0.3, 0] + [0] * (self.n - 6), self.lo, self.hi)
        d.qpos[self.qadr] += r.uniform(-0.05, 0.05, self.n)
        ang, dist = r.uniform(-0.7, 0.7), r.uniform(0.32, 0.48)
        d.qpos[self.cubo_q:self.cubo_q + 3] = dist * np.cos(ang), dist * np.sin(ang), 0.026
        while True:   # meta lontana almeno 12 cm dal cubo
            a, p = r.uniform(-0.9, 0.9), r.uniform(0.30, 0.48)
            xy = np.array([p * np.cos(a), p * np.sin(a)])
            if np.linalg.norm(xy - d.qpos[self.cubo_q:self.cubo_q + 2]) > 0.12:
                break
        self.model.site_pos[self.meta][:2] = xy
        self.bersaglio = d.qpos[self.qadr].copy()
        mujoco.mj_forward(self.model, d)
        self.turni = 0
        return self._osserva(), {}

    def step(self, azione, dopo_ogni_passo=None):
        azione = np.asarray(azione)
        d = self.data
        blocca = azione == BLOCCA
        self.bersaglio[blocca] = d.qpos[self.qadr][blocca]
        direzione = (azione == CONTRAI).astype(float) - (azione == ESTENDI)
        # a schermo si aggiorna a ogni passo, in allenamento a blocchi di 4 (piu' veloce)
        blocco = 1 if dopo_ogni_passo else 4
        for _ in range(self.PASSI_FISICI // blocco):
            q = d.qpos[self.qadr]
            self.bersaglio += direzione * self.vel * self.model.opt.timestep * blocco
            # il bersaglio non scappa troppo avanti rispetto al joint reale
            self.bersaglio = np.clip(self.bersaglio, np.maximum(self.lo, q - 0.4), np.minimum(self.hi, q + 0.4))
            self.bersaglio = np.where(azione == RILASSA, q, self.bersaglio)
            d.ctrl[:] = self.bersaglio
            mujoco.mj_step(self.model, d, nstep=blocco)
            if dopo_ogni_passo:
                dopo_ogni_passo()
        mujoco.mj_forward(self.model, d)
        self.turni += 1

        mano, cubo, meta = d.site_xpos[self.presa], d.xpos[self.cubo_body], d.site_xpos[self.meta]
        distanza = float(np.linalg.norm(cubo - mano))
        contatto = self.tocca_cubo()
        premio = (1 - np.tanh(5 * distanza)) + 0.5 * contatto
        successo = contatto
        if self.compito == "sposta":
            dm = float(np.linalg.norm(meta[:2] - cubo[:2]))
            premio += 2 * (1 - np.tanh(6 * dm))
            successo = dm < 0.05
        elif self.compito == "solleva":
            alzata = max(0.0, float(cubo[2]) - 0.025)
            premio += 20 * min(alzata, 0.15) * contatto
            successo = alzata > 0.08 and contatto
        perso = bool(np.linalg.norm(cubo[:2]) > 0.8)
        troncato = self.turni >= self.TURNI_MAX
        return self._osserva(), float(premio), perso, troncato, {"is_success": bool(successo)}
