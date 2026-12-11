"""Prendere la palla, girare la mano e tenerla sul palmo.
fase 1: palla gia' sul palmo girato in su (tenerla)
fase 2: palla in pugno col palmo in giu' (girare la mano)
fase 3: palla sul tavolo (fare tutto)
Nelle fasi 2 e 3 alcuni episodi ripartono dalle fasi precedenti."""
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

QUI = Path(__file__).resolve().parent
RILASSA, BLOCCA, CONTRAI, ESTENDI = range(4)
R = 0.028
# prese trovate per tentativi: base, mezzo, punta delle dita, pollice, posizione palla
PRESE = [(1.11, .74, .89, (.59, 1.13, 1.13, .81), .07, -.003),
         (.73, 1.10, .67, (.19, .71, .99, .85), .074, -.005),
         (.69, 1.00, .69, (.39, 1.19, .70, 1.26), .075, .009),
         (.80, .98, .69, (.37, .72, .79, .71), .072, -.003),
         (1.12, .80, .67, (.01, 1.08, 1.01, .13), .066, .002)]
MIX = {1: [1, 0, 0], 2: [.2, .8, 0], 3: [.1, .25, .65]}


class PrendiEnv(gym.Env):
    TURNI_MAX = 100

    def __init__(self, fase=1):
        self.fase = fase
        self.model = m = mujoco.MjModel.from_xml_path(str(QUI.parent / "ball.xml"))
        self.data = mujoco.MjData(m)
        m.site_pos[m.site("meta").id] = 0, 0, -1   # il cerchio non serve
        self.n = m.nu
        j = m.actuator_trnid[:, 0]
        self.qadr, self.vadr = m.jnt_qposadr[j].copy(), m.jnt_dofadr[j].copy()
        self.lo, self.hi = m.jnt_range[j].T.copy()
        self.vel = np.array([0.7] * 4 + [2.5] * 2 + [4.0] * (self.n - 6))
        self.palla = m.body("cubo").id
        self.mano = m.body("mano").id
        self.pq = m.jnt_qposadr[m.body_jntadr[self.palla]]
        self.pv = m.jnt_dofadr[m.body_jntadr[self.palla]]
        # per ogni geom: 1..5 = dito, 6 = palmo, 0 = altro
        self.parte = np.zeros(m.ngeom, int)
        dita = ["indice", "medio", "anulare", "mignolo", "pollice"]
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            while b and b != self.mano:
                if m.body(int(b)).name in dita:
                    self.parte[g] = 1 + dita.index(m.body(int(b)).name)
                b = m.body_parentid[b]
        self.parte[m.geom("palmo").id] = 6
        self.geom_palla = m.geom("cubo").id
        self.action_space = spaces.MultiDiscrete([4] * self.n)
        self.observation_space = spaces.Box(-np.inf, np.inf, (3 * self.n + 28,), np.float32)

    def _contatti(self):
        c = np.zeros(7)
        g = self.data.contact.geom[: self.data.ncon]
        for a, b in g:
            if a == self.geom_palla:
                c[self.parte[b]] = 1
            elif b == self.geom_palla:
                c[self.parte[a]] = 1
        return c[1:]

    def _geometria(self):
        d = self.data
        R_ = d.xmat[self.mano].reshape(3, 3)
        centro = d.xpos[self.mano] + R_ @ (0.055, 0, -(0.012 + R))   # dove sta la palla sul palmo
        return R_, -R_[:, 2], centro, d.xpos[self.palla]

    def _osserva(self):
        d = self.data
        R_, normale, centro, p = self._geometria()
        q = d.qpos[self.qadr]
        return np.concatenate([
            q, d.qvel[self.vadr] * 0.1, self.bersaglio - q,
            centro, p, p - centro, (p - centro) @ R_ * 10, d.qvel[self.pv:self.pv + 3],
            normale, R_[:, 0], self._contatti(), [self.turni / self.TURNI_MAX],
        ]).astype(np.float32)

    def _posa(self, braccio, dita):
        q = np.zeros(self.n)
        q[:6] = braccio
        nomi = [self.model.joint(int(j)).name for j in self.model.actuator_trnid[:, 0]]
        for i, nome in enumerate(nomi[6:], 6):
            q[i] = dita.get(nome.split("_")[1], 0)
        return np.clip(q, self.lo, self.hi)

    def _metti(self, q, palla):
        d = self.data
        d.qpos[self.qadr] = q
        d.qpos[self.pq:self.pq + 7] = (*palla, 1, 0, 0, 0)
        d.qvel[:] = 0
        d.ctrl[:] = q
        mujoco.mj_forward(self.model, d)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r, d, m = self.np_random, self.data, self.model
        mujoco.mj_resetData(m, d)
        self.turni = 0
        self.tenuta = 0
        self.inizio = (options or {}).get("inizio") or 1 + int(r.choice(3, p=MIX[self.fase]))
        giro = r.uniform(-0.7, 0.7)
        lontano = (0, 0, 1.5)
        if self.inizio == 1:      # palmo in su, palla appoggiata
            q = self._posa([giro, -0.25, 0, 0.8, -0.55, np.pi * r.choice([-1, 1])],
                           {"base": 0.5, "mezzo": 0.6, "punta": 0.5, "opposizione": 0.5})
            self._metti(q, lontano)
            _, _, centro, _ = self._geometria()
            self._metti(q, centro + (r.uniform(-.008, .008), r.uniform(-.008, .008), 0.004))
        elif self.inizio == 2:    # palmo in giu', le dita si chiudono sulla palla
            base, mezzo, punta, pollice, x, y = PRESE[r.integers(len(PRESE))]
            q = self._posa([giro, -0.2, 0, 0.8, -0.6, 0], {})
            self._metti(q, lontano)
            R_, _, _, _ = self._geometria()
            p = d.xpos[self.mano] + R_ @ (x, y, -(0.012 + R))
            self._metti(q, p)
            chiusa = self._posa(q[:6], {"base": base, "mezzo": mezzo, "punta": punta})
            chiusa[self.n - 4:] = pollice
            d.ctrl[:] = np.clip(chiusa, self.lo, self.hi)
            for _ in range(80):       # la palla resta ferma mentre le dita si chiudono
                d.qpos[self.pq:self.pq + 3] = p
                d.qvel[self.pv:self.pv + 6] = 0
                mujoco.mj_step(m, d)
            q = d.qpos[self.qadr].copy()
        else:                     # palla sul tavolo
            q = self._posa([0, -0.3, 0, 1.0, 0.3, 0], {})
            q += r.uniform(-0.05, 0.05, self.n)
            a, p = r.uniform(-0.6, 0.6), r.uniform(0.34, 0.46)
            self._metti(np.clip(q, self.lo, self.hi), (p * np.cos(a), p * np.sin(a), R + .001))
            q = d.qpos[self.qadr].copy()
        self.bersaglio = d.ctrl.copy() if self.inizio == 2 else q.copy()
        self.prima = np.full(self.n, BLOCCA)
        mujoco.mj_forward(m, d)
        return self._osserva(), {}

    def step(self, azione, dopo_ogni_passo=None):
        azione = np.asarray(azione)
        d, m = self.data, self.model
        q = d.qpos[self.qadr]
        # "blocca" mantiene il bersaglio dov'e' (e quindi anche la forza della presa)
        passo = (azione == CONTRAI).astype(float) - (azione == ESTENDI)
        passo *= self.vel * m.opt.timestep * 4
        molle = azione == RILASSA
        for _ in range(5):
            q = d.qpos[self.qadr]
            t = np.minimum(np.maximum(self.bersaglio + passo, np.maximum(self.lo, q - 0.4)), np.minimum(self.hi, q + 0.4))
            self.bersaglio = np.where(molle, q, t)
            d.ctrl[:] = self.bersaglio
            mujoco.mj_step(m, d, nstep=4)
        mujoco.mj_forward(m, d)
        self.turni += 1

        _, normale, centro, p = self._geometria()
        dist = float(np.linalg.norm(p - centro))
        c = self._contatti()
        dita = c[:5].sum()
        in_mano = dist < 0.05 and c.any()
        alta = float(p[2]) - R
        su = float(normale[2])                    # 1 = palmo verso l'alto
        premio = (1 - np.tanh(8 * dist)) + 0.1 * dita + 0.3 * c[4] * min(1, c[:4].sum())
        if in_mano:
            premio += 20 * min(max(alta, 0), 0.1)
            if alta > 0.05:
                premio += 1.5 * (su + 1)          # girare la mano
        sopra = float(p[2] - centro[2]) > -0.015
        riuscito = bool(in_mano and alta > 0.08 and su > 0.8 and sopra)
        if riuscito:
            premio += 3
        self.tenuta = self.tenuta + 1 if riuscito else 0
        persa = bool(np.linalg.norm(p[:2]) > 0.8 or (self.inizio < 3 and p[2] < 0.06))
        # "successo" = tenuta ferma sul palmo per almeno 1 secondo di fila
        info = {"is_success": self.tenuta >= 10}
        return self._osserva(), float(premio) * 0.5, persa, self.turni >= self.TURNI_MAX, info
