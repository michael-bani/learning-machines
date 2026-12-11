"""Un controllore scritto a mano che fa tutta la presa usando le stesse 4 azioni della rete.
Serve solo a mostrare alla rete come si fa."""
import numpy as np
from scipy.optimize import least_squares
from prendi import PrendiEnv, PRESE, R, BLOCCA, CONTRAI, ESTENDI

PRESE_TAVOLO = list(PRESE)


class Istruttore:
    def __init__(self, env):
        self.e = env
        self.d2 = None

    def _braccio(self, meta, x, y, partenza):
        """angoli del braccio che portano il punto di presa in 'meta', col palmo in giu' e in piano"""
        e, m = self.e, self.e.model
        import mujoco
        if self.d2 is None:
            self.d2 = mujoco.MjData(m)
        d = self.d2

        def errore(a):
            d.qpos[:] = e.data.qpos
            d.qpos[e.qadr[:6]] = a
            mujoco.mj_kinematics(m, d)
            R_ = d.xmat[e.mano].reshape(3, 3)
            p = d.xpos[e.mano] + R_ @ (x, y, -(0.012 + R))
            return np.r_[(p - meta) * 10, -R_[:, 2] - (0, 0, -1), (a - partenza) * 0.01]

        lo, hi = e.lo[:6].copy(), e.hi[:6].copy()
        lo[5], hi[5] = -0.6, 0.6
        return least_squares(errore, np.clip(partenza, lo, hi), bounds=(lo, hi), max_nfev=60).x

    def inizia(self, rng, presa=None):
        e = self.e
        base, mezzo, punta, pollice, x, y = presa or PRESE_TAVOLO[rng.integers(len(PRESE_TAVOLO))]
        palla = e.data.xpos[e.palla].copy()
        q0 = e.data.qpos[e.qadr][:6]
        guess = np.array([np.arctan2(palla[1], palla[0]), -0.2, 0, 0.9, -0.7, 0])
        sopra = self._braccio(palla + (0, 0, .09), x, y, guess)
        giu = self._braccio(palla + (0, 0, .002), x, y, sopra)
        self.salita, prec = [], giu
        for z in (.055, .085, .115, .145, .175, .2):
            prec = self._braccio(np.array([palla[0], palla[1], z]), x, y, prec)
            self.salita.append(prec)
        alto = prec
        chiusa = e._posa(np.zeros(6), {"base": base, "mezzo": mezzo, "punta": punta})[6:]
        chiusa[-4:] = pollice
        aperta = np.zeros(e.n - 6)
        aperta[-4:] = min(pollice[0], 0.2), -0.2, 0, 0
        self.chiusa, self.aperta, self.sopra, self.giu, self.alto = chiusa, aperta, sopra, giu, alto
        self.giro = -np.pi
        self.fase, self.t = 0, 0
        self.corr = np.zeros(e.n)

    def azione(self):
        e = self.e
        q = e.data.qpos[e.qadr]
        su = self.salita[min(self.t // 3, len(self.salita) - 1)] if self.fase == 3 else self.alto
        braccio, dita = [self.sopra, self.giu, self.giu, su, self.alto][self.fase], \
            (self.aperta if self.fase < 2 else self.chiusa)
        meta = np.r_[braccio, dita]
        if self.fase == 4:
            meta[5] = self.giro
        # contrai / estendi finche' il bersaglio non e' vicino a dove serve, poi blocca
        # correzione per il peso del braccio: se il joint resta indietro, si mira un po' oltre
        self.corr[:6] = np.clip(self.corr[:6] + 0.3 * np.where(np.abs(meta[:6] + self.corr[:6] - e.bersaglio[:6]) < 0.06, meta[:6] - q[:6], 0), -.3, .3)
        scarto = meta + self.corr - e.bersaglio
        passo = e.vel * 0.1
        a = np.where(scarto > passo / 2, CONTRAI, np.where(scarto < -passo / 2, ESTENDI, BLOCCA))
        self.t += 1
        vicino = np.abs(q[:6] - meta[:6]).max() < 0.07
        if (self.fase in (0, 1) and vicino and self.t > 3) or self.t > 40 and self.fase < 2 \
                or (self.fase == 2 and self.t > 7) or (self.fase == 3 and (vicino and self.t > 17 or self.t > 35)):
            self.fase, self.t = self.fase + 1, 0
        return a
