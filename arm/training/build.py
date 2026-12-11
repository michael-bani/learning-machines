import sys, json, base64
import numpy as np
from stable_baselines3 import PPO
from pathlib import Path
QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
from ambiente import BraccioEnv

def pesi(percorso):
    s = PPO.load(percorso, device="cpu").policy.state_dict()
    chiavi = ["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"]
    w = np.concatenate([s[f"{k}.{t}"].numpy().ravel() for k in chiavi for t in ("weight", "bias")])
    return base64.b64encode(w.astype("<f4").tobytes()).decode()

# uso: python build.py touch=rete_tocca.zip push=rete_sposta.zip
env = BraccioEnv()
nomi = [env.model.joint(int(j)).name for j in env.model.actuator_trnid[:, 0]]
reti = {k: pesi(p) for k, p in (a.split("=") for a in sys.argv[1:])}
(QUI.parent / "brain.js").write_text(
    f"export const JOINTS={json.dumps(nomi)};\nexport const BRAINS={json.dumps(reti)};\n")
