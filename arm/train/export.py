"""Write ../brain.js from saved networks: python export.py touch=touch.zip push=push.zip pick=pick.zip"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from env import ArmEnv

LAYERS = ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")


def weights(path):
    state = PPO.load(path, device="cpu").policy.state_dict()
    flat = np.concatenate([state[f"{layer}.{t}"].numpy().ravel()
                           for layer in LAYERS for t in ("weight", "bias")])
    return base64.b64encode(flat.astype("<f4").tobytes()).decode()


def main():
    model = ArmEnv().model
    joints = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    brains = {name: weights(path) for name, path in (a.split("=") for a in sys.argv[1:])}
    out = Path(__file__).resolve().parent.parent / "brain.js"
    out.write_text(f"export const JOINTS={json.dumps(joints)};\n"
                   f"export const BRAINS={json.dumps(brains)};\n")


if __name__ == "__main__":
    main()
