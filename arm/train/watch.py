"""Show a saved network in the MuJoCo viewer (use mjpython on macOS)."""
import argparse
import time

import mujoco.viewer
from stable_baselines3 import PPO

from env import TASKS, ArmEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help=".zip file")
    p.add_argument("--task", default="touch", choices=TASKS)
    args = p.parse_args()

    env, model = ArmEnv(args.task), PPO.load(args.model, device="cpu")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        def render():
            viewer.sync()
            time.sleep(env.model.opt.timestep)

        obs, _ = env.reset()
        while viewer.is_running():
            action, _ = model.predict(obs, deterministic=False)
            obs, _, lost, truncated, _ = env.step(action, render)
            if lost or truncated:
                obs, _ = env.reset()


if __name__ == "__main__":
    main()
