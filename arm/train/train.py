"""Robot arm, PPO (stable-baselines3). 82 inputs, 2x128 tanh, 22 joints x 4 states."""
import argparse

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from env import TASKS, ArmEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="touch", choices=TASKS)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--resume", metavar="ZIP", help="continue from a saved network")
    p.add_argument("--envs", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(1)

    env = make_vec_env(ArmEnv, n_envs=args.envs, env_kwargs={"task": args.task},
                       vec_env_cls=SubprocVecEnv, monitor_kwargs={"info_keywords": ("is_success",)})
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, n_steps=4096 // args.envs, batch_size=256, gamma=0.95,
                    ent_coef=0.01, learning_rate=7e-4, device="cpu", verbose=1,
                    policy_kwargs={"net_arch": [128, 128]})
    checkpoint = CheckpointCallback(100_000 // args.envs, "checkpoints", args.task)
    model.learn(args.steps, callback=checkpoint)
    model.save(f"{args.task}.zip")


if __name__ == "__main__":
    main()
