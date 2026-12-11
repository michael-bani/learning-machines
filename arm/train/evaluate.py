"""Success rate of a saved network over 200 episodes."""
import argparse

from stable_baselines3 import PPO

from env import TASKS, ArmEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help=".zip file")
    p.add_argument("--task", default="touch", choices=TASKS)
    args = p.parse_args()

    env, model = ArmEnv(args.task), PPO.load(args.model, device="cpu")
    for deterministic in (True, False):
        reached = final = 0
        for episode in range(200):
            obs, _ = env.reset(seed=10000 + episode)
            ever = done = False
            while not done:
                action = model.predict(obs, deterministic=deterministic)[0]
                obs, _, lost, truncated, info = env.step(action)
                ever |= info["is_success"]
                done = lost or truncated
            reached += ever
            final += info["is_success"]
        print(f"deterministic={deterministic}: reached {reached / 2:.0f}%, "
              f"still there at the end {final / 2:.0f}%")


if __name__ == "__main__":
    main()
