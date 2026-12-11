import sys, numpy as np
from stable_baselines3 import PPO
from ambiente import BraccioEnv
compito = sys.argv[2]
env = BraccioEnv(compito); env.action_space.seed(0)
rete = None if sys.argv[1] == "caso" else PPO.load(sys.argv[1], device="cpu")
for det in (True, False):
    ok = fine_ok = 0
    for ep in range(200):
        obs, _ = env.reset(seed=10000 + ep); riuscito = False
        while True:
            a = env.action_space.sample() if rete is None else rete.predict(obs, deterministic=det)[0]
            obs, _, t, tr, info = env.step(a); riuscito |= info["is_success"]
            if t or tr: break
        ok += riuscito; fine_ok += info["is_success"]
    print(f"deterministico={det}: riuscito almeno una volta {ok/2:.0f}%, ancora riuscito alla fine {fine_ok/2:.0f}%")
