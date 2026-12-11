"""Uso:  python allena.py --compito tocca --passi 1000000
Per continuare da una rete gia' allenata: --da rete_tocca.zip"""
import argparse
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from ambiente import BraccioEnv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compito", default="tocca", choices=["tocca", "sposta", "solleva"])
    p.add_argument("--passi", type=int, default=1_000_000)
    p.add_argument("--da", help="file .zip da cui ripartire")
    p.add_argument("--processi", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(1)
    env = make_vec_env(BraccioEnv, n_envs=a.processi, env_kwargs={"compito": a.compito},
                       vec_env_cls=SubprocVecEnv, monitor_kwargs={"info_keywords": ("is_success",)})
    if a.da:
        rete = PPO.load(a.da, env=env, device="cpu")
    else:
        rete = PPO("MlpPolicy", env, n_steps=4096 // a.processi, batch_size=256, gamma=0.95,
                   ent_coef=0.01, learning_rate=7e-4, device="cpu", verbose=1,
                   policy_kwargs={"net_arch": [128, 128]})
    # copia di sicurezza ogni 100.000 passi nella cartella salvataggi/
    salva = CheckpointCallback(100_000 // a.processi, "salvataggi", f"rete_{a.compito}")
    rete.learn(a.passi, callback=salva)
    rete.save(f"rete_{a.compito}.zip")
    print(f"Salvata: rete_{a.compito}.zip")
