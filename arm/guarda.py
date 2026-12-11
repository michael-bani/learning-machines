"""Apre la finestra 3D e mostra la rete in azione.
Uso:  python guarda.py rete_tocca.zip --compito tocca   (su Mac: mjpython invece di python)"""
import argparse, time
import mujoco.viewer
from stable_baselines3 import PPO
from ambiente import BraccioEnv

p = argparse.ArgumentParser()
p.add_argument("rete")
p.add_argument("--compito", default="tocca")
a = p.parse_args()
env, rete = BraccioEnv(a.compito), PPO.load(a.rete, device="cpu")
with mujoco.viewer.launch_passive(env.model, env.data) as v:
    obs, _ = env.reset()

    def aggiorna():
        v.sync()
        time.sleep(env.model.opt.timestep)

    while v.is_running():
        azione, _ = rete.predict(obs, deterministic=False)
        obs, _, fine, troncato, _ = env.step(azione, aggiorna)
        if fine or troncato:
            obs, _ = env.reset()
