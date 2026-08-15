"""Head-to-head match between two PPO checkpoints.

Usage: .venv/bin/python python/head2head.py <ckpt_a> <ckpt_b> [episodes]
Seats alternate per env; both policies play argmax.
"""

import sys

import numpy as np
import splendor_py
import torch

from ppo_train import load_ac, PolicyView

NUM_ENVS = 64


def head2head(path_a, path_b, episodes=400):
    a = PolicyView(load_ac(path_a)).eval()
    b = PolicyView(load_ac(path_b)).eval()
    env = splendor_py.VecEnv(NUM_ENVS, n_players=2, seed=555_000)
    obs, mask, seats = env.reset()
    a_seat = np.array([i % 2 for i in range(NUM_ENVS)])
    w = d = l = 0
    with torch.no_grad():
        while w + d + l < episodes:
            obs_t = torch.from_numpy(obs)
            mask_t = torch.from_numpy(mask)
            acts = np.empty(NUM_ENVS, dtype=np.int64)
            a_turn = seats == a_seat
            for net, sel in [(a, a_turn), (b, ~a_turn)]:
                if sel.any():
                    acts[sel] = net(obs_t[sel], mask_t[sel]).argmax(dim=1).numpy()
            obs, mask, _, dones, seats = env.step(acts.tolist())
            if dones.any():
                results = env.last_results()
                for i in np.flatnonzero(dones):
                    r = results[i][a_seat[i]]
                    w += int(r > 0)
                    d += int(r == 0)
                    l += int(r < 0)
    n = w + d + l
    return w / n, d / n, l / n


if __name__ == "__main__":
    path_a, path_b = sys.argv[1], sys.argv[2]
    episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    wr, dr, lr = head2head(path_a, path_b, episodes)
    print(f"{path_a}  vs  {path_b}  ({episodes} episodes)")
    print(f"  A wins {wr:.1%}  draws {dr:.1%}  B wins {lr:.1%}")
