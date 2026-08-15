"""Behavior-clone an MLP policy from the greedy bot, then evaluate it in the env.

Data: epsilon-noisy greedy self-play for state diversity, labeled at every
state by the clean greedy policy. Train and validation sets use disjoint game
seeds. The policy is a masked 77-way softmax; illegal actions are masked to
-inf so the network only competes over legal moves.

Run: .venv/bin/python python/bc_train.py
"""

import os
import time

import numpy as np
import splendor_py
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_GAMES = 10_000
VAL_GAMES = 1_000
EPSILON = 0.1
EPOCHS = 15
BATCH = 4096
LR = 1e-3
# HIDDEN=512 (etc.) trains a wider net; non-default widths get suffixed files.
HIDDEN = int(os.environ.get("HIDDEN", "256"))
SUFFIX = "" if HIDDEN == 256 else f"_h{HIDDEN}"
# TEACHER=<ppo checkpoint> clones that policy's self-play (argmax labels on
# sampled rollouts) instead of the scripted greedy bot.
TEACHER = os.environ.get("TEACHER")
TAG = "_from_ppo" if TEACHER else ""
EVAL_EPISODES = 400
OUT_PATH = f"python/bc_mlp{SUFFIX}{TAG}.pt"
STATES_PER_GAME = 61  # observed mean decisions per 2p self-play game

BUCKETS = [
    ("take-distinct", 0, 25), ("take-same", 25, 30), ("reserve", 30, 45),
    ("buy", 45, 60), ("discard", 60, 66), ("noble", 66, 76), ("pass", 76, 77),
]


class PolicyMLP(nn.Module):
    def __init__(self, obs_len, num_actions, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_len, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, obs, mask):
        return self.net(obs).masked_fill(~mask, -1e9)


def load_teacher(path):
    """Load a PPO ActorCritic checkpoint as a policy-only PolicyMLP."""
    ckpt = torch.load(path, weights_only=True)
    model = PolicyMLP(ckpt["obs_len"], ckpt["num_actions"], ckpt["hidden"])
    sd = ckpt["state_dict"]
    for dst, src in [("net.0", "trunk.0"), ("net.2", "trunk.2"), ("net.4", "pi")]:
        getattr(model.net, dst.split(".")[1]).weight.data = sd[f"{src}.weight"]
        getattr(model.net, dst.split(".")[1]).bias.data = sd[f"{src}.bias"]
    model.eval()
    return model


def gen_teacher_split(teacher, games, seed):
    """States from the teacher's own (sampled) self-play, argmax labels."""
    env = splendor_py.VecEnv(64, n_players=2, seed=seed)
    obs, mask, _ = env.reset()
    all_obs, all_masks, all_labels = [], [], []
    target = games * STATES_PER_GAME
    with torch.no_grad():
        while sum(len(l) for l in all_labels) < target:
            logits = teacher(torch.from_numpy(obs), torch.from_numpy(mask))
            all_obs.append(obs.copy())
            all_masks.append(mask.copy())
            all_labels.append(logits.argmax(dim=1).numpy())
            acts = torch.distributions.Categorical(logits=logits).sample().tolist()
            obs, mask, _, _, _ = env.step(acts)
    return (
        torch.from_numpy(np.concatenate(all_obs)),
        torch.from_numpy(np.concatenate(all_labels).astype(np.int64)),
        torch.from_numpy(np.concatenate(all_masks)),
    )


def load_split(games, seed):
    if TEACHER:
        return gen_teacher_split(load_teacher(TEACHER), games, seed)
    obs, labels, masks = splendor_py.gen_bc_data(games, epsilon=EPSILON, seed=seed)
    return (
        torch.from_numpy(obs),
        torch.from_numpy(labels.astype(np.int64)),
        torch.from_numpy(masks),
    )


def evaluate(model, obs, labels, masks):
    model.eval()
    correct = 0
    bucket_hits = {name: [0, 0] for name, _, _ in BUCKETS}
    with torch.no_grad():
        for i in range(0, len(obs), BATCH):
            logits = model(obs[i : i + BATCH], masks[i : i + BATCH])
            pred = logits.argmax(dim=1)
            lab = labels[i : i + BATCH]
            hit = pred == lab
            correct += int(hit.sum())
            for name, lo, hi in BUCKETS:
                sel = (lab >= lo) & (lab < hi)
                bucket_hits[name][0] += int(hit[sel].sum())
                bucket_hits[name][1] += int(sel.sum())
    return correct / len(obs), bucket_hits


def play_ladder(model, opponent, episodes=EVAL_EPISODES, num_envs=64):
    """Win/draw/loss rate of the argmax policy vs a scripted opponent."""
    model.eval()
    env = splendor_py.VecEnv(num_envs, n_players=2, seed=777_000, opponents=[opponent])
    obs, mask, _ = env.reset()
    w = d = l = 0
    with torch.no_grad():
        while w + d + l < episodes:
            logits = model(torch.from_numpy(obs), torch.from_numpy(mask))
            obs, mask, rewards, dones, _ = env.step(logits.argmax(dim=1).tolist())
            w += int((rewards[dones] > 0).sum())
            d += int((rewards[dones] == 0).sum())
            l += int((rewards[dones] < 0).sum())
    n = w + d + l
    return w / n, d / n, l / n


def main():
    torch.manual_seed(0)
    print(f"config: hidden={HIDDEN}, teacher={TEACHER or 'greedy bot'}, out={OUT_PATH}")

    t0 = time.time()
    tr_obs, tr_lab, tr_mask = load_split(TRAIN_GAMES, seed=0)
    va_obs, va_lab, va_mask = load_split(VAL_GAMES, seed=10_000_000)
    print(f"data: {len(tr_obs):,} train / {len(va_obs):,} val states "
          f"({time.time() - t0:.1f}s)")
    # Chance-level agreement if you picked uniformly among legal actions:
    chance = float((1.0 / tr_mask.sum(dim=1)).mean())
    print(f"random-legal baseline agreement: {chance:.1%}")

    model = PolicyMLP(tr_obs.shape[1], tr_mask.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(tr_obs))
        total_loss = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i : i + BATCH]
            logits = model(tr_obs[idx], tr_mask[idx])
            loss = F.cross_entropy(logits, tr_lab[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * len(idx)
        acc, _ = evaluate(model, va_obs, va_lab, va_mask)
        print(f"epoch {epoch:>2}: train loss {total_loss / len(tr_obs):.4f}  "
              f"val agreement {acc:.1%}")

    acc, buckets = evaluate(model, va_obs, va_lab, va_mask)
    print("\nval agreement by action type:")
    for name, _, _ in BUCKETS:
        hit, n = buckets[name]
        if n:
            print(f"  {name:>13}: {hit / n:6.1%}  ({n:,} labels)")

    print("\nladder eval (argmax policy, 400 episodes each):")
    for opp in ["random", "noisy", "greedy"]:
        w, d, l = play_ladder(model, opp)
        print(f"  vs {opp:>6}: win {w:5.1%}  draw {d:4.1%}  loss {l:5.1%}")

    torch.save(
        {"state_dict": model.state_dict(), "obs_len": tr_obs.shape[1],
         "num_actions": tr_mask.shape[1], "hidden": HIDDEN},
        OUT_PATH,
    )
    print(f"\nsaved weights to {OUT_PATH}")


if __name__ == "__main__":
    main()
