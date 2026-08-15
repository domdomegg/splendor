"""PPO self-play, warm-started from the behavior-cloned policy.

Half the envs are mirror self-play (both seats are the live policy and both
seats' transitions train it); the other half pit the live policy against a
frozen snapshot sampled from a pool of past checkpoints, which anchors
training against self-play drift. Progress is measured the only way that
can't fool itself: win rate vs the scripted greedy bot.

Run: .venv/bin/python python/ppo_train.py
"""

import copy
import json
import os
import time

import numpy as np
import splendor_py
import torch
import torch.nn as nn
import torch.nn.functional as F

from bc_train import HIDDEN, SUFFIX, play_ladder

OBS_LEN = 267  # encode_len(2 players); fixed for the 2p experiments
# SCRATCH=1 starts from a randomly initialized net (no BC warm start at all).
SCRATCH = os.environ.get("SCRATCH") == "1"
# OPPONENT=greedy trains directly against that scripted bot (exploiter mode)
# instead of self-play. START=<ppo checkpoint> forks from an existing policy.
OPPONENT = os.environ.get("OPPONENT")
START = os.environ.get("START")
TAG = SUFFIX + ("_scratch" if SCRATCH else "") + (f"_vs_{OPPONENT}" if OPPONENT else "")
BC_PATH = os.environ.get("BC_PATH", f"python/bc_mlp{SUFFIX}.pt")
OUT_PATH = f"python/ppo_mlp{TAG}.pt"
# RESUME=1 continues from OUT_PATH instead of the BC warm start.
RESUME = os.environ.get("RESUME") == "1"
HISTORY_PATH = (
    f"python/ppo_history{TAG}_resume.json" if RESUME else f"python/ppo_history{TAG}.json"
)

NUM_ENVS = 64          # first half mirror self-play, second half vs snapshot
STEPS_PER_ITER = 256   # env steps collected per iteration
ITERS = 1500
LR = 3e-4
CLIP = 0.2
UPDATE_EPOCHS = 4
MINIBATCH = 4096
ENT_COEF = 0.01
VF_COEF = 0.5
GAMMA = 1.0            # episodic, terminal-only reward
GAE_LAMBDA = 0.95
SNAPSHOT_EVERY = 5
POOL_CAP = 20
EVAL_EVERY = 100
EVAL_EPISODES = 300


class ActorCritic(nn.Module):
    def __init__(self, obs_len, num_actions, hidden=HIDDEN):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_len, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.pi = nn.Linear(hidden, num_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs, mask):
        h = self.trunk(obs)
        logits = self.pi(h).masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)


class PolicyView(nn.Module):
    """Adapter so bc_train.play_ladder can drive an ActorCritic."""

    def __init__(self, ac):
        super().__init__()
        self.ac = ac

    def forward(self, obs, mask):
        return self.ac(obs, mask)[0]


def load_ac(path):
    ckpt = torch.load(path, weights_only=True)
    ac = ActorCritic(ckpt["obs_len"], ckpt["num_actions"], ckpt["hidden"])
    ac.load_state_dict(ckpt["state_dict"])
    return ac


def load_start_policy():
    if RESUME:
        return load_ac(OUT_PATH)
    if START:
        return load_ac(START)
    if SCRATCH:
        return ActorCritic(OBS_LEN, splendor_py.NUM_ACTIONS, HIDDEN)
    ckpt = torch.load(BC_PATH, weights_only=True)
    ac = ActorCritic(ckpt["obs_len"], ckpt["num_actions"], ckpt["hidden"])
    sd = ckpt["state_dict"]
    ac.trunk[0].weight.data = sd["net.0.weight"]
    ac.trunk[0].bias.data = sd["net.0.bias"]
    ac.trunk[2].weight.data = sd["net.2.weight"]
    ac.trunk[2].bias.data = sd["net.2.bias"]
    ac.pi.weight.data = sd["net.4.weight"]
    ac.pi.bias.data = sd["net.4.bias"]
    return ac


def gae(values, final_reward):
    """Advantages for one seat's trajectory: zero rewards until the terminal
    step, gamma=1, so deltas telescope through the value estimates."""
    T = len(values)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        target = final_reward if t == T - 1 else values[t + 1]
        last = (target - values[t]) + GAMMA * GAE_LAMBDA * last
        adv[t] = last
    return adv


def collect(env, policy, frozen, learner_seat):
    """Run STEPS_PER_ITER steps; return completed learner trajectories.

    learner_seat[i] is None for mirror envs (all seats train) or the seat the
    live policy controls in snapshot envs.
    """
    obs, mask, seats = env.reset()
    buffers = [dict() for _ in range(NUM_ENVS)]  # seat -> list of transitions
    done_trajs = []
    ep_lens, ep_count = 0, 0

    for _ in range(STEPS_PER_ITER):
        obs_t = torch.from_numpy(obs)
        mask_t = torch.from_numpy(mask)
        with torch.no_grad():
            logits, values = policy(obs_t, mask_t)
            f_logits, _ = frozen(obs_t, mask_t)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        logps = dist.log_prob(actions)
        f_actions = torch.distributions.Categorical(logits=f_logits).sample()

        acts = actions.tolist()
        for i in range(NUM_ENVS):
            seat = int(seats[i])
            owned = learner_seat[i] is None or seat == learner_seat[i]
            if owned:
                buffers[i].setdefault(seat, []).append(
                    (obs[i], mask[i], acts[i], float(logps[i]), float(values[i]))
                )
            else:
                acts[i] = int(f_actions[i])

        obs, mask, rewards, dones, seats = env.step(acts)

        if dones.any():
            results = env.last_results()
            for i in np.flatnonzero(dones):
                for seat, traj in buffers[i].items():
                    done_trajs.append((traj, float(results[i][seat])))
                    ep_lens += len(traj)
                    ep_count += 1
                buffers[i] = {}
    # Unfinished trajectories are dropped: with terminal-only rewards their
    # advantages would be pure value-bootstrap noise.
    return done_trajs, (ep_lens / max(ep_count, 1))


def collect_scripted(env, policy):
    """Exploiter mode: the env auto-plays the scripted opponent inside step,
    so every transition belongs to the learner and rewards arrive directly."""
    obs, mask, _ = env.reset()
    buffers = [[] for _ in range(NUM_ENVS)]
    done_trajs = []
    ep_lens, ep_count = 0, 0
    for _ in range(STEPS_PER_ITER):
        obs_t = torch.from_numpy(obs)
        mask_t = torch.from_numpy(mask)
        with torch.no_grad():
            logits, values = policy(obs_t, mask_t)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        logps = dist.log_prob(actions)
        acts = actions.tolist()
        for i in range(NUM_ENVS):
            buffers[i].append((obs[i], mask[i], acts[i], float(logps[i]), float(values[i])))
        obs, mask, rewards, dones, _ = env.step(acts)
        for i in np.flatnonzero(dones):
            done_trajs.append((buffers[i], float(rewards[i])))
            ep_lens += len(buffers[i])
            ep_count += 1
            buffers[i] = []
    return done_trajs, (ep_lens / max(ep_count, 1))


def flatten(trajs):
    obs, mask, act, logp, adv, ret = [], [], [], [], [], []
    for traj, reward in trajs:
        values = np.array([v for (_, _, _, _, v) in traj], dtype=np.float32)
        a = gae(values, reward)
        r = a + values
        for (o, m, ac, lp, _), a_t, r_t in zip(traj, a, r):
            obs.append(o)
            mask.append(m)
            act.append(ac)
            logp.append(lp)
            adv.append(a_t)
            ret.append(r_t)
    return (
        torch.from_numpy(np.array(obs)),
        torch.from_numpy(np.array(mask)),
        torch.tensor(act),
        torch.tensor(logp),
        torch.tensor(adv),
        torch.tensor(ret),
    )


def ppo_update(policy, opt, batch):
    obs, mask, act, old_logp, adv, ret = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(obs)
    for _ in range(UPDATE_EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, MINIBATCH):
            idx = perm[i : i + MINIBATCH]
            logits, values = policy(obs[idx], mask[idx])
            dist = torch.distributions.Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(act[idx]) - old_logp[idx])
            pg = -torch.min(
                ratio * adv[idx],
                torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv[idx],
            ).mean()
            vf = F.mse_loss(values, ret[idx])
            loss = pg + VF_COEF * vf - ENT_COEF * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    policy = load_start_policy()
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    pool = [copy.deepcopy(policy.state_dict())]
    frozen = load_start_policy()

    # Mirror envs: learner plays every seat. Snapshot envs: learner owns one
    # alternating seat, the frozen net owns the other.
    learner_seat = [None] * (NUM_ENVS // 2) + [i % 2 for i in range(NUM_ENVS // 2)]

    env = splendor_py.VecEnv(
        NUM_ENVS, n_players=2, seed=123_000,
        opponents=[OPPONENT] if OPPONENT else None,
    )
    view = PolicyView(policy)

    w0 = play_ladder(view, "greedy", EVAL_EPISODES)[0]
    history = [{"iter": 0, "win_vs_greedy": w0, "seconds": 0.0}]
    print(f"warm start ladder: vs greedy win {w0:.1%}")

    t0 = time.time()
    for it in range(1, ITERS + 1):
        # Linear LR anneal (floored) to settle late-training oscillation.
        for group in opt.param_groups:
            group["lr"] = LR * max(1.0 - it / ITERS, 0.05)
        if OPPONENT:
            trajs, mean_len = collect_scripted(env, policy)
        else:
            frozen.load_state_dict(pool[rng.integers(len(pool))])
            frozen.eval()
            trajs, mean_len = collect(env, policy, frozen, learner_seat)
        batch = flatten(trajs)
        ppo_update(policy, opt, batch)

        if it % SNAPSHOT_EVERY == 0:
            pool.append(copy.deepcopy(policy.state_dict()))
            if len(pool) > POOL_CAP:
                pool.pop(1)  # keep the BC anchor at index 0

        if it % EVAL_EVERY == 0 or it == ITERS:
            w, d, l = play_ladder(view, "greedy", EVAL_EPISODES)
            history.append(
                {"iter": it, "win_vs_greedy": w, "seconds": time.time() - t0}
            )
            with open(HISTORY_PATH, "w") as f:
                json.dump(history, f, indent=1)
            print(f"iter {it:>3}: {len(batch[0]):>6,} samples, "
                  f"mean traj {mean_len:.1f}, pool {len(pool)}, "
                  f"vs greedy win {w:.1%} ({time.time() - t0:,.0f}s)")

    print("\nfinal ladder (400 episodes each):")
    for opp in ["random", "noisy", "greedy"]:
        w, d, l = play_ladder(view, opp, 400)
        print(f"  vs {opp:>6}: win {w:5.1%}  draw {d:4.1%}  loss {l:5.1%}")

    torch.save(
        {"state_dict": policy.state_dict(), "obs_len": batch[0].shape[1],
         "num_actions": batch[1].shape[1], "hidden": HIDDEN},
        OUT_PATH,
    )
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
