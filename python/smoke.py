"""Smoke test for the splendor_py bindings: both env modes plus BC data gen."""

import time

import numpy as np
import splendor_py


def masked_random(mask, rng):
    """One uniformly random legal action index per row."""
    return [rng.choice(np.flatnonzero(row)) for row in mask]


rng = np.random.default_rng(0)

# --- Scripted-opponent mode: random learner vs greedy bots -----------------
env = splendor_py.VecEnv(64, n_players=2, seed=0, opponents=["greedy"])
print(f"obs_len={env.obs_len} num_actions={env.num_actions}")
obs, mask, seats = env.reset()
assert obs.shape == (64, env.obs_len) and mask.shape == (64, 77)
assert mask.any(axis=1).all(), "every env must offer at least one legal action"

t0 = time.time()
episodes, reward_sum, steps = 0, 0.0, 0
while episodes < 200:
    obs, mask, rewards, dones, seats = env.step(masked_random(mask, rng))
    episodes += int(dones.sum())
    reward_sum += rewards[dones].sum()
    steps += 64
rate = reward_sum / episodes
print(f"scripted mode: {episodes} episodes, mean reward {rate:+.2f} "
      f"(random learner vs greedy: expect ~-1), {steps / (time.time() - t0):,.0f} learner-steps/s")
assert rate < -0.9, "a random learner should lose nearly every game vs greedy"

# --- Self-play mode: every seat driven by the caller -----------------------
env = splendor_py.VecEnv(8, n_players=2, seed=0)
obs, mask, seats = env.reset()
finished = 0
while finished < 20:
    obs, mask, rewards, dones, seats = env.step(masked_random(mask, rng))
    if dones.any():
        finished += int(dones.sum())
        results = env.last_results()
        assert results.shape == (8, 2)
        for i in np.flatnonzero(dones):
            assert results[i].sum() == 0.0 or set(results[i]) == {1.0, -1.0}
print(f"self-play mode: {finished} episodes finished, per-seat results consistent")

# --- BC data generation ----------------------------------------------------
t0 = time.time()
obs, labels, masks = splendor_py.gen_bc_data(1000, n_players=2, epsilon=0.1, seed=0)
dt = time.time() - t0
assert obs.shape[0] == labels.shape[0] == masks.shape[0]
assert obs.shape[1] == env.obs_len and masks.shape[1] == 77
legal = masks[np.arange(len(labels)), labels]
assert legal.all(), "teacher labels must always be legal"
uniq = len(np.unique(labels))
print(f"bc data: {len(labels):,} states from 1000 games in {dt:.2f}s "
      f"({len(labels) / dt:,.0f} states/s), {uniq} distinct actions used")

print("smoke test passed")
