# splendor

An implementation of the board game [Splendor](https://en.wikipedia.org/wiki/Splendor_(game)), built as a substrate for training game-playing agents (scripted bots, MLP+PPO, and LLM post-training experiments).

## Crates

- **`splendor-core`** — pure rules engine. No I/O, no global state: all randomness is applied at setup from a `u64` seed, so a `(seed, action list)` pair fully determines a game and every state serializes to JSON via serde. Includes baseline scripted bots (`RandomBot`, `GreedyBot`, ε-greedy `EpsilonBot`), a fixed 77-action indexing plus `f32` state featurization for ML (`encode` module), and an HTML replay viewer.
- **`splendor-py`** — PyO3 bindings: a vectorized `VecEnv` (scripted-opponent mode with gym-style semantics, or self-play mode where the caller drives every seat) and `gen_bc_data` for fast behavior-cloning datasets (ε-noisy rollouts labeled by the clean greedy policy).

- **`splendor-wasm`** — WASM bindings so the full engine (rules + ML encoding) runs in the browser with no backend.

## Play against the trained AI

**Live at [adamjones.me/splendor](https://adamjones.me/splendor/)** (deployed from `play/` via GitHub Pages).

`play/index.html` is a fully self-contained page (WASM engine + policy weights + UI in one file — works from `file://` or any static host). To rebuild it:

```sh
PATH="/opt/homebrew/opt/rustup/bin:$PATH" wasm-pack build crates/splendor-wasm --target no-modules --release
.venv/bin/python python/export_weights.py python/ppo_mlp_h512.pt play/weights.bin
python3 play/build.py     # writes play/index.html
open play/index.html
```

## Training pipeline (python/)

- `bc_train.py` — behavior-clone a policy MLP. Env vars: `HIDDEN` (width, default 256), `TEACHER` (PPO checkpoint to imitate instead of the greedy bot).
- `ppo_train.py` — PPO self-play in 1,500-iteration rounds. Env vars: `RESUME=1` (continue from checkpoint), `SCRATCH=1` (random init), `HIDDEN`, `OPPONENT=greedy` (exploiter mode vs a scripted bot), `START=<ckpt>` (fork from a policy), `BC_PATH` (custom warm start).
- `head2head.py` — pit two checkpoints against each other directly.
- `export_weights.py` — dump policy weights for the browser UI.

Headline results (2-player, 400-episode evals, M-series laptop CPU, ~10 min/round):

| Model | vs greedy bot | Notes |
|---|---|---|
| Behavior clone (256) | 40.5% | 15 epochs on 617k greedy-labeled states |
| + 3 rounds PPO self-play | 66.8% | plateaus at ~65±2% (rounds 4+ regress/oscillate) |
| From-scratch PPO, 1 round | 54.1% | no BC at all — action masking makes it barely needed |
| Greedy-exploiter fork, 1 round | 73.8% | trained *against* greedy; also beats its parent head-to-head |
| 512-wide, 2 rounds | 72.8% | distill-warm-started from the 66.8% model |

## Python quickstart

```sh
uvx maturin build --release --manifest-path crates/splendor-py/Cargo.toml -o target/wheels
uv venv .venv && uv pip install -p .venv/bin/python target/wheels/*.whl numpy
.venv/bin/python python/smoke.py
```

```python
import splendor_py
env = splendor_py.VecEnv(64, n_players=2, opponents=["greedy"])   # or opponents=None for self-play
obs, mask, seats = env.reset()
obs, mask, rewards, dones, seats = env.step(actions)              # one action index per env
obs, labels, masks = splendor_py.gen_bc_data(10_000, epsilon=0.1) # imitation data
```

## Usage

```rust
use splendor_core::{GameState, Phase};
use splendor_core::bots::{Bot, GreedyBot};

let mut state = GameState::new(2, /* seed */ 42);
let mut bot = GreedyBot;
while state.phase != Phase::GameOver {
    let legal = state.legal_actions();
    let action = bot.choose(&state, &legal);
    state.apply(&action).unwrap();
}
println!("winners: {:?}", state.winners());
```

## Development

```sh
cargo test                            # rules test suite
cargo run --release --example sim     # bot-vs-bot matchups smoke test

# Render a game as a self-contained HTML replay viewer (arrow keys / slider):
cargo run --release --example replay -- --seed 42 --bots greedy,noisy --out replay.html
```

## Rules notes

Full base-game rules: the four main actions, gold/joker handling, the 10-token limit (modeled as a one-token-at-a-time discard phase), reserve limit of 3, noble visits (auto-award when one qualifies, explicit choice when several), 15-point end condition with equal turns, and the fewest-cards tiebreak. Card data is cross-checked against two independent community datasets which agree exactly.

Two deliberate modeling choices:

- Payment is deterministic: colored gems first, gold only for the shortfall. Choosing to overpay with gold while holding the matching gem is not modeled.
- Taking fewer than 3 distinct tokens while more colors are available is allowed (permissive reading; almost always dominated).
