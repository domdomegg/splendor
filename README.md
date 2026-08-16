# splendor

The board game [Splendor](https://en.wikipedia.org/wiki/Splendor_(game)) as a rules engine in Rust, plus supervised learning, PPO self-play and distillation to play it. The strongest model is a 440k-parameter MLP, trained on a laptop CPU, and runs in your browser.

**Play it live at https://adamjones.me/splendor**

![A game in progress: taking gems from the bank, buying a card, and the AI replying](.github/screenshots/demo.gif)

## The machine learning

The board becomes 267 numbers, and every move has a fixed index in a 77-way output; illegal moves are masked, so a policy only ever chooses between legal actions. The model is a two-hidden-layer MLP (256 or 512 wide) with a policy head and a value head on a shared trunk. A PPO round takes ~10 minutes on a laptop CPU.

**1. Supervised learning (behavior cloning).** A scripted greedy bot plays 10,000 ε-noisy games in two seconds; every state it visits is labelled with what *clean* greedy would have played. After 617k states and 15 epochs of masked cross-entropy, the network reproduces its teacher's move 81% of the time.

**2. PPO self-play.** The clone then plays itself — half mirror matches, half against frozen past checkpoints — with win/loss as the only reward. The greedy bot never appears in training, so its win rate stays an uncontaminated yardstick.

**3. Distillation.** The champion becomes a *teacher*: a fresh network learns from its decisions by supervised learning, recovering ~95% of what PPO found in four minutes. This is also how the wider network was warm-started.

All results are 400-episode evaluations against the scripted bots:

| Model | vs greedy | vs ε-noisy greedy | Notes |
|---|---|---|---|
| Behavior clone, 256-wide | 40.5% | 53.7% | 81% agreement with its teacher |
| + 3 rounds PPO self-play | 66.8% | 77.6% | plateaus at ~65 ± 2%; later rounds oscillate |
| From-scratch PPO, 1 round | 54.1% | 62.4% | no supervised stage |
| Greedy-exploiter fork, 1 round | 73.8% | 81.8% | trained *against* greedy; beats its own parent 57.5–42.5 |
| **512-wide, 3 rounds** | **68.6%** | **80.5%** | distilled from the 256 champion, then self-play; the model in the browser |

Three things surprised me:

- **The supervised stage is optional.** A randomly initialised network — 0.3% win rate — reached 54% against greedy after one round of pure self-play. Because illegal moves are masked, it never has to learn what moves *are*, only which ones win. This wouldn't transfer to an LLM, which must learn the output format too.
- **A fixed sparring partner can beat self-play.** Forking the champion and training it only against greedy should have produced brittle tricks. It reached 74% against greedy *and* beat its own parent head-to-head.
- **Small networks were signal-starved, not capacity-starved.** Distillation put a 256-wide network within 3 points of a policy that took 4,500 PPO iterations to find — in four minutes.

## Crates

- **`splendor-core`** — the rules engine, at ~15,000 complete games/second on one core. All randomness is applied at setup from a `u64` seed, so a `(seed, action list)` pair fully determines a game and every state serialises to JSON. Also holds the scripted bots (`RandomBot`, `GreedyBot`, ε-greedy `EpsilonBot`), the 77-action indexing and `f32` state encoding, and an HTML replay viewer.
- **`splendor-py`** — PyO3 bindings: a vectorised `VecEnv` (self-play mode, or scripted-opponent mode with gym-style semantics) and `gen_bc_data` for supervised datasets.
- **`splendor-wasm`** — the same engine compiled for the browser.

## Training pipeline (`python/`)

| Script | What it does |
|---|---|
| `bc_train.py` | Supervised learning / distillation. `HIDDEN` sets width; `TEACHER=<ckpt>` clones a trained policy instead of the greedy bot. |
| `ppo_train.py` | PPO self-play in 1,500-iteration rounds. `RESUME=1` continues a run, `SCRATCH=1` starts from random init, `OPPONENT=greedy` trains against a scripted bot, `START=<ckpt>` forks an existing policy. |
| `head2head.py` | Plays two checkpoints against each other directly. |
| `export_weights.py` | Dumps policy weights for the browser page. |

```sh
uvx maturin build --release --manifest-path crates/splendor-py/Cargo.toml -o target/wheels
uv venv .venv && uv pip install -p .venv/bin/python target/wheels/*.whl numpy torch
.venv/bin/python python/smoke.py        # check the bindings
.venv/bin/python python/bc_train.py     # supervised stage (~3 min)
.venv/bin/python python/ppo_train.py    # self-play (~10 min/round)
```

## Rebuilding the play page

`play/index.html` is one self-contained file — WASM engine, weights and UI inlined — so it works from `file://` or any static host. GitHub Actions deploys `play/` to Pages on every push.

```sh
wasm-pack build crates/splendor-wasm --target no-modules --release
.venv/bin/python python/export_weights.py python/ppo_mlp_h512.pt play/weights.bin
python3 play/build.py
```

Append `?selftest=1` to the URL to run the UI's built-in interaction tests, or `?tutorial=1` to force the walkthrough.

## Rules notes

Full base-game rules: the four actions, gold handling, the 10-token limit (a one-token-at-a-time discard phase, which keeps the action space fixed), reserve limit of 3, noble visits (automatic when one qualifies, a choice when several do), the 15-point end condition with equal turns, and the fewest-cards tiebreak. Card data is cross-checked against two independent community datasets, which agree exactly.

Two deliberate modelling choices:

- Payment is deterministic: coloured gems first, gold only for the shortfall. Choosing to overpay with gold while holding the matching gem is not modelled.
- Taking fewer than 3 distinct tokens while more colours are available is allowed (almost always dominated).

## Development

```sh
cargo test                            # rules and encoding tests
cargo run --release --example sim     # bot-vs-bot matchups

# Render any game as a standalone HTML replay (arrow keys / slider to step):
cargo run --release --example replay -- --seed 42 --bots greedy,noisy --out replay.html
```

<p>
	<img src=".github/screenshots/replay.png" width="640" alt="The replay viewer: a bot-versus-bot game stepped move by move, with the board state and a move log">
</p>

```rust
use splendor_core::bots::{Bot, GreedyBot};
use splendor_core::{GameState, Phase};

let mut state = GameState::new(2, /* seed */ 42);
let mut bot = GreedyBot;
while state.phase != Phase::GameOver {
    let legal = state.legal_actions();
    let action = bot.choose(&state, &legal);
    state.apply(&action).unwrap();
}
println!("winners: {:?}", state.winners());
```
