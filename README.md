# splendor

The board game [Splendor](https://en.wikipedia.org/wiki/Splendor_(game)) as a rules engine in Rust, plus the machine learning to play it well: supervised learning from a scripted bot, PPO self-play, and distillation. The strongest model — a 440k-parameter MLP trained entirely on a laptop CPU — runs in your browser, with no server involved.

**Play it at [adamjones.me/splendor](https://adamjones.me/splendor/)**

<p>
	<img src=".github/screenshots/board.png" width="420" alt="The game board: three tiers of development cards with their gem costs, noble tiles, the token bank, and both players' holdings">
	<img src=".github/screenshots/tutorial.png" width="420" alt="The built-in walkthrough explaining prestige points, with the relevant part of the board highlighted">
</p>

## The machine learning

Everything below ran on an M-series laptop CPU. No GPU, no cloud, ~10 minutes per PPO round.

The board becomes 267 numbers, and every possible move has a fixed index in a 77-way output; illegal moves are masked out, so a policy only ever chooses between legal actions. The model is a two-hidden-layer MLP (256 or 512 wide) with a policy head and a value head on a shared trunk.

**1. Supervised learning (behavior cloning).** A scripted greedy bot plays 10,000 ε-noisy games in about two seconds; every state it visits is labelled with what *clean* greedy would have played there. 617k labelled states, 15 epochs of masked cross-entropy, and the network reproduces its teacher's move 81% of the time.

**2. PPO self-play.** The clone is then set against itself — half the games mirror matches, half against frozen past checkpoints from a pool, with win/loss as the only reward. The greedy bot never appears in training, so its win rate stays an uncontaminated yardstick.

**3. Distillation.** The ground-out champion becomes a *teacher*: a fresh network learns from its decisions by plain supervised learning, recovering ~95% of everything PPO found in four minutes. This is also how the wider network was warm-started, rather than making it re-derive the basics.

Results, all 400-episode evaluations against the scripted bots:

| Model | vs greedy | vs ε-noisy greedy | Notes |
|---|---|---|---|
| Behavior clone, 256-wide | 40.5% | 53.7% | 81% agreement with its teacher |
| + 3 rounds PPO self-play | 66.8% | 77.6% | plateaus at ~65 ± 2%; later rounds oscillate |
| From-scratch PPO, 1 round | 54.1% | 62.4% | no supervised stage at all (see below) |
| Greedy-exploiter fork, 1 round | 73.8% | 81.8% | trained *against* greedy; also beats its own parent 57.5–42.5 head-to-head |
| **512-wide, 3 rounds** | **68.6%** | **80.5%** | distilled from the 256 champion, then self-play; beats its round-2 self 55–45. This is the model in the browser |

Three findings worth the detour:

- **The supervised stage is a convenience, not a requirement.** A randomly initialised network — 0.3% win rate, as bad as it sounds — reached 54% against greedy after one round of pure self-play. Because illegal moves are masked, it never has to learn what moves *are*, only which ones win. (This would not transfer to an LLM, which must learn the output format too — which is exactly what SFT is for.)
- **A fixed sparring partner can beat self-play.** Forking the champion and training it purely against greedy was expected to produce brittle tricks. It reached 74% against greedy *and* beat its own parent head-to-head — a stable opponent turned out to be a better teacher than a shifting mirror at this skill level.
- **Small networks were signal-starved, not capacity-starved.** Distillation put a 256-wide network within 3 points of a policy that took 4,500 PPO iterations to find, in four minutes of supervised learning.

## Crates

- **`splendor-core`** — the rules engine. No I/O, no global state: all randomness is applied at setup from a `u64` seed, so a `(seed, action list)` pair fully determines a game and every state serialises to JSON. Also holds the scripted bots (`RandomBot`, `GreedyBot`, ε-greedy `EpsilonBot`), the fixed 77-action indexing and `f32` state encoding used by every model, and an HTML replay viewer. ~15,000 complete games/second on one core.
- **`splendor-py`** — PyO3 bindings: a vectorised `VecEnv` (self-play mode, or scripted-opponent mode with gym-style semantics) and `gen_bc_data` for supervised datasets.
- **`splendor-wasm`** — the same engine compiled for the browser, so the play page needs no backend.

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

`play/index.html` is one self-contained file — WASM engine, network weights and UI inlined — so it works from `file://` or any static host. GitHub Actions deploys `play/` to GitHub Pages on every push.

```sh
wasm-pack build crates/splendor-wasm --target no-modules --release
.venv/bin/python python/export_weights.py python/ppo_mlp_h512.pt play/weights.bin
python3 play/build.py
```

Append `?selftest=1` to the URL to run the UI's built-in interaction tests, or `?tutorial=1` to force the walkthrough.

## Rules notes

Full base-game rules: the four main actions, gold/joker handling, the 10-token limit (modelled as a one-token-at-a-time discard phase, which keeps the action space small and fixed), reserve limit of 3, noble visits (automatic when one qualifies, an explicit choice when several do), the 15-point end condition with equal turns, and the fewest-cards tiebreak. Card data is cross-checked against two independent community datasets, which agree exactly.

Two deliberate modelling choices:

- Payment is deterministic: coloured gems first, gold only for the shortfall. Choosing to overpay with gold while holding the matching gem is not modelled.
- Taking fewer than 3 distinct tokens while more colours are available is allowed (permissive reading; almost always dominated).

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
