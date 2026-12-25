# Verification rituals

*Living document, updated 2026-12-25. Until 2026-11-25 this was about Python <-> Rust parity; since then the Rust engine
alone is maintained (CLAUDE.md "Standing rules"), so the rituals below check it against itself (neutrality) and against
Ruby. The parity gates at the end are kept for the 1830 code that still has a Python twin.*

## The push gate (`scripts/pre-push.hook`; one to two hours on this machine)

Installed as the pre-push hook: every `git push` runs it, so push in the background. In order, stopping at the first
failure:

```bash
uv run pytest tests/ -q -x
# Rust in-crate tests, incl. the frozen-1830-action-layout pin and the neutrality walks (pytest never runs these;
# PyO3 needs a linkable libpython for the test binary):
PY="$(pwd)/.venv/bin/python"
LIBDIR="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
(cd engine-rs && PYO3_PYTHON="$PY" LD_LIBRARY_PATH="$LIBDIR" cargo test --release --no-default-features --features python -q)
# the site layer's build, no Python: the same tests plus src/site's own
(cd engine-rs && cargo test --release --no-default-features --features site -q)
# the browser's wasm package must keep compiling (if the target is installed)
(cd engine-rs && cargo check --release --target wasm32-unknown-unknown --no-default-features --features wasm -q)
```

Includes bounded slices of every parity axis: random-walk lockstep
(`test_parity_gates_fast.py`, `test_rust_*_game.py`), factored-helper parity,
strict cleaning lockstep on small human games, encoder parity, adapter compat.

## Before and after a rules change: the neutrality walks

A Rust change that could alter training must be shown not to. `scripts/legal_move_walk.py` walks every title on fixed
seeds through the RL index API and hashes each position's legal indices and price ranges:

```bash
uv run python scripts/legal_move_walk.py --json /tmp/after.json
PYTHONPATH=<another build of engine_rs> uv run python -P scripts/legal_move_walk.py --json /tmp/before.json
uv run python scripts/legal_move_walk.py --compare /tmp/before.json /tmp/after.json    # --dump DIR: position by position
```

The same idea is pinned in the crate (`engine-rs/src/neutrality.rs`): a digest per title that moves only on purpose,
with the reason in the commit. A title whose moves do change needs its start files rebuilt, and its running models
checked.

## Against Ruby

Python-Rust parity proved our two engines agreed, not that they matched Ruby, and replaying human games can't catch
moves humans can't make on the site. `scripts/ruby_replay_check.py` replays games OUR engine generated (self-play
exports, random walks) through Ruby HEAD in docker (`scripts/ruby_diff.py`'s rig); every Ruby rejection or divergence
was a rule we got wrong (2026-10-16: the IPO lockout on multiple buys, ERIE's E11 reservation on a laid tile, the bank
breaking at $0 instead of below zero, must-sell; 2026-11-25: MH's exchange ignored the 60% NYC limit in the step
machinery and dispatch, `steps::company_exchange_available`, fixed in Rust only).

Rigs per title (fixtures, per-action diffs, corpus audits, fuzz, router and completeness checks):
`docs/g1867_remaining_work.md` "Gates to keep green per commit", `docs/g1822_remaining_work.md` "Rigs and gates",
`docs/RUST_PORT_1817_1871_1846.md`. Where we differ on purpose: CLAUDE.md "Rules: where ours are not Ruby's".

## Python <-> Rust parity of 1830 (historical; hours, manual)

Until 2026-11-25 the Rust engine and the `RustGameAdapter` reproduced Python's behavior exactly
(down to which games the cleaning pipeline drops); since then Rust alone is maintained. The old parity
audits and bug logs live in `docs/` (`rust_engine_*_audit.*`, `cleaning_engine_parity.*`, `rust_engine_bugs.md`).

```bash
# Strict 4-axis lockstep over ALL human games (state, enumeration,
# policy-index, native decode). Exits 1 on any BAD status.
# NOTE: a clean full-corpus run now exits 0 with ZERO bad entries. (The
# historical 87895 python_error baseline is gone: that game's record carried a
# single dangling auction bid — a stale-client submit on an already-won lot,
# inert under Ruby, rejected by both our ports — and the offending action was
# excised from the local corpus copy on 2026-08-02 after verifying the rest of
# the game reaches full parity without it.)
uv run python tests/index_parity_corpus.py --json /tmp/index_parity.json

# Strict runner: human-game imports and/or random walks. Exits 1 on failures.
uv run python tests/parity_runner.py --human 'human_games/1830/*.json' --out /tmp/parity_human.json
uv run python tests/parity_runner.py --random 0:500 --out /tmp/parity_random.json

# Behavioral decode parity: native Rust apply_action_index vs Python
# ActionMapper decode, for every legal index at every state.
uv run python tests/decode_parity_check.py

# Single-game drill-down when any of the above flags a game:
uv run python tests/cleaning_diff.py <game.json> --strict
```
