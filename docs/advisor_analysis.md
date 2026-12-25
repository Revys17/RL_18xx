# The advisor's game analysis (`/api/analysis*`)

*Living. Serves 1830, 1867 and 1822 (unchanged since 2026-11-30: 1822 still with policy u300 and critic u480, not the
bots' u800). 1846 and 1871 can't be searched yet, so they get none; 1822CA and 1822PNW would need their critics
configured. The services around it: `docs/advisor_and_bots.md`.*

The new local site (18xx.revys, the `rl18xx-next` branch of `~/workspace/18xx-next`) shows lichess-style
analysis of finished games: an eval graph, what the model would have played, and inaccuracies, mistakes
and blunders. The site owns access rules, its job queue and storage (`game_analyses`); the advisor
computes. This is the advisor's side: Contract C of the site's spec
(`18xx-next/docs/rl18xx-next/SPEC.md`), built from the design study of 2026-11-09 (its report:
`/tmp/claude-1000/analysis-design/DESIGN.md` at the time).

Code: `rl18xx/agent/advisor/analysis.py` (the analysis), `analysis_jobs.py` (queues and caches),
`app.py` (routes, token), `advisor.py` (the search lock, the packed search network); 1867 and 1822:
`titled_analysis.py`, `describe_titled.py` ("1867 and 1822" below).
Tests: `tests/agent/advisor/test_analysis.py`, `test_analysis_app.py`, `test_titled_analysis.py`.

## Running it

| Instance | How | Log |
|---|---|---|
| final, port 5012 | the frozen deployment `~/longrun/deploy/advisor-analysis-20261130b` (84866b8, since 2026-11-30) started by its own `scripts/launch/2026-11/advisor_next.sh --persist` (unit file `rl18xx-advisor-next`, enabled); switch / rollback `~/longrun/experiments/advisor_analysis_titles_20261130/switch.sh apply\|rollback` | `journalctl --user -u rl18xx-advisor-next` |
| dev, port 5022 | the same deployment, `switch.sh dev` (transient unit `rl18xx-advisor-dev`, its own cache dir `analysis-dev`) | `journalctl --user -u rl18xx-advisor-dev` |

Both use the 5002 service's models (`advisor_service.sh`) plus `--api-token-file
~/.config/18xx/next_advisor_token --require-token`; the site's `.env` has the same token as
`RL18XX_ADVISOR_TOKEN`. `--require-token` makes the token the only way into every `/api/*` route: these
instances serve the site's server, not the browser extension (an Origin header is easy to forge
outside a browser, and they listen on 0.0.0.0 so the site's containers reach them).
Finished analyses are kept in `--analysis-cache-dir` (default `~/.cache/rl18xx-advisor/analysis`, one
JSON file per result).

**CPU pinning.** Both run on the side-work cores 24-31,56-63 at nice 19 (the training runs use the
rest). The launch script pins with `taskset`, not systemd's `AllowedCPUs=`: this machine's user manager
delegates only the cpu, memory and pids cgroup controllers, so a user unit's `AllowedCPUs=` is silently
ignored. The script checks the pinning after starting and stops the unit if it didn't take; to check
by hand:

```
grep Cpus_allowed_list /proc/$(systemctl --user show rl18xx-advisor-next -p MainPID --value)/status
# Cpus_allowed_list:	24-31,56-63
ps -o ni= -p $(systemctl --user show rl18xx-advisor-next -p MainPID --value)   # 19
```

## API

With `--api-token-file F`, every `/api/analysis*` request needs `X-Advisor-Token: <F's contents>`
(401 otherwise). The token replaces the origin and host checks there, since the site's server asks from
a container, without an Origin, as `host.docker.internal`. `/api/health` also answers a token request.
Without a token file, these routes answer the extension's origins only. Errors are `{"error": str}`:
400 for a bad body, 422 (`"unsupported": true`) for a title, rule or player count the engines don't
support, 404 for an unknown job, 503 when the queue is full.

A game must look like the site's: players with an int or string `id`; every action an object with a
string `type` and an int `id` (a message may have none); an undo's `action_id` an int; `auto_actions` a
list of such actions. `action_id` and `readouts` must be JSON integers (not `3.5`, `true` or `"3"`).
Anything else is a 400 whose `error` starts with "Expected" (or names the field).

**Jobs that can disappear.**
- *Analyses* are kept: a result leaves memory (the last 16 stay) only once it is written to the disk
  cache; a result the cache couldn't write stays in memory. If a result's file is later gone or
  unreadable, `GET` answers `status: "error"` ("lost ... ask for it again") and the next `POST` of the
  same game runs it again (as it does for any failed job).
- *Think-longer searches* live in memory only: after an advisor restart, or once 64 newer searches
  have finished, `GET /api/analysis/think/<job>` answers **404 `{"error": ..., "lost": true}`**. A
  client must treat that as "ask again" (`POST /api/analysis/think` with the same body: a new job),
  not as a failed search. A queued or running search is never dropped except by a restart.

| Route | Body / answer |
|---|---|
| `POST /api/analysis` | `{game, depth: "standard" \| "deep"}` → 202 `{job, status, queue_position?}`. The job id is a digest of the game's id, players, optional rules and actions, the depth, the model labels and `ANALYSIS_VERSION`: the same request gives the same job, or its result straight from memory or disk. A failed job is retried when asked for again. |
| `GET /api/analysis/<job>` | `{job, status: queued \| running \| done \| error, progress 0..1, seconds, queue_position?, error?, result?}` |
| `POST /api/analysis/think` | `{game, action_id, readouts 200..3200}` → 202 `{job, status}`: a search at the position after site action `action_id` (0: the start) |
| `GET /api/analysis/think/<job>` | `{status, progress, result?: {readouts, win, moves: [{description, visits, share, q, action, index, price?}], system, action_id, mover, round, models, seconds}}` |
| `POST /api/analysis/eval` | `{game}` → 200 `{players, win, positions: [{before_action_id, action_id, auto_index?, win}], model, untested_player_count, engine_error}`: the display value net at every position, answered in the request (~1.5 s for a whole game, cached per position) |

Send the whole game: `action_id` selects the position (a game cut at `action_id` also works).

The analysis `result` (Contract C's RESULT, plus the extras marked +):

- `version`, `game_id`+, `depth`+, `models` (`policy`, `value`, `search_value`, `auction_policy`,
  `auction_value`), `readouts` (200), `thresholds`+ (pp), `players`, `finished`+,
  `untested_player_count`+, `engine_error`+, `warnings`+, `stats`+ (counts and seconds per stage).
- `positions`: every position the engine passed through, in order, then the final one:
  - `index`, `before_action_id`, `action_id`, `auto_index`+ / `programmed`+ (see below), `round`
    ("Auction", "Stock Round 3", "Operating Round 2.1"), `forced`, `final`+ (the last position);
  - `mover`: `seat`, `player_id` (site user id), `name`, `entity`, `entity_type`;
  - `win`: every seat's share from value_v2 (normalised; the result at the end);
  - `type`+ (the played action's type), `num_legal`+;
  - `played`: `description`, `probability`, `rank`, `value` (the mover's share one move deep), `price`+,
    `model_price`+ (the move is one of the model's top moves at another price: the move is its choice, the
    price isn't, so it isn't "its first choice" and doesn't count as agreement);
  - `best`: the policy's top 3: `description`, `probability`, `value`, `action` (site format, ready to
    show or replay), `index`+, `price`+, `played`+; then the move played when it isn't one of them (another
    price of one, or a move further down the list), with `played` and `top: false`;
  - `routes`+ (a run_routes position): `revenue` (the routes run, from the record) and `best_revenue` (the
    engine's routes there). The played description is "Run trains for $X", with "(the engine's routes earn
    $Y)" when they earn more: the engine's action space has one "run" move, so the position is forced;
  - `screen_loss`+ (pp), `search`+ (every verifying search, verdict or not: `readouts`, `played_q`,
    `best_q`, `loss` pp, `loss_se`, `played_visits`, `child_readouts`, `best`);
  - `verdict`: null or `{class, loss (pp), search: {readouts, played_q, best_q, best: {description, action}}}`.
- `summary`: per seat `decisions`, `inaccuracies`, `mistakes`, `blunders`, `avg_loss` (pp),
  `agreement`+ (share of moves that were the policy's top move, at its price), `accuracy`+ (100·e^(−k·loss), a 15 pp
  blunder scores 40).

## Positions and the site's action ids

The importer (`pretraining.filter_actions`) drops undone actions, messages and `program_*` actions,
flattens each action's `auto_actions` into entries of their own and renumbers everything.
`SiteGame` keeps each entry's source (site id and index in `auto_actions`). The site shows `?action=N`
as the game after every kept action with id ≤ N (Ruby's `process_to_action`). So:

- a position before a site action S has `action_id` = S and `before_action_id` = the move of the position
  before it (0 at the start; `label_cursors`). The kept actions between that move and S are ones our
  engine doesn't play (a pass the importer skips, `program_*`, `end_game`, a closing bankrupt): each of
  their cursors shows this position. (Until ANALYSIS_VERSION 2 it was the latest kept action before S, and
  the cursor at a move followed by such an action showed the position before that move: ~1% of cursors.)
- a position before S's programmed action j, after S's own move, is inside S: `before_action_id` =
  `action_id` = S, `auto_index` = j, `programmed`. The site has no URL for it (`?action=S` shows the game
  after all of S). The first programmed move of a `program_*` action, which has no move of its own in our
  engine, is the position the cursor before S shows: labelled like any other, and not `programmed`;
- the final position has `before_action_id` = the last move's site action and `action_id` null.
- "Think longer" (`think`) searches the position the analysis labels with its `action_id` (cursor):
  `Walker.position_before` replays past the entries our engine doesn't play, from the whole game.

**At cursor N the site shows the last position with `before_action_id` ≤ N; the moves that led
there are the positions with `action_id` = N.** It must be the *last*: several positions share a
`before_action_id` wherever an action carried programmed actions. Example (the end-game fixture,
`tests/fixtures/advisor/analysis_human_endgame.json`): index 27 is Player 2's programmed buy inside
action 30 (`before_action_id` 30, `action_id` 30, `auto_index` 0) and index 28 is Player 3 to move
(`before_action_id` 30, `action_id` 31). `?action=30` shows Player 3 to move: index 28. Choosing the
first (27) shows Player 2's position beside Player 3's board, and a think posted at `action_id` 30
searches Player 3's position. In a complete analysis a position with `auto_index` (and `programmed`) is
never the one a cursor shows (a later position always shares its `before_action_id`); a graph may still
plot it. The site's `position_index` (analysis-site, `assets/app/view/game/analysis/helpers.rb`) must
not step back to the first of a group.

`scripts/check_analysis_positions.py` checks this against the site's own engine in docker: at every
position the site can show, our engine's state (cash, shares, trains, privates, map, round) equals the
Ruby engine's just before the position's own move (`?action=<the latest kept action before it>`,
`SiteGame.before_action_id`). At the earlier cursors `label_cursors` gives it, Ruby's state can still
differ in what the action our engine doesn't play does there (the round ending, a home token): about 9 of
2,300 positions in the fixtures, which our engine did with the move before. 2026-11-09: 20 games (the local site's 9, the repo's
18xx.games fixtures, 8 raw 18xx.games exports with up to 128 programmed actions, undos and redos), every
position equal. The one difference is by design: a game ended with "end game" is over on the site but
not in our engines (they don't play it), so its final shares come from the site's `result` (keyed by
user id, or by name in older exports). The tests check five of those games against recorded Ruby digests
(`tests/fixtures/advisor/analysis_ruby_digests.json`).

## What is computed

Per position (streamed in batches of 32; the engine's position before every applied entry):

1. **Win**: value_v2 (`--value`), normalised.
2. At a **decision** (more than one legal move, or an open price): the play system's policy
   (`--play-policy`; `--play-auction-policy` in the private auction; at its training temperature, i.e.
   the search's priors) gives the played move's probability and rank and the top 3.
3. **Screen**: the top 3 and the played move are each applied to a copy, the forced moves after them
   played, and valued by the play system's value net (`--play-value`, `--play-auction-value` in the
   auction). Open prices: the price head's choice for the top moves, the played price for the played
   move (a played move with another price than the model's is a candidate of its own).
4. **Verify** where the screen loss (best candidate minus the played move, the mover's share) is ≥ 4 pp,
   or, at depth `deep`, at every decision but the "easy" ones (played = the policy's top move at ≥ 0.95
   and no open price): a 200-readout search with the play system of the position's phase. The played
   move's value is its root Q when the search visited it at least max(8, 10%) times; otherwise, or when
   its price differs from the search's, its own child is searched with 100 readouts.
5. **Verdict** from the searched loss only: inaccuracy / mistake / blunder at 4 / 8 / 15 pp.

Forced moves are never judged. A move whose entity's player isn't the one the engine has to move (a
company used out of turn) or that the policy can't name is shown but not judged.

Interactive searches ("think longer", the extension's Think harder, the bots' moves) hold the search
lock for their whole search and go first. Every model call and search of the analysis waits for them
before taking the lock (`Advisor.background_turn`), and so does its CPU work outside the lock: each
replayed entry, each position's encoding, each decision's child positions
(`Advisor.wait_for_interactive`). A running think has the cores and the GIL to itself, and costs at
most the analysis step already under way when it arrived.

## Speed (2026-11-09, CPU, 4 threads, the 8 side-work cores shared with other jobs, load ~18)

End to end through the dev instance (:5022; HTTP, queue, cache write included):

| Game | Site actions → positions → decisions | Searches (+ child searches) | Time | Verdicts (?! / ? / ??) |
|---|---|---|---|---|
| local #5, 4p (a + 3 bots) | 1022 → 931 → 807 | 42 (+13) | **49 s** | a 6/4/2; bots 1/0/0, 2/0/0, 0/0/0 |
| local #12, 6p (a + 5 bots) | 1116 → 1046 → 933 | 123 (+40) | **110 s** | a 5/16/7; bots 0/1/0, 2/0/0, 0/1/0, 0/0/0, 0/2/0 |
| 18xx.games 63457, 4p, 128 programmed actions | 797 → 713 → 645 | 53 (+18) | **53 s** | 1/0/0, 4/2/0, 4/1/0, 5/0/0 |
| local #5, depth `deep` | | 265 (+65) | **285 s** | a 16/6/2; bots 0/0/0, 2/0/0, 0/0/0 |

- Think longer: 200 readouts 0.8 s, 800 2.8-6 s depending on the position, 3200 13.4 s. Eval graph:
  1.2-1.5 s per whole game.
- Think longer while an analysis runs (game 12; 800 readouts at four positions of game 5, two runs):
  idle 4.6-5.0 / 2.8-2.9 / 5.3-6.1 / 2.9-3.0 s, during the analysis 4.5-4.8 / 2.9-3.2 / 5.9-6.1 /
  3.3-3.4 s: at most ~0.6 s more, the analysis step already under way. Before the analysis's replay
  and child positions yielded too, the review measured 5.6 s against 2.4-2.8 s idle.
- The advisor process: 1.8 GB RSS with the five models.
- A result is 0.7-1 MB of compact JSON (half of it the top-3 lists at every decision); gzip takes it
  to ~10%.
- The screen (value at every position, policy at every decision, ~2,200 one-move children) takes
  ~8 s per game; searches are the rest at ~0.8-1.5 s each.
- Batched evaluations send each distinct hex map once (`run_packed` with `map_index`): ~1.5x for a
  CPU forward of 8 states with 3 maps, 2-3.5x for 32 states. In the searches (`_PackedSearchNetwork`,
  which also passes the leaves' legal moves so the policy skips the tile-lay block where no lay is
  legal) the whole standard analysis of game 5 went from 79-82 s to 49-56 s (search 71-74 s → 41-47 s;
  two runs each, alternating); game 12 from 187 s to 110 s.
- Verdicts vary a little from run to run (game 5: 8-10 inaccuracies, 3-4 mistakes, 1-2 blunders over
  four runs, with or without the packed network): multi-threaded float reductions move near-ties in a
  200-readout tree, and losses near a threshold flip. A job's result is cached, so one request always
  gets the same answer.
- 6-player games: the model was trained on 4 players only (`untested_player_count`); their screens
  flag far more moves (123 searches against 42) and the human there gets many more verdicts.

## 1867 and 1822 (2026-11-30)

The same routes analyse finished 1867 and 1822 games (the site's `ANALYSIS_TITLES`; SPEC.md Contract C "Titles")
on the title-generic models the bots play (`titled_analysis.py`; `analysis_jobs` routes by the game's `title`: an
1830 game takes exactly the path above, with the same job ids and results). The result has the same keys plus
`title`, `policy_only` (false) and `capabilities` (`values`, `verdicts`, `think`).

- **Models** (`main.py advisor --title-policy / --title-search`, `advisor_next.sh`): the bots' policies (1867 u2000,
  1822 u300; priors at T 0.5) and their runs' critics, read on the **win head** (1867 u2000, 1822 u480) for the
  graph, the screen and the searches, so losses are win-share points as for 1830. The bots' 1867 search reads the
  score head; the verifying searches keep its other settings (c_puct 0.05, FPU 0.2, dedupe, 8 leaves per batch,
  `generic_search`) at 200 readouts, think longer at the readouts asked. Loaded on the first game of the title.
- **Is the critic good enough?** (`scripts/eval_generic_value.py`: the win head on human games, all held out for a
  PG critic, which trains on self-play only.) 1822 u480 on 196 games (21k positions): CE 0.848 against the
  equal-odds 1.386, the winner the argmax 63% of the time; CE by fifths of the game 1.31 / 1.07 / 0.82 / 0.61 /
  0.43 (u300: 0.867 overall). 1867 u2000 on 116 games: 0.786 against 1.335, 66%; 1.36 / 1.12 / 0.85 / 0.45 / 0.14.
  As good as 1867's through mid-game, weaker only at the end: full analysis for both (no title is policy only).
- **Following the game** is the bots' (`titled.TitledGame`): Ruby's filtered stream (`ruby_filtered_actions`: undo
  / redo, each kept action then its recorded auto actions; messages, `program_*`, `end_game`, `log` dropped), Ruby's
  seed, the site's seat order, the optional rules canonical. Each entry keeps its site id and auto index
  (`ruby_filtered_with_sources`), so positions carry the same `before_action_id` / `action_id` / `auto_index` and
  cursor labels (`label_cursors`) as 1830's. Every entry is a position (no importer substitutions here).
- **The played move** is matched to a legal move as the title's human-game importer matches it (`importer.match`).
  A move outside the cross-player policy's moves (a merger or purchase across players, which the bots never make)
  is shown as "... (a move across players, which the model doesn't play)", never judged. The mover is the player
  behind the action's entity, else (1867's minor placing its home token before anyone owns it) the player the
  engine waits for; a move is judged only when that is the encoder's mover (the player the search backs up).
- **Descriptions** (`describe_titled.py`) in the title's money (£ for 1822): bids on privates, minors and
  concessions (1822's bid boxes), pars, shares bought (from the IPO, the market, a player), sold, issued and
  redeemed, tiles, tokens (a private's for its corporation), destination tokens, runs, dividends, trains (from the
  depot or a corporation, upgrades, trade-ins), mergers and conversions (1867), acquisitions of minors and
  privates (1822, with the payment choice), nationalisation, the P9 double-cash choice, the tax haven.
- **Rounds**: "Stock Round N", "Operating Round T.R", "Auction" (1867's private auction), "Merger Round" (1867),
  "Choices Round" (1822).
- **Refusals** (422, `reason`): `unsupported_title` (a title without `--title-policy`: 1817, 1846, 1822CA, ...),
  `unsupported_rules` (1867 with any optional rule; 1822 with a rule outside its four), `unsupported_players`
  (outside 3-6 for 1867, 2-6 for 1822; results for a count the run never played carry `untested_player_count`).
  A title given `--title-policy` without `--title-search` is policy only (Contract C "Policy-only results": no
  `win`, `value`, `verdict`, `summary`; eval and think refused with `reason: policy_only`); none is today.
- **Think longer** refuses the last position of a game the site ended with "end game" (our engine doesn't play it,
  so the game isn't over there).

Speed (the side-work cores at nice 19, the machine at load 50-80). The searches are nearly all of it, so the
verifying searches of a batch run in lockstep (`LOCKSTEP_TREES` 8 trees per network request, a round at a time
under the search lock, so a think waits at most one round) and the critic's forwards are value-only: the 221-action
1867 fixture went from 332 s to 84 s (31 searches + 18 child searches), the first 420 actions of the 4-human 1822
fixture (110 + 51) from 1126 s to 630 s. Games with bots need far fewer searches (a bot's move rarely screens 4 pp
below the model's). Think longer, one search: 1867 ~4 / 13 / 25 / 50 s at 200 / 800 / 1600 / 3200 readouts, 1822
~6 / 18 s at 200 / 800 outside a unit (1830: 0.8 / 3-6 / 13 s). The eval graph of a whole game: ~4 s (1867, 737
positions) to ~17 s (1822, 1,197 positions), cached per position (an analysis fills the cache).

**Threads.** Inside a systemd unit on the shared cores, OpenMP's default spin-waiting threads starved each other:
the same 200-readout 1822 search took 93 s at 4 threads against 5.7 s run from a shell. With
`OMP_WAIT_POLICY=PASSIVE` it took 18.6 s at 4 threads, 11.7 s at 2, 12.7 s at 1 (800 readouts: 54 / 39 / 50 s); the
1830 end-game fixture's whole analysis 194 s (4, spinning) against 137 s (2, passive). `advisor_next.sh` runs 2
passive threads (`THREADS`). The bots' units (`rl18xx-bot-backend*`, 4 spinning threads, searched 1867) may lose
the same way: not changed here.

**Served** since 2026-11-30 16:57 on production :5012 (the user's OK) and dev :5022, both from
`advisor-analysis-20261130b` (84866b8: `played.rank` is the move's place in `best`'s order, so a move tied with the
moves listed above it, often all at probability 0, ranks below them; before, it took their rank, in 1830 too).
The 1830 flags, models and cache dir are as before; results cached before the fix keep the old rank.

## The auction "Think harder" fix

`/api/think` searched every position with the advice search: from the private auction that is the
supervised auction policy with lr1's value, which recommended "Bid $320 on the B&O" for a first-round
pass. Searches now use the play system of the position's phase (`search_system`): from an auction
position `--play-auction-policy` / `--play-auction-value` (gen4 + its critic, what the bots play), the
main play system elsewhere. Analysis verifications and think longer use the same rule.
