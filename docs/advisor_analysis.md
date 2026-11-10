# The advisor's game analysis (`/api/analysis*`)

The new local site (18xx.revys, the `rl18xx-next` branch of `~/workspace/18xx-next`) shows lichess-style
analysis of finished games: an eval graph, what the model would have played, and inaccuracies, mistakes
and blunders. The site owns access rules, its job queue and storage (`game_analyses`); the advisor
computes. This is the advisor's side: Contract C of the site's spec
(`18xx-next/docs/rl18xx-next/SPEC.md`), built from the design study of 2026-11-09 (its report:
`/tmp/claude-1000/analysis-design/DESIGN.md` at the time).

Code: `rl18xx/agent/advisor/analysis.py` (the analysis), `analysis_jobs.py` (queues and caches),
`app.py` (routes, token), `advisor.py` (the search lock, the packed search network).
Tests: `tests/agent/advisor/test_analysis.py`, `test_analysis_app.py`.

## Running it

| Instance | How | Log |
|---|---|---|
| final, port 5012 | `scripts/launch/2026-11/advisor_next.sh` (systemd user unit `rl18xx-advisor-next`) | `journalctl --user -u rl18xx-advisor-next` |
| dev, port 5022 | the same flags from the `analysis` worktree, `setsid nohup` (`/tmp/claude-1000/advisor-next/start_5022.sh`) | `/tmp/claude-1000/advisor-5022.log` |

Both use the 5002 service's models (`advisor_service.sh`) plus `--api-token-file
~/.config/18xx/next_advisor_token --require-token`; the site's `.env` has the same token as
`RL18XX_ADVISOR_TOKEN`. `--require-token` makes the token the only way into every `/api/*` route: these
instances serve the site's server, not the browser extension (an Origin header is easy to forge
outside a browser, and they listen on 0.0.0.0 so the site's containers reach them).
Finished analyses are kept in `--analysis-cache-dir` (default `~/.cache/rl18xx-advisor/analysis`, one
JSON file per result).

## API

With `--api-token-file F`, every `/api/analysis*` request needs `X-Advisor-Token: <F's contents>`
(401 otherwise). The token replaces the origin and host checks there, since the site's server asks from
a container, without an Origin, as `host.docker.internal`. `/api/health` also answers a token request.
Without a token file, these routes answer the extension's origins only. Errors are `{"error": str}`:
400 for a bad body, 422 (`"unsupported": true`) for a title, rule or player count the engines don't
support, 404 for an unknown job, 503 when the queue is full.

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
  - `played`: `description`, `probability`, `rank`, `value` (the mover's share one move deep), `price`+;
  - `best`: the policy's top 3: `description`, `probability`, `value`, `action` (site format, ready to
    show or replay), `index`+, `price`+, `played`+;
  - `screen_loss`+ (pp), `search`+ (every verifying search, verdict or not: `readouts`, `played_q`,
    `best_q`, `loss` pp, `loss_se`, `played_visits`, `child_readouts`, `best`);
  - `verdict`: null or `{class, loss (pp), search: {readouts, played_q, best_q, best: {description, action}}}`.
- `summary`: per seat `decisions`, `inaccuracies`, `mistakes`, `blunders`, `avg_loss` (pp),
  `agreement`+ (share of moves that were the policy's top move), `accuracy`+ (100·e^(−k·loss), a 15 pp
  blunder scores 40).

## Positions and the site's action ids

The importer (`pretraining.filter_actions`) drops undone actions, messages and `program_*` actions,
flattens each action's `auto_actions` into entries of their own and renumbers everything.
`SiteGame` keeps each entry's source (site id and index in `auto_actions`). The site shows `?action=N`
as the game after every kept action with id ≤ N (Ruby's `process_to_action`). So:

- a position before a site action S has `before_action_id` = the latest kept action before S (0 at the
  start) and `action_id` = S;
- a position before S's programmed action j is inside S: `before_action_id` = `action_id` = S,
  `auto_index` = j. The site has no URL for it (`?action=S` shows the game after all of S);
- the final position has `before_action_id` = the last kept action and `action_id` null.

**At cursor N the site shows the last position with `before_action_id` ≤ N; the moves that led
there are the positions with `action_id` = N.**

`scripts/check_analysis_positions.py` checks this against the site's own engine in docker: at every
position the site can show, our engine's state (cash, shares, trains, privates, map, round) equals the
Ruby engine's at `?action=before_action_id`. 2026-11-09: 20 games (the local site's 9, the repo's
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

Between steps and before every search the analysis waits for interactive searches
(`Advisor.background_turn`): "think longer", the extension's Think harder and the bots' moves hold the
search lock for their whole search and go first.

## Speed (2026-11-09, CPU, 4 threads, the 8 side-work cores shared with other jobs, load ~18)

End to end through the dev instance (:5022; HTTP, queue, cache write included):

| Game | Site actions → positions → decisions | Searches (+ child searches) | Time | Verdicts (?! / ? / ??) |
|---|---|---|---|---|
| local #5, 4p (a + 3 bots) | 1022 → 931 → 807 | 42 (+13) | **49 s** | a 6/4/2; bots 1/0/0, 2/0/0, 0/0/0 |
| local #12, 6p (a + 5 bots) | 1116 → 1046 → 933 | 123 (+40) | **110 s** | a 5/16/7; bots 0/1/0, 2/0/0, 0/1/0, 0/0/0, 0/2/0 |
| 18xx.games 63457, 4p, 128 programmed actions | 797 → 713 → 645 | 53 (+18) | **53 s** | 1/0/0, 4/2/0, 4/1/0, 5/0/0 |
| local #5, depth `deep` | | 265 (+65) | **285 s** | a 16/6/2; bots 0/0/0, 2/0/0, 0/0/0 |

- Think longer: 200 readouts 0.8 s, 800 2.4-2.8 s, 3200 13.4 s; 800 while an analysis runs: 4.7 s
  (it waits for one analysis step at most). Eval graph: 1.2-1.5 s per whole game.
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

## The auction "Think harder" fix

`/api/think` searched every position with the advice search: from the private auction that is the
supervised auction policy with lr1's value, which recommended "Bid $320 on the B&O" for a first-round
pass. Searches now use the play system of the position's phase (`search_system`): from an auction
position `--play-auction-policy` / `--play-auction-value` (gen4 + its critic, what the bots play), the
main play system elsewhere. Analysis verifications and think longer use the same rule.
