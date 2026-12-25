# The advisor and the bots

*Living document (2026-12-25): what serves the models to people, how it plays, how to change it. The pieces it is built
from: `rl18xx/agent/advisor/`, `extension/`, the local site's own repository (`~/workspace/18xx-next`, its docs under
`docs/rl18xx-next/`). Details per title: `docs/rl_model.md` ("Serving generic checkpoints" and the title sections);
the game analysis: `docs/advisor_analysis.md`; which checkpoint came when and why: `docs/training_runs_2026_12.md`.*

## What runs today

All on the workstation, as systemd user services, on the CPU (4 threads for the bots), each from a frozen deployment
under `/home/revys/longrun/deploy/`. Ask a service what it plays:

```bash
curl -s -H 'Origin: chrome-extension://abcdefghijklmnop' http://127.0.0.1:5004/api/health
```

| Port | Unit | What | Deployment |
|---|---|---|---|
| 5004 | `rl18xx-bot-backend` | bot seats on the **production** site (:9292, 18xx.revys.net); admin page `/admin` | advisor-20261225 |
| 5014 | `rl18xx-bot-backend-next` | bot seats on the **dev** site (:9301) | advisor-20261225 |
| 5002 | `rl18xx-advisor` | the browser extension (advice, hotseat play), 1830 only | advisor-20261119 |
| 5012 | `rl18xx-advisor-next` | the production site's game analysis (1830, 1867, 1822; token required) | advisor-analysis-20261130b |
| 5022 | `rl18xx-advisor-dev` | the dev site's analysis | advisor-analysis-20261130b |

**After a reboot only :5012 comes back.** The others are transient units with `Restart=no`; so are the training units.
Restart a bot service with the newest `switch.sh` (below). Two model files the services load live outside the main
checkout: the lr1 work dir `/home/revys/longrun/work/lr1/` and value_v2 in the worktree
`.claude/worktrees/gpu-experiments-training-93d287/` -- don't remove either.

### Which model plays which title (both bot services, 2026-12-25)

| Title | Players | Model | How it moves |
|---|---|---|---|
| 1830 | 2-6 | gen6 u2400 + its critic (legacy network) | searched: 400 readouts, the critic's placement-score head, priors at T 1.0; also in the private auction |
| 1867 | 3-6 | `gpg1867_a4_20261122` u2000 + critic 2000 | searched: `#score@400/0.05:mean=0.2,dedupe,par=8,ptemp=0.5` (FPU 0.2), ~4-5 s a move |
| 1822 | 2-6 | `gpg1822_a4_20261127` u800 | policy-only, T 0.5; its four optional rules |
| 1822CA | 3-6 | `gpg1822CA_a4_20261203` u1000 | policy-only, T 0.5; base rules (`small_mail_one_per_train` followed) |
| 1822PNW | 3-5 | `gpg1822PNW_a4_20261217` u700 | policy-only, T 0.5; base rules |
| 1846 | 3-5 | `gpg1846_20261217` u1400 | policy-only, T 0.5; base rules |
| 1871 | 3-4 | `gpg1871_20261217` u1000 | policy-only, T 0.5; the code's rules |

1822MX has no PG run and 1817 no RL at all: no bots. The advice (top moves, win estimates) is 1830-only: policy gen6
u2400, SL ckpt 10 for the auction's advice, win estimates from value_v2 (value checkpoint 26; value_v3 is worse on human
games).

**How good they are**: every score in these docs is bot against bot. Against people the user finds several of the bots
weak, and 1867's policy-only bots as good as its searched ones (2026-12-19); judge a change by games against people.

### Changing what plays

- **Standing decisions.** The 1830 bots stay on gen6 until the user is happy with the 1830 model as a whole
  (2026-11-25), not when a candidate wins its match. A bot's checkpoint is swapped with the user's OK. Adding a title's
  bots to the site as they become available needs no further OK (the user, 2026-12-25). Changes to :5012 need the user's
  OK.
- **A switch** is a directory `~/longrun/experiments/bots_<what>_<date>/` with `switch.sh save|new|apply|rollback
  <unit>`: it rebuilds the unit's command line from the one saved before the switch and waits for `/api/health`. Dev
  first, then production. The newest is `bots_1871pnw_20261225`; the earlier ones, with what each changed, are in
  `docs/training_runs_2026_12.md` "The bots" and `docs/rl_model.md`.
- **Checkpoints** are copied to `/home/revys/longrun/work/bots/<run>/{learner,critic}/<u>.pth` with the run's
  `config.json` beside them (it gives the bots' temperature).
- **A new deployment**: `bash scripts/longrun/deploy.sh create <tag> /home/revys/longrun/deploy/advisor-<date> --cpus
  24-31,56-63` from a tagged commit; its engine-rs should match what the site pins.
- `scripts/launch/2026-11/advisor_service.sh` (:5002) still names gen4 + lr1's value v4; the running service was
  switched to gen6 afterwards (`~/longrun/experiments/gen6_20261110/swap_*.sh`).
  `scripts/launch/2026-11/bridge/swap_bots_generic.sh` moves the 1830 seats to a generic checkpoint (dry run unless
  `--apply`; never applied).

## The advisor backend (`main.py advisor`)

Flask on 127.0.0.1 (`--host 0.0.0.0` serves the LAN; the extension then needs the backend URL and its optional host
permission). It answers extension origins only and never contacts 18xx.games. It follows each game incrementally in the
Rust engine (`live_game.py`: `pretraining.filter_actions` + `replay_human_action`, the human importer with its
training-data drop rules off; an undo rebuilds) and answers win estimates, the policy's top-5 moves with prices, the
model's probability for the last moves, and an optional search (`advisor.py`, `describe.py`). It also follows hotseat
games (the site keeps those in the browser's localStorage) and the site's history view (`?action=N`). Test game:
`tests/fixtures/advisor/game_1830_4p.json` (`scripts/make_advisor_fixture.py`, no human data).

`--play-policy`, `--play-value`, `--play-auction-policy`, `--play-auction-value` choose the networks of the seats it
plays (the auction ones for searches from the private auction, where lr1's value and the SL policy alone bid absurdly).
Each takes `generic:<path>` (a title-generic 1830 checkpoint, searched through `game_network.GameNetwork`), and
`--play-mode policy [--play-temperature T]` plays the policy's own move without a search. Every decision is otherwise
searched, one position at a time under the advisor's search lock.

**1830's differences from the site.** Where our 1830 skips a purchase step the site still offers (trains and privates of
other players), the model plays the site's implicit pass for its seats, also when our engine has already ended the game
(the last operating round's last company; 2026-11-25). A human's cross-player purchase can't be followed: the bots stop.
G19's preprinted cities are swapped between the engines in both directions (`swap_city_refs`). The model's seats move
under the rule against train shuffling (`autoplay.bot_position`: the search's copy of the position has it on); the
followed game, the advice and the human seats keep the real rules.

## The browser extension (`extension/`) and hotseat play

Manifest V3, Chrome + Firefox; install steps and options in `extension/README.md`. A panel over 18xx.games' game page
reads the game from the site (`/api/game/<id>`, same origin, at most every 10 s) and shows the backend's view. Read-only
in live games: the user makes the moves. In a **hotseat** game the model can play chosen seats (`autoplay.py`,
`extension/src/{autoplay,bridge}.js`): a page bridge in the site's own JS world asks the site's engine who it waits for,
runs each move through it before storing it, and shows it through the site's popstate handler.

The **Playwright live bot** (`extension/bot/`, `scripts/launch/2026-10/live_bot.sh`), which played 18xx.games in a
headless browser, is superseded by the connectors below.

## The bot hub (`--bots`, `bot_hub.py`)

One connector thread per site, switched on and off on the password-protected admin page `/admin` (`admin.py`: the games,
the running search, request counts, an event log; settings in `~/.config/18xx/bot_hub.json`, password in
`~/.config/18xx/bot_admin_password`).

- **The local site** (`site_bots.py`, `/api/bot`, key `BOT_API_TOKEN` = `~/.config/18xx/local_site_bot_token`): the
  site's own fork of tobymao/18xx, in production at :9292 and in dev at :9301, where a table can be given bot players.
  Its settings `BOT_TITLES` name the titles offered with bots.
- **18xx.games** (`public_bots.py`, 1830 only): the bot accounts' cookies from `~/.config/18xx/bots/*.token`; who acts
  and a move's auto actions come from the LOCAL site's Ruby engine (`POST /api/bot/engine`). An exception to "never the
  public site", at the user's request, for games with friends who know the seat is a bot. **Switched off since
  2026-11-12**: 18xx.games blocked this machine's address again within a minute of the bot being switched on. Never
  route the bots around the block. If it is ever used again: at most one request a second (one paced queue, 2 s apart by
  default, pausing 2-30 min when the site stops answering), and a move that got no answer is never resent -- take a
  fresh look, the server numbers moves itself.

### Titles other than 1830 (`titled.py`)

`--title-policy <title>=<generic checkpoint>[@T]` makes the local site's connector play the title's bot seats with the
policy's own move, sampled at the run's `learner_temperature`; `--title-search <title>=<critic>[#head][@readouts]
[/c_puct][:options]` searches each decision instead (1867 and the 1822 family; not 1846 or 1871, whose moves the tree
doesn't know, and searching 1846's blind draft would need determinization). The module docstring is the specification.
In short:

- The game is followed in the Rust engine as Ruby loads it (`ruby_filtered_actions`, Ruby's seed). The bots move by the
  title's own-trades rules, so they pass or decline cross-player purchases and mergers.
- The site's view and our engine must agree on who acts; otherwise the bots stop with the reason. A refused move is
  never turned into a pass. A chosen purchase from another player stops them.
- 1867: two Ruby dead ends are avoided as the wire fuzzer does. 1822 family: Ruby's dead ends stop them; a run is posted
  with `"subsidy": 0` and the site computes it.
- 1846: the blind draft's pick is logged only as "chooses a company"; a receivership corporation's discard, which the
  site offers to every player, is decided for `rl_mover`'s seat only (left alone when that is a human). The site's
  `first_ed`, `second_ed_co` and `issue_until_dividends` are refused with the reason.
- 1871: the Union Bank's turns (the site view's player -1) are played by its company's owner; no track on N18 while
  another player owns the open Vernon River Bridge, whose permission a bot can't ask; `pdf_*` rules are refused.

Tests: `tests/agent/advisor/test_titled*.py`, on Ruby fixtures and on games made through the site's own engine
(`scripts/make_1846_bot_fixtures.py`).

## The site

The local site (18xx.revys.net) decides moves on engine-rs itself for 1830, 1867, 1822, 1822CA, 1822PNW, 1817, 1846 and
1871 (1822PNW since 2026-12-25; the others by 2026-12-01), with Ruby checking each move; 1817 is for people only. The
engine side is `engine-rs/src/site/` (`docs/SITE_ENGINE_RS*.md`), the site's side
`~/workspace/18xx-next/docs/rl18xx-next/` (`ENGINE_RS.md`, `DEPLOY.md`). Another session works on it. A rules change
here reaches players only when the site re-pins engine-rs and the bot services get a deployment with the same engine: do
the two together.

The first local site (`~/workspace/18xx-local`, until mid-November) had an Engine panel on its game
page, fed by :5002 (`--web-site-port 9292`). It went with that site: the current one shows no engine output during a
game, only analyses of finished ones.
