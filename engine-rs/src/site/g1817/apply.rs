//! One engine action of a 1817 game (docs/SITE_ENGINE_RS_1817.md): the site's JSON in Ruby's terms, processed by
//! 1817's step machine, and around it the records Ruby keeps that the engine doesn't (operating history with its
//! revenue and kind, the players' values at each round's end, the programs a round change drops), the turn in
//! progress, the companies' order and the share holders' order, the Programmer's history, the last runs and lays,
//! and the log.

use super::super::game::{program_disabled, RunRecord, SiteGame};
use super::super::json::action_from_json;
use crate::actions::{Action, DividendKind, GameError};
use crate::entities::EntityId;
use crate::g1817::{RoundKind, Step};
use serde_json::Value;

fn atype(a: &Value) -> &str {
    a.get("type").and_then(Value::as_str).unwrap_or("")
}

/// The round and turn identity (Ruby calls `next_turn!` when the round or its entity index changes).
#[derive(Clone, Debug, PartialEq)]
pub struct TurnKey {
    pub kind: RoundKind,
    pub turn: u32,
    pub round_num: u8,
    pub entity_index: usize,
}

pub fn turn_key(g: &SiteGame) -> TurnKey {
    let r = g.game.r17();
    TurnKey { kind: r.kind, turn: g.game.turn, round_num: r.round_num, entity_index: r.entity_index }
}

/// What the records need from the position before an action.
pub struct Before {
    pub key: TurnKey,
    pub stock_turn: Option<(u32, Vec<u32>, usize)>,
    pub step: String,
    /// The operating corporation whose dividend hasn't run yet this turn, with the revenue its run holds and whether
    /// it ran trains
    pub div_pending: Option<(String, i32, bool)>,
    /// The corporations started (Ruby `ipoed`): a reset one's history goes (`reset_corporation`: a new object)
    pub started: Vec<String>,
    /// The stock round's auction winner before (a won auction pars the corporation: the Programmer's history)
    pub winning: Option<(u32, String)>,
    pub finished: bool,
}

/// The operating corporation whose dividend is still ahead in its turn (the Dividend step not passed), its run's
/// revenue and whether it ran.
fn div_pending(g: &SiteGame) -> Option<(String, i32, bool)> {
    let game = &g.game;
    let r = game.r17();
    if r.kind != RoundKind::Operating {
        return None;
    }
    let corp = game.g1817_or_entity()?;
    let di = r.step_index(Step::Dividend)?;
    if r.passed[di] {
        return None;
    }
    let ran = !game.or17().routes.is_empty();
    Some((corp, game.g1817_total_revenue(), ran))
}

pub fn before(g: &SiteGame) -> Before {
    let game = &g.game;
    let st = game.g17();
    Before {
        key: turn_key(g),
        stock_turn: super::super::programs::stock_turn(g),
        step: super::active(game).map(|(_, s, _)| super::step_class(s)).unwrap_or_default(),
        div_pending: div_pending(g),
        started: st.corps.iter().filter(|(_, c)| c.ipoed).map(|(s, _)| s.clone()).collect(),
        winning: (st.round.kind == RoundKind::Stock).then(|| st.round.stock.winning_bid.as_ref().map(|w| (w.player, w.corp.clone()))).flatten(),
        finished: game.finished,
    }
}

/// Process one engine action (the site's JSON) and keep the records.
pub fn apply_engine(g: &mut SiteGame, a: &Value) -> Result<(), GameError> {
    let action = action_from_json(a)?;
    let b = before(g);
    let log_before = g.site_log.then(|| super::log::before(g, a));
    let tr_before = (g.game.turn, g.game.r17().round_num);
    // (the corporation a lay is made for, on the position before: a private that closes on use has no owner after)
    let lay_corp = match &action {
        Action::LayTile { entity_id, .. } => Some(g.operator_of(entity_id)),
        _ => None,
    };
    g.game.process_action_internal(&action)?;
    g.engine_count += 1;
    records(g, &b, a, &action);
    // the turn in progress (Ruby's round.current_actions), move by move, auto actions included
    let advanced = turn_key(g) != b.key;
    if advanced {
        g.turn_advanced = true;
        g.turn_actions.clear();
        g.turn_steps.clear();
    } else {
        g.turn_actions.push(a.clone());
        g.turn_steps.push(b.step.clone());
    }
    companies_moved(g);
    // the Programmer's history (Ruby's players_history): a won auction pars the corporation for its winner
    // (BuySellParShares#win_bid's process_par, an action with the id of the move that settled it)
    let hist_player = super::super::authority::entity_player(g, a).flatten();
    let won = {
        let st = g.game.g17();
        let now = (st.round.kind == RoundKind::Stock).then(|| st.round.stock.winning_bid.as_ref().map(|w| (w.player, w.corp.clone()))).flatten();
        // (the winner's corporation started by this move: its winning bid is new, or already settled within it)
        match (&b.winning, now) {
            (None, Some(w)) => Some(w),
            // an auction settled and the corporation parred and sized within this one move: by a bid or a pass, or by
            // a corporate action of the bidder whose turn it was (a redemption or a loan for their corporation passes
            // them out of the auction: Ruby's "<player> passes on <corp>" in the same move)
            (None, None) if b.key.kind == RoundKind::Stock => {
                g.game.g17().corps.iter().find(|(s, c)| c.ipoed && !b.started.contains(s)).and_then(|(s, _)| super::corp_owner(&g.game, s).map(|p| (p, s.clone())))
            }
            _ => None,
        }
    };
    super::super::programs::observe(g, b.stock_turn.clone(), a, hist_player, won, advanced, false);
    match &action {
        Action::LayTile { hex_id, entity_id, .. } => {
            let corp = lay_corp.clone().unwrap_or_else(|| g.operator_of(entity_id));
            let (lt, lr) = tr_before;
            let list = g.laid_hexes.entry(corp).or_default();
            if list.last().is_none_or(|e| (e.0, e.1) != (lt, lr)) {
                list.push((lt, lr, Vec::new()));
                if list.len() > 4 {
                    list.remove(0);
                }
            }
            if let Some(e) = list.last_mut() {
                e.2.push(hex_id.clone());
            }
        }
        Action::RunRoutes { entity_id, .. } => {
            let routes = a.get("routes").and_then(Value::as_array).cloned().unwrap_or_default();
            g.last_runs.insert(entity_id.clone(), RunRecord { routes, turn: tr_before.0, round: tr_before.1 });
        }
        _ => {}
    }
    if let Some(lb) = log_before {
        for l in super::log::explain(g, &lb, a, &action) {
            g.log_push(l);
        }
    }
    if !b.finished && g.game.finished {
        g.log_game_over();
    }
    Ok(())
}

/// Ruby's operating round after an action the engine doesn't process (a chat message, a log line, a program, the
/// manual end): Ruby's round processes every action, and `G1817::Round::Operating#after_process` first sets
/// `@cash_crisis_player` to the player of the corporation up (`@entities[@entity_index].player`: where a cash crisis
/// starts looking). The rest of it does nothing at such a position (the interest is paid once a turn, by the action that
/// passed BuyTrain; a corporation up always has an active step; `Round::Operating#after_process` returns at a message,
/// or while a step is active for a corporation with a president), so only that is mirrored here. Called before the
/// action's own auto actions, as Ruby's `process_action` runs them after it.
pub fn after_free_action(g: &mut SiteGame) {
    let game = &mut g.game;
    if game.g1817.is_none() {
        return;
    }
    if let Some(corp) = game.g1817_or_entity() {
        let player = game.g1817_corp_player(&corp);
        game.or17m().cash_crisis_player = player;
    }
}

/// Ruby's `disable?` of a program in a round of 1817 (`Engine::Action::Program*`): buy shares only in a stock round,
/// a share pass in a stock round unless indefinite, a merger pass in a merger round (Ruby `round.merger?`: the
/// merger-and-conversion and the acquisition rounds).
pub fn program_disabled_1817(p: &Value, kind: RoundKind) -> bool {
    let t = atype(p);
    match t {
        "program_merger_pass" => !matches!(kind, RoundKind::Merger | RoundKind::Acquisition),
        _ => program_disabled(p, super::short_of(kind)),
    }
}

/// The rounds one move went through (each `transition_to_next_round!`): the round kinds from the one before to the
/// one after, in 1817's cycle (auction, stock, then each operating round followed by its merger and acquisition
/// rounds), each with its turn and number. The first is the round before.
fn rounds_between(g: &SiteGame, from: &TurnKey, to: &TurnKey) -> Vec<(RoundKind, u32, u8)> {
    let mut out = vec![(from.kind, from.turn, from.round_num)];
    let (mut kind, mut turn, mut num) = (from.kind, from.turn, from.round_num);
    let ors = g.game.g17().operating_rounds;
    for _ in 0..64 {
        if (kind, turn, num) == (to.kind, to.turn, to.round_num) {
            break;
        }
        (kind, turn, num) = match kind {
            RoundKind::Auction => (RoundKind::Stock, turn, 1),
            RoundKind::Stock => (RoundKind::Operating, turn, 1),
            RoundKind::Operating => (RoundKind::Merger, turn, num),
            RoundKind::Merger => (RoundKind::Acquisition, turn, num),
            RoundKind::Acquisition => {
                if to.turn > turn || num >= ors.max(1) {
                    (RoundKind::Stock, turn + 1, 1)
                } else {
                    (RoundKind::Operating, turn, num + 1)
                }
            }
        };
        out.push((kind, turn, num));
    }
    out
}

/// Ruby's records around one action: an operating history entry for the corporation whose dividend ran
/// (`process_dividend`: its run's revenue, the action's kind; `Dividend#skip!`'s withhold of a corporation that ran
/// nothing), a reset corporation's history gone, the players' values when a round finishes (`store_player_info`: at
/// each transition and at the end) and the programs a new round drops (`check_programmed_actions`).
fn records(g: &mut SiteGame, b: &Before, raw: &Value, action: &Action) {
    // the dividend: its corporation's turn moved on, or its Dividend step passed in this move
    if let Some((corp, rev_before, ran_before)) = &b.div_pending {
        let still = div_pending(g).is_some_and(|(c, _, _)| &c == corp) && turn_key(g).kind == RoundKind::Operating
            && (g.game.turn, g.game.r17().round_num) == (b.key.turn, b.key.round_num);
        let alive = super::started(&g.game, corp);
        if !still && alive {
            let (revenue, ran, kind) = match action {
                Action::RunRoutes { entity_id, routes, .. } if entity_id == corp => {
                    // the run itself, its dividend skipped (no revenue: withheld)
                    let prices = g.last_run_prices.as_ref().filter(|(id, _)| Some(*id) == raw.get("id").and_then(Value::as_i64)).map(|(_, p)| p.clone());
                    let total: i32 = routes
                        .iter()
                        .enumerate()
                        .map(|(k, r)| r.revenue.unwrap_or_else(|| prices.as_ref().and_then(|p| p.get(k)).copied().unwrap_or(0)))
                        .sum();
                    (total, !routes.is_empty(), "withhold")
                }
                Action::Dividend { entity_id, kind } if entity_id == corp => {
                    let k = match kind {
                        DividendKind::Payout => "payout",
                        DividendKind::Half => "half",
                        DividendKind::Withhold => "withhold",
                    };
                    (*rev_before, *ran_before, k)
                }
                _ => (*rev_before, *ran_before, "withhold"),
            };
            g.game.site_note_operated_at(corp, b.key.turn, b.key.round_num, revenue, kind, !ran && revenue == 0);
        }
    }
    // a corporation whose turn began in this move with its dividend already skipped (a corporation without trains
    // starts its turn at BuyTrain: Ruby's skip_steps runs `Dividend#skip!`, a withhold of nothing, as the turn starts)
    if turn_key(g) != b.key {
        if let Some(corp) = g.game.g1817_or_entity() {
            let r = g.game.r17();
            let skipped = r.step_index(Step::Dividend).is_some_and(|di| r.passed[di]);
            let other = b.div_pending.as_ref().map_or(true, |(c, _, _)| c != &corp);
            if skipped && other && super::started(&g.game, &corp) {
                let (turn, num) = (g.game.turn, g.game.r17().round_num);
                g.game.site_note_operated_at(&corp, turn, num, 0, "withhold", true);
            }
        }
    }
    // a corporation reset (liquidated, acquired, or its merger partner): Ruby's new object has no history
    for sym in &b.started {
        if !super::started(&g.game, sym) {
            g.game.site_forget_operated(sym);
            g.last_runs.remove(sym);
        }
    }
    let after = turn_key(g);
    let round_changed = (after.kind, after.turn, after.round_num) != (b.key.kind, b.key.turn, b.key.round_num);
    let ended = !b.finished && g.game.finished;
    if !(round_changed || ended) {
        return;
    }
    let path = if round_changed { rounds_between(g, &b.key, &after) } else { vec![(b.key.kind, b.key.turn, b.key.round_num)] };
    let values: Vec<(u32, i32)> = g.game.players.iter().map(|p| (g.site_id(p.id), g.game.g1817_player_value(p.id))).collect();
    // every round that finished: each but the last of the path, and the last too when the move ended the game
    let finished_rounds = if ended { path.len() } else { path.len().saturating_sub(1) };
    for &(kind, turn, num) in path.iter().take(finished_rounds) {
        let n = if matches!(kind, RoundKind::Operating | RoundKind::Merger | RoundKind::Acquisition) { num.max(1) } else { 1 };
        if let Some(rec) = g.game.site.as_mut() {
            rec.player_history.push(crate::site::records::PlayerInfo { round: super::short_of(kind).into(), turn, round_num: n, values: values.clone() });
        }
    }
    // Ruby's check_programmed_actions after each round it starts (not after the game's end)
    for &(kind, _, _) in path.iter().skip(1) {
        for list in g.programs.values_mut() {
            list.retain(|p| !program_disabled_1817(p, kind));
        }
        g.programs.retain(|_, l| !l.is_empty());
    }
}

/// The companies that changed hands, in the order Ruby's `companies` lists keep (one at a time), and the share
/// holders in the order they first held a share (Ruby's `share_holders` keys).
fn companies_moved(g: &mut SiteGame) {
    for i in 0..g.game.companies.len() {
        let (sym, owner) = (g.game.companies[i].sym.clone(), g.game.companies[i].owner.0.clone());
        if g.company_owner.get(&sym) != Some(&owner) {
            g.seq += 1;
            g.company_seq.insert(sym.clone(), g.seq);
            g.company_owner.insert(sym, owner);
        }
    }
    let st = g.game.g17();
    let syms: Vec<String> = g.game.corporations.iter().map(|c| c.sym.clone()).collect();
    for sym in syms {
        let holders: Vec<u32> = st.shares.of_corp(&sym).into_iter().filter_map(|i| st.shares.all[i].owner.player_id()).collect();
        let list = g.holders.entry(sym).or_default();
        for p in holders {
            if !list.contains(&p) {
                list.push(p);
            }
        }
    }
    let _ = EntityId::none();
}
