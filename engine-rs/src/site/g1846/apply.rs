//! One engine action of a 1846 game (docs/SITE_ENGINE_RS_1846.md): the site's JSON in Ruby's terms, processed by
//! 1846's step machine, and around it the records Ruby keeps that the engine doesn't (operating history with its
//! revenue and kind, the players' values at each round's end, the programs a round change drops), the turn in
//! progress, the companies' order and the share holders' order, the Programmer's history, the last runs and lays,
//! and the log.

use super::super::game::{program_disabled, RunRecord, SiteGame};
use super::super::json::action_from_json;
use crate::actions::{Action, DividendKind, GameError};
use crate::g1846::{RoundKind, Step};
use serde_json::Value;

/// The round and turn identity (Ruby calls `next_turn!` when the round or its entity index changes).
#[derive(Clone, Debug, PartialEq)]
pub struct TurnKey {
    pub kind: RoundKind,
    pub turn: u32,
    pub round_num: u8,
    pub entity_index: usize,
}

pub fn turn_key(g: &SiteGame) -> TurnKey {
    let r = g.game.r46();
    TurnKey { kind: r.kind, turn: g.game.turn, round_num: r.round_num, entity_index: r.entity_index }
}

/// What the records need from the position before an action.
pub struct Before {
    pub key: TurnKey,
    pub stock_turn: Option<(u32, Vec<u32>, usize)>,
    pub step: String,
    /// The operator whose dividend hasn't run yet this turn, with the revenue its run holds and whether it ran trains
    pub div_pending: Option<(String, i32, bool)>,
    /// The operating round's operators in order (its entities)
    pub operators: Vec<String>,
    pub finished: bool,
}

/// The operator whose dividend is still ahead in its turn (the Dividend step not passed), its run's revenue and
/// whether it ran.
fn div_pending(g: &SiteGame) -> Option<(String, i32, bool)> {
    let game = &g.game;
    let r = game.r46();
    if r.kind != RoundKind::Operating {
        return None;
    }
    let corp = game.g1846_or_entity()?;
    let di = r.step_index(Step::Dividend)?;
    if r.passed[di] {
        return None;
    }
    let ran = !game.or46().routes.is_empty();
    Some((corp, game.g1846_total_revenue(), ran))
}

pub fn before(g: &SiteGame) -> Before {
    let game = &g.game;
    let r = game.r46();
    Before {
        key: turn_key(g),
        stock_turn: super::super::programs::stock_turn(g),
        step: super::active(game).map(|(_, s, _)| super::step_class(s)).unwrap_or_default(),
        div_pending: div_pending(g),
        operators: if r.kind == RoundKind::Operating { r.entities.clone() } else { Vec::new() },
        finished: game.finished,
    }
}

/// The raw `share_price` / `percent` of a buy or sell (Ruby trusts an issue's `share_price`; the receivership
/// certificate is bought as Ruby's page sends it): set on the engine before the action, as the PyO3 entry does.
pub fn set_pending(g: &mut SiteGame, a: &Value) {
    let t = a.get("type").and_then(Value::as_str).unwrap_or("");
    if t != "buy_shares" && t != "sell_shares" {
        return;
    }
    let share_price = match a.get("share_price") {
        Some(Value::Number(n)) => n.as_i64().map(|x| x as i32).or_else(|| n.as_f64().map(|x| x as i32)),
        Some(Value::String(s)) => s.split(',').next().and_then(|x| x.trim().parse::<i32>().ok()),
        _ => None,
    };
    let percent = a.get("percent").and_then(Value::as_i64).map(|x| x as i32);
    g.game.g1846_set_pending(share_price, percent);
}

/// Process one engine action (the site's JSON) and keep the records.
pub fn apply_engine(g: &mut SiteGame, a: &Value) -> Result<(), GameError> {
    let action = action_from_json(a)?;
    let b = before(g);
    let log_before = g.site_log.then(|| super::log::before(g, a));
    let tr_before = (g.game.turn, g.game.r46().round_num);
    set_pending(g, a);
    // (the corporation a lay is made for, on the position before: a private may close with its lay)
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
    let hist_player = super::super::authority::entity_player(g, a).flatten();
    super::super::programs::observe(g, b.stock_turn.clone(), a, hist_player, None, advanced, false);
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
    // a bankruptcy that ends the game: Ruby's round is left on the bankrupt president's corporation
    if !b.finished && g.game.finished && matches!(action, Action::Bankrupt { .. }) {
        g.acting_at_end = hist_player.map(|p| vec![p]);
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

/// Ruby's `disable?` of a program in a round of 1846 (`Engine::Action::Program*`): buy shares only in a stock round,
/// a share pass in a stock round unless indefinite; the draft is no stock round.
pub fn program_disabled_1846(p: &Value, kind: RoundKind) -> bool {
    program_disabled(p, super::short_of(kind))
}

/// The rounds one move went through (each `transition_to_next_round!`): the round kinds from the one before to the
/// one after, in 1846's cycle (the draft, then each stock round followed by its operating rounds), each with its turn
/// and number. The first is the round before.
fn rounds_between(g: &SiteGame, from: &TurnKey, to: &TurnKey) -> Vec<(RoundKind, u32, u8)> {
    let mut out = vec![(from.kind, from.turn, from.round_num)];
    let (mut kind, mut turn, mut num) = (from.kind, from.turn, from.round_num);
    let ors = g.game.g46().operating_rounds.max(1);
    for _ in 0..64 {
        if (kind, turn, num) == (to.kind, to.turn, to.round_num) {
            break;
        }
        (kind, turn, num) = match kind {
            RoundKind::Draft => (RoundKind::Stock, turn, 1),
            RoundKind::Stock => (RoundKind::Operating, turn, 1),
            RoundKind::Operating => {
                if to.turn > turn || num >= ors {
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

/// The dividend kind of an action for its operator (None: not a dividend of it).
fn dividend_kind(action: &Action, corp: &str) -> Option<&'static str> {
    match action {
        Action::Dividend { entity_id, kind } if entity_id == corp => Some(match kind {
            DividendKind::Payout => "payout",
            DividendKind::Half => "half",
            DividendKind::Withhold => "withhold",
        }),
        _ => None,
    }
}

/// Ruby's records around one action: an operating history entry for each operator whose Dividend step ran
/// (`process_dividend`: its run's revenue and the dividend's kind; G1846's receivership withhold after its run; a
/// minor's automatic half pay, `MinorHalfPay#skip!`: payout when it earned, withhold when not; `Dividend#skip!`'s
/// withhold of a corporation that ran nothing), the players' values when a round finishes (`store_player_info`: at
/// each transition and at the end) and the programs a new round drops (`check_programmed_actions`).
fn records(g: &mut SiteGame, b: &Before, raw: &Value, action: &Action) {
    let after = turn_key(g);
    let same_or = after.kind == RoundKind::Operating && (after.turn, after.round_num) == (b.key.turn, b.key.round_num);
    // the operator whose dividend was pending: its Dividend step passed in this move, or its turn moved on
    if let Some((corp, rev_before, ran_before)) = &b.div_pending {
        let still = div_pending(g).is_some_and(|(c, _, _)| &c == corp) && same_or;
        if !still && g.game.corp_idx.contains_key(corp.as_str()) {
            let (revenue, ran, kind) = match action {
                Action::RunRoutes { entity_id, routes, .. } if entity_id == corp => {
                    // the run and, inside it, the dividend (a minor's half pay, a receivership's withhold, nothing to
                    // pay: withheld)
                    let prices = g.last_run_prices.as_ref().filter(|(id, _)| Some(*id) == raw.get("id").and_then(Value::as_i64)).map(|(_, p)| p.clone());
                    let total: i32 = routes
                        .iter()
                        .enumerate()
                        .map(|(k, r)| r.revenue.unwrap_or_else(|| prices.as_ref().and_then(|p| p.get(k)).copied().unwrap_or(0)))
                        .sum();
                    let kind = if super::is_minor(&g.game, corp) && total > 0 { "payout" } else { "withhold" };
                    (total, !routes.is_empty(), kind)
                }
                _ => match dividend_kind(action, corp) {
                    Some(k) => (*rev_before, *ran_before, k),
                    None => {
                        let kind = if super::is_minor(&g.game, corp) && *rev_before > 0 { "payout" } else { "withhold" };
                        (*rev_before, *ran_before, kind)
                    }
                },
            };
            let closed = g.game.g1846_closed(corp);
            if !closed || matches!(action, Action::Dividend { .. } | Action::RunRoutes { .. }) {
                g.game.site_note_operated_at(corp, b.key.turn, b.key.round_num, revenue, kind, !ran && revenue == 0);
            }
        }
    }
    // operators whose whole turn passed inside this move with their dividend skipped (a corporation in receivership
    // without trains: every step skipped, `Dividend#skip!`'s withhold of nothing), and the operator now when its turn
    // began past its Dividend step (no trains: Route and Dividend skipped as the turn starts)
    if b.key.kind == RoundKind::Operating {
        let from = b.key.entity_index + 1;
        let to = if same_or { after.entity_index } else { b.operators.len() };
        // (the operators after the one up may be reordered within the round, `recalculate_order`: those passed are the
        // round's own after the move; the ones before the index never move)
        let ops: Vec<String> = if same_or { g.game.r46().entities.clone() } else { b.operators.clone() };
        for i in from..to.min(ops.len()) {
            let corp = ops[i].clone();
            if b.div_pending.as_ref().is_some_and(|(c, _, _)| *c == corp) {
                continue;
            }
            if g.game.g1846_closed(&corp) {
                continue;
            }
            let has = g.game.site.as_ref().and_then(|r| r.op_history.get(&corp)).is_some_and(|l| l.iter().any(|e| (e.turn, e.round) == (b.key.turn, b.key.round_num)));
            if !has {
                g.game.site_note_operated_at(&corp, b.key.turn, b.key.round_num, 0, "withhold", true);
            }
        }
    }
    // a new operating round started in this move: the operators before the one up now passed their whole turn in it
    // (a corporation in receivership without trains: its dividend skipped, a withhold of nothing)
    if after.kind == RoundKind::Operating && (after.turn, after.round_num) != (b.key.turn, b.key.round_num) {
        let ents: Vec<String> = g.game.r46().entities.iter().take(after.entity_index).cloned().collect();
        for corp in ents {
            if g.game.g1846_closed(&corp) {
                continue;
            }
            let has = g.game.site.as_ref().and_then(|r| r.op_history.get(&corp)).is_some_and(|l| l.iter().any(|e| (e.turn, e.round) == (after.turn, after.round_num)));
            if !has {
                g.game.site_note_operated_at(&corp, after.turn, after.round_num, 0, "withhold", true);
            }
        }
    }
    if turn_key(g) != b.key && g.game.r46().kind == RoundKind::Operating {
        if let Some(corp) = g.game.g1846_or_entity() {
            let r = g.game.r46();
            let skipped = r.step_index(Step::Dividend).is_some_and(|di| r.passed[di]);
            let other = b.div_pending.as_ref().map_or(true, |(c, _, _)| c != &corp);
            if skipped && other && !g.game.g1846_closed(&corp) {
                let (turn, num) = (g.game.turn, g.game.r46().round_num);
                let has = g.game.site.as_ref().and_then(|r| r.op_history.get(&corp)).is_some_and(|l| l.iter().any(|e| (e.turn, e.round) == (turn, num)));
                if !has {
                    g.game.site_note_operated_at(&corp, turn, num, 0, "withhold", true);
                }
            }
        }
    }
    let round_changed = (after.kind, after.turn, after.round_num) != (b.key.kind, b.key.turn, b.key.round_num);
    let ended = !b.finished && g.game.finished;
    if !(round_changed || ended) {
        return;
    }
    let path = if round_changed { rounds_between(g, &b.key, &after) } else { vec![(b.key.kind, b.key.turn, b.key.round_num)] };
    let values: Vec<(u32, i32)> = g.game.players.iter().map(|p| (g.site_id(p.id), g.game.g1846_player_value(p.id))).collect();
    // every round that finished: each but the last of the path, and the last too when the move ended the game
    let finished_rounds = if ended { path.len() } else { path.len().saturating_sub(1) };
    for &(kind, turn, num) in path.iter().take(finished_rounds) {
        let n = if kind == RoundKind::Operating { num.max(1) } else { 1 };
        if let Some(rec) = g.game.site.as_mut() {
            rec.player_history.push(crate::site::records::PlayerInfo { round: super::short_of(kind).into(), turn, round_num: n, values: values.clone() });
        }
    }
    // Ruby's check_programmed_actions after each round it starts (not after the game's end)
    for &(kind, _, _) in path.iter().skip(1) {
        for list in g.programs.values_mut() {
            list.retain(|p| !program_disabled_1846(p, kind));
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
    let st = g.game.g46();
    let syms: Vec<String> = st.corporations.clone();
    for sym in syms {
        let holders: Vec<u32> = st.shares.of_corp(&sym).into_iter().filter_map(|i| st.shares.all[i].owner.player_id()).collect();
        let list = g.holders.entry(sym).or_default();
        for p in holders {
            if !list.contains(&p) {
                list.push(p);
            }
        }
    }
}
