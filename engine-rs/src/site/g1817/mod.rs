//! 1817's site layer (docs/SITE_ENGINE_RS_1817.md): base 1817, 3-6 players on the site (the engine plays Ruby's 3-12),
//! its four optional rules in any combination, dispatched at the entry points of `SiteGame`, `WasmGame` and
//! `site_engine` by `BaseGame::g1817`.
//!
//! The engine is `crate::g1817`, a step machine of its own that mirrors Ruby's `G1817` rounds and steps one by one
//! (the auction, stock, operating, merger-and-conversion and acquisition rounds): the site layer reads its steps,
//! entities and step state, decides moves with its legal-move generator (`g1817_legal_moves_with`: the menus from the
//! site's own-only set, `CrossPlayerPolicy::RESTRICTED`, with no fallback; `act` and `check` on Ruby's set, `RULES`,
//! and the moves Ruby takes out of turn), and keeps itself the records the shared step machine's hooks keep for 1830
//! and 1867 (operating history, the players' values at each round's end).
//!
//! **Seat ids**: 1817's corporations and companies have letter syms, so the site's player ids are the engine's
//! (`SiteGame::seat_offset` 0, as 1830 and 1867).

pub mod act;
pub mod apply;
pub mod autos;
pub mod check;
pub mod generate;
pub mod key;
pub mod log;
pub mod menu;
pub mod view;
#[cfg(test)]
mod tests;

use super::game::SiteGame;
use crate::g1817::{Ent, RoundKind, Step};
use crate::game::BaseGame;
use serde_json::{json, Value};

/// The site titles this layer plays.
pub const TITLES: &[&str] = &["1817"];

/// The site's player range for 1817 (Caleb's decision: 3-6; the engine keeps Ruby's 3-12).
pub const PLAYERS: (usize, usize) = (3, 6);

/// The game is 1817's.
pub fn is_1817(game: &BaseGame) -> bool {
    game.g1817.is_some()
}

/// The site layer's own records and step state for 1817 (what the shared step machine's hooks keep for 1830 and 1867).
#[derive(Clone, Debug, Default)]
pub struct Records {
    /// The router's run at a position (the engine's action count there, the corporation, the routes): one router call
    /// serves the menu, the auto-route and the check
    pub route_cache: Option<(u64, String, Vec<crate::actions::RouteData>)>,
}

/// Ruby's `round.active_step` and its current entity (`step.current_entity`): (index, step, entity).
pub fn active(game: &BaseGame) -> Option<(usize, Step, Ent)> {
    if game.finished || game.g1817.is_none() {
        return None;
    }
    let bi = game.g1817_active_step()?;
    let step = game.r17().steps[bi];
    let ent = game.g1817_step_current_entity(bi)?;
    Some((bi, step, ent))
}

/// Ruby's step class name (`step.class.name.split('::').last`).
pub fn step_class(step: Step) -> String {
    step.ruby_name().to_string()
}

/// Ruby's round name (`round.name`).
pub fn round_name(game: &BaseGame) -> &'static str {
    match game.r17().kind {
        RoundKind::Auction => "Auction Round",
        RoundKind::Stock => "Stock Round",
        RoundKind::Operating => "Operating Round",
        RoundKind::Merger => "Merger and Conversion Round",
        RoundKind::Acquisition => "Acquisition Round",
    }
}

/// Ruby's round short name (`round.class.short_name`) of a round kind.
pub fn short_of(kind: RoundKind) -> &'static str {
    match kind {
        RoundKind::Auction => "ISR",
        RoundKind::Stock => "SR",
        RoundKind::Operating => "OR",
        RoundKind::Merger => "MR",
        RoundKind::Acquisition => "AR",
    }
}

/// Ruby's round short name of the round now.
pub fn round_short(game: &BaseGame) -> &'static str {
    short_of(game.r17().kind)
}

/// A corporation's president (Ruby `corporation.owner` when a player holds the president's certificate).
pub fn corp_owner(game: &BaseGame, sym: &str) -> Option<u32> {
    game.g1817_president(sym)
}

/// Ruby `acting_for_entity(entity)`: the player who decides for an entity.
pub fn acting_for(game: &BaseGame, e: &Ent) -> Option<u32> {
    game.g1817_ent_player(e)
}

/// Ruby `active_players_id`: the active step's current entity's player; when it has none (a corporation whose
/// auction has just opened, its home station to place: no president yet), Ruby's `active_players` falls back to every
/// player not bankrupt.
pub fn active_players(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    let Some((_, _, ent)) = active(game) else { return Vec::new() };
    match acting_for(game, &ent) {
        Some(p) => vec![g.site_id(p)],
        None => game.players.iter().filter(|p| !p.bankrupt).map(|p| g.site_id(p.id)).collect(),
    }
}

/// Ruby's `@round.current_entity`, also once the game is over: then Ruby's Message step blocks (its `blocks?` is
/// `@game.finished`), and it acts for players only, so the round's entity at its index (`round.entities[entity_index]`;
/// the merger round's are the players while a converted corporation's shares are dealt) is the current entity when it
/// is a player; otherwise the active step's, as before the end. Before the end: the active step's.
pub fn ruby_current_entity(game: &BaseGame) -> Option<Ent> {
    if game.finished {
        let r = game.r17();
        let at = if r.kind == RoundKind::Merger && r.ma.converted.is_some() {
            game.players.get(r.entity_index).map(|p| Ent::Player(p.id))
        } else {
            game.g1817_round_entity()
        };
        if let Some(Ent::Player(p)) = at {
            return Some(Ent::Player(p));
        }
    }
    let bi = game.g1817_active_step()?;
    game.g1817_step_current_entity(bi)
}

/// Ruby's `active_players_id` once the game is over (set_game_state's `acting` of a finished game, the bot view's): the
/// player of Ruby's current entity then (`ruby_current_entity`), else every player not bankrupt. (The shared rule's
/// "who was to act" of a manual end, and the bankrupt president, don't hold for 1817: in an acquisition round, Ruby's
/// Message step names the round's player at its index.)
pub fn finished_acting(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    match ruby_current_entity(game).and_then(|e| acting_for(game, &e)) {
        Some(p) => vec![g.site_id(p)],
        None => game.players.iter().filter(|p| !p.bankrupt).map(|p| g.site_id(p.id)).collect(),
    }
}

/// The players the site's menu offers the active step's moves to: the acting entity's player. A corporation without a
/// president: in the stock round (its home station, placed when its auction opens) the player who opened the auction
/// (Ruby lets anyone, `active_players`; the site gives it to the one whose turn it is); elsewhere (a bankrupt
/// president's corporation finishing its operating turn) every player not bankrupt, as Ruby's `active_players`.
pub fn menu_players(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    let Some((_, _, ent)) = active(game) else { return Vec::new() };
    match acting_for(game, &ent) {
        Some(p) => vec![g.site_id(p)],
        None if game.r17().kind == RoundKind::Stock => {
            let st = &game.r17().stock;
            st.auction_triggerer.or_else(|| game.g1817_round_entity().and_then(|e| acting_for(game, &e))).map(|p| g.site_id(p)).into_iter().collect()
        }
        None => game.players.iter().filter(|p| !p.bankrupt).map(|p| g.site_id(p.id)).collect(),
    }
}

/// The first of `menu_players` (the one a single-seat tool acts as).
pub fn menu_player(g: &SiteGame) -> Option<u32> {
    menu_players(g).first().copied()
}

/// Who the site says is to act where it differs from Ruby's `active_players` (`Some`), else `None`: a corporation's
/// home station placed as its auction opens (no president yet), where Ruby names every player not bankrupt and the
/// site's menu gives the move to the player who opened the auction (`menu_players`). The server's `acting` (the
/// authority's state: turn notices, the lobby's "Your turn") and the snapshot's `activePlayers` (the page's "Your
/// turn") are then that player, so nobody else is told it is their turn with nothing in their hand; the shadow key
/// keeps Ruby's (`key.rs`), so Ruby's check is unchanged, and the authority still takes the move from any player, as
/// Ruby does (Ruby's set).
pub fn site_acting(g: &SiteGame) -> Option<Vec<u32>> {
    let game = &g.game;
    let (_, step, ent) = active(game)?;
    if !matches!(step, Step::HomeToken) || game.r17().kind != RoundKind::Stock || acting_for(game, &ent).is_some() {
        return None;
    }
    let m = menu_players(g);
    (!m.is_empty() && m != active_players(g)).then_some(m)
}

/// The snapshot's `activePlayers` before the end: `site_acting`, else Ruby's `active_players`.
pub fn site_active_players(g: &SiteGame) -> Vec<u32> {
    site_acting(g).unwrap_or_else(|| active_players(g))
}

/// Ruby `step.actions(entity)` of the active step for its current entity (bot_view's `actions`).
pub fn ruby_actions(game: &BaseGame) -> Vec<String> {
    let Some((bi, _, ent)) = active(game) else { return Vec::new() };
    game.g1817_step_actions(bi, &ent).into_iter().map(str::to_string).collect()
}

/// The site's id of an engine entity: a player's id, a corporation's or company's sym.
pub fn entity_site_id(g: &SiteGame, e: &Ent) -> String {
    match e {
        Ent::Player(p) => g.site_id(*p).to_string(),
        Ent::Corp(s) | Ent::Company(s) => s.clone(),
    }
}

/// Ruby's `engine.corporations` in its order: all twenty (1817 never closes one; a liquidated or acquired one is
/// reset in its place, `reset_corporation`).
pub fn members(game: &BaseGame) -> Vec<usize> {
    (0..game.corporations.len()).collect()
}

/// A corporation has started (Ruby `ipoed`: won at the stock round's auction, not reset since).
pub fn started(game: &BaseGame, sym: &str) -> bool {
    game.g17().corps.get(sym).is_some_and(|c| c.ipoed)
}

/// Ruby `@game_end_reason` once the game is over.
pub fn end_reason(game: &BaseGame) -> &'static str {
    match game.g17().game_end_reason.as_deref() {
        Some("bankrupt") => "bankrupt",
        Some("final_phase") => "final_phase",
        Some("dnf") => "dnf",
        Some(_) | None => "unknown",
    }
}

/// A move's wire form (`g1817_move_wire`) as the site names it (the ids are the site's).
pub fn to_site(_g: &SiteGame, w: &Value) -> Value {
    w.clone()
}

/// A holder's code in the site's terms: "p<site id>", "c<sym>", "market", "bank".
pub fn holder_code(g: &SiteGame, e: &crate::entities::EntityId) -> String {
    if let Some(p) = e.player_id() {
        format!("p{}", g.site_id(p))
    } else if let Some(c) = e.corp_sym().filter(|_| e.is_corporation()) {
        format!("c{c}")
    } else if e.is_market() {
        "market".into()
    } else {
        "bank".into()
    }
}

/// The engine's price of each route of a site `run_routes` (the shadow key's `last_action`): Ruby's `Route#revenue`
/// on the position before the run, or the recorded revenues where it can't price them.
pub fn price_routes(g: &SiteGame, a: &Value) -> Vec<i32> {
    let Some(corp) = a.get("entity").and_then(Value::as_str) else { return Vec::new() };
    let Ok(crate::actions::Action::RunRoutes { routes, .. }) = super::json::action_from_json(a) else { return Vec::new() };
    let bare: Vec<crate::actions::RouteData> = routes.iter().map(|r| crate::actions::RouteData { revenue: None, ..r.clone() }).collect();
    if !g.game.corp_idx.contains_key(corp) {
        return Vec::new();
    }
    match crate::g1817::route::price_recorded(&g.game, corp, &bare) {
        Ok(p) => p,
        Err(_) => routes.iter().map(|r| r.revenue.unwrap_or(0)).collect(),
    }
}

/// The phase's Ruby statuses (the title data's `PhaseDef.status`, Ruby's own words).
pub fn phase_status(game: &BaseGame) -> Vec<String> {
    game.title_def()
        .phases()
        .iter()
        .find(|p| p.name == game.phase.name)
        .map(|p| p.status.iter().map(|s| s.to_string()).collect())
        .unwrap_or_default()
}

/// Ruby `depot.depot_trains`: the next train, one of each later type already available, one of each discarded type.
pub fn depot_trains(game: &BaseGame) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    if let Some(t) = game.depot.trains.first() {
        names.push(t.name.clone());
        out.push((t.id.clone(), t.name.clone()));
    }
    for t in &game.depot.trains {
        if !names.contains(&t.name) && game.phase_available(t.available_on.as_deref()) {
            names.push(t.name.clone());
            out.push((t.id.clone(), t.name.clone()));
        }
    }
    let mut dn: Vec<String> = Vec::new();
    for t in &game.depot.discarded {
        if !dn.contains(&t.name) {
            dn.push(t.name.clone());
            out.push((t.id.clone(), t.name.clone()));
        }
    }
    out
}

/// A fresh router call for a corporation (debugging and timings: `site_replay --router-times`): whether it reports
/// itself exact.
pub fn router_exact(g: &SiteGame, corp: &str) -> bool {
    g.game.g1817_auto_routes(corp).exact
}

/// The bot API's view facts for 1817 (`authority::bot_view`, contract K12): Ruby's `bot_view` values on the position.
pub fn bot_view(g: &mut SiteGame, mut out: Value) -> Value {
    let game = &g.game;
    let Some((_, step, ent)) = active(game) else { return out };
    let (id, etype, player) = match &ent {
        Ent::Player(p) => (json!(g.site_id(*p)), "player", Some(g.site_id(*p))),
        Ent::Corp(c) => (json!(c), "corporation", corp_owner(game, c).map(|p| g.site_id(p))),
        Ent::Company(c) => (json!(c), "company", acting_for(game, &ent).map(|p| g.site_id(p))),
    };
    out["entity"] = json!({"id": id, "type": etype, "player": player});
    out["step"] = json!(step_class(step));
    out["actions"] = json!(ruby_actions(game));
    let trains: Vec<Value> = members(game)
        .into_iter()
        .map(|i| &game.corporations[i])
        .filter(|c| !c.trains.is_empty())
        .map(|c| json!([c.sym, c.trains.iter().map(|t| json!({"id": t.id, "name": t.name})).collect::<Vec<_>>()]))
        .collect();
    out["trains"] = json!(trains);
    out["depot"] = json!(depot_trains(game).into_iter().map(|(id, name)| json!({"id": id, "name": name})).collect::<Vec<_>>());
    out
}
