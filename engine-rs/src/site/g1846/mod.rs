//! 1846's site layer (docs/SITE_ENGINE_RS_1846.md): base 1846, 3-5 players (Ruby's PLAYER_RANGE), its two optional
//! rules `first_ed` and `second_ed_co` (mutually exclusive, as Ruby's MUTEX_RULES) and the site's own
//! `issue_until_dividends` (§15: the printed rules by default, Ruby's timing as the option), dispatched at the entry points of
//! `SiteGame`, `WasmGame` and `site_engine` by `BaseGame::g1846`. "1846 2p Variant" (a separate title, Ruby's
//! `two_player`) is not played (`unsupported:`).
//!
//! The engine is `crate::g1846`, a step machine of its own that mirrors Ruby's `G1846` rounds and steps one by one
//! (the blind draft, the stock round, the operating round with receivership, issue / redeem and the emergency issue):
//! the site layer reads its steps, entities and step state, decides moves with its legal-move generator
//! (`g1846_legal_moves_split`: the menus from the site's own-only set -- no train from another president's
//! corporation, no private or minor another player owns, Caleb's "own companies only" -- with no cross-player
//! fallback; `act` and `check` on Ruby's set, `RULES`, and the moves the generator holds back only because Ruby
//! dead-ends after them, which the printed rules allow), and keeps itself the records the shared step machine's hooks
//! keep for 1830 and 1867 (operating history, the players' values at each round's end).
//!
//! **Receivership runs are automatic** (Caleb's decision): a corporation in receivership (no president: its
//! president's certificate in the pool) at its Route step runs the router's best run as an auto action the site makes
//! itself (`autos.rs`), so no player is ever asked to run it and the site's acting list is empty there
//! (`site_acting`). Everything else Ruby does for it (the withhold, the cheapest train, the steps it skips) is the
//! engine's.
//!
//! **The blind draft** (Ruby's `DraftDistribution#visible?` / `players_visible?`): the snapshot names nobody's picks
//! and not the deck (only its size, and the last company with its price once it is the only one, which Ruby shows);
//! the chooser's menu has their offered cards with prices, their own picks so far and the last company's forced
//! rule. The engine holds the whole state (the browser holds the whole game either way, as Opal's does).
//!
//! **Seat ids**: 1846's corporations, minors and companies have letter syms ("MS", "BIG4", "C&WI", "Pass (1)"), so
//! the site's player ids are the engine's (`SiteGame::seat_offset` 0, as 1830, 1867 and 1817).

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
use crate::g1846::{Ent, RoundKind, Step};
use crate::game::BaseGame;
use serde_json::{json, Value};

/// The site titles this layer plays.
pub const TITLES: &[&str] = &["1846"];

/// The site's player range for 1846 (Ruby's PLAYER_RANGE; Caleb's decision: base 1846, 3-5 players).
pub const PLAYERS: (usize, usize) = (3, 5);

/// The optional rules the site plays: Ruby meta's OPTIONAL_RULES (`first_ed` and `second_ed_co`, mutually exclusive:
/// MUTEX_RULES) and the site's own `issue_until_dividends` ("Issue or redeem until dividends (18xx.games)", Ruby's
/// timing; off, the printed rule 6.2: issue / redeem only as the first step of a turn), which Ruby doesn't have.
pub const RULES: &[&str] = &["first_ed", "second_ed_co", "issue_until_dividends"];

/// Ruby's MUTEX_RULES.
const MUTEX: [&str; 2] = ["first_ed", "second_ed_co"];

/// The game is 1846's.
pub fn is_1846(game: &BaseGame) -> bool {
    game.g1846.is_some()
}

/// Why the site does not play a 1846 table (`unsupported:` words), or None: 3-5 players, the two rules not together,
/// no other rule (the 2-player variant's `two_player` among them).
pub fn table_problem(players: usize, rules: &[String]) -> Option<String> {
    if !(PLAYERS.0..=PLAYERS.1).contains(&players) {
        return Some(format!("{players} players"));
    }
    if let Some(bad) = rules.iter().find(|r| !RULES.contains(&r.as_str())) {
        return Some(if bad == "two_player" { "the 1846 2p Variant".to_string() } else { format!("optional rule {bad}") });
    }
    if MUTEX.iter().all(|r| rules.iter().any(|x| x == r)) {
        // Ruby Meta.check_options
        return Some("optional rules first_ed and second_ed_co together (Cannot guarantee 2nd Edition companies if using 1st Edition)".into());
    }
    None
}

/// The site layer's own records and step state for 1846.
#[derive(Clone, Debug, Default)]
pub struct Records {
    /// The router's run at a position (the engine's action count there, the corporation, the routes): one router call
    /// serves the menu, the auto-route, the check and the receivership's automatic run
    pub route_cache: Option<(u64, String, Vec<crate::actions::RouteData>)>,
}

/// Ruby's `round.active_step` and its current entity (`step.current_entity`): (index, step, entity).
pub fn active(game: &BaseGame) -> Option<(usize, Step, Ent)> {
    if game.finished || game.g1846.is_none() {
        return None;
    }
    let bi = game.g1846_active_step()?;
    let step = game.r46().steps[bi];
    let ent = game.g1846_step_current_entity(bi)?;
    Some((bi, step, ent))
}

/// Ruby's step class name (`step.class.name.split('::').last`).
pub fn step_class(step: Step) -> String {
    step.ruby_name().to_string()
}

/// Ruby's round name (`round.name`).
pub fn round_name(game: &BaseGame) -> &'static str {
    match game.r46().kind {
        RoundKind::Draft => "Draft Round",
        RoundKind::Stock => "Stock Round",
        RoundKind::Operating => "Operating Round",
    }
}

/// Ruby's round short name (`round.class.short_name`) of a round kind.
pub fn short_of(kind: RoundKind) -> &'static str {
    match kind {
        RoundKind::Draft => "DR",
        RoundKind::Stock => "SR",
        RoundKind::Operating => "OR",
    }
}

/// Ruby's round short name of the round now.
pub fn round_short(game: &BaseGame) -> &'static str {
    short_of(game.r46().kind)
}

/// A minor (MS, BIG4).
pub fn is_minor(game: &BaseGame, sym: &str) -> bool {
    game.g1846_is_minor(sym)
}

/// A corporation's president, a minor's owner (Ruby `corporation.owner` when a player): None in receivership (the
/// pool owns it) and before its par.
pub fn corp_owner(game: &BaseGame, sym: &str) -> Option<u32> {
    if !game.corp_idx.contains_key(sym) {
        return None;
    }
    game.g1846_operator_owner(sym).player_id()
}

/// A corporation in receivership (Ruby `receivership?`: its owner the share pool).
pub fn receivership(game: &BaseGame, sym: &str) -> bool {
    !is_minor(game, sym) && game.g1846_receivership(sym)
}

/// Ruby `acting_for_entity(entity)` / `entity.player`: the player who decides for an entity (a company's owner, or
/// its corporation's president).
pub fn acting_for(game: &BaseGame, e: &Ent) -> Option<u32> {
    match e {
        Ent::Player(p) => Some(*p),
        Ent::Corp(c) => corp_owner(game, c),
        Ent::Company(c) => {
            let i = game.g1846_co_idx(c)?;
            let o = &game.companies[i].owner;
            o.player_id().or_else(|| o.corp_sym().and_then(|corp| corp_owner(game, corp)))
        }
    }
}

/// The players not bankrupt (site ids).
fn solvent(g: &SiteGame) -> Vec<u32> {
    g.game.players.iter().filter(|p| !p.bankrupt).map(|p| g.site_id(p.id)).collect()
}

/// Ruby `active_players_id`: the active step's current entity's player; when it has none (a corporation in
/// receivership), Ruby's `active_players` falls back to every player not bankrupt.
pub fn active_players(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    let Some((_, _, ent)) = active(game) else { return Vec::new() };
    match acting_for(game, &ent) {
        Some(p) => vec![g.site_id(p)],
        None => solvent(g),
    }
}

/// Ruby's `@round.current_entity`, also once the game is over: then Ruby's Message step blocks (its `blocks?` is
/// `@game.finished`) for a player, so the round's entity at its index is the current entity when it is a player;
/// otherwise the active step's (a game ended within an operating turn by hand: its step; at a round's end: none).
pub fn ruby_current_entity(game: &BaseGame) -> Option<Ent> {
    if game.finished {
        if let Some(Ent::Player(p)) = game.g1846_round_entity() {
            return Some(Ent::Player(p));
        }
    }
    let bi = game.g1846_active_step()?;
    game.g1846_step_current_entity(bi)
}

/// Ruby's `active_players_id` once the game is over (set_game_state's `acting` of a finished game, the bot view's):
/// the player of Ruby's current entity then (`ruby_current_entity`), else every player not bankrupt.
pub fn finished_acting(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    match ruby_current_entity(game).and_then(|e| acting_for(game, &e)) {
        Some(p) => vec![g.site_id(p)],
        None => solvent(g),
    }
}

/// A corporation in receivership at its Route step: the site runs it itself (`autos.rs`).
pub fn receivership_run(game: &BaseGame) -> Option<String> {
    let (_, step, ent) = active(game)?;
    let Ent::Corp(c) = ent else { return None };
    (step == Step::Route && receivership(game, &c) && game.g1846_route_actions(&Ent::Corp(c.clone())).contains(&"run_routes")).then_some(c)
}

/// The players the site's menu offers the active step's moves to: the acting entity's player; a corporation in
/// receivership: nobody at its Route step (the site runs it), every player not bankrupt elsewhere (a discard, as
/// Ruby's `active_players`).
pub fn menu_players(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    let Some((_, step, ent)) = active(game) else { return Vec::new() };
    match acting_for(game, &ent) {
        Some(p) => vec![g.site_id(p)],
        None if step == Step::Route => Vec::new(),
        None => solvent(g),
    }
}

/// The first of `menu_players` (the one a single-seat tool acts as).
pub fn menu_player(g: &SiteGame) -> Option<u32> {
    menu_players(g).first().copied()
}

/// Who the site says is to act where it differs from Ruby's `active_players` (`Some`), else `None`: a corporation in
/// receivership at its Route step, where Ruby names every player not bankrupt and the site asks nobody (its run is
/// the site's automatic move). The server's `acting` and the snapshot's `activePlayers` are then empty; the shadow
/// key keeps Ruby's, so Ruby's check is unchanged. (After every move the site has made the automatic run already, so
/// only a game stored before that rule stands there.)
pub fn site_acting(g: &SiteGame) -> Option<Vec<u32>> {
    receivership_run(&g.game).map(|_| Vec::new())
}

/// The snapshot's `activePlayers` before the end: `site_acting`, else Ruby's `active_players`.
pub fn site_active_players(g: &SiteGame) -> Vec<u32> {
    site_acting(g).unwrap_or_else(|| active_players(g))
}

/// Ruby `step.actions(entity)` of the active step for its current entity (bot_view's `actions`).
pub fn ruby_actions(game: &BaseGame) -> Vec<String> {
    let Some((bi, _, ent)) = active(game) else { return Vec::new() };
    game.g1846_step_actions(bi, &ent).into_iter().map(str::to_string).collect()
}

/// The site's id of an engine entity: a player's id, a corporation's, minor's or company's sym.
pub fn entity_site_id(g: &SiteGame, e: &Ent) -> String {
    match e {
        Ent::Player(p) => g.site_id(*p).to_string(),
        Ent::Corp(s) | Ent::Company(s) => s.clone(),
    }
}

/// Ruby's `engine.corporations` in its order: the corporations in play (`@corporations`: the GREEN group's removals
/// and the closed ones left out), as indices into `game.corporations`.
pub fn members(game: &BaseGame) -> Vec<usize> {
    game.g46().corporations.iter().filter_map(|s| game.corp_idx.get(s).copied()).collect()
}

/// The corporations and minors of the game, the removed ones left out: every corporation in play at the start (closed
/// ones included) and the two minors, in the title's order.
pub fn listed(game: &BaseGame) -> Vec<usize> {
    let st = game.g46();
    (0..game.corporations.len()).filter(|&i| !st.removals.contains(&game.corporations[i].sym)).collect()
}

/// A corporation has been parred (Ruby `ipoed`).
pub fn ipoed(game: &BaseGame, sym: &str) -> bool {
    game.g46().corps.get(sym).is_some_and(|c| c.ipoed)
}

/// Ruby `@game_end_reason` once the game is over.
pub fn end_reason(game: &BaseGame) -> &'static str {
    match game.g46().game_end_reason.as_deref() {
        Some("bankrupt") => "bankrupt",
        Some("bank") => "bank",
        Some("all_closed") => "all_closed",
        Some("dnf") => "dnf",
        Some(_) | None => "unknown",
    }
}

/// A move's wire form (`g1846_move_wire`) as the site names it (the ids are the site's).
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
    match crate::g1846::route::price_recorded(&g.game, corp, &bare) {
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
    g.game.g1846_auto_routes(corp).exact
}

/// The bot API's view facts for 1846 (`authority::bot_view`, contract K12): Ruby's `bot_view` values on the position.
/// The entity's type is rl18xx-next `lib/bot_view.rb`'s: `player`, `corporation`, `company`, else `other` -- a minor
/// (MS, BIG4: Ruby's `Engine::Minor`, neither `corporation?` nor `company?`) is `other`.
pub fn bot_view(g: &mut SiteGame, mut out: Value) -> Value {
    let game = &g.game;
    let Some((_, step, ent)) = active(game) else { return out };
    let (id, etype, player) = match &ent {
        Ent::Player(p) => (json!(g.site_id(*p)), "player", Some(g.site_id(*p))),
        Ent::Corp(c) => (json!(c), if is_minor(game, c) { "other" } else { "corporation" }, corp_owner(game, c).map(|p| g.site_id(p))),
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
