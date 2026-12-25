//! The 1822 family's site layer (docs/SITE_ENGINE_RS_1822.md §4.2): titles `1822` (2-7 players, its four optional
//! rules), `1822CA` (the base game, 2-7 players, its rule `small_mail_one_per_train`) and `1822PNW` (the base game,
//! Ruby's 3-5 players, its three optional rules but the pairs Ruby's `check_options` refuses: docs/SITE_ENGINE_RS_1822.md
//! §9), dispatched by title at the entry points of `SiteGame`, `WasmGame` and `site_engine`.
//!
//! The engine is `crate::g1822`, a step machine of its own that mirrors Ruby's `G1822` steps one by one: the site
//! layer reads its steps, entities and step state instead of the shared step machine, decides moves with its
//! legal-move generator (`g1822_legal_moves_with(RULES)`, Ruby's player-time checks; the replay trusts the record as
//! Ruby's `load` does) and keeps itself the records the shared step machine's hooks (H1-H5) keep for 1830 and 1867.
//!
//! **Seat ids**: the site's user ids collide with 1822's numeric minors ("1".."30"), which engine-rs refuses, so every
//! site player id `u` is the engine's player `u + SEAT_BASE` and back at every boundary: actions in, views, menus,
//! keys and results out (`SiteGame::seat_offset`; 1830 and 1867 keep the site's ids).

pub mod act;
pub mod apply;
pub mod check;
pub mod autos;
pub mod generate;
pub mod key;
pub mod log;
pub mod menu;
pub mod stations;
pub mod view;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tests_pnw;
#[cfg(test)]
mod tests_log;

use super::game::SiteGame;
use crate::entities::EntityId;
use crate::g1822::{Ent, RoundKind, Step};
use crate::game::BaseGame;
use serde_json::Value;
use std::collections::BTreeMap;

/// The site titles of the family engine-rs plays (ERS / WRS, PNW's Short Scenario and SRS are other titles:
/// `unsupported:`).
pub const TITLES: &[&str] = &["1822", "1822CA", "1822PNW"];

/// What every site player id is offset by in the engine (above the minors' syms and every company's).
pub const SEAT_BASE: u32 = 1000;

/// The game is one of the family's.
pub fn is_1822(g: &SiteGame) -> bool {
    g.game.g1822.is_some()
}

/// The game is 1822CA's.
pub fn is_ca(game: &BaseGame) -> bool {
    game.g1822.is_some() && game.title == "1822CA"
}

/// The game is 1822PNW's.
pub fn is_pnw(game: &BaseGame) -> bool {
    game.g1822.is_some() && game.title == "1822PNW"
}

/// What keeps a table of `players` with `rules` off a family title (None: it plays): Ruby's PLAYER_RANGE
/// (`Family::player_range`: 1822 and 1822CA 2-7, 1822PNW 3-5) and, for 1822PNW, the pairs of its optional rules
/// Ruby's `Meta.check_options` refuses (the Starting Packet with either L/2 removal; both removals).
pub fn table_problem(title: &str, players: usize, rules: &[String]) -> Option<String> {
    let (lo, hi) = crate::title::resolve(title).g1822_family().map_or((2, 7), |f| f.player_range);
    if !(lo as usize..=hi as usize).contains(&players) {
        return Some(format!("{players} players"));
    }
    if title == "1822PNW" {
        let has = |r: &str| rules.iter().any(|x| x == r);
        if has("starting_packet") && (has("remove_two_ls") || has("remove_three_ls")) {
            return Some("optional rules starting_packet with an L/2 removal (Ruby: \"Cannot use L/2 Train Roster Adjustment with the Starting Packet Variant\")".into());
        }
        if has("remove_two_ls") && has("remove_three_ls") {
            return Some("optional rules remove_two_ls with remove_three_ls (Ruby: \"Cannot use both L/2 Train Roster Adjustment Variants\")".into());
        }
    }
    None
}

/// The title's money sign (Ruby's `CURRENCY_FORMAT_STR`): 1822's pounds, the dollars of 1822CA, 1822PNW and 1822MX.
pub fn currency(game: &BaseGame) -> &'static str {
    match game.g1822.as_ref().map(|_| game.fam().variant) {
        Some(crate::g1822::family::Variant::G1822) => "£",
        _ => "$",
    }
}

/// A costed border as the words name it, by the title and the border's own type (the map's `border=...,type:<ty>`):
/// 1822's water borders are its estuaries ("estuary crossing"), the other titles' water borders "water crossing"s,
/// any other type "<ty> border". Every side of one pays its own cost when its track leads up to it
/// (`G1822::Step::Tracker#remove_border_calculate_cost!`); 1822's rulebook says it of its estuaries ("to place a track
/// tile that has a track segment leading up to it costs £40 (thus to build an estuary crossing costs a total of £80)").
pub fn border_name(game: &BaseGame, ty: &str) -> String {
    let base = game.g1822.as_ref().is_some_and(|_| game.fam().variant == crate::g1822::family::Variant::G1822);
    match ty {
        "water" if base => "estuary crossing".to_string(),
        "water" | "" => "water crossing".to_string(),
        other => format!("{other} border"),
    }
}

/// Ruby `initialize_seed`: `settings.seed`, else the game id's first digit run (0 without either).
pub fn ruby_seed(data: &Value) -> u64 {
    match data.pointer("/settings/seed") {
        Some(Value::Number(n)) => return n.as_u64().or_else(|| n.as_i64().map(|x| x as u64)).unwrap_or(0),
        Some(Value::String(s)) if !s.is_empty() => {
            if let Ok(x) = s.trim().parse::<u64>() {
                return x;
            }
        }
        _ => {}
    }
    let id = match data.get("id") {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    };
    let digits: String = id.chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap_or(0)
}

/// The site layer's own records and step state for the family (what the shared step machine's hooks keep for 1830
/// and 1867, and what the engine doesn't keep the way Ruby shows it).
#[derive(Clone, Debug, Default)]
pub struct Records {
    /// The operating round each corporation's operating history entries were written in, by count (Ruby
    /// `operating_history.size`, which the engine counts): what the records of `game.site` already hold
    pub op_seen: BTreeMap<String, u32>,
    /// The revenue of the run each corporation made this operating turn (its `run_routes`), until its dividend
    pub run: Option<(String, i32, bool)>,
    /// G1822::Round::Stock's `@stored_winning_bids`: the bid-box lots each player held the high bid on when their
    /// last turn ended (`BuySellParShares#pass!`) or they enabled a program (`player_enabled_program`), site ids;
    /// with the stock round (its turn) they belong to
    pub stored_winning: BTreeMap<u32, Vec<String>>,
    pub stored_round: Option<u32>,
    /// The city of each station (Ruby's `token.city`; the engine's tokens name the hex only): the key's tokens
    pub stations: stations::Stations,
    /// 1822PNW: Ruby's `@companies` order where it parts from the engine's `company_order` (`ruby_company_order`):
    /// a regional railway's company (MA / MB / MC) closes when a major acquires the regional but stays in Ruby's list,
    /// where the engine's acquisition drops it (as it drops a minor's proxy company)
    pub order_shadow: Vec<String>,
    /// The regional companies `order_shadow` keeps beside the engine's order
    pub order_kept: Vec<String>,
    /// 1822PNW: the minor whose coal token (P19's) a merge in progress handed to the major: Ruby's
    /// `transfer_posessions` adds the token to the major's tokens and leaves it in the minor's until the minor closes
    pub coal_from: Option<String>,
}

/// Ruby's `@companies` order (the stacks): the engine's `company_order`, and in 1822PNW the regional railways'
/// companies the engine dropped at their acquisition where Ruby keeps them, closed (`Records::order_shadow`).
pub fn ruby_company_order(g: &SiteGame) -> Vec<String> {
    if is_pnw(&g.game) && !g.g1822.order_shadow.is_empty() {
        return g.g1822.order_shadow.clone();
    }
    g.game.g().company_order.clone()
}

/// After an action: 1822PNW's `order_shadow` follows the engine's `company_order`, keeping each regional railway's
/// company the engine dropped acquiring a player's regional (`acquiring`: the action was a MinorAcquisition step's;
/// `players_before`: the regionals' companies players held before it; Ruby's G1822 acquire_entity_minor leaves the
/// company in `@companies`, its close_corporation closes it there) where it was
/// (before the next company of the old order still listed). Any other drop is Ruby's too (a regional nobody bid on
/// leaves the stack in both).
pub fn sync_company_order(g: &mut SiteGame, before: &[String], players_before: &[String], acquiring: bool) {
    if !is_pnw(&g.game) {
        return;
    }
    let now = g.game.g().company_order.clone();
    if acquiring {
        // (a player's regional: Ruby's acquire_bank_minor deletes a bank regional's company, as the engine does)
        for c in before {
            if !now.contains(c) && players_before.contains(c) && !g.g1822.order_kept.contains(c) {
                g.g1822.order_kept.push(c.clone());
            }
        }
    }
    let mut prev = std::mem::take(&mut g.g1822.order_shadow);
    if prev.is_empty() {
        prev = before.to_vec();
    }
    let mut out = now.clone();
    for (i, c) in prev.iter().enumerate() {
        if now.contains(c) || !g.g1822.order_kept.contains(c) {
            continue;
        }
        let next = prev[i + 1..].iter().find(|x| out.contains(x)).cloned();
        match next.and_then(|n| out.iter().position(|x| *x == n)) {
            Some(at) => out.insert(at, c.clone()),
            None => out.push(c.clone()),
        }
    }
    g.g1822.order_shadow = out;
}

/// The corporation holding 1822PNW's coal token (P19's, type "coal") on the map, and its place "<hex>-<city>".
pub fn coal_token(game: &BaseGame) -> Option<(String, String)> {
    for h in &game.hexes {
        for (k, city) in h.tile.cities.iter().enumerate() {
            if let Some(t) = city.tokens.iter().flatten().find(|t| t.token_type == "coal") {
                return Some((t.corporation_id.clone(), format!("{}-{k}", h.id)));
            }
        }
    }
    None
}

/// `update_stored_winning_bids(player)`: the bid-box lots whose highest bid is the player's (site id).
pub fn update_stored_winning(g: &mut SiteGame, pid: u32) {
    let game = &g.game;
    if game.g1822.is_none() || game.rnd().kind != RoundKind::Stock {
        return;
    }
    let seat = g.seat(pid);
    let mut lots = game.bidbox_minors();
    lots.extend(game.bidbox_concessions());
    lots.extend(game.bidbox_privates());
    let winning: Vec<String> = lots.into_iter().filter(|c| game.g1822_highest_bid(c).is_some_and(|b| b.player == seat)).collect();
    let turn = game.turn;
    if g.g1822.stored_round != Some(turn) {
        g.g1822.stored_winning.clear();
        g.g1822.stored_round = Some(turn);
    }
    g.g1822.stored_winning.insert(pid, winning);
}

/// `stored_winning_bids(player)` of the stock round in progress.
pub fn stored_winning(g: &SiteGame, pid: u32) -> Vec<String> {
    if g.g1822.stored_round != Some(g.game.turn) {
        return Vec::new();
    }
    g.g1822.stored_winning.get(&pid).cloned().unwrap_or_default()
}

impl SiteGame {
    /// The engine's player id of a site player id.
    pub fn seat(&self, site: u32) -> u32 {
        site + self.seat_offset
    }
    /// The site's player id of an engine player id.
    pub fn site_id(&self, seat: u32) -> u32 {
        seat.saturating_sub(self.seat_offset)
    }
}

/// Ruby's `round.active_step` and its current entity (`step.current_entity`): (index, step, entity).
pub fn active(game: &BaseGame) -> Option<(usize, Step, Ent)> {
    if game.finished || game.g1822.is_none() {
        return None;
    }
    let bi = game.g1822_active_step()?;
    let step = game.rnd().steps[bi];
    let ent = game.g1822_step_current_entity(bi)?;
    Some((bi, step, ent))
}

/// Ruby's step class name (`step.class.name.split('::').last`): the engine's steps are named as Ruby's.
pub fn step_class(step: Step) -> String {
    format!("{step:?}")
}

/// Ruby's round name (`round.name`): "Stock Round", G1822's Choices round "Choose", "Operating Round".
pub fn round_name(game: &BaseGame) -> &'static str {
    match game.rnd().kind {
        RoundKind::Stock => "Stock Round",
        RoundKind::Choices => "Choose",
        RoundKind::Operating => "Operating Round",
        RoundKind::Merger => "Merger Round",
    }
}

/// Ruby's round short name (`round.class.short_name`): "SR", "Choices", "OR".
pub fn round_short(game: &BaseGame) -> &'static str {
    match game.rnd().kind {
        RoundKind::Stock => "SR",
        RoundKind::Choices => "Choices",
        RoundKind::Operating => "OR",
        RoundKind::Merger => "MR",
    }
}

/// A corporation's president (Ruby `corporation.owner`): a minor's owner, a major's president.
pub fn corp_owner(game: &BaseGame, sym: &str) -> Option<u32> {
    game.g1822_corp_president(sym)
}

/// Ruby `acting_for_entity(entity)`: the player who decides for an entity (a corporation's president, a company's
/// owner or its owning corporation's president), as an engine player id.
pub fn acting_for(game: &BaseGame, e: &Ent) -> Option<u32> {
    match e {
        Ent::Player(p) => Some(*p),
        Ent::Corp(c) => corp_owner(game, c),
        Ent::Company(co) => {
            let owner = game.co_owner(co);
            match owner.corp_sym() {
                Some(c) if owner.is_corporation() => corp_owner(game, c),
                _ => owner.player_id(),
            }
        }
    }
}

/// Ruby `active_players_id`, as site ids: the active step's active entities' players. (DiscardTrain's are
/// `crowded_corps.take(1)`, Engine::Step::DiscardTrain#active_entities: the first crowded company's president only,
/// as everywhere else the step's current entity's. Ruby's view lets another crowded company discard first, which the
/// generator doesn't offer and `act` refuses: docs/SITE_ENGINE_RS_1822.md §2.3 G3.)
pub fn active_players(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    let Some((_, _, ent)) = active(game) else { return Vec::new() };
    acting_for(game, &ent).map(|p| g.site_id(p)).into_iter().collect()
}

/// Ruby `step.actions(entity)` of the active step for its current entity (bot_view's `actions`).
pub fn ruby_actions(game: &BaseGame) -> Vec<String> {
    let Some((bi, _, ent)) = active(game) else { return Vec::new() };
    game.g1822_step_actions(bi, &ent).into_iter().map(str::to_string).collect()
}

/// The site's id of an engine entity: a player's site id, a corporation's or company's sym.
pub fn entity_site_id(g: &SiteGame, e: &Ent) -> String {
    match e {
        Ent::Player(p) => g.site_id(*p).to_string(),
        Ent::Corp(s) | Ent::Company(s) => s.clone(),
    }
}

/// Ruby's `engine.corporations` in its order: every corporation in play that hasn't closed (the 1822+ ones without
/// the expansion are never made; a closed one leaves).
pub fn members(game: &BaseGame) -> Vec<usize> {
    // (1822CA's Detroit-Duluth blocker "DD" is a Corporation Ruby keeps outside `@corporations`:
    // G1822CA#block_detroit_duluth)
    (0..game.corporations.len()).filter(|&i| !game.corporations[i].closed && !(is_ca(game) && game.corporations[i].sym == "DD")).collect()
}

/// Ruby `@game_end_reason` once the game is over.
pub fn end_reason(game: &BaseGame) -> &'static str {
    match game.g().game_end_reason.as_deref() {
        Some("bank") => "bank",
        Some("stock_market") => "stock_market",
        Some("final_phase") => "final_phase",
        Some("final_or") => "final_or",
        Some("dnf") => "dnf",
        Some(_) | None => "unknown",
    }
}

/// An action as the engine reads it: the site's player ids seated (`entity` of a player's action).
pub fn to_engine(g: &SiteGame, a: &Value) -> Value {
    let mut out = a.clone();
    let is_player = match a.get("entity_type").and_then(Value::as_str) {
        Some(t) => t == "player",
        // (no entity_type: a number that is one of the game's players)
        None => a.get("entity").and_then(|e| e.as_u64().or_else(|| e.as_str().and_then(|s| s.parse().ok()))).is_some_and(|p| {
            g.players.iter().any(|x| x.0 as u64 == p)
        }),
    };
    if is_player {
        let id = a.get("entity").and_then(|e| e.as_u64().or_else(|| e.as_str().and_then(|s| s.parse().ok())));
        if let Some(id) = id {
            out["entity"] = Value::from(id + g.seat_offset as u64);
        }
    }
    out
}

/// A move's wire form (`g1822_move_wire`) as the site names it: a player's entity by its site id.
pub fn to_site(g: &SiteGame, w: &Value) -> Value {
    let mut out = w.clone();
    if w.get("entity_type").and_then(Value::as_str) == Some("player") {
        if let Some(p) = w.get("entity").and_then(Value::as_u64) {
            out["entity"] = Value::from(g.site_id(p as u32));
        }
    }
    out
}

/// A holder's code in the site's terms: "p<site id>", "c<sym>", "bank".
pub fn holder_code(g: &SiteGame, e: &EntityId) -> String {
    if let Some(p) = e.player_id() {
        format!("p{}", g.site_id(p))
    } else if let Some(c) = e.corp_sym().filter(|_| e.is_corporation()) {
        format!("c{c}")
    } else {
        "bank".into()
    }
}

/// The engine's price of each route of a site `run_routes` (the shadow key's `last_action`): Ruby's `revenue_for`
/// on the position before the run (the engine's pricer of a record without revenues), or the recorded revenues
/// where it can't price them.
pub fn price_routes(g: &SiteGame, a: &Value) -> Vec<i32> {
    let Some(corp) = a.get("entity").and_then(Value::as_str) else { return Vec::new() };
    let Ok(crate::actions::Action::RunRoutes { routes, .. }) = super::json::action_from_json(a) else { return Vec::new() };
    let bare: Vec<crate::actions::RouteData> = routes.iter().map(|r| crate::actions::RouteData { revenue: None, ..r.clone() }).collect();
    if !g.game.corp_idx.contains_key(corp) {
        return Vec::new();
    }
    match g.game.g1822_price_recorded_routes(corp, &bare) {
        Ok(p) => p,
        Err(_) => routes.iter().map(|r| r.revenue.unwrap_or(0)).collect(),
    }
}

/// The family's phases' Ruby statuses (the title data's `PhaseDef.status`, Ruby's own words).
pub fn phase_status(game: &BaseGame) -> Vec<String> {
    game.title_def()
        .phases()
        .iter()
        .find(|p| p.name == game.phase.name)
        .map(|p| p.status.iter().map(|s| s.to_string()).collect())
        .unwrap_or_default()
}

/// The bot API's view facts for the family (`authority::bot_view`, contract K12): Ruby's `bot_view` values on the
/// position, the site's ids: the step's entity (`type` corporation for minors: Ruby's minors are corporations), its
/// class name and actions, the corporations with trains in Ruby's order, the depot's `depot_trains`.
pub fn bot_view(g: &mut SiteGame, mut out: Value) -> Value {
    let game = &g.game;
    let Some((_, step, ent)) = active(game) else { return out };
    let (id, etype, player) = match &ent {
        Ent::Player(p) => (serde_json::json!(g.site_id(*p)), "player", Some(g.site_id(*p))),
        Ent::Corp(c) => (serde_json::json!(c), "corporation", corp_owner(game, c).map(|p| g.site_id(p))),
        Ent::Company(c) => (serde_json::json!(c), "company", acting_for(game, &ent).map(|p| g.site_id(p))),
    };
    out["entity"] = serde_json::json!({"id": id, "type": etype, "player": player});
    out["step"] = serde_json::json!(step_class(step));
    out["actions"] = serde_json::json!(ruby_actions(game));
    let trains: Vec<Value> = members(game)
        .into_iter()
        .map(|i| &game.corporations[i])
        .filter(|c| !c.trains.is_empty())
        .map(|c| serde_json::json!([c.sym, c.trains.iter().map(|t| serde_json::json!({"id": t.id, "name": t.name})).collect::<Vec<_>>()]))
        .collect();
    out["trains"] = serde_json::json!(trains);
    // Ruby depot_trains: the next train, one of each later type already available, one of each discarded type
    let mut depot: Vec<Value> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    if let Some(t) = game.depot.trains.first() {
        names.push(t.name.clone());
        depot.push(serde_json::json!({"id": t.id, "name": t.name}));
    }
    for t in &game.depot.trains {
        if !names.contains(&t.name) && game.phase_available(t.available_on.as_deref()) {
            names.push(t.name.clone());
            depot.push(serde_json::json!({"id": t.id, "name": t.name}));
        }
    }
    let mut dn: Vec<String> = Vec::new();
    for t in &game.depot.discarded {
        if !dn.contains(&t.name) {
            dn.push(t.name.clone());
            depot.push(serde_json::json!({"id": t.id, "name": t.name}));
        }
    }
    out["depot"] = serde_json::json!(depot);
    out
}
