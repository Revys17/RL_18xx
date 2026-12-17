//! 1871's site layer (docs/SITE_ENGINE_RS_1871.md): "The Old Prince 1871", 3-4 players (Ruby's PLAYER_RANGE), people
//! only (no bot seat), dispatched at the entry points of `SiteGame`, `WasmGame` and `site_engine` by
//! `BaseGame::g1871`.
//!
//! The engine is `crate::g1871`, a step machine of its own that follows the newest upstream Ruby (tobymao 0721e11):
//! the pile-and-offer auction with its hidden auto-pass and auto-offer, the stock round with the Union Bank's
//! purchases, the exchanges, the PEIR's hand-off and the split with its auto-choices, the operating round with the
//! Hunslet, the emergency money and bankruptcy. The site layer reads its steps, entities and step state, decides
//! moves with its legal-move generator (`g1871_legal_moves_with(RULES)` filtered by the generator's own RESTRICTED
//! rule -- no train from a corporation another player acts for, no private another player owns, Union Bank purchases
//! only by its owner: Caleb's "own companies only" -- with no cross-player fallback; `act` and `check` on Ruby's set,
//! `RULES`) and keeps itself the records the shared step machine's hooks keep for 1830 and 1867.
//!
//! **The Union Bank** is Ruby's `Player.new(-1, 'Union Bank')`: a share holder and a president, out of the seats, the
//! turn order and the results. At the turn of a corporation it presides Ruby's `active_players` names the Union Bank's
//! owner (Base's `acting_for_player(entity.player)`, which G1871 maps from the Union Bank to its owner, before G1871
//! rejects the Union Bank itself), who acts for it (`acting_for_entity`); the site, the key and the bot view name the
//! same. Its emergency sales are posted with entity -1 by its owner.
//!
//! **The printed rules' switches** (`crate::g1871::rules::PDF_RULES`) are the lobby's optional rules (`rule_options`):
//! each offered as the reading that is not the default (today every default is the code's, so the lobby offers the
//! twelve `pdf_<x>`); flipping a default is its one line in `rules.rs`, and this list follows it.
//!
//! **Seat ids**: 1871's corporations and companies have letter syms ("Gt", "SB", "P3", "HSE"), so the site's player
//! ids are the engine's (`SiteGame::seat_offset` 0); "-1" is the Union Bank.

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
use crate::entities::EntityId;
use crate::g1871::{Ent, RoundKind, Step};
use crate::game::BaseGame;
use serde_json::{json, Value};

/// The site titles this layer plays (Ruby's `games.title`).
pub const TITLES: &[&str] = &[crate::title::g1871_data::TITLE];

/// The site's player range for 1871 (Ruby's PLAYER_RANGE; Caleb's decision: 3-4 players, people only).
pub const PLAYERS: (usize, usize) = (3, 4);

/// The Union Bank's player id (Ruby `Player.new(-1, 'Union Bank')`).
pub const UB_ID: i64 = -1;

/// Every optional-rule name the site plays for 1871: `pdf_<x>` and `code_<x>` of each printed-rules switch
/// (`crate::g1871::rules`). Upstream Ruby's meta has no optional rules of its own for 1871.
pub fn rules() -> Vec<String> {
    crate::g1871::rules::accepted_rule_names()
}

/// The words of each printed-rules switch, a name and a one-line description for EACH reading: (suffix, the printed
/// rules' reading (name, description), the 18xx.games code's reading (name, description)). The lobby offers whichever
/// reading is not the default under that reading's own name (`rule_options`), so flipping a default in `rules.rs`
/// `PDF_RULES` changes nothing here: the rule offered then is `code_<x>`, named and described as the code's reading.
/// The names are living-board's `titles/ruleWords.ts` (`SWITCHES_1871`) less their "Printed rules: " / "18xx.games: "
/// prefix, which `rule_options` adds.
pub const RULE_WORDS: &[(&str, (&str, &str), (&str, &str))] = &[
    ("km_revenue",
     ("King's Mail pays $60", "The King's Mail pays the PEIR $60 each operating round (the printed rules, 7.7)"),
     ("King's Mail pays $80", "The King's Mail pays the PEIR $80 each operating round, as 18xx.games plays it (the designer's 2023 value)")),
    ("bid_multiple_of_5",
     ("Bids in multiples of $5", "Every bid in the auction is a multiple of $5 (the printed rules, 5.2.2)"),
     ("Bids of any amount", "Any bid from the minimum up, as 18xx.games plays it")),
    ("forced_buy_ties_from_auctioneer",
     ("Forced buy: ties from the auctioneer", "When the receiver can't pay a forced buy, the richest player must; ties for the most cash go in seat order from the auctioneer (the printed rules, 5.2.4)"),
     ("Forced buy: ties from seat 1", "When the receiver can't pay a forced buy, the richest player must; ties for the most cash go in seat order from seat 1, as 18xx.games plays it")),
    ("first_sr_ties_from_last_auctioneer",
     ("First stock round: ties from the last auctioneer", "The first stock round's order breaks ties (equal cash) in seat order from the last item's auctioneer (a reading of the printed rules, 5.2.6)"),
     ("First stock round: ties from seat 1", "The first stock round's ties (equal cash) go in seat order from seat 1, as 18xx.games plays it (also the printed rules' other reading)")),
    ("unlimited_pool",
     ("No limit to the bank pool", "The market may hold any share of a company (the printed rules' cheat sheet)"),
     ("The market holds at most 80%", "The market holds at most 80% of a company, as 18xx.games plays it")),
    ("no_presidents_certificate_sale",
     ("President's certificate never sold", "The president's certificate is never sold, only passed between players and the Union Bank (the printed rules, 6.4)"),
     ("President's certificate may be sold", "The president's certificate may be sold once another holder has 20%, as 18xx.games plays it")),
    ("presidency_ties_in_turn_order",
     ("Presidency ties in turn order", "A tie for the presidency goes to the first in turn order (a reading of the printed rules, 6.6)"),
     ("Presidency ties after the old president", "A tie for the presidency goes to the first in turn order after the old president, as 18xx.games plays it")),
    ("vr_owner_only",
     ("Vernon River Bridge: owner only", "Only the Vernon River Bridge's owner may lay track on N18 while it is open (the printed rules' permission, read strictly)"),
     ("Vernon River Bridge with consent", "Anyone may lay track on N18 after confirming the Vernon River Bridge owner's consent (logged), as on 18xx.games")),
    ("ub_emr_order",
     ("Union Bank pays first, sales apart", "In a forced train buy of a company the Union Bank presides, the Union Bank pays and sells first, then its owner; each may sell a company's shares once, and the owner only what the Union Bank's cash leaves short (the printed rules' Union Bank card)"),
     ("Union Bank pays first, one sale a company", "In a forced train buy of a company the Union Bank presides, the Union Bank pays and sells first, then its owner; the two share one sale of each company's shares, as 18xx.games plays it")),
    ("emr_treasury_first",
     ("Forced train buy: the whole treasury first", "A company short of a forced train sells all its treasury shares in one sale first, then the president pays (the printed rules, 7.6.4)"),
     ("Forced train buy: the treasury first, any part", "A company short of a forced train sells treasury shares first, as many as it chooses, then the president pays, as 18xx.games plays it")),
    ("starting_cash",
     ("4 players start with $460", "At 4 players each starts with $460 (the printed rules' setup chart)"),
     ("4 players start with $480", "At 4 players each starts with $480, as 18xx.games plays it (the designer's 2023 value)")),
    ("private_values",
     ("Printed private values", "The privates' printed values: Railcar Ferry $140, Shipbuilding $70, Hunslet $130, Schreiber and Burpee $120, Union Bank $160 (the printed cards)"),
     ("The privates' 2023 values", "The privates' values as 18xx.games plays them: Railcar Ferry $120, Shipbuilding $90, Hunslet $110, Schreiber and Burpee $100, Union Bank $120 (the designer's 2023 values)")),
];

/// The prefix of a reading's name in the lobby: "Printed rules: " / "18xx.games: ".
fn reading_prefix(pdf: bool) -> &'static str {
    if pdf {
        "Printed rules: "
    } else {
        "18xx.games: "
    }
}

/// The lobby's optional rules for 1871 (`version()` and the title list): for each printed-rules switch, the reading
/// that is not the default, under that reading's own name ("Printed rules: ..." / "18xx.games: ...") with its one-line
/// description, and the default reading's words. The default is `rules.rs` `PDF_RULES`' (today every default is the
/// code's, so each offered rule is `pdf_<x>`); flipping one there flips it here, names and words included.
pub fn rule_options() -> Vec<Value> {
    rule_options_with(|suffix| crate::g1871::rules::PDF_RULES.iter().find(|r| r.0 == suffix).map_or(false, |r| r.1))
}

/// [`rule_options`] with the defaults given (`pdf_default(suffix)`: the printed reading is the default): the tests
/// check a flipped default's names and words without editing `rules.rs`.
pub fn rule_options_with(pdf_default: impl Fn(&str) -> bool) -> Vec<Value> {
    crate::g1871::rules::PDF_RULES
        .iter()
        .filter(|(_, _, implemented)| *implemented)
        .map(|(suffix, _, _)| {
            let dflt_pdf = pdf_default(suffix);
            let (pdf, code) = RULE_WORDS.iter().find(|w| w.0 == *suffix).map(|w| (w.1, w.2)).unwrap_or(((suffix, ""), (suffix, "")));
            // the reading offered, and the default's
            let (offered, default) = if dflt_pdf { (code, pdf) } else { (pdf, code) };
            let sym = if dflt_pdf { format!("code_{suffix}") } else { format!("pdf_{suffix}") };
            json!({"sym": sym, "short_name": format!("{}{}", reading_prefix(!dflt_pdf), offered.0), "desc": offered.1,
                   "default": default.1, "defaultName": format!("{}{}", reading_prefix(dflt_pdf), default.0),
                   "reading": if dflt_pdf { "code" } else { "pdf" }, "switch": suffix})
        })
        .collect()
}

/// Why the site does not play a 1871 table (`unsupported:` words), or None: 3-4 players, each rule one of the
/// engine's switches, no switch named both ways.
pub fn table_problem(players: usize, rules: &[String]) -> Option<String> {
    if !(PLAYERS.0..=PLAYERS.1).contains(&players) {
        return Some(format!("{players} players"));
    }
    let known = self::rules();
    if let Some(bad) = rules.iter().find(|r| !known.contains(r)) {
        return Some(format!("optional rule {bad}"));
    }
    crate::g1871::rules::check_construction(players, rules).err().map(|e| e.trim_start_matches("1871: ").to_string())
}

/// The site layer's own records and step state for 1871.
#[derive(Clone, Debug, Default)]
pub struct Records {
    /// The router's run at a position (the engine's action count there, the corporation, the routes): one router call
    /// serves the menu, the auto-route and the check
    pub route_cache: Option<(u64, String, Vec<crate::actions::RouteData>)>,
}

/// Ruby's `round.active_step` and its current entity (`step.current_entity`): (index, step, entity).
pub fn active(game: &BaseGame) -> Option<(usize, Step, Ent)> {
    if game.finished || game.g1871.is_none() {
        return None;
    }
    let bi = game.g1871_active_step()?;
    let step = game.r71().steps[bi];
    let ent = game.g1871_step_current_entity(bi)?;
    Some((bi, step, ent))
}

/// Ruby's step class name (`step.class.name.split('::').last`).
pub fn step_class(step: Step) -> String {
    step.ruby_name().to_string()
}

/// Ruby's round name (`round.name`).
pub fn round_name(game: &BaseGame) -> &'static str {
    match game.r71().kind {
        RoundKind::Auction => "Auction Round",
        RoundKind::Stock => "Stock Round",
        RoundKind::Operating => "Operating Round",
    }
}

/// Ruby's round short name (`round.class.short_name`) of a round kind.
pub fn short_of(kind: RoundKind) -> &'static str {
    match kind {
        RoundKind::Auction => "ISR",
        RoundKind::Stock => "SR",
        RoundKind::Operating => "OR",
    }
}

/// Ruby's round short name of the round now.
pub fn round_short(game: &BaseGame) -> &'static str {
    short_of(game.r71().kind)
}

/// A corporation's acting player (Ruby `acting_for_entity(corporation)`: its president, the Union Bank's owner for a
/// corporation the Union Bank presides): None before anyone is president.
pub fn corp_player(game: &BaseGame, sym: &str) -> Option<u32> {
    if !game.corp_idx.contains_key(sym) {
        return None;
    }
    game.g1871_corp_player(sym)
}

/// A corporation's president as the share table names it: Some(player id), Some(-1) the Union Bank, None nobody.
pub fn corp_president(game: &BaseGame, sym: &str) -> Option<i64> {
    let o = &game.g71().corps.get(sym)?.owner;
    if *o == crate::g1871::shares::ub_id() {
        Some(UB_ID)
    } else {
        o.player_id().map(i64::from)
    }
}

/// The Union Bank presides the corporation.
pub fn ub_presides(game: &BaseGame, sym: &str) -> bool {
    corp_president(game, sym) == Some(UB_ID)
}

/// Whether Ruby's `action.entity.player` of a posted action is the Union Bank (-1): the Union Bank itself, a
/// corporation it presides, a company such a corporation owns (`Action::Base.from_h` then keeps the action's `user`).
pub fn ruby_player_is_ub(game: &BaseGame, a: &Value) -> bool {
    let id = match a.get("entity") {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => return false,
    };
    let e = game.g1871_entity_typed(&id, a.get("entity_type").and_then(Value::as_str));
    ruby_player(game, &e) == Some(UB_ID)
}

/// The Union Bank company's owner (the player who acts for the Union Bank).
pub fn ub_owner(game: &BaseGame) -> Option<u32> {
    game.g1871_ub_owner()
}

/// Ruby `acting_for_entity(entity)` / `entity.player`: the player who decides for an entity (the Union Bank's owner
/// for the Union Bank; a company's owner, or its corporation's acting player).
pub fn acting_for(game: &BaseGame, e: &Ent) -> Option<u32> {
    match e {
        Ent::Player(p) => Some(*p),
        Ent::UnionBank => ub_owner(game),
        Ent::Corp(c) => corp_player(game, c),
        Ent::Company(c) => {
            let i = game.g1871_co_idx(c)?;
            let o = &game.companies[i].owner;
            o.player_id().or_else(|| o.corp_sym().and_then(|corp| corp_player(game, corp)))
        }
    }
}

/// The players not bankrupt (site ids).
fn solvent(g: &SiteGame) -> Vec<u32> {
    g.game.players.iter().filter(|p| !p.bankrupt).map(|p| g.site_id(p.id)).collect()
}

/// Ruby `entity.player` of the active entity (the Union Bank for a corporation it presides; a company's owner's).
fn ruby_player(game: &BaseGame, e: &Ent) -> Option<i64> {
    match e {
        Ent::Player(p) => Some(i64::from(*p)),
        Ent::UnionBank => Some(UB_ID),
        Ent::Corp(c) => corp_president(game, c),
        Ent::Company(c) => {
            let i = game.g1871_co_idx(c)?;
            let o = &game.companies[i].owner;
            o.player_id().map(i64::from).or_else(|| o.corp_sym().and_then(|corp| corp_president(game, corp)))
        }
    }
}

/// Ruby `active_players_id` (G1871#active_players: Base's `acting_for_player(entity.player)` of the active entities,
/// then the Union Bank rejected): the active step's current entity's player; the Union Bank's owner when the Union
/// Bank presides it (G1871#acting_for_player maps the Union Bank to its owner); every player not bankrupt when the
/// entity has no player.
pub fn active_players(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    let Some((_, _, ent)) = active(game) else { return Vec::new() };
    ruby_acting(g, ruby_player(game, &ent))
}

/// Ruby `acting_for_player(player)` of a Ruby `entity.player` (a player's id, the Union Bank's -1, or none), as Base's
/// `active_players` lists it: the player; the Union Bank's owner for the Union Bank; every player not bankrupt when
/// there is none (`players_.empty?`).
fn ruby_acting(g: &SiteGame, player: Option<i64>) -> Vec<u32> {
    match player {
        Some(UB_ID) => match ub_owner(&g.game) {
            Some(p) => vec![g.site_id(p)],
            None => solvent(g),
        },
        Some(p) => vec![g.site_id(p as u32)],
        None => solvent(g),
    }
}

/// Ruby `entity.player&.id` of an entity (the bot view's `entity.player`): a player's site id, -1 the Union Bank (a
/// corporation it presides, a company such a corporation owns, and the Union Bank itself), none.
pub fn ruby_player_site(g: &SiteGame, e: &Ent) -> Option<i64> {
    match ruby_player(&g.game, e) {
        Some(UB_ID) => Some(UB_ID),
        Some(p) => Some(i64::from(g.site_id(p as u32))),
        None => None,
    }
}

/// Ruby's `@round.current_entity`, also once the game is over (a finished game's round is left as it was).
pub fn ruby_current_entity(game: &BaseGame) -> Option<Ent> {
    if game.finished {
        if let Some(Ent::Player(p)) = game.g1871_round_entity() {
            return Some(Ent::Player(p));
        }
    }
    let bi = game.g1871_active_step()?;
    game.g1871_step_current_entity(bi)
}

/// Ruby's `active_players_id` once the game is over (set_game_state's `acting` of a finished game, the bot view's).
pub fn finished_acting(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    if let Some(a) = &g.acting_at_end {
        if !a.is_empty() {
            return a.clone();
        }
    }
    ruby_acting(g, ruby_current_entity(game).and_then(|e| ruby_player(game, &e)))
}

/// The players the site's menu offers the active step's moves to: the acting entity's player (the Union Bank's owner
/// for a corporation it presides); every player not bankrupt when it has none.
pub fn menu_players(g: &SiteGame) -> Vec<u32> {
    let game = &g.game;
    let Some((_, _, ent)) = active(game) else { return Vec::new() };
    match acting_for(game, &ent) {
        Some(p) => vec![g.site_id(p)],
        None => solvent(g),
    }
}

/// The first of `menu_players` (the one a single-seat tool acts as).
pub fn menu_player(g: &SiteGame) -> Option<u32> {
    menu_players(g).first().copied()
}

/// Who the site says is to act where it differs from Ruby's `active_players` (`Some`), else `None`: nowhere in 1871.
/// At the turn of a corporation the Union Bank presides Ruby names the Union Bank's owner (`active_players`), who has
/// the menu (`menu_players`), so the server's `acting`, the snapshot's `activePlayers` and the key are Ruby's list.
pub fn site_acting(_g: &SiteGame) -> Option<Vec<u32>> {
    None
}

/// The snapshot's `activePlayers` before the end: `site_acting`, else Ruby's `active_players`.
pub fn site_active_players(g: &SiteGame) -> Vec<u32> {
    site_acting(g).unwrap_or_else(|| active_players(g))
}

/// Ruby `step.actions(entity)` of the active step for its current entity (bot_view's `actions`).
pub fn ruby_actions(game: &BaseGame) -> Vec<String> {
    let Some((bi, _, ent)) = active(game) else { return Vec::new() };
    game.g1871_step_actions(bi, &ent).into_iter().map(str::to_string).collect()
}

/// The site's id of an engine entity: a player's id, "-1" the Union Bank, a corporation's or company's sym.
pub fn entity_site_id(g: &SiteGame, e: &Ent) -> String {
    match e {
        Ent::Player(p) => g.site_id(*p).to_string(),
        Ent::UnionBank => UB_ID.to_string(),
        Ent::Corp(s) | Ent::Company(s) => s.clone(),
    }
}

/// Ruby's `@corporations` in its order (the Mainline, the Shortline, the five other town companies, the PEIR, the six
/// branches), as indices into `game.corporations`.
pub fn members(game: &BaseGame) -> Vec<usize> {
    game.g71().corporations.iter().filter_map(|s| game.corp_idx.get(s).copied()).collect()
}

/// A corporation has been started (Ruby `ipoed`).
pub fn ipoed(game: &BaseGame, sym: &str) -> bool {
    game.g71().corps.get(sym).is_some_and(|c| c.ipoed)
}

/// A branch (CB SB MB BB WB HRB: no home, no capitalization).
pub fn is_branch(game: &BaseGame, sym: &str) -> bool {
    game.g71().corps.get(sym).is_some_and(|c| c.full_name.contains("Branch"))
}

/// A corporation's full name (Ruby `full_name`: the Mainline's and the Shortline's with " ML" / " SL").
pub fn full_name(game: &BaseGame, sym: &str) -> String {
    game.g71().corps.get(sym).map(|c| c.full_name.clone()).unwrap_or_else(|| sym.to_string())
}

/// Ruby `@game_end_reason` once the game is over.
pub fn end_reason(game: &BaseGame) -> &'static str {
    match game.g71().game_end_reason.as_deref() {
        Some("bankrupt") => "bankrupt",
        Some("final_phase") => "final_phase",
        Some("dnf") => "dnf",
        Some(_) | None => "unknown",
    }
}

/// A holder's code in the site's terms: "p<site id>", "ub" the Union Bank, "c<sym>", "market", "bank".
pub fn holder_code(g: &SiteGame, e: &EntityId) -> String {
    if *e == crate::g1871::shares::ub_id() {
        "ub".into()
    } else if let Some(p) = e.player_id() {
        format!("p{}", g.site_id(p))
    } else if let Some(c) = e.corp_sym().filter(|_| e.is_corporation()) {
        format!("c{c}")
    } else if e.is_market() {
        "market".into()
    } else {
        "bank".into()
    }
}

/// The 1871 extra fields of a site action, set on the engine before it (`Pending`, as the PyO3 entry reads them from
/// the action dict): `purchase_for` / `borrow_from` (when their `*_type` is "player" or absent), the entity's type
/// (the company SB against the corporation SB), a par's `share_price` id, the `percent`.
pub fn pending_of(a: &Value) -> crate::g1871::Pending {
    let int = |k: &str| -> Option<i64> {
        let ty = a.get(format!("{k}_type")).and_then(Value::as_str);
        if ty.is_some_and(|t| t != "player") {
            return None;
        }
        match a.get(k) {
            Some(Value::Number(n)) => n.as_i64(),
            Some(Value::String(s)) => s.parse().ok(),
            _ => None,
        }
    };
    crate::g1871::Pending {
        purchase_for: int("purchase_for"),
        borrow_from: int("borrow_from"),
        entity_type: a.get("entity_type").and_then(Value::as_str).map(str::to_string),
        share_price_id: a.get("share_price").and_then(Value::as_str).map(str::to_string),
        percent: a.get("percent").and_then(Value::as_i64).map(|x| x as i32),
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
    match crate::g1871::route::price_recorded(&g.game, corp, &bare) {
        Ok(p) => p,
        Err(_) => routes.iter().map(|r| r.revenue.unwrap_or(0)).collect(),
    }
}

/// Ruby `depot.depot_trains` (1871: the next train only; no train has `available_on`, nothing is discarded to the
/// depot).
pub fn depot_trains(game: &BaseGame) -> Vec<(String, String)> {
    game.g1871_depot_trains().into_iter().map(|t| (t.id, t.name)).collect()
}

/// A fresh router call for a corporation (debugging and timings: `site_replay --router-times`): whether it reports
/// itself exact.
pub fn router_exact(g: &SiteGame, corp: &str) -> bool {
    g.game.g1871_auto_routes(corp).exact
}

/// The bot API's view facts for 1871 (`authority::bot_view`, contract K12): Ruby's `bot_view` values on the position
/// (people only: no bot plays 1871; the view is the API's all the same).
pub fn bot_view(g: &mut SiteGame, mut out: Value) -> Value {
    let game = &g.game;
    let Some((_, step, ent)) = active(game) else { return out };
    // (`player` is Ruby's `entity.player&.id`: -1 where the Union Bank presides, as lib/bot_view.rb shows it)
    let player = ruby_player_site(g, &ent);
    let (id, etype) = match &ent {
        Ent::Player(p) => (json!(g.site_id(*p)), "player"),
        Ent::UnionBank => (json!(UB_ID), "player"),
        Ent::Corp(c) => (json!(c), "corporation"),
        Ent::Company(c) => (json!(c), "company"),
    };
    out["entity"] = json!({"id": id, "type": etype, "player": player});
    out["step"] = json!(step_class(step));
    out["actions"] = json!(ruby_actions(game));
    let trains: Vec<Value> = members(game)
        .into_iter()
        .map(|i| &game.corporations[i])
        .filter(|c| !c.trains.is_empty() && !c.closed)
        .map(|c| json!([c.sym, c.trains.iter().map(|t| json!({"id": t.id, "name": t.name})).collect::<Vec<_>>()]))
        .collect();
    out["trains"] = json!(trains);
    out["depot"] = json!(depot_trains(game).into_iter().map(|(id, name)| json!({"id": id, "name": name})).collect::<Vec<_>>());
    out
}
