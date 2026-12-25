//! The 1822 family's log lines (docs/SITE_ENGINE_RS_1822.md §4.2, §9.10): Ruby's words (the templates of
//! `Engine::Step::*`, `Engine::SharePool`, `Engine::Phase`, `Engine::Round::*` and `G1822*::*`) for what an action
//! did, read off the position before and after it, in Ruby's order. The main beats: round and phase headers, bids and
//! the bid boxes' resolution, passes, buys, sales, pars and conversions, presidencies, floats, price moves, the
//! companies' revenue at an operating round's start, who operates and their home stations, lays, stations, runs,
//! dividends, trains (their rusting and events), discards, acquisitions of privates and minors, the companies'
//! choices, debt, closes, the new player order. A beat Ruby writes that is missing here shows as fewer lines, never
//! as wrong state (the log is display only).
//!
//! Where the server's Ruby (MRI) and the Opal page write the same template differently, the site follows the Opal
//! page, what 18xx.games' players have always read: a dividend's "runs for X and pays half", "$10 per share", and an
//! Array interpolated into a line, "trains (2,L)" and "a token on hex A7" (MRI: `trains (["2", "L"])`,
//! `a token on hex ["A7"]`): `ruby_array`. Nothing on the server compares log text with MRI's.

use super::super::game::SiteGame;
use crate::actions::{Action, DividendKind};
use crate::core::SharePrice;
use crate::entities::EntityId;
use crate::g1822::family::Family;
use crate::g1822::{AcquireState, RoundKind, RunRoute, Step};
use crate::game::BaseGame;
use serde_json::Value;

include!("locations.rs");

/// The position before an action, as the log reads it.
pub struct Before {
    pub game: BaseGame,
    /// The active step's description before the action
    pub step_label: Option<String>,
    /// The turn's actions so far (Ruby's round.current_actions, for log_pass)
    pub turn: Vec<Value>,
}

pub fn before(g: &SiteGame, _raw: &Value) -> Before {
    Before { game: g.game.clone_for_search_without_log(), step_label: super::view::step_label(g), turn: g.turn_actions.clone() }
}

fn cur(game: &BaseGame) -> &'static str {
    super::currency(game)
}

fn money(game: &BaseGame, x: i32) -> String {
    format!("{}{x}", cur(game))
}

/// A Float Ruby's format_currency writes (a dividend per share), as the Opal page writes it: "10", "72.5".
fn num(x: f64) -> String {
    if x.fract() == 0.0 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

/// An Array interpolated into a line, as the Opal page writes it (Opal's `Array#to_s` is `join(",")`): `2,L`, `A7`
/// (the server's MRI writes `Array#inspect`, `["2", "L"]`).
fn ruby_array(items: &[String]) -> String {
    items.join(",")
}

fn pname(game: &BaseGame, pid: u32) -> String {
    game.players.iter().find(|p| p.id == pid).map(|p| p.name.clone()).unwrap_or_default()
}

fn coname(game: &BaseGame, sym: &str) -> String {
    game.title_def().companies().iter().find(|c| c.sym == sym).map(|c| c.name.to_string()).unwrap_or_else(|| sym.to_string())
}

fn holder_name(game: &BaseGame, e: &EntityId) -> String {
    if let Some(p) = e.player_id() {
        pname(game, p)
    } else if let Some(c) = e.corp_sym() {
        c.to_string()
    } else {
        "the bank".into()
    }
}

fn corp_closed(game: &BaseGame, sym: &str) -> bool {
    game.corp_idx.get(sym).is_none_or(|&i| game.corporations[i].closed)
}

/// A hex as the log names it: "L1 (London)".
fn hex_desc(game: &BaseGame, hex: &str) -> String {
    let table = if super::is_ca(game) {
        LOCATIONS_1822CA
    } else if super::is_pnw(game) {
        crate::title::g1822pnw_data::LOCATION_NAMES
    } else {
        LOCATIONS_1822
    };
    match table.iter().find(|(h, _)| *h == hex) {
        Some((_, loc)) => format!("{hex} ({loc})"),
        None => hex.to_string(),
    }
}

/// A corporation as Ruby's log names it (`corporation.name`, which is its sym: Engine::Corporation sets `@name = sym`
/// and keeps the long name as `full_name`).
fn cname(_game: &BaseGame, sym: &str) -> String {
    sym.to_string()
}

/// A hex as Ruby's `"#{hex.location_name} (#{hex.name})"` names it ("Seattle (H11)"; the bare hex without a location).
fn hex_loc(game: &BaseGame, hex: &str) -> String {
    let table = if super::is_pnw(game) { crate::title::g1822pnw_data::LOCATION_NAMES } else { LOCATIONS_1822 };
    match table.iter().find(|(h, _)| *h == hex) {
        Some((_, loc)) => format!("{loc} ({hex})"),
        None => hex.to_string(),
    }
}

/// An action's entity's name (a player's, a corporation's sym, a company's name).
fn ent_name(game: &BaseGame, id: &str) -> String {
    match game.g1822_entity(id) {
        crate::g1822::Ent::Player(p) => pname(game, p),
        crate::g1822::Ent::Corp(c) => c,
        crate::g1822::Ent::Company(c) => coname(game, &c),
    }
}

/// "-- Phase 1 (Operating Rounds: 1 | Train Limit: minor: 2, major: 4 | Available Tiles: Yellow) --"
fn phase_line_of(p: &crate::title::PhaseDef) -> String {
    let limit = match p.minor_train_limit {
        Some(m) => format!("minor: {m}, major: {}", p.train_limit),
        None => p.train_limit.to_string(),
    };
    let tiles: Vec<String> = p
        .tiles
        .iter()
        .map(|t| {
            let mut c = t.chars();
            c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
        })
        .collect();
    format!("-- Phase {} (Operating Rounds: {} | Train Limit: {limit} | Available Tiles: {}) --", p.name, p.operating_rounds, tiles.join(", "))
}

fn phase_line(game: &BaseGame) -> String {
    game.title_def().phases().iter().find(|p| p.name == game.phase.name).map(phase_line_of).unwrap_or_default()
}

/// The lines written before the first action: 1822CA's beta notice, the phase, the optional rules.
pub fn start(g: &SiteGame) -> Vec<String> {
    let game = &g.game;
    let mut out = Vec::new();
    if super::is_ca(game) {
        out.push("1822CA is currently considered 'beta', the rules implementation may allow illegal moves.".into());
        out.push("As the implementation improves, games that are not compatible with the latest version will be pinned but may be archived after 7 days.".into());
        out.push("Because of this we suggest not playing games that may take months to complete.".into());
    }
    out.push(phase_line(game));
    let rules: &[(&str, &str)] = &[
        ("plus_expansion", "1822+: 6 more minors and 3 more privates. The privates are categorized into trains (bidbox 1), track (bidbox 2) and other (bidbox 3) stacks."),
        ("plus_expansion_no_removals", "No Removals: (1822+) Use all 21 private companies instead of removing 3. "),
        ("plus_expansion_single_stack", "Single Stack: (1822+) The privates are not categorized, and fill the 3 bidboxes as in base 1822."),
        ("tax_haven_multiple", "Tax Haven Variant: P16 (Tax Haven) can use the cash it accumulates to buy 1 share per SR. Cannot own multiple shares of one corporation. To ensure P16 is present in 1822+, use the \"No Removals\" variant."),
        // 1822PNW's (Meta::OPTIONAL_RULES: the two removals have no desc)
        ("starting_packet", "Starting Packet Variant: Quick start setup for players new to 1822/1822PNW to jump right into operating round action."),
        ("remove_two_ls", "Remove two L/2 trains: "),
        ("remove_three_ls", "Remove three L/2 trains: "),
        // 1822CA's site rule (its Meta's words)
        ("small_mail_one_per_train", "Mail contracts: one train each (18xx.games): The mail contracts pay as 18xx.games pays them: each mail contract, Large or Small, needs a train of its own, so a company that runs fewer trains than it has mail contracts is paid only for the best of them. Without it (the printed P24 and P25), every Small Mail Contract pays the phase-based rate ($20 green, $30 brown, $40 grey) once the company operates any train, an L-train too, beside its Large Mail Contracts."),
    ];
    let used: Vec<&str> = rules.iter().filter(|(k, _)| game.optional_rules.iter().any(|r| r == k)).map(|(_, t)| *t).collect();
    if !used.is_empty() {
        out.push("Optional rules used in this game:".into());
        for t in used {
            out.push(format!(" * {t}"));
        }
    }
    let rule = |r: &str| game.optional_rules.iter().any(|x| x == r);
    // G1822#setup: 1822+ removes one private of the second stack (not the LCDR) and two of the third
    if !super::is_ca(game) && !super::is_pnw(game) && rule("plus_expansion") && !rule("plus_expansion_no_removals") {
        let f = game.fam();
        for bx in &f.plus_expansion_bidbox[1..] {
            for c in bx.iter().filter(|c| !game.g().company_order.iter().any(|x| x == *c) && !Family::is(f.company_lcdr, c)) {
                out.push(format!("{} has been removed from the game", coname(game, c)));
            }
        }
    }
    // G1822PNW#remove_l_trains
    let ls = if rule("remove_three_ls") { 3 } else if rule("remove_two_ls") { 2 } else { 0 };
    if super::is_pnw(game) && ls > 0 {
        out.push(format!("{ls} L/2 train(s) have been discarded"));
    }
    out
}

/// Game#log_share_price: "X's share price moves up and right from £A to £B", " (2 steps)" when a dividend moved it
/// right more than once (`steps`, the moves Ruby made, whether or not the market's edge let each one go).
fn price_line(game: &BaseGame, sym: &str, from: &SharePrice, to: &SharePrice, steps: u32) -> Option<String> {
    if (from.row, from.column) == (to.row, to.column) {
        return None;
    }
    let mut dirs = Vec::new();
    if to.row < from.row {
        dirs.push("up");
    }
    if to.row > from.row {
        dirs.push("down");
    }
    if to.column < from.column {
        dirs.push("left");
    }
    if to.column > from.column {
        dirs.push("right");
    }
    let jumps = if steps > 1 { format!(" ({steps} steps)") } else { String::new() };
    Some(format!("{sym}'s share price moves {} from {} to {}{jumps}", dirs.join(" and "), money(game, from.price), money(game, to.price)))
}

/// The other price moves of an action (a sale, the stock round's end), in Ruby's corporation order; `skip`: the ones
/// a dividend wrote.
fn price_moves(b: &BaseGame, a: &BaseGame, skip: &[String], out: &mut Vec<String>) {
    let mut moved: Vec<String> = a
        .corporations
        .iter()
        .filter(|c| !skip.contains(&c.sym) && c.share_price.is_some())
        .filter(|c| {
            b.corp_idx.get(c.sym.as_str()).and_then(|&bi| b.corporations[bi].share_price.as_ref()).is_some_and(|bp| {
                let sp = c.share_price.as_ref().unwrap();
                (bp.row, bp.column) != (sp.row, sp.column)
            })
        })
        .map(|c| c.sym.clone())
        .collect();
    b.g1822_sort_operating(&mut moved);
    for sym in moved {
        let (bi, ai) = (b.corp_idx[sym.as_str()], a.corp_idx[sym.as_str()]);
        let (Some(bp), Some(ap)) = (&b.corporations[bi].share_price, &a.corporations[ai].share_price) else { continue };
        out.extend(price_line(a, &sym, bp, ap, 0));
    }
}

/// Presidencies and floats that changed: "P becomes the president of X" (SharePool, at the transfer), "X floats".
fn floats_and_presidents(b: &BaseGame, a: &BaseGame, settled: &[String], out: &mut Vec<String>) {
    for c in &a.corporations {
        if settled.contains(&c.sym) {
            continue;
        }
        let Some(&bi) = b.corp_idx.get(c.sym.as_str()) else { continue };
        let bc = &b.corporations[bi];
        if c.corp_type == crate::title::CorpType::Major {
            let (bp, ap) = (b.g1822_corp_president(&c.sym), a.g1822_corp_president(&c.sym));
            if let Some(p) = ap.filter(|p| Some(*p) != bp) {
                out.push(format!("{} becomes the president of {}", pname(a, p), c.sym));
            }
        }
        if c.floated && !bc.floated {
            // G1822#float_corporation at full capitalisation: the treasury's shares to the market, then the par
            // money (Game#float_corporation's "receives")
            let full = bc.capitalization == crate::title::Capitalization::Full && c.corp_type == crate::title::CorpType::Major;
            if full {
                out.push(format!("{}'s remaining shares are transferred to the Market", c.sym));
            }
            out.push(format!("{} floats", c.sym));
            if full {
                out.push(format!("{} receives {}", c.sym, money(a, c.cash)));
            }
        }
    }
}

/// Every train of the position (the corporations', the depot's, the discard's): (id, name, owner's name).
fn all_trains(game: &BaseGame) -> Vec<(String, String, String)> {
    let mut v: Vec<(String, String, String)> = Vec::new();
    for c in &game.corporations {
        v.extend(c.trains.iter().map(|t| (t.id.clone(), t.name.clone(), c.sym.clone())));
    }
    v.extend(game.depot.trains.iter().map(|t| (t.id.clone(), t.name.clone(), "The Depot".to_string())));
    v.extend(game.depot.discarded.iter().map(|t| (t.id.clone(), t.name.clone(), "The Depot".to_string())));
    v
}

/// The phases that began (each its line: Phase#next!), the trains that rusted (Game#rust_trains!: "-- Event: 2 trains
/// rust (LNWR x1, The Depot x3) --", the owners in the order of Ruby's train list) and the trains' events
/// (G1822#event_*!), as Phase#buying_train! writes them.
fn phases(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    let defs = b.title_def().phases();
    let (bi, ai) = (defs.iter().position(|p| p.name == b.phase.name), defs.iter().position(|p| p.name == a.phase.name));
    if let (Some(bi), Some(ai)) = (bi, ai) {
        for p in defs.iter().take(ai + 1).skip(bi + 1) {
            out.push(phase_line_of(p));
        }
    }
    // the rust: when a type's first card leaves the depot (bought or exported; on its later cards no train is left to
    // rust), every card whose name rusts on it, in Ruby's train list order (the TRAINS, each type's cards in turn), by
    // owner: a corporation, or The Depot -- the depot's cards and those the stock rounds' ends removed from the game,
    // which Ruby keeps as the depot's (rust_trains! iterates `@depot.trains`, every card)
    let after: Vec<String> = all_trains(a).into_iter().map(|t| t.0).collect();
    let before: std::collections::HashMap<String, (String, String)> = all_trains(b).into_iter().map(|t| (t.0, (t.1, t.2))).collect();
    let tdefs = b.title_def().trains();
    let fam = b.fam();
    let rusts_on = |id: &str, name: &str| -> Option<&'static str> {
        let base = id.rsplit_once('-').map_or(name, |x| x.0);
        let ty = BaseGame::g1822_ca_base_type(name);
        if ty == base {
            (fam.trains)().into_iter().find(|d| d.name == base).and_then(|d| d.rusts_on)
        } else {
            (fam.train_variant)(base, ty).and_then(|v| v.3)
        }
    };
    let triggers: Vec<String> = b
        .depot
        .trains
        .iter()
        .filter(|t| t.id.ends_with("-0") && !a.depot.trains.iter().any(|x| x.id == t.id))
        .map(|t| BaseGame::g1822_base_name(t).to_string())
        .collect();
    for trig in triggers {
        let mut names: Vec<String> = Vec::new();
        let mut owners: Vec<(String, u32)> = Vec::new();
        for d in tdefs.iter().filter(|d| d.count > 0 && d.count != u32::MAX) {
            for k in 0..d.count {
                let id = format!("{}-{k}", d.name);
                let (name, owner, gone_before) = match before.get(&id) {
                    Some((n, o)) => (n.clone(), o.clone(), false),
                    None => (d.name.to_string(), "The Depot".to_string(), true),
                };
                if rusts_on(&id, &name) != Some(trig.as_str()) || (!gone_before && after.contains(&id)) {
                    continue;
                }
                if !names.contains(&name) {
                    names.push(name);
                }
                match owners.iter_mut().find(|o| o.0 == owner) {
                    Some(o) => o.1 += 1,
                    None => owners.push((owner, 1)),
                }
            }
        }
        if !owners.is_empty() {
            let list: Vec<String> = owners.iter().map(|(o, n)| format!("{o} x{n}")).collect();
            out.push(format!("-- Event: {} trains rust ({}) --", names.join(", "), list.join(", ")));
        }
    }
    for key in a.events_fired.iter().filter(|k| !b.events_fired.contains(k)) {
        let sym = key.trim_end_matches(":events");
        let events = tdefs.iter().find(|d| d.name == sym).map(|d| d.events).unwrap_or(&[]);
        for e in events {
            let line = match *e {
                "close_concessions" => "-- Event: Concessions close --",
                "full_capitalisation" => "-- Event: Major companies receive full capitalisation when floated --",
                "phase_revenue" => "-- Event: Phase revenue companies close with money returned to the bank --",
                "open_detroit_duluth" => "-- Event: the southern route connecting Detroit (Y29) and Duluth (P18) is now open --",
                _ => continue,
            };
            out.push(line.to_string());
        }
    }
}

/// The round that began (Ruby `new_stock_round` / `new_operating_round` / G1822's Choices), the new player order (G1822
/// reorder_players at every Choices → operating round, each player's cash as it was: before the companies' revenue),
/// an operating round's companies' revenue and its first operators.
fn transitions(b: &BaseGame, a: &BaseGame, doubled: Option<u32>, out: &mut Vec<String>) {
    let (rb, ra) = (b.rnd(), a.rnd());
    if (rb.kind, b.turn, rb.round_num) == (ra.kind, a.turn, ra.round_num) || a.finished {
        return;
    }
    let revenue = if ra.kind == RoundKind::Operating { company_revenue(a) } else { Vec::new() };
    if ra.kind == RoundKind::Operating && matches!(rb.kind, RoundKind::Stock | RoundKind::Choices) {
        let order: Vec<String> = a
            .players
            .iter()
            .map(|p| {
                let got: i32 = revenue.iter().filter(|r| r.0 == EntityId::player(p.id)).map(|r| r.1).sum();
                let double = if b.g().double_cash_choice.or(doubled) == Some(p.id) { " doubled" } else { "" };
                format!("{} ({}{double})", p.name, money(a, p.cash - got))
            })
            .collect();
        out.push(format!("-- New player order: {}", order.join(", ")));
    }
    match ra.kind {
        RoundKind::Stock => out.push(format!("-- Stock Round {} --", a.turn)),
        RoundKind::Operating => {
            out.push(format!("-- Operating Round {}.{} (of {}) --", a.turn, ra.round_num, a.g1822_operating_rounds_in_set()));
            out.extend(revenue.into_iter().map(|r| r.2));
        }
        RoundKind::Merger => {
            out.push(format!("-- Merger Round {}.{} (of {}) --", a.turn, ra.round_num, a.g1822_operating_rounds_in_set()))
        }
        _ => {}
    }
}

/// An operating round's start (Operating#setup: G1822#payout_companies): the phase-revenue companies' own takings
/// (set_private_revenues, not 1822PNW's), then each owned company's revenue to its owner, players first (in turn
/// order), then corporations (in operating order), then by revenue and name. (receiver, amount, line).
fn company_revenue(a: &BaseGame) -> Vec<(EntityId, i32, String)> {
    let f = a.fam();
    let mut out = Vec::new();
    let live = |c: &str| a.co_idx(c).map(|i| &a.companies[i]).filter(|co| !co.closed && !co.owner.is_none());
    if !super::is_pnw(a) {
        for c in &a.g().company_order {
            if let Some(co) = live(c).filter(|_| f.private_phase_revenue.contains(&c.as_str())) {
                out.push((EntityId::none(), 0, format!("{} collects {}", co.name, money(a, co.revenue))));
            }
        }
    }
    let mut corps: Vec<String> = a.corporations.iter().map(|c| c.sym.clone()).collect();
    a.g1822_sort_operating(&mut corps);
    let mut payees: Vec<((u32, usize), i32, String, EntityId)> = Vec::new();
    for c in &a.g().company_order {
        let Some(co) = live(c).filter(|co| co.revenue > 0) else { continue };
        let key = match (co.owner.player_id(), co.owner.corp_sym()) {
            (Some(p), _) => (0, a.players.iter().position(|x| x.id == p).unwrap_or(0)),
            (None, Some(s)) => (1, corps.iter().position(|x| x == s).unwrap_or(usize::MAX)),
            _ => continue,
        };
        payees.push((key, co.revenue, co.name.clone(), co.owner.clone()));
    }
    payees.sort_by(|x, y| (x.0, x.1, &x.2).cmp(&(y.0, y.1, &y.2)));
    for (_, rev, name, owner) in payees {
        out.push((owner.clone(), rev, format!("{} collects {} from {name}", holder_name(a, &owner), money(a, rev))));
    }
    out
}

/// The operators that began their turn within the action (Operating#start_operating): "P operates X", then its home
/// station (Game#place_home_token: "X places a token on H", or "X must choose city for home token"; LNWR's
/// destination token with it), and the steps it skipped at the start. 1822PNW's regional railways never operate.
fn operators(b: &BaseGame, a: &BaseGame, divs: &mut Vec<(String, Vec<String>)>, out: &mut Vec<String>) {
    let (rb, ra) = (b.rnd(), a.rnd());
    if a.finished {
        return;
    }
    let same = (rb.kind, b.turn, rb.round_num) == (ra.kind, a.turn, ra.round_num);
    let mut started: Vec<String> = Vec::new();
    if rb.kind == RoundKind::Operating && !same {
        started.extend(rb.entities.iter().skip(rb.entity_index + 1).cloned());
    }
    if ra.kind == RoundKind::Operating {
        let from = if same { rb.entity_index + 1 } else { 0 };
        if ra.entity_index + 1 > from {
            started.extend(ra.entities.iter().take(ra.entity_index + 1).skip(from).cloned());
        }
    }
    for sym in started {
        if corp_closed(a, &sym) || (super::is_pnw(a) && crate::g1822::pnw::REGIONALS.contains(&sym.as_str())) {
            continue;
        }
        let owner = a.g1822_president(&sym).and_then(|o| o.player_id()).map(|p| pname(a, p)).unwrap_or_default();
        out.push(format!("{owner} operates {sym}"));
        let (Some(&bi), Some(&ai)) = (b.corp_idx.get(sym.as_str()), a.corp_idx.get(sym.as_str())) else { continue };
        let (bt, at) = (&b.corporations[bi].tokens, &a.corporations[ai].tokens);
        // (a Merger round's merge places the new major's stations before it operates: no home token then)
        if bt.first().is_some_and(|t| !t.used) && at.first().is_some_and(|t| t.used) && rb.kind != RoundKind::Merger {
            out.push(format!("{sym} places a token on {}", at[0].city_hex_id));
            if sym == b.fam().two_home_corporation {
                if let Some(d) = a.g1822_destination(&sym) {
                    out.push(format!("{sym} places its destination token on {d}"));
                }
            }
        } else if !b.rnd().pending_tokens.iter().any(|p| p.corp == sym) && a.rnd().pending_tokens.iter().any(|p| p.corp == sym) {
            out.push(format!("{sym} must choose city for home token"));
        }
        // (its steps skipped at the start, Round#skip_steps: those passed before the one it acts at now)
        if ra.kind == RoundKind::Operating && ra.entities.get(ra.entity_index) == Some(&sym) {
            let last = a.g1822_active_step().unwrap_or(ra.steps.len());
            for i in 0..last {
                if !ra.passed[i] || !a.g1822_step_blocks(i) {
                    continue;
                }
                if ra.steps[i] == Step::Dividend {
                    take_dividend(divs, &sym, out);
                } else {
                    out.extend(skip_line(a, &sym, ra.steps[i]));
                }
            }
        }
    }
}

/// 1822PNW's Merger round: the minors Ruby's round skipped (Merge#log_skip, "X has no valid companies to merge with
/// and is skipped"): those between the one that acted (or the round's start) and the one acting now (or the round's
/// end), but a minor that has merged (Round#skip_steps passes over a closed entity silently). Written before the round
/// that follows it begins (`transitions` after these).
fn merger_skips(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    let (rb, ra) = (b.rnd(), a.rnd());
    let same_round = |x: &BaseGame, y: &BaseGame| (x.rnd().kind, x.turn, x.rnd().round_num) == (y.rnd().kind, y.turn, y.rnd().round_num);
    let skip = |e: &str| format!("{} has no valid companies to merge with and is skipped", cname(a, e));
    let mut lines = Vec::new();
    if rb.kind == RoundKind::Merger {
        // (the minor that acted is the one at the round's index before; the rest up to the minor acting now)
        let end = if same_round(b, a) { ra.entity_index } else { rb.entities.len() };
        for e in rb.entities.iter().take(end).skip(rb.entity_index + 1).filter(|e| !corp_closed(a, e)) {
            lines.push(skip(e));
        }
    }
    // (a whole Merger round within the action: an operating round ended from phase 2 and another round begun, Ruby's
    // Merger round between them skipping every minor in the operating order)
    let pnw_mr = |x: &BaseGame| crate::g1822::operating::ruby_to_i(&x.phase.name) >= 2;
    if rb.kind == RoundKind::Operating && !same_round(b, a) && ra.kind != RoundKind::Merger && !a.finished && pnw_mr(a) {
        out.push(format!("-- Merger Round {}.{} (of {}) --", b.turn, rb.round_num, b.g1822_operating_rounds_in_set()));
        for e in a.g1822_operating_order().into_iter().filter(|c| a.is_minor(c)) {
            out.push(skip(&e));
        }
    }
    if ra.kind == RoundKind::Merger && !same_round(b, a) {
        out.extend(lines);
        lines = Vec::new();
        // (a Merger round begun within the action: the round's header, then its minors skipped before the one acting)
        out.push(format!("-- Merger Round {}.{} (of {}) --", a.turn, ra.round_num, a.g1822_operating_rounds_in_set()));
        for e in ra.entities.iter().take(ra.entity_index).filter(|e| !corp_closed(a, e)) {
            out.push(skip(e));
        }
    }
    out.extend(lines);
}

/// Game#process_single_action's "• Action(pass) via Master Mode by: P" for a move its user made for another seat
/// (the action's entity's player: a player, a corporation's president, a company's owner's).
fn master_mode(g: &SiteGame, bg: &BaseGame, raw: &Value, ent: &str, out: &mut Vec<String>) {
    let Some(user) = raw.get("user").and_then(|u| u.as_u64().or_else(|| u.as_str().and_then(|s| s.parse().ok()))) else { return };
    let t = raw.get("type").and_then(Value::as_str).unwrap_or("");
    if t == "message" {
        return;
    }
    let player = match bg.g1822_entity(ent) {
        crate::g1822::Ent::Player(p) => Some(p),
        crate::g1822::Ent::Corp(c) => bg.g1822_president(&c).and_then(|o| o.player_id()),
        crate::g1822::Ent::Company(c) => {
            let o = bg.co_owner(&c);
            o.player_id().or_else(|| o.corp_sym().and_then(|s| bg.g1822_president(s)).and_then(|x| x.player_id()))
        }
    };
    // (the move's user is a site id; the engine's players are seated past the minors' numbers)
    if player.map(|p| u64::from(g.site_id(p))) != Some(user) {
        let name = g.players.iter().find(|p| u64::from(p.0) == user).map_or_else(|| "Owner".to_string(), |p| p.1.clone());
        out.push(format!("• Action({t}) via Master Mode by: {name}"));
    }
}

/// The stock round's players its BuySellParShares step passed over after the move (log_skip: "P has no valid actions
/// and passes"): those between the one that moved and the one to move now.
fn no_actions(bg: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    let (rb, ra) = (bg.rnd(), a.rnd());
    if rb.kind != RoundKind::Stock || ra.kind != RoundKind::Stock || bg.turn != a.turn || rb.entities.is_empty() {
        return;
    }
    let n = rb.entities.len();
    if ra.entity_index == rb.entity_index {
        return;
    }
    let mut i = (rb.entity_index + 1) % n;
    while i != ra.entity_index && i != rb.entity_index {
        if let Some(p) = rb.entities.get(i).and_then(|e| e.parse::<u32>().ok()) {
            out.push(format!("{} has no valid actions and passes", pname(bg, p)));
        }
        i = (i + 1) % n;
    }
}

/// Game#add_interest_player_loans! at the stock round's end: "P increases their loan by 50% ($45) to $134".
fn loan_interest(bg: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for p in &bg.players {
        let (was, now) = (bg.player_debt(p.id), a.player_debt(p.id));
        if was > 0 && now > was {
            out.push(format!("{} increases their loan by 50% ({}) to {}", p.name, money(a, now - was), money(a, now)));
        }
    }
}

/// Ruby BuySellParShares#log_pass after a stock round move that passes the turn.
fn log_pass(who: &str, turn: &[Value], out: &mut Vec<String>) {
    if turn.is_empty() {
        out.push(format!("{who} passes"));
        return;
    }
    let bought = turn.iter().any(|a| matches!(a.get("type").and_then(Value::as_str), Some("buy_shares" | "par")));
    let sold = turn.iter().any(|a| a.get("type").and_then(Value::as_str) == Some("sell_shares"));
    if bought && sold {
        return;
    }
    out.push(format!("{who} declines {} shares", if bought { "to sell" } else { "to buy" }));
}

/// The Track step's description (Step::Track#description on G1822#tile_lays: from phase 3 a major's second lay is
/// "Lay Track", or "Upgrade Track" -- Ruby's words -- once it has upgraded; a first lay "Lay/Upgrade Track").
fn track_description(bg: &BaseGame, corp: &str) -> &'static str {
    let r = bg.rnd();
    let major = bg.is_major(corp) && crate::g1822::operating::ruby_to_i(&bg.phase.name) >= 3;
    match (r.num_laid_track, major) {
        (0, _) => "Lay/Upgrade Track",
        (1, true) if r.upgraded_track => "Upgrade Track",
        _ => "Lay Track",
    }
}

/// The lines an action wrote.
pub fn explain(g: &SiteGame, b: &Before, raw: &Value, action: &Action) -> Vec<String> {
    let a = &g.game;
    let bg = &b.game;
    let mut out = Vec::new();
    // (lines written after the action's presidencies and floats: the turn's pass, a par's closing minor)
    let mut tail = Vec::new();
    let ent = action.entity_id().to_string();
    let who = ent_name(bg, &ent);
    let stock = bg.rnd().kind == RoundKind::Stock;
    let step = super::active(bg).map(|x| x.1);
    let mut divided: Vec<String> = Vec::new();
    let mut settled: Vec<String> = Vec::new();
    master_mode(g, bg, raw, &ent, &mut out);
    match action {
        Action::Bid { company_sym, price, .. } => {
            out.push(format!("{who} bids {} for {}", money(a, *price), coname(a, company_sym)));
            if stock && bg.rnd().bid_actions + 1 >= bg.fam().bidding_tokens_per_action {
                let mut turn = b.turn.clone();
                turn.push(raw.clone());
                log_pass(&who, &turn, &mut tail);
            }
        }
        Action::Pass { .. } if stock && matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Player(_)) => {
            log_pass(&who, &b.turn, &mut out);
        }
        Action::Pass { .. } if bg.rnd().kind == RoundKind::Choices => {
            // G1822::Step::Choose#log_pass
            out.push(format!("{who} passes choose"));
        }
        Action::Choose { choice, .. } if bg.rnd().kind == RoundKind::Choices && choice == "double" => {
            // G1822#company_made_choice_double_cash
            out.push(format!("{who} chooses to double actual cash holding when determining player turn order."));
        }
        Action::Pass { .. } if bg.rnd().kind == RoundKind::Operating => {
            // Step::Base#log_pass: "X passes <the step's description>"
            if step == Some(Step::Track) {
                out.push(format!("{who} passes {}", track_description(bg, &ent).to_lowercase()));
            } else if let Some(d) = b.step_label.as_deref() {
                out.push(format!("{who} passes {}", d.to_lowercase()));
            }
        }
        Action::BuyShares { corporation_sym, percent, .. } => {
            let price = spent(bg, a, &ent);
            let from = share_source(bg, raw);
            if ent == *corporation_sym {
                // SharePool#buy_shares of a corporation's own share: "redeems a 10% share " (no "of X"), two spaces;
                // the bundle's price
                let ci = bg.corp_idx[corporation_sym.as_str()];
                let unit = bg.corporations[ci].share_unit_percent.max(1) as i32;
                let price = bg.corporations[ci].share_price.as_ref().map_or(price, |sp| sp.price * (*percent as i32 / unit));
                out.push(format!("{who} redeems a {percent}% share  from {from} for {}", money(a, price)));
            } else {
                out.push(format!("{who} buys a {percent}% share of {corporation_sym} from {from} for {}", money(a, price)));
            }
            if stock && matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Player(_)) {
                let mut turn = b.turn.clone();
                turn.push(raw.clone());
                log_pass(&who, &turn, &mut tail);
            }
        }
        Action::SellShares { corporation_sym, percent, .. } => {
            let got = -spent(bg, a, &ent);
            // (SharePool: the bundle's share count, its percent over the share's unit: one 20% certificate is 2)
            let unit = bg.corp_idx.get(corporation_sym.as_str()).map_or(10, |&i| bg.corporations[i].share_unit_percent.max(1) as usize);
            let n = (*percent as usize / unit).max(1);
            let what = if n == 1 { format!("a {percent}% share") } else { format!("{n} shares") };
            let verb = if matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Corp(_)) { "issues" } else { "sells" };
            out.push(format!("{who} {verb} {what} of {corporation_sym} and receives {}", money(a, got)));
        }
        Action::Par { corporation_sym, share_price, .. }
            if super::is_pnw(bg) && bg.g1822_pnw_formation(corporation_sym, ent.parse().ok()) == crate::g1822::pnw::Formation::Convertable =>
        {
            // G1822PNW::Step::BuySellParShares#process_par of a convertible major (Ruby's words, its two spaces kept)
            let minor = bg.g1822_pnw_assoc_minor(corporation_sym).unwrap_or_default();
            out.push(format!("{who} converts associate minor {} to {corporation_sym} at  a par price of {}", cname(bg, &minor), money(a, *share_price)));
        }
        Action::Par { corporation_sym, share_price, .. } => {
            out.push(format!("{who} pars {corporation_sym} at {}", money(a, *share_price)));
            let concession = bg.g().par_via_exchange.get(corporation_sym).cloned().or_else(|| {
                bg.fam().concessions.iter().find(|(_, m)| *m == corporation_sym).map(|(c, _)| c.to_string())
            });
            let paid = spent(bg, a, &ent);
            match concession.filter(|c| bg.co_owner(c).player_id().is_some()) {
                Some(c) => {
                    // G1822 BuySellParShares#process_par: the president's share for the concession and the rest of
                    // its price (none when the concession covers it: "exchanges X for")
                    let ci = bg.corp_idx[corporation_sym.as_str()];
                    let pct = bg.corporations[ci].shares.first().map_or(20, |s| s.percent) as i32;
                    let value = bg.co_idx(&c).map_or(0, |i| bg.companies[i].value);
                    let price = share_price * (pct / 10) - value;
                    if price >= 0 {
                        out.push(format!("{who} exchanges {} and {} for a {pct}% share of {corporation_sym} from the Treasury", coname(a, &c), money(a, price)));
                    } else {
                        out.push(format!("{who} exchanges {} for a {pct}% share of {corporation_sym} from the Treasury", coname(a, &c)));
                    }
                }
                None => {
                    // (the president's certificate: 20%, or 1822CA's 10% once the concessions have closed)
                    let pct = bg.corp_idx.get(corporation_sym.as_str()).and_then(|&i| bg.corporations[i].shares.first()).map_or(20, |s| s.percent);
                    out.push(format!("{who} buys a {pct}% share of {corporation_sym} from the Treasury for {}", money(a, paid)))
                }
            }
            // 1822PNW after_par: a major parred straight from the market closes its associated minor's company
            if super::is_pnw(bg) {
                if let Some(minor) = bg.g1822_pnw_assoc_minor(corporation_sym) {
                    let co = format!("M{minor}");
                    if !bg.co_closed(&co) && a.co_closed(&co) {
                        tail.push(format!("Associated minor {minor} closes"));
                    }
                }
            }
            if stock {
                let mut turn = b.turn.clone();
                turn.push(raw.clone());
                log_pass(&who, &turn, &mut tail);
            }
        }
        Action::LayTile { hex_id, tile_id, .. } if super::act::is_cube(tile_id) => {
            // G1822PNW::Step::Track / SpecialTrack#place_builder_cube
            out.push(format!("{who} places builder cube on {hex_id}"));
        }
        Action::LayTile { hex_id, tile_id, rotation, .. } => {
            // (the company's owner before the lay: a private that closes on use, P2, has none after it; Ruby's
            // Tracker#lay_tile names the operating corporation, "LNWR (P2) lays tile ...")
            let corp = super::super::game::operator_in(bg, &ent);
            let cost = spent(bg, a, &corp);
            let name = tile_id.rsplit_once('-').map_or(tile_id.as_str(), |x| x.0);
            let spender = if super::is_pnw(bg) && matches!(ent.as_str(), "P16" | "P18" | "P19") {
                // G1822PNW::Step::SpecialTrack: the portage, boom town and coal companies lay as themselves
                // (`lay_tile(action)`: the company is the spender, named alone)
                coname(bg, &ent)
            } else if matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Company(_)) {
                let combo = raw.get("combo_entities").and_then(Value::as_array).map(|v| v.iter().filter_map(Value::as_str).collect::<Vec<_>>()).unwrap_or_default();
                let mut syms = vec![ent.clone()];
                syms.extend(combo.iter().map(|s| s.to_string()));
                format!("{corp} ({})", syms.join("+"))
            } else {
                corp.clone()
            };
            let spend = if cost > 0 { format!(" spends {} and", money(a, cost)) } else { String::new() };
            out.push(format!("{spender}{spend} lays tile #{name} with rotation {rotation} on {}", hex_desc(a, hex_id)));
        }
        Action::PlaceToken { hex_id, .. } => {
            // (the owner before: a private's station, 1822CA's P10, closes it)
            let corp = super::super::game::operator_in(bg, &ent);
            let cost = spent(bg, a, &corp);
            // Tokener#place_token: "HEX (LOC) " and the price log " for £X"
            let price = if cost > 0 { format!(" for {}", money(a, cost)) } else { String::new() };
            // Ruby Tokener#place_token: "SWR (P5) places a token on P43 (English Channel)" -- a private's ability names
            // it; the hex is the city's (the action names the city, `__tile:<tile>-<city>`)
            let via = if corp != ent { format!(" ({ent})") } else { String::new() };
            let hex = bg.g1822_resolve_hex(hex_id).unwrap_or_else(|_| hex_id.clone());
            if step == Some(Step::DestinationToken) {
                // G1822#place_destination_token
                out.push(format!("{corp} places its destination token on {hex}"));
            } else {
                out.push(format!("{corp}{via} places a token on {} {price}", hex_desc(a, &hex)));
            }
        }
        Action::Merge { corporation_sym, .. } if bg.rnd().kind == RoundKind::Merger => {
            // G1822PNW::Step::Merge#process_merge
            let (assoc, unassoc) = if bg.g1822_pnw_is_associated(&ent) { (ent.clone(), corporation_sym.clone()) } else { (corporation_sym.clone(), ent.clone()) };
            let major = bg.g1822_pnw_assoc_major(&assoc).unwrap_or_default();
            out.push(format!("{} and {} merge into {}", cname(bg, &assoc), cname(bg, &unassoc), cname(bg, &major)));
            out.extend(receives(bg, &assoc, &major));
            out.extend(receives(bg, &unassoc, &major));
        }
        Action::Choose { choice, .. } if step == Some(Step::MinorAcquisition) && bg.rnd().acquire_state == AcquireState::ChooseToken => {
            acquisition(bg, &ent, choice, &mut out);
        }
        Action::Choose { choice, .. } if step == Some(Step::Dividend) => {
            // G1822::Step::Dividend#process_choose: the extra (2P / LP) train's own dividend
            let text = match choice.as_str() {
                "payout" => "pay out",
                "withhold" => "withhold",
                "half" => "half pay",
                _ => "",
            };
            if let Some(tid) = bg.g1822_find_extra_train(&ent) {
                let name = train_name(bg, &tid);
                out.push(format!("{ent} chooses to {text} with the {name} train"));
            }
        }
        Action::Choose { .. } if step == Some(Step::Route) => {
            // G1822::Step::Route#process_choose (the pullman), 1822CA's (the grain train, a choice skipped)
            let (rb, ra) = (bg.rnd(), a.rnd());
            if rb.pullman_train.is_none() && ra.pullman_train.is_some() {
                let name = ra.pullman_original.as_ref().map(|x| x.0.clone()).unwrap_or_default();
                out.push(format!("{ent} attaches the pullman to a {name} train"));
            } else if rb.ca.grain_train.is_none() && ra.ca.grain_train.is_some() {
                let name = ra.ca.grain_original.clone().unwrap_or_default();
                out.push(format!("{ent} attaches the grain train to a {name} train"));
            } else if !rb.ca.skipped_pullman && ra.ca.skipped_pullman {
                out.push(format!("{ent} skips attaching pullman"));
            } else if !rb.ca.skipped_grain && ra.ca.skipped_grain {
                out.push(format!("{ent} skips attaching grain train"));
            }
        }
        Action::Choose { choice, .. } if step == Some(Step::AssignSawmill) => {
            // G1822CA::Step::AssignSawmill#process_choose
            let hex = a.g().ca.sawmill_hex.clone().unwrap_or_default();
            match choice.as_str() {
                "open" => out.push(format!("Open Sawmill token placed on {} for a $20 bonus to the total revenue of any corporation's routes that include that location", hex_desc(a, &hex))),
                "closed" => out.push(format!(
                    "Closed Sawmill token placed on {} for a $10 bonus to the total revenue of {}'s routes which include that location",
                    hex_desc(a, &hex),
                    bg.rnd().ca.sawmill_assigner.clone().unwrap_or_default()
                )),
                _ => {}
            }
        }
        Action::Choose { choice, .. } if super::is_pnw(bg) => {
            settled.extend(pnw_choose(bg, a, &who, choice, &mut out));
        }
        Action::ChooseAbility { entity_id, choice } if Family::is(bg.fam().company_osth, entity_id) && stock => {
            // G1822#company_made_choice_osth, then BuySellParShares#log_pass for the owner
            let owner = bg.co_owner(entity_id).player_id().unwrap_or(0);
            let corp = choice.split('_').next().unwrap_or("");
            let paid = spent(bg, a, &owner.to_string());
            if paid > 0 {
                out.push(format!("{} spends {} and Tax Haven gains a share of {corp}.", pname(bg, owner), money(a, paid)));
            } else {
                let from = if choice.ends_with("_ipo") { "Treasury" } else { "market" };
                let price = bg.g().tax_haven_cash - a.g().tax_haven_cash;
                out.push(format!("Tax Haven ({}) buys a 10% share of {corp} from the {from} for {}", pname(bg, owner), money(a, price)));
            }
            let mut turn = b.turn.clone();
            turn.push(raw.clone());
            log_pass(&pname(bg, owner), &turn, &mut tail);
        }
        Action::ChooseAbility { entity_id, choice } => company_choice(bg, entity_id, choice, &mut out),
        Action::Assign { target, .. } => {
            // Engine::Step::Assign#process_assign
            out.push(format!("{} is assigned to {target}", coname(a, &ent)));
        }
        Action::Pass { .. } if bg.rnd().kind == RoundKind::Merger => {
            out.push(format!("{} passes merge corporation", cname(bg, &ent)));
        }
        Action::HexToken { hex_id, .. } => {
            out.push(format!("{who} places its destination token on {hex_id}"));
        }
        Action::RunRoutes { routes, .. } => {
            for r in routes {
                let train = bg.corporations.iter().flat_map(|c| c.trains.iter()).find(|t| t.id == r.train_name).map(|t| t.name.clone()).unwrap_or_default();
                let rs = raw
                    .get("routes")
                    .and_then(Value::as_array)
                    .and_then(|v| v.iter().find(|x| x.get("train").and_then(Value::as_str) == Some(r.train_name.as_str())))
                    .and_then(|x| x.get("revenue_str").and_then(Value::as_str))
                    .map(str::to_string)
                    .unwrap_or_else(|| r.hexes.join("-"));
                out.push(format!("{who} runs a {train} train for {}: {rs}", money(a, r.revenue.unwrap_or(0))));
            }
        }
        Action::Dividend { kind, .. } => {
            let kind = match kind {
                DividendKind::Payout => "payout",
                DividendKind::Half => "half",
                _ => "withhold",
            };
            let routes = bg.rnd().routes.clone();
            dividend(bg, a, &ent, kind, &routes, &bg.rnd().extra_train_choice, &mut out);
            divided.push(ent.clone());
        }
        Action::BuyTrain { train_name, price, exchange, .. } => {
            // Step::BuyTrain#buy_train_action: the president's contribution, then the purchase at the action's price
            let name = raw.get("variant").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| train_name_any(bg, a, train_name));
            if exchange.is_some() {
                out.push(format!("{who} upgrades an L train to a 2 train for {}", money(a, *price)));
            } else {
                let remaining = price - cash_of(bg, &ent);
                if remaining > 0 {
                    if let Some(p) = bg.g1822_president(&ent).and_then(|o| o.player_id()) {
                        // Game#try_take_player_loan, then the contribution
                        let pcash = bg.players.iter().find(|x| x.id == p).map_or(0, |x| x.cash);
                        if remaining > pcash {
                            out.push(format!(
                                "{} takes a loan of {} from The Bank. With 50% interest, the total amount owed is {}.",
                                pname(bg, p),
                                money(a, remaining - pcash),
                                money(a, ((remaining - pcash) * 3 + 1) / 2)
                            ));
                        }
                        out.push(format!("{} contributes {}", pname(bg, p), money(a, remaining)));
                    }
                }
                // (the train that came to the buyer, where it was: an old record names a depot train by the id
                // another corporation's train has)
                let came = a.corp_idx.get(ent.as_str()).and_then(|&ai| {
                    let had: Vec<&String> = bg.corp_idx.get(ent.as_str()).map(|&bi| bg.corporations[bi].trains.iter().map(|t| &t.id).collect()).unwrap_or_default();
                    a.corporations[ai].trains.iter().find(|t| !had.contains(&&t.id)).map(|t| t.id.clone())
                });
                let train_name = came.as_ref().unwrap_or(train_name);
                let source = if bg.depot.discarded.iter().any(|t| t.id == *train_name) {
                    "The Discard".to_string()
                } else if bg.depot.trains.iter().any(|t| t.id == *train_name) {
                    "The Depot".to_string()
                } else if let Some(c) = bg.corporations.iter().find(|c| c.trains.iter().any(|t| t.id == *train_name)) {
                    c.sym.clone()
                } else {
                    "The Depot".to_string()
                };
                out.push(format!("{who} buys a {name} train for {} from {source}", money(a, *price)));
            }
        }
        Action::DiscardTrain { train_name, .. } => {
            let name = bg.corporations.iter().flat_map(|c| c.trains.iter()).find(|t| t.id == *train_name).map(|t| t.name.clone()).unwrap_or_default();
            // G1822::Step::DiscardTrain: an extra train (2P, LP, P+, 1822CA's grain train) leaves the game
            if a.depot.discarded.iter().any(|t| t.id == *train_name) {
                out.push(format!("{who} discards {name}"));
            } else {
                out.push(format!("{who} discards {name}, {name} is removed from the game"));
            }
        }
        Action::AcquireCompany { company_sym, .. } if super::is_pnw(bg) && company_sym == "P20" => {
            // G1822PNW::Step::AcquireCompany#process_acquire_company: P20 (Backroom Negotiations) only closes
        }
        Action::AcquireCompany { company_sym, .. } => {
            let owner = holder_name(bg, &bg.co_owner(company_sym));
            out.push(format!("{who} acquires {} from {owner}", coname(a, company_sym)));
            // G1822#on_acquired_phase_revenue / on_acquired_train
            if let Some(Some(cash)) = bg.g().phase_revenue.get(company_sym.as_str()) {
                out.push(format!("{who} gains {}", money(a, *cash)));
            }
            if let (Some(&bi), Some(&ai)) = (bg.corp_idx.get(ent.as_str()), a.corp_idx.get(ent.as_str())) {
                let had: Vec<&String> = bg.corporations[bi].trains.iter().map(|t| &t.id).collect();
                for t in a.corporations[ai].trains.iter().filter(|t| !had.contains(&&t.id)) {
                    out.push(format!("{who} gains a {} train", t.name));
                }
            }
        }
        Action::PayoffPlayerDebt { .. } | Action::PayoffPlayerDebtPartial { .. } => {
            let seat = ent.parse::<u32>().unwrap_or(0);
            let paid = bg.player_debt(seat) - a.player_debt(seat);
            // Game#payoff_player_loan
            out.push(if a.player_debt(seat) == 0 {
                format!("{who} pays off their loan of {}.", money(a, paid))
            } else {
                format!("{who} pays {} toward their loan. {} is still owed.", money(a, paid), money(a, a.player_debt(seat)))
            });
        }
        _ => {}
    }
    // a minor's dividend (G1822::Step::Dividend#skip!: half when it ran, else withhold) and a major's that had nothing
    // to pay (base skip!: withhold), within this action: written where Round#skip_steps reaches the Dividend step
    let mut divs: Vec<(String, Vec<String>)> = Vec::new();
    for (sym, n) in &a.g().operating_history {
        if divided.contains(sym) || *n <= bg.g().operating_history.get(sym).copied().unwrap_or(0) {
            continue;
        }
        let routes: Vec<RunRoute> = match action {
            Action::RunRoutes { entity_id, routes, .. } if entity_id == sym => routes
                .iter()
                .map(|r| RunRoute {
                    train_id: r.train_name.clone(),
                    revenue: r.revenue.unwrap_or(0),
                    subsidy: 0,
                    connections: r.connections.clone(),
                    hexes: r.hexes.clone(),
                    nodes: r.nodes.clone(),
                })
                .collect(),
            _ => Vec::new(),
        };
        let total: i32 = routes.iter().map(|r| r.revenue).sum();
        let kind = if a.is_minor(sym) && total > 0 { "half" } else { "withhold" };
        let mut lines = Vec::new();
        dividend(bg, a, sym, kind, &routes, "", &mut lines);
        divs.push((sym.clone(), lines));
        divided.push(sym.clone());
    }
    // the stock round's end (G1822::Round::Stock#finish_round): the bid boxes, the minors no one bid for
    let sr_end = bg.rnd().kind == RoundKind::Stock && !(a.rnd().kind == RoundKind::Stock && a.turn == bg.turn);
    let mut removal = Vec::new();
    if sr_end {
        settled.extend(bids_settled(bg, a, &mut out));
        no_bids(bg, &mut out, &mut removal);
    }
    // (1822PNW: a merge or a conversion makes its major floated without Ruby's float line, `floated = true`)
    if super::is_pnw(a) && (bg.rnd().kind == RoundKind::Merger || (stock && matches!(action, Action::Choose { .. }))) {
        settled.extend(a.corporations.iter().filter(|c| c.corp_type == crate::title::CorpType::Major).map(|c| c.sym.clone()));
    }
    floats_and_presidents(bg, a, &settled, &mut out);
    out.extend(tail);
    no_actions(bg, a, &mut out);
    phases(bg, a, &mut out);
    out.extend(removal);
    if sr_end {
        loan_interest(bg, a, &mut out);
    }
    // (a home station a lay or a station made ambiguous: Game#place_home_token's question)
    for c in &a.rnd().pending_tokens {
        let new = !bg.rnd().pending_tokens.iter().any(|p| p.corp == c.corp);
        let starts = a.rnd().kind == RoundKind::Operating && !(bg.rnd().kind == RoundKind::Operating && bg.rnd().entity_index == a.rnd().entity_index && bg.turn == a.turn && bg.rnd().round_num == a.rnd().round_num) && a.rnd().entities.get(a.rnd().entity_index) == Some(&c.corp);
        if new && !starts && c.token_idx == 0 {
            out.push(format!("{} must choose city for home token", c.corp));
        }
    }
    price_moves(bg, a, &divided, &mut out);
    let mut used = vec![ent.clone()];
    used.extend(raw.get("combo_entities").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(str::to_string));
    closes(bg, a, &used, &mut out);
    // Round#skip_steps after the action: the acting operator's steps passed over
    let by_company = matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Company(_));
    operator_skips(bg, a, by_company, &mut divs, &mut out);
    let mut later = Vec::new();
    // (the double cash taken by this move: G1822's choice, read at the reorder)
    let doubled = match action {
        Action::Choose { choice, .. } | Action::ChooseAbility { choice, .. } if choice == "double" => match bg.g1822_entity(&ent) {
            crate::g1822::Ent::Player(p) => Some(p),
            crate::g1822::Ent::Company(c) => bg.co_owner(&c).player_id(),
            crate::g1822::Ent::Corp(_) => None,
        },
        _ => None,
    };
    if super::is_pnw(a) {
        // (a Merger round's skipped minors, then the round that follows it; a Merger round begun here: its header and
        // skips, written by merger_skips, so transitions leaves that header out)
        let mut t = Vec::new();
        transitions(bg, a, doubled, &mut t);
        let header = t.iter().position(|l| l.starts_with("-- Merger Round"));
        merger_skips(bg, a, &mut later);
        later.extend(t.into_iter().enumerate().filter(|(i, _)| Some(*i) != header).map(|x| x.1));
    } else {
        transitions(bg, a, doubled, &mut later);
    }
    // (an automatic dividend not reached by the skips above, e.g. of an operator that finished within the action)
    for (_, lines) in divs.drain(..) {
        out.extend(lines);
    }
    out.extend(later);
    operators(bg, a, &mut divs, &mut out);
    out
}

/// A skipped step's line (Step::Base#log_skip: "X skips <description>", only when the step hasn't acted), with the
/// family's overrides: BuyTrain's "automatically skips buy trains because it has no room for more trains", only a
/// major's for MinorAcquisition and IssueShares, none for DestinationToken, FirstTurnHousekeeping, 1822CA's
/// AcquisitionTrack (Dividend's skip! pays the dividend: `divs`). `g`: the position the step is skipped at.
fn skip_line(g: &BaseGame, sym: &str, step: Step) -> Option<String> {
    let major = g.is_major(sym);
    let what = match step {
        Step::Token => "place a token".to_string(),
        Step::Route => "run routes".to_string(),
        Step::AcquireCompany => "acquire private companies".to_string(),
        Step::Track => track_description(g, sym).to_lowercase(),
        Step::BuyTrain => {
            let n = g.corp_idx.get(sym).map_or(0, |&i| g.corporations[i].trains.len()) as u32;
            if n >= g.g1822_train_limit(sym) {
                return Some(format!("{sym} automatically skips buy trains because it has no room for more trains"));
            }
            "buy trains".to_string()
        }
        Step::MinorAcquisition if major => "acquire a minor".to_string(),
        Step::IssueShares if major => "issue or redeem shares".to_string(),
        _ => return None,
    };
    Some(format!("{sym} skips {what}"))
}

/// The automatic dividend of `sym`, if this action paid one (written once).
fn take_dividend(divs: &mut Vec<(String, Vec<String>)>, sym: &str, out: &mut Vec<String>) {
    if let Some(i) = divs.iter().position(|d| d.0 == sym) {
        out.extend(divs.remove(i).1);
    }
}

/// Round#skip_steps after the action, for the operator that was acting: the steps after the one that took the action
/// that it passed over (those passed now, while it still operates; else every step left in its turn that can block),
/// in order, its automatic dividend at the Dividend step.
fn operator_skips(bg: &BaseGame, a: &BaseGame, by_company: bool, divs: &mut Vec<(String, Vec<String>)>, out: &mut Vec<String>) {
    let (rb, ra) = (bg.rnd(), a.rnd());
    if rb.kind != RoundKind::Operating {
        return;
    }
    let (Some(e), Some(p)) = (rb.entities.get(rb.entity_index).cloned(), bg.g1822_active_step()) else { return };
    let same = ra.kind == RoundKind::Operating && (bg.turn, rb.round_num, rb.entity_index) == (a.turn, ra.round_num, ra.entity_index);
    // (a company's ability moved through another step -- a special lay -- so the active step itself may be passed over)
    let first = if by_company { p } else { p + 1 };
    for i in first..rb.steps.len() {
        if rb.passed[i] {
            continue;
        }
        let step = rb.steps[i];
        let skipped = if same {
            ra.passed.get(i).copied().unwrap_or(false)
        } else {
            !matches!(step, Step::DiscardTrain | Step::PendingToken) && bg.g1822_step_blocks(i)
        };
        if !skipped {
            continue;
        }
        if step == Step::Dividend {
            take_dividend(divs, &e, out);
        } else if !rb.acted[i] {
            out.extend(skip_line(if same { a } else { bg }, &e, step));
        }
    }
}

/// A train's name by id on either position (the depot's, a corporation's, the discard's).
fn train_name_any(b: &BaseGame, a: &BaseGame, id: &str) -> String {
    for g in [b, a] {
        if let Some(t) = all_trains(g).into_iter().find(|t| t.0 == id) {
            return t.1;
        }
    }
    String::new()
}

fn train_name(b: &BaseGame, id: &str) -> String {
    all_trains(b).into_iter().find(|t| t.0 == id).map(|t| t.1).unwrap_or_default()
}

/// One company's dividend (G1822PNW / G1822 Dividend#process_dividend): 1822PNW's portage fee to P16's corporation,
/// the run's payout (log_run_payout: "runs for X and pays half", "withholds", "does not run", "earns subsidy of"), the
/// shares' payout (payout_shares: the players' and the treasury's own shares, the highest first, then the tax
/// haven's), the price move with its steps.
fn dividend(bg: &BaseGame, a: &BaseGame, sym: &str, kind: &str, routes: &[RunRoute], extra: &str, out: &mut Vec<String>) {
    let Some(&ci) = bg.corp_idx.get(sym) else { return };
    let corp = &bg.corporations[ci];
    if super::is_pnw(bg) && !bg.co_closed("P16") {
        if let Some(owner) = bg.co_owner("P16").corp_sym() {
            let fee: i32 = routes.iter().map(|r| bg.g1822_pnw_portage_penalty(sym, &BaseGame::g1822_pnw_route_hexes(r))).sum();
            if fee > 0 {
                out.push(format!("{owner} receives {} usage fee for portage tiles", money(a, fee)));
            }
        }
    }
    let total: i32 = routes.iter().map(|r| r.revenue).sum();
    let unit = corp.share_unit_percent.max(1) as i32;
    let ts = (100 / unit).max(1);
    let minor = bg.is_minor(sym);
    let payout_of = |kind: &str, revenue: i32| -> (i32, f64) {
        match kind {
            "payout" => (0, revenue as f64 / ts as f64),
            "half" => {
                let half = revenue / 2;
                let w = if minor { half } else { (half / ts) * ts };
                (w, (revenue - w) as f64 / ts as f64)
            }
            _ => (revenue, 0.0),
        }
    };
    let extra_train = if extra.is_empty() { None } else { bg.g1822_find_extra_train(sym) };
    let (corp_part, per_share) = match extra_train {
        Some(tid) => {
            let er = routes.iter().find(|r| r.train_id == tid).map_or(0, |r| r.revenue);
            let (ec, eps) = payout_of(extra, er);
            let (bc, bps) = payout_of(kind, total - er);
            (ec + bc, eps + bps)
        }
        None => payout_of(kind, total),
    };
    let subsidy = if routes.is_empty() {
        0
    } else if bg.rnd().routes.len() == routes.len() && bg.rnd().routes.iter().zip(routes).all(|(x, y)| x.train_id == y.train_id) {
        bg.g1822_routes_subsidy(sym)
    } else if !bg.companies_of(&EntityId::corporation(sym)).is_empty() {
        let mut t = bg.clone_for_search_without_log();
        t.rndm().routes = routes.to_vec();
        t.g1822_routes_subsidy(sym)
    } else {
        0
    };
    if kind == "half" {
        out.push(format!("{sym} runs for {} and pays half", money(a, total)));
    }
    if corp_part > 0 {
        out.push(format!("{sym} withholds {}", money(a, corp_part)));
    } else if per_share == 0.0 {
        out.push(format!("{sym} does not run"));
    }
    if subsidy > 0 {
        out.push(format!("{sym} earns subsidy of {}", money(a, subsidy)));
    }
    let distributed = total - corp_part;
    // (Bank#break!: the bank's money runs out paying this dividend)
    if !bg.bank_broken && a.bank_broken {
        out.push("-- The bank has broken --".into());
    }
    if per_share > 0.0 {
        payouts(bg, a, sym, distributed, out);
    }
    // G1822 / G1822PNW Dividend#share_price_change and change_share_price
    let (Some(from), Some(to)) = (corp.share_price.as_ref(), a.corp_idx.get(sym).and_then(|&i| a.corporations[i].share_price.as_ref())) else {
        return;
    };
    let steps = if distributed <= 0 {
        0
    } else {
        let price = from.price;
        let major = !minor;
        let mut times = 0;
        if distributed >= price || !major {
            times = 1;
        }
        if distributed >= price * 2 && major {
            times = 2;
        }
        if super::is_pnw(bg) && distributed >= price * 3 && price <= 150 && major {
            times = 3;
        }
        times
    };
    out.extend(price_line(a, sym, from, to, steps));
}

/// G1822PNW#transfer_posessions' line, "SWW receives $40, companies (P10-Name), trains (L,2), Mine token from 8" (the
/// trains as Opal interpolates an Array), on the position before: None when nothing passes.
fn receives(b: &BaseGame, from: &str, to: &str) -> Option<String> {
    let &fi = b.corp_idx.get(from)?;
    let c = &b.corporations[fi];
    let mut parts = Vec::new();
    if c.cash > 0 {
        parts.push(money(b, c.cash));
    }
    let companies: Vec<String> = b.companies_of(&EntityId::corporation(from)).iter().map(|x| coname(b, x)).collect();
    if !companies.is_empty() {
        parts.push(format!("companies ({})", companies.join(", ")));
    }
    if !c.trains.is_empty() {
        let names: Vec<String> = c.trains.iter().map(|t| t.name.clone()).collect();
        parts.push(format!("trains ({})", ruby_array(&names)));
    }
    if c.tokens.iter().any(|t| t.token_type == "coal") {
        parts.push("Mine token".into());
    }
    (!parts.is_empty()).then(|| format!("{} receives {} from {}", cname(b, to), parts.join(", "), cname(b, from)))
}

/// G1822::Step::MinorAcquisition's last choice (the token's): the payment (pay_choice_str with the owner's name, or a
/// bid-box minor's price to the bank), "X acquired Y receiving <cash, companies, trains, 1822PNW's Mine token, the
/// token>" and Game#close_corporation's "Y closes" (Arrays as the Opal page writes them: "trains (2)", "a token on hex
/// A7"). On the position before.
fn acquisition(bg: &BaseGame, c: &str, token_choice: &str, out: &mut Vec<String>) {
    let r = bg.rnd();
    let Some(m) = r.selected_minor.clone() else { return };
    let (Some(&mi), Some(&ci)) = (bg.corp_idx.get(m.as_str()), bg.corp_idx.get(c)) else { return };
    let (minor, major) = (&bg.corporations[mi], &bg.corporations[ci]);
    let f = bg.fam();
    let from_bank = if super::is_pnw(bg) { minor.owner_id.is_none() } else { !minor.floated };
    let mut receiving: Vec<String> = Vec::new();
    let since = format!("one token from exchange to available since {c} cant have 2 tokens in the same city");
    if from_bank {
        // acquire_bank_minor
        out.push(format!("{c} pays {} to the bank", money(bg, f.minor_bidbox_price)));
        match token_choice {
            "replace" if m == f.minor_14_id => receiving.push(format!("a token on hex {}", f.minor_14_home_hex)),
            "replace" => {
                let home = bg.title_def().corporations().into_iter().find(|d| d.sym == m).map(|d| d.home_hex.to_string()).unwrap_or_default();
                let city = bg.hex_idx.get(home.as_str()).map(|&hi| {
                    let n = bg.hexes[hi].tile.cities.len();
                    (hi, (0..n).find(|&k| bg.g1822_city_res(&home, k).iter().any(|x| x.as_deref() == Some(m.as_str()))).unwrap_or(0))
                });
                if city.is_some_and(|(hi, k)| bg.g1822_city_tokened_by(hi, k, c)) {
                    receiving.push(since);
                } else {
                    receiving.push(format!("a token on hex {home}"));
                }
            }
            "exchange" => receiving.push("one token from exchange to available".into()),
            _ => {}
        }
    } else {
        // acquire_entity_minor: pay_choice_str(show_owner_name: true), then the assets and the token
        let n = r.selected_share_num as i32;
        let mprice = minor.share_price.as_ref().map_or(0, |s| s.price) * 2;
        let cprice = major.share_price.as_ref().map_or(0, |s| s.price);
        let owner = bg.g1822_president(&m).and_then(|o| o.player_id());
        let oname = owner.map(|p| pname(bg, p)).unwrap_or_default();
        let ocash = owner.and_then(|p| bg.players.iter().find(|x| x.id == p)).map_or(0, |p| p.cash);
        let line = if n == 0 {
            Some(format!("{oname} receives {} from {c}", money(bg, mprice)))
        } else {
            let diff = mprice - cprice * n;
            let shares = if n == 1 { "1 share" } else { "2 shares" };
            if diff < 0 && -diff <= ocash {
                Some(format!("{oname} receives {shares} and pay {} to {c}", money(bg, -diff)))
            } else if diff == 0 {
                Some(format!("{oname} receives {shares} from {c}"))
            } else if diff > 0 && diff <= major.cash {
                Some(format!("{oname} receives {shares} and {} from {c}", money(bg, diff)))
            } else {
                None
            }
        };
        out.extend(line);
        if minor.cash > 0 {
            receiving.push(money(bg, minor.cash));
        }
        let companies: Vec<String> = bg.companies_of(&EntityId::corporation(&m)).iter().map(|x| coname(bg, x)).collect();
        if !companies.is_empty() {
            receiving.push(format!("companies ({})", companies.join(", ")));
        }
        if !minor.trains.is_empty() {
            let names: Vec<String> = minor.trains.iter().map(|t| t.name.clone()).collect();
            receiving.push(format!("trains ({})", ruby_array(&names)));
        }
        if super::is_pnw(bg) && minor.tokens.iter().any(|t| t.token_type == "coal") {
            receiving.push("Mine token".into());
        }
        match token_choice {
            "replace" => {
                if let Some((hi, k)) = bg.g1822_token_city(&m, None) {
                    if bg.g1822_city_tokened_by(hi, k, c) {
                        receiving.push(since);
                    } else {
                        receiving.push(format!("a token on hex {}", ruby_array(&[bg.hexes[hi].id.clone()])));
                    }
                }
            }
            "exchange" => receiving.push("one token from exchange to available".into()),
            _ => {}
        }
    }
    out.push(format!("{c} acquired {m} receiving {}", receiving.join(", ")));
    out.push(format!("{m} closes"));
}

/// A company's choice (G1822#company_made_choice, G1822PNW's P21): the exchange tokens moved, a bid-box card moved,
/// the double cash taken. The company's closing follows (`closes`).
fn company_choice(bg: &BaseGame, co: &str, choice: &str, out: &mut Vec<String>) {
    let owner = holder_name(bg, &bg.co_owner(co));
    let f = bg.fam();
    let moved = |out: &mut Vec<String>| {
        if let Some((target, place)) = choice.split_once('_') {
            out.push(format!("{owner} moves {} to the {}", coname(bg, target), if place == "top" { "top" } else { "bottom" }));
        }
    };
    if super::is_pnw(bg) {
        if co == "P21" {
            if choice == "exchange" {
                out.push(format!("{owner} moves one token from exchange to available"));
            } else {
                moved(out);
            }
        }
        return;
    }
    if Family::is(f.company_chpr, co) {
        out.push(if choice == "exchange" {
            format!("{owner} moves an exchange token into to the available station token section")
        } else {
            format!("{owner} moves an available token into to the exchange station token section")
        });
    } else if Family::is(f.company_lcdr, co) {
        out.push(format!("{owner} moves an exchange token into to the available station token section"));
    } else if Family::is(f.company_lur, co) {
        moved(out);
    } else if Family::is(f.company_double_cash, co) {
        out.push(format!("{owner} chooses to double actual cash holding when determining player turn order."));
    }
}

/// 1822PNW's `choose` lines: a merge's par / shares / token (G1822PNW::Step::Merge), a conversion's exchange
/// (BuySellParShares#process_choose), P20's replacement (AcquireCompany#process_choose). Returns the corporations whose
/// presidency it wrote.
fn pnw_choose(b: &BaseGame, a: &BaseGame, who: &str, choice: &str, out: &mut Vec<String>) -> Vec<String> {
    let r = b.rnd();
    let token_lines = |major: &str, minor: &str, out: &mut Vec<String>, what: &str| {
        // (the minor's first token's city, before the move)
        if let Some((hi, _)) = b.g1822_token_city(minor, Some("normal")) {
            out.push(format!("{major}{what} replaces the {} token in {}", cname(b, minor), b.hexes[hi].id));
        }
    };
    let president = |major: &str, out: &mut Vec<String>| {
        if let Some(p) = a.g1822_corp_president(major).filter(|p| b.g1822_corp_president(major) != Some(*p)) {
            out.push(format!("{} becomes the president of {major}", pname(a, p)));
        }
    };
    if r.kind == RoundKind::Merger {
        let (Some(assoc), Some(unassoc), Some(major)) = (r.merge_assoc.clone(), r.merge_unassoc.clone(), r.merge_new.clone()) else { return vec![] };
        let player = r.merge_player.map(|p| pname(b, p)).unwrap_or_default();
        match r.merge_state {
            crate::g1822::MergeState::SelectingPar => out.push(format!("{} is parred at {}", cname(a, &major), money(a, choice.parse().unwrap_or(0)))),
            crate::g1822::MergeState::SelectingShares => {
                let n: i32 = choice.parse().unwrap_or(0);
                let value = |c: &str| b.corp_idx.get(c).and_then(|&i| b.corporations[i].share_price.as_ref().map(|s| s.price)).unwrap_or(0);
                let total = (value(&assoc) + value(&unassoc)) * 2;
                let shares_value = n * r.merge_par;
                let m = cname(a, &major);
                // (SharePool#transfer_shares names the new president before the step's own line)
                president(&major, out);
                if shares_value > total {
                    out.push(format!("{player} pays {} to get {n} shares of {m}", money(a, shares_value - total)));
                } else if shares_value < total {
                    let treasury = b.corp_idx.get(major.as_str()).map_or(0, |&i| b.corporations[i].cash);
                    out.push(format!("{player} gets {n} shares of {m} and {}", money(a, (total - shares_value).min(treasury))));
                } else {
                    out.push(format!("{player} gets {n} shares of {m}"));
                }
                // Merge#process_minor_on_destination: the associated minor's home is the major's destination
                if b.g1822_destination(&major).is_some() && b.g1822_destination(&major) == b.g1822_pnw_home(&assoc) {
                    token_lines(&m, &unassoc, out, " token");
                    token_lines(&m, &assoc, out, " destination token");
                }
            }
            crate::g1822::MergeState::SelectingToken => {
                let m = cname(a, &major);
                token_lines(&m, &assoc, out, "");
                if choice == "replace" {
                    token_lines(&m, &unassoc, out, "");
                } else {
                    out.push(format!("{m} moves one token from exchange to available"));
                }
            }
            crate::g1822::MergeState::None => {}
        }
        return vec![major];
    }
    if r.kind == RoundKind::Stock {
        let Some(major) = r.converting_major.clone() else { return vec![] };
        let Some(minor) = b.g1822_pnw_assoc_minor(&major) else { return vec![] };
        out.extend(receives(b, &minor, &major));
        let n: i32 = choice.parse().unwrap_or(0);
        let value = b.corp_idx.get(minor.as_str()).and_then(|&i| b.corporations[i].share_price.as_ref().map(|s| s.price)).unwrap_or(0) * 2;
        let shares_value = n * r.convert_par;
        if shares_value > value {
            out.push(format!("{who} pays {} to get {n} shares of {major}", money(a, shares_value - value)));
        } else if shares_value < value {
            out.push(format!("{who} gets {n} shares of {major} and {}", money(a, value - shares_value)));
        } else {
            // (Ruby's words: its `@num_shares` is never set, so the count is left out)
            out.push(format!("{who} gets  shares of {major}"));
        }
        // (the conversion's shares go over after the step's own line: SharePool names the president then)
        president(&major, out);
        token_lines(&major, &minor, out, "");
        return vec![major];
    }
    if !r.p20_choices.is_empty() {
        let Some(new) = r.p20_minor.clone() else { return vec![] };
        let Some(major) = b.g1822_pnw_assoc_major(choice) else { return vec![] };
        out.push(format!("{} replaces {choice} as the associated minor for {major}", cname(b, &new)));
        out.push(format!("{choice} is removed from the game"));
        let home = a.g1822_pnw_home(&major).unwrap_or_default();
        // (Ruby names the major by its full name here: `major.name`... of the Corporation, its sym)
        out.push(format!("{}'s home is now {}", cname(a, &major), hex_loc(a, &home)));
        if a.g1822_destination(&major) != b.g1822_destination(&major) {
            let dest = a.g1822_destination(&major).unwrap_or_default();
            out.push(format!("{}'s destination is now {}", cname(a, &major), hex_loc(a, &dest)));
        }
    }
    vec![]
}

/// What an entity's cash fell by (a player's or a corporation's).
fn spent(b: &BaseGame, a: &BaseGame, id: &str) -> i32 {
    cash_of(b, id) - cash_of(a, id)
}

fn cash_of(game: &BaseGame, id: &str) -> i32 {
    match game.g1822_entity(id) {
        crate::g1822::Ent::Player(p) => game.players.iter().find(|x| x.id == p).map_or(0, |x| x.cash),
        crate::g1822::Ent::Corp(c) => game.corp_idx.get(c.as_str()).map_or(0, |&ci| game.corporations[ci].cash),
        crate::g1822::Ent::Company(_) => 0,
    }
}

/// Where a bought share came from: "the Treasury" (the corporation's own), "the market".
fn share_source(b: &BaseGame, raw: &Value) -> String {
    let id = raw.get("shares").and_then(Value::as_array).and_then(|v| v.first()).and_then(Value::as_str).unwrap_or("");
    let Some((sym, idx)) = id.rsplit_once('_') else { return "the market".into() };
    let Some(&ci) = b.corp_idx.get(sym) else { return "the market".into() };
    match b.corporations[ci].shares.get(idx.parse::<usize>().unwrap_or(usize::MAX)) {
        Some(s) if s.owner.is_market() => "the market".into(),
        Some(_) => "the Treasury".into(),
        None => "the market".into(),
    }
}

/// "X pays out £R = £P per share (£a to A, £b to X)" (Ruby payout_shares / log_payout_shares: every player's and the
/// corporation's own treasury shares, `ceil`, the highest first), then G1822#company_tax_haven_payout's line.
fn payouts(b: &BaseGame, a: &BaseGame, corp: &str, revenue: i32, out: &mut Vec<String>) {
    let Some(&ci) = b.corp_idx.get(corp) else { return };
    let c = &b.corporations[ci];
    let unit = c.share_unit_percent.max(1) as f64;
    let per = revenue as f64 / (100.0 / unit);
    let mut receivers: Vec<(i32, String)> = Vec::new();
    for p in &b.players {
        let amount = ((c.percent_owned_by(&EntityId::player(p.id)) as f64 / unit) * per).ceil() as i32;
        if amount != 0 {
            receivers.push((amount, p.name.clone()));
        }
    }
    if !b.is_minor(corp) {
        let amount = ((c.percent_owned_by(&EntityId::ipo(corp)) as f64 / unit) * per).ceil() as i32;
        if amount != 0 {
            receivers.push((amount, corp.to_string()));
        }
    }
    receivers.sort_by_key(|x| std::cmp::Reverse(x.0));
    let list: Vec<String> = receivers.iter().map(|(x, n)| format!("{} to {n}", money(a, *x))).collect();
    let mut line = format!("{corp} pays out {} = {}{} per share", money(a, revenue), cur(a), num(per));
    if !list.is_empty() {
        line += &format!(" ({})", list.join(", "));
    }
    out.push(line);
    if b.g1822_tax_haven_value() > 0 {
        let th = EntityId(crate::g1822::TAX_HAVEN_OWNER.to_string());
        let amount = (c.percent_owned_by(&th) as f64 / unit).ceil() * per;
        if amount > 0.0 {
            out.push(format!("{corp} pays out {}{} to tax haven", cur(a), num(amount)));
        }
    }
}

/// The bid boxes settled at the stock round's end (G1822::Round::Stock#finish_round): the concessions' and the
/// privates' winners in box order ("P wins the bid C for £X"), then the minors floated, the highest bid first (ties:
/// the earlier box): its par, its president's certificate, its president, its float, what the bid paid beyond the
/// treasury. Returns the minors floated.
fn bids_settled(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) -> Vec<String> {
    let mut floated = Vec::new();
    let high = |co: &str| -> Option<crate::g1822::BidRec> { b.g1822_highest_bid(co) };
    for co in b.bidbox_concessions().iter().chain(b.bidbox_privates().iter()) {
        if let Some(h) = high(co) {
            out.push(format!("{} wins the bid {} for {}", pname(b, h.player), coname(b, co), money(a, h.price)));
        }
    }
    let minors = b.bidbox_minors();
    let mut wins: Vec<(i32, usize, String, crate::g1822::BidRec)> = Vec::new();
    for (i, co) in minors.iter().enumerate() {
        if let Some(h) = high(co) {
            wins.push((h.price, minors.len() - i, co.clone(), h));
        }
    }
    wins.sort_by(|x, y| (y.0, y.1).cmp(&(x.0, x.1)));
    for (_, _, co, h) in wins {
        let minor = BaseGame::minor_of_company(&co);
        let Some(&ci) = a.corp_idx.get(minor.as_str()) else { continue };
        floated.push(minor.clone());
        if super::is_pnw(a) && crate::g1822::pnw::REGIONALS.contains(&minor.as_str()) {
            // G1822PNW::Round::Stock#float_minor of a regional railway: the company bought, its token home
            out.push(format!("{} wins the bid {} for {}", pname(b, h.player), coname(b, &co), money(a, h.price)));
            if let Some(t) = a.corporations[ci].tokens.iter().find(|t| t.used) {
                out.push(format!("{minor} places a token on {}", hex_desc(a, &t.city_hex_id)));
            }
            continue;
        }
        let par = a.corporations[ci].ipo_price.as_ref().map_or(0, |s| s.price);
        let who = pname(b, h.player);
        out.push(format!("{who} pars {minor} at {}", money(a, par)));
        out.push(format!("{who} buys a 100% share of {minor} from the Treasury for {}", money(a, par * 2)));
        out.push(format!("{who} becomes the president of {minor}"));
        out.push(format!("{minor} floats"));
        let treasury = a.corporations[ci].cash;
        if h.price - treasury > 0 {
            out.push(format!("{who} pays {} to the bank", money(a, h.price - treasury)));
        }
        if treasury - par * 2 > 0 {
            out.push(format!("{minor} receives an additional {} from the bid", money(a, treasury - par * 2)));
        }
    }
    floated
}

/// The stock round's end, the minors no one bid for (G1822::Round::Stock#finish_round): "N minors with no bids. N L
/// trains have been removed" (remove_l_trains), and the first box's minor (remove_minor_and_first_train: "No bids on
/// minor M17, it will close and a 3 train is removed", "17 closes"; 1822PNW's EMPTY place stays) in `removal`, written
/// after the phase lines its train's export makes.
fn no_bids(b: &BaseGame, out: &mut Vec<String>, removal: &mut Vec<String>) {
    let minors = b.bidbox_minors();
    let unbid: Vec<&String> = minors.iter().filter(|co| b.g1822_highest_bid(co).is_none()).collect();
    let upcoming: Vec<&crate::entities::Train> = b.depot.trains.iter().collect();
    let mut next = 0;
    if !unbid.is_empty() && upcoming.first().is_some_and(|t| t.name == "L") {
        let count = unbid.len();
        let ls = upcoming.iter().take_while(|t| t.name == "L").count();
        let removed = count.min(ls);
        next = removed;
        out.push(if count != removed {
            format!("{count} minors with no bids. The last {removed} L trains have been removed")
        } else {
            format!("{count} minors with no bids. {removed} L trains have been removed")
        });
    }
    let first = minors.first().filter(|co| b.g1822_highest_bid(co).is_none());
    let empty = |co: &str| super::is_pnw(b) && co == crate::g1822::pnw::EMPTY_BIDBOX;
    if let Some(co) = first.filter(|co| !empty(co)) {
        if let Some(t) = upcoming.get(next) {
            removal.push(format!("No bids on minor {co}, it will close and a {} train is removed", t.name));
            removal.push(format!("{} closes", BaseGame::minor_of_company(co)));
        }
    }
}

/// Companies that closed, as Ruby writes them ("P2-MtonR (Remove Town) closes", the phase-revenue ones at their event
/// whoever holds them): not the concessions (a par's
/// exchange and the close_concessions event close them silently) nor 1822PNW's regional railways' companies (they
/// close with the railway: close_corporation's "C closes").
fn closes(b: &BaseGame, a: &BaseGame, first: &[String], out: &mut Vec<String>) {
    let f = b.fam();
    // (the companies a move used close in its order: the entity, then its combo)
    let mut order: Vec<usize> = (0..a.companies.len()).collect();
    order.sort_by_key(|&i| first.iter().position(|s| *s == a.companies[i].sym).unwrap_or(usize::MAX));
    for i in order {
        let c = &a.companies[i];
        let was = &b.companies[i];
        // (G1822#event_phase_revenue closes the phase-revenue companies owned or not)
        let phase_revenue = f.private_phase_revenue.contains(&c.sym.as_str());
        if !c.closed || was.closed || (was.owner.is_none() && !phase_revenue) || a.g().deleted_open.contains(&c.sym) {
            continue;
        }
        if f.concessions.iter().any(|(x, _)| *x == c.sym) || (super::is_pnw(a) && crate::g1822::pnw::REGIONAL_COMPANIES.contains(&c.sym.as_str())) {
            continue;
        }
        out.push(format!("{} closes", coname(a, &c.sym)));
    }
}
