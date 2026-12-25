//! The 1822 family's log lines (docs/SITE_ENGINE_RS_1822.md §4.2): Ruby's words (the templates of `Engine::Step::*`,
//! `Engine::SharePool`, `Engine::Phase` and `G1822::*`) for what an action did, read off the position before and
//! after it. The main beats: round and phase headers, bids and the bid boxes' resolution, passes, buys, sales, pars
//! and conversions, price moves, floats, presidencies, lays, stations, runs, dividends, trains, discards,
//! acquisitions, debt, closes, the new player order. What a beat Ruby writes is missing here shows as fewer lines,
//! never as wrong state (the log is display only).

use super::super::game::SiteGame;
use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::g1822::RoundKind;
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
fn phase_line(game: &BaseGame) -> String {
    let title = game.title_def();
    let Some(p) = title.phases().into_iter().find(|p| p.name == game.phase.name) else { return String::new() };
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
    ];
    let used: Vec<&str> = rules.iter().filter(|(k, _)| game.optional_rules.iter().any(|r| r == k)).map(|(_, t)| *t).collect();
    if !used.is_empty() {
        out.push("Optional rules used in this game:".into());
        for t in used {
            out.push(format!(" * {t}"));
        }
    }
    out
}

/// "X's share price moves right from £A to £B", one line per corporation whose price moved.
fn price_moves(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for c in &a.corporations {
        let Some(sp) = c.share_price.as_ref() else { continue };
        let Some(&bi) = b.corp_idx.get(c.sym.as_str()) else { continue };
        let Some(bp) = b.corporations[bi].share_price.as_ref() else { continue };
        if (bp.row, bp.column) == (sp.row, sp.column) {
            continue;
        }
        let dir = if sp.column > bp.column {
            "right"
        } else if sp.column < bp.column {
            "left"
        } else if sp.row > bp.row {
            "down"
        } else {
            "up"
        };
        out.push(format!("{}'s share price moves {dir} from {} to {}", c.sym, money(a, bp.price), money(a, sp.price)));
    }
}

/// Floats and presidencies that changed.
fn floats_and_presidents(b: &BaseGame, a: &BaseGame, settled: &[String], out: &mut Vec<String>) {
    for c in &a.corporations {
        if settled.contains(&c.sym) {
            continue;
        }
        let Some(&bi) = b.corp_idx.get(c.sym.as_str()) else { continue };
        let bc = &b.corporations[bi];
        if c.floated && !bc.floated {
            out.push(format!("{} floats", c.sym));
        }
        if c.corp_type == crate::title::CorpType::Major {
            let (bp, ap) = (b.g1822_corp_president(&c.sym), a.g1822_corp_president(&c.sym));
            if ap.is_some() && bp.is_some() && ap != bp {
                out.push(format!("{} becomes the president of {}", pname(a, ap.unwrap()), c.sym));
            }
        }
    }
}

/// The trains that rusted, the phase that began, the events.
fn phases(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    if a.phase.name != b.phase.name {
        out.push(phase_line(a));
    }
    let gone: Vec<String> = {
        let held = |g: &BaseGame| -> Vec<(String, String)> {
            g.corporations.iter().flat_map(|c| c.trains.iter().map(move |t| (t.id.clone(), t.name.clone()))).collect()
        };
        let after: Vec<String> = held(a).into_iter().map(|x| x.0).collect();
        let mut names: Vec<String> = Vec::new();
        for (id, name) in held(b) {
            let discarded = a.depot.discarded.iter().any(|t| t.id == id);
            if !after.contains(&id) && !discarded && !names.contains(&name) {
                names.push(name);
            }
        }
        names
    };
    if a.phase.name != b.phase.name && !gone.is_empty() {
        out.push(format!("-- Event: {} trains rust --", gone.join(", ")));
    }
}

/// The round that began (Ruby `new_stock_round` / `new_operating_round` / G1822's Choices), the new player order.
fn transitions(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    let (rb, ra) = (b.rnd(), a.rnd());
    if (rb.kind, b.turn, rb.round_num) == (ra.kind, a.turn, ra.round_num) || a.finished {
        return;
    }
    if b.players.iter().map(|p| p.id).collect::<Vec<_>>() != a.players.iter().map(|p| p.id).collect::<Vec<_>>() {
        let order: Vec<String> = a.players.iter().map(|p| p.name.clone()).collect();
        out.push(format!("-- New player order: {}", order.join(", ")));
    }
    match ra.kind {
        RoundKind::Stock => out.push(format!("-- Stock Round {} --", a.turn)),
        RoundKind::Operating => {
            out.push(format!("-- Operating Round {}.{} (of {}) --", a.turn, ra.round_num, a.g1822_operating_rounds_in_set()))
        }
        RoundKind::Merger => {
            out.push(format!("-- Merger Round {}.{} (of {}) --", a.turn, ra.round_num, a.g1822_operating_rounds_in_set()))
        }
        _ => {}
    }
}

/// 1822PNW's Merger round: the minors Ruby's round skipped (Merge#log_skip, "X has no valid companies to merge with
/// and is skipped"): those between the one that acted (or the round's start) and the one acting now (or the round's
/// end). Written before the round that follows it begins (`transitions` after these).
fn merger_skips(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    let (rb, ra) = (b.rnd(), a.rnd());
    let same_round = |x: &BaseGame, y: &BaseGame| (x.rnd().kind, x.turn, x.rnd().round_num) == (y.rnd().kind, y.turn, y.rnd().round_num);
    let mut lines = Vec::new();
    if rb.kind == RoundKind::Merger {
        // (the minor that acted is the one at the round's index before; the rest up to the minor acting now)
        let end = if same_round(b, a) { ra.entity_index } else { rb.entities.len() };
        for e in rb.entities.iter().take(end).skip(rb.entity_index + 1) {
            lines.push(format!("{} has no valid companies to merge with and is skipped", cname(a, e)));
        }
    }
    // (a whole Merger round within the action: an operating round ended from phase 2 and another round begun, Ruby's
    // Merger round between them skipping every minor in the operating order)
    let pnw_mr = |x: &BaseGame| crate::g1822::operating::ruby_to_i(&x.phase.name) >= 2;
    if rb.kind == RoundKind::Operating && !same_round(b, a) && ra.kind != RoundKind::Merger && !a.finished && pnw_mr(a) {
        out.push(format!("-- Merger Round {}.{} (of {}) --", b.turn, rb.round_num, b.g1822_operating_rounds_in_set()));
        for e in a.g1822_operating_order().into_iter().filter(|c| a.is_minor(c)) {
            out.push(format!("{} has no valid companies to merge with and is skipped", cname(a, &e)));
        }
    }
    if ra.kind == RoundKind::Merger && !same_round(b, a) {
        out.extend(lines);
        lines = Vec::new();
        // (a Merger round begun within the action: the round's header, then its minors skipped before the one acting)
        out.push(format!("-- Merger Round {}.{} (of {}) --", a.turn, ra.round_num, a.g1822_operating_rounds_in_set()));
        for e in ra.entities.iter().take(ra.entity_index) {
            out.push(format!("{} has no valid companies to merge with and is skipped", cname(a, e)));
        }
    }
    out.extend(lines);
}

/// Ruby BuySellParShares#log_pass after a stock round move that passes the turn.
fn log_pass(game: &BaseGame, who: &str, turn: &[Value], out: &mut Vec<String>) {
    if turn.is_empty() {
        out.push(format!("{who} passes"));
        return;
    }
    let bought = turn.iter().any(|a| matches!(a.get("type").and_then(Value::as_str), Some("buy_shares" | "par")));
    let sold = turn.iter().any(|a| a.get("type").and_then(Value::as_str) == Some("sell_shares"));
    if bought && sold {
        return;
    }
    let _ = game;
    out.push(format!("{who} declines {} shares", if bought { "to sell" } else { "to buy" }));
}

/// The lines an action wrote.
pub fn explain(g: &SiteGame, b: &Before, raw: &Value, action: &Action) -> Vec<String> {
    let a = &g.game;
    let bg = &b.game;
    let mut out = Vec::new();
    let ent = action.entity_id().to_string();
    let who = ent_name(bg, &ent);
    let stock = bg.rnd().kind == RoundKind::Stock;
    match action {
        Action::Bid { company_sym, price, .. } => {
            out.push(format!("{who} bids {} for {}", money(a, *price), coname(a, company_sym)));
            if stock && bg.rnd().bid_actions + 1 >= bg.fam().bidding_tokens_per_action {
                let mut turn = b.turn.clone();
                turn.push(raw.clone());
                log_pass(a, &who, &turn, &mut out);
            }
        }
        Action::Pass { .. } if stock && matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Player(_)) => {
            log_pass(a, &who, &b.turn, &mut out);
        }
        Action::Pass { .. } if bg.rnd().kind == RoundKind::Operating => {
            // Step::Base#log_pass: "X passes <the step's description>"
            if let Some(d) = b.step_label.as_deref() {
                out.push(format!("{who} passes {}", d.to_lowercase()));
            }
        }
        Action::BuyShares { corporation_sym, percent, .. } => {
            let price = spent(bg, a, &ent);
            let from = share_source(bg, raw);
            out.push(format!("{who} buys a {percent}% share of {corporation_sym} from {from} for {}", money(a, price)));
            if stock && matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Player(_)) {
                let mut turn = b.turn.clone();
                turn.push(raw.clone());
                log_pass(a, &who, &turn, &mut out);
            }
        }
        Action::SellShares { corporation_sym, percent, share_indices, .. } => {
            let got = -spent(bg, a, &ent);
            let n = share_indices.len().max(1);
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
                Some(c) if paid > 0 => out.push(format!("{who} exchanges {} and {} for a 20% share of {corporation_sym} from the Treasury", coname(a, &c), money(a, paid))),
                Some(c) => out.push(format!("{who} exchanges {} for a 20% share of {corporation_sym} from the Treasury", coname(a, &c))),
                None => out.push(format!("{who} buys a 20% share of {corporation_sym} from the Treasury for {}", money(a, paid))),
            }
            // 1822PNW after_par: a major parred straight from the market closes its associated minor's company
            if super::is_pnw(bg) {
                if let Some(minor) = bg.g1822_pnw_assoc_minor(corporation_sym) {
                    let co = format!("M{minor}");
                    if !bg.co_closed(&co) && a.co_closed(&co) {
                        out.push(format!("Associated minor {minor} closes"));
                    }
                }
            }
            if stock {
                let mut turn = b.turn.clone();
                turn.push(raw.clone());
                log_pass(a, &who, &turn, &mut out);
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
            let spender = if matches!(bg.g1822_entity(&ent), crate::g1822::Ent::Company(_)) {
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
            let price = if cost > 0 { format!(" for {}", money(a, cost)) } else { String::new() };
            // Ruby Tokener#place_token: "SWR (P5) places a token on P43 (English Channel)" -- a private's ability names
            // it; the hex is the city's (the action names the city, `__tile:<tile>-<city>`)
            let via = if corp != ent { format!(" ({ent})") } else { String::new() };
            let hex = bg.g1822_resolve_hex(hex_id).unwrap_or_else(|_| hex_id.clone());
            out.push(format!("{corp}{via} places a token on {}{price}", hex_desc(a, &hex)));
        }
        Action::Merge { corporation_sym, .. } if bg.rnd().kind == RoundKind::Merger => {
            // G1822PNW::Step::Merge#process_merge
            let (assoc, unassoc) = if bg.g1822_pnw_is_associated(&ent) { (ent.clone(), corporation_sym.clone()) } else { (corporation_sym.clone(), ent.clone()) };
            let major = bg.g1822_pnw_assoc_major(&assoc).unwrap_or_default();
            out.push(format!("{} and {} merge into {}", cname(bg, &assoc), cname(bg, &unassoc), cname(bg, &major)));
            out.extend(receives(bg, &assoc, &major));
            out.extend(receives(bg, &unassoc, &major));
        }
        Action::Choose { choice, .. } if super::is_pnw(bg) => pnw_choose(bg, a, &who, choice, &mut out),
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
            let revenue = bg.g1822_routes_revenue();
            let retained = cash_of(a, &ent) - cash_of(bg, &ent);
            match kind {
                DividendKind::Half => out.push(format!("{who} runs for {} and pays half", money(a, revenue))),
                DividendKind::Withhold if revenue == 0 => out.push(format!("{who} does not run")),
                _ => {}
            }
            if !matches!(kind, DividendKind::Payout) && retained > 0 && revenue > 0 {
                out.push(format!("{who} withholds {}", money(a, retained)));
            }
            payouts(bg, a, &ent, revenue, matches!(kind, DividendKind::Half), &mut out);
        }
        Action::BuyTrain { train_name, from, exchange, .. } => {
            let price = spent(bg, a, &ent);
            let name = a.corporations.iter().flat_map(|c| c.trains.iter()).find(|t| t.id == *train_name).map(|t| t.name.clone()).unwrap_or_default();
            if exchange.is_some() {
                out.push(format!("{who} upgrades an L train to a 2 train for {}", money(a, price)));
            } else {
                let source = if from == "depot" {
                    if bg.depot.discarded.iter().any(|t| t.id == *train_name) { "The Discard".to_string() } else { "The Depot".to_string() }
                } else {
                    from.clone()
                };
                out.push(format!("{who} buys a {name} train for {} from {source}", money(a, price)));
            }
        }
        Action::DiscardTrain { train_name, .. } => {
            let name = bg.corporations.iter().flat_map(|c| c.trains.iter()).find(|t| t.id == *train_name).map(|t| t.name.clone()).unwrap_or_default();
            out.push(format!("{who} discards {name}"));
        }
        Action::AcquireCompany { company_sym, .. } => {
            let owner = holder_name(bg, &bg.co_owner(company_sym));
            out.push(format!("{who} acquires {} from {owner}", coname(a, company_sym)));
        }
        Action::PayoffPlayerDebt { .. } | Action::PayoffPlayerDebtPartial { .. } => {
            let seat = ent.parse::<u32>().unwrap_or(0);
            let paid = bg.player_debt(seat) - a.player_debt(seat);
            out.push(if a.player_debt(seat) == 0 {
                format!("{who} pays off their loan of {}", money(a, paid))
            } else {
                format!("{who} decreases their loan by {} ({})", money(a, paid), money(a, a.player_debt(seat)))
            });
        }
        _ => {}
    }
    // a minor's dividend (G1822::Step::Dividend#skip!: half when it ran, else withhold) and the other companies'
    // automatic ones, within this action
    if !matches!(action, Action::Dividend { .. }) {
        for (sym, n) in &a.g().operating_history {
            if *n > bg.g().operating_history.get(sym).copied().unwrap_or(0) {
                let revenue = match action {
                    Action::RunRoutes { entity_id, routes, .. } if entity_id == sym => routes.iter().map(|r| r.revenue.unwrap_or(0)).sum(),
                    _ => 0,
                };
                let minor = a.is_minor(sym);
                if revenue > 0 && minor {
                    out.push(format!("{sym} runs for {} and pays half", money(a, revenue)));
                    let kept = revenue / 2;
                    if kept > 0 {
                        out.push(format!("{sym} withholds {}", money(a, kept)));
                    }
                    payouts(bg, a, sym, revenue, true, &mut out);
                } else if revenue == 0 {
                    out.push(format!("{sym} does not run"));
                }
            }
        }
    }
    let mut settled = bids_settled(bg, a, &mut out);
    // (1822PNW: a merge or a conversion makes its major floated without Ruby's float line, `floated = true`)
    if super::is_pnw(a) && (bg.rnd().kind == RoundKind::Merger || (stock && matches!(action, Action::Choose { .. }))) {
        settled.extend(a.corporations.iter().filter(|c| c.corp_type == crate::title::CorpType::Major).map(|c| c.sym.clone()));
    }
    floats_and_presidents(bg, a, &settled, &mut out);
    price_moves(bg, a, &mut out);
    phases(bg, a, &mut out);
    closes(bg, a, &mut out);
    if super::is_pnw(a) {
        // (a Merger round's skipped minors, then the round that follows it; a Merger round begun here: its header and
        // skips, written by merger_skips, so transitions leaves that header out)
        let mut t = Vec::new();
        transitions(bg, a, &mut t);
        let header = t.iter().position(|l| l.starts_with("-- Merger Round"));
        merger_skips(bg, a, &mut out);
        out.extend(t.into_iter().enumerate().filter(|(i, _)| Some(*i) != header).map(|x| x.1));
    } else {
        transitions(bg, a, &mut out);
    }
    out
}

/// G1822PNW#transfer_posessions' line, "SWW receives $40, companies (P10-Name), trains (["L", "2"]), Mine token from 8"
/// (the trains as Ruby interpolates an Array), on the position before: None when nothing passes.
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
        let names: Vec<String> = c.trains.iter().map(|t| format!("{:?}", t.name)).collect();
        parts.push(format!("trains ([{}])", names.join(", ")));
    }
    if c.tokens.iter().any(|t| t.token_type == "coal") {
        parts.push("Mine token".into());
    }
    (!parts.is_empty()).then(|| format!("{} receives {} from {}", cname(b, to), parts.join(", "), cname(b, from)))
}

/// 1822PNW's `choose` lines: a merge's par / shares / token (G1822PNW::Step::Merge), a conversion's exchange
/// (BuySellParShares#process_choose), P20's replacement (AcquireCompany#process_choose).
fn pnw_choose(b: &BaseGame, a: &BaseGame, who: &str, choice: &str, out: &mut Vec<String>) {
    let r = b.rnd();
    let token_lines = |major: &str, minor: &str, out: &mut Vec<String>, what: &str| {
        // (the minor's first token's city, before the move)
        if let Some((hi, _)) = b.g1822_token_city(minor, Some("normal")) {
            out.push(format!("{major}{what} replaces the {} token in {}", cname(b, minor), b.hexes[hi].id));
        }
    };
    if r.kind == RoundKind::Merger {
        let (Some(assoc), Some(unassoc), Some(major)) = (r.merge_assoc.clone(), r.merge_unassoc.clone(), r.merge_new.clone()) else { return };
        let player = r.merge_player.map(|p| pname(b, p)).unwrap_or_default();
        match r.merge_state {
            crate::g1822::MergeState::SelectingPar => out.push(format!("{} is parred at {}", cname(a, &major), money(a, choice.parse().unwrap_or(0)))),
            crate::g1822::MergeState::SelectingShares => {
                let n: i32 = choice.parse().unwrap_or(0);
                let value = |c: &str| b.corp_idx.get(c).and_then(|&i| b.corporations[i].share_price.as_ref().map(|s| s.price)).unwrap_or(0);
                let total = (value(&assoc) + value(&unassoc)) * 2;
                let shares_value = n * r.merge_par;
                let m = cname(a, &major);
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
        return;
    }
    if r.kind == RoundKind::Stock {
        let Some(major) = r.converting_major.clone() else { return };
        let Some(minor) = b.g1822_pnw_assoc_minor(&major) else { return };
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
        token_lines(&major, &minor, out, "");
        return;
    }
    if !r.p20_choices.is_empty() {
        let Some(new) = r.p20_minor.clone() else { return };
        let Some(major) = b.g1822_pnw_assoc_major(choice) else { return };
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

/// "X pays out £R = £P per share (£a to A, £b to B)" (Ruby log_payout_shares; receivers by amount).
fn payouts(b: &BaseGame, a: &BaseGame, corp: &str, revenue: i32, half: bool, out: &mut Vec<String>) {
    let Some(&ci) = a.corp_idx.get(corp) else { return };
    let mut receivers: Vec<(i32, String)> = Vec::new();
    for p in &a.players {
        let before = b.players.iter().find(|x| x.id == p.id).map_or(p.cash, |x| x.cash);
        if p.cash > before {
            receivers.push((p.cash - before, p.name.clone()));
        }
    }
    if receivers.is_empty() {
        return;
    }
    receivers.sort_by(|x, y| y.0.cmp(&x.0));
    // (Ruby's total_shares: 100 / share_percent; a minor's director's certificate counts as two 50% shares)
    let shares = 100 / a.corporations[ci].share_unit_percent.max(1) as i32;
    let paid = if half { revenue - revenue / 2 } else { revenue };
    let per = paid as f64 / shares as f64;
    let per_s = if per.fract() == 0.0 { format!("{}", per as i64) } else { format!("{per}") };
    let list: Vec<String> = receivers.iter().map(|(x, n)| format!("{} to {n}", money(a, *x))).collect();
    out.push(format!("{corp} pays out {} = {}{per_s} per share ({})", money(a, paid), cur(a), list.join(", ")));
}

/// The bid boxes settled at the stock round's end (G1822::Round::Stock#finish_round): the concessions' and the
/// privates' winners in box order ("P wins the bid C for £X"), then the minors floated, the highest bid first (ties:
/// the earlier box): its par, its president's certificate, its float, what the bid paid beyond the treasury. Returns
/// the minors floated.
fn bids_settled(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) -> Vec<String> {
    let mut floated = Vec::new();
    if b.rnd().kind != RoundKind::Stock || (a.rnd().kind == RoundKind::Stock && a.turn == b.turn) {
        return floated;
    }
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
        out.push(format!("{minor} floats"));
        let treasury = a.corporations[ci].cash;
        if h.price - treasury > 0 {
            out.push(format!("{who} pays {} to the bank", money(a, h.price - treasury)));
        }
        if treasury - par * 2 > 0 {
            out.push(format!("{minor} receives an additional {} from the bid", money(a, treasury - par * 2)));
        }
        floated.push(minor);
    }
    floated
}

/// Companies that closed.
fn closes(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for (i, c) in a.companies.iter().enumerate() {
        let was = &b.companies[i];
        if c.closed && !was.closed && !was.owner.is_none() && !a.g().deleted_open.contains(&c.sym) {
            out.push(format!("{} closes", coname(a, &c.sym)));
        }
    }
}
