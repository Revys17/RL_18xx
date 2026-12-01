//! 1846's log lines (docs/SITE_ENGINE_RS_1846.md): Ruby's words (the templates of `Engine::Step::*`,
//! `Engine::SharePool`, `Engine::Phase` and `G1846::*`) for what an action did, read off the position before and
//! after it. The main beats: round and phase headers, the setup's removals, the blind draft ("chooses a company"; the
//! purchases when it settles), pars, buys, sales, issues and redemptions, price moves, receivership, lays, stations,
//! assignments, company purchases with a minor's assets, runs (Ruby's `revenue_str`), dividends and the minors' half
//! pay, trains, discards, bankruptcies, closings. A beat Ruby writes that is missing here shows as fewer lines, never
//! as wrong state (the log is display only).

use super::super::game::SiteGame;
use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::g1846::RoundKind;
use crate::game::BaseGame;
use serde_json::Value;

/// The position before an action, as the log reads it.
pub struct Before {
    pub game: BaseGame,
    /// The active step's description before the action (Ruby's log_pass: "passes <description>")
    pub step_label: Option<String>,
}

pub fn before(g: &SiteGame, _raw: &Value) -> Before {
    Before { game: g.game.clone_for_search_without_log(), step_label: super::view::step_label(g) }
}

/// (name, holder) of a train on a position: a corporation's or minor's sym, or "depot".
fn train_at(game: &BaseGame, id: &str) -> (String, String) {
    for c in &game.corporations {
        if let Some(t) = c.trains.iter().find(|t| t.id == id) {
            return (t.name.clone(), c.sym.clone());
        }
    }
    for t in game.depot.trains.iter().chain(game.depot.discarded.iter()) {
        if t.id == id {
            return (t.name.clone(), "depot".into());
        }
    }
    (id.rsplit_once('-').map_or(id, |x| x.0).to_string(), "depot".into())
}

fn money(x: i32) -> String {
    if x < 0 {
        format!("-${}", -x)
    } else {
        format!("${x}")
    }
}

fn pname(game: &BaseGame, pid: u32) -> String {
    game.players.iter().find(|p| p.id == pid).map(|p| p.name.clone()).unwrap_or_default()
}

fn coname(game: &BaseGame, sym: &str) -> String {
    game.g1846_company_name(sym)
}

/// An action's entity's name (a player's, a corporation's or minor's sym, a company's name).
fn ent_name(game: &BaseGame, id: &str) -> String {
    match game.g1846_entity(id) {
        crate::g1846::Ent::Player(p) => pname(game, p),
        crate::g1846::Ent::Corp(c) => c,
        crate::g1846::Ent::Company(c) => coname(game, &c),
    }
}

/// A hex as Ruby's log names it: "D6 (Chicago)".
fn hex_desc(game: &BaseGame, hex: &str) -> String {
    match game.fam46().location_names.iter().find(|(h, _)| *h == hex) {
        Some((_, loc)) => format!("{hex} ({loc})"),
        None => hex.to_string(),
    }
}

fn cash_of(game: &BaseGame, id: &str) -> i32 {
    match id.parse::<u32>() {
        Ok(p) if game.players.iter().any(|x| x.id == p) => game.g1846_player_cash(p),
        _ => game.corp_idx.get(id).map_or(0, |&ci| game.corporations[ci].cash),
    }
}

/// "-- Phase I (Operating Rounds: 2 | Train Limit: 4 | Available Tiles: Yellow) --"
fn phase_line(game: &BaseGame) -> String {
    let fam = game.fam46();
    let Some(p) = (fam.phases)().into_iter().find(|p| p.name == game.phase.name) else { return String::new() };
    let tiles: Vec<String> = p
        .tiles
        .iter()
        .map(|t| {
            let mut c = t.chars();
            c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
        })
        .collect();
    format!("-- Phase {} (Operating Rounds: {} | Train Limit: {} | Available Tiles: {}) --", p.name, p.operating_rounds, p.train_limit, tiles.join(", "))
}

/// The lines written before the first action: the phase, the optional rules (Ruby meta's names and descriptions),
/// G1846#setup's removals and the privates and corporations in the game.
pub fn start(g: &SiteGame) -> Vec<String> {
    let game = &g.game;
    let mut out = vec![phase_line(game)];
    let rules: &[(&str, &str, &str)] = &[
        ("first_ed", "1st Edition Private Companies", "Exclude the 2nd Edition companies Boomtown and Little Miami"),
        ("second_ed_co", "Guarantee 2E and C&O", "Ensure that Boomtown, Little Miami, and Chesapeake & Ohio Railroad are not removed during setup."),
        // the site's own (Ruby has no such rule; without it, the printed rule 6.2)
        ("issue_until_dividends", "Issue or redeem until dividends (18xx.games)", "A corporation may issue or redeem shares at any point of its turn before dividends"),
    ];
    let used: Vec<String> =
        rules.iter().filter(|(k, _, _)| game.optional_rules.iter().any(|r| r == k)).map(|(_, n, d)| format!(" * {n}: {d}")).collect();
    if !used.is_empty() {
        out.push("Optional rules used in this game:".into());
        out.extend(used);
    }
    let st = game.g46();
    for group in &st.removal_log {
        if !group.is_empty() {
            out.push(format!("Removing {}", group.join(", ")));
        }
    }
    let mut privates: Vec<String> = st.companies.iter().map(|c| coname(game, c)).filter(|n| !n.contains("Pass")).collect();
    privates.sort();
    out.push(format!("Privates in the game: {}", privates.join(", ")));
    let mut corps: Vec<String> = st.corporations.clone();
    corps.sort();
    out.push(format!("Corporations in the game: {}", corps.join(", ")));
    out
}

/// Ruby `round_description`: "Stock Round 2", "Operating Round 2.1 (of 2)".
fn round_header(game: &BaseGame) -> Option<String> {
    let r = game.r46();
    let total = game.g46().operating_rounds.max(1);
    let turn = game.turn;
    Some(match r.kind {
        RoundKind::Draft => return None,
        RoundKind::Stock => format!("-- Stock Round {turn} --"),
        RoundKind::Operating => format!("-- Operating Round {turn}.{} (of {total}) --", r.round_num),
    })
}

/// "X's share price moves left from $A to $B", one line per corporation whose price moved.
fn price_moves(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for c in &a.g46().corporations {
        let (p0, p1) = (b.g1846_price(c), a.g1846_price(c));
        if let (Some(x), Some(y)) = (p0, p1) {
            if x != y {
                let dir = if y > x { "right" } else { "left" };
                // (Game::Base#log_share_price: the steps when more than one)
                let col = |g: &BaseGame| g.g46().corps.get(c).and_then(|s| s.price).map_or(0, |at| at.1 as i64);
                let steps = (col(a) - col(b)).abs();
                let jumps = if steps > 1 { format!(" ({steps} steps)") } else { String::new() };
                out.push(format!("{c}'s share price moves {dir} from {} to {}{jumps}", money(x), money(y)));
            }
        }
    }
}

/// The president changes and receivership (SharePool#transfer_shares' lines).
fn presidents(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for c in &a.g46().corporations {
        let (o0, o1) = (b.g1846_corp_owner(c), a.g1846_corp_owner(c));
        if o0 == o1 || !b.g46().corps.get(c).is_some_and(|x| x.ipoed) {
            continue;
        }
        if o1.is_market() {
            out.push(format!("President's share sold to pool. {c} enters receivership"));
        } else if let Some(p) = o1.player_id() {
            out.push(format!("{} becomes the president of {c}", pname(a, p)));
            if o0.is_market() {
                out.push(format!("{c} exits receivership"));
            }
        }
    }
}

/// The draft's settlement (DraftDistribution#action_finalized): each player's picks in the hash's order.
fn draft_settled(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for (pid, comps) in &b.r46().draft.choices {
        for c in comps {
            if b.g1846_draft_blank(c) {
                out.push(format!("{} chose {}", pname(a, *pid), coname(a, c)));
            } else {
                out.push(format!("{} buys {} for {}", pname(a, *pid), coname(a, c), money(b.g1846_min_bid(c))));
            }
        }
    }
}

/// Ruby's lines for one action.
pub fn explain(g: &SiteGame, b: &Before, raw: &Value, action: &Action) -> Vec<String> {
    let bg = &b.game;
    let ag = &g.game;
    let mut out: Vec<String> = Vec::new();
    let who = ent_name(bg, action.entity_id());
    let kind_before = bg.r46().kind;
    match action {
        Action::Bid { company_sym, .. } if kind_before == RoundKind::Draft => {
            if bg.g1846_draft_only_one() {
                out.push(format!("{who} chooses {}", coname(bg, company_sym)));
            } else {
                out.push(format!("{who} chooses a company"));
            }
        }
        Action::Pass { .. } if kind_before == RoundKind::Draft => {
            // DraftDistribution#process_pass: the last company's price drops; at its floor the next player takes it
            if let Some(c) = bg.r46().draft.companies.first() {
                let (p0, p1) = (bg.g1846_min_bid(c), bg.g1846_min_bid(c) - 10);
                out.push(format!("{} price decreases from {} to {}", coname(bg, c), money(p0), money(p1)));
                if p1 == bg.g1846_min_auction_price(c) {
                    // (forced: the draft settles at once, the company its taker's)
                    let taker = ag.g1846_co_idx(c).and_then(|i| ag.companies[i].owner.player_id());
                    if let Some(p) = taker {
                        out.push(format!("{} chooses {}", pname(ag, p), coname(ag, c)));
                    }
                }
            }
        }
        Action::Pass { entity_id } if entity_id == crate::g1846::stock::STEAMBOAT && kind_before == RoundKind::Operating => {
            // G1846 Assign#process_pass: the Steamboat's assignments as they stand
            let st = bg.g46();
            let co = coname(bg, entity_id);
            match st.hex_assign.iter().find(|(_, v)| v.iter().any(|x| x == entity_id)) {
                Some((h, _)) => out.push(format!("{co} is assigned to {h}")),
                None => out.push(format!("{co} is not assigned to any hex")),
            }
            match st.corp_assign.iter().find(|(_, v)| v.iter().any(|x| x == entity_id)) {
                Some((c, _)) => out.push(format!("{co} is assigned to {c}")),
                None => out.push(format!("{co} is not assigned to any corporation or minor")),
            }
        }
        Action::Pass { .. } => {
            let line = match kind_before {
                RoundKind::Stock => {
                    let cur = &bg.sr46().current_actions;
                    if cur.is_empty() {
                        format!("{who} passes")
                    } else {
                        let bought = bg.g1846_bought();
                        let sold = cur.iter().any(|c| matches!(c, crate::g1846::stock::Cur::SellShares));
                        if bought && sold {
                            String::new()
                        } else {
                            format!("{who} declines {} shares", if bought { "to sell" } else { "to buy" })
                        }
                    }
                }
                _ => format!("{who} passes {}", b.step_label.clone().unwrap_or_default().to_lowercase()),
            };
            if !line.is_empty() {
                out.push(line.trim_end().to_string());
            }
        }
        Action::Par { corporation_sym, share_price, .. } => {
            out.push(format!("{who} pars {corporation_sym} at {}", money(*share_price)));
            let paid = cash_of(bg, action.entity_id()) - cash_of(ag, action.entity_id());
            out.push(format!("{who} buys a 20% share of {corporation_sym} from the Treasury for {}", money(paid)));
        }
        Action::BuyShares { corporation_sym, percent, .. } => {
            let buyer = action.entity_id();
            let paid = cash_of(bg, buyer) - cash_of(ag, buyer);
            let from = if raw.get("shares").and_then(Value::as_array).and_then(|v| v.first()).and_then(Value::as_str).and_then(|id| {
                let (c, i) = id.rsplit_once('_')?;
                bg.g1846_share(c, i.parse().ok()?).map(|s| s.owner.is_market())
            }) == Some(true)
            {
                "the market"
            } else {
                "the Treasury"
            };
            // (the receivership's president's certificate is bought as 10%)
            let pct = if bg.g1846_receivership(corporation_sym) && *percent == 20 { 10 } else { *percent };
            if buyer == corporation_sym {
                out.push(format!("{who} redeems a {pct}% share from {from} for {}", money(paid)));
            } else {
                out.push(format!("{who} buys a {pct}% share of {corporation_sym} from {from} for {}", money(paid)));
            }
        }
        Action::SellShares { corporation_sym, percent, .. } => {
            let seller = action.entity_id();
            let got = cash_of(ag, seller) - cash_of(bg, seller);
            let n = raw.get("shares").and_then(Value::as_array).map_or(1, |v| v.len().max(1));
            let pres = if n == 1 { format!("a {percent}% share") } else { format!("{n} shares") };
            let verb = if seller == corporation_sym { "issues" } else { "sells" };
            out.push(format!("{who} {verb} {pres} of {corporation_sym} and receives {}", money(got)));
        }
        Action::Assign { target, .. } => {
            let target_name = if ag.hex_idx.contains_key(target.as_str()) { target.clone() } else { target.clone() };
            out.push(format!("{who} is assigned to {target_name}"));
        }
        Action::BuyCompany { company_sym, price, .. } => {
            let owner = bg.g1846_co_idx(company_sym).and_then(|i| bg.companies[i].owner.player_id()).map(|p| pname(bg, p)).unwrap_or_else(|| "the market".into());
            out.push(format!("{who} buys {} from {owner} for {}", coname(bg, company_sym), money(*price)));
            // a minor's assets (G1846::Step::BuyCompany#process_buy_company)
            if bg.g1846_is_minor(company_sym) {
                let cash = bg.corp_idx.get(company_sym.as_str()).map_or(0, |&ci| bg.corporations[ci].cash);
                let home = bg.title_def().corporations().iter().find(|d| d.sym == company_sym.as_str()).map(|d| d.home_hex.to_string()).unwrap_or_default();
                let had = bg.hex_ref(&home).is_some_and(|h| h.tile.cities.iter().any(|c| c.tokens.iter().flatten().any(|t| t.corporation_id == action.entity_id())));
                let token = if had { String::new() } else { format!(", and a token on {home}") };
                out.push(format!("{who} receives {}, a 2 train{token}", money(cash)));
            }
        }
        Action::LayTile { hex_id, tile_id, rotation, .. } => {
            let op = match bg.g1846_co_idx(action.entity_id()) {
                Some(i) => bg.companies[i].owner.corp_sym().map(str::to_string).unwrap_or_else(|| action.entity_id().to_string()),
                None => action.entity_id().to_string(),
            };
            let cost = cash_of(bg, &op) - cash_of(ag, &op);
            let name = tile_id.rsplit_once('-').map_or(tile_id.as_str(), |x| x.0);
            let spender = if op != action.entity_id() { format!("{op} ({})", action.entity_id()) } else { op.clone() };
            let spend = if cost > 0 { format!(" spends {} and", money(cost)) } else { String::new() };
            out.push(format!("{spender}{spend} lays tile #{name} with rotation {rotation} on {}", hex_desc(bg, hex_id)));
        }
        Action::PlaceToken { hex_id, .. } => {
            let c = action.entity_id();
            let tokener = match bg.g1846_co_idx(c) {
                Some(i) if !bg.corp_idx.contains_key(c) => bg.companies[i].owner.corp_sym().map(str::to_string).unwrap_or_else(|| c.to_string()),
                _ => c.to_string(),
            };
            let cost = cash_of(bg, &tokener) - cash_of(ag, &tokener);
            let hex = bg.g1846_resolve_hex(hex_id).unwrap_or(hex_id.clone());
            if cost > 0 {
                out.push(format!("{tokener} places a token on {} for {}", hex_desc(bg, &hex), money(cost)));
            } else {
                out.push(format!("{tokener} places a token on {}", hex_desc(bg, &hex)));
            }
        }
        Action::RunRoutes { routes, .. } => {
            let prices = g.last_run_prices.as_ref().filter(|(id, _)| Some(*id) == raw.get("id").and_then(Value::as_i64)).map(|(_, p)| p.clone());
            for (k, (r, rd)) in raw.get("routes").and_then(Value::as_array).into_iter().flatten().zip(routes.iter()).enumerate() {
                let train = r.get("train").and_then(Value::as_str).unwrap_or("");
                let tname = bg.g1846_find_train(train).map(|(_, t)| t.name).unwrap_or_else(|| train.rsplit_once('-').map_or(train, |x| x.0).to_string());
                let rev = r.get("revenue").and_then(Value::as_i64).map(|x| x as i32).or_else(|| prices.as_ref().and_then(|p| p.get(k)).copied()).unwrap_or(0);
                let s = r.get("revenue_str").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| super::super::g1822::act::visited(rd).join("-"));
                out.push(format!("{who} runs a {tname} train for {}: {s}", money(rev)));
            }
        }
        Action::Dividend { kind, .. } => dividend_lines(bg, ag, action.entity_id(), kind.clone(), &mut out),
        Action::BuyTrain { train_name, price, .. } => {
            let (name, owner) = train_at(bg, train_name);
            let from = if owner == "depot" || owner.is_empty() {
                if bg.depot.discarded.iter().any(|t| &t.id == train_name) { "The Discard".to_string() } else { "The Depot".to_string() }
            } else {
                owner
            };
            let shown = match raw.get("variant").and_then(Value::as_str) {
                Some(v) => v.to_string(),
                None => name,
            };
            out.push(format!("{who} buys a {shown} train for {} from {from}", money(*price)));
        }
        Action::DiscardTrain { train_name, .. } => {
            let (name, _) = train_at(bg, train_name);
            out.push(format!("{who} discards {name}"));
        }
        Action::Bankrupt { .. } => {
            let p = bg.g1846_corp_owner(action.entity_id()).player_id().map(|p| pname(bg, p)).unwrap_or(who.clone());
            out.push(format!("{p} goes bankrupt and sells remaining shares"));
        }
        _ => {}
    }
    // the draft settled
    if kind_before == RoundKind::Draft && (ag.r46().kind != RoundKind::Draft || ag.finished) {
        draft_settled(bg, ag, &mut out);
    }
    // a minor's or receivership's automatic dividend inside a run (MinorHalfPay, G1846's receivership withhold)
    if let Action::RunRoutes { entity_id, .. } = action {
        let revenue: i32 = ag.site.as_ref().and_then(|r| r.op_history.get(entity_id)).and_then(|l| l.last()).map_or(0, |e| e.revenue);
        if bg.g1846_is_minor(entity_id) {
            let half = revenue / 2;
            if revenue > 0 {
                out.push(format!("{entity_id} withholds {}", money(half)));
                if let Some(p) = bg.corp_idx.get(entity_id.as_str()).and_then(|&ci| bg.corporations[ci].owner_id.player_id()) {
                    out.push(format!("{} receives {}", pname(bg, p), money(revenue - half)));
                }
            } else {
                out.push(format!("{entity_id} does not run"));
            }
        } else if bg.g1846_receivership(entity_id) {
            if revenue > 0 {
                out.push(format!("{entity_id} withholds {}", money(revenue)));
            } else {
                out.push(format!("{entity_id} does not run"));
            }
        }
    }
    // Dividend#skip!: the operator whose turn passed its dividend with nothing to pay "does not run" (G1846: a
    // receivership corporation without a train says so and moves left)
    if kind_before == RoundKind::Operating && !matches!(action, Action::Dividend { .. } | Action::RunRoutes { .. }) {
        if let Some(corp) = bg.g1846_or_entity() {
            let di = bg.r46().step_index(crate::g1846::Step::Dividend);
            let pending = di.is_some_and(|i| !bg.r46().passed[i]);
            let still = ag.r46().kind == RoundKind::Operating
                && ag.g1846_or_entity().as_deref() == Some(corp.as_str())
                && (ag.turn, ag.r46().round_num) == (bg.turn, bg.r46().round_num)
                && di.is_some_and(|i| !ag.r46().passed[i]);
            if pending && !still && bg.g1846_total_revenue() == 0 && !ag.g1846_closed(&corp) {
                let trainless = ag.corp_idx.get(corp.as_str()).is_some_and(|&ci| ag.corporations[ci].trains.is_empty());
                if !bg.g1846_is_minor(&corp) && bg.g1846_receivership(&corp) && trainless {
                    out.push(format!("{corp} is in receivership and does not own a train."));
                }
                out.push(format!("{corp} does not run"));
            }
        }
    }
    presidents(bg, ag, &mut out);
    price_moves(bg, ag, &mut out);
    // closings (the close cell, a phase)
    for c in &bg.g46().corporations {
        if !ag.g46().corporations.contains(c) && !bg.g1846_closed(c) {
            out.push(format!("{c} closes"));
        }
    }
    for c in &ag.companies {
        let was_open = bg.g1846_co_idx(&c.sym).is_some_and(|i| !bg.companies[i].closed);
        if was_open && c.closed && !c.sym.starts_with("Pass (") {
            out.push(format!("{} closes", c.name));
        }
    }
    // the phase and the rounds started
    if ag.phase.name != bg.phase.name {
        out.push(phase_line(ag));
    }
    let round_changed = (ag.r46().kind, ag.turn, ag.r46().round_num) != (bg.r46().kind, bg.turn, bg.r46().round_num);
    if round_changed && !ag.finished {
        if let Some(h) = round_header(ag) {
            out.push(h);
        }
    }
    out
}

/// Dividend#log_run_payout and #payout_shares (G1846: payout, half or withhold; each holder paid `ceil`, the treasury
/// paying the corporation, the pool nothing).
fn dividend_lines(bg: &BaseGame, ag: &BaseGame, c: &str, kind: DividendKind, out: &mut Vec<String>) {
    let revenue = bg.g1846_total_revenue();
    let withheld: i32 = match kind {
        DividendKind::Withhold => revenue,
        DividendKind::Payout => 0,
        // HalfPay#half: the corporation keeps the rounded-down half to the share's ten
        DividendKind::Half => (revenue / 20) * 10,
    };
    let paid = revenue - withheld;
    if withheld > 0 {
        out.push(format!("{c} withholds {}", money(withheld)));
    } else if paid == 0 {
        out.push(format!("{c} does not run"));
    }
    if paid > 0 {
        let per_share = paid as f64 / 10.0;
        let per = if per_share.fract() == 0.0 { money(per_share as i32) } else { format!("${per_share}") };
        let mut rec: Vec<(i32, String)> = Vec::new();
        for p0 in &bg.players {
            let d = ag.players.iter().find(|x| x.id == p0.id).map_or(0, |x| x.cash) - p0.cash;
            if d != 0 {
                rec.push((d, p0.name.clone()));
            }
        }
        for (c0, c1) in bg.corporations.iter().zip(ag.corporations.iter()) {
            let d = c1.cash - c0.cash - if c1.sym == c { withheld } else { 0 };
            if d != 0 {
                rec.push((d, c1.sym.clone()));
            }
        }
        rec.sort_by_key(|x| -x.0);
        let receivers: Vec<String> = rec.iter().map(|(d, n)| format!("{} to {n}", money(*d))).collect();
        let mut msg = format!("{c} pays out {} = {per} per share", money(paid));
        if !receivers.is_empty() {
            msg.push_str(&format!(" ({})", receivers.join(", ")));
        }
        out.push(msg);
    }
    let _ = EntityId::none();
}
