//! 1817's log lines (docs/SITE_ENGINE_RS_1817.md): Ruby's words (the templates of `Engine::Step::*`, `Engine::Phase`,
//! `InterestOnLoans` and `G1817::*`) for what an action did, read off the position before and after it. The main
//! beats: round and phase headers, the private auction, the corporation auctions and their sizes and subsidiaries,
//! passes, buys, sales, shorts, loans and their payoffs, interest, price moves, lays, stations, runs, dividends,
//! trains, discards, conversions, mergers, acquisitions and liquidations. A beat Ruby writes that is missing here
//! shows as fewer lines, never as wrong state (the log is display only).

use super::super::game::SiteGame;
use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::g1817::RoundKind;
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

/// (name, holder) of a train on a position: a corporation's sym, or "depot".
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
    let fam = game.fam17();
    (fam.companies)()
        .into_iter()
        .chain((fam.volatility_companies)())
        .find(|c| c.sym == sym)
        .map(|c| c.name.to_string())
        .unwrap_or_else(|| sym.to_string())
}

fn holder_name(game: &BaseGame, e: &EntityId) -> String {
    if let Some(p) = e.player_id() {
        pname(game, p)
    } else if e.is_market() {
        "the market".into()
    } else if let Some(c) = e.corp_sym() {
        c.to_string()
    } else {
        "the bank".into()
    }
}

/// An action's entity's name (a player's, a corporation's sym, a company's name).
fn ent_name(game: &BaseGame, id: &str) -> String {
    match game.g1817_entity(id) {
        crate::g1817::Ent::Player(p) => pname(game, p),
        crate::g1817::Ent::Corp(c) => c,
        crate::g1817::Ent::Company(c) => coname(game, &c),
    }
}

/// A hex as Ruby's log names it: "H9 (Pittsburgh)".
fn hex_desc(game: &BaseGame, hex: &str) -> String {
    match game.fam17().location_names.iter().find(|(h, _)| *h == hex) {
        Some((_, loc)) => format!("{hex} ({loc})"),
        None => hex.to_string(),
    }
}

/// "a 20% share" or "2 shares" (ShareBundle#num_presentation).
fn num_presentation(game: &BaseGame, corp: &str, share_ids: &[String], percent: i32) -> String {
    let n = share_ids.len().max(1);
    let _ = (game, corp);
    if n == 1 {
        format!("a {percent}% share")
    } else {
        format!("{n} shares")
    }
}

fn price(game: &BaseGame, corp: &str) -> Option<i32> {
    game.g1817_price(corp)
}

/// "-- Phase 2 (Operating Rounds: 1 | Train Limit: 4 | Available Tiles: Yellow) --"
fn phase_line(game: &BaseGame) -> String {
    let fam = game.fam17();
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

/// The lines written before the first action: the phase, the seed money, the optional rules.
pub fn start(g: &SiteGame) -> Vec<String> {
    let game = &g.game;
    let mut out = vec![phase_line(game)];
    if !game.g1817_volatility() {
        out.push(format!("Seed Money for initial auction is {}", money(game.fam17().seed_money)));
    }
    let rules: &[(&str, &str, &str)] = &[
        ("short_squeeze", "Short Squeeze", "Corporations with > 100% player ownership move a second time at end of SR"),
        ("five_shorts", "5 Shorts", "Only allow 5 shorts on 10 share corporations"),
        ("modern_trains", "Modern Trains", "7 & 8 trains earn $10 & $20 respectively for each station marker of the corporation"),
        ("volatility", "Volatility Expansion", "13 additional private companies and a modified initial auction"),
        // the site's own (Ruby has no such rule)
        ("capped_private_bids", "Private bids capped at face value", "No bid for a private company may exceed its face value (printed rule 4.2)"),
    ];
    let used: Vec<String> =
        rules.iter().filter(|(k, _, _)| game.optional_rules.iter().any(|r| r == k)).map(|(_, n, d)| format!(" * {n}: {d}")).collect();
    if !used.is_empty() {
        out.push("Optional rules used in this game:".into());
        out.extend(used);
    }
    out
}

/// Ruby `round_description`: "Stock Round 2", "Operating Round 2.1 (of 2)", "Merger and Conversion Round 2.1 (of 2)".
fn round_header(game: &BaseGame) -> Option<String> {
    let r = game.r17();
    let total = game.g17().operating_rounds;
    let turn = game.turn;
    Some(match r.kind {
        RoundKind::Auction => return None,
        RoundKind::Stock => format!("-- Stock Round {turn} --"),
        RoundKind::Operating => format!("-- Operating Round {turn}.{} (of {total}) --", r.round_num),
        RoundKind::Merger => format!("-- Merger and Conversion Round {turn}.{} (of {total}) --", r.round_num),
        RoundKind::Acquisition => format!("-- Acquisition Round {turn}.{} (of {total}) --", r.round_num),
    })
}

/// "X's share price moves left from $A to $B", one line per corporation whose price moved (not one reset).
fn price_moves(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for c in &a.corporations {
        let (p0, p1) = (price(b, &c.sym), price(a, &c.sym));
        if let (Some(x), Some(y)) = (p0, p1) {
            if x != y {
                let dir = if y > x { "right" } else { "left" };
                out.push(format!("{}'s share price moves {dir} from {} to {}", c.sym, money(x), money(y)));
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
    let kind_before = bg.r17().kind;
    match action {
        Action::Bid { company_sym, price, .. } => {
            // SelectionAuction#add_bid: the seed money the bank would provide
            let mut s = format!("{who} bids {} for {}", money(*price), coname(bg, company_sym));
            if bg.r17().auction.seed_money.is_some() {
                let value = bg.g1817_co_idx(company_sym).map_or(0, |i| bg.companies[i].value);
                s.push_str(&format!(", bank will provide {}", money((value - price).max(0))));
            }
            out.push(s);
        }
        Action::CorporationBid { corporation_sym, price, .. } => match kind_before {
            RoundKind::Stock if bg.r17().stock.auctioning.is_none() => out.push(format!("{who} auctions {corporation_sym} for {}", money(*price))),
            _ => out.push(format!("{who} bids {} for {corporation_sym}", money(*price))),
        },
        Action::Pass { .. } => {
            let line = match kind_before {
                RoundKind::Acquisition => {
                    let ma = &bg.r17().ma;
                    if let Some(o) = &ma.offer {
                        format!("{} declines to put {o} up for sale", bg.g1817_president(o).map(|p| pname(bg, p)).unwrap_or(who.clone()))
                    } else if ma.buyer.is_some() {
                        format!("{who} passes")
                    } else {
                        format!("{who} passes on {}", ma.auctioning.clone().unwrap_or_default())
                    }
                }
                RoundKind::Auction | RoundKind::Stock => {
                    let lot = if kind_before == RoundKind::Stock { bg.r17().stock.auctioning.clone() } else { bg.r17().auction.auctioning_with_bids().map(str::to_string) };
                    match lot {
                        Some(l) => format!("{who} passes on {}", if kind_before == RoundKind::Auction { coname(bg, &l) } else { l }),
                        None => format!("{who} passes"),
                    }
                }
                _ => format!("{who} passes {}", b.step_label.clone().unwrap_or_default().to_lowercase()),
            };
            out.push(line.trim_end().to_string());
        }
        // (process_choose writes no line: par_corporation's "starts with" follows)
        Action::Assign { target, target_type, .. } => {
            if target_type == "company" {
                let corp = bg.r17().stock.winning_bid.as_ref().map(|w| w.corp.clone()).unwrap_or_default();
                let value = bg.g1817_co_idx(target).map_or(0, |i| bg.companies[i].value);
                out.push(format!("{} used for forming {corp} contributing {} value", coname(bg, target), money(value)));
            } else if target_type == "corporation" {
                out.push(format!("{target} is offered at auction"));
            } else {
                out.push(format!("{who} builds a bridge on {target}"));
            }
        }
        Action::BuyShares { corporation_sym, percent, share_indices, .. } => {
            let buyer = action.entity_id();
            let cash_b = if let Ok(p) = buyer.parse::<u32>() { bg.g1817_player_cash(p) } else { bg.corp_idx.get(buyer).map_or(0, |&ci| bg.corporations[ci].cash) };
            let cash_a = if let Ok(p) = buyer.parse::<u32>() { ag.g1817_player_cash(p) } else { ag.corp_idx.get(buyer).map_or(0, |&ci| ag.corporations[ci].cash) };
            let from = if raw.get("shares").and_then(Value::as_array).and_then(|v| v.first()).and_then(Value::as_str).and_then(|id| {
                let (c, i) = id.rsplit_once('_')?;
                bg.g1817_share(c, i.parse().ok()?).map(|s| s.owner.is_market())
            }) == Some(true)
            {
                "the market"
            } else {
                "the Treasury"
            };
            let _ = share_indices;
            if buyer == corporation_sym {
                // (a corporation's own share in the stock round: its owner named, "share_str" without the corporation)
                let owner = bg.g1817_president(corporation_sym).map(|p| format!(" ({})", pname(bg, p))).unwrap_or_default();
                let sr = if kind_before == RoundKind::Stock { owner } else { String::new() };
                out.push(format!("{who}{sr} redeems a {percent}% share from {from} for {}", money(cash_b - cash_a)));
            } else {
                out.push(format!("{who} buys a {percent}% share of {corporation_sym} from {from} for {}", money(cash_b - cash_a)));
            }
        }
        Action::SellShares { corporation_sym, percent, .. } => {
            let seller = action.entity_id();
            let got = seller.parse::<u32>().map(|p| ag.g1817_player_cash(p) - bg.g1817_player_cash(p)).unwrap_or(0);
            let ids: Vec<String> = raw.get("shares").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
            out.push(format!("{who} sells {} of {corporation_sym} and receives {}", num_presentation(bg, corporation_sym, &ids, *percent as i32), money(got)));
        }
        Action::Short { corporation_sym, .. } => {
            let got = action.entity_id().parse::<u32>().map(|p| ag.g1817_player_cash(p) - bg.g1817_player_cash(p)).unwrap_or(0);
            let pct = bg.g17().shares.share_percent(corporation_sym);
            out.push(format!("{who} shorts a {pct}% share of {corporation_sym} for {}", money(got)));
        }
        Action::TakeLoan { .. } => {
            let c = action.entity_id();
            let got = ag.corp_idx.get(c).map_or(0, |&ci| ag.corporations[ci].cash) - bg.corp_idx.get(c).map_or(0, |&ci| bg.corporations[ci].cash);
            out.push(format!("{c} takes a loan and receives {}", money(got)));
        }
        Action::PayoffLoan { .. } => {
            let c = action.entity_id();
            out.push(format!("{c} pays off a loan for {}", money(bg.fam17().loan_value)));
        }
        Action::Convert { .. } => {
            let c = action.entity_id();
            out.push(format!("{c} converts from {} to {} shares", bg.g17().shares.total_shares(c), ag.g17().shares.total_shares(c)));
        }
        Action::Merge { corporation_sym, .. } => {
            if kind_before == RoundKind::Acquisition {
                if let Some((_, acq, p)) = &bg.r17().ma.winner {
                    out.push(format!("{corporation_sym} acquires {acq} for {}", money(*p)));
                }
            } else {
                out.push(format!("{} merges with {corporation_sym}", action.entity_id()));
            }
        }
        Action::LayTile { hex_id, tile_id, rotation, .. } => {
            // (the corporation a company lays for: its owner before the lay; the company may close with it)
            let op = match bg.g1817_co_idx(action.entity_id()) {
                Some(i) => bg.companies[i].owner.corp_sym().map(str::to_string).unwrap_or_else(|| action.entity_id().to_string()),
                None => action.entity_id().to_string(),
            };
            let cost = bg.corp_idx.get(op.as_str()).map_or(0, |&ci| bg.corporations[ci].cash) - ag.corp_idx.get(op.as_str()).map_or(0, |&ci| ag.corporations[ci].cash);
            let name = tile_id.rsplit_once('-').map_or(tile_id.as_str(), |x| x.0);
            // Tracker#pay_tile_cost!: the spender (a company's lay: its corporation, the company named)
            let spender = if op != action.entity_id() { format!("{op} ({})", action.entity_id()) } else { op.clone() };
            let spend = if cost > 0 { format!(" spends {} and", money(cost)) } else { String::new() };
            out.push(format!("{spender}{spend} lays tile #{name} with rotation {rotation} on {}", hex_desc(bg, hex_id)));
        }
        Action::PlaceToken { hex_id, .. } => {
            let c = action.entity_id();
            let cost = bg.corp_idx.get(c).map_or(0, |&ci| bg.corporations[ci].cash) - ag.corp_idx.get(c).map_or(0, |&ci| ag.corporations[ci].cash);
            let hex = bg.g1817_resolve_hex(hex_id).unwrap_or(hex_id.clone());
            if cost > 0 {
                out.push(format!("{c} places a token on {} for {}", hex_desc(bg, &hex), money(cost)));
            } else {
                out.push(format!("{c} places a token on {} ", hex_desc(bg, &hex)).trim_end().to_string());
            }
        }
        Action::RemoveToken { hex_id, .. } => out.push(format!("{who} removes token from {hex_id}")),
        Action::RunRoutes { routes, .. } => {
            // Route#process_run_routes: each route's revenue and Ruby's revenue_str (a record without them: the engine's
            // price of the route on the position before, its stops in turn)
            let prices = g.last_run_prices.as_ref().filter(|(id, _)| Some(*id) == raw.get("id").and_then(Value::as_i64)).map(|(_, p)| p.clone());
            for (k, (r, rd)) in raw.get("routes").and_then(Value::as_array).into_iter().flatten().zip(routes.iter()).enumerate() {
                let train = r.get("train").and_then(Value::as_str).unwrap_or("");
                let tname = train.rsplit_once('-').map_or(train, |x| x.0);
                let rev = r.get("revenue").and_then(Value::as_i64).map(|x| x as i32).or_else(|| prices.as_ref().and_then(|p| p.get(k)).copied()).unwrap_or(0);
                let s = r.get("revenue_str").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| super::super::g1822::act::visited(rd).join("-"));
                out.push(format!("{who} runs a {tname} train for {}: {s}", money(rev)));
            }
        }
        Action::Dividend { kind, .. } => {
            // Dividend#log_run_payout and #payout_shares (G1817's HalfPay: a 2-share corporation withholds revenue / 2.0)
            let c = action.entity_id();
            let revenue = bg.g1817_total_revenue();
            let size = bg.g17().shares.total_shares(c).max(1);
            let withheld: i32 = match kind {
                DividendKind::Withhold => revenue,
                DividendKind::Payout => 0,
                DividendKind::Half if size == 2 => revenue / 2,
                DividendKind::Half => (revenue / 2 / size) * size,
            };
            let paid = revenue - withheld;
            if withheld > 0 {
                out.push(format!("{c} withholds {}", money(withheld)));
            } else if paid == 0 {
                out.push(format!("{c} does not run"));
            }
            if paid > 0 {
                let per_share = paid as f64 / size as f64;
                let per = if per_share.fract() == 0.0 { money(per_share as i32) } else { format!("${per_share}") };
                // the receivers: each player's and corporation's cash moved by the payout, the paying one's less what it withheld
                let mut rec: Vec<(i32, String)> = Vec::new();
                for (p0, p1) in bg.players.iter().zip(ag.players.iter()) {
                    let d = p1.cash - p0.cash;
                    if d != 0 {
                        rec.push((d, p1.name.clone()));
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
        }
        Action::BuyTrain { train_name, price, .. } => {
            let (name, owner) = train_at(bg, train_name);
            let from = if owner == "depot" || owner.is_empty() { "The Depot".to_string() } else { owner };
            out.push(format!("{who} buys a {name} train for {} from {from}", money(*price)));
        }
        Action::DiscardTrain { train_name, .. } => {
            let name = train_name.rsplit_once('-').map_or(train_name.as_str(), |x| x.0);
            out.push(format!("{who} discards {name}"));
        }
        Action::Bankrupt { .. } => out.push(format!("{who} goes bankrupt")),
        _ => {}
    }
    // a corporation reset, a private won
    for c in &ag.companies {
        let o0 = bg.g1817_co_idx(&c.sym).map(|i| bg.companies[i].owner.clone());
        if o0.as_ref().is_some_and(|o| o.is_none()) && c.owner.is_player() && kind_before == RoundKind::Auction {
            // SelectionAuction#win_bid: the price, the seed money spent and left
            let pid = c.owner.player_id().unwrap_or(0);
            let paid = bg.g1817_player_cash(pid) - ag.g1817_player_cash(pid);
            let paid = if matches!(action, Action::Bid { .. }) && action.entity_id() == pid.to_string() { paid } else { paid.max(0) };
            let seed_before = bg.r17().auction.seed_money;
            let seed_after = if ag.r17().kind == RoundKind::Auction { ag.r17().auction.seed_money } else { seed_before.map(|s| s - (c.value - paid).max(0)) };
            let mut s = format!("{} wins the auction for {} with a bid of {}", holder_name(ag, &c.owner), coname(ag, &c.sym), money(paid));
            if let (Some(b), Some(a)) = (seed_before, seed_after) {
                if b > a {
                    s.push_str(&format!(" spending {} seed money, {} seed money remains", money(b - a), money(a)));
                }
            }
            out.push(s);
        }
    }
    // the stock round's corporation auction won (BuySellParShares#win_bid)
    if kind_before == RoundKind::Stock {
        let won = match (&bg.r17().stock.winning_bid, &ag.r17().stock.winning_bid) {
            (None, Some(w)) => Some((w.player, w.corp.clone(), w.price)),
            _ => None,
        };
        // (an auction settled and the corporation started within this move: no winning bid kept)
        let settled = bg.r17().stock.winning_bid.is_none() && ag.r17().stock.winning_bid.is_none() && ag.r17().kind == RoundKind::Stock;
        let started_now: Vec<&crate::entities::Corporation> = ag
            .corporations
            .iter()
            .filter(|c| !bg.g17().corps.get(&c.sym).is_some_and(|x| x.ipoed) && ag.g17().corps.get(&c.sym).is_some_and(|x| x.ipoed))
            .collect();
        if let Some((p, corp, price)) = won {
            out.push(format!("{} wins bid on {corp} for {}", pname(ag, p), money(price)));
        } else if settled {
            for c in &started_now {
                let p = ag.g1817_president(&c.sym).unwrap_or(0);
                let price = match action {
                    Action::CorporationBid { price, .. } => *price,
                    _ => bg.r17().stock.highest_bid().map_or(0, |b| b.price),
                };
                out.push(format!("{} wins bid on {} for {}", pname(ag, p), c.sym, money(price)));
            }
        }
        // BuySellParShares#par_corporation: the size and the subsidiaries settled
        let done: Option<String> = match (&bg.r17().stock.winning_bid, &ag.r17().stock.winning_bid) {
            (Some(w), None) => Some(w.corp.clone()),
            (None, None) if settled => started_now.first().map(|c| c.sym.clone()),
            _ => None,
        };
        if let Some(c) = done {
            let cash = ag.corp_idx.get(c.as_str()).map_or(0, |&ci| ag.corporations[ci].cash);
            out.push(format!("{c} starts with {} and {} shares", money(cash), ag.g17().shares.total_shares(&c)));
        }
    }
    for c in &ag.corporations {
        let (s0, s1) = (bg.g17().corps.get(&c.sym).is_some_and(|x| x.ipoed), ag.g17().corps.get(&c.sym).is_some_and(|x| x.ipoed));
        if s0 && !s1 {
            out.push(format!("{} is reset", c.sym));
        }
    }
    // interest (G1817 pay_interest!: after the corporation's BuyTrain step)
    if ag.r17().kind == RoundKind::Operating && kind_before == RoundKind::Operating {
        for c in ag.r17().oper.paid_loans.iter().filter(|c| !bg.r17().oper.paid_loans.contains(c)) {
            let owed = bg.g1817_interest_owed(c);
            let n = bg.g17().corps.get(c).map_or(0, |x| x.loans.len());
            if owed > 0 {
                out.push(format!("{c} pays {} interest for {n} loan{}", money(owed), if n == 1 { "" } else { "s" }));
            }
        }
    }
    // Dividend#skip!: an operating corporation whose turn passed its dividend without revenue "does not run"
    if kind_before == RoundKind::Operating && !matches!(action, Action::Dividend { .. }) {
        if let Some(corp) = bg.g1817_or_entity() {
            let di = bg.r17().step_index(crate::g1817::Step::Dividend);
            let pending = di.is_some_and(|i| !bg.r17().passed[i]);
            let still = ag.r17().kind == RoundKind::Operating
                && ag.g1817_or_entity().as_deref() == Some(corp.as_str())
                && (ag.turn, ag.r17().round_num) == (bg.turn, bg.r17().round_num)
                && di.is_some_and(|i| !ag.r17().passed[i]);
            let revenue = if let Action::RunRoutes { .. } = action { 0 } else { bg.g1817_total_revenue() };
            if pending && !still && revenue == 0 && super::started(ag, &corp) {
                out.push(format!("{corp} does not run"));
            }
        }
    }
    price_moves(bg, ag, &mut out);
    // liquidations
    for c in &ag.corporations {
        let liq = |x: &BaseGame| x.g1817_cell(&c.sym).is_some_and(|cell| cell.liquidation());
        if liq(ag) && !liq(bg) {
            out.push(format!("{} is liquidated", c.sym));
        }
    }
    // the phase and the rounds started
    if ag.phase.name != bg.phase.name {
        out.push(phase_line(ag));
    }
    let round_changed = (ag.r17().kind, ag.turn, ag.r17().round_num) != (bg.r17().kind, bg.turn, bg.r17().round_num);
    if round_changed && !ag.finished {
        if let Some(h) = round_header(ag) {
            out.push(h);
        }
    }
    out
}
