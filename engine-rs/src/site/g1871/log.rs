//! 1871's log lines (docs/SITE_ENGINE_RS_1871.md): Ruby's words (the templates of `Engine::Step::*`,
//! `Engine::SharePool`, `Engine::Phase` and `G1871::*`) for what an action did, read off the position before and
//! after it. The main beats: the setup (the Mainline, the Shortline, the Union Bank's share, the PEIR's tokens, the
//! piles), the auction (offers, bids, passes, wins, forced buys, the auto-pass), pars, buys and sales (the Union
//! Bank's, the exchanges), the split (each choice and the share exchange), lays, stations, runs, dividends (the PEIR's
//! half pay, the 400 bonus), trains (the Hunslet's), discards, bankruptcies, presidencies, price moves, closings, the
//! phase and the rounds. A beat Ruby writes that is missing here shows as fewer lines, never as wrong state (the log
//! is display only).

use super::super::game::SiteGame;
use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::g1871::shares::ub_id;
use crate::g1871::RoundKind;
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

fn holder_name(game: &BaseGame, e: &EntityId) -> String {
    if *e == ub_id() {
        "Union Bank".into()
    } else if let Some(p) = e.player_id() {
        pname(game, p)
    } else if let Some(c) = e.corp_sym() {
        c.to_string()
    } else if e.is_market() {
        "the market".into()
    } else {
        "the bank".into()
    }
}

fn coname(game: &BaseGame, sym: &str) -> String {
    game.g1871_company_name(sym)
}

/// An action's entity's name (a player's, the Union Bank, a corporation's sym, a company's name).
fn ent_name(game: &BaseGame, id: &str, entity_type: Option<&str>) -> String {
    match game.g1871_entity_typed(id, entity_type) {
        crate::g1871::Ent::Player(p) => pname(game, p),
        crate::g1871::Ent::UnionBank => "Union Bank".into(),
        crate::g1871::Ent::Corp(c) => c,
        crate::g1871::Ent::Company(c) => coname(game, &c),
    }
}

fn cash_of(game: &BaseGame, e: &EntityId) -> i32 {
    game.g1871_cash_of(e)
}

fn corp_cash(game: &BaseGame, sym: &str) -> i32 {
    game.corp_idx.get(sym).map_or(0, |&ci| game.corporations[ci].cash)
}

/// "-- Phase 2H (Operating Rounds: 1 | Train Limit: 4 | Available Tiles: Yellow) --"
fn phase_line(game: &BaseGame) -> String {
    let Some(p) = game.title_def().phases().into_iter().find(|p| p.name == game.phase.name) else { return String::new() };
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

/// The lines written before the first action: the phase, the printed rules in force, G1871#setup_preround's PEIR
/// tokens and the shuffle's Mainline, Shortline and the Union Bank's share, the auction's piles.
pub fn start(g: &SiteGame) -> Vec<String> {
    let game = &g.game;
    let st = game.g71();
    let mut out = vec![phase_line(game)];
    let used: Vec<String> = super::rule_options()
        .into_iter()
        .filter(|o| game.optional_rules.iter().any(|r| Some(r.as_str()) == o["sym"].as_str()))
        .map(|o| format!(" * {}: {}", o["short_name"].as_str().unwrap_or(""), o["desc"].as_str().unwrap_or("")))
        .collect();
    if !used.is_empty() {
        out.push("Optional rules used in this game:".into());
        out.extend(used);
    }
    for (c, _) in &st.peir_corporation_shares {
        out.push(format!("Setting up PEIR token for {} on {}", super::full_name(game, c), game.g1871_home(c)));
    }
    let (ml, sl, rc) = (game.g1871_mainline(), game.g1871_shortline(), st.random_corporation.clone());
    out.push(format!("Mainline: {} ({ml})", super::full_name(game, &ml)));
    out.push(format!("Shortline: {} ({sl})", super::full_name(game, &sl)));
    out.push(format!("Union Bank Share: {} ({rc})", super::full_name(game, &rc)));
    for p in &st.round.entities {
        let pile: Vec<String> = st.unsold.get(p).cloned().unwrap_or_default().iter().map(|c| coname(game, c)).collect();
        out.push(format!("Offer pile for {}: {}", pname(game, *p), pile.join(", ")));
    }
    out
}

/// Ruby `round_description`: "Stock Round 2", "Operating Round 2.1 (of 2)".
fn round_header(game: &BaseGame) -> Option<String> {
    let r = game.r71();
    let total = game.g71().operating_rounds.max(1);
    let turn = game.turn;
    Some(match r.kind {
        RoundKind::Auction => return None,
        RoundKind::Stock => format!("-- Stock Round {turn} --"),
        RoundKind::Operating => format!("-- Operating Round {turn}.{} (of {total}) --", r.round_num),
    })
}

/// "X's share price moves right from $A to $B", one line per corporation whose price moved.
fn price_moves(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for c in &a.g71().corporations {
        let (c0, c1) = (b.g71().corps.get(c).and_then(|x| x.price), a.g71().corps.get(c).and_then(|x| x.price));
        let (Some(f), Some(t)) = (c0, c1) else { continue };
        if f == t {
            continue;
        }
        let (Some(p0), Some(p1)) = (b.g1871_price(c), a.g1871_price(c)) else { continue };
        let mut dirs = Vec::new();
        if t.0 < f.0 {
            dirs.push("up");
        }
        if t.0 > f.0 {
            dirs.push("down");
        }
        if t.1 < f.1 {
            dirs.push("left");
        }
        if t.1 > f.1 {
            dirs.push("right");
        }
        out.push(format!("{c}'s share price moves {} from {} to {}", dirs.join(" and "), money(p0), money(p1)));
    }
}

/// The president changes (SharePool#transfer_shares' lines).
fn presidents(b: &BaseGame, a: &BaseGame, out: &mut Vec<String>) {
    for c in &a.g71().corporations {
        let (o0, o1) = (b.g71().corps.get(c).map(|x| x.owner.clone()), a.g71().corps.get(c).map(|x| x.owner.clone()));
        let (Some(o0), Some(o1)) = (o0, o1) else { continue };
        if o0 == o1 || o1.is_none() || !b.g71().corps.get(c).is_some_and(|x| x.ipoed) {
            continue;
        }
        out.push(format!("{} becomes the president of {c}", holder_name(a, &o1)));
    }
}

/// Ruby's lines for one action.
pub fn explain(g: &SiteGame, b: &Before, raw: &Value, action: &Action) -> Vec<String> {
    let bg = &b.game;
    let ag = &g.game;
    let mut out: Vec<String> = Vec::new();
    let et = raw.get("entity_type").and_then(Value::as_str);
    let who = ent_name(bg, action.entity_id(), et);
    let kind_before = bg.r71().kind;
    let purchase_for_ub = raw.get("purchase_for").and_then(Value::as_i64) == Some(-1);
    match action {
        Action::Offer { company_sym, .. } => out.push(format!("{who} offers {}", coname(bg, company_sym))),
        Action::Bid { company_sym, price, .. } => out.push(format!("{who} bids {} for {}", money(*price), coname(bg, company_sym))),
        Action::Pass { .. } if kind_before == RoundKind::Auction => {
            if let Some(c) = &bg.r71().auction.auctioning {
                out.push(format!("{who} passes on {}", coname(bg, c)));
            }
        }
        Action::Pass { .. } => {
            let line = match kind_before {
                RoundKind::Stock => {
                    let cur = &bg.r71().stock.current_actions;
                    if cur.is_empty() {
                        format!("{who} passes")
                    } else {
                        let bought = bg.g1871_bought();
                        let sold = cur.iter().any(|c| matches!(c, crate::g1871::stock::TurnAct::Sell { .. }));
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
            let buyer = if purchase_for_ub { "Union Bank".to_string() } else { who.clone() };
            out.push(format!("{buyer} pars {corporation_sym} at {}", money(*share_price)));
            out.push(format!("{buyer} buys a 20% share of {corporation_sym} from the market for {}", money(share_price * 2)));
        }
        Action::BuyShares { corporation_sym, percent, .. } => {
            let from = raw
                .get("shares")
                .and_then(Value::as_array)
                .and_then(|v| v.first())
                .and_then(Value::as_str)
                .and_then(|id| bg.g1871_share_by_id(id))
                .map(|i| bg.g71().shares.all[i].owner.clone());
            let from_name = match &from {
                Some(o) if o.is_market() => "the market".to_string(),
                Some(o) if o.corp_sym().is_some() => "the Treasury".to_string(),
                _ => "the market".to_string(),
            };
            if et == Some("company") {
                let owner = bg.g1871_co_idx(action.entity_id()).and_then(|i| bg.companies[i].owner.player_id()).map(|p| pname(bg, p)).unwrap_or_default();
                let res = if from.as_ref().is_some_and(|o| o.corp_sym().is_some()) { "reserved share" } else { "share" };
                out.push(format!("{owner} exchanges {who} for a {percent}% {res} of {corporation_sym}"));
            } else {
                let buyer = if purchase_for_ub { ub_id() } else { EntityId::player(action.entity_id().parse().unwrap_or(0)) };
                let paid = cash_of(bg, &buyer) - cash_of(ag, &buyer);
                let lent = if purchase_for_ub {
                    let p = EntityId::player(action.entity_id().parse().unwrap_or(0));
                    cash_of(bg, &p) - cash_of(ag, &p)
                } else {
                    0
                };
                let name = holder_name(bg, &buyer);
                out.push(format!("{name} buys a {percent}% share of {corporation_sym} from {from_name} for {}", money(paid + lent)));
                if lent > 0 {
                    out.push(format!("{who} lends {} to the Union Bank", money(lent)));
                }
            }
        }
        Action::SellShares { corporation_sym, percent, .. } => {
            let seller = match bg.g1871_entity_typed(action.entity_id(), et) {
                crate::g1871::Ent::UnionBank => ub_id(),
                crate::g1871::Ent::Player(p) => EntityId::player(p),
                crate::g1871::Ent::Corp(c) => EntityId::corporation(&c),
                crate::g1871::Ent::Company(_) => EntityId::none(),
            };
            let got = cash_of(ag, &seller) - cash_of(bg, &seller);
            let got = if seller.corp_sym().is_some() { corp_cash(ag, action.entity_id()) - corp_cash(bg, action.entity_id()) } else { got };
            let n = raw.get("shares").and_then(Value::as_array).map_or(1, |v| v.len().max(1));
            let what = if n == 1 { format!("a {percent}% share") } else { format!("{n} shares") };
            out.push(format!("{who} sells {what} of {corporation_sym} and receives {}", money(got)));
        }
        Action::Split { corporation_sym, .. } => out.push(format!("{who} splits {}", super::full_name(bg, corporation_sym))),
        Action::Choose { choice, .. } => split_lines(bg, ag, &who, choice, &mut out),
        Action::BuyCompany { company_sym, price, .. } => {
            let owner = bg.g1871_co_idx(company_sym).and_then(|i| bg.companies[i].owner.player_id()).map(|p| pname(bg, p)).unwrap_or_default();
            out.push(format!("{who} buys {} from {owner} for {}", coname(bg, company_sym), money(*price)));
        }
        Action::PurchaseTrain { .. } => {
            let corp = bg.g1871_co_idx(action.entity_id()).and_then(|i| bg.companies[i].owner.corp_sym().map(str::to_string)).unwrap_or_default();
            if let Some(t) = bg.g1871_depot_trains().into_iter().next() {
                out.push(format!("{corp} closes the {} to purchase a {} train for {}", coname(bg, action.entity_id()), t.name, money(t.price)));
            }
        }
        Action::LayTile { hex_id, tile_id, rotation, .. } => {
            let op = action.entity_id().to_string();
            let cost = corp_cash(bg, &op) - corp_cash(ag, &op);
            let name = tile_id.rsplit_once('-').map_or(tile_id.as_str(), |x| x.0);
            let spend = if cost > 0 { format!(" spends {} and", money(cost)) } else { String::new() };
            out.push(format!("{op}{spend} lays tile #{name} with rotation {rotation} on {}", hex_desc(bg, hex_id)));
        }
        Action::PlaceToken { hex_id, .. } => {
            let c = action.entity_id();
            let cost = corp_cash(bg, c) - corp_cash(ag, c);
            let hex = bg.g1871_resolve_hex(hex_id).unwrap_or(hex_id.clone());
            if cost > 0 {
                out.push(format!("{c} places a token on {} for {}", hex_desc(bg, &hex), money(cost)));
            } else {
                out.push(format!("{c} places a token on {}", hex_desc(bg, &hex)));
            }
        }
        Action::RunRoutes { routes, .. } => {
            let prices = g.last_run_prices.as_ref().filter(|(id, _)| Some(*id) == raw.get("id").and_then(Value::as_i64)).map(|(_, p)| p.clone());
            for (k, (r, rd)) in raw.get("routes").and_then(Value::as_array).into_iter().flatten().zip(routes.iter()).enumerate() {
                let train = r.get("train").and_then(Value::as_str).unwrap_or("");
                let tname = bg.g1871_find_owned_train(train).map(|(_, t)| t.name).unwrap_or_else(|| train.rsplit_once('-').map_or(train, |x| x.0).to_string());
                let rev = r.get("revenue").and_then(Value::as_i64).map(|x| x as i32).or_else(|| prices.as_ref().and_then(|p| p.get(k)).copied()).unwrap_or(0);
                let s = r.get("revenue_str").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| rd.hexes.join("-"));
                out.push(format!("{who} runs a {tname} train for {}: {s}", money(rev)));
            }
        }
        Action::Dividend { kind, .. } => dividend_lines(bg, ag, action.entity_id(), kind.clone(), &mut out),
        Action::BuyTrain { train_name, price, .. } => {
            let from = bg.g1871_find_owned_train(train_name).map(|(o, _)| o).unwrap_or_else(|| "The Depot".to_string());
            let name = bg.g1871_find_owned_train(train_name).map(|(_, t)| t.name).unwrap_or_else(|| {
                bg.depot.trains.iter().find(|t| &t.id == train_name).map(|t| t.name.clone()).unwrap_or_else(|| train_name.rsplit_once('-').map_or(train_name.as_str(), |x| x.0).to_string())
            });
            out.push(format!("{who} buys a {name} train for {} from {from}", money(*price)));
        }
        Action::DiscardTrain { train_name, .. } => {
            let name = bg.g1871_find_owned_train(train_name).map(|(_, t)| t.name).unwrap_or_else(|| train_name.clone());
            out.push(format!("{who} discards {name}"));
        }
        Action::Bankrupt { .. } => {
            let p = super::corp_player(bg, action.entity_id()).map(|p| pname(bg, p)).unwrap_or(who.clone());
            out.push(format!("{p} goes bankrupt and sells remaining shares"));
        }
        _ => {}
    }
    // the auction's sale (a win, a forced buy) and the auto-pass of a bidder who can't pay
    if kind_before == RoundKind::Auction {
        for c in &bg.companies {
            let Some(i) = ag.g1871_co_idx(&c.sym) else { continue };
            let (o0, o1) = (&c.owner, &ag.companies[i].owner);
            if o0 != o1 {
                if let Some(p) = o1.player_id() {
                    let paid = bg.g1871_player_cash(p) - ag.g1871_player_cash(p);
                    let bid = bg.r71().auction.highest(&c.sym).map(|(w, _)| w);
                    if bid == Some(p) || matches!(action, Action::Bid { .. }) {
                        out.push(format!("{} wins {} for {}", pname(ag, p), c.name, money(paid)));
                    } else if bg.r71().auction.receiver == Some(p) {
                        out.push(format!("{} is forced to buy {} for {}", pname(ag, p), c.name, money(paid)));
                    } else {
                        out.push(format!("{} is forced to buy {} for {} - highest cash", pname(ag, p), c.name, money(paid)));
                    }
                }
            }
        }
    }
    presidents(bg, ag, &mut out);
    price_moves(bg, ag, &mut out);
    // closings
    for c in &bg.g71().corporations {
        let was = bg.corp_idx.get(c.as_str()).is_some_and(|&ci| !bg.corporations[ci].closed);
        let now = ag.corp_idx.get(c.as_str()).is_some_and(|&ci| ag.corporations[ci].closed);
        if was && now {
            out.push(if c == crate::g1871::PEIR { "Closing the PEIR".to_string() } else { format!("{c} closes") });
        }
    }
    for c in &ag.companies {
        let was_open = bg.g1871_co_idx(&c.sym).is_some_and(|i| !bg.companies[i].closed);
        if was_open && c.closed {
            out.push(format!("Closing {}", c.name));
        }
    }
    // the phase and the rounds started
    if ag.phase.name != bg.phase.name {
        out.push(phase_line(ag));
    }
    let round_changed = (ag.r71().kind, ag.turn, ag.r71().round_num) != (bg.r71().kind, bg.turn, bg.r71().round_num);
    if round_changed && !ag.finished {
        if let Some(h) = round_header(ag) {
            out.push(h);
        }
    }
    out
}

/// A hex as Ruby's log names it: "N18 (Vernon River)" where the map names it.
fn hex_desc(_game: &BaseGame, hex: &str) -> String {
    match crate::title::g1871_data::LOCATION_NAMES.iter().find(|(h, _)| *h == hex) {
        Some((_, loc)) => format!("{hex} ({loc})"),
        None => hex.to_string(),
    }
}

/// The split's choice lines (G1871::Round::Stock's).
fn split_lines(bg: &BaseGame, ag: &BaseGame, who: &str, choice: &str, out: &mut Vec<String>) {
    use crate::g1871::split::*;
    let r = bg.r71();
    let parent = r.split_corporation.clone().unwrap_or_default();
    let pname_ = super::full_name(bg, &parent);
    match r.split {
        SPLIT_PICK_BRANCH => out.push(format!("{who} picks {} as the new company", super::full_name(bg, choice))),
        SPLIT_PICK_TOKENS if choice == "done" => out.push(format!("{who} is done swapping tokens")),
        SPLIT_PICK_TOKENS => {
            let hex = bg
                .corp_idx
                .get(parent.as_str())
                .and_then(|&ci| choice.parse::<usize>().ok().and_then(|k| bg.corporations[ci].tokens.get(k)))
                .map(|t| t.city_hex_id.clone())
                .unwrap_or_default();
            let branch = r.split_branch.as_deref().map(|b| super::full_name(bg, b)).unwrap_or_default();
            out.push(format!("{pname_} token in {hex} is replaced with {branch} token"));
        }
        SPLIT_PICK_PAR => {
            let branch = r.split_branch.clone().unwrap_or_default();
            out.push(format!("Setting par of {} to ${}", super::full_name(bg, &branch), choice.split(',').next().unwrap_or("")));
            out.push(format!("{branch} receives {} from its market shares", money(corp_cash(ag, &branch) - corp_cash(bg, &branch))));
        }
        SPLIT_PICK_TRAINS if choice == "done" => out.push(format!("{who} is done transferring trains")),
        SPLIT_PICK_TRAINS => {
            let branch = r.split_branch.as_deref().map(|b| super::full_name(bg, b)).unwrap_or_default();
            let name = bg.g1871_find_owned_train(choice).map(|(_, t)| t.name).unwrap_or_else(|| choice.to_string());
            out.push(format!("{who} transfers {name} to {branch}"));
        }
        SPLIT_PICK_MONEY => {
            let branch = r.split_branch.as_deref().map(|b| super::full_name(bg, b)).unwrap_or_default();
            out.push(format!("{pname_} transfers ${} to {branch}", choice.trim()));
        }
        SPLIT_PICK_HUNSLET if choice == "yes" => {
            let branch = r.split_branch.as_deref().map(|b| super::full_name(bg, b)).unwrap_or_default();
            out.push(format!("{who} is transferring the Hunslet to {branch}"));
        }
        _ => {}
    }
    if ag.r71().split == 0 && bg.r71().split != 0 {
        out.push("Split completed".into());
    }
}

/// Dividend#log_run_payout and #payout_shares (G1871: payout, withhold, the PEIR's half; each holder paid `ceil`, the
/// market's and the treasury's shares paying the corporation; the 400 cell's bonus).
fn dividend_lines(bg: &BaseGame, ag: &BaseGame, c: &str, kind: DividendKind, out: &mut Vec<String>) {
    let revenue = bg.g1871_total_revenue();
    let corp_gain = corp_cash(ag, c) - corp_cash(bg, c);
    match kind {
        DividendKind::Withhold => {
            out.push(format!("{c} withholds {}", money(revenue)));
            return;
        }
        DividendKind::Half => out.push(format!("{c} pays half: {} withheld", money(revenue / 2))),
        DividendKind::Payout => {}
    }
    let mut rec: Vec<(i32, String)> = Vec::new();
    for p0 in &bg.players {
        let d = ag.players.iter().find(|x| x.id == p0.id).map_or(0, |x| x.cash) - p0.cash;
        if d != 0 {
            rec.push((d, p0.name.clone()));
        }
    }
    let ub = ag.g71().ub_cash - bg.g71().ub_cash;
    if ub != 0 {
        rec.push((ub, "Union Bank".into()));
    }
    if corp_gain != 0 {
        rec.push((corp_gain, c.to_string()));
    }
    rec.sort_by_key(|x| -x.0);
    let receivers: Vec<String> = rec.iter().map(|(d, n)| format!("{} to {n}", money(*d))).collect();
    let paid = if kind == DividendKind::Half { revenue - revenue / 2 } else { revenue };
    let mut msg = format!("{c} pays out {}", money(paid));
    if !receivers.is_empty() {
        msg.push_str(&format!(" ({})", receivers.join(", ")));
    }
    out.push(msg);
    let at = bg.g71().corps.get(c).and_then(|x| x.price);
    if kind == DividendKind::Payout
        && at.and_then(|at| bg.g71().market.cell(at)).is_some_and(|cell| cell.types.contains(&crate::g1871::market::CellType::PaysBonus))
    {
        out.push(format!("{c} pays out an additional $40 per share"));
    }
}
