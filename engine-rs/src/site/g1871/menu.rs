//! 1871's move menu as facts (RawMenu, docs/SITE_ENGINE_RS_1871.md §4.3): what a player may do now, as complete site
//! actions with the numbers the hands need, read off the legal-move generator's **own-only set** (Ruby's set,
//! `CrossPlayerPolicy::RULES`, with the own-only rule applied by `act::cross_player`: no train from a corporation
//! another player acts for, no private another player owns -- exactly the generator's RESTRICTED moves; the Union
//! Bank's purchases are its owner's only in both) with **no fallback** to Ruby's set when nothing is left (`deadEnd`,
//! `othersLeftOut`, as 1822's, 1817's and 1846's).
//!
//! Shared facts keep step 1's shapes (`par`, `buy`, `sell`, `turn`, `tileHexes`, `tokens`, `routes`, `dividend`,
//! `trains`, `trainBuy`, `discard`, `pass`, `programs`, `bankrupt`, `buyCompany`); 1871's own are new facts the client
//! words: `offer`, `auction` (with `forcedBuy`), `tranches`, `unionBank`, `exchanges`, `split`, `issue`, `hunslet`,
//! `consent` (the Vernon River Bridge on N18), `sbc` (the '9' tile), and every offered move in `moves` (each with its
//! price range), so no decision is ever without an action. Previews are the move applied on a copy (exact by
//! construction); each consequence a move has beyond its own (a forced buy, the split's share exchange, a presidency
//! changing hands, the Union Bank's pooled money) is spelled out on the move's fact.

use super::super::game::SiteGame;
use super::super::menu::player_name;
use super::act::sval;
use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::g1871::legal::Move;
use crate::g1871::shares::ub_id;
use crate::g1871::split::{SPLIT_PICK_BRANCH, SPLIT_PICK_HUNSLET, SPLIT_PICK_MONEY, SPLIT_PICK_PAR, SPLIT_PICK_TOKENS, SPLIT_PICK_TRAINS};
use crate::g1871::{Ent, RoundKind, Step};
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;
use serde_json::{json, Map, Value};

fn atype(a: &Value) -> &str {
    a.get("type").and_then(Value::as_str).unwrap_or("")
}

/// One offered move: the generator's move and its wire form (the site's ids are the engine's).
pub struct Offer {
    pub m: Move,
    pub action: Value,
}

impl Offer {
    fn range(&self) -> Value {
        self.m.price.map_or(Value::Null, |r| json!({"min": r.lo, "max": r.hi, "step": r.step}))
    }
}

/// The site's moves now: (offered, left out by the own-only rule). Offered: Ruby's set without the cross-player
/// moves (the generator's RESTRICTED set with no cross-player fallback). Left out: Ruby's cross-player moves.
pub fn offers(g: &mut SiteGame) -> (Vec<Offer>, Vec<Offer>) {
    let mut keep = Vec::new();
    let mut left = Vec::new();
    for (m, w) in super::act::moves(g) {
        let o = Offer { action: w, m };
        if super::act::cross_player(&g.game, &o.m) {
            left.push(o);
        } else {
            keep.push(o);
        }
    }
    (keep, left)
}

fn of<'a>(list: &'a [Offer], t: &'a str) -> impl Iterator<Item = &'a Offer> + 'a {
    list.iter().filter(move |o| atype(&o.action) == t)
}

fn corp_name(g: &SiteGame, sym: &str) -> String {
    super::full_name(&g.game, sym)
}

/// A company's name: the game's (Ruby `Company#name`), so the PEIR's P companies made at the setup ("PEIR - Georgetown -
/// 6") are named too, not only the title's companies.
fn company_name(g: &SiteGame, sym: &str) -> String {
    g.game.g1871_company_name(sym)
}

/// The move applied on a copy (previews: exact by construction).
fn after(g: &SiteGame, o: &Offer) -> Option<BaseGame> {
    after_move(&g.game, &o.m)
}

fn after_move(game: &BaseGame, m: &Move) -> Option<BaseGame> {
    let mut c = game.clone_for_search_without_log();
    c.g1871_apply_move(m).ok()?;
    Some(c)
}

fn player_cash(game: &BaseGame, seat: u32) -> i32 {
    game.players.iter().find(|p| p.id == seat).map_or(0, |p| p.cash)
}

fn corp_cash(game: &BaseGame, sym: &str) -> i32 {
    game.corp_idx.get(sym).map_or(0, |&ci| game.corporations[ci].cash)
}

fn ub_cash(game: &BaseGame) -> i32 {
    game.g71().ub_cash
}

fn player_json(g: &SiteGame, seat: u32) -> Value {
    let site = g.site_id(seat);
    json!({"id": site, "name": player_name(g, site), "cash": player_cash(&g.game, seat)})
}

fn pname(g: &SiteGame, seat: u32) -> String {
    player_name(g, g.site_id(seat))
}

/// The moves' entity's player (the Union Bank's owner for the Union Bank; a company's owner or its corporation's
/// acting player; a player).
fn move_player(game: &BaseGame, o: &Offer) -> Option<u32> {
    let id = sval(o.action.get("entity"));
    let e = game.g1871_entity_typed(&id, o.action.get("entity_type").and_then(Value::as_str));
    super::acting_for(game, &e)
}

/// The player's menu: Value::Null when they may do nothing now.
pub fn menu(g: &mut SiteGame, pid: u32) -> Value {
    if g.game.finished {
        return Value::Null;
    }
    let Some((bi, step, ent)) = super::active(&g.game) else { return Value::Null };
    if !super::menu_players(g).contains(&pid) {
        return Value::Null;
    }
    let seat = g.seat(pid);
    let (all, left_out) = offers(g);
    // (the generator's run is the router's: kept for the auto-route and the check at this position, one router call)
    if let Some(Action::RunRoutes { entity_id, routes, .. }) = all.iter().map(|o| &o.m.action).find(|a| matches!(a, Action::RunRoutes { .. })) {
        g.g1871.route_cache = Some((g.engine_count, entity_id.clone(), routes.clone()));
    }
    // the player's own moves (the step's entity, the companies and the Union Bank acting beside it)
    let mine: Vec<Offer> = all.into_iter().filter(|o| move_player(&g.game, o) == Some(seat)).collect();
    let (actor, ent_id) = match &ent {
        Ent::Player(p) => {
            let s = g.site_id(*p);
            (json!({"type": "player", "id": s, "name": player_name(g, s)}), json!(s))
        }
        Ent::UnionBank => (json!({"type": "unionBank", "id": super::UB_ID, "name": "Union Bank"}), json!(super::UB_ID)),
        Ent::Corp(c) => {
            let mut a = json!({"type": "corporation", "id": c, "name": corp_name(g, c)});
            if super::ub_presides(&g.game, c) {
                a["for"] = json!({"type": "unionBank", "words": format!("The Union Bank presides {c}: you act for it as the Union Bank's owner")});
            }
            (a, json!(c))
        }
        Ent::Company(c) => (json!({"type": "company", "id": c, "name": company_name(g, c)}), json!(c)),
    };
    let mut m = Map::new();
    m.insert("actor".into(), actor);
    m.insert("description".into(), json!(super::view::step_label(g)));
    m.insert("roundName".into(), json!(super::round_name(&g.game)));
    m.insert("passDescription".into(), json!(super::view::pass_description(g)));
    m.insert("step".into(), json!(super::step_class(step)));
    m.insert("types".into(), json!(super::ruby_actions(&g.game)));
    m.insert("unsupported".into(), json!([]));
    let kind = g.game.r71().kind;
    if kind == RoundKind::Stock && matches!(ent, Ent::Player(_)) && step == Step::BuySellParSplitShares {
        m.insert("programs".into(), json!(["program_buy_shares", "program_share_pass"]));
    }
    let moves: Vec<Value> = mine.iter().map(|o| json!({"type": atype(&o.action), "action": o.action, "range": o.range()})).collect();
    m.insert("moves".into(), json!(moves));
    if mine.is_empty() {
        m.insert("deadEnd".into(), json!(super::act::dead_end(!left_out.is_empty())));
    }
    if !left_out.is_empty() {
        let lo: Vec<Value> = left_out
            .iter()
            .map(|o| {
                let (kind, target, owner, from) = match &o.m.action {
                    Action::BuyTrain { train_name, .. } => {
                        let from = super::act::train_info(g, train_name).1;
                        ("train", train_name.clone(), super::corp_player(&g.game, &from), Some(from))
                    }
                    Action::BuyCompany { company_sym, .. } => {
                        let owner = g.game.g1871_co_idx(company_sym).and_then(|i| g.game.companies[i].owner.player_id());
                        ("company", company_sym.clone(), owner, None)
                    }
                    _ => ("other", String::new(), None, None),
                };
                let mut x = json!({"kind": kind, "sym": target, "owner": owner.map(|p| g.site_id(p)), "ownerName": owner.map(|p| pname(g, p))});
                if let Some(f) = from {
                    x["from"] = json!(f);
                }
                x
            })
            .collect();
        m.insert("othersLeftOut".into(), json!(lo));
    }
    if let Some(p) = of(&mine, "pass").find(|o| o.action.get("entity") == Some(&ent_id)).or_else(|| of(&mine, "pass").next()) {
        let mut pass = json!({"action": p.action});
        if step == Step::Auction {
            pass["consequence"] = auction_pass_consequence(g, p);
        }
        m.insert("pass".into(), pass);
    }
    match step {
        Step::Auction => auction_parts(g, seat, &mine, &mut m),
        Step::BuySellParSplitShares => stock_parts(g, seat, &mine, &mut m),
        Step::SplitCorporation => {
            split_parts(g, &mine, &mut m);
            exchange_parts(g, &mine, &mut m);
        }
        _ => operating_parts(g, bi, step, &ent, &mine, &mut m),
    }
    if let Some(o) = of(&mine, "bankrupt").next() {
        m.insert("bankrupt".into(), bankrupt_fact(g, seat, o));
    }
    Value::Object(m)
}

// --------------------------------------------------------------------------------------------------- the auction

/// The auction's seats around an offer by `auctioneer`: the next two seats bid, the third is the receiver (at 3
/// players the auctioneer).
fn auction_seats(game: &BaseGame, auctioneer: u32) -> (u32, u32, u32) {
    let ents = &game.r71().entities;
    let n = ents.len().max(1);
    let i = ents.iter().position(|&p| p == auctioneer).unwrap_or(0);
    (ents[(i + 1) % n], ents[(i + 2) % n], ents[(i + 3) % n])
}

fn company_card(g: &SiteGame, sym: &str) -> Value {
    let game = &g.game;
    let (value, revenue) = game.g1871_co_idx(sym).map_or((0, 0), |i| (game.companies[i].value, game.companies[i].revenue));
    json!({"sym": sym, "name": company_name(g, sym), "value": value, "revenue": revenue})
}

/// What a pass in the auction does (on a copy): with a bid, the item goes to the high bidder; without, the other
/// bidder decides, or both having passed the receiver must buy it at face (the richest player when the receiver
/// can't; the privates pay out until someone can).
fn auction_pass_consequence(g: &SiteGame, p: &Offer) -> Value {
    let game = &g.game;
    let a = &game.r71().auction;
    let Some(company) = a.auctioning.clone() else { return Value::Null };
    if let Some((w, price)) = a.highest(&company) {
        return json!({"kind": "wins", "winner": g.site_id(w), "winnerName": pname(g, w), "price": price,
                      "words": format!("{} wins {} for ${price}", pname(g, w), company_name(g, &company))});
    }
    match forced_buy(g, &p.m) {
        Some(f) if f["now"] == json!(true) => {
            let mut x = f.clone();
            x["kind"] = json!("forced");
            x
        }
        _ => json!({"kind": "next", "words": "The other bidder decides; if they pass too the receiver must buy it"}),
    }
}

/// The forced buy after both bidders pass (on a copy: this pass, then the other bidder's when still due): who buys
/// the item and at what price; `now` when this pass forces it.
fn forced_buy(g: &SiteGame, pass: &Move) -> Option<Value> {
    let game = &g.game;
    let company = game.r71().auction.auctioning.clone()?;
    let mut c = game.clone_for_search_without_log();
    let mut now = true;
    c.g1871_apply_move(pass).ok()?;
    for _ in 0..2 {
        if c.r71().auction.auctioning.as_deref() != Some(company.as_str()) {
            break;
        }
        now = false;
        let Some((bi, Step::Auction, Ent::Player(p))) = super::active(&c) else { break };
        let _ = bi;
        let mv = Move { action: Action::Pass { entity_id: p.to_string() }, price: None, shares: Vec::new(), pending: Default::default() };
        if c.g1871_apply_move(&mv).is_err() {
            break;
        }
    }
    let i = c.g1871_co_idx(&company)?;
    let buyer = c.companies[i].owner.player_id()?;
    let price = player_cash(game, buyer) - player_cash(&c, buyer);
    let receiver = game.r71().auction.receiver;
    let words = if Some(buyer) == receiver {
        format!("{} must buy {} at its face value, ${price}", pname(g, buyer), company_name(g, &company))
    } else {
        format!("The receiver can't pay: {} (the most cash) must buy {} for ${price}", pname(g, buyer), company_name(g, &company))
    };
    Some(json!({"who": g.site_id(buyer), "name": pname(g, buyer), "price": price, "receiver": receiver.map(|r| g.site_id(r)),
                "byReceiver": Some(buyer) == receiver, "now": now, "words": words}))
}

/// The pile-and-offer auction: the offer (your pile, the two bidders, the receiver) or the item up (the high bid,
/// the minimum and maximum bid, the first pass after a bid wins it, the forced buy).
fn auction_parts(g: &SiteGame, seat: u32, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let a = &game.r71().auction;
    match &a.auctioning {
        None => {
            let (p1, p2, rc) = auction_seats(game, seat);
            let pile: Vec<Value> = game
                .g71()
                .unsold
                .get(&seat)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|c| {
                    let mut x = company_card(g, &c);
                    x["action"] = of(mine, "offer").find(|o| sval(o.action.get("company")) == c).map_or(Value::Null, |o| o.action.clone());
                    x["minBid"] = json!(x["value"].as_i64().unwrap_or(0) + i64::from(crate::title::g1871_data::MIN_BID_INCREMENT));
                    x
                })
                .collect();
            let words = format!(
                "Offer one company from your pile: {} then {} may bid (at least $5 over its value); the first pass after a bid wins it; if both pass, {} must buy it at face value",
                pname(g, p1), pname(g, p2), if rc == seat { "you".to_string() } else { pname(g, rc) }
            );
            m.insert(
                "offer".into(),
                json!({"pile": pile, "bidders": [player_json(g, p1), player_json(g, p2)], "receiver": player_json(g, rc),
                       "receiverIsYou": rc == seat, "words": words}),
            );
        }
        Some(c) => {
            let high = a.highest(c);
            let bid = of(mine, "bid").next();
            let pass = of(mine, "pass").next();
            let forced = if high.is_none() { pass.and_then(|p| forced_buy(g, &p.m)) } else { None };
            let others: Vec<Value> = [a.player1, a.player2].iter().flatten().map(|&p| player_json(g, p)).collect();
            let step = if game.g1871_pdf("bid_multiple_of_5") { 5 } else { 1 };
            let words = match high {
                Some((w, price)) if w == seat => format!("You lead at ${price}; passing now gives it to you"),
                Some((w, price)) => format!("{} leads at ${price}: bid at least ${} or pass (a pass gives it to them)", pname(g, w), price + crate::title::g1871_data::MIN_BID_INCREMENT),
                None => "No bid yet: bid at least $5 over its value, or pass".to_string(),
            };
            m.insert(
                "auction".into(),
                json!({
                    "company": company_card(g, c),
                    "auctioneer": a.auctioneer.map(|p| player_json(g, p)),
                    "bidders": others,
                    "receiver": a.receiver.map(|p| player_json(g, p)),
                    "highBid": high.map(|(p, price)| json!({"player": g.site_id(p), "name": pname(g, p), "price": price})),
                    "minBid": game.g1871_min_bid(c),
                    "maxBid": player_cash(game, seat),
                    "step": step,
                    "multipleOf5": step == 5,
                    "bid": bid.map(|o| json!({"action": o.action, "range": o.range()})),
                    "passWins": high.is_some(),
                    "forcedBuy": forced,
                    "words": words,
                }),
            );
        }
    }
}

// --------------------------------------------------------------------------------------------- the stock round

/// A purchase's money on a copy: (the player paid, the Union Bank paid).
fn paid(g: &SiteGame, seat: u32, a: &BaseGame) -> (i32, i32) {
    (player_cash(&g.game, seat) - player_cash(a, seat), ub_cash(&g.game) - ub_cash(a))
}

fn for_ub(o: &Offer) -> bool {
    o.m.pending.purchase_for == Some(super::UB_ID)
}

fn stock_parts(g: &mut SiteGame, seat: u32, mine: &[Offer], m: &mut Map<String, Value>) {
    let pid = g.site_id(seat);
    let game = &g.game;
    let cash = player_cash(game, seat);
    // par: each company the player (or the Union Bank, with its owner's help) can start, at each par price whose
    // president's certificate (2 x the price) can be paid
    let mut pars: Vec<(String, Vec<Value>)> = Vec::new();
    for o in of(mine, "par") {
        let Action::Par { corporation_sym, share_price, .. } = &o.m.action else { continue };
        let ub = for_ub(o);
        let (you, bank) = after(g, o).map_or((0, 0), |a| paid(g, seat, &a));
        let mut x = json!({"price": share_price, "cost": share_price * 2, "cell": o.m.pending.share_price_id, "action": o.action,
                           "forUnionBank": ub});
        if ub {
            x["unionBankPays"] = json!(bank);
            x["youLend"] = json!(you);
            x["words"] = json!(format!("For the Union Bank: it pays ${bank} and you lend ${you}; the Union Bank holds the president's certificate and you act for it"));
        }
        match pars.iter_mut().find(|p| p.0 == *corporation_sym) {
            Some(p) => p.1.push(x),
            None => pars.push((corporation_sym.clone(), vec![x])),
        }
    }
    if !pars.is_empty() {
        let list: Vec<Value> = pars
            .into_iter()
            .map(|(c, prices)| {
                let home = g.game.g1871_home(&c);
                let peir = g.game.g1871_p_company_of(&c);
                json!({"corp": c, "name": corp_name(g, &c), "cash": cash, "floatPercent": g.game.g71().corps.get(&c).map(|x| x.float_percent),
                       "presPercent": 20, "sharePercent": 10, "home": home, "fromMarket": true, "peirCompany": peir,
                       "words": "The president's certificate is bought from the market at twice the par price; the company floats with 60% sold (out of the market), and the bank then pays it 10 x its price",
                       "prices": prices})
            })
            .collect();
        m.insert("par".into(), json!(list));
    }
    // buys: a market share or a treasury share of a started company, for the player or (its owner) the Union Bank
    let buys: Vec<Value> = of(mine, "buy_shares")
        .filter(|o| o.action.get("entity_type").and_then(Value::as_str) == Some("player"))
        .filter_map(|o| {
            let Action::BuyShares { corporation_sym, percent, .. } = &o.m.action else { return None };
            let id = o.m.shares.first()?;
            let i = g.game.g1871_share_by_id(id)?;
            let share = &g.game.g71().shares.all[i];
            let market = share.owner.is_market();
            let pres_cert = share.president;
            let a = after(g, o);
            let (you, bank) = a.as_ref().map_or((0, 0), |a| paid(g, seat, a));
            let ub = for_ub(o);
            let holder = if ub { ub_id() } else { EntityId::player(seat) };
            let pres_before = g.game.g71().corps.get(corporation_sym).map(|c| c.owner.clone());
            let pres_after = a.as_ref().and_then(|a| a.g71().corps.get(corporation_sym).map(|c| c.owner.clone()));
            let becomes = pres_after.as_ref() == Some(&holder) && pres_before.as_ref() != Some(&holder);
            let floats = a.as_ref().is_some_and(|a| a.g1871_floated_now(corporation_sym)) && !g.game.g1871_floated_now(corporation_sym);
            let mut x = json!({"corp": corporation_sym, "kind": if market { "market" } else { "Treasury" }, "percent": percent, "price": you + bank,
                               "floats": floats, "presidentsCert": pres_cert, "becomesPresident": becomes, "forUnionBank": ub, "action": o.action});
            if ub {
                x["unionBankPays"] = json!(bank);
                x["youLend"] = json!(you);
                x["words"] = json!(format!("For the Union Bank (its one purchase this round): it pays ${bank}{}", if you > 0 { format!(", you lend ${you}") } else { String::new() }));
            }
            if floats {
                x["floatWords"] = json!(format!("{corporation_sym} floats: the bank pays it 10 x its price"));
            }
            Some(x)
        })
        .collect();
    if !buys.is_empty() {
        m.insert("buy".into(), json!(buys));
    }
    let sells = sell_list(g, mine, false);
    if !sells.is_empty() {
        m.insert("sell".into(), json!(sells));
    }
    exchange_parts(g, mine, m);
    // the split's start
    let splits: Vec<Value> = of(mine, "split")
        .map(|o| {
            let c = sval(o.action.get("corporation"));
            let game = &g.game;
            let owner = game.g71().corps.get(&c).map(|x| x.owner.clone()).unwrap_or_else(EntityId::none);
            let pct = game.g71().shares.percent_of(&owner, &c);
            let tokens = game.corp_idx.get(c.as_str()).map_or(0, |&ci| game.corporations[ci].tokens.iter().filter(|t| t.used).count());
            json!({"corp": c, "name": corp_name(g, &c), "presidentPercent": pct, "tokensPlaced": tokens, "byUnionBank": owner == ub_id(),
                   "branches": game.g1871_available_splits(), "action": o.action,
                   "words": format!("Split {c} into a new branch: pick the branch, swap at least one of {c}'s tokens off its home for the branch's, set the branch's par (every holder swaps half of their plain {c} shares for branch shares, the president two for the branch's president's certificate), then give it trains, money and the Hunslet. Ends your turn")})
        })
        .collect();
    if !splits.is_empty() {
        m.insert("split".into(), json!({"start": splits, "state": null}));
    }
    // the Union Bank: its owner's once-per-round purchase, the pooled cash
    if super::ub_owner(&g.game) == Some(seat) {
        m.insert("unionBank".into(), ub_fact(g, mine));
    }
    m.insert("tranches".into(), tranches_fact(&g.game));
    // the turn so far (Ruby's round.current_actions)
    let mut bought = Vec::new();
    let mut sold = Vec::new();
    for a in &g.turn_actions {
        if a.get("entity").and_then(Value::as_i64) != Some(i64::from(pid)) {
            continue;
        }
        let corp = || a.get("corporation").and_then(Value::as_str).map(str::to_string).or_else(|| {
            a.get("shares").and_then(Value::as_array).and_then(|v| v.first()).and_then(Value::as_str).and_then(|x| x.rsplit_once('_').map(|y| y.0.to_string()))
        });
        match atype(a) {
            "buy_shares" => bought.push(json!({"corp": corp(), "what": "share", "forUnionBank": a.get("purchase_for").and_then(Value::as_i64) == Some(-1)})),
            "par" => bought.push(json!({"corp": corp(), "what": "par", "forUnionBank": a.get("purchase_for").and_then(Value::as_i64) == Some(-1)})),
            "sell_shares" => sold.push(json!({"corp": corp(), "pct": a.get("percent")})),
            _ => {}
        }
    }
    let game = &g.game;
    let me = EntityId::player(seat);
    let must_sell = super::ruby_actions(game) == ["sell_shares"];
    let mut sell_left = Map::new();
    for c in &game.g71().corporations {
        if game.g71().shares.percent_of(&me, c) > 0 {
            sell_left.insert(c.clone(), json!(sell_left_of(game, c)));
        }
    }
    m.insert(
        "turn".into(),
        json!({"bought": bought, "sold": sold, "mustSell": if must_sell { json!({"kind": "certs"}) } else { Value::Null },
               "certs": game.g1871_num_certs(&me), "certLimit": game.g1871_cert_limit(), "didBuy": game.g1871_bought(),
               "multiOnlyMarket": false, "sellBeforeBuy": true, "sellLimit": crate::title::g1871_data::TURN_SELL_LIMIT,
               "sellLeft": sell_left,
               "sellWords": "At most 30% of a company may be sold in a turn, in blocks; each sale moves its price down one row"}),
    );
}

/// The percent of a company still sellable this turn (Ruby `TURN_SELL_LIMIT` less what was sold of it this turn).
fn sell_left_of(game: &BaseGame, corp: &str) -> i32 {
    let sold: i32 = game
        .r71()
        .stock
        .current_actions
        .iter()
        .map(|a| match a {
            crate::g1871::stock::TurnAct::Sell { corp: c, percent } if c == corp => *percent,
            _ => 0,
        })
        .sum();
    (crate::title::g1871_data::TURN_SELL_LIMIT - sold).max(0)
}

/// The Union Bank's fact for its owner: its cash, its shares, the once-per-round purchase (bought already?), the
/// pooled money, the moves for it now.
fn ub_fact(g: &SiteGame, mine: &[Offer]) -> Value {
    let game = &g.game;
    let st = game.g71();
    let mut shares = Map::new();
    for c in &st.corporations {
        let pct = st.shares.percent_of(&ub_id(), c);
        if pct > 0 {
            shares.insert(c.clone(), json!(pct));
        }
    }
    let moves: Vec<Value> = mine.iter().filter(|o| for_ub(o)).map(|o| o.action.clone()).collect();
    let owner = super::ub_owner(game);
    json!({"cash": st.ub_cash, "owner": owner.map(|p| player_json(g, p)), "shares": shares, "boughtThisRound": st.round.bank_bought,
           "value": game.g1871_ub_value(), "moves": moves,
           "words": "Once per stock round you may buy one share or start one company for the Union Bank: it pays first and you lend the rest; you act for any company it presides"})
}

/// The tranches: which companies started in which tranche, the slots left, whether a company may be started now.
pub fn tranches_fact(game: &BaseGame) -> Value {
    let st = game.g71();
    json!({"rows": st.tranches, "current": st.current_tranch_index, "available": game.g1871_tranch_available(),
           "words": "A company (or branch) may start only in an open slot of the current tranche, and only once every company of the tranche before has operated or sold out"})
}

/// The exchanges (MC, VR, SB: a reserved Shortline share; IB: a market share): each certificate the company may be
/// exchanged for, the company closing.
fn exchange_parts(g: &SiteGame, mine: &[Offer], m: &mut Map<String, Value>) {
    let list: Vec<Value> = of(mine, "buy_shares")
        .filter(|o| o.action.get("entity_type").and_then(Value::as_str) == Some("company"))
        .filter_map(|o| {
            let co = sval(o.action.get("entity"));
            let id = o.m.shares.first()?;
            let i = g.game.g1871_share_by_id(id)?;
            let s = &g.game.g71().shares.all[i];
            let from = if s.owner.is_market() { "market" } else { "reserved" };
            Some(json!({"company": co, "name": company_name(g, &co), "corp": s.corp, "share": id, "percent": s.percent, "from": from,
                        "action": o.action,
                        "words": format!("Exchange {} for a {}% {} share ({}); the company closes. Exchanges ignore the share limits and count as acting for the pass order",
                                         company_name(g, &co), s.percent, s.corp, if from == "market" { "from the market" } else { "one of the Shortline's reserved exchange shares" })}))
        })
        .collect();
    if !list.is_empty() {
        m.insert("exchanges".into(), json!(list));
    }
}

/// The sales offered (a player's or the Union Bank's) with their previews: the price received, the price move (one
/// row down a sale), what is left, the presidency; in the stock round the turn's sell left.
fn sell_list(g: &SiteGame, mine: &[Offer], emergency: bool) -> Vec<Value> {
    let game = &g.game;
    of(mine, "sell_shares")
        .filter(|o| o.action.get("entity_type").and_then(Value::as_str) == Some("player"))
        .filter_map(|o| {
            let Action::SellShares { corporation_sym, percent, entity_id, .. } = &o.m.action else { return None };
            let is_ub = entity_id == "-1";
            let holder = if is_ub { ub_id() } else { EntityId::player(entity_id.parse().ok()?) };
            let a = after(g, o)?;
            let price = if is_ub { ub_cash(&a) - ub_cash(game) } else { player_cash(&a, holder.player_id()?) - player_cash(game, holder.player_id()?) };
            let pres_before = game.g71().corps.get(corporation_sym).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
            let pres_after = a.g71().corps.get(corporation_sym).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
            let pres = if pres_before != holder {
                json!({"kind": "none"})
            } else if pres_after == pres_before {
                json!({"kind": "keep"})
            } else if pres_after == ub_id() {
                json!({"kind": "pass", "to": {"id": super::UB_ID, "name": "Union Bank", "pct": a.g71().shares.percent_of(&ub_id(), corporation_sym)}})
            } else {
                let to = pres_after.player_id().unwrap_or(0);
                json!({"kind": "pass", "to": {"id": g.site_id(to), "name": pname(g, to), "pct": a.g71().shares.percent_of(&EntityId::player(to), corporation_sym)}})
            };
            let cell = |x: &BaseGame| x.g71().corps.get(corporation_sym).and_then(|c| c.price).map(|at| json!([at.0, at.1]));
            let sale = json!({"priceFrom": game.g1871_price(corporation_sym), "priceTo": a.g1871_price(corporation_sym),
                              "left": a.g71().shares.percent_of(&holder, corporation_sym), "cellFrom": cell(game), "cellTo": cell(&a), "pres": pres});
            let mut x = json!({"corp": corporation_sym, "percent": percent, "price": price, "sale": sale, "action": o.action, "unionBank": is_ub});
            if !emergency {
                x["sellLeftAfter"] = json!(sell_left_of(game, corporation_sym) - *percent as i32);
            }
            Some(x)
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------- the split

/// The split under way (SplitCorporation): its state, the options of the state (each with its action), the money's
/// range, and at the par state the share exchange each par makes (on a copy).
fn split_parts(g: &SiteGame, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let r = game.r71();
    let parent = r.split_corporation.clone().unwrap_or_default();
    let branch = r.split_branch.clone();
    let state = match r.split {
        SPLIT_PICK_BRANCH => "branch",
        SPLIT_PICK_TOKENS => "tokens",
        SPLIT_PICK_PAR => "par",
        SPLIT_PICK_TRAINS => "trains",
        SPLIT_PICK_MONEY => "money",
        SPLIT_PICK_HUNSLET => "hunslet",
        _ => "none",
    };
    let pi = game.corp_idx.get(parent.as_str()).copied();
    let mut options = Vec::new();
    let mut amount = Value::Null;
    for o in of(mine, "choose") {
        let choice = sval(o.action.get("choice"));
        if o.m.price.is_some() {
            amount = json!({"min": o.m.price.map(|r| r.lo), "max": o.m.price.map(|r| r.hi), "action": o.action, "range": o.range(),
                            "words": format!("Give the branch any amount of {parent}'s ${}", pi.map_or(0, |ci| game.corporations[ci].cash))});
            continue;
        }
        let label = match r.split {
            SPLIT_PICK_BRANCH => corp_name(g, &choice),
            SPLIT_PICK_TOKENS if choice == "done" => "Done swapping tokens".into(),
            SPLIT_PICK_TOKENS => {
                let hex = pi.and_then(|ci| choice.parse::<usize>().ok().and_then(|k| game.corporations[ci].tokens.get(k))).map(|t| t.city_hex_id.clone()).unwrap_or_default();
                format!("{parent}'s token in {hex}")
            }
            SPLIT_PICK_PAR => format!("${}", choice.split(',').next().unwrap_or("")),
            SPLIT_PICK_TRAINS if choice == "done" => "Done giving trains".into(),
            SPLIT_PICK_TRAINS => format!("Give train {}", super::act::train_info(g, &choice).0),
            SPLIT_PICK_HUNSLET if choice == "yes" => "Give the branch the Hunslet".into(),
            SPLIT_PICK_HUNSLET => "Keep the Hunslet".into(),
            _ => choice.clone(),
        };
        let mut x = json!({"choice": choice, "label": label, "action": o.action});
        if r.split == SPLIT_PICK_TOKENS && choice != "done" {
            x["hex"] = json!(pi.and_then(|ci| choice.parse::<usize>().ok().and_then(|k| game.corporations[ci].tokens.get(k))).map(|t| t.city_hex_id.clone()));
        }
        if r.split == SPLIT_PICK_PAR {
            x["exchange"] = split_exchange_preview(g, &parent, branch.as_deref().unwrap_or(""), &o.m);
        }
        options.push(x);
    }
    let words = match r.split {
        SPLIT_PICK_BRANCH => "Pick the new branch".to_string(),
        SPLIT_PICK_TOKENS => format!("Swap {parent}'s tokens off its home for the branch's (at least one), then done"),
        SPLIT_PICK_PAR => "Set the branch's par: the shares are exchanged at once".to_string(),
        SPLIT_PICK_TRAINS => format!("Give {parent}'s trains to the branch one by one, then done"),
        SPLIT_PICK_MONEY => format!("Give the branch some of {parent}'s cash"),
        SPLIT_PICK_HUNSLET => format!("Give the Hunslet ({parent}'s) to the branch, or keep it"),
        _ => String::new(),
    };
    let fact = json!({"state": state, "corp": parent, "name": corp_name(g, &parent), "branch": branch, "branchName": branch.as_deref().map(|b| corp_name(g, b)),
                      "description": super::view::step_label(g), "options": options, "amount": amount, "words": words,
                      "parentCash": pi.map(|ci| game.corporations[ci].cash),
                      "parentTrains": pi.map(|ci| game.corporations[ci].trains.iter().map(|t| json!({"id": t.id, "name": t.name})).collect::<Vec<_>>())});
    m.insert("split".into(), json!({"start": [], "state": fact}));
}

/// The share exchange a par of the split makes (on a copy): each holder's percent of the parent before and after and
/// of the branch after (the president's two plain shares for the branch's president's certificate; every holder,
/// the Union Bank and the market half of their plain shares for branch shares), the parent's treasury after, the
/// branch's cash (its par times the branch shares left in the market).
fn split_exchange_preview(g: &SiteGame, parent: &str, branch: &str, mv: &Move) -> Value {
    let game = &g.game;
    let Some(a) = after_move(game, mv) else { return Value::Null };
    let mut holders: Vec<EntityId> = game.players.iter().map(|p| EntityId::player(p.id)).collect();
    holders.push(ub_id());
    holders.push(EntityId::market());
    let mut rows = Vec::new();
    for h in holders {
        let (before, after_p) = (game.g71().shares.percent_of(&h, parent), a.g71().shares.percent_of(&h, parent));
        let branch_after = a.g71().shares.percent_of(&h, branch);
        if before == after_p && branch_after == game.g71().shares.percent_of(&h, branch) {
            continue;
        }
        let name = if h == ub_id() {
            "Union Bank".to_string()
        } else if h.is_market() {
            "The market".to_string()
        } else {
            h.player_id().map(|p| pname(g, p)).unwrap_or_default()
        };
        let id = if h == ub_id() { json!(super::UB_ID) } else if h.is_market() { json!("market") } else { json!(h.player_id().map(|p| g.site_id(p))) };
        let words = if h.is_market() {
            format!("The market gives {}% of {parent}; {}% of {branch} stays in the market", before - after_p, branch_after)
        } else {
            format!("{name} gives {}% of {parent} for {}% of {branch}", before - after_p, branch_after)
        };
        rows.push(json!({"holder": id, "name": name, "parentBefore": before, "parentAfter": after_p, "branchAfter": branch_after, "words": words}));
    }
    let treasury = a.g71().shares.percent_of(&EntityId::corporation(parent), parent);
    json!({"holders": rows, "parentTreasury": treasury, "parentCapitalization": "incremental", "branchCash": corp_cash(&a, branch),
           "branchPresident": super::corp_president(&a, branch)})
}

// ------------------------------------------------------------------------------------------ the operating round

pub fn train_words(name: &str) -> String {
    if let Some(n) = name.strip_suffix('H') {
        format!("runs {n} hex edges; every city and town it visits pays")
    } else if let Some(n) = name.strip_suffix('+') {
        format!("visits {n} cities or offboards; towns are free and pay")
    } else if name == "7" {
        "visits 7 stops".into()
    } else if name == "D" {
        "visits any number of stops".into()
    } else {
        String::new()
    }
}

fn operating_parts(g: &mut SiteGame, bi: usize, step: Step, ent: &Ent, mine: &[Offer], m: &mut Map<String, Value>) {
    let corp = match ent {
        Ent::Corp(c) => c.clone(),
        _ => g.game.g1871_or_entity().unwrap_or_default(),
    };
    let _ = bi;
    // track: the lays (one, plus a second yellow for $20; terrain beyond it), the '9' (Schreiber and Burpee's),
    // N18 (the Vernon River Bridge's consent)
    let lays: Vec<&Offer> = of(mine, "lay_tile").collect();
    if !lays.is_empty() {
        let mut hexes: Vec<String> = Vec::new();
        for o in &lays {
            let hex = sval(o.action.get("hex"));
            if !hexes.contains(&hex) {
                hexes.push(hex);
            }
        }
        if let Some(c) = consent_fact(g, &corp, &hexes) {
            m.insert("consent".into(), c);
        }
        if lays.iter().any(|o| sval(o.action.get("tile")).rsplit_once('-').map(|x| x.0) == Some("9")) {
            m.insert("sbc".into(), json!({"tile": "9", "company": "SBC", "name": company_name(g, "SBC"),
                                          "words": "Schreiber and Burpee Construction: its owner's companies alone may lay the single '9' tile"}));
        }
        m.insert("tileHexes".into(), json!(hexes));
        let tl = g.game.g1871_get_tile_lay();
        m.insert("layCost".into(), json!({"lay": tl.as_ref().map(|t| t.cost), "words": "One lay or upgrade, then a second yellow lay for $20; mountains and water cost extra"}));
    }
    // lays the rules allow but the treasury can't pay for (as the 1822 family's and 1846's)
    let dear_list = dear_lays_besides(g, mine);
    if !dear_list.is_empty() {
        let ringed: Vec<String> = m.get("tileHexes").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
        let mut dear: Vec<(String, i64, Value)> = Vec::new();
        for d in dear_list {
            let hex = sval(d.get("hex"));
            if ringed.contains(&hex) {
                continue;
            }
            let cost = d.get("cost").and_then(Value::as_i64).unwrap_or(0);
            match dear.iter_mut().find(|x| x.0 == hex) {
                Some(x) if x.1 <= cost => {}
                Some(x) => *x = (hex, cost, d),
                None => dear.push((hex, cost, d)),
            }
        }
        if !dear.is_empty() {
            let list: Vec<Value> = dear.into_iter().map(|(hex, cost, d)| json!({"hex": hex, "cost": cost, "terrain": [], "why": d["why"], "cash": d["cash"]})).collect();
            m.insert("tileDear".into(), json!(list));
            m.entry("tileHexes").or_insert_with(|| json!([]));
        }
    }
    // stations
    let toks: Vec<Value> = of(mine, "place_token")
        .filter_map(|o| {
            let Action::PlaceToken { hex_id, city_index, .. } = &o.m.action else { return None };
            let hex = g.game.g1871_resolve_hex(hex_id).unwrap_or(hex_id.clone());
            let cities = g.game.hex_ref(&hex).map_or(1, |h| h.tile.cities.len());
            let price = after(g, o).map_or(0, |a| corp_cash(&g.game, &corp) - corp_cash(&a, &corp));
            Some(json!({"hex": hex, "city": city_index, "cities": cities, "price": price, "home": false, "reserved": false, "action": o.action}))
        })
        .collect();
    if !toks.is_empty() {
        m.insert("tokens".into(), json!(toks));
    }
    // the Hunslet's sale into the corporation ($1 .. $200, the president's own)
    let buys: Vec<Value> = of(mine, "buy_company")
        .filter_map(|o| {
            let Action::BuyCompany { company_sym, .. } = &o.m.action else { return None };
            let value = g.game.g1871_company_value(company_sym);
            let r = o.m.price?;
            Some(json!({"sym": company_sym, "name": company_name(g, company_sym), "value": value, "min": r.lo, "max": r.hi, "minor": false,
                        "transfer": null, "action": o.action, "range": o.range(),
                        "words": format!("Sell {} from your hand into {corp} for $1 to ${}; {corp} may then close it to buy the next depot train at its price", company_name(g, company_sym), r.hi)}))
        })
        .collect();
    if !buys.is_empty() {
        m.insert(
            "buyCompany".into(),
            json!({"corp": corp, "cash": corp_cash(&g.game, &corp), "offers": buys, "blocking": step == Step::BuyCompanyBlocks,
                   "window": "The Hunslet may be bought into a company from the 4H to the 3+, for $1 to $200"}),
        );
    }
    // the Hunslet's train: at any time in the turn
    if let Some(o) = of(mine, "purchase_train").next() {
        let t = g.game.g1871_depot_trains().into_iter().next();
        m.insert(
            "hunslet".into(),
            json!({"company": "HSE", "name": company_name(g, "HSE"), "corp": corp, "train": t.as_ref().map(|t| json!({"id": t.id, "name": t.name, "price": t.price})),
                   "action": o.action,
                   "words": format!("Close the Hunslet: {corp} buys the next depot train{} at its price, now", t.as_ref().map(|t| format!(" ({}, ${})", t.name, t.price)).unwrap_or_default())}),
        );
    }
    match step {
        Step::Route => {
            if of(mine, "run_routes").next().is_some() {
                let trains: Vec<Value> = g
                    .game
                    .g1871_route_trains(&corp)
                    .iter()
                    .map(|t| json!({"id": t.id, "name": t.name, "words": train_words(&t.name)}))
                    .collect();
                m.insert("routes".into(), json!({"pending": true, "routerOnly": true, "trains": trains,
                                                 "words": "H trains count hex edges and every stop pays; + trains count only cities and offboards (towns are free)"}));
            }
        }
        Step::Dividend => {
            let divs: Vec<Value> = of(mine, "dividend").map(|o| json!({"kind": sval(o.action.get("kind")), "action": o.action, "preview": dividend_preview(g, &corp, o)})).collect();
            if !divs.is_empty() {
                m.insert("dividend".into(), json!(divs));
            }
        }
        Step::BuyTrain => {
            let (trains, buy) = train_parts(g, &corp, mine);
            m.insert("trains".into(), trains);
            m.insert("trainBuy".into(), buy);
            let issue: Vec<Value> = of(mine, "sell_shares")
                .filter(|o| sval(o.action.get("entity")) == corp)
                .map(|o| {
                    let a = after(g, o);
                    let moved = a.as_ref().map_or(0, |a| corp_cash(a, &corp) - corp_cash(&g.game, &corp));
                    let pct = match &o.m.action {
                        Action::SellShares { percent, .. } => *percent as i32,
                        _ => 0,
                    };
                    json!({"corp": corp, "shares": o.m.shares.len(), "percent": pct, "receives": moved,
                           "priceFrom": g.game.g1871_price(&corp), "priceTo": a.as_ref().and_then(|a| a.g1871_price(&corp)), "action": o.action,
                           "words": "An emergency issue: the company sells its treasury shares into the market (past the 30% limit) before the president pays"})
                })
                .collect();
            if !issue.is_empty() {
                m.insert("issue".into(), json!(issue));
            }
            let mut sells = sell_list(g, mine, true);
            if !sells.is_empty() {
                let owed = (g.game.g1871_min_depot_price() - corp_cash(&g.game, &corp)).max(0);
                if g.game.g1871_must_buy_train(&corp) {
                    // a forced train buy: the president's (and the Union Bank's) sales fund it
                    m.insert("sell".into(), json!(sells));
                    m.insert("mustSell".into(), json!({"kind": "train", "owed": owed, "corp": corp, "forced": true, "sell": m.get("sell").cloned().unwrap_or(json!([]))}));
                } else {
                    // Ruby's BuyTrain offers the sales whenever the company can't pay the cheapest train
                    // (EBUY_CAN_SELL_SHARES), also where it needn't buy one; then the president may not add money
                    // (`president_may_contribute?` is `must_buy_train?`), so no train becomes buyable by them
                    let free = free_sale_fact(g, &corp, mine, &mut sells, owed);
                    m.insert("sell".into(), json!(sells));
                    m.insert("freeSell".into(), free);
                }
            }
        }
        _ => {}
    }
    let discards: Vec<Value> = of(mine, "discard_train")
        .map(|o| json!({"corp": o.action.get("entity"), "train": o.action.get("train"), "name": super::act::train_info(g, &sval(o.action.get("train"))).0,
                        "own": sval(o.action.get("entity")) == corp, "action": o.action}))
        .collect();
    if !discards.is_empty() {
        m.insert("discard".into(), json!(discards));
    }
}

/// The Vernon River Bridge on N18: a lay there while VR is open and another player owns it needs its owner's consent
/// (the site's honour-system confirmation, logged as upstream's site does: "• confirmed receiving consent from X",
/// posted by the laying company's president -- the Union Bank's -1 for a company it presides -- before the lay).
/// Under `pdf_vr_owner_only` the engine offers no such lay (only VR's owner lays there) and this fact is not given.
pub fn consent_fact(g: &SiteGame, corp: &str, hexes: &[String]) -> Option<Value> {
    let game = &g.game;
    let blocked: Vec<&String> = hexes.iter().filter(|h| game.g71().blockers.get(h.as_str()).is_some()).collect();
    let mut out = Vec::new();
    for hex in blocked {
        for co in game.g71().blockers.get(hex.as_str()).into_iter().flatten() {
            let Some(i) = game.g1871_co_idx(co) else { continue };
            if game.companies[i].closed {
                continue;
            }
            let Some(owner) = game.companies[i].owner.player_id() else { continue };
            if Some(owner) == game.g1871_corp_player(corp) {
                continue;
            }
            let name = pname(g, owner);
            let entity = super::corp_president(game, corp).unwrap_or(-1);
            let log = json!({"type": "log", "entity": entity, "entity_type": "player", "message": format!("• confirmed receiving consent from {name}")});
            out.push(json!({"hex": hex, "company": co, "companyName": company_name(g, co), "from": {"id": g.site_id(owner), "name": name},
                            "log": log,
                            "words": format!("Track on {hex} needs the permission of {name}, owner of the {}: confirm you have it (logged) before laying", company_name(g, co))}));
        }
    }
    (!out.is_empty()).then(|| json!(out))
}

/// What a dividend does, on a copy: revenue, per share, to the treasury, each holder's (the Union Bank's too), the
/// price move, the 400 cell's $40 bonus.
fn dividend_preview(g: &SiteGame, corp: &str, o: &Offer) -> Value {
    let game = &g.game;
    let Some(a) = after(g, o) else { return Value::Null };
    let revenue = game.g1871_total_revenue();
    let players: Vec<Value> = game
        .players
        .iter()
        .filter_map(|p| {
            let after_cash = a.players.iter().find(|x| x.id == p.id).map_or(p.cash, |x| x.cash);
            (after_cash != p.cash).then(|| json!({"id": g.site_id(p.id), "amount": after_cash - p.cash}))
        })
        .collect();
    let ub = ub_cash(&a) - ub_cash(game);
    let at = game.g71().corps.get(corp).and_then(|c| c.price);
    let bonus = at.and_then(|at| game.g71().market.cell(at)).is_some_and(|c| c.types.contains(&crate::g1871::market::CellType::PaysBonus))
        && sval(o.action.get("kind")) == "payout";
    let kind = sval(o.action.get("kind"));
    json!({"kind": kind, "revenue": revenue, "toTreasury": corp_cash(&a, corp) - corp_cash(game, corp), "players": players, "unionBank": ub,
           "priceFrom": game.g1871_price(corp), "priceTo": a.g1871_price(corp),
           "bonus": if bonus { json!({"perShare": 40, "words": format!("{corp} is at $400: a payout pays $40 more per share")}) } else { Value::Null },
           "words": match kind.as_str() {
               "half" => "Half pay: half to the shareholders (rounded per share), half to the PEIR; the price stays".to_string(),
               "payout" => "Pay out: each share's part to its holder (shares in the market and the treasury pay the company); the price moves right".to_string(),
               _ => "Withhold: all to the company; the price moves left".to_string(),
           }})
}

/// The depot's train and the train purchase's facts: the depot's next train, the same player's corporations' trains
/// (an open price), the buying power, whether it must buy, the PEIR's one train an operating round.
fn train_parts(g: &mut SiteGame, corp: &str, mine: &[Offer]) -> (Value, Value) {
    let game = &g.game;
    let Some(&ci) = game.corp_idx.get(corp) else { return (json!([]), Value::Null) };
    let cash = game.corporations[ci].cash;
    let pres = super::corp_player(game, corp);
    let pres_cash = pres.map_or(0, |p| player_cash(game, p));
    let must = game.g1871_must_buy_train(corp);
    let mut trains = Vec::new();
    let mut others = Vec::new();
    for o in of(mine, "buy_train") {
        let Action::BuyTrain { train_name, price, variant, from, .. } = &o.m.action else { continue };
        let (name, owner) = super::act::train_info(g, train_name);
        if from == "depot" || owner == "depot" {
            trains.push(json!({"train": train_name, "name": name, "variant": variant, "base": name, "price": price, "discarded": false,
                               "short": (price - cash).max(0), "mayContribute": must && *price > cash, "presCash": pres_cash,
                               "words": train_words(&name), "action": o.action}));
        } else {
            let owner_p = super::corp_player(game, &owner);
            let (min, max) = o.m.price.map_or((*price, *price), |r| (r.lo, r.hi));
            // the train's face value (the depot's price for its type)
            let face = game.g1871_find_owned_train(train_name).map(|(_, t)| t.price);
            others.push(json!({"train": train_name, "name": name, "variant": variant, "count": 1, "from": owner, "owner": owner_p.map(|p| g.site_id(p)),
                               "ownerName": owner_p.map(|p| pname(g, p)), "min": min, "max": max, "faceValue": face, "action": o.action, "range": o.range()}));
        }
    }
    let can_issue = of(mine, "sell_shares").any(|o| sval(o.action.get("entity")) == corp);
    let ub = super::ub_presides(game, corp);
    let peir_bought = corp == crate::g1871::PEIR && game.or71().bought_trains.iter().any(|c| c == crate::g1871::PEIR);
    let any_train = !trains.is_empty() || !others.is_empty();
    let buy = json!({"corp": corp, "cash": cash, "mustBuy": must, "presidentMayContribute": must && !can_issue,
                     "president": pres.map(|p| player_json(g, p)), "unionBankPresides": ub,
                     "unionBankCash": if ub { json!(ub_cash(game)) } else { Value::Null },
                     "others": others, "exchanges": [], "sell": [], "canIssue": can_issue,
                     "peir": (corp == crate::g1871::PEIR).then(|| json!({"oneDepotTrainPerOR": true, "boughtThisOR": peir_bought, "neverMustBuy": true})),
                     "presidentSold": game.or71().last_share_sold_price.is_some(),
                     "othersWords": "Only trains of your own companies are offered here; once the president has sold shares no train from another company may be bought",
                     "words": if must {
                         if ub { format!("{corp} must buy a train: its cash first, then the Union Bank's and your money (pooled)") }
                         else { format!("{corp} must buy a train: its treasury shares are sold first, then the president pays") }
                     } else if any_train {
                         format!("{corp} needn't buy a train ({}): it may buy one with its own cash, or pass", needless_why(game, corp))
                     } else { String::new() }});
    (json!(trains), buy)
}

/// Why a company at its BuyTrain step needn't buy a train (Ruby `must_buy_train?` false): the PEIR never must; a
/// company with a train; one without a route a train could run (MUST_BUY_TRAIN `:route`).
fn needless_why(game: &BaseGame, corp: &str) -> &'static str {
    if corp == crate::g1871::PEIR {
        "the PEIR never has to"
    } else if game.corp_idx.get(corp).is_some_and(|&ci| !game.corporations[ci].trains.is_empty()) {
        "it has a train"
    } else if game.g1871_depot_trains().is_empty() {
        "the depot has no train"
    } else {
        "it has no route a train could run"
    }
}

/// The sales Ruby's BuyTrain offers where the company needn't buy a train but can't pay the cheapest one
/// (EBUY_CAN_SELL_SHARES with no must-buy check): the president's own shares, the Union Bank's for its owner where it
/// presides. They fund nothing: the president may add money only to a train the company must buy
/// (`president_may_contribute?` = `must_buy_train?`), so after any such sale the company still can't buy the cheapest
/// train (Ruby's `buy_train` refuses it: "X has N and cannot spend P"). Each sale's consequences, on a copy: the money
/// is the seller's, the price moves, and where the company could buy a train from its president's other companies,
/// that is gone after the sale (G1871's `buyable_trains`: none from another company once the president has sold while
/// the company can't pay the cheapest). Marks each sale `fundsTrain: false` with its `words`.
fn free_sale_fact(g: &SiteGame, corp: &str, mine: &[Offer], sells: &mut [Value], owed: i32) -> Value {
    let game = &g.game;
    let cheapest = game.g1871_min_depot_train();
    let cash = corp_cash(game, corp);
    let others_now = game.g1871_buyable_trains(corp).iter().any(|(o, _)| o.is_some());
    let mut blocks_any = false;
    for x in sells.iter_mut() {
        let Some(o) = of(mine, "sell_shares").find(|o| o.action == x["action"]) else { continue };
        let a = after(g, o);
        let blocks = others_now && a.as_ref().is_some_and(|a| !a.g1871_buyable_trains(corp).iter().any(|(o, _)| o.is_some()));
        blocks_any |= blocks;
        let to = if x["unionBank"] == json!(true) { "the Union Bank's" } else { "yours" };
        let mut w = format!("This sale doesn't fund a train: the ${} is {to}, and {corp} still can't buy one", x["price"].as_i64().unwrap_or(0));
        if blocks {
            w.push_str(&format!("; after it {corp} may no longer buy a train from your other companies this turn"));
        }
        x["fundsTrain"] = json!(false);
        x["blocksOtherTrains"] = json!(blocks);
        x["words"] = json!(w);
    }
    let ub = super::ub_presides(game, corp);
    let seller = if ub { "you (your shares) or the Union Bank (its shares, posted by you)" } else { "you, its president," };
    let train = cheapest.as_ref().map(|t| format!("the cheapest train ({}, ${})", t.name, t.price)).unwrap_or_else(|| "the cheapest train".into());
    let words = format!(
        "{corp} needn't buy a train ({}), and it can't pay {train} with its ${cash}. 18xx.games' code lets {seller} sell shares here all the same, but the money stays with the seller: only a company that must buy a train may take its president's money, so no sale lets {corp} buy one. Each sale moves that company's share price down{}",
        needless_why(game, corp),
        if blocks_any { format!(", and once you have sold {corp} may no longer buy a train from your other companies this turn") } else { String::new() }
    );
    json!({"corp": corp, "cash": cash, "owed": owed, "cheapest": cheapest.map(|t| json!({"name": t.name, "price": t.price})),
           "reason": needless_why(game, corp), "fundsTrain": false, "blocksOtherTrains": blocks_any, "unionBankPresides": ub,
           "words": words})
}

/// Bankruptcy (offered while BuyTrain blocks and the money can't reach the cheapest train): what it does, on a copy --
/// the player's shares sold, the game ends at once.
fn bankrupt_fact(g: &SiteGame, seat: u32, o: &Offer) -> Value {
    let game = &g.game;
    let a = after(g, o);
    let ends = a.as_ref().is_some_and(|a| a.finished);
    let mut words = vec![format!("{} goes bankrupt: their shares are sold", pname(g, seat))];
    if ends {
        words.push("the game ends at once (a bankruptcy ends 1871)".into());
    }
    json!({"action": o.action, "player": pname(g, seat), "cash": player_cash(game, seat), "endsGame": ends, "words": words.join("; ")})
}

/// The tile lays on a hex for the operating corporation: each tile (Ruby's instance) in each rotation, with its cost
/// and action (and the Vernon River Bridge's consent on N18).
pub fn tile_options(g: &mut SiteGame, hex: &str, _via: Option<&str>) -> Result<Value, String> {
    let (mine, _) = offers(g);
    let corp = g.game.g1871_or_entity().unwrap_or_default();
    let consent = consent_fact(g, &corp, &[hex.to_string()]).and_then(|v| v.as_array().and_then(|a| a.first().cloned()));
    let mut out = Vec::new();
    for o in of(&mine, "lay_tile") {
        if sval(o.action.get("hex")) != hex {
            continue;
        }
        let id = sval(o.action.get("tile"));
        let name = id.rsplit_once('-').map_or(id.clone(), |x| x.0.to_string());
        let payer = sval(o.action.get("entity"));
        let cost = after(g, o).map_or(0, |a| corp_cash(&g.game, &payer) - corp_cash(&a, &payer));
        let mut x = json!({"tile": id, "name": name, "color": tile_color(g, &name), "rotation": o.action.get("rotation"), "cost": cost,
                           "terrain": [], "action": o.action});
        if let Some(c) = &consent {
            x["consent"] = c.clone();
        }
        out.push(x);
    }
    Ok(json!(out))
}

/// A tile's colour by its name ("yellow", "green", ...), as the shared `tile_options` gives it.
fn tile_color(g: &SiteGame, name: &str) -> String {
    g.game.tile_catalog.get(name).map(|t| format!("{:?}", t.color).to_lowercase()).unwrap_or_default()
}

/// The operator that may lay track now in Ruby's terms (`lay_tile` among Track's actions for it).
fn dear_operator(g: &SiteGame) -> Option<String> {
    let game = &g.game;
    if game.finished || game.r71().kind != RoundKind::Operating {
        return None;
    }
    let (_, step, ent) = super::active(game)?;
    if step != Step::Track {
        return None;
    }
    let Ent::Corp(corp) = ent else { return None };
    game.g1871_track_actions(&Ent::Corp(corp.clone())).contains(&"lay_tile").then_some(corp)
}

/// The lays the rules allow but the treasury can't pay for now (Ruby's tile selector shows them and its process
/// refuses them): each with the hex, the tile and rotation, the lay's cost and the words why. Found as the generator's
/// own lays with the treasury made deep (on a copy), less the lays offered now; the cost is the copy's spend.
pub fn dear_lays(g: &mut SiteGame) -> Vec<Value> {
    if dear_operator(g).is_none() {
        return Vec::new();
    }
    let (mine, _) = offers(g);
    dear_lays_besides(g, &mine)
}

fn dear_lays_besides(g: &SiteGame, mine: &[Offer]) -> Vec<Value> {
    let Some(corp) = dear_operator(g) else { return Vec::new() };
    let game = &g.game;
    let Some(&ci) = game.corp_idx.get(corp.as_str()) else { return Vec::new() };
    let cash = game.corporations[ci].cash;
    let key = |m: &Move| match &m.action {
        Action::LayTile { hex_id, tile_id, rotation, .. } => Some((hex_id.clone(), tile_id.clone(), *rotation)),
        _ => None,
    };
    let now: std::collections::HashSet<(String, String, u8)> = mine.iter().map(|o| &o.m).filter_map(key).collect();
    const DEEP: i32 = 1_000_000;
    let mut rich = game.clone_for_search_without_log();
    rich.corporations[ci].cash += DEEP;
    let mut cands = Vec::new();
    rich.clone_for_search_without_log().g1871_gen_or(CrossPlayerPolicy::RULES, &mut cands);
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for m in cands {
        let Some((hex, tile, rotation)) = key(&m) else { continue };
        if now.contains(&(hex.clone(), tile.clone(), rotation)) || !seen.insert((hex.clone(), tile.clone(), rotation)) {
            continue;
        }
        let mut c = rich.clone_for_search_without_log();
        if c.g1871_apply_move(&m).is_err() {
            continue;
        }
        let cost = rich.corporations[ci].cash - c.corporations[ci].cash;
        if cost <= cash {
            continue;
        }
        let Some(&hi) = game.hex_idx.get(&hex) else { continue };
        let what = if game.hexes[hi].tile.color == crate::tiles::TileColor::White { "to lay" } else { "to upgrade" };
        let why = format!("{hex}: ${cost} {what}, {corp} has ${cash}");
        let base = tile.rsplit_once('-').map_or(tile.clone(), |x| x.0.to_string());
        out.push(json!({"hex": hex, "tile": tile, "name": base, "color": tile_color(g, &base), "rotation": rotation, "cost": cost, "cash": cash, "why": why}));
    }
    out
}

/// The dear lays on one hex, in `tile_options`' shape with `dear: {cost, cash, why}` and no action to post.
pub fn dear_tile_options(g: &mut SiteGame, hex: &str, _via: Option<&str>) -> Value {
    let list: Vec<Value> = dear_lays(g)
        .into_iter()
        .filter(|d| d.get("hex").and_then(Value::as_str) == Some(hex))
        .map(|d| {
            json!({"tile": d["tile"], "name": d["name"], "color": d["color"], "rotation": d["rotation"], "cost": d["cost"], "terrain": [],
                   "combo": [], "action": Value::Null,
                   "dear": {"cost": d["cost"], "cash": d["cash"], "why": d["why"], "borders": [], "terrain": Value::Null}})
        })
        .collect();
    json!(list)
}

/// The router's best run for the operating corporation (the one run `act` takes): {action, revenue, routes (+track)}.
pub fn auto_route(g: &mut SiteGame) -> Value {
    let Some((_, Step::Route, Ent::Corp(corp))) = super::active(&g.game) else { return Value::Null };
    if !super::act::runs_now(g, &corp) {
        return Value::Null;
    }
    let checked = super::act::router_action(g, &corp);
    if checked.get("routes").and_then(Value::as_array).is_some_and(|rs| rs.iter().any(|r| r.get("revenue").is_none())) {
        return Value::Null;
    }
    let revenue: i64 = checked.get("routes").and_then(Value::as_array).map(|rs| rs.iter().filter_map(|r| r.get("revenue").and_then(Value::as_i64)).sum()).unwrap_or(0);
    let routes: Vec<Value> = checked
        .get("routes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|mut r| {
            if let Some(t) = super::super::track::route_track(g, &r) {
                r["track"] = t;
            }
            r
        })
        .collect();
    json!({"action": checked, "revenue": revenue, "subsidy": 0, "routes": routes})
}

/// Every offered move of the players to act (own-only), as site JSON.
pub fn legal_actions(g: &mut SiteGame) -> Value {
    let mut out: Vec<Value> = Vec::new();
    for pid in super::menu_players(g) {
        let m = menu(g, pid);
        if let Some(list) = m.get("moves").and_then(Value::as_array) {
            for x in list {
                if let Some(a) = x.get("action") {
                    if !out.contains(a) {
                        out.push(a.clone());
                    }
                }
            }
        }
    }
    json!(out)
}

#[allow(dead_code)]
fn _kinds(_: DividendKind) {}
