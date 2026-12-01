//! What the board renders for a 1817 game (docs/SITE_ENGINE_RS_1817.md): the Snapshot (living-board `types.ts`, the
//! shared fields with their step-1 meanings) plus `g1817`, the title's own facts (the market's zones, every
//! corporation's size, loans and shorts, the interest rate fixed and next, the loans left, the private auction's lots,
//! seed money and the volatility pyramid, the stock round's corporation auction, the merger round's conversion and
//! the acquisition round's offer and auction, the hexes' mines, ranches and bridges), and the engine part of
//! StaticInfo.

use super::super::game::SiteGame;
use super::super::json::tile_name;
use crate::entities::EntityId;
use crate::g1817::{Ent, RoundKind, Step};
use serde_json::{json, Map, Value};

fn holder(g: &SiteGame, e: &EntityId) -> Option<String> {
    if let Some(p) = e.player_id() {
        Some(format!("p:{}", g.site_id(p)))
    } else if e.is_corporation() {
        e.corp_sym().map(|s| format!("c:{s}"))
    } else {
        None
    }
}

/// The round's name, short name, label, turn and number (adapter.ts `roundInfo`).
pub fn round_info(g: &SiteGame) -> Value {
    let game = &g.game;
    let turn = game.turn;
    let r = game.r17();
    let total = game.g17().operating_rounds;
    let (name, short) = (super::round_name(game), super::round_short(game));
    let label = match r.kind {
        RoundKind::Auction => "Auction Round".to_string(),
        RoundKind::Stock => format!("Stock Round {turn}"),
        RoundKind::Operating => format!("Operating Round {turn}.{} of {total}", r.round_num),
        RoundKind::Merger => format!("Merger and Conversion Round {turn}.{}", r.round_num),
        RoundKind::Acquisition => format!("Acquisition Round {turn}.{}", r.round_num),
    };
    let num = if matches!(r.kind, RoundKind::Auction | RoundKind::Stock) { 1 } else { r.round_num };
    json!({"name": name, "short": short, "label": label, "turn": turn, "num": num})
}

/// Ruby's active step's description (`round.active_step.description`).
pub fn step_label(g: &SiteGame) -> Option<String> {
    let game = &g.game;
    let (_, step, ent) = super::active(game)?;
    Some(match step {
        Step::SelectionAuction => "Bid on Companies".into(),
        Step::DiscardTrain => "Discard Trains".into(),
        Step::HomeToken => {
            let corp = game.r17().stock.pending_tokens.first().map(|p| p.corp.clone());
            match corp {
                Some(c) => format!("Place {} Home Token", corp_name(g, &c)),
                None => "Place Home Token".into(),
            }
        }
        Step::BuySellParShares => {
            // G1817: 'Choose Subsidiaries' while the auction's winner may put in privates
            let winner = game.r17().stock.winning_bid.as_ref().map(|w| w.player);
            if winner.is_some_and(|p| !game.g1817_available_subsidiaries(p).is_empty()) && game.r17().stock.corporation_size.is_some() {
                "Choose Subsidiaries".into()
            } else {
                // (Base BuySellParShares#description for SELL_BUY_ORDER :sell_buy_or_buy_sell, G1817's)
                "Buy or Sell Shares".into()
            }
        }
        Step::Bankrupt => "Bankrupt".into(),
        Step::CashCrisis => "Cash Crisis".into(),
        // (G1817::Step::Loan#description: can_payoff? ? 'Payoff Loans' : 'Take Loans')
        Step::Loan => if super::ruby_actions(game).iter().any(|a| a == "payoff_loan") { "Payoff Loans".into() } else { "Take Loans".into() },
        Step::SpecialTrack => match &ent {
            Ent::Company(c) => format!("Lay Track for {}", super::super::menu::company_name(g, c)),
            _ => "Lay Track".into(),
        },
        Step::Assign => "Assign".into(),
        Step::Track => {
            let o = game.or17();
            if o.num_laid_track > 0 || o.upgraded_track {
                "Lay Track".into()
            } else {
                "Lay/Upgrade Track".into()
            }
        }
        Step::Token => "Place a Token".into(),
        Step::Route => "Run Routes".into(),
        Step::Dividend => "Pay or Withhold Dividends".into(),
        Step::BuyTrain => "Buy Trains".into(),
        Step::ReduceTokens => "Choose tokens to remove".into(),
        Step::PostConversion => "Buy/Sell Shares Post Conversion".into(),
        Step::PostConversionLoans => {
            if needs_money(g) {
                "Taking Loans for tokens".into()
            } else {
                "Taking Loans".into()
            }
        }
        Step::Conversion => "Convert or Merge Corporation".into(),
        Step::Acquire => "Acquire Corporations".into(),
    })
}

/// Ruby `@round.needs_money?(converted)`: the converted corporation can't yet pay the tokens its new size needs.
pub fn needs_money(g: &SiteGame) -> bool {
    let game = &g.game;
    let ma = game.ma17();
    let (Some(c), Some(n)) = (ma.converted.as_ref(), ma.tokens_needed) else { return false };
    n > 0 && game.corp_idx.get(c.as_str()).is_some_and(|&ci| game.corporations[ci].cash < n * game.fam17().token_cost)
}

/// Ruby's `pass_description` of the active step.
pub fn pass_description(g: &SiteGame) -> String {
    let game = &g.game;
    let Some((bi, step, ent)) = super::active(game) else { return "Pass".into() };
    let acted = game.r17().acted.get(bi).copied().unwrap_or(false);
    match step {
        Step::SelectionAuction => {
            if game.r17().auction.auctioning_with_bids().is_some() {
                "Pass (Bid)".into()
            } else {
                "Pass".into()
            }
        }
        Step::BuySellParShares => {
            let st = &game.r17().stock;
            let winner = st.winning_bid.as_ref().map(|w| w.player);
            if winner.is_some_and(|p| !game.g1817_available_subsidiaries(p).is_empty()) {
                return "Pass (Subsidiaries)".into();
            }
            if st.auctioning.is_some() {
                return "Pass (Bid)".into();
            }
            // corporations of the player that still need tokens bought (`tokens_needed?`)
            let Ent::Player(p) = ent else { return "Pass".into() };
            let needy: Vec<String> = game
                .corporations
                .iter()
                .filter(|c| game.g1817_president(&c.sym) == Some(p) && !game.g17().corps.get(&c.sym).is_some_and(|s| s.operated) && game.g1817_tokens_needed(&c.sym) > 0)
                .map(|c| c.sym.clone())
                .collect();
            if !needy.is_empty() {
                format!("Pass (May liquidate {})", needy.join(","))
            } else {
                "Pass".into()
            }
        }
        Step::Loan => "Pass (Loans)".into(),
        Step::Track => if acted { "Done (Track)".into() } else { "Skip (Track)".into() },
        Step::Token => "Skip (Token)".into(),
        Step::BuyTrain => {
            if no_train_liquidates(g) {
                "Pass (Liquidate)".into()
            } else if acted {
                "Done (Trains)".into()
            } else {
                "Skip (Trains)".into()
            }
        }
        Step::PostConversionLoans => {
            if needs_money(g) {
                "Liquidate Corporation".into()
            } else {
                "Pass (Loans)".into()
            }
        }
        Step::Acquire => {
            let ma = game.ma17();
            if ma.offer.is_some() {
                "Pass (Offer for Sale)".into()
            } else if ma.auctioning.is_some() {
                "Pass (Bid)".into()
            } else if let Some(b) = &ma.buyer {
                if game.g1817_can_take_loan(b) && !ma.passed_take_loans {
                    "Pass (Take Loan)".into()
                } else {
                    "Pass (On payoff Loan)".into()
                }
            } else {
                "Pass".into()
            }
        }
        _ => "Pass".into(),
    }
}

/// The operating corporation would be liquidated if it passed BuyTrain now: it has no train (G1817::Step::BuyTrain's
/// pass: a corporation that ends its turn without a train is liquidated).
pub fn no_train_liquidates(g: &SiteGame) -> bool {
    let game = &g.game;
    let Some((_, Step::BuyTrain, Ent::Corp(c))) = super::active(game) else { return false };
    game.corp_idx.get(c.as_str()).is_some_and(|&ci| game.corporations[ci].trains.is_empty())
}

pub fn corp_name(g: &SiteGame, sym: &str) -> String {
    g.game.corp_idx.get(sym).map(|&ci| g.game.corporations[ci].name.clone()).unwrap_or_else(|| sym.to_string())
}

/// The entity acting now as the snapshot names it ("p:13", "c:NYC", "m:MAIL").
pub fn current_holder(g: &SiteGame) -> Option<String> {
    let (_, _, ent) = super::active(&g.game)?;
    Some(match ent {
        Ent::Player(p) => format!("p:{}", g.site_id(p)),
        Ent::Corp(c) => format!("c:{c}"),
        Ent::Company(c) => format!("m:{c}"),
    })
}

/// The companies an owner holds, in the order it got them (Ruby's `companies` lists).
pub fn owned_companies(g: &SiteGame, owner: &EntityId) -> Vec<String> {
    super::super::view::owned_companies(g, owner)
}

/// A corporation's market zone (Ruby `share_price.type`): "liquidation", "acquisition", "safe_par", "par" or null.
pub fn zone(g: &SiteGame, sym: &str) -> Value {
    match g.game.g1817_cell(sym).and_then(|c| c.kind()) {
        Some(k) => json!(k.name()),
        None => Value::Null,
    }
}

/// The board's hexes: tile key, tokens per city slot, the hex's assignments (mine, ranch, bridge).
pub fn hex_states(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g17();
    let mut out = Map::new();
    for h in &game.hexes {
        let mut m = Map::new();
        // (1817's lays name the tile by its definition, `tile.name` "6", and the instance by `tile.id` "6-0" (Ruby
        // `Hex#lay`); a preprinted tile is drawn as its hex's: the title pack's "<hex>@<rotation>")
        let name = if crate::g1817::track::tile_laid(&h.tile) {
            tile_name(&h.tile.id).map_or_else(|| h.tile.name.clone(), str::to_string)
        } else {
            match tile_name(&h.tile.name) {
                Some(n) => n.to_string(),
                None => h.id.clone(),
            }
        };
        m.insert("k".into(), json!(format!("{name}@{}", h.tile.rotation)));
        if !h.tile.cities.is_empty() {
            let mut any = false;
            let tok: Vec<Value> = h
                .tile
                .cities
                .iter()
                .map(|c| {
                    json!(c.tokens.iter().map(|t| match t {
                        Some(t) => {
                            any = true;
                            // (a reset corporation's tokens waiting for the reduction: the old object's)
                            json!(t.corporation_id.trim_end_matches("@old"))
                        }
                        None => Value::Null,
                    }).collect::<Vec<_>>())
                })
                .collect();
            if any {
                m.insert("tok".into(), Value::Array(tok));
            }
        }
        if let Some(a) = st.assignments.get(&h.id).filter(|v| !v.is_empty()) {
            m.insert("asg".into(), json!(a));
        }
        out.insert(h.id.clone(), Value::Object(m));
    }
    Value::Object(out)
}

/// The depot: the upcoming trains (Ruby holds one 8 at a time: it is unlimited), the discarded ones, and what may be
/// bought now.
fn depot(g: &SiteGame) -> Value {
    let game = &g.game;
    let card = |t: &crate::entities::Train| json!({"id": t.id, "name": t.name});
    let upcoming: Vec<Value> = game.depot.trains.iter().map(card).collect();
    let available: Vec<String> = super::depot_trains(game).into_iter().map(|(id, _)| id).collect();
    json!({"upcoming": upcoming, "discarded": game.depot.discarded.iter().map(card).collect::<Vec<_>>(), "available": available})
}

/// Each corporation's 1817 facts (size, loans, shorts, zone, interest owed, tokens to buy).
pub fn corp_facts(g: &SiteGame, sym: &str) -> Value {
    let game = &g.game;
    let st = game.g17();
    let cs = st.corps.get(sym).cloned().unwrap_or_default();
    let size = st.shares.total_shares(sym);
    let shorts = game.g1817_shorts(sym).len();
    json!({
        "size": size,
        "sizeName": game.fam17().corporation_sizes.iter().find(|(n, _)| *n as i32 == size).map(|(_, s)| *s),
        "loans": cs.loans.len(),
        "maxLoans": if cs.ipoed { game.g1817_maximum_loans(sym) } else { 0 },
        "shorts": shorts,
        "zone": zone(g, sym),
        "started": cs.ipoed,
        "operated": cs.operated,
        "interestOwed": if cs.ipoed { game.g1817_interest_owed(sym) } else { 0 },
        "tokensNeeded": if cs.ipoed && !cs.operated { game.g1817_tokens_needed(sym) } else { 0 },
        "maxOwnership": cs.max_ownership_percent,
    })
}

/// The interest rate and the loans (InterestOnLoans): the rate fixed for this operating round's set (nil in a stock
/// round), the rate now and next, the loans left in the bank, every corporation's loans.
pub fn interest(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g17();
    let f = game.fam17();
    let taken = st.total_loans as i32 - st.loans.len() as i32;
    // the next rate step: how many more loans move the rate up (and how many repaid move it down)
    let mut cumulative = 0;
    let mut up_after = None;
    let mut r = f.min_loan;
    while r <= f.max_loan {
        cumulative += f.loans_per_increment;
        if cumulative >= taken && up_after.is_none() && r < f.max_loan {
            up_after = Some(cumulative - taken + 1);
        }
        r += f.loan_interest_increments;
    }
    json!({
        "rate": game.g1817_interest_rate(),
        "fixed": st.interest_fixed,
        "future": game.g1817_future_interest_rate(),
        "loansLeft": st.loans.len(),
        "loansTaken": taken,
        "totalLoans": st.total_loans,
        "loanValue": f.loan_value,
        "min": f.min_loan,
        "max": f.max_loan,
        "perStep": f.loans_per_increment,
        "stepPct": f.loan_interest_increments,
        "upAfter": up_after,
    })
}

/// The private auction (SelectionAuction): the lots left, the pyramid's rows (volatility), seed money, the lot up
/// and its bids.
pub fn private_auction(g: &SiteGame) -> Value {
    let game = &g.game;
    let a = &game.r17().auction;
    let lot = a.auctioning_with_bids().map(str::to_string);
    let bids: Vec<Value> = lot
        .as_ref()
        .and_then(|c| a.bids.get(c))
        .map(|b| b.iter().map(|x| json!({"player": g.site_id(x.player), "price": x.price})).collect())
        .unwrap_or_default();
    json!({
        "lots": a.companies,
        "pyramid": if game.g1817_volatility() { json!(a.tiered) } else { Value::Null },
        "biddable": a.companies.iter().filter(|c| game.g1817_auction_may_bid(c)).collect::<Vec<_>>(),
        "seedMoney": a.seed_money,
        "lot": lot,
        "bids": bids,
        "activeBidders": a.active_bidders.iter().map(|p| g.site_id(*p)).collect::<Vec<_>>(),
    })
}

/// The stock round's corporation auction (BuySellParShares): the corporation up, its bids, the bidders still in, the
/// winning bid waiting for its size and subsidiaries.
pub fn corp_auction(g: &SiteGame) -> Value {
    let game = &g.game;
    if game.r17().kind != RoundKind::Stock {
        return Value::Null;
    }
    let st = &game.r17().stock;
    if st.auctioning.is_none() && st.winning_bid.is_none() {
        return Value::Null;
    }
    json!({
        "corp": st.auctioning,
        "bids": st.bids.iter().map(|b| json!({"player": g.site_id(b.player), "price": b.price})).collect::<Vec<_>>(),
        "activeBidders": st.active_bidders.iter().map(|p| g.site_id(*p)).collect::<Vec<_>>(),
        "triggerer": st.auction_triggerer.map(|p| g.site_id(p)),
        "winner": st.winning_bid.as_ref().map(|w| json!({"player": g.site_id(w.player), "corp": w.corp, "price": w.price})),
        "size": st.corporation_size,
    })
}

/// The merger round's state (Conversion and its steps): the corporation just converted, its price then, the tokens
/// it needs, the corporations converted this round, the tokens to remove.
pub fn merger(g: &SiteGame) -> Value {
    let game = &g.game;
    if !matches!(game.r17().kind, RoundKind::Merger | RoundKind::Acquisition) {
        return Value::Null;
    }
    let ma = game.ma17();
    let price = |at: Option<(usize, usize)>| at.and_then(|a| game.g17().market.cell(a)).map(|c| c.price);
    json!({
        "converted": ma.converted,
        "convertedPrice": price(ma.converted_price),
        "tokensNeeded": ma.tokens_needed,
        "converts": ma.converts,
        "removingTokens": ma.removing_tokens.as_ref().map(|(s, o)| json!({"surviving": s, "others": o.iter().map(|x| x.trim_end_matches("@old")).collect::<Vec<_>>()})),
        "startPrices": game.g17().stock_prices_start_merger.iter().filter_map(|(c, at)| price(*at).map(|p| (c.clone(), json!(p)))).collect::<Map<String, Value>>(),
    })
}

/// The acquisition round's state (Acquire): the corporations still to come, the one offered, the auction (its bids,
/// bidders, mode), the winner and the buying corporation.
pub fn acquisition(g: &SiteGame) -> Value {
    let game = &g.game;
    if game.r17().kind != RoundKind::Acquisition {
        return Value::Null;
    }
    let ma = game.ma17();
    json!({
        "offering": game.r17().offering,
        "acquired": ma.acquired,
        "offer": ma.offer,
        "auctioning": ma.auctioning,
        "mode": ma.mode,
        "bids": ma.bids.iter().map(|(p, x)| json!({"player": g.site_id(*p), "price": x})).collect::<Vec<_>>(),
        "activeBidders": ma.active_bidders.iter().map(|p| g.site_id(*p)).collect::<Vec<_>>(),
        "winner": ma.winner.as_ref().map(|(p, c, x)| json!({"player": g.site_id(*p), "corp": c, "price": x})),
        "buyer": ma.buyer,
        "ownerWhenLiquidated": game.g17().owner_when_liquidated.iter().filter_map(|(c, o)| o.player_id().map(|p| (c.clone(), json!(g.site_id(p))))).collect::<Map<String, Value>>(),
    })
}

/// The title's own facts (`Snapshot.g1817`).
pub fn family(g: &SiteGame) -> Value {
    let game = &g.game;
    let mut corps = Map::new();
    for c in &game.corporations {
        corps.insert(c.sym.clone(), corp_facts(g, &c.sym));
    }
    let mut shorts = Map::new();
    for p in &game.players {
        let me = EntityId::player(p.id);
        let mut m = Map::new();
        for c in &game.corporations {
            let n = game.g1817_entity_shorts(&me, &c.sym).len();
            if n > 0 {
                m.insert(c.sym.clone(), json!(n));
            }
        }
        if !m.is_empty() {
            shorts.insert(g.site_id(p.id).to_string(), Value::Object(m));
        }
    }
    json!({
        "corps": corps,
        "shorts": shorts,
        "interest": interest(g),
        "sizes": game.fam17().sizes_in_phase(&game.phase.name),
        "privateAuction": if game.r17().kind == RoundKind::Auction { private_auction(g) } else { Value::Null },
        "corpAuction": corp_auction(g),
        "merger": merger(g),
        "acquisition": acquisition(g),
        "cashCrisis": game.g1817_cash_crisis_player().map(|p| g.site_id(p)),
        "pittsburghPrivate": game.g17().pittsburgh_private,
        "finalOperatingRounds": game.g17().final_operating_rounds,
        "operatingRounds": game.g17().operating_rounds,
        "noNewShorts": game.phase.name == "8",
        "options": {
            "shortSqueeze": game.g1817_rule("short_squeeze"),
            "fiveShorts": game.g1817_rule("five_shorts"),
            "modernTrains": game.g1817_rule("modern_trains"),
            "volatility": game.g1817_volatility(),
            "cappedPrivateBids": game.g1817_rule("capped_private_bids"),
        },
    })
}

pub fn snapshot(g: &SiteGame, action_id: i64) -> Value {
    let game = &g.game;
    let finished = game.finished;
    let st = game.g17();
    let mut players: Vec<Map<String, Value>> = Vec::new();
    for p in &game.players {
        let pe = EntityId::player(p.id);
        let mut certs = Map::new();
        let mut count = Map::new();
        for c in &game.corporations {
            let mut pct = 0i32;
            let mut n = 0u32;
            for i in st.shares.shares_of(&pe, &c.sym) {
                pct += st.shares.all[i].percent;
                n += 1;
            }
            if n > 0 {
                certs.insert(c.sym.clone(), json!(pct));
                count.insert(c.sym.clone(), json!(n));
            }
        }
        let mut m = Map::new();
        m.insert("numCerts".into(), json!(game.g1817_num_certs(p.id)));
        m.insert("id".into(), json!(g.site_id(p.id)));
        m.insert("cash".into(), json!(p.cash));
        m.insert("value".into(), json!(game.g1817_player_value(p.id)));
        m.insert("certs".into(), Value::Object(certs));
        m.insert("certCount".into(), Value::Object(count));
        m.insert("president".into(), json!([]));
        m.insert("companies".into(), json!(owned_companies(g, &pe)));
        m.insert("bankrupt".into(), json!(p.bankrupt));
        m.insert("biddingPower".into(), json!(game.g1817_bidding_power(p.id)));
        players.push(m);
    }
    let r = game.r17();
    let is_or = r.kind == RoundKind::Operating;
    let cur_pos = if is_or { Some(r.entity_index) } else { None };
    let mut corps = Vec::new();
    for c in &game.corporations {
        let president = super::corp_owner(game, &c.sym).map(|p| g.site_id(p));
        if let Some(pid) = president {
            if let Some(pm) = players.iter_mut().find(|m| m["id"] == json!(pid)) {
                pm.get_mut("president").unwrap().as_array_mut().unwrap().push(json!(c.sym));
            }
        }
        let cs = st.corps.get(&c.sym).cloned().unwrap_or_default();
        let cell = cs.price.and_then(|at| st.market.cell(at));
        let stack = cell.and_then(|x| x.corporations.iter().position(|s| s == &c.sym)).unwrap_or(0);
        let unused: Vec<&crate::entities::Token> = c.tokens.iter().filter(|t| !t.used).collect();
        let ce = EntityId::corporation(&c.sym);
        let treasury: i32 = st.shares.shares_of(&ce, &c.sym).into_iter().map(|i| st.shares.all[i].percent).sum();
        let pool: i32 = st.shares.shares_of(&EntityId::market(), &c.sym).into_iter().map(|i| st.shares.all[i].percent).sum();
        let operated = is_or && cur_pos.is_some_and(|ci| matches!(r.entities.iter().position(|s| s == &c.sym), Some(i) if i < ci));
        let mut cm = Map::new();
        cm.insert("sym".into(), json!(c.sym));
        cm.insert("cash".into(), json!(c.cash));
        cm.insert("price".into(), json!(cell.map(|x| x.price)));
        cm.insert("cell".into(), cell.map_or(Value::Null, |x| json!([x.row, x.column])));
        cm.insert("stack".into(), json!(stack));
        cm.insert("par".into(), json!(c.ipo_price.as_ref().map(|s| s.price).or(cell.map(|x| x.price)).filter(|_| cs.ipoed)));
        cm.insert("ipoed".into(), json!(cs.ipoed));
        cm.insert("floated".into(), json!(c.floated));
        cm.insert("toFloat".into(), json!(0));
        cm.insert("closed".into(), json!(false));
        cm.insert("ipoPct".into(), json!(treasury));
        cm.insert("poolPct".into(), json!(pool));
        cm.insert("president".into(), json!(president));
        cm.insert("trains".into(), json!(c.trains.iter().map(|t| json!({"id": t.id, "name": t.name})).collect::<Vec<_>>()));
        cm.insert("tokensLeft".into(), json!(unused.len()));
        cm.insert("nextTokenPrice".into(), json!(unused.first().map(|t| t.price)));
        cm.insert("companies".into(), json!(owned_companies(g, &ce)));
        cm.insert("operated".into(), json!(operated));
        cm.insert("lastRun".into(), super::super::view::last_run(g, &c.sym));
        cm.insert("size".into(), json!(st.shares.total_shares(&c.sym)));
        cm.insert("loans".into(), json!(cs.loans.len()));
        cm.insert("zone".into(), zone(g, &c.sym));
        corps.push(Value::Object(cm));
    }
    let companies: Vec<Value> = st
        .companies
        .iter()
        .filter_map(|sym| game.company_idx.get(sym.as_str()).map(|&i| &game.companies[i]))
        .map(|m| {
            let owner = if m.closed { Value::Null } else { holder(g, &m.owner).map_or(Value::Null, Value::from) };
            let mut c = json!({"sym": m.sym, "owner": owner, "closed": m.closed});
            // a bankrupt player's private, placed in the open market (rules 7.4)
            if !m.closed && m.owner.is_market() {
                c["market"] = json!(true);
                c["inert"] = json!("A bankrupt player's private, placed in the open market (1817 rules 7.4): it pays nothing and counts for nobody");
            }
            c
        })
        .collect();
    let (result, end_reason) = if finished {
        let mut rm = Map::new();
        for (k, v) in g.result() {
            rm.insert(k.to_string(), json!(v));
        }
        (Value::Object(rm), json!(g.end_reason()))
    } else {
        (Value::Null, Value::Null)
    };
    let (order, order_index) = match r.kind {
        RoundKind::Operating | RoundKind::Merger => (r.entities.iter().map(|c| format!("c:{c}")).collect::<Vec<_>>(), r.entity_index as i64),
        _ => (
            r.entities.iter().filter_map(|p| p.parse::<u32>().ok()).map(|p| format!("p:{}", g.site_id(p))).collect::<Vec<_>>(),
            r.entity_index as i64,
        ),
    };
    let op_order: Vec<String> = if is_or { r.entities.clone() } else { Vec::new() };
    let bids: Vec<Value> = match r.kind {
        RoundKind::Auction => {
            let a = &r.auction;
            a.bids.iter().flat_map(|(co, list)| list.iter().map(move |b| (co, b))).map(|(co, b)| json!({"company": co, "player": g.site_id(b.player), "price": b.price})).collect()
        }
        _ => Vec::new(),
    };
    let mut out = Map::new();
    if let Some(p) = super::super::view::programs(g) {
        out.insert("programs".into(), p);
    }
    out.insert("actionId".into(), json!(action_id));
    out.insert("round".into(), round_info(g));
    out.insert("stepLabel".into(), if finished { Value::Null } else { json!(step_label(g)) });
    out.insert("phase".into(), json!(game.phase.name));
    out.insert("trainLimit".into(), json!(game.g1817_train_limit()));
    out.insert("bank".into(), json!(game.bank.cash));
    out.insert("activePlayers".into(), json!(if finished { Vec::new() } else { super::site_active_players(g) }));
    out.insert("current".into(), if finished { Value::Null } else { json!(current_holder(g)) });
    out.insert("priority".into(), json!(super::key::priority(g)));
    out.insert("players".into(), Value::Array(players.into_iter().map(Value::Object).collect()));
    out.insert("corps".into(), Value::Array(corps));
    out.insert("companies".into(), Value::Array(companies));
    out.insert("hexes".into(), hex_states(g));
    out.insert("depot".into(), depot(g));
    out.insert("bids".into(), Value::Array(bids));
    out.insert("auction".into(), json!([]));
    out.insert("finished".into(), json!(finished));
    out.insert("result".into(), result);
    out.insert("endReason".into(), end_reason);
    out.insert("ending".into(), ending(g));
    out.insert("order".into(), json!(order));
    out.insert("orderIndex".into(), json!(order_index));
    out.insert("opOrder".into(), json!(op_order));
    out.insert("waiting".into(), json!([]));
    out.insert("g1817".into(), family(g));
    Value::Object(out)
}

/// Whether the game will end, and when (Ruby `game_ending_description`): the latched trigger.
pub fn ending(g: &SiteGame) -> Value {
    let game = &g.game;
    if game.finished {
        return Value::Null;
    }
    let Some((reason, _timing)) = game.g17().game_end_trigger.clone() else { return Value::Null };
    let text_reason = match reason.as_str() {
        "final_phase" => "Final phase was reached",
        "bankrupt" => "Bankruptcy",
        _ => "Game end triggered",
    };
    let n = game.g17().final_operating_rounds.unwrap_or(game.g17().operating_rounds);
    let turn = game.turn;
    let (after, when) = if game.r17().kind == RoundKind::Stock {
        (format!("OR {turn}.{n}"), format!("after OR {turn}.{n}"))
    } else {
        (format!("OR {turn}.{n}"), format!("after OR {turn}.{n}"))
    };
    let text = format!("{text_reason} : Game Ends at conclusion of {after}");
    json!({"when": when, "why": text_reason.to_lowercase(), "text": text})
}

/// The step's action as the board shows it (adapter.ts ACTION_KEYS plus 1817's).
pub fn action_lite(g: &SiteGame, raw: &Value) -> Value {
    let mut out = super::super::view::action_lite(g, raw);
    if let Some(o) = out.as_object_mut() {
        for k in ["choice", "target", "target_type", "loan", "tokener", "slot", "corporations_by_round", "options"] {
            if let Some(v) = raw.get(k).filter(|v| !v.is_null()) {
                o.insert(k.to_string(), v.clone());
            }
        }
    }
    out
}

/// The engine part of StaticInfo for 1817.
pub fn static_info(g: &SiteGame) -> Value {
    let game = &g.game;
    let title = game.title_def();
    let fam = game.fam17();
    let players: Vec<Value> = g.players.iter().enumerate().map(|(i, (id, name, bot))| json!({"id": id, "name": name, "bot": bot, "seat": i})).collect();
    let corporations: Vec<Value> = title
        .corporations()
        .iter()
        .map(|c| {
            json!({"sym": c.sym, "name": c.name, "home": c.home_hex, "tokenCount": c.token_prices.len(),
                   "floatPercent": c.float_percent, "capitalization": "incremental", "sharePercent": 50,
                   "maxOwnership": c.max_ownership_percent})
        })
        .collect();
    let companies: Vec<Value> = game
        .g17()
        .companies
        .iter()
        .filter_map(|sym| title.companies().into_iter().find(|c| c.sym == sym.as_str()).or_else(|| (fam.volatility_companies)().into_iter().find(|c| c.sym == sym.as_str())))
        .map(|c| json!({"sym": c.sym, "name": c.name, "value": c.value, "revenue": c.revenue, "blocks": [], "comesWith": []}))
        .collect();
    let market: Vec<Value> = game
        .g17()
        .market
        .rows
        .iter()
        .map(|row| json!(row.iter().map(|c| c.as_ref().map_or(Value::Null, |c| json!({"price": c.price,
            "types": c.types.iter().map(|t| t.name()).collect::<Vec<_>>()}))).collect::<Vec<_>>()))
        .collect();
    let trains: Vec<Value> = (fam.trains)()
        .iter()
        .map(|t| {
            let unlimited = t.count == u32::MAX;
            json!({"name": t.name, "distance": t.distance, "price": t.price, "rustsOn": t.rusts_on,
                   "num": if unlimited { 1 } else { t.count }, "unlimited": unlimited, "events": t.events})
        })
        .collect();
    let phases: Vec<Value> = (fam.phases)()
        .iter()
        .map(|p| json!({"name": p.name, "trainLimit": p.train_limit, "tiles": p.tiles, "operatingRounds": p.operating_rounds,
                        "status": p.status, "on": p.on, "corporationSizes": fam.sizes_in_phase(p.name)}))
        .collect();
    let hexes: Vec<Value> = game.hexes.iter().map(|h| json!({"id": h.id})).collect();
    let n = g.players.len() as u8;
    json!({
        "gameId": g.meta.get("id").cloned().unwrap_or(Value::Null),
        "title": game.title,
        "description": g.meta.get("description").cloned().unwrap_or(json!("")),
        "status": g.meta.get("status").cloned().unwrap_or(json!("")),
        "layout": "pointy",
        "players": players,
        "corporations": corporations,
        "companies": companies,
        "market": market,
        "hexes": hexes,
        "trainTypes": trains,
        "phases": phases,
        // (BANK_CASH :unlimited: the bank starts at 0 and pays the players, so it starts below 0)
        "bankStart": fam.bank_cash - n as i32 * (fam.starting_cash)(n),
        "bankUnlimited": fam.bank_unlimited,
        "startingCash": (fam.starting_cash)(n),
        "certLimit": game.cert_limit,
        "currency": "$%s",
        "optionalRules": game.optional_rules,
        "loanValue": fam.loan_value,
        "interest": {"min": fam.min_loan, "max": fam.max_loan, "perStep": fam.loans_per_increment, "stepPct": fam.loan_interest_increments},
        "corporationSizes": fam.corporation_sizes.iter().map(|(n, s)| json!({"shares": n, "name": s})).collect::<Vec<_>>(),
        "tokensBySize": fam.tokens_by_size.iter().map(|(n, t)| json!({"shares": n, "tokens": t})).collect::<Vec<_>>(),
        "tokenCost": fam.token_cost,
        "seedMoney": if game.g1817_volatility() { Value::Null } else { json!(fam.seed_money) },
        "packKeys": ["corporations.name", "corporations.color", "corporations.textColor", "corporations.logo",
                     "companies.name", "companies.desc", "hexes.x", "hexes.y", "hexes.location", "zones", "description"],
    })
}

/// `ports:last_run` (ports/worker.ts `lastRun`): the corporations that have operated with their last revenue, and one
/// corporation's last routes (with tracks) and the hexes it last laid. Not offered while a run is being chosen.
pub fn last_run_info(g: &SiteGame, sym: Option<&str>) -> Value {
    let offered = !matches!(super::active(&g.game), Some((_, Step::Route | Step::Dividend, _)));
    let mut operators = Vec::new();
    if let Some(rec) = g.game.site.as_ref() {
        for c in &g.game.corporations {
            if let Some(e) = rec.op_history.get(&c.sym).and_then(|l| l.iter().max_by_key(|e| (e.turn, e.round))) {
                operators.push(json!({"sym": c.sym, "kind": "corporation", "revenue": e.revenue}));
            }
        }
    }
    let mut out = json!({"offered": offered, "operators": operators, "sym": null, "routes": [], "laid": [], "or": null});
    let Some(sym) = sym else { return out };
    if !offered {
        return out;
    }
    let Some(e) = g.game.site.as_ref().and_then(|r| r.op_history.get(sym)).and_then(|l| l.iter().max_by_key(|e| (e.turn, e.round))) else {
        return out;
    };
    out["sym"] = json!(sym);
    out["or"] = json!(format!("{}.{}", e.turn, e.round));
    if let Some((_, _, hexes)) = g.laid_hexes.get(sym).and_then(|l| l.iter().find(|x| (x.0, x.1) == (e.turn, e.round))) {
        out["laid"] = json!(hexes);
    }
    if let Some(run) = g.last_runs.get(sym) {
        if (run.turn, run.round) == (e.turn, e.round) && !e.no_run {
            let routes: Vec<Value> = run
                .routes
                .iter()
                .map(|r| {
                    json!({"train": r.get("train"), "revenue": r.get("revenue"), "connections": r.get("connections"),
                           "hexes": r.get("hexes"), "track": super::super::track::route_track(g, r)})
                })
                .collect();
            out["routes"] = json!(routes);
        }
    }
    out
}

/// The Tiles drawer's counts: each tile of the supply, what is left (an unlimited tile: one at a time).
pub fn tiles(g: &SiteGame) -> Value {
    let game = &g.game;
    let list: Vec<Value> = game
        .fam17()
        .tiles
        .iter()
        .map(|(name, count, _, _, _)| {
            let unlimited = *count == u32::MAX;
            let laid = game.hexes.iter().filter(|h| h.tile.name == *name && crate::g1817::track::tile_laid(&h.tile)).count() as u32;
            json!({"name": name, "left": if unlimited { Value::Null } else { json!(count.saturating_sub(laid)) },
                   "total": if unlimited { Value::Null } else { json!(count) }, "unlimited": unlimited})
        })
        .collect();
    json!({"tiles": list})
}

/// The Spreadsheet's Liquidity column for 1817 (`seat`: the engine's player): the cash and, for each corporation the
/// player holds (long) shares of that may be sold, the dearest bundle's price (the engine's sale bundles).
pub fn liquidity(g: &SiteGame, seat: u32) -> i32 {
    let game = &g.game;
    let me = EntityId::player(seat);
    let mut value = game.g1817_player_cash(seat);
    for c in &game.corporations {
        if !super::started(game, &c.sym) || game.g1817_percent_of(&me, &c.sym) <= 0 {
            continue;
        }
        let best = game
            .g1817_bundles_for_corporation(&me, &c.sym)
            .into_iter()
            .filter(|b| game.g1817_can_dump(&me, b))
            .map(|b| game.g1817_bundle_price(&c.sym, b.percent))
            .max()
            .unwrap_or(0);
        value += best;
    }
    value
}

/// The Auto tab's facts for 1817 (Ruby `available_programmed_actions`: ProgramMergerPass, ProgramBuyShares,
/// ProgramSharePass): the player's programs, the started corporations with shares in the treasury or the market (for
/// "buy until"), and the merger pass's corporations by round.
pub fn program_info(g: &SiteGame, pid: u32) -> Value {
    let game = &g.game;
    let seat = g.seat(pid);
    let pe = EntityId::player(seat);
    let st = game.g17();
    let mut buyable = Vec::new();
    for c in game.corporations.iter().filter(|c| super::started(game, &c.sym)) {
        let ce = EntityId::corporation(&c.sym);
        let treasury = st.shares.shares_of(&ce, &c.sym).into_iter().filter(|&i| st.shares.all[i].percent > 0 && !st.shares.all[i].president).count();
        let market = st.shares.shares_of(&EntityId::market(), &c.sym).into_iter().filter(|&i| st.shares.all[i].percent > 0).count();
        if treasury == 0 && market == 0 {
            continue;
        }
        let sp = st.shares.share_percent(&c.sym).max(1);
        let owned = game.g1817_percent_of(&pe, &c.sym) as f64 / sp as f64;
        buyable.push(json!({"corp": c.sym, "floated": c.floated, "toFloat": 0, "ipo": treasury, "market": market,
                            "owned": if owned.fract() == 0.0 { json!(owned as i64) } else { json!(owned) }}));
    }
    let mine = super::super::view::programs(g).and_then(|p| p.get(pid.to_string()).cloned()).unwrap_or(json!([]));
    json!({
        "available": ["program_merger_pass", "program_buy_shares", "program_share_pass"],
        "multiple": false,
        "forceUnconditional": false,
        "stock": game.r17().kind == RoundKind::Stock,
        "stockName": "Stock Round",
        "ipoName": "Treasury",
        "mine": mine,
        "buyable": buyable,
        "mergerPass": super::menu::merger_pass_fact(g, seat),
    })
}

/// Ruby's active step's description of a position held only as a `BaseGame` (the log's).
pub fn step_label_game(game: &crate::game::BaseGame) -> Option<String> {
    let (_, step, _) = super::active(game)?;
    Some(super::step_class(step))
}
