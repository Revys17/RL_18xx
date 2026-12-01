//! What the board renders for a 1871 game (docs/SITE_ENGINE_RS_1871.md): the Snapshot (living-board `types.ts`, the
//! shared fields with their step-1 meanings) plus `g1871`, the title's own facts (the Union Bank as a pseudo-seat of
//! its owner, the PEIR, the tranches, the branches, the split under way, the Shortline's reserved exchange shares, the
//! Hunslet, the auction's piles and the item up, the market's par prices left), and the engine part of StaticInfo
//! (the 2-D market with Ruby's cell types and zones).
//!
//! **The Union Bank** is never a player of the snapshot (`players[]`, the order, `activePlayers`, the result): it is
//! `g1871.unionBank`, a pseudo-seat with its owner, cash, shares and the companies it presides; a corporation it
//! presides has `president: -1` and `actingPlayer` its owner; its dividends and holdings show in the share table
//! through it.

use super::super::game::SiteGame;
use super::super::json::tile_name;
use crate::entities::EntityId;
use crate::g1871::shares::ub_id;
use crate::g1871::split::{SPLIT_PICK_BRANCH, SPLIT_PICK_HUNSLET, SPLIT_PICK_MONEY, SPLIT_PICK_PAR, SPLIT_PICK_TOKENS, SPLIT_PICK_TRAINS};
use crate::g1871::{Ent, RoundKind, Step};
use crate::game::BaseGame;
use serde_json::{json, Map, Value};

/// The round's name, short name, label, turn and number (adapter.ts `roundInfo`).
pub fn round_info(g: &SiteGame) -> Value {
    let game = &g.game;
    let turn = game.turn;
    let r = game.r71();
    let total = game.g71().operating_rounds.max(1);
    let (name, short) = (super::round_name(game), super::round_short(game));
    let label = match r.kind {
        RoundKind::Auction => "Auction Round".to_string(),
        RoundKind::Stock => format!("Stock Round {turn}"),
        RoundKind::Operating => format!("Operating Round {turn}.{} (of {total})", r.round_num),
    };
    let num = if r.kind == RoundKind::Operating { r.round_num } else { 1 };
    json!({"name": name, "short": short, "label": label, "turn": turn, "num": num})
}

/// Ruby's split description (G1871::Round::Stock#split_description).
fn split_description(game: &BaseGame) -> String {
    let r = game.r71();
    let name = r.split_corporation.as_deref().map(|c| super::full_name(game, c)).unwrap_or_default();
    let what = match r.split {
        SPLIT_PICK_BRANCH => "Choosing Branch",
        SPLIT_PICK_TOKENS => "Choosing Tokens",
        SPLIT_PICK_PAR => "Choosing Par",
        SPLIT_PICK_TRAINS => "Choosing Train Split",
        SPLIT_PICK_MONEY => "Choosing Cash Split",
        SPLIT_PICK_HUNSLET => "Choosing Hunslet Owner",
        _ => "",
    };
    format!("Splitting {name} - {what}")
}

/// Ruby's active step's description (`round.active_step.description`).
pub fn step_label(g: &SiteGame) -> Option<String> {
    let game = &g.game;
    let (_, step, _) = super::active(game)?;
    Some(match step {
        Step::Auction => "Auction off Companies".into(),
        Step::Exchange | Step::OrExchange => "Exchange".into(),
        Step::SplitCorporation => split_description(game),
        // (Base BuySellParShares#description, SELL_BUY_ORDER :sell_buy)
        Step::BuySellParSplitShares => "Sell then Buy Shares".into(),
        Step::HunsletPurchaseTrain => "Hunslet Train Purchase".into(),
        Step::Bankrupt => "Bankrupt".into(),
        Step::SpecialTrack => "Lay Track".into(),
        Step::BuyCompany | Step::BuyCompanyBlocks => "Buy Companies".into(),
        Step::Track => match game.g1871_get_tile_lay() {
            Some(t) if t.lay && t.upgrade => "Lay/Upgrade Track".into(),
            Some(t) if !t.lay => "Upgrade Track".into(),
            _ => "Lay Track".into(),
        },
        Step::Token => "Place a Token".into(),
        Step::Route => "Run Routes".into(),
        Step::Dividend => "Pay or Withhold Dividends".into(),
        Step::DiscardTrain => "Discard Trains".into(),
        Step::BuyTrain => "Buy Trains".into(),
    })
}

/// Ruby's `pass_description` of the active step.
pub fn pass_description(g: &SiteGame) -> String {
    let game = &g.game;
    let Some((bi, step, _)) = super::active(game) else { return "Pass".into() };
    let acted = game.r71().acted.get(bi).copied().unwrap_or(false);
    match step {
        Step::Auction => match &game.r71().auction.auctioning {
            Some(c) => format!("Pass (on {c})"),
            None => "Pass".into(),
        },
        Step::BuySellParSplitShares => {
            if game.r71().stock.current_actions.is_empty() {
                "Pass (Share)".into()
            } else {
                "Done (Share)".into()
            }
        }
        Step::Track => if acted { "Done (Track)".into() } else { "Skip (Track)".into() },
        Step::Token => "Skip (Token)".into(),
        Step::BuyTrain => if acted { "Done (Trains)".into() } else { "Skip (Trains)".into() },
        Step::BuyCompany | Step::BuyCompanyBlocks => if acted { "Done (Companies)".into() } else { "Skip (Companies)".into() },
        _ => "Pass".into(),
    }
}

pub fn corp_name(g: &SiteGame, sym: &str) -> String {
    super::full_name(&g.game, sym)
}

/// The entity acting now as the snapshot names it ("p:13", "ub", "c:Gt", "m:HSE").
pub fn current_holder(g: &SiteGame) -> Option<String> {
    let (_, _, ent) = super::active(&g.game)?;
    Some(match ent {
        Ent::Player(p) => format!("p:{}", g.site_id(p)),
        Ent::UnionBank => "ub".into(),
        Ent::Corp(c) => format!("c:{c}"),
        Ent::Company(c) => format!("m:{c}"),
    })
}

/// A company's owner as the snapshot names it ("p:13", "c:PEIR", null).
fn owner_code(g: &SiteGame, o: &EntityId) -> Value {
    if let Some(p) = o.player_id() {
        json!(format!("p:{}", g.site_id(p)))
    } else if let Some(c) = o.corp_sym() {
        json!(format!("c:{c}"))
    } else {
        Value::Null
    }
}

/// The companies an owner holds (Ruby's `Player#companies`, `Corporation#companies`), open ones only.
pub fn owned_companies(g: &SiteGame, owner: &EntityId) -> Vec<String> {
    let game = &g.game;
    let st = game.g71();
    let open = |c: &String| game.g1871_co_idx(c).is_some_and(|i| !game.companies[i].closed);
    if let Some(p) = owner.player_id() {
        return st.player_companies.get(&p).cloned().unwrap_or_default().into_iter().filter(open).collect();
    }
    if let Some(c) = owner.corp_sym() {
        return st.corp_companies.get(c).cloned().unwrap_or_default().into_iter().filter(open).collect();
    }
    Vec::new()
}

/// The board's hexes: tile key, tokens per city slot (the neutral token "N" in G11), the reserved slots, the hex's
/// blockers (the Vernon River Bridge on N18 while it is open).
pub fn hex_states(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g71();
    let mut out = Map::new();
    for h in &game.hexes {
        let mut m = Map::new();
        let name = if crate::g1871::track::tile_laid(&h.tile) {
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
                            json!(t.corporation_id)
                        }
                        None => Value::Null,
                    }).collect::<Vec<_>>())
                })
                .collect();
            if any {
                m.insert("tok".into(), Value::Array(tok));
            }
        }
        let res: Vec<Value> = (0..h.tile.cities.len())
            .filter_map(|ci| {
                let v = st.city_reservations.get(&format!("{}#{ci}", h.id))?;
                v.iter().any(Option::is_some).then(|| json!([ci, v]))
            })
            .collect();
        if !res.is_empty() {
            m.insert("res".into(), json!(res));
        }
        let blockers: Vec<&String> = st
            .blockers
            .get(&h.id)
            .into_iter()
            .flatten()
            .filter(|co| game.g1871_co_idx(co).is_some_and(|i| !game.companies[i].closed))
            .collect();
        if !blockers.is_empty() {
            m.insert("blk".into(), json!(blockers));
        }
        out.insert(h.id.clone(), Value::Object(m));
    }
    Value::Object(out)
}

/// The depot: the upcoming trains (one D: it is unlimited), and what may be bought now.
fn depot(g: &SiteGame) -> Value {
    let game = &g.game;
    let card = |t: &crate::entities::Train| json!({"id": t.id, "name": t.name, "price": t.price});
    let upcoming: Vec<Value> = super::super::view::upcoming(g);
    let available: Vec<String> = super::depot_trains(game).into_iter().map(|(id, _)| id).collect();
    json!({"upcoming": upcoming, "discarded": game.depot.discarded.iter().map(card).collect::<Vec<_>>(), "available": available})
}

/// The Union Bank as a pseudo-seat of its owner: its owner, cash, value, shares, certificates, the companies it
/// presides, its once-per-round purchase.
pub fn union_bank(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g71();
    let ub = ub_id();
    let mut certs = Map::new();
    let mut count = Map::new();
    for c in &st.corporations {
        let mut pct = 0;
        let mut n = 0;
        for i in st.shares.shares_of(&ub, c) {
            pct += st.shares.all[i].percent;
            n += 1;
        }
        if n > 0 {
            certs.insert(c.clone(), json!(pct));
            count.insert(c.clone(), json!(n));
        }
    }
    let president: Vec<&String> = st.corporations.iter().filter(|c| st.corps.get(*c).is_some_and(|x| x.owner == ub)).collect();
    let owner = super::ub_owner(game);
    let company = game.g1871_co_idx(crate::g1871::UB_COMPANY).map(|i| {
        let c = &game.companies[i];
        json!({"sym": c.sym, "value": c.value, "closed": c.closed})
    });
    json!({"id": super::UB_ID, "name": "Union Bank", "owner": owner.map(|p| g.site_id(p)),
           "ownerName": owner.map(|p| super::super::menu::player_name(g, g.site_id(p))), "cash": st.ub_cash, "value": game.g1871_ub_value(),
           "certs": certs, "certCount": count, "president": president, "numCerts": game.g1871_num_certs(&ub),
           "boughtThisRound": game.r71().kind == RoundKind::Stock && game.r71().bank_bought, "company": company})
}

/// The PEIR: its owner (the most PEIR shares), its shares (shrinking as its companies float), its cash, the King's
/// Mail, the P companies, closed; its one depot train an operating round.
pub fn peir(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g71();
    let p = crate::g1871::PEIR;
    let ci = game.corp_idx.get(p).copied();
    let cs = st.corps.get(p);
    let sp = cs.map_or(0, |c| st.shares.share_percent_forced(p, c.forced_share_percent));
    let shares: Vec<Value> = st
        .peir_shares
        .iter()
        .filter_map(|id| {
            let i = game.g1871_share_by_id(id)?;
            let s = &st.shares.all[i];
            (!s.deleted).then(|| json!({"id": id, "percent": sp, "owner": super::holder_code(g, &s.owner)}))
        })
        .collect();
    let companies: Vec<Value> = st
        .peir_company_shares
        .iter()
        .map(|(co, share)| {
            let town = st.peir_corporation_shares.iter().find(|(_, s)| s == share).map(|(c, _)| c.clone());
            let c = game.g1871_co_idx(co).map(|i| &game.companies[i]);
            json!({"sym": co, "corp": town, "owner": c.map_or(Value::Null, |c| owner_code(g, &c.owner)), "closed": c.is_some_and(|c| c.closed),
                   "value": c.map(|c| c.value)})
        })
        .collect();
    let km = game.g1871_co_idx(crate::g1871::KM).map(|i| {
        let c = &game.companies[i];
        json!({"sym": c.sym, "revenue": c.revenue, "closed": c.closed})
    });
    let owner = cs.map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
    json!({"owner": if owner == ub_id() { json!(super::UB_ID) } else { json!(owner.player_id().map(|x| g.site_id(x))) },
           "actingPlayer": super::corp_player(game, p).map(|x| g.site_id(x)),
           "sharePercent": sp, "shares": shares, "cash": ci.map(|c| game.corporations[c].cash), "closed": ci.is_some_and(|c| game.corporations[c].closed),
           "kingsMail": km, "companies": companies,
           "boughtTrainThisOR": game.r71().kind == RoundKind::Operating && game.or71().bought_trains.iter().any(|c| c == p),
           "words": "The PEIR operates last, never must buy a train, may buy one depot train an operating round, may pay half; its shares pay ceil(revenue / shares)"})
}

/// The split under way (G1871::Round::Stock's state).
pub fn split_state(g: &SiteGame) -> Value {
    let game = &g.game;
    let r = game.r71();
    if r.kind != RoundKind::Stock || r.split == 0 {
        return Value::Null;
    }
    let state = match r.split {
        SPLIT_PICK_BRANCH => "branch",
        SPLIT_PICK_TOKENS => "tokens",
        SPLIT_PICK_PAR => "par",
        SPLIT_PICK_TRAINS => "trains",
        SPLIT_PICK_MONEY => "money",
        SPLIT_PICK_HUNSLET => "hunslet",
        _ => "none",
    };
    json!({"state": state, "corp": r.split_corporation, "branch": r.split_branch,
           "player": game.g1871_split_player().map(|p| g.site_id(p)), "description": split_description(game)})
}

/// The title's own facts (`Snapshot.g1871`).
pub fn family(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g71();
    let r = game.r71();
    let branches: Vec<Value> = st
        .corporations
        .iter()
        .filter(|c| super::is_branch(game, c))
        .map(|c| json!({"sym": c, "name": super::full_name(game, c), "started": super::ipoed(game, c)}))
        .collect();
    let sl = game.g1871_shortline();
    let reserved: Vec<String> = st
        .shares
        .shares_of(&EntityId::corporation(&sl), &sl)
        .into_iter()
        .filter(|&i| !st.shares.all[i].buyable)
        .map(|i| st.shares.all[i].id())
        .collect();
    let hse = game.g1871_co_idx(crate::g1871::split::HSE).map(|i| {
        let c = &game.companies[i];
        json!({"sym": c.sym, "owner": owner_code(g, &c.owner), "closed": c.closed, "value": c.value, "revenue": c.revenue})
    });
    let piles: Map<String, Value> = st.unsold.iter().filter(|(_, v)| !v.is_empty()).map(|(p, v)| (g.site_id(*p).to_string(), json!(v))).collect();
    let auction = if r.kind == RoundKind::Auction && !game.finished {
        let a = &r.auction;
        json!({"auctioning": a.auctioning, "auctioneer": a.auctioneer.map(|p| g.site_id(p)),
               "bidders": [a.player1.map(|p| g.site_id(p)), a.player2.map(|p| g.site_id(p))], "receiver": a.receiver.map(|p| g.site_id(p)),
               "highBid": a.auctioning.as_deref().and_then(|c| a.highest(c)).map(|(p, price)| json!({"player": g.site_id(p), "price": price})),
               "minBid": a.auctioning.as_deref().map(|c| game.g1871_min_bid(c)), "companiesLeft": a.companies.len()})
    } else {
        Value::Null
    };
    let par_prices: Vec<Value> = st
        .market
        .par_prices
        .iter()
        .filter_map(|&at| st.market.cell(at).map(|c| json!({"price": c.price, "row": c.row, "column": c.column, "type": c.kind().map(|k| k.name()), "id": c.id()})))
        .collect();
    let options: Map<String, Value> =
        crate::g1871::rules::PDF_RULES.iter().map(|(s, _, _)| (s.to_string(), json!(game.g1871_pdf(s)))).collect();
    let mut sell_left = Map::new();
    if r.kind == RoundKind::Stock {
        for c in &st.corporations {
            let sold: i32 = r
                .stock
                .current_actions
                .iter()
                .map(|a| match a {
                    crate::g1871::stock::TurnAct::Sell { corp, percent } if corp == c => *percent,
                    _ => 0,
                })
                .sum();
            if sold > 0 {
                sell_left.insert(c.clone(), json!((crate::title::g1871_data::TURN_SELL_LIMIT - sold).max(0)));
            }
        }
    }
    json!({
        "unionBank": union_bank(g),
        "peir": peir(g),
        "tranches": super::menu::tranches_fact(game),
        "branches": branches,
        "split": split_state(g),
        "reserved": {"corp": sl, "shares": reserved, "words": "The Shortline's last three shares are reserved for the MC, VR and SB exchanges"},
        "hunslet": hse,
        "piles": piles,
        "auction": auction,
        "parPrices": par_prices,
        "mainline": game.g1871_mainline(),
        "shortline": sl,
        "randomCorporation": st.random_corporation,
        "certLimit": game.g1871_cert_limit(),
        "operatingRounds": st.operating_rounds,
        "sellLimit": crate::title::g1871_data::TURN_SELL_LIMIT,
        "sellLeft": sell_left,
        "options": options,
        "gameEndTrigger": st.game_end_trigger.as_ref().map(|(r, t)| json!([r, t])),
    })
}

pub fn snapshot(g: &SiteGame, action_id: i64) -> Value {
    let game = &g.game;
    let finished = game.finished;
    let st = game.g71();
    let mut players: Vec<Map<String, Value>> = Vec::new();
    for p in &game.players {
        let pe = EntityId::player(p.id);
        let mut certs = Map::new();
        let mut count = Map::new();
        for c in &st.corporations {
            let mut pct = 0i32;
            let mut n = 0u32;
            for i in st.shares.shares_of(&pe, c) {
                pct += st.shares.all[i].percent;
                n += 1;
            }
            if n > 0 {
                certs.insert(c.clone(), json!(pct));
                count.insert(c.clone(), json!(n));
            }
        }
        let mut m = Map::new();
        m.insert("numCerts".into(), json!(game.g1871_num_certs(&pe)));
        m.insert("id".into(), json!(g.site_id(p.id)));
        m.insert("cash".into(), json!(p.cash));
        m.insert("value".into(), json!(game.g1871_player_value(p.id)));
        m.insert("certs".into(), Value::Object(certs));
        m.insert("certCount".into(), Value::Object(count));
        m.insert("president".into(), json!([]));
        m.insert("companies".into(), json!(owned_companies(g, &pe)));
        m.insert("pile".into(), json!(st.unsold.get(&p.id).cloned().unwrap_or_default()));
        m.insert("ownsUnionBank".into(), json!(super::ub_owner(game) == Some(p.id)));
        m.insert("bankrupt".into(), json!(p.bankrupt));
        players.push(m);
    }
    let r = game.r71();
    let is_or = r.kind == RoundKind::Operating;
    let cur_pos = if is_or { Some(r.entity_index) } else { None };
    let mut corps = Vec::new();
    for ci in super::members(game) {
        let c = &game.corporations[ci];
        let president = super::corp_president(game, &c.sym);
        let acting = super::corp_player(game, &c.sym).map(|p| g.site_id(p));
        if let Some(pid) = president.filter(|p| *p >= 0).map(|p| g.site_id(p as u32)) {
            if let Some(pm) = players.iter_mut().find(|m| m["id"] == json!(pid)) {
                pm.get_mut("president").unwrap().as_array_mut().unwrap().push(json!(c.sym));
            }
        }
        let Some(cs) = st.corps.get(&c.sym) else { continue };
        let cell = cs.price.and_then(|at| st.market.cell(at));
        let stack = cell.and_then(|x| x.corporations.iter().position(|s| s == &c.sym)).unwrap_or(0);
        let unused: Vec<&crate::entities::Token> = c.tokens.iter().filter(|t| !t.used).collect();
        let ce = EntityId::corporation(&c.sym);
        let treasury: i32 = st.shares.shares_of(&ce, &c.sym).into_iter().filter(|&i| st.shares.all[i].buyable).map(|i| st.shares.all[i].percent).sum();
        let reserved: i32 = st.shares.shares_of(&ce, &c.sym).into_iter().filter(|&i| !st.shares.all[i].buyable).map(|i| st.shares.all[i].percent).sum();
        let pool: i32 = st.shares.shares_of(&EntityId::market(), &c.sym).into_iter().map(|i| st.shares.all[i].percent).sum();
        let ub: i32 = st.shares.percent_of(&ub_id(), &c.sym);
        let operated = is_or && cur_pos.is_some_and(|k| matches!(r.or_entities.iter().position(|s| s == &c.sym), Some(i) if i < k));
        let kind = if c.sym == crate::g1871::PEIR { "peir" } else if super::is_branch(game, &c.sym) { "branch" } else { "major" };
        let mut cm = Map::new();
        cm.insert("sym".into(), json!(c.sym));
        cm.insert("name".into(), json!(cs.full_name));
        cm.insert("type".into(), json!(kind));
        cm.insert("cash".into(), json!(c.cash));
        cm.insert("price".into(), json!(cell.map(|x| x.price)));
        cm.insert("cell".into(), cell.map_or(Value::Null, |x| json!([x.row, x.column])));
        cm.insert("stack".into(), json!(stack));
        cm.insert("par".into(), json!(cs.par.and_then(|at| st.market.cell(at)).map(|x| x.price)));
        cm.insert("ipoed".into(), json!(cs.ipoed));
        cm.insert("floated".into(), json!(game.g1871_floated_now(&c.sym)));
        cm.insert("floatPercent".into(), json!(cs.float_percent));
        cm.insert("toFloat".into(), json!(if cs.ipoed { 0 } else { cs.float_percent }));
        cm.insert("closed".into(), json!(c.closed));
        cm.insert("ipoPct".into(), json!(treasury));
        cm.insert("reservedPct".into(), json!(reserved));
        cm.insert("poolPct".into(), json!(pool));
        cm.insert("unionBankPct".into(), json!(ub));
        cm.insert("president".into(), json!(president.map(|p| if p < 0 { p } else { i64::from(g.site_id(p as u32)) })));
        cm.insert("actingPlayer".into(), json!(acting));
        cm.insert("capitalization".into(), json!(cs.capitalization));
        cm.insert("trains".into(), json!(c.trains.iter().map(|t| json!({"id": t.id, "name": t.name, "obsolete": game.g1871_train_obsolete(&t.id), "ran": t.operated})).collect::<Vec<_>>()));
        cm.insert("tokensLeft".into(), json!(unused.len()));
        cm.insert("nextTokenPrice".into(), json!(unused.first().map(|t| t.price)));
        cm.insert("companies".into(), json!(owned_companies(g, &ce)));
        cm.insert("operated".into(), json!(operated));
        cm.insert("everOperated".into(), json!(cs.operated));
        cm.insert("home".into(), json!(Some(game.g1871_home(&c.sym)).filter(|h| !h.is_empty())));
        cm.insert("lastRun".into(), super::super::view::last_run(g, &c.sym));
        corps.push(Value::Object(cm));
    }
    let companies: Vec<Value> = st
        .companies
        .iter()
        .filter_map(|sym| game.g1871_co_idx(sym).map(|i| &game.companies[i]))
        .map(|m| {
            let owner = if m.closed { Value::Null } else { owner_code(g, &m.owner) };
            json!({"sym": m.sym, "owner": owner, "closed": m.closed, "value": m.value, "revenue": m.revenue})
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
        RoundKind::Operating => (r.or_entities.iter().map(|c| format!("c:{c}")).collect::<Vec<_>>(), r.entity_index as i64),
        _ => (r.entities.iter().map(|p| format!("p:{}", g.site_id(*p))).collect::<Vec<_>>(), r.entity_index as i64),
    };
    let op_order: Vec<String> = if is_or { r.or_entities.clone() } else { Vec::new() };
    let mut out = Map::new();
    if let Some(p) = super::super::view::programs(g) {
        out.insert("programs".into(), p);
    }
    out.insert("actionId".into(), json!(action_id));
    out.insert("round".into(), round_info(g));
    out.insert("stepLabel".into(), if finished { Value::Null } else { json!(step_label(g)) });
    out.insert("phase".into(), json!(game.phase.name));
    out.insert("trainLimit".into(), json!(game.g1871_train_limit()));
    out.insert("bank".into(), json!(game.bank.cash));
    out.insert("activePlayers".into(), json!(if finished { Vec::new() } else { super::site_active_players(g) }));
    out.insert("current".into(), if finished { Value::Null } else { json!(current_holder(g)) });
    out.insert("priority".into(), json!(super::key::priority(g)));
    out.insert("players".into(), Value::Array(players.into_iter().map(Value::Object).collect()));
    out.insert("corps".into(), Value::Array(corps));
    out.insert("companies".into(), Value::Array(companies));
    out.insert("hexes".into(), hex_states(g));
    out.insert("depot".into(), depot(g));
    let bids: Vec<Value> = if r.kind == RoundKind::Auction {
        r.auction
            .auctioning
            .as_deref()
            .map(|c| r.auction.bids_on(c).iter().map(|(p, price)| json!({"player": g.site_id(*p), "company": c, "price": price})).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    out.insert("bids".into(), json!(bids));
    out.insert("auction".into(), json!([]));
    out.insert("finished".into(), json!(finished));
    out.insert("result".into(), result);
    out.insert("endReason".into(), end_reason);
    out.insert("ending".into(), ending(g));
    out.insert("order".into(), json!(order));
    out.insert("orderIndex".into(), json!(order_index));
    out.insert("opOrder".into(), json!(op_order));
    out.insert("waiting".into(), json!([]));
    out.insert("g1871".into(), family(g));
    Value::Object(out)
}

/// Whether the game will end, and when (Ruby `game_ending_description`): the latched trigger.
pub fn ending(g: &SiteGame) -> Value {
    let game = &g.game;
    if game.finished {
        return Value::Null;
    }
    let Some((reason, _timing)) = game.g71().game_end_trigger.clone() else { return Value::Null };
    let text_reason = match reason.as_str() {
        "final_phase" => "Final Phase",
        "bankrupt" => "Bankruptcy",
        _ => "Game end triggered",
    };
    let after = match game.g71().final_turn {
        Some(t) => format!("OR {t}.{}", game.g71().operating_rounds.max(1)),
        None => "the current set".to_string(),
    };
    json!({"when": format!("after {after}"), "why": text_reason.to_lowercase(), "text": format!("{text_reason} : Game Ends at conclusion of {after}")})
}

/// The step's action as the board shows it (adapter.ts ACTION_KEYS plus 1871's).
pub fn action_lite(g: &SiteGame, raw: &Value) -> Value {
    let mut out = super::super::view::action_lite(g, raw);
    if let Some(o) = out.as_object_mut() {
        for k in ["choice", "purchase_for", "purchase_for_type", "borrow_from", "borrow_from_type", "tokener", "variant"] {
            if let Some(v) = raw.get(k).filter(|v| !v.is_null()) {
                o.insert(k.to_string(), v.clone());
            }
        }
    }
    out
}

/// The 2-D market with Ruby's cell types: rows of cells {price, types}, and the zones' words.
fn market(game: &BaseGame) -> (Vec<Value>, Value) {
    let st = game.g71();
    let rows: Vec<Value> = st
        .market
        .rows
        .iter()
        .map(|row| json!(row.iter().map(|c| c.as_ref().map_or(Value::Null, |c| json!({"price": c.price,
            "types": c.types.iter().map(|t| t.name()).collect::<Vec<_>>()}))).collect::<Vec<_>>()))
        .collect();
    let zones = json!({
        "par": {"color": "par", "words": "Par price ($80) for starting a company"},
        "par_1": {"color": "par_1", "words": "Par price ($74), lost when the 5H is bought"},
        "par_2": {"color": "par_2", "words": "Par price ($65), lost when the 3+ is bought"},
        "par_3": {"color": "par_3", "words": "Par price ($58), lost when the 7 is bought"},
        "pays_bonus": {"color": "pays_bonus", "words": "$400: a payout here pays $40 more per share"},
        "movement": "2-D: a payout moves right (up at a row's end), a withhold left (down at column 0), each sale down one row, sold out up one; the PEIR's half pay does not move"
    });
    (rows, zones)
}

/// The engine part of StaticInfo for 1871.
pub fn static_info(g: &SiteGame) -> Value {
    let game = &g.game;
    let title = game.title_def();
    let st = game.g71();
    let players: Vec<Value> = g.players.iter().enumerate().map(|(i, (id, name, bot))| json!({"id": id, "name": name, "bot": bot, "seat": i})).collect();
    let corporations: Vec<Value> = st
        .corporations
        .iter()
        .filter_map(|sym| {
            let c = title.corporations().into_iter().find(|d| d.sym == sym.as_str())?;
            let cs = st.corps.get(sym)?;
            let kind = if sym == crate::g1871::PEIR { "peir" } else if cs.full_name.contains("Branch") { "branch" } else { "major" };
            Some(json!({"sym": c.sym, "name": cs.full_name, "home": Some(c.home_hex).filter(|h| !h.is_empty()), "tokenCount": c.token_prices.len(),
                        "tokenPrices": c.token_prices, "floatPercent": cs.float_percent, "capitalization": cs.capitalization,
                        "sharePercent": if sym == crate::g1871::PEIR { 20 } else { 10 }, "maxOwnership": cs.max_ownership_percent, "type": kind,
                        "shares": c.shares}))
        })
        .collect();
    let companies: Vec<Value> = st
        .companies
        .iter()
        .filter_map(|sym| {
            let i = game.g1871_co_idx(sym)?;
            let c = &game.companies[i];
            let peir = st.peir_companies.contains(sym);
            Some(json!({"sym": c.sym, "name": c.name, "value": c.value, "revenue": c.revenue, "blocks": [], "comesWith": comes_with(game, sym),
                        "peir": peir, "minPrice": game.g1871_company_min_price(sym), "maxPrice": game.g1871_company_max_price(sym)}))
        })
        .collect();
    let (market, zones) = market(game);
    let n = g.players.len() as u8;
    let trains: Vec<Value> = title
        .trains()
        .iter()
        .map(|t| json!({"name": t.name, "distance": t.distance, "price": t.price, "rustsOn": t.rusts_on, "obsoleteOn": t.obsolete_on,
                        "num": if t.count == u32::MAX { 1 } else { t.count }, "unlimited": t.count == u32::MAX || t.name == "D", "events": t.events,
                        "words": super::menu::train_words(t.name)}))
        .collect();
    let phases: Vec<Value> = title
        .phases()
        .iter()
        .map(|p| json!({"name": p.name, "trainLimit": p.train_limit, "tiles": p.tiles, "operatingRounds": p.operating_rounds,
                        "status": p.status, "on": p.on}))
        .collect();
    let hexes: Vec<Value> = game.hexes.iter().map(|h| json!({"id": h.id})).collect();
    json!({
        "gameId": g.meta.get("id").cloned().unwrap_or(Value::Null),
        "title": game.title,
        "description": g.meta.get("description").cloned().unwrap_or(json!("")),
        "status": g.meta.get("status").cloned().unwrap_or(json!("")),
        "layout": "flat",
        "players": players,
        "corporations": corporations,
        "companies": companies,
        "market": market,
        "marketZones": zones,
        "marketType": "2d",
        "hexes": hexes,
        "trainTypes": trains,
        "phases": phases,
        // (the unlimited bank pays the starting cash and the PEIR's $200: Ruby's bank cash at the start, as Opal's
        // StaticInfo gives it)
        "bankStart": -(n as i32) * game.starting_cash - 200,
        "bankUnlimited": true,
        "startingCash": title.starting_cash(n),
        "startingCashNow": game.starting_cash,
        "certLimit": game.g1871_cert_limit(),
        "currency": "$%s",
        "optionalRules": game.optional_rules,
        "ruleOptions": super::rule_options(),
        "marketShareLimit": if game.g1871_pdf("unlimited_pool") { Value::Null } else { json!(crate::title::g1871_data::MARKET_SHARE_LIMIT) },
        "turnSellLimit": crate::title::g1871_data::TURN_SELL_LIMIT,
        "mainline": game.g1871_mainline(),
        "shortline": game.g1871_shortline(),
        "unionBank": {"id": super::UB_ID, "name": "Union Bank", "company": crate::g1871::UB_COMPANY},
        "packKeys": ["corporations.name", "corporations.color", "corporations.textColor", "corporations.logo",
                     "companies.name", "companies.desc", "hexes.x", "hexes.y", "hexes.location", "zones", "description"],
    })
}

/// `ports:last_run` (ports/worker.ts `lastRun`): the operators that have run with their last revenue, and one
/// operator's last routes (with tracks) and the hexes it last laid. Not offered while a run is being chosen.
pub fn last_run_info(g: &SiteGame, sym: Option<&str>) -> Value {
    let offered = !matches!(super::active(&g.game), Some((_, Step::Route | Step::Dividend, _)));
    let mut operators = Vec::new();
    if let Some(rec) = g.game.site.as_ref() {
        for ci in super::members(&g.game) {
            let c = &g.game.corporations[ci];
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
                           "hexes": r.get("hexes"), "revenueStr": r.get("revenue_str"), "track": super::super::track::route_track(g, r)})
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
    let list: Vec<Value> = crate::title::g1871_data::TILES
        .iter()
        .filter(|(_, _, _, _, hidden)| !*hidden)
        .map(|(name, count, _, _, _)| {
            let unlimited = *count == u32::MAX;
            let laid = game.hexes.iter().filter(|h| h.tile.name == *name && crate::g1871::track::tile_laid(&h.tile)).count() as u32;
            json!({"name": name, "left": if unlimited { Value::Null } else { json!(count.saturating_sub(laid)) },
                   "total": if unlimited { Value::Null } else { json!(count) }, "unlimited": unlimited})
        })
        .collect();
    json!({"tiles": list})
}

/// The Spreadsheet's Liquidity column for 1871 (`seat`: the engine's player): cash and what the player's sellable
/// bundles would bring.
pub fn liquidity(g: &SiteGame, seat: u32) -> i32 {
    g.game.g1871_liquidity(&EntityId::player(seat), false)
}

/// The Auto tab's facts for 1871 (Ruby `available_programmed_actions`: ProgramBuyShares, ProgramSharePass; G1871 buys
/// a program's shares from the market, always): the player's programs and the started companies with shares in the
/// market (for "buy until").
pub fn program_info(g: &SiteGame, pid: u32) -> Value {
    let game = &g.game;
    let seat = g.seat(pid);
    let pe = EntityId::player(seat);
    let st = game.g71();
    let mut buyable = Vec::new();
    for c in st.corporations.iter().filter(|c| super::ipoed(game, c)) {
        let market = st.shares.shares_of(&EntityId::market(), c).into_iter().filter(|&i| !st.shares.all[i].president).count();
        if market == 0 {
            continue;
        }
        let sp = st.shares.share_percent(c).max(1);
        let owned = st.shares.percent_of(&pe, c) as f64 / sp as f64;
        buyable.push(json!({"corp": c, "floated": game.g1871_floated_now(c), "toFloat": 0, "ipo": 0, "market": market,
                            "owned": if owned.fract() == 0.0 { json!(owned as i64) } else { json!(owned) }}));
    }
    let mine = super::super::view::programs(g).and_then(|p| p.get(pid.to_string()).cloned()).unwrap_or(json!([]));
    json!({
        "available": ["program_buy_shares", "program_share_pass"],
        "multiple": false,
        "forceUnconditional": false,
        "fromMarketOnly": true,
        "stock": game.r71().kind == RoundKind::Stock,
        "stockName": "Stock Round",
        "ipoName": "Treasury",
        "mine": mine,
        "buyable": buyable,
    })
}

/// The shares a company comes with (Ruby's `shares` ability, companies.rb): RA the Mainline's `mainline_1`, RF its
/// `mainline_2`, ML the Mainline's president's certificate, SL the Shortline's -- the Mainline and the Shortline being
/// the companies the seed drew (G1871#share_by_id). `[{corp, pct, president}]`, as the other titles' StaticInfo.
pub fn comes_with(game: &BaseGame, sym: &str) -> Vec<Value> {
    let abilities = crate::title::g1871_data::COMPANY_ABILITIES.iter().find(|(s, _)| *s == sym).map(|(_, a)| *a).unwrap_or(&[]);
    abilities
        .iter()
        .filter(|a| a.iter().any(|(k, v)| *k == "type" && *v == "shares"))
        .filter_map(|a| a.iter().find(|(k, _)| *k == "shares").map(|(_, v)| *v))
        .filter_map(|id| game.g1871_share_by_id(id))
        .map(|i| {
            let sh = &game.g71().shares.all[i];
            json!({"corp": sh.corp, "pct": sh.percent, "president": sh.president})
        })
        .collect()
}

