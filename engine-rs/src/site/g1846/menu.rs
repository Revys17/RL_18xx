//! 1846's move menu as facts (RawMenu, docs/SITE_ENGINE_RS_1846.md §4.3): what a player may do now, as complete site
//! actions with the numbers the hands need, read off the legal-move generator's **own-only set** (Ruby's set,
//! `CrossPlayerPolicy::RULES`, with the own-only rule applied by `act::cross_player`: no train from another
//! president's corporation, no private or minor another player owns -- the generator's RESTRICTED moves) with **no
//! fallback** to Ruby's set when nothing is left (`deadEnd`, `othersLeftOut`, as 1822's and 1817's). Where the
//! generator holds moves back because Ruby's game would stop after them (the printed rules allow them), they are
//! offered when nothing else is (as the generator does), flagged `heldBack`.
//!
//! Shared facts keep step 1's shapes (`par`, `buy`, `sell`, `turn`, `tileHexes`, `tilePower`, `abilities`, `tokens`,
//! `routes`, `dividend`, `trains`, `trainBuy`, `discard`, `redeem`, `pass`, `programs`, `bankrupt`); 1846's own are
//! new facts the client words: `draft`, `assignments`, `pairedLay`, `buyCompany`, `issue`, `emergencyIssue`,
//! `receivershipBuy` (in `buy`), `deadEnd`, `othersLeftOut`, and every offered move in `moves` (each with its price
//! range), so no decision is ever without an action. Previews are the move applied on a copy (exact by construction);
//! each consequence a move has beyond its own (a forfeited paired lay, the emergency issue's price drop, a
//! bankruptcy's receivership) is spelled out on the move's fact.

use super::super::game::SiteGame;
use super::super::menu::{company_name, player_name};
use super::act::sval;
use crate::actions::Action;
use crate::entities::EntityId;
use crate::g1846::legal::Move;
use crate::g1846::{Ent, RoundKind, Step};
use crate::title::CrossPlayerPolicy;
use serde_json::{json, Map, Value};

fn atype(a: &Value) -> &str {
    a.get("type").and_then(Value::as_str).unwrap_or("")
}

/// One offered move: the generator's move, its wire form in the site's ids, the price range, and whether the
/// generator holds it back (Ruby dead-ends after it; the printed rules allow it).
pub struct Offer {
    pub m: Move,
    pub action: Value,
    pub held: bool,
}

impl Offer {
    fn range(&self) -> Value {
        self.m.price.map_or(Value::Null, |r| json!({"min": r.lo, "max": r.hi, "step": r.step}))
    }
}

/// The site's moves now: (offered, left out by the own-only rule). Offered: Ruby's set without the cross-player
/// moves; where none is left, the held-back moves without the cross-player ones (the generator's RESTRICTED set with
/// no cross-player fallback). Left out: Ruby's cross-player moves.
pub fn offers(g: &mut SiteGame) -> (Vec<Offer>, Vec<Offer>) {
    let (out, held) = super::act::split_moves(g, CrossPlayerPolicy::RULES);
    let mut keep = Vec::new();
    let mut left = Vec::new();
    for (m, w) in out {
        let o = Offer { action: super::to_site(g, &w), m, held: false };
        if super::act::cross_player(&g.game, &o.m) {
            left.push(o);
        } else {
            keep.push(o);
        }
    }
    if keep.is_empty() {
        for (m, w) in held {
            let o = Offer { action: super::to_site(g, &w), m, held: true };
            if super::act::cross_player(&g.game, &o.m) {
                left.push(o);
            } else {
                keep.push(o);
            }
        }
    }
    (keep, left)
}

fn of<'a>(list: &'a [Offer], t: &'a str) -> impl Iterator<Item = &'a Offer> + 'a {
    list.iter().filter(move |o| atype(&o.action) == t)
}

fn corp_name(g: &SiteGame, sym: &str) -> String {
    super::view::corp_name(g, sym)
}

/// The move applied on a copy (previews: exact by construction).
fn after(g: &SiteGame, o: &Offer) -> Option<crate::game::BaseGame> {
    let mut c = g.game.clone_for_search_without_log();
    c.g1846_apply_move(&o.m).ok()?;
    Some(c)
}

fn player_cash(game: &crate::game::BaseGame, seat: u32) -> i32 {
    game.players.iter().find(|p| p.id == seat).map_or(0, |p| p.cash)
}

fn corp_cash(game: &crate::game::BaseGame, sym: &str) -> i32 {
    game.corp_idx.get(sym).map_or(0, |&ci| game.corporations[ci].cash)
}

fn cash_of(game: &crate::game::BaseGame, id: &str) -> i32 {
    match id.parse::<u32>() {
        Ok(p) if game.players.iter().any(|x| x.id == p) => player_cash(game, p),
        _ => corp_cash(game, id),
    }
}

fn player_json(g: &SiteGame, seat: u32) -> Value {
    let site = g.site_id(seat);
    json!({"id": site, "name": player_name(g, site), "cash": player_cash(&g.game, seat)})
}

/// The moves' entity's player (a company's owner or its corporation's president; a player).
fn move_player(game: &crate::game::BaseGame, o: &Offer) -> Option<u32> {
    let e = game.g1846_entity(&sval(o.action.get("entity")));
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
        g.g1846.route_cache = Some((g.engine_count, entity_id.clone(), routes.clone()));
    }
    // the player's own moves (the step's entity and the companies acting beside it; a corporation in receivership's
    // discard: any player's, as Ruby's)
    let receivership_ent = matches!(&ent, Ent::Corp(c) if super::receivership(&g.game, c));
    let mine: Vec<Offer> = all.into_iter().filter(|o| receivership_ent || move_player(&g.game, o) == Some(seat)).collect();
    let (actor, ent_id) = match &ent {
        Ent::Player(p) => {
            let s = g.site_id(*p);
            (json!({"type": "player", "id": s, "name": player_name(g, s)}), json!(s))
        }
        Ent::Corp(c) => {
            let t = if super::is_minor(&g.game, c) { "minor" } else { "corporation" };
            (json!({"type": t, "id": c, "name": corp_name(g, c)}), json!(c))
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
    let kind = g.game.r46().kind;
    if kind == RoundKind::Stock && matches!(ent, Ent::Player(_)) {
        m.insert("programs".into(), json!(["program_buy_shares", "program_share_pass"]));
    }
    let paired = g.game.or46().st_company.clone().filter(|_| kind == RoundKind::Operating && step == Step::SpecialTrack);
    let moves: Vec<Value> = mine
        .iter()
        .map(|o| {
            let mut x = json!({"type": atype(&o.action), "action": o.action, "range": o.range()});
            if o.held {
                x["heldBack"] = json!(true);
            }
            if let Some(pc) = &paired {
                if sval(o.action.get("entity")) != *pc {
                    x["forfeitsPair"] = json!(pc);
                }
            }
            x
        })
        .collect();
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
                        ("train", train_name.clone(), super::corp_owner(&g.game, &from), Some(from))
                    }
                    Action::BuyCompany { company_sym, .. } => {
                        let owner = g.game.g1846_co_idx(company_sym).and_then(|i| g.game.companies[i].owner.player_id());
                        (if g.game.g1846_is_minor(company_sym) { "minor" } else { "company" }, company_sym.clone(), owner, None)
                    }
                    _ => ("other", String::new(), None, None),
                };
                let mut x = json!({"kind": kind, "sym": target, "owner": owner.map(|p| g.site_id(p)), "ownerName": owner.map(|p| player_name(g, g.site_id(p)))});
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
        if let Some(pc) = &paired {
            if sval(p.action.get("entity")) == *pc {
                pass["consequence"] = json!({"words": format!("{} gives up its second tile lay", company_name(g, pc)), "forfeitsPair": pc});
            }
        }
        m.insert("pass".into(), pass);
    }
    match step {
        Step::DraftDistribution => draft_parts(g, seat, &mine, &mut m),
        Step::BuySellParShares => stock_parts(g, seat, &mine, &mut m),
        _ => operating_parts(g, bi, step, &ent, &mine, &mut m),
    }
    if let Some(pc) = paired {
        m.insert("pairedLay".into(), paired_fact(g, &pc, &mine));
    }
    if let Some(o) = of(&mine, "bankrupt").next() {
        m.insert("bankrupt".into(), bankrupt_fact(g, seat, o));
    }
    Value::Object(m)
}

// --------------------------------------------------------------------------------------------------- the draft

/// The blind draft (DraftDistribution): the chooser's offered cards (the top players + 2 of the deck) with their
/// prices, which they can pay for on top of their picks so far, their own picks, and the last company's rule (each
/// pass lowers its price $10; at its floor the next player must take it).
fn draft_parts(g: &SiteGame, seat: u32, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let cash = player_cash(game, seat);
    let committed = game.g1846_draft_committed(seat);
    let offered: Vec<Value> = game
        .g1846_draft_available()
        .iter()
        .map(|c| {
            let blank = game.g1846_draft_blank(c);
            let price = game.g1846_min_bid(c).max(0);
            let action = of(mine, "bid").find(|o| sval(o.action.get("company")) == *c).map(|o| o.action.clone());
            let minor = game.g1846_is_minor(c);
            json!({"sym": c, "name": company_name(g, c), "price": if blank { 0 } else { price }, "value": game.g1846_company_treasury(c),
                   "pass": blank, "minor": minor, "treasury": minor.then(|| game.g1846_company_treasury(c)),
                   "affordable": blank || committed + price <= cash, "action": action})
        })
        .collect();
    let picks: Vec<Value> = game
        .r46()
        .draft
        .choices
        .iter()
        .filter(|(p, _)| *p == seat)
        .flat_map(|(_, v)| v.iter())
        .map(|c| json!({"sym": c, "name": company_name(g, c), "price": if game.g1846_draft_blank(c) { 0 } else { game.g1846_min_bid(c).max(0) }}))
        .collect();
    let last = game.g1846_draft_only_one().then(|| {
        let c = game.r46().draft.companies[0].clone();
        let price = game.g1846_min_bid(&c);
        let floor = game.g1846_min_auction_price(&c);
        let r = game.r46();
        let next = r.entities.get((r.entity_index + 1) % r.entities.len().max(1)).and_then(|s| s.parse::<u32>().ok());
        let pass = of(mine, "pass").next().map(|o| o.action.clone());
        let forces = price - 10 == floor;
        json!({"sym": c, "name": company_name(g, &c), "price": price, "afterPass": price - 10, "floor": floor, "passForcesNext": forces,
               "next": next.map(|p| player_json(g, p)), "passAction": pass,
               "words": if forces {
                   format!("Passing lowers {} to ${}, and {} must then take it", company_name(g, &c), price - 10, next.map(|p| player_name(g, g.site_id(p))).unwrap_or_default())
               } else {
                   format!("Passing lowers {} to ${}", company_name(g, &c), price - 10)
               }})
    });
    m.insert(
        "draft".into(),
        json!({"offered": offered, "mine": picks, "committed": committed, "cash": cash, "deckSize": game.r46().draft.companies.len(),
               "drawSize": game.r46().draft.draw_size, "lastCompany": last, "blind": true}),
    );
}

// --------------------------------------------------------------------------------------------- the stock round

fn stock_parts(g: &mut SiteGame, seat: u32, mine: &[Offer], m: &mut Map<String, Value>) {
    let pid = g.site_id(seat);
    let game = &g.game;
    let cash = player_cash(game, seat);
    // par: each corporation not yet parred, the par prices the president's certificate (20%) can be paid at
    let mut pars: Vec<(String, Vec<Value>)> = Vec::new();
    for o in of(mine, "par") {
        let Action::Par { corporation_sym, share_price, .. } = &o.m.action else { continue };
        let x = json!({"price": share_price, "cost": share_price * 2, "action": o.action});
        match pars.iter_mut().find(|p| p.0 == *corporation_sym) {
            Some(p) => p.1.push(x),
            None => pars.push((corporation_sym.clone(), vec![x])),
        }
    }
    if !pars.is_empty() {
        let list: Vec<Value> = pars
            .into_iter()
            .map(|(c, prices)| {
                let home = game.title_def().corporations().iter().find(|d| d.sym == c.as_str()).map(|d| d.home_hex);
                let subsidy = (c == crate::g1846::stock::IC).then_some("IC receives its par price as a subsidy");
                json!({"corp": c, "name": corp_name(g, &c), "cash": cash, "floatPercent": 20, "presPercent": 20, "sharePercent": 10,
                       "home": home, "subsidy": subsidy, "prices": prices})
            })
            .collect();
        m.insert("par".into(), json!(list));
    }
    // buys: the treasury's (at the market price) or the market's; a corporation in receivership's president's
    // certificate from the market, charged as 10% (G1846's BuySellParShares)
    let buys: Vec<Value> = of(mine, "buy_shares")
        .filter_map(|o| {
            let Action::BuyShares { corporation_sym, percent, .. } = &o.m.action else { return None };
            let id = o.m.shares.first()?;
            let idx: u32 = id.rsplit_once('_')?.1.parse().ok()?;
            let share = g.game.g1846_share(corporation_sym, idx)?;
            let market = share.owner.is_market();
            let pres_cert = share.president;
            let a = after(g, o);
            let price = a.as_ref().map_or(0, |a| cash - player_cash(a, seat));
            let recv = pres_cert && g.game.g1846_receivership(corporation_sym);
            let becomes_president = a.as_ref().is_some_and(|a| a.g1846_corp_owner(corporation_sym) == EntityId::player(seat))
                && g.game.g1846_corp_owner(corporation_sym) != EntityId::player(seat);
            let mut x = json!({"corp": corporation_sym, "kind": if market { "market" } else { "Treasury" }, "percent": percent, "price": price,
                               "floats": false, "presidentsCert": pres_cert, "becomesPresident": becomes_president, "action": o.action});
            if recv {
                x["receivership"] = json!({"chargedAs": 10, "words": format!("{corporation_sym} is in receivership: its president's certificate is bought as a 10% share, and you become its president")});
            }
            if o.held {
                x["heldBack"] = json!(true);
            }
            Some(x)
        })
        .collect();
    if !buys.is_empty() {
        m.insert("buy".into(), json!(buys));
    }
    let sells = sell_list(g, mine);
    if !sells.is_empty() {
        m.insert("sell".into(), json!(sells));
    }
    // the turn so far (Ruby's round.current_actions)
    let mut bought = Vec::new();
    let mut sold = Vec::new();
    for a in &g.turn_actions {
        if a.get("entity").and_then(Value::as_u64) != Some(pid as u64) {
            continue;
        }
        let corp = || a.get("corporation").and_then(Value::as_str).map(str::to_string).or_else(|| {
            a.get("shares").and_then(Value::as_array).and_then(|v| v.first()).and_then(Value::as_str).and_then(|x| x.rsplit_once('_').map(|y| y.0.to_string()))
        });
        match atype(a) {
            "buy_shares" => bought.push(json!({"corp": corp(), "what": "share"})),
            "par" => bought.push(json!({"corp": corp(), "what": "par"})),
            "sell_shares" => sold.push(json!({"corp": corp(), "pct": a.get("percent")})),
            _ => {}
        }
    }
    let must_sell = g.game.g1846_must_sell(seat);
    m.insert(
        "turn".into(),
        json!({"bought": bought, "sold": sold, "mustSell": if must_sell { json!({"kind": "certs"}) } else { Value::Null },
               "certs": g.game.g1846_num_certs(seat), "certLimit": g.game.cert_limit, "didBuy": g.game.g1846_bought(), "multiOnlyMarket": false,
               "sellBeforeBuy": true}),
    );
}

/// The sales offered (a player's) with their previews: the price received, the price move (only a president's sale
/// moves it, one step a sale: `:left_block_pres`), what is left, the presidency.
fn sell_list(g: &SiteGame, mine: &[Offer]) -> Vec<Value> {
    let game = &g.game;
    of(mine, "sell_shares")
        .filter(|o| o.action.get("entity_type").and_then(Value::as_str) == Some("player"))
        .filter_map(|o| {
            let Action::SellShares { corporation_sym, percent, entity_id, .. } = &o.m.action else { return None };
            let seat: u32 = entity_id.parse().ok()?;
            let a = after(g, o)?;
            let price = player_cash(&a, seat) - player_cash(game, seat);
            let me = EntityId::player(seat);
            let pres_before = game.g1846_corp_owner(corporation_sym);
            let pres_after = a.g1846_corp_owner(corporation_sym);
            let pres = if pres_before != me {
                json!({"kind": "none"})
            } else if pres_after == pres_before {
                json!({"kind": "keep", "tie": [], "next": 0})
            } else if pres_after.is_market() {
                json!({"kind": "receivership", "words": format!("{corporation_sym} enters receivership: its president's certificate goes to the market")})
            } else {
                let to = pres_after.player_id().unwrap_or(0);
                json!({"kind": "pass", "to": {"id": g.site_id(to), "name": player_name(g, g.site_id(to)), "pct": a.g1846_percent_of(&EntityId::player(to), corporation_sym)}})
            };
            let cell = |x: &crate::game::BaseGame| x.g46().corps.get(corporation_sym).and_then(|c| c.price).map(|at| json!([at.0, at.1]));
            let closes = a.g1846_closed(corporation_sym) && !game.g1846_closed(corporation_sym);
            let sale = json!({"priceFrom": game.g1846_price(corporation_sym), "priceTo": a.g1846_price(corporation_sym),
                              "left": a.g1846_percent_of(&me, corporation_sym), "cellFrom": cell(game), "cellTo": cell(&a), "pres": pres,
                              "closes": closes});
            let mut x = json!({"corp": corporation_sym, "percent": percent, "price": price, "sale": sale, "action": o.action});
            if o.held {
                x["heldBack"] = json!(true);
                x["words"] = json!(if closes { format!("{corporation_sym} reaches the close cell and closes") } else { "The printed rules allow this sale; Ruby's game would stop after it".to_string() });
            }
            Some(x)
        })
        .collect()
}

// ------------------------------------------------------------------------------------------ the operating round

/// The privates' assignments (the Steamboat at the OR's start or for its corporation, the Meat Packing Company,
/// Boomtown): each target with the bonus it gives, the current assignments, the skip.
fn assign_parts(g: &SiteGame, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let st = game.g46();
    let mut by_company: Vec<(String, Vec<Value>)> = Vec::new();
    for o in of(mine, "assign") {
        let co = sval(o.action.get("entity"));
        let target = sval(o.action.get("target"));
        let tt = sval(o.action.get("target_type"));
        let bonus = match (co.as_str(), tt.as_str()) {
            (crate::g1846::stock::STEAMBOAT, "hex") => {
                let ports = st.icons.get(&target).map_or(0, |v| v.iter().filter(|x| x.as_str() == "port").count());
                format!("+$20 per port icon ({ports}) for the corporation it is assigned to, when it runs to {target}")
            }
            (crate::g1846::stock::STEAMBOAT, _) => format!("{target} earns the Steamboat's port bonus at its hex"),
            (crate::g1846::operating::MPC, _) => format!("+$30 when it runs to {target}"),
            (crate::g1846::operating::BOOMTOWN, _) => format!("+$20 when it runs to {target}"),
            _ => String::new(),
        };
        let name = if tt == "hex" { super::super::view::preprinted_name(game, &target) } else { corp_name(g, &target) };
        let x = json!({"kind": if tt == "hex" { "hex" } else if game.g1846_is_minor(&target) { "minor" } else { "corporation" },
                       "target": target, "name": name, "bonus": bonus, "action": o.action});
        match by_company.iter_mut().find(|c| c.0 == co) {
            Some(c) => c.1.push(x),
            None => by_company.push((co, vec![x])),
        }
    }
    if by_company.is_empty() {
        return;
    }
    let list: Vec<Value> = by_company
        .into_iter()
        .map(|(co, targets)| {
            let hex = st.hex_assign.iter().find(|(_, v)| v.contains(&co)).map(|(h, _)| h.clone());
            let corp = st.corp_assign.iter().find(|(_, v)| v.contains(&co)).map(|(c, _)| c.clone());
            let skip = of(mine, "pass").find(|o| sval(o.action.get("entity")) == co).map(|o| o.action.clone());
            let owner = game.g1846_co_idx(&co).and_then(|i| {
                let o = &game.companies[i].owner;
                o.player_id().map(|p| format!("p:{}", g.site_id(p))).or_else(|| o.corp_sym().map(|c| format!("c:{c}")))
            });
            json!({"company": co, "name": company_name(g, &co), "owner": owner, "orStart": co == crate::g1846::stock::STEAMBOAT && game.g1846_blocking_for_steamboat(),
                   "current": {"hex": hex, "corp": corp}, "targets": targets, "skip": skip})
        })
        .collect();
    m.insert("assignments".into(), json!(list));
}

/// A company between its two lays (MC, O&I, Little Miami: `must_lay_together`): its second lays, its pass, and the
/// forfeit (any other entity's move forfeits the second lay: G1846#preprocess_action).
fn paired_fact(g: &SiteGame, co: &str, mine: &[Offer]) -> Value {
    let game = &g.game;
    let hexes: Vec<String> = of(mine, "lay_tile").filter(|o| sval(o.action.get("entity")) == co).map(|o| sval(o.action.get("hex"))).fold(Vec::new(), |mut v, h| {
        if !v.contains(&h) {
            v.push(h);
        }
        v
    });
    let corp = game.g1846_company_corp(co);
    let others = mine.iter().filter(|o| sval(o.action.get("entity")) != co && atype(&o.action) != "pass").count();
    json!({"company": co, "name": company_name(g, co), "corp": corp, "hexes": hexes,
           "pass": of(mine, "pass").find(|o| sval(o.action.get("entity")) == co).map(|o| o.action.clone()),
           "othersForfeit": others > 0,
           "words": format!("{} has a second tile lay due; any other move forfeits it", company_name(g, co))})
}

fn operating_parts(g: &mut SiteGame, bi: usize, step: Step, ent: &Ent, mine: &[Offer], m: &mut Map<String, Value>) {
    let corp = match ent {
        Ent::Corp(c) => c.clone(),
        Ent::Company(c) => g.game.g1846_company_corp(c).unwrap_or_default(),
        Ent::Player(_) => g.game.g1846_or_entity().unwrap_or_default(),
    };
    let _ = bi;
    assign_parts(g, mine, m);
    // track: the corporation's lays ($20 each at least, the terrain beyond it) and its companies' (LSL, MC, O&I,
    // Little Miami)
    let lays: Vec<&Offer> = of(mine, "lay_tile").collect();
    if !lays.is_empty() {
        let mut hexes: Vec<String> = Vec::new();
        let mut by_company: Vec<(String, Vec<String>)> = Vec::new();
        for o in &lays {
            let hex = sval(o.action.get("hex"));
            let e = sval(o.action.get("entity"));
            if o.action.get("entity_type").and_then(Value::as_str) == Some("company") {
                match by_company.iter_mut().find(|x| x.0 == e) {
                    Some(x) => {
                        if !x.1.contains(&hex) {
                            x.1.push(hex);
                        }
                    }
                    None => by_company.push((e, vec![hex])),
                }
            } else if !hexes.contains(&hex) {
                hexes.push(hex);
            }
        }
        m.insert("tileHexes".into(), json!(hexes));
        if !by_company.is_empty() {
            let game = &g.game;
            let ab: Vec<Value> = by_company
                .into_iter()
                .map(|(co, hexes)| {
                    let pair = matches!(co.as_str(), crate::g1846::operating::MC | crate::g1846::operating::OI | crate::g1846::operating::LM);
                    let desc = match co.as_str() {
                        crate::g1846::operating::LSL => "A free green upgrade of D14 or E17".to_string(),
                        crate::g1846::operating::LM => "Two lays in H12 and G13, $20 off each; they must newly connect the two hexes".to_string(),
                        _ if pair => format!("Two free yellow tiles laid together on {}, no connection needed", hexes.join(", ")),
                        _ => String::new(),
                    };
                    json!({"company": co, "name": company_name(g, &co), "owner": corp, "hexes": hexes, "teleport": false, "extra": true,
                           "pair": pair, "desc": desc, "paired": game.or46().st_company.as_deref() == Some(co.as_str())})
                })
                .collect();
            m.insert("abilities".into(), json!(ab));
        }
        if let Some(_ci) = g.game.corp_idx.get(corp.as_str()) {
            m.insert("tilePower".into(), json!(g.game.g1846_track_buying_power(&corp)));
            m.insert("layCost".into(), json!({"min": g.game.fam46().tile_cost, "words": "Every lay costs at least $20 (the terrain's cost if more, less the Tunnel Blasting Company's $20 on mountains)"}));
        }
    }
    // lays the rules allow but the treasury can't pay for (Ruby's tile selector shows them, its process refuses them):
    // a hex where no lay is affordable is said in the hand with the words why (`tileDear`: the cheapest lay's), the
    // dear rotations of a ringed hex are greyed in the tile picker (`dear_tile_options`); as the 1822 family's
    let dear_list = dear_lays_besides(g, mine);
    if !dear_list.is_empty() {
        let ringed: Vec<String> =
            m.get("tileHexes").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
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
            let list: Vec<Value> = dear
                .into_iter()
                .map(|(hex, cost, d)| json!({"hex": hex, "cost": cost, "terrain": [], "why": d["why"], "cash": d["cash"]}))
                .collect();
            m.insert("tileDear".into(), json!(list));
            m.entry("tileHexes").or_insert_with(|| json!([]));
        }
    }
    // stations: the corporation's (a reserved or teleport city among them), C&WI's extra one in Chicago
    let toks: Vec<Value> = of(mine, "place_token")
        .filter_map(|o| {
            let Action::PlaceToken { hex_id, city_index, entity_id } = &o.m.action else { return None };
            let hex = g.game.g1846_resolve_hex(hex_id).unwrap_or(hex_id.clone());
            let cities = g.game.hex_ref(&hex).map_or(1, |h| h.tile.cities.len());
            let via_company = g.game.g1846_co_idx(entity_id).is_some() && !g.game.corp_idx.contains_key(entity_id.as_str());
            let payer = if via_company { g.game.g1846_company_corp(entity_id).unwrap_or_default() } else { entity_id.clone() };
            let price = after(g, o).map_or(0, |a| corp_cash(&g.game, &payer) - corp_cash(&a, &payer));
            let reserved = g
                .game
                .g46()
                .city_reservations
                .get(&crate::g1846::tokens::res_key(&hex, *city_index as usize))
                .is_some_and(|v| v.iter().any(|r| r.as_deref() == Some(payer.as_str()) || r.as_deref() == Some(entity_id.as_str())));
            let mut x = json!({"hex": hex, "city": city_index, "cities": cities, "price": price, "home": false, "reserved": reserved, "action": o.action});
            // a corporation's own reserved station (PRR's E11, B&O's H12: $40 connected, a teleport dearer while the
            // reservation holds, until phase IV)
            let st = g.game.g46();
            let ab = g.game.fam46().corporation_abilities_of(&payer).iter().enumerate().find(|(i, a)| {
                a.kind == "token" && a.hexes.contains(&hex.as_str()) && !st.removed_abilities.iter().any(|(e, j)| *e == payer && j == i)
            });
            if let Some((_, a)) = ab {
                let teleport = a.teleport_price.is_some_and(|t| price == t as i32);
                x["special"] = json!({"words": a.description, "price": a.price, "teleportPrice": a.teleport_price, "teleport": teleport});
            }
            if via_company {
                x["via"] = json!(entity_id);
                x["tokener"] = json!(payer);
            }
            Some(x)
        })
        .collect();
    if !toks.is_empty() {
        m.insert("tokens".into(), json!(toks));
    }
    // a private or minor bought into the corporation ($1 .. face, the president's own; phases I and II)
    let buys: Vec<Value> = of(mine, "buy_company")
        .filter_map(|o| {
            let Action::BuyCompany { company_sym, .. } = &o.m.action else { return None };
            let game = &g.game;
            let value = game.g1846_co_idx(company_sym).map_or(0, |i| game.companies[i].value);
            let minor = game.g1846_is_minor(company_sym);
            let transfer = minor.then(|| {
                let ci = game.corp_idx.get(company_sym.as_str()).copied();
                let cash = ci.map_or(0, |ci| game.corporations[ci].cash);
                let home = game.title_def().corporations().iter().find(|d| d.sym == company_sym.as_str()).map(|d| d.home_hex.to_string()).unwrap_or_default();
                let has_token_there = game.hex_ref(&home).is_some_and(|h| h.tile.cities.iter().any(|c| c.tokens.iter().flatten().any(|t| t.corporation_id == corp)));
                let room = game.g1846_room(&corp);
                let ran = ci.is_some_and(|ci| game.corporations[ci].trains.iter().any(|t| t.operated));
                json!({"cash": cash, "train": "2", "trainRan": ran, "token": if has_token_there { Value::Null } else { json!(home) },
                       "words": format!("{} brings its ${cash}, its 2-train{} and {}", company_name(g, company_sym),
                                        if ran { " (already run this round)".to_string() } else { format!(" (it runs for {corp} from the next operating round: 1846 rules 6.93)") },
                                        if has_token_there { "no station (the corporation is there already: the minor's is removed)".to_string() } else { format!("its station on {home}") }),
                       "trainRoom": room,
                       "roomWords": if room { Value::Null } else { json!("No room for the minor's train: the purchase is refused (Cannot buy minor because train tight)") }})
            });
            let r = o.m.price?;
            Some(json!({"sym": company_sym, "name": company_name(g, company_sym), "value": value, "min": r.lo, "max": r.hi, "minor": minor,
                        "transfer": transfer, "action": o.action, "range": o.range()}))
        })
        .collect();
    if !buys.is_empty() {
        let blocking = step == Step::BuyCompanyBlocks;
        m.insert(
            "buyCompany".into(),
            json!({"corp": corp, "cash": corp_cash(&g.game, &corp), "offers": buys, "blocking": blocking,
                   "window": "Privates may be bought in phases I and II, for $1 up to their face value"}),
        );
    }
    // issue (one step left) / redeem (one step right), before dividends
    if step != Step::BuyTrain {
        let issue: Vec<Value> = of(mine, "sell_shares")
            .filter(|o| sval(o.action.get("entity")) == corp)
            .map(|o| share_move_fact(g, &corp, o, true))
            .collect();
        if !issue.is_empty() {
            m.insert("issue".into(), json!(issue));
        }
        let redeem: Vec<Value> = of(mine, "buy_shares")
            .filter(|o| sval(o.action.get("entity")) == corp)
            .map(|o| share_move_fact(g, &corp, o, false))
            .collect();
        if !redeem.is_empty() {
            m.insert("redeem".into(), json!(redeem));
        }
        if let Some(t) = issue_timing(g, &corp, !issue.is_empty() || !redeem.is_empty()) {
            m.insert("issueTiming".into(), t);
        }
    }
    match step {
        Step::Route => {
            if of(mine, "run_routes").next().is_some() {
                m.insert("routes".into(), json!({"pending": true, "routerOnly": true, "bonuses": route_bonuses(g, &corp)}));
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
            let ei: Vec<Value> = of(mine, "sell_shares")
                .filter(|o| sval(o.action.get("entity")) == corp)
                .map(|o| {
                    let mut x = share_move_fact(g, &corp, o, true);
                    x["words"] = json!("An emergency issue: the bundle is priced one step left per share and one more, once a turn; the president may not contribute while the corporation can issue");
                    x
                })
                .collect();
            if !ei.is_empty() {
                m.insert("emergencyIssue".into(), json!(ei));
            }
            let sells = sell_list(g, mine);
            if !sells.is_empty() {
                m.insert("sell".into(), json!(sells));
                let owed = g.game.g1846_min_depot_price() - g.game.g1846_train_buying_power(&corp);
                m.insert("mustSell".into(), json!({"kind": "train", "owed": owed.max(0), "corp": corp, "sell": m.get("sell").cloned().unwrap_or(json!([]))}));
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

/// An issue or a redemption (or an emergency issue): the shares, the cash moved, the price move.
fn share_move_fact(g: &SiteGame, corp: &str, o: &Offer, issue: bool) -> Value {
    let a = after(g, o);
    let moved = a.as_ref().map_or(0, |a| corp_cash(a, corp) - corp_cash(&g.game, corp));
    let n = o.m.shares.len();
    let pct = match &o.m.action {
        Action::SellShares { percent, .. } | Action::BuyShares { percent, .. } => *percent as i32,
        _ => 0,
    };
    json!({"corp": corp, "shares": n, "percent": pct, if issue { "receives" } else { "price" }: moved.abs(), "sharePrice": o.m.share_price,
           "priceFrom": g.game.g1846_price(corp), "priceTo": a.as_ref().and_then(|a| a.g1846_price(corp)), "action": o.action})
}

/// The bonuses the corporation's run can earn (G1846#revenue_for): the assignments it carries, the Mail Contract,
/// the E/W bonus.
fn route_bonuses(g: &SiteGame, corp: &str) -> Value {
    let game = &g.game;
    let st = game.g46();
    let assigned: Vec<Value> = st
        .corp_assign
        .get(corp)
        .into_iter()
        .flatten()
        .map(|co| {
            let hex = st.hex_assign.iter().find(|(_, v)| v.contains(co)).map(|(h, _)| h.clone());
            json!({"company": co, "name": company_name(g, co), "hex": hex})
        })
        .collect();
    json!({"assigned": assigned, "mail": game.g1846_has_mail(corp), "eastWest": true})
}

/// What a dividend does, on a copy: revenue, per share, to the treasury, each holder's, the price move.
fn dividend_preview(g: &SiteGame, corp: &str, o: &Offer) -> Value {
    let game = &g.game;
    let Some(a) = after(g, o) else { return Value::Null };
    let revenue = game.g1846_total_revenue();
    let players: Vec<Value> = game
        .players
        .iter()
        .filter_map(|p| {
            let after_cash = a.players.iter().find(|x| x.id == p.id).map_or(p.cash, |x| x.cash);
            (after_cash != p.cash).then(|| json!({"id": g.site_id(p.id), "amount": after_cash - p.cash}))
        })
        .collect();
    let withheld = match sval(o.action.get("kind")).as_str() {
        "payout" => 0,
        "half" => (revenue / 20) * 10,
        _ => revenue,
    };
    let per = (revenue - withheld) / 10;
    json!({"kind": sval(o.action.get("kind")), "revenue": revenue, "perShare": per, "toTreasury": corp_cash(&a, corp) - corp_cash(game, corp),
           "players": players, "priceFrom": game.g1846_price(corp), "priceTo": a.g1846_price(corp)})
}

/// The depot's trains and the train purchase's facts: each depot train in each variant the variant rules allow, the
/// same president's corporations' trains (an open price), the buying power, whether it must buy.
fn train_parts(g: &mut SiteGame, corp: &str, mine: &[Offer]) -> (Value, Value) {
    let game = &g.game;
    let Some(&ci) = game.corp_idx.get(corp) else { return (json!([]), Value::Null) };
    let cash = game.corporations[ci].cash;
    let pres = super::corp_owner(game, corp);
    let pres_cash = pres.map_or(0, |p| player_cash(game, p));
    let bp = game.g1846_train_buying_power(corp);
    let must = game.g1846_must_buy_train(corp);
    let mut trains = Vec::new();
    let mut others = Vec::new();
    for o in of(mine, "buy_train") {
        let Action::BuyTrain { train_name, price, variant, .. } = &o.m.action else { continue };
        let (name, owner) = super::act::train_info(g, train_name);
        if owner == "depot" {
            let shown = variant.clone().unwrap_or(name.clone());
            trains.push(json!({"train": train_name, "name": shown, "variant": variant, "base": name, "price": price,
                               "discarded": game.depot.discarded.iter().any(|t| &t.id == train_name),
                               "short": (price - cash).max(0), "mayContribute": must && *price > cash, "presCash": pres_cash, "action": o.action}));
        } else {
            let owner_p = super::corp_owner(game, &owner);
            let (min, max) = o.m.price.map_or((*price, *price), |r| (r.lo, r.hi));
            others.push(json!({"train": train_name, "name": name, "variant": variant, "count": 1, "from": owner, "owner": owner_p.map(|p| g.site_id(p)),
                               "ownerName": owner_p.map(|p| player_name(g, g.site_id(p))), "min": min, "max": max,
                               "action": o.action, "range": o.range()}));
        }
    }
    let can_issue = of(mine, "sell_shares").any(|o| sval(o.action.get("entity")) == corp);
    let buy = json!({"corp": corp, "cash": cash, "buyingPower": bp, "mustBuy": must, "presidentMayContribute": must && !can_issue,
                     "president": pres.map(|p| player_json(g, p)), "others": others, "exchanges": [], "sell": [],
                     "canIssue": can_issue, "emergencyIssued": game.or46().emergency_issued,
                     "variantRule": "Only the cheaper variant when the president's money can't reach the dearer",
                     "presidentSold": game.or46().last_share_sold_price.is_some(),
                     "othersWords": "Once the president has sold shares to raise money, no train from another corporation (EBUY_FROM_OTHERS :never)"});
    (json!(trains), buy)
}

/// Bankruptcy (G1846::Step::Bankrupt, offered while BuyTrain blocks and the president can't raise the cheapest
/// train): what it does, on a copy -- the player's shares sold or dumped into the pool, each corporation they
/// preside that enters receivership or passes to another player, their minors and privates closed, their cash to the
/// corporation.
fn bankrupt_fact(g: &SiteGame, seat: u32, o: &Offer) -> Value {
    let game = &g.game;
    let a = after(g, o);
    let me = EntityId::player(seat);
    let mut receivership = Vec::new();
    let mut passes = Vec::new();
    if let Some(a) = &a {
        for c in &game.g46().corporations {
            if game.g1846_corp_owner(c) != me {
                continue;
            }
            let o1 = a.g1846_corp_owner(c);
            if o1.is_market() {
                receivership.push(json!(c));
            } else if let Some(p) = o1.player_id() {
                passes.push(json!({"corp": c, "to": g.site_id(p), "name": player_name(g, g.site_id(p))}));
            }
        }
    }
    let minors: Vec<&String> = game.g46().minors.iter().filter(|m| game.corp_idx.get(m.as_str()).is_some_and(|&ci| game.corporations[ci].owner_id == me && !game.corporations[ci].closed)).collect();
    // the minors' own company cards close with their minors; the privates go to the bank, inert until phase III (the
    // designer's ruling, §15)
    let (minor_cards, privates): (Vec<String>, Vec<String>) =
        super::view::owned_companies(g, &me).into_iter().partition(|c| game.g1846_is_minor(c));
    // (a minor's card is the minor itself, named in `minorsClosed`)
    let minor_cards: Vec<String> = minor_cards.into_iter().filter(|c| !minors.iter().any(|m| *m == c)).collect();
    let ends = a.as_ref().is_some_and(|a| a.finished);
    let mut words = vec![format!("{} goes bankrupt: their shares are sold, the rest go to the market", player_name(g, g.site_id(seat)))];
    if !receivership.is_empty() {
        words.push(format!("{} enter{} receivership", receivership.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", "), if receivership.len() == 1 { "s" } else { "" }));
    }
    if !minors.is_empty() {
        words.push("their minors close".into());
    }
    if !privates.is_empty() {
        words.push(format!(
            "their privates ({}) go to the bank, inert until phase III removes them (they pay nothing; their blocks and assignments stay)",
            privates.iter().map(|c| company_name(g, c)).collect::<Vec<_>>().join(", ")
        ));
    }
    if ends {
        words.push("the game ends".into());
    }
    json!({"action": o.action, "player": player_name(g, g.site_id(seat)), "cash": player_cash(game, seat), "receivership": receivership,
           "presidencies": passes, "minorsClosed": minors, "companiesClosed": minor_cards, "companiesToBank": privates, "endsGame": ends,
           "words": words.join("; ")})
}

/// The tile lays on a hex for the operating corporation or one of its companies (`via`): each tile (Ruby's instance) in
/// each rotation, with its cost and action.
pub fn tile_options(g: &mut SiteGame, hex: &str, via: Option<&str>) -> Result<Value, String> {
    let (mine, _) = offers(g);
    let mut out = Vec::new();
    for o in of(&mine, "lay_tile") {
        if sval(o.action.get("hex")) != hex {
            continue;
        }
        let is_company = o.action.get("entity_type").and_then(Value::as_str) == Some("company");
        match via {
            Some(c) if !(is_company && sval(o.action.get("entity")) == c) => continue,
            None if is_company => continue,
            _ => {}
        }
        let id = sval(o.action.get("tile"));
        let name = id.rsplit_once('-').map_or(id.clone(), |x| x.0.to_string());
        let payer = g.operator_of(&sval(o.action.get("entity")));
        let cost = after(g, o).map_or(0, |a| cash_of(&g.game, &payer) - cash_of(&a, &payer));
        out.push(json!({"tile": id, "name": name, "color": tile_color(g, &name), "rotation": o.action.get("rotation"), "cost": cost,
                        "terrain": [], "action": o.action}));
    }
    Ok(json!(out))
}

/// A tile's colour by its name ("yellow", "green", ...), as the shared `tile_options` gives it.
fn tile_color(g: &SiteGame, name: &str) -> String {
    g.game.tile_catalog.get(name).map(|t| format!("{:?}", t.color).to_lowercase()).unwrap_or_default()
}

/// The lays the rules allow the operating corporation or minor in its TrackAndToken step but its treasury can't pay
/// for now (Ruby's tile selector shows them and its process refuses them: "MS has 40 and cannot spend 60"): each with
/// the hex, the tile and rotation, the lay's cost and the words why. Found as the generator's own lays of the
/// operator (not its companies') with the treasury made deep (`g1846_legal_moves_with` on a copy), less the lays
/// offered now; the cost is the copy's spend on the lay (G1846#upgrade_cost: at least $20, the terrain's cost if more,
/// less the Tunnel Blasting Company's discount; a costed border's too). Only while Ruby's step offers the operator a
/// lay at all (`lay_tile` among its actions: its track buying power at least $20, a lay left): a treasury under $20
/// has no tile selector in Ruby either. Nothing is changed.
pub fn dear_lays(g: &mut SiteGame) -> Vec<Value> {
    if dear_operator(g).is_none() {
        return Vec::new();
    }
    let (mine, _) = offers(g);
    dear_lays_besides(g, &mine)
}

/// The operator that may lay track now in Ruby's terms (`lay_tile` among TrackAndToken's actions for it).
fn dear_operator(g: &SiteGame) -> Option<String> {
    let game = &g.game;
    if game.finished || game.r46().kind != RoundKind::Operating {
        return None;
    }
    let corp = game.g1846_or_entity()?;
    game.g1846_tt_actions(&Ent::Corp(corp.clone())).contains(&"lay_tile").then_some(corp)
}

/// `dear_lays` with the moves offered now given (the menu's): the operator's candidate lays on a copy whose treasury
/// is deep (the generator's own candidates, `g1846_gen_or`, the TrackAndToken lays of the operator), less those
/// offered now, each applied on a fresh copy of the deep one (the generator's own check, and the lay's cost).
fn dear_lays_besides(g: &SiteGame, mine: &[Offer]) -> Vec<Value> {
    let Some(corp) = dear_operator(g) else { return Vec::new() };
    let game = &g.game;
    let Some(&ci) = game.corp_idx.get(corp.as_str()) else { return Vec::new() };
    let cash = game.corporations[ci].cash;
    let own = |m: &Move| matches!(&m.action, Action::LayTile { entity_id, .. } if *entity_id == corp);
    let key = |m: &Move| match &m.action {
        Action::LayTile { hex_id, tile_id, rotation, .. } => Some((hex_id.clone(), tile_id.clone(), *rotation)),
        _ => None,
    };
    let now: std::collections::HashSet<(String, String, u8)> = mine.iter().map(|o| &o.m).filter(|m| own(m)).filter_map(key).collect();
    const DEEP: i32 = 1_000_000;
    let mut rich = game.clone_for_search_without_log();
    rich.corporations[ci].cash += DEEP;
    let Some(bi) = rich.g1846_active_step() else { return Vec::new() };
    let Some(ent) = rich.g1846_step_current_entity(bi) else { return Vec::new() };
    // (the candidates on a scratch copy: the generator's questions may fill Ruby's graph caches, which the copies the
    // lays are applied on must not carry)
    let mut cands = Vec::new();
    rich.clone_for_search_without_log().g1846_gen_or(bi, &ent, CrossPlayerPolicy::RULES, &mut cands);
    let mut seen = std::collections::HashSet::new();
    let name = corp_name(g, &corp);
    let tile_cost = game.fam46().tile_cost;
    let mut out = Vec::new();
    for m in cands.into_iter().filter(|m| own(m)) {
        let Some((hex, tile, rotation)) = key(&m) else { continue };
        if now.contains(&(hex.clone(), tile.clone(), rotation)) || !seen.insert((hex.clone(), tile.clone(), rotation)) {
            continue;
        }
        let mut c = rich.clone_for_search_without_log();
        if c.g1846_apply_move(&m).is_err() {
            continue; // (refused by the rules, not for money)
        }
        let cost = rich.corporations[ci].cash - c.corporations[ci].cash;
        if cost <= cash {
            continue; // (not refused for money: some other rule of the lay's own)
        }
        let Some(&hi) = game.hex_idx.get(&hex) else { continue };
        let what = if game.hexes[hi].tile.color == crate::tiles::TileColor::White { "to lay" } else { "to upgrade" };
        // (a treasury under the $20 every lay costs, which Ruby's step lets lay because a minor's cash may come in:
        // every hex is dear for the same reason, said once without the hex, so the hand's words don't repeat it)
        let why = if cash < tile_cost && cost == tile_cost {
            format!("every lay costs at least ${tile_cost}, {name} has ${cash}")
        } else if cost == tile_cost {
            format!("{hex}: ${cost} {what} (every lay costs at least ${tile_cost}), {name} has ${cash}")
        } else {
            format!("{hex}: ${cost} {what}, {name} has ${cash}")
        };
        let base = tile.rsplit_once('-').map_or(tile.clone(), |x| x.0.to_string());
        out.push(json!({"hex": hex, "tile": tile, "name": base, "color": tile_color(g, &base), "rotation": rotation, "cost": cost,
                        "cash": cash, "why": why}));
    }
    out
}

/// The dear lays (`dear_lays`) on one hex, in `tile_options`' shape with `dear: {cost, cash, why}` and no action to
/// post: the tile picker shows them greyed with the words why. `via` (a company's lay): none (a company's lays are
/// free or $20 off, as its ability says).
pub fn dear_tile_options(g: &mut SiteGame, hex: &str, via: Option<&str>) -> Value {
    if via.is_some() {
        return json!([]);
    }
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
    if !g.game.g1846_route_actions(&Ent::Corp(corp.clone())).contains(&"run_routes") {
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

/// When the operating corporation issues or redeems (rules 6.2 by default; the table's `issue_until_dividends`: Ruby's
/// timing): `{rule "6.2" | "until_dividends", open, closed, words}`, given where there is something to say -- an issue
/// or redemption is offered now, or Ruby's timing would offer one that the printed rule has closed (`closed: true`, the
/// hand's "why not"). None otherwise.
fn issue_timing(g: &SiteGame, corp: &str, offered: bool) -> Option<Value> {
    let game = &g.game;
    if game.g1846_or_entity().as_deref() != Some(corp) || super::receivership(game, corp) {
        return None;
    }
    let until = game.g1846_rule(crate::game::BaseGame::ISSUE_UNTIL_DIVIDENDS);
    let open = game.g1846_issue_window_open();
    let i = game.r46().steps.iter().position(|s| *s == Step::IssueShares)?;
    let ruby_would = game.g1846_step_active(i) && !game.g1846_issue_actions(&crate::g1846::Ent::Corp(corp.to_string())).is_empty();
    let closed = ruby_would && !open;
    if !offered && !closed {
        return None;
    }
    let words = if until {
        "Issue or redeem at any point of the turn before dividends, once (this table plays the optional rule \"Issue or redeem until dividends (18xx.games)\")".to_string()
    } else if closed {
        super::act::issue_closed_words(corp)
    } else {
        format!("Issue or redeem first: it is the first step of {corp}'s turn (1846 rules 6.2), once, before laying track or placing a station")
    };
    Some(json!({"rule": if until { "until_dividends" } else { "6.2" }, "open": open, "closed": closed, "words": words}))
}
