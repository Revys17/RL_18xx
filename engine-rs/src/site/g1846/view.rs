//! What the board renders for a 1846 game (docs/SITE_ENGINE_RS_1846.md): the Snapshot (living-board `types.ts`, the
//! shared fields with their step-1 meanings) plus `g1846`, the title's own facts (the blind draft as Ruby shows it,
//! the removals, receivership, the minors with their cash, train and station, the privates' assignments and bonuses,
//! the reserved stations, the cert limit by corporations in play, OR 1.1's order), and the engine part of
//! StaticInfo.
//!
//! **The blind draft** (Ruby's `DraftDistribution#visible?` / `players_visible?`): while the draft runs no company
//! names its owner here (Ruby sets `company.owner` at the pick; its views hide it), the players' companies are Ruby's
//! `Player#companies` (filled when the draft settles), and of the deck only its size shows, with the last company and
//! its price once it is the only one (`visible?` true then). The chooser's own cards are in their menu.

use super::super::game::SiteGame;
use super::super::json::tile_name;
use crate::entities::EntityId;
use crate::g1846::{Ent, RoundKind, Step};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// The draft is running (its picks are hidden).
pub fn drafting(game: &crate::game::BaseGame) -> bool {
    !game.finished && game.r46().kind == RoundKind::Draft
}

/// The round's name, short name, label, turn and number (adapter.ts `roundInfo`).
pub fn round_info(g: &SiteGame) -> Value {
    let game = &g.game;
    let turn = game.turn;
    let r = game.r46();
    let total = game.g46().operating_rounds.max(1);
    let (name, short) = (super::round_name(game), super::round_short(game));
    let label = match r.kind {
        RoundKind::Draft => "Draft Round".to_string(),
        RoundKind::Stock => format!("Stock Round {turn}"),
        RoundKind::Operating => format!("Operating Round {turn}.{} (of {total})", r.round_num),
    };
    let num = if r.kind == RoundKind::Operating { r.round_num } else { 1 };
    json!({"name": name, "short": short, "label": label, "turn": turn, "num": num})
}

/// Ruby's active step's description (`round.active_step.description`).
pub fn step_label(g: &SiteGame) -> Option<String> {
    let game = &g.game;
    let (_, step, ent) = super::active(game)?;
    Some(match step {
        Step::DraftDistribution => "Draft Companies".into(),
        Step::DiscardTrain => "Discard Trains".into(),
        Step::Assign => "Assign Steamboat Company".into(),
        // (Base BuySellParShares#description, SELL_BUY_ORDER :sell_buy)
        Step::BuySellParShares => "Sell then Buy Shares".into(),
        Step::Bankrupt => "Bankrupt".into(),
        Step::SpecialToken => "Place teleport token".into(),
        Step::SpecialTrack => match &ent {
            Ent::Company(c) => format!("Lay Track for {}", super::super::menu::company_name(g, c)),
            _ => "Lay Track".into(),
        },
        Step::BuyCompany | Step::BuyCompanyBlocks => "Buy/Use Companies".into(),
        Step::IssueShares => "Issue or Redeem Shares".into(),
        Step::TrackAndToken => "Place a Token or Lay Track".into(),
        Step::Route => "Run Routes".into(),
        Step::Dividend => "Pay or Withhold Dividends".into(),
        Step::BuyTrain => "Buy Trains".into(),
    })
}

/// Ruby's `pass_description` of the active step.
pub fn pass_description(g: &SiteGame) -> String {
    let game = &g.game;
    let Some((bi, step, _)) = super::active(game) else { return "Pass".into() };
    let acted = game.r46().acted.get(bi).copied().unwrap_or(false);
    match step {
        Step::DraftDistribution => "Pass (Buy)".into(),
        Step::BuySellParShares => {
            if game.sr46().current_actions.is_empty() {
                "Pass (Share)".into()
            } else {
                "Done (Share)".into()
            }
        }
        Step::Assign => "Skip Assign".into(),
        Step::TrackAndToken => if acted { "Done (Token/Track)".into() } else { "Skip (Token/Track)".into() },
        Step::BuyTrain => if acted { "Done (Trains)".into() } else { "Skip (Trains)".into() },
        Step::BuyCompany | Step::BuyCompanyBlocks => if acted { "Done (Companies)".into() } else { "Skip (Companies)".into() },
        Step::IssueShares => "Skip (Issue/Redeem)".into(),
        _ => "Pass".into(),
    }
}

pub fn corp_name(g: &SiteGame, sym: &str) -> String {
    g.game.corp_idx.get(sym).map(|&ci| g.game.corporations[ci].name.clone()).unwrap_or_else(|| sym.to_string())
}

/// The entity acting now as the snapshot names it ("p:13", "c:NYC", "c:MS", "m:SC").
pub fn current_holder(g: &SiteGame) -> Option<String> {
    let (_, _, ent) = super::active(&g.game)?;
    Some(match ent {
        Ent::Player(p) => format!("p:{}", g.site_id(p)),
        Ent::Corp(c) => format!("c:{c}"),
        Ent::Company(c) => format!("m:{c}"),
    })
}

/// The companies an owner holds, in the order it got them (Ruby's `Player#companies`, `Corporation#companies`): a
/// player's only once the draft has settled them.
pub fn owned_companies(g: &SiteGame, owner: &EntityId) -> Vec<String> {
    let game = &g.game;
    let st = game.g46();
    if let Some(p) = owner.player_id() {
        return st.player_companies.get(&p).cloned().unwrap_or_default().into_iter().filter(|c| game.g1846_co_idx(c).is_some_and(|i| !game.companies[i].closed)).collect();
    }
    if let Some(c) = owner.corp_sym() {
        return st.corp_companies.get(c).cloned().unwrap_or_default().into_iter().filter(|x| game.g1846_co_idx(x).is_some_and(|i| !game.companies[i].closed)).collect();
    }
    Vec::new()
}

/// The icons of a tile DSL in order, each with its stickiness (Ruby `Tile#part` -> `Part::Icon`: the name is
/// `name:` or the image's last path part, `sticky` is `!!params['sticky']`).
pub(crate) fn dsl_icons_sticky(dsl: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for part in dsl.split(';').map(str::trim) {
        let Some(attrs) = part.strip_prefix("icon=") else { continue };
        let (mut image, mut name, mut sticky) = ("", None, false);
        for kv in attrs.split(',') {
            let (k, v) = kv.split_once(':').unwrap_or((kv, ""));
            match k.trim() {
                "image" => image = v.trim(),
                "name" => name = Some(v.trim().to_string()),
                "sticky" => sticky = !v.trim().is_empty(),
                _ => {}
            }
        }
        out.push((name.unwrap_or_else(|| image.rsplit('/').next().unwrap_or(image).to_string()), sticky));
    }
    out
}

/// The names of the icons on the tile a hex holds now, in Ruby's order: Ruby's `hex.tile.icons.map(&:name)`
/// (docs/SITE_ENGINE_RS_1846.md §16). Read-only, from the engine's `G46State.icons` (the hex's printed icons less
/// every name Ruby has taken off them since: `G1846::Game#setup`'s `remove_icons` for the removed companies and
/// corporations, `event_close_companies!`'s LSL and Little Miami icons, `event_remove_bonuses!` /
/// `remove_steamboat_bonuses!`'s ports and bonuses, `TrackAndToken#lay_tile_action`'s LSL icon on an upgrade), which
/// the engine keeps by hex, through the lays:
/// - the map's tile: those icons;
/// - a laid tile (Ruby's `Hex#lay`): the tile's own icons, then the old tile's **sticky** ones (each a copy, so it is
///   handed on again at the next lay), but one of a name the new tile has of its own
///   (`next if new_icons[icon.name]&.pop`). The non-sticky ones stay on the old tile (1846: IC's `ic` icons). 1846's
///   supply tiles have no icons of their own, so a laid tile holds the hex's sticky icons still there.
pub fn tile_icons(game: &crate::game::BaseGame, hi: usize) -> Vec<String> {
    let h = &game.hexes[hi];
    let left: &[String] = game.g46().icons.get(&h.id).map_or(&[], Vec::as_slice);
    if !crate::g1846::track::tile_laid(&h.tile) {
        return left.to_vec();
    }
    let fam = game.fam46();
    // (the printed icons' stickiness, matched in order: the engine's list is the printed one less whole names)
    let printed = fam.hex_dsl_all.iter().find(|(c, _, _)| *c == h.id).map(|(_, dsl, _)| dsl_icons_sticky(dsl)).unwrap_or_default();
    let mut at = 0;
    let mut carried = Vec::new();
    for name in left {
        while at < printed.len() && printed[at].0 != *name {
            at += 1;
        }
        let Some((_, sticky)) = printed.get(at) else { break };
        if *sticky {
            carried.push(name.clone());
        }
        at += 1;
    }
    let own: Vec<String> = fam.tiles.iter().find(|(n, ..)| *n == h.tile.name).map(|(_, _, _, dsl, _)| dsl_icons_sticky(dsl).into_iter().map(|x| x.0).collect()).unwrap_or_default();
    let mut unmatched: BTreeMap<&str, usize> = BTreeMap::new();
    for n in &own {
        *unmatched.entry(n.as_str()).or_default() += 1;
    }
    let mut out = own.clone();
    for name in carried {
        match unmatched.get_mut(name.as_str()) {
            Some(k) if *k > 0 => *k -= 1,
            _ => out.push(name),
        }
    }
    out
}

/// The board's hexes: tile key, tokens per city slot, the hex's assignments (the Steamboat, Meat Packing, Boomtown),
/// the reserved slots, and `ic`: the names of the icons on the hex's tile now (`tile_icons`, Ruby's
/// `hex.tile.icons.map(&:name)`), left out when there are none.
pub fn hex_states(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g46();
    let mut out = Map::new();
    for (hi, h) in game.hexes.iter().enumerate() {
        let mut m = Map::new();
        let name = if crate::g1846::track::tile_laid(&h.tile) {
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
        if let Some(a) = st.hex_assign.get(&h.id).filter(|v| !v.is_empty()) {
            m.insert("asg".into(), json!(a));
        }
        // the reserved slots (a corporation's, C&WI's): [city, [slot reservations]]
        let res: Vec<Value> = (0..h.tile.cities.len())
            .filter_map(|ci| {
                let v = st.city_reservations.get(&crate::g1846::tokens::res_key(&h.id, ci))?;
                v.iter().any(Option::is_some).then(|| json!([ci, v]))
            })
            .collect();
        if !res.is_empty() {
            m.insert("res".into(), json!(res));
        }
        let ic = tile_icons(game, hi);
        if !ic.is_empty() {
            m.insert("ic".into(), json!(ic));
        }
        out.insert(h.id.clone(), Value::Object(m));
    }
    Value::Object(out)
}

/// The depot: the upcoming trains, the discarded ones, and what may be bought now.
fn depot(g: &SiteGame) -> Value {
    let game = &g.game;
    let card = |t: &crate::entities::Train| json!({"id": t.id, "name": t.name});
    let upcoming: Vec<Value> = game.depot.trains.iter().map(card).collect();
    let available: Vec<String> = super::depot_trains(game).into_iter().map(|(id, _)| id).collect();
    json!({"upcoming": upcoming, "discarded": game.depot.discarded.iter().map(card).collect::<Vec<_>>(), "available": available})
}

/// The draft as Ruby shows it to everyone (the chooser's own cards are in their menu): the round's chooser, the
/// deck's size and the cards offered each pick, each player's number of picks (Ruby's log names each pick "chooses a
/// company"), the last company and its price once it is the only one (Ruby's `visible?`), its floor and the forced
/// take at it.
pub fn draft(g: &SiteGame) -> Value {
    let game = &g.game;
    if !drafting(game) {
        return Value::Null;
    }
    let d = &game.r46().draft;
    let picks: Map<String, Value> = d.choices.iter().map(|(p, v)| (g.site_id(*p).to_string(), json!(v.len()))).collect();
    let last = game.g1846_draft_only_one().then(|| {
        let c = &d.companies[0];
        json!({"sym": c, "name": game.g1846_company_name(c), "price": game.g1846_min_bid(c), "value": game.g1846_company_treasury(c),
               "floor": game.g1846_min_auction_price(c), "forcedAt": game.g1846_min_auction_price(c) + 10})
    });
    let chooser = game.g1846_round_entity().and_then(|e| match e {
        Ent::Player(p) => Some(g.site_id(p)),
        _ => None,
    });
    json!({"chooser": chooser, "deckSize": d.companies.len(), "drawSize": d.draw_size, "picks": picks, "lastCompany": last})
}

/// A minor's facts (MS, BIG4): owner, cash, train, station, closed.
fn minor_facts(g: &SiteGame, sym: &str) -> Value {
    let game = &g.game;
    let Some(&ci) = game.corp_idx.get(sym) else { return Value::Null };
    let c = &game.corporations[ci];
    let token = c.tokens.iter().find(|t| t.used).map(|t| t.city_hex_id.clone());
    let owner = if drafting(game) { None } else { c.owner_id.player_id().map(|p| g.site_id(p)) };
    json!({"owner": owner, "cash": c.cash, "trains": c.trains.iter().map(|t| json!({"id": t.id, "name": t.name})).collect::<Vec<_>>(),
           "token": token, "home": game.title_def().corporations().iter().find(|d| d.sym == sym).map(|d| d.home_hex), "closed": c.closed,
           "floated": c.floated})
}

/// The privates' assignments and the bonuses they give (Ruby's `revenue_for`, `revenue_str`): each of the Steamboat,
/// the Meat Packing Company and Boomtown with the hex and the corporation or minor it is assigned to, its bonus and
/// its owner. The bonuses outlive the companies until the 6-train's `remove_bonuses`.
pub fn assignments(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g46();
    let mut out = Vec::new();
    for (co, name, bonus, per) in [
        (crate::g1846::stock::STEAMBOAT, "Steamboat Company", 20, "port"),
        (crate::g1846::operating::MPC, "Meat Packing Company", 30, ""),
        (crate::g1846::operating::BOOMTOWN, "Boomtown", 20, ""),
    ] {
        let Some(i) = game.g1846_co_idx(co) else { continue };
        let hexes: Vec<&String> = st.hex_assign.iter().filter(|(_, v)| v.iter().any(|x| x == co)).map(|(h, _)| h).collect();
        let corps: Vec<&String> = st.corp_assign.iter().filter(|(_, v)| v.iter().any(|x| x == co)).map(|(c, _)| c).collect();
        let c = &game.companies[i];
        let owner = if drafting(game) || c.closed {
            Value::Null
        } else if let Some(p) = c.owner.player_id() {
            json!(format!("p:{}", g.site_id(p)))
        } else if let Some(s) = c.owner.corp_sym() {
            json!(format!("c:{s}"))
        } else {
            Value::Null
        };
        out.push(json!({"company": co, "name": name, "bonus": bonus, "perIcon": if per.is_empty() { Value::Null } else { json!(per) },
                        "hexes": hexes, "corps": corps, "owner": owner, "closed": c.closed, "removed": st.removals.iter().any(|r| r == co)}));
    }
    json!(out)
}

/// The title's own facts (`Snapshot.g1846`).
pub fn family(g: &SiteGame) -> Value {
    let game = &g.game;
    let st = game.g46();
    let removed_companies: Vec<Value> = st
        .removals
        .iter()
        .filter(|r| game.g1846_co_idx(r).is_some() && !game.corp_idx.contains_key(r.as_str()))
        .map(|r| json!({"sym": r, "name": game.g1846_company_name(r)}))
        .collect();
    let removed_corps: Vec<Value> = st
        .removals
        .iter()
        .filter(|r| game.corp_idx.contains_key(r.as_str()))
        .map(|r| {
            let home = game.title_def().corporations().iter().find(|d| d.sym == r.as_str()).map(|d| d.home_hex);
            json!({"sym": r, "name": corp_name(g, r), "home": home})
        })
        .collect();
    let receivership: Vec<&String> = st.corporations.iter().filter(|c| super::receivership(game, c)).collect();
    let minors: Map<String, Value> = st.minors.iter().map(|m| (m.clone(), minor_facts(g, m))).collect();
    // the first operating round's order: ascending by price (G1846#operating_order in OR 1.1)
    let first_or = game.turn == 1 && game.r46().kind == RoundKind::Operating && game.r46().round_num == 1;
    json!({
        "draft": draft(g),
        "removedCompanies": removed_companies,
        "removedCorporations": removed_corps,
        "certLimit": game.cert_limit,
        "corporationsInPlay": st.corporations.len(),
        "receivership": receivership,
        "emergencyIssued": game.r46().kind == RoundKind::Operating && game.or46().emergency_issued,
        "minors": minors,
        "assignments": assignments(g),
        "steamboatBlocks": game.r46().kind == RoundKind::Operating && game.g1846_blocking_for_steamboat(),
        "pairedLay": game.or46().st_company.clone().filter(|_| game.r46().kind == RoundKind::Operating),
        "firstOrAscending": first_or,
        "operatingRounds": st.operating_rounds,
        "lastSoldPrice": game.or46().last_share_sold_price,
        "lastIssuedPrice": game.or46().last_share_issued_price,
        "options": {"firstEd": game.g1846_rule("first_ed"), "secondEdCo": game.g1846_rule("second_ed_co"),
                    "issueUntilDividends": game.g1846_rule("issue_until_dividends")},
    })
}

pub fn snapshot(g: &SiteGame, action_id: i64) -> Value {
    let game = &g.game;
    let finished = game.finished;
    let st = game.g46();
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
        m.insert("numCerts".into(), json!(game.g1846_num_certs(p.id)));
        m.insert("id".into(), json!(g.site_id(p.id)));
        m.insert("cash".into(), json!(p.cash));
        m.insert("value".into(), json!(game.g1846_player_value(p.id)));
        m.insert("certs".into(), Value::Object(certs));
        m.insert("certCount".into(), Value::Object(count));
        m.insert("president".into(), json!([]));
        m.insert("companies".into(), json!(owned_companies(g, &pe)));
        m.insert("bankrupt".into(), json!(p.bankrupt));
        players.push(m);
    }
    let r = game.r46();
    let is_or = r.kind == RoundKind::Operating;
    let cur_pos = if is_or { Some(r.entity_index) } else { None };
    let mut corps = Vec::new();
    for ci in super::listed(game) {
        let c = &game.corporations[ci];
        let minor = super::is_minor(game, &c.sym);
        // a minor a corporation bought (Ruby's BuyCompany: `@game.minors.delete(minor)`, its cash, train and station
        // the buyer's) is gone from the game: closed here, with no president, as `g1846.minors` drops it
        let gone = minor && !st.minors.iter().any(|m| m == &c.sym);
        let president =
            if minor && (drafting(game) || gone) { None } else { super::corp_owner(game, &c.sym).map(|p| g.site_id(p)) };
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
        cm.insert("type".into(), json!(if minor { "minor" } else { "major" }));
        cm.insert("cash".into(), json!(c.cash));
        cm.insert("price".into(), json!(cell.map(|x| x.price)));
        cm.insert("cell".into(), cell.map_or(Value::Null, |x| json!([x.row, x.column])));
        cm.insert("stack".into(), json!(stack));
        cm.insert("par".into(), json!(cell.map(|x| x.price).filter(|_| cs.ipoed)));
        cm.insert("ipoed".into(), json!(cs.ipoed || (minor && c.floated)));
        cm.insert("floated".into(), json!(c.floated));
        cm.insert("toFloat".into(), json!(if cs.ipoed || minor { 0 } else { 20 }));
        cm.insert("closed".into(), json!(c.closed || gone));
        cm.insert("ipoPct".into(), json!(if minor { 0 } else { treasury }));
        cm.insert("poolPct".into(), json!(pool));
        cm.insert("president".into(), json!(president));
        cm.insert("receivership".into(), json!(!minor && super::receivership(game, &c.sym)));
        cm.insert("trains".into(), json!(c.trains.iter().map(|t| json!({"id": t.id, "name": t.name, "obsolete": game.g1846_train_obsolete(&t.id)})).collect::<Vec<_>>()));
        cm.insert("tokensLeft".into(), json!(unused.len()));
        cm.insert("nextTokenPrice".into(), json!(unused.first().map(|t| t.price)));
        cm.insert("companies".into(), json!(owned_companies(g, &ce)));
        cm.insert("operated".into(), json!(operated));
        cm.insert("lastRun".into(), super::super::view::last_run(g, &c.sym));
        corps.push(Value::Object(cm));
    }
    let hide = drafting(game);
    let companies: Vec<Value> = st
        .companies
        .iter()
        .filter_map(|sym| game.g1846_co_idx(sym).map(|i| &game.companies[i]))
        .filter(|m| !m.sym.starts_with("Pass ("))
        .map(|m| {
            let owner = if m.closed || hide {
                Value::Null
            } else if let Some(p) = m.owner.player_id() {
                json!(format!("p:{}", g.site_id(p)))
            } else if let Some(c) = m.owner.corp_sym() {
                json!(format!("c:{c}"))
            } else {
                Value::Null
            };
            let mut c = json!({"sym": m.sym, "owner": owner, "closed": m.closed});
            // a bankrupt player's private: the bank's, inert until phase III (the designer's ruling)
            if !hide && game.g1846_inert_company(&m.sym) {
                c["bank"] = json!(true);
                c["inert"] = json!(INERT_WORDS);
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
        RoundKind::Operating => (r.entities.iter().map(|c| format!("c:{c}")).collect::<Vec<_>>(), r.entity_index as i64),
        _ => (
            r.entities.iter().filter_map(|p| p.parse::<u32>().ok()).map(|p| format!("p:{}", g.site_id(p))).collect::<Vec<_>>(),
            r.entity_index as i64,
        ),
    };
    let op_order: Vec<String> = if is_or { r.entities.clone() } else { Vec::new() };
    let mut out = Map::new();
    if let Some(p) = super::super::view::programs(g) {
        out.insert("programs".into(), p);
    }
    out.insert("actionId".into(), json!(action_id));
    out.insert("round".into(), round_info(g));
    out.insert("stepLabel".into(), if finished { Value::Null } else { json!(step_label(g)) });
    out.insert("phase".into(), json!(game.phase.name));
    out.insert("trainLimit".into(), json!(game.g1846_train_limit()));
    out.insert("bank".into(), json!(game.bank.cash));
    out.insert("activePlayers".into(), json!(if finished { Vec::new() } else { super::site_active_players(g) }));
    out.insert("current".into(), if finished { Value::Null } else { json!(current_holder(g)) });
    out.insert("priority".into(), json!(super::key::priority(g)));
    out.insert("players".into(), Value::Array(players.into_iter().map(Value::Object).collect()));
    out.insert("corps".into(), Value::Array(corps));
    out.insert("companies".into(), Value::Array(companies));
    out.insert("hexes".into(), hex_states(g));
    out.insert("depot".into(), depot(g));
    out.insert("bids".into(), json!([]));
    out.insert("auction".into(), json!([]));
    out.insert("finished".into(), json!(finished));
    out.insert("result".into(), result);
    out.insert("endReason".into(), end_reason);
    out.insert("ending".into(), ending(g));
    out.insert("order".into(), json!(order));
    out.insert("orderIndex".into(), json!(order_index));
    out.insert("opOrder".into(), json!(op_order));
    out.insert("waiting".into(), json!([]));
    out.insert("g1846".into(), family(g));
    Value::Object(out)
}

/// Whether the game will end, and when (Ruby `game_ending_description`): the latched trigger.
pub fn ending(g: &SiteGame) -> Value {
    let game = &g.game;
    if game.finished {
        return Value::Null;
    }
    let Some((reason, timing)) = game.g46().game_end_trigger.clone() else { return Value::Null };
    let text_reason = match reason.as_str() {
        "bank" => "Bank Broken",
        "bankrupt" => "Bankruptcy",
        "all_closed" => "All corporations and companies closed",
        _ => "Game end triggered",
    };
    let turn = game.turn;
    let n = game.g46().operating_rounds.max(1);
    let (after, when) = match timing.as_str() {
        "full_or" => (format!("OR {turn}.{n}"), format!("after OR {turn}.{n}")),
        _ => ("now".to_string(), "now".to_string()),
    };
    let text = format!("{text_reason} : Game Ends at conclusion of {after}");
    json!({"when": when, "why": text_reason.to_lowercase(), "text": text})
}

/// The step's action as the board shows it (adapter.ts ACTION_KEYS plus 1846's).
pub fn action_lite(g: &SiteGame, raw: &Value) -> Value {
    let mut out = super::super::view::action_lite(g, raw);
    if let Some(o) = out.as_object_mut() {
        for k in ["target", "target_type", "tokener", "share_price", "variant"] {
            if let Some(v) = raw.get(k).filter(|v| !v.is_null()) {
                o.insert(k.to_string(), v.clone());
            }
        }
        // the draft's pick is blind: the board's step names no company
        if raw.get("type").and_then(Value::as_str) == Some("bid") {
            o.remove("company");
            o.remove("price");
        }
    }
    out
}

/// The engine part of StaticInfo for 1846.
pub fn static_info(g: &SiteGame) -> Value {
    let game = &g.game;
    let title = game.title_def();
    let fam = game.fam46();
    let st = game.g46();
    let players: Vec<Value> = g.players.iter().enumerate().map(|(i, (id, name, bot))| json!({"id": id, "name": name, "bot": bot, "seat": i})).collect();
    let corporations: Vec<Value> = title
        .corporations()
        .iter()
        .filter(|c| !st.removals.iter().any(|r| r == c.sym))
        .map(|c| {
            let minor = fam.minors.contains(&c.sym);
            json!({"sym": c.sym, "name": c.name, "home": c.home_hex, "tokenCount": c.token_prices.len(), "tokenPrices": c.token_prices,
                   "floatPercent": if minor { 0 } else { c.float_percent }, "capitalization": "incremental", "sharePercent": if minor { 100 } else { 10 },
                   "maxOwnership": c.max_ownership_percent, "type": if minor { "minor" } else { "major" }})
        })
        .collect();
    let companies: Vec<Value> = st
        .companies
        .iter()
        .filter_map(|sym| {
            let i = game.g1846_co_idx(sym)?;
            let c = &game.companies[i];
            Some(json!({"sym": c.sym, "name": c.name, "value": c.value, "revenue": c.revenue, "blocks": [], "comesWith": [],
                        "pass": c.sym.starts_with("Pass ("), "minor": fam.minors.contains(&c.sym.as_str()),
                        "treasury": fam.minors.contains(&c.sym.as_str()).then(|| game.g1846_company_treasury(&c.sym)),
                        "discount": game.g1846_min_auction_price(&c.sym)}))
        })
        .collect();
    let market: Vec<Value> = st
        .market
        .rows
        .iter()
        .map(|row| json!(row.iter().map(|c| c.as_ref().map_or(Value::Null, |c| json!({"price": c.price,
            "types": c.types.iter().map(|t| t.name()).collect::<Vec<_>>()}))).collect::<Vec<_>>()))
        .collect();
    let n = g.players.len() as u8;
    let trains: Vec<Value> = (fam.trains)()
        .iter()
        .map(|t| {
            let variants: Vec<Value> = fam
                .train_variants
                .iter()
                .filter(|(tr, _, _, _, _)| *tr == t.name)
                .map(|(_, v, p, pay, visit)| json!({"name": v, "price": p, "pay": pay, "visit": visit}))
                .collect();
            json!({"name": t.name, "distance": t.distance, "price": t.price, "rustsOn": t.rusts_on, "obsoleteOn": t.obsolete_on,
                   "num": (fam.num_trains)(t.name, n), "events": t.events, "variants": variants})
        })
        .collect();
    let phases: Vec<Value> = (fam.phases)()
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
        "layout": "pointy",
        "players": players,
        "corporations": corporations,
        "companies": companies,
        "market": market,
        "hexes": hexes,
        "trainTypes": trains,
        "phases": phases,
        "bankStart": (fam.bank_cash)(n) - n as i32 * (fam.starting_cash)(n),
        "startingCash": (fam.starting_cash)(n),
        "certLimit": game.cert_limit,
        "certLimits": (fam.cert_limits)(n).iter().map(|(k, l)| json!({"corporations": k, "limit": l})).collect::<Vec<_>>(),
        "currency": "$%s",
        "optionalRules": game.optional_rules,
        "tileCost": fam.tile_cost,
        "marketShareLimit": fam.market_share_limit,
        "maxOwnership": fam.max_ownership_percent,
        "removedCompanies": st.removals.iter().filter(|r| !game.corp_idx.contains_key(r.as_str())).collect::<Vec<_>>(),
        "removedCorporations": st.removals.iter().filter(|r| game.corp_idx.contains_key(r.as_str())).collect::<Vec<_>>(),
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
        for ci in super::listed(&g.game) {
            let c = &g.game.corporations[ci];
            if let Some(e) = rec.op_history.get(&c.sym).and_then(|l| l.iter().max_by_key(|e| (e.turn, e.round))) {
                let kind = if super::is_minor(&g.game, &c.sym) { "minor" } else { "corporation" };
                operators.push(json!({"sym": c.sym, "kind": kind, "revenue": e.revenue}));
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
    let list: Vec<Value> = game
        .fam46()
        .tiles
        .iter()
        .filter(|(_, _, _, _, hidden)| !*hidden)
        .map(|(name, count, _, _, _)| {
            let unlimited = *count == u32::MAX;
            let laid = game.hexes.iter().filter(|h| h.tile.name == *name && crate::g1846::track::tile_laid(&h.tile)).count() as u32;
            json!({"name": name, "left": if unlimited { Value::Null } else { json!(count.saturating_sub(laid)) },
                   "total": if unlimited { Value::Null } else { json!(count) }, "unlimited": unlimited})
        })
        .collect();
    json!({"tiles": list})
}

/// The Spreadsheet's Liquidity column for 1846 (`seat`: the engine's player): the engine's `liquidity` (cash and what
/// the player's sellable bundles would bring).
pub fn liquidity(g: &SiteGame, seat: u32) -> i32 {
    g.game.g1846_liquidity(seat, false)
}

/// The Auto tab's facts for 1846 (Ruby `available_programmed_actions`: ProgramBuyShares, ProgramSharePass): the
/// player's programs and the parred corporations with shares in the treasury or the market (for "buy until").
pub fn program_info(g: &SiteGame, pid: u32) -> Value {
    let game = &g.game;
    let seat = g.seat(pid);
    let pe = EntityId::player(seat);
    let st = game.g46();
    let mut buyable = Vec::new();
    for c in st.corporations.iter().filter(|c| super::ipoed(game, c)) {
        let ce = EntityId::corporation(c);
        let treasury = st.shares.shares_of(&ce, c).into_iter().filter(|&i| !st.shares.all[i].president).count();
        let market = st.shares.shares_of(&EntityId::market(), c).into_iter().filter(|&i| !st.shares.all[i].president).count();
        if treasury == 0 && market == 0 {
            continue;
        }
        let sp = st.shares.share_percent(c).max(1);
        let owned = game.g1846_percent_of(&pe, c) as f64 / sp as f64;
        let floated = game.corp_idx.get(c.as_str()).is_some_and(|&ci| game.corporations[ci].floated);
        buyable.push(json!({"corp": c, "floated": floated, "toFloat": 0, "ipo": treasury, "market": market,
                            "owned": if owned.fract() == 0.0 { json!(owned as i64) } else { json!(owned) }}));
    }
    let mine = super::super::view::programs(g).and_then(|p| p.get(pid.to_string()).cloned()).unwrap_or(json!([]));
    json!({
        "available": ["program_buy_shares", "program_share_pass"],
        "multiple": false,
        "forceUnconditional": false,
        "stock": game.r46().kind == RoundKind::Stock,
        "stockName": "Stock Round",
        "ipoName": "Treasury",
        "mine": mine,
        "buyable": buyable,
    })
}

/// The words of a bankrupt player's private (§15 of docs/SITE_ENGINE_RS_1846.md).
pub const INERT_WORDS: &str = "A bankrupt player's private: the bank's and inert until phase III removes it (the designer's \
ruling). It pays nothing and nobody uses or buys it; its hex blocks, C&WI's reserved Chicago slot and its assignments stay.";
