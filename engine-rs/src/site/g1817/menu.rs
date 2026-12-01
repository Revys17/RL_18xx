//! 1817's move menu as facts (RawMenu, docs/SITE_ENGINE_RS_1817.md): what a player may do now, as complete site
//! actions with the numbers the hands need, read off the legal-move generator's **own-only set**
//! (`CrossPlayerPolicy::RESTRICTED`: no train from another president's corporation, no merger with another president's
//! corporation; hostile acquisitions stay) with **no fallback** to Ruby's set when nothing is left (`deadEnd`,
//! `othersLeftOut`, as 1822's), and the moves Ruby takes out of turn (`outOfTurn`, the player's own).
//!
//! Shared facts keep step 1's shapes (`auction`, `buy`, `sell`, `turn`, `tileHexes`, `tilePower`, `abilities`,
//! `tokens`, `routes`, `dividend`, `trains`, `trainBuy`, `discard`, `redeem`, `pass`, `programs`, `mustSell`,
//! `bankrupt`); 1817's own are new facts the client words: `seed`, `pyramid`, `corpAuction`, `sizeChoice`,
//! `subsidiaries`, `shorts`, `loans`, `interest`, `bridges`, `mergerRound`, `reduceTokens`, `postConversion`,
//! `acquisition`, `mergerPass`, `deadEnd`, `othersLeftOut`, `outOfTurn`, and every offered move in `moves` (each with
//! its price range), so no decision is ever without an action. Previews are the move applied on a copy (exact by
//! construction).

use super::super::game::SiteGame;
use super::super::menu::{company_name, player_name};
use super::act::sval;
use crate::actions::Action;
use crate::entities::EntityId;
use crate::g1817::legal::Move;
use crate::g1817::{Ent, RoundKind, Step};
use crate::title::CrossPlayerPolicy;
use serde_json::{json, Map, Value};

fn atype(a: &Value) -> &str {
    a.get("type").and_then(Value::as_str).unwrap_or("")
}

/// One offered move: the generator's move, its wire form in the site's ids, the price range.
pub struct Offer {
    pub m: Move,
    pub action: Value,
}

impl Offer {
    fn range(&self) -> Value {
        self.m.price.map_or(Value::Null, |r| json!({"min": r.lo, "max": r.hi, "step": r.step}))
    }
}

/// The generator's moves now under a policy, with their wire forms.
pub fn offers(g: &mut SiteGame, policy: CrossPlayerPolicy) -> Vec<Offer> {
    let moves = g.game.g1817_legal_moves_with(policy);
    moves
        .into_iter()
        .map(|m| {
            let w = g.game.g1817_move_wire(&m);
            Offer { action: super::to_site(g, &w), m }
        })
        .collect()
}

/// The steps where Ruby's set and the own-only set can differ (trains from another president's corporation,
/// mergers with another president's corporation).
fn cross_player_step(step: Step) -> bool {
    matches!(step, Step::BuyTrain | Step::Conversion | Step::DiscardTrain)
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
    c.g1817_process_action(&o.m.action).ok()?;
    Some(c)
}

fn player_cash(game: &crate::game::BaseGame, seat: u32) -> i32 {
    game.players.iter().find(|p| p.id == seat).map_or(0, |p| p.cash)
}

fn corp_cash(game: &crate::game::BaseGame, sym: &str) -> i32 {
    game.corp_idx.get(sym).map_or(0, |&ci| game.corporations[ci].cash)
}

fn player_json(g: &SiteGame, seat: u32) -> Value {
    let site = g.site_id(seat);
    json!({"id": site, "name": player_name(g, site), "cash": player_cash(&g.game, seat)})
}

/// A corporation's market facts on a position: price, cell, zone, size, loans.
fn corp_state(game: &crate::game::BaseGame, sym: &str) -> Value {
    let st = game.g17();
    let cs = st.corps.get(sym).cloned().unwrap_or_default();
    let cell = cs.price.and_then(|at| st.market.cell(at));
    json!({"price": cell.map(|c| c.price), "cell": cell.map(|c| json!([c.row, c.column])), "zone": cell.and_then(|c| c.kind()).map(|k| k.name()),
           "size": st.shares.total_shares(sym), "loans": cs.loans.len(), "cash": corp_cash(game, sym), "started": cs.ipoed,
           "president": game.g1817_president(sym)})
}

/// The player's menu: Value::Null when they may do nothing now (neither in turn nor out of turn).
pub fn menu(g: &mut SiteGame, pid: u32) -> Value {
    if g.game.finished {
        return Value::Null;
    }
    let Some((bi, step, ent)) = super::active(&g.game) else { return Value::Null };
    let seat = g.seat(pid);
    let acting = super::menu_players(g).contains(&pid);
    // the moves Ruby takes out of turn that are this player's own (`RESTRICTED`: none crosses players)
    let oot: Vec<Offer> = super::act::out_of_turn_offered(g)
        .into_iter()
        .filter(|(p, _, _)| *p == pid)
        .map(|(_, m, w)| Offer { action: w, m })
        .collect();
    if !acting && oot.is_empty() {
        return Value::Null;
    }
    let mut m = Map::new();
    if !acting {
        // out of turn only: the moves Ruby takes from this player while another acts
        m.insert("actor".into(), json!({"type": "player", "id": pid, "name": player_name(g, pid)}));
        m.insert("description".into(), json!(super::view::step_label(g)));
        m.insert("roundName".into(), json!(super::round_name(&g.game)));
        m.insert("step".into(), json!(super::step_class(step)));
        m.insert("types".into(), json!([]));
        m.insert("unsupported".into(), json!([]));
        m.insert("waitingFor".into(), json!(super::menu_players(g)));
        m.insert("moves".into(), json!(oot.iter().map(|o| json!({"type": atype(&o.action), "action": o.action, "range": o.range(), "outOfTurn": true})).collect::<Vec<_>>()));
        out_of_turn_parts(g, seat, &oot, &mut m);
        return Value::Object(m);
    }
    let mine = offers(g, CrossPlayerPolicy::RESTRICTED);
    // (the generator's run is the router's: kept for the auto-route and the check at this position, one router call)
    if let Some(Action::RunRoutes { entity_id, routes, .. }) = mine.iter().map(|o| &o.m.action).find(|a| matches!(a, Action::RunRoutes { .. })) {
        g.g1817.route_cache = Some((g.engine_count, entity_id.clone(), routes.clone()));
    }
    let left_out: Vec<Offer> = if cross_player_step(step) {
        let rules = offers(g, CrossPlayerPolicy::RULES);
        rules.into_iter().filter(|o| !mine.iter().any(|x| x.action == o.action)).collect()
    } else {
        Vec::new()
    };
    let (actor, ent_id) = match &ent {
        Ent::Player(p) => {
            let s = g.site_id(*p);
            (json!({"type": "player", "id": s, "name": player_name(g, s)}), json!(s))
        }
        Ent::Corp(c) => (json!({"type": "corporation", "id": c, "name": corp_name(g, c)}), json!(c)),
        Ent::Company(c) => (json!({"type": "company", "id": c, "name": company_name(g, c)}), json!(c)),
    };
    m.insert("actor".into(), actor);
    m.insert("description".into(), json!(super::view::step_label(g)));
    m.insert("roundName".into(), json!(super::round_name(&g.game)));
    m.insert("passDescription".into(), json!(super::view::pass_description(g)));
    m.insert("step".into(), json!(super::step_class(step)));
    m.insert("types".into(), json!(super::ruby_actions(&g.game)));
    m.insert("unsupported".into(), json!([]));
    let kind = g.game.r17().kind;
    if kind == RoundKind::Stock && matches!(ent, Ent::Player(_)) {
        m.insert("programs".into(), json!(["program_buy_shares", "program_share_pass"]));
    }
    if matches!(kind, RoundKind::Merger | RoundKind::Acquisition) {
        m.insert("programs".into(), json!(["program_merger_pass"]));
    }
    let mut moves: Vec<Value> = mine.iter().map(|o| json!({"type": atype(&o.action), "action": o.action, "range": o.range()})).collect();
    moves.extend(oot.iter().map(|o| json!({"type": atype(&o.action), "action": o.action, "range": o.range(), "outOfTurn": true})));
    m.insert("moves".into(), json!(moves));
    if mine.is_empty() {
        m.insert("deadEnd".into(), json!(super::act::dead_end(g, !left_out.is_empty())));
    }
    if !left_out.is_empty() {
        let lo: Vec<Value> = left_out
            .iter()
            .map(|o| {
                let (kind, target, owner) = match &o.m.action {
                    Action::BuyTrain { from, train_name, .. } => ("train", train_name.clone(), g.game.g1817_president(from)),
                    Action::Merge { corporation_sym, .. } => ("merger", corporation_sym.clone(), g.game.g1817_president(corporation_sym)),
                    Action::DiscardTrain { entity_id, .. } => ("discard", entity_id.clone(), g.game.g1817_president(entity_id)),
                    _ => ("other", String::new(), None),
                };
                let mut x = json!({"kind": kind, "sym": target, "owner": owner.map(|p| g.site_id(p)), "ownerName": owner.map(|p| player_name(g, g.site_id(p)))});
                if let Action::BuyTrain { from, .. } = &o.m.action {
                    x["from"] = json!(from);
                }
                x
            })
            .collect();
        m.insert("othersLeftOut".into(), json!(lo));
    }
    if let Some(p) = of(&mine, "pass").find(|o| o.action.get("entity") == Some(&ent_id)).or_else(|| of(&mine, "pass").next()) {
        let mut pass = json!({"action": p.action});
        if let Some(c) = pass_consequence(g, step, &ent, p) {
            pass["consequence"] = c;
        }
        m.insert("pass".into(), pass);
    }
    match step {
        Step::SelectionAuction => auction_parts(g, seat, &mine, &mut m),
        Step::HomeToken => token_parts(g, &mine, &mut m, true),
        Step::BuySellParShares => stock_parts(g, seat, &mine, &mut m),
        Step::Conversion | Step::PostConversion | Step::PostConversionLoans | Step::ReduceTokens => merger_parts(g, step, &ent, &mine, &mut m),
        Step::Acquire => acquisition_parts(g, seat, &ent, &mine, &mut m),
        _ => operating_parts(g, bi, step, &ent, &mine, &mut m),
    }
    // the cash crisis (operating and acquisition rounds) and bankruptcy
    if step == Step::CashCrisis {
        let owed = (-player_cash(&g.game, seat)).max(0);
        let sells = sell_list(g, &mine, "player");
        m.insert("mustSell".into(), json!({"kind": "cash", "owed": owed, "cash": player_cash(&g.game, seat), "sell": sells}));
    }
    {
        if let Some(o) = of(&mine, "bankrupt").next() {
            // rules 7.4 (§14): the leftovers are placed in the open market with the privates, which then pay nobody
            let me = crate::entities::EntityId::player(seat);
            let privates: Vec<String> = g.game.companies.iter().filter(|c| !c.closed && c.owner == me).map(|c| c.sym.clone()).collect();
            m.insert("bankrupt".into(), json!({"action": o.action, "player": player_name(g, pid), "cash": player_cash(&g.game, seat),
                                                "companiesToMarket": privates,
                                                "words": "Your shares, short shares and privates are placed in the open market (rules 7.4): no cash is raised for them, and the privates pay nobody"}));
        }
    }
    if !oot.is_empty() {
        out_of_turn_parts(g, seat, &oot, &mut m);
    }
    Value::Object(m)
}

/// What passing does (the operating round's turn end, the merger rounds' declines), on a copy: the operating
/// corporation liquidated for want of a train, its interest paid (and the loans taken to pay it), or not payable
/// (liquidated, its president pays); a converted corporation liquidated for want of token money.
fn pass_consequence(g: &SiteGame, step: Step, ent: &Ent, o: &Offer) -> Option<Value> {
    let game = &g.game;
    let corp = match ent {
        Ent::Corp(c) => c.clone(),
        _ => return None,
    };
    if !matches!(step, Step::BuyTrain | Step::Loan | Step::Track | Step::Token | Step::PostConversionLoans | Step::Dividend) {
        return None;
    }
    let a = after(g, o)?;
    let before = corp_state(game, &corp);
    let now = corp_state(&a, &corp);
    let liquidated = now["zone"] == json!("liquidation") && before["zone"] != json!("liquidation") || (before["started"] == json!(true) && now["started"] == json!(false));
    let pres = game.g1817_president(&corp);
    let pres_cash_delta = pres.map_or(0, |p| player_cash(&a, p) - player_cash(game, p));
    let loans_taken = now["loans"].as_i64().unwrap_or(0) - before["loans"].as_i64().unwrap_or(0);
    let interest_paid = a.g17().round.oper.paid_loans.contains(&corp) && !game.g17().round.oper.paid_loans.contains(&corp);
    let owed = if interest_paid { game.g1817_interest_owed(&corp) } else { 0 };
    let no_train = corp_trains(game, &corp) == 0;
    let mut words: Vec<String> = Vec::new();
    if interest_paid && owed > 0 {
        if liquidated && pres_cash_delta < 0 {
            words.push(format!("{corp} can't pay its ${owed} interest: liquidated, you pay ${}", -pres_cash_delta));
        } else if loans_taken > 0 {
            words.push(format!("{corp} takes {loans_taken} loan{} to pay its ${owed} interest", if loans_taken == 1 { "" } else { "s" }));
        } else {
            words.push(format!("{corp} pays ${owed} interest"));
        }
    }
    if liquidated && no_train && !words.iter().any(|w| w.contains("liquidated")) {
        words.push(format!("No train: {corp} is liquidated"));
    } else if liquidated && !words.iter().any(|w| w.contains("liquidated")) {
        words.push(format!("{corp} is liquidated"));
    }
    if words.is_empty() {
        return None;
    }
    Some(json!({"corp": corp, "liquidated": liquidated, "noTrain": no_train, "interest": owed, "interestPaid": interest_paid,
                "loansTaken": loans_taken, "presidentPays": (-pres_cash_delta).max(0), "words": words.join("; ")}))
}

fn corp_trains(game: &crate::game::BaseGame, sym: &str) -> usize {
    game.corp_idx.get(sym).map_or(0, |&ci| game.corporations[ci].trains.len())
}

/// The private auction (SelectionAuction): each lot that may be bid on with its minimum (its value less the seed
/// money left; volatility: $0), the high bid and the player's own, the price range; seed money; the pyramid.
fn auction_parts(g: &SiteGame, seat: u32, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let a = &game.r17().auction;
    let lots: Vec<Value> = of(mine, "bid")
        .map(|o| {
            let sym = sval(o.action.get("company"));
            let value = game.company_idx.get(sym.as_str()).map_or(0, |&i| game.companies[i].value);
            let high = a.highest_bid(&sym);
            let my = a.bids.get(&sym).and_then(|l| l.iter().find(|b| b.player == seat)).map(|b| b.price);
            json!({"sym": sym, "name": company_name(g, &sym), "value": value, "start": game.g1817_auction_starting_bid(&sym),
                   "minBid": o.m.price.map(|r| r.lo), "maxBid": o.m.price.map(|r| r.hi),
                   "cap": game.g1817_private_bid_cap(&sym),
                   "high": high.map(|h| json!({"player": g.site_id(h.player), "name": player_name(g, g.site_id(h.player)), "price": h.price})),
                   "mine": my, "buy": false, "action": o.action, "range": o.range()})
        })
        .collect();
    m.insert("auction".into(), json!(lots));
    if game.g1817_rule("capped_private_bids") {
        m.insert(
            "bidCap".into(),
            json!("No bid may exceed the private company's face value (printed rule 4.2; this table plays \"Private bids capped at face value\")"),
        );
    }
    if let Some(seed) = a.seed_money {
        let all: Vec<Value> = a
            .companies
            .iter()
            .map(|c| {
                let value = game.company_idx.get(c.as_str()).map_or(0, |&i| game.companies[i].value);
                json!({"sym": c, "value": value, "start": game.g1817_auction_starting_bid(c)})
            })
            .collect();
        m.insert("seed".into(), json!({"money": seed, "lots": all}));
    }
    if game.g1817_volatility() {
        let biddable: Vec<&String> = a.companies.iter().filter(|c| game.g1817_auction_may_bid(c)).collect();
        m.insert("pyramid".into(), json!({"rows": a.tiered, "biddable": biddable}));
    }
    m.insert(
        "auctionState".into(),
        json!({"lot": a.auctioning_with_bids(), "bidders": a.active_bidders.iter().map(|p| g.site_id(*p)).collect::<Vec<_>>(),
               "cash": player_cash(game, seat)}),
    );
}

/// Stations: the company's (a corporation's home in the stock round, a station in the operating round).
fn token_parts(g: &SiteGame, mine: &[Offer], m: &mut Map<String, Value>, home: bool) {
    let toks: Vec<Value> = of(mine, "place_token")
        .filter_map(|o| {
            let Action::PlaceToken { hex_id, city_index, entity_id } = &o.m.action else { return None };
            let cities = g.game.hex_ref(hex_id).map_or(1, |h| h.tile.cities.len());
            let price = after(g, o).map_or(0, |a| corp_cash(&g.game, entity_id) - corp_cash(&a, entity_id));
            Some(json!({"hex": hex_id, "city": city_index, "cities": cities, "price": price, "home": home, "action": o.action}))
        })
        .collect();
    if !toks.is_empty() {
        m.insert("tokens".into(), json!(toks));
    }
    if home {
        if let Some(p) = g.game.r17().stock.pending_tokens.first() {
            m.insert("homeToken".into(), json!({"corp": p.corp, "name": corp_name(g, &p.corp), "hexes": p.hexes}));
        }
    }
}

/// The par a winning bid gives (BuySellParShares#win_bid: `find_share_price(price / 2)`), as breakpoints from the
/// minimum bid up: [{from: bid, par: price}].
fn par_breaks(g: &SiteGame, lo: i32, hi: i32) -> Vec<Value> {
    let st = g.game.g17();
    let mut out: Vec<Value> = Vec::new();
    let mut last: Option<i32> = None;
    let mut bid = lo;
    while bid <= hi {
        let par = g.game.g1817_find_share_price(bid / 2).and_then(|at| st.market.cell(at)).map(|c| c.price);
        if par != last {
            out.push(json!({"from": bid, "par": par}));
            last = par;
        }
        bid += 5;
    }
    out
}

fn stock_parts(g: &mut SiteGame, seat: u32, mine: &[Offer], m: &mut Map<String, Value>) {
    let pid = g.site_id(seat);
    let game = &g.game;
    let st = &game.r17().stock;
    let cash = player_cash(game, seat);
    // the corporation auction: open one (each startable corporation, its price ranges and the par a bid gives, its
    // home cities) or bid on the one up
    let bids: Vec<&Offer> = of(mine, "bid").collect();
    if !bids.is_empty() || st.auctioning.is_some() || st.winning_bid.is_some() {
        let privates: Vec<Value> = game
            .companies
            .iter()
            .filter(|c| !c.closed && c.owner == EntityId::player(seat))
            .map(|c| json!({"sym": c.sym, "name": c.name, "value": c.value}))
            .collect();
        let mut corps: Vec<(String, Vec<Value>, i32, i32)> = Vec::new();
        for o in &bids {
            let Action::CorporationBid { corporation_sym, .. } = &o.m.action else { continue };
            let Some(r) = o.m.price else { continue };
            let part = json!({"min": r.lo, "max": r.hi, "step": r.step, "action": o.action});
            match corps.iter_mut().find(|x| x.0 == *corporation_sym) {
                Some(x) => {
                    x.1.push(part);
                    x.2 = x.2.min(r.lo);
                    x.3 = x.3.max(r.hi);
                }
                None => corps.push((corporation_sym.clone(), vec![part], r.lo, r.hi)),
            }
        }
        let corps: Vec<Value> = corps
            .into_iter()
            .map(|(c, ranges, lo, hi)| {
                json!({"corp": c, "name": corp_name(g, &c), "min": lo, "max": hi, "ranges": ranges, "pars": par_breaks(g, lo, hi),
                       "homes": g.game.g1817_home_token_locations(&c)})
            })
            .collect();
        let high = st.highest_bid().map(|h| json!({"player": g.site_id(h.player), "name": player_name(g, g.site_id(h.player)), "price": h.price}));
        let my = st.bids.iter().find(|b| b.player == seat).map(|b| b.price);
        m.insert(
            "corpAuction".into(),
            json!({"phase": if st.winning_bid.is_some() { "won" } else if st.auctioning.is_some() { "bid" } else { "open" }, "corp": st.auctioning, "corps": corps, "high": high, "mine": my,
                   "bidders": st.active_bidders.iter().map(|p| g.site_id(*p)).collect::<Vec<_>>(), "cash": cash, "privates": privates,
                   "biddingPower": game.g1817_bidding_power(seat), "maxBid": game.g1817_sr_max_bid(seat), "certs": game.g1817_num_certs(seat),
                   "certLimit": game.cert_limit, "increment": game.fam17().min_bid_increment,
                   "winner": st.winning_bid.as_ref().map(|w| json!({"player": g.site_id(w.player), "corp": w.corp, "price": w.price}))}),
        );
    }
    // the size (2, 5 or 10 shares by phase) with what it needs: tokens and their cost
    let sizes: Vec<&Offer> = of(mine, "choose").collect();
    if !sizes.is_empty() {
        let corp = st.winning_bid.as_ref().map(|w| w.corp.clone()).unwrap_or_default();
        let ccash = corp_cash(game, &corp);
        let opts: Vec<Value> = sizes
            .iter()
            .map(|o| {
                let size = o.action.get("choice").and_then(Value::as_i64).unwrap_or(0);
                let a = after(g, o);
                let tokens = g.game.fam17().tokens_for_size(size as u32);
                let have = g.game.corp_idx.get(corp.as_str()).map_or(0, |&ci| g.game.corporations[ci].tokens.len()) as i64;
                let to_buy = (tokens as i64 - have).max(0);
                json!({"size": size, "name": g.game.fam17().corporation_sizes.iter().find(|(n, _)| *n as i64 == size).map(|(_, s)| *s),
                       "tokens": tokens, "tokensToBuy": to_buy, "tokenCost": g.game.fam17().token_cost, "cost": to_buy as i32 * g.game.fam17().token_cost,
                       "affordable": ccash >= to_buy as i32 * g.game.fam17().token_cost,
                       "price": a.as_ref().and_then(|a| corp_state(a, &corp)["price"].as_i64()), "action": o.action})
            })
            .collect();
        m.insert("sizeChoice".into(), json!({"corp": corp, "name": corp_name(g, &corp), "cash": ccash, "options": opts}));
    }
    // the privates the winner may put into the new corporation (paid at face; the player's negative cash must be
    // covered)
    let assigns: Vec<&Offer> = of(mine, "assign").collect();
    if !assigns.is_empty() {
        let corp = st.winning_bid.as_ref().map(|w| w.corp.clone()).unwrap_or_default();
        let opts: Vec<Value> = assigns
            .iter()
            .map(|o| {
                let co = sval(o.action.get("target"));
                let value = g.game.company_idx.get(co.as_str()).map_or(0, |&i| g.game.companies[i].value);
                let a = after(g, o);
                json!({"company": co, "name": company_name(g, &co), "value": value,
                       "cashAfter": a.as_ref().map(|a| player_cash(a, seat)), "corpCashAfter": a.as_ref().map(|a| corp_cash(a, &corp)), "action": o.action})
            })
            .collect();
        m.insert(
            "subsidiaries".into(),
            json!({"corp": corp, "name": corp_name(g, &corp), "corpCash": corp_cash(&g.game, &corp), "cash": cash,
                   "mustCover": cash < 0, "canPass": of(mine, "pass").next().is_some(), "options": opts}),
        );
    }
    // buys: the treasury's (Ruby's "Treasury") or the market's; a buy that closes a short
    let buys: Vec<Value> = of(mine, "buy_shares")
        .filter(|o| o.action.get("entity_type").and_then(Value::as_str) == Some("player"))
        .filter_map(|o| {
            let Action::BuyShares { corporation_sym, percent, .. } = &o.m.action else { return None };
            let id = o.m.shares.first()?;
            let idx: u32 = id.rsplit_once('_')?.1.parse().ok()?;
            let market = g.game.g1817_share(corporation_sym, idx).is_some_and(|s| s.owner.is_market());
            let closes_short = g.game.g1817_percent_of(&EntityId::player(seat), corporation_sym) < 0;
            let price = after(g, o).map_or(0, |a| cash - player_cash(&a, seat));
            Some(json!({"corp": corporation_sym, "kind": if market { "market" } else { "Treasury" }, "percent": percent, "price": price,
                        "closesShort": closes_short, "floats": false, "action": o.action}))
        })
        .collect();
    if !buys.is_empty() {
        m.insert("buy".into(), json!(buys));
    }
    let sells = sell_list(g, mine, "player");
    if !sells.is_empty() {
        m.insert("sell".into(), json!(sells));
    }
    // shorts: the eligible corporations with the price received; the player's open shorts with their cost to close
    let short_opts: Vec<Value> = of(mine, "short")
        .map(|o| {
            let c = sval(o.action.get("corporation"));
            let got = after(g, o).map_or(0, |a| player_cash(&a, seat) - cash);
            json!({"corp": c, "name": corp_name(g, &c), "receive": got, "price": g.game.g1817_price(&c), "shorts": g.game.g1817_shorts(&c).len(),
                   "action": o.action})
        })
        .collect();
    let me = EntityId::player(seat);
    let open: Vec<Value> = g
        .game
        .corporations
        .iter()
        .filter_map(|c| {
            let n = g.game.g1817_entity_shorts(&me, &c.sym).len();
            (n > 0).then(|| {
                let sp = g.game.g17().shares.share_percent(&c.sym).max(1);
                let close = g.game.g1817_bundle_price(&c.sym, sp);
                json!({"corp": c.sym, "count": n, "closeCost": close})
            })
        })
        .collect();
    if !short_opts.is_empty() || !open.is_empty() {
        let why = if short_opts.is_empty() { Some(short_why(g, seat)) } else { None };
        m.insert("shorts".into(), json!({"eligible": short_opts, "open": open, "why": why}));
    }
    // the corporate actions of the player's corporations: a loan, a share redeemed from the market
    let loans: Vec<Value> = of(mine, "take_loan").map(|o| loan_fact(g, o)).collect();
    if !loans.is_empty() {
        m.insert("loans".into(), json!(loans));
    }
    let redeem: Vec<Value> = of(mine, "buy_shares")
        .filter(|o| o.action.get("entity_type").and_then(Value::as_str) == Some("corporation"))
        .map(|o| {
            let corp = sval(o.action.get("entity"));
            let Action::BuyShares { percent, .. } = &o.m.action else { unreachable!() };
            let price = after(g, o).map_or(0, |a| corp_cash(&g.game, &corp) - corp_cash(&a, &corp));
            json!({"corp": corp, "percent": percent, "price": price, "action": o.action})
        })
        .collect();
    if !redeem.is_empty() {
        m.insert("redeem".into(), json!(redeem));
    }
    if let Some((c, _)) = &g.game.r17().stock.corporate_action {
        m.insert("corporateAction".into(), json!({"corp": c, "name": corp_name(g, c)}));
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
            "short" => bought.push(json!({"corp": corp(), "what": "short"})),
            "sell_shares" => sold.push(json!({"corp": corp(), "pct": a.get("percent")})),
            _ => {}
        }
    }
    let must_sell = g.game.g1817_must_sell(seat);
    m.insert(
        "turn".into(),
        json!({"bought": bought, "sold": sold, "mustSell": if must_sell { json!({"kind": "certs"}) } else { Value::Null },
               "certs": g.game.g1817_num_certs(seat), "certLimit": g.game.cert_limit, "didBuy": g.game.g1817_bought(), "multiOnlyMarket": false}),
    );
}

/// Why the player may short nothing now (Ruby's `can_short?`): the first test that fails for every corporation.
fn short_why(g: &SiteGame, seat: u32) -> String {
    let game = &g.game;
    if game.phase.name == "8" {
        return "No new shorts in phase 8".into();
    }
    if game.g1817_bought() {
        return "Not after buying this turn".into();
    }
    let started: Vec<&crate::entities::Corporation> = game.corporations.iter().filter(|c| super::started(game, &c.sym)).collect();
    if started.iter().all(|c| game.g17().shares.total_shares(&c.sym) <= 2) {
        return "Only 5- and 10-share corporations can be shorted".into();
    }
    if started.iter().all(|c| !game.g17().corps.get(&c.sym).is_some_and(|s| s.operated)) {
        return "Only a corporation that has operated can be shorted".into();
    }
    let _ = seat;
    "No corporation can be shorted now".into()
}

/// A corporation's loan: how many it has and may have, the rate, its cash and price after.
fn loan_fact(g: &SiteGame, o: &Offer) -> Value {
    let corp = sval(o.action.get("entity"));
    let game = &g.game;
    let a = after(g, o);
    let before = corp_state(game, &corp);
    json!({"corp": corp, "name": corp_name(g, &corp), "count": before["loans"], "max": game.g1817_maximum_loans(&corp),
           "rate": game.g1817_interest_rate(), "fixed": game.g17().interest_fixed, "future": game.g1817_future_interest_rate(),
           "rateAfter": a.as_ref().map(|a| a.g1817_future_interest_rate()),
           "cash": before["cash"], "cashAfter": a.as_ref().map(|a| corp_cash(a, &corp)),
           "price": before["price"], "priceAfter": a.as_ref().and_then(|a| corp_state(a, &corp)["price"].as_i64()),
           "loanValue": game.fam17().loan_value, "loansLeft": game.g17().loans.len(), "action": o.action})
}

/// The sales offered (a player's: `entity_type` "player") with their previews.
fn sell_list(g: &SiteGame, mine: &[Offer], by: &str) -> Vec<Value> {
    let game = &g.game;
    of(mine, "sell_shares")
        .filter(|o| o.action.get("entity_type").and_then(Value::as_str) == Some(by))
        .filter_map(|o| {
            let Action::SellShares { corporation_sym, percent, entity_id, .. } = &o.m.action else { return None };
            let seat: u32 = entity_id.parse().ok()?;
            let a = after(g, o)?;
            let price = player_cash(&a, seat) - player_cash(game, seat);
            let before = corp_state(game, corporation_sym);
            let now = corp_state(&a, corporation_sym);
            let pres_before = game.g1817_president(corporation_sym);
            let pres_after = a.g1817_president(corporation_sym);
            let pres = if pres_before != Some(seat) {
                json!({"kind": "none"})
            } else if pres_after == pres_before {
                json!({"kind": "keep", "tie": [], "next": 0})
            } else {
                let to = pres_after.unwrap_or(0);
                json!({"kind": "pass", "to": {"id": g.site_id(to), "name": player_name(g, g.site_id(to)), "pct": a.g1817_percent_of(&EntityId::player(to), corporation_sym)}})
            };
            let sale = json!({"priceFrom": before["price"], "priceTo": now["price"], "left": a.g1817_percent_of(&EntityId::player(seat), corporation_sym),
                              "cellFrom": before["cell"], "cellTo": now["cell"], "pres": pres});
            Some(json!({"corp": corporation_sym, "percent": percent, "price": price, "sale": sale, "action": o.action}))
        })
        .collect()
}

/// The merger and conversion round: convert (the new size, the tokens it needs, the price), merge (each partner of the
/// same president with the new price, size, president and share swap; another president's left out), PostConversion's
/// buys and sales, PostConversionLoans' loans, ReduceTokens' stations.
fn merger_parts(g: &SiteGame, step: Step, ent: &Ent, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    match step {
        Step::Conversion => {
            let Ent::Corp(corp) = ent else { return };
            let before = corp_state(game, corp);
            let convert = of(mine, "convert").next().map(|o| {
                let a = after(g, o);
                let tokens_needed = a.as_ref().and_then(|a| a.g17().round.ma.tokens_needed).unwrap_or(0);
                json!({"from": before["size"], "to": a.as_ref().map(|a| a.g17().shares.total_shares(corp)), "tokensNeeded": tokens_needed,
                       "tokenCost": tokens_needed * game.fam17().token_cost, "price": before["price"], "cash": before["cash"], "action": o.action})
            });
            let merges: Vec<Value> = of(mine, "merge")
                .map(|o| {
                    let partner = sval(o.action.get("corporation"));
                    let a = after(g, o);
                    let pb = corp_state(game, &partner);
                    let swap: Vec<Value> = game
                        .players
                        .iter()
                        .filter_map(|p| {
                            let pe = EntityId::player(p.id);
                            let (s0, p0) = (game.g1817_percent_of(&pe, corp), game.g1817_percent_of(&pe, &partner));
                            if s0 == 0 && p0 == 0 {
                                return None;
                            }
                            let after_pct = a.as_ref().map(|a| a.g1817_percent_of(&pe, corp));
                            Some(json!({"player": g.site_id(p.id), "name": player_name(g, g.site_id(p.id)), "survivor": s0, "partner": p0, "after": after_pct}))
                        })
                        .collect();
                    let after_state = a.as_ref().map(|a| corp_state(a, corp));
                    json!({"partner": partner, "name": corp_name(g, &partner), "partnerState": pb,
                           "after": after_state, "president": after_state.as_ref().and_then(|s| s["president"].as_u64()).map(|p| g.site_id(p as u32)),
                           "swap": swap, "action": o.action})
                })
                .collect();
            let why = if convert.is_none() && merges.is_empty() {
                Some(if before["size"].as_i64() == Some(10) { "A 10-share corporation can't convert" } else { "No corporation of yours can merge with it" })
            } else {
                None
            };
            m.insert("mergerRound".into(), json!({"corp": corp, "name": corp_name(g, corp), "state": before, "convert": convert,
                                                  "merges": merges, "why": why}));
        }
        Step::PostConversion => post_conversion(g, mine, m),
        Step::PostConversionLoans => {
            let loans: Vec<Value> = of(mine, "take_loan").map(|o| loan_fact(g, o)).collect();
            m.insert("loans".into(), json!(loans));
            m.insert("postConversion".into(), json!({"needsMoney": super::view::needs_money(g), "corp": game.ma17().converted,
                                                     "tokensNeeded": game.ma17().tokens_needed, "tokenCost": game.fam17().token_cost}));
        }
        Step::ReduceTokens => reduce_tokens(g, mine, m),
        _ => {}
    }
}

/// PostConversion: the converted corporation's treasury share to buy, the player's shares of it to sell.
fn post_conversion(g: &SiteGame, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let corp = game.ma17().converted.clone().unwrap_or_default();
    let buys: Vec<Value> = of(mine, "buy_shares")
        .map(|o| {
            let seat: u32 = sval(o.action.get("entity")).parse().unwrap_or(0);
            let Action::BuyShares { percent, .. } = &o.m.action else { unreachable!() };
            let price = after(g, o).map_or(0, |a| player_cash(game, seat) - player_cash(&a, seat));
            json!({"corp": corp, "kind": "Treasury", "percent": percent, "price": price,
                   "closesShort": game.g1817_percent_of(&EntityId::player(seat), &corp) < 0, "action": o.action})
        })
        .collect();
    if !buys.is_empty() {
        m.insert("buy".into(), json!(buys));
    }
    let sells = sell_list(g, mine, "player");
    if !sells.is_empty() {
        m.insert("sell".into(), json!(sells));
    }
    m.insert("postConversion".into(), json!({"corp": corp, "name": corp_name(g, &corp), "state": corp_state(game, &corp)}));
}

/// ReduceTokens: the stations to remove (a merged corporation above its limit).
fn reduce_tokens(g: &SiteGame, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let list: Vec<Value> = of(mine, "remove_token")
        .filter_map(|o| {
            let Action::RemoveToken { hex_id, city_index, slot, .. } = &o.m.action else { return None };
            let owner = game
                .hex_ref(hex_id)
                .and_then(|h| h.tile.cities.get(*city_index as usize))
                .and_then(|c| c.tokens.get(*slot as usize).cloned().flatten())
                .map(|t| t.corporation_id.trim_end_matches("@old").to_string());
            Some(json!({"hex": hex_id, "city": city_index, "slot": slot, "corp": owner, "action": o.action}))
        })
        .collect();
    let (surv, others) = game.ma17().removing_tokens.clone().unwrap_or_default();
    m.insert("reduceTokens".into(), json!({"corp": surv, "others": others.iter().map(|x| x.trim_end_matches("@old")).collect::<Vec<_>>(),
                                           "limit": game.fam17().limit_tokens_after_merger, "tokens": list}));
}

/// The acquisition round: offer the player's corporation for sale (or decline), bid on the $10 grid up to the
/// player's maximum (what each of their corporations could pay), the winner's buying corporation, its loans after.
fn acquisition_parts(g: &SiteGame, seat: u32, ent: &Ent, mine: &[Offer], m: &mut Map<String, Value>) {
    let game = &g.game;
    let ma = game.ma17();
    let me = EntityId::player(seat);
    let holdings = |corp: &str| -> Value {
        let pct = game.g1817_percent_of(&me, corp);
        let shares = game.g1817_num_shares_of(&me, corp);
        json!({"percent": pct, "shares": shares, "shorts": game.g1817_entity_shorts(&me, corp).len()})
    };
    if let Some(corp) = &ma.offer {
        let assign = of(mine, "assign").next();
        m.insert(
            "acquisition".into(),
            json!({"phase": "offer", "corp": corp, "name": corp_name(g, corp), "state": corp_state(game, corp),
                   "startingBid": game.g1817_starting_bid(corp), "treasuryCompensation": game.g1817_num_shares_of(&EntityId::corporation(corp), corp) * game.g1817_price(corp).unwrap_or(0),
                   "trains": game.corp_idx.get(corp.as_str()).map(|&ci| game.corporations[ci].trains.iter().map(|t| t.name.clone()).collect::<Vec<_>>()),
                   "action": assign.map(|o| o.action.clone()), "holdings": holdings(corp)}),
        );
        return;
    }
    if let Some(corp) = &ma.auctioning {
        let bid = of(mine, "bid").next();
        let high = ma.bids.iter().max_by_key(|b| b.1).map(|(p, x)| json!({"player": g.site_id(*p), "name": player_name(g, g.site_id(*p)), "price": x}));
        let my = ma.bids.iter().find(|b| b.0 == seat).map(|b| b.1);
        let size = game.g17().shares.total_shares(corp).max(1);
        let lo = bid.and_then(|o| o.m.price.map(|r| r.lo)).unwrap_or_else(|| game.g1817_acq_min_bid(corp));
        let by_company: Vec<Value> = game
            .g1817_presidencies(seat)
            .into_iter()
            .filter(|c| game.g1817_can_acquire(corp, c))
            .map(|c| json!({"corp": c, "name": corp_name(g, &c), "max": game.g1817_max_bid_for_corporation(&c, corp)}))
            .collect();
        m.insert(
            "acquisition".into(),
            json!({"phase": "bid", "corp": corp, "name": corp_name(g, corp), "mode": ma.mode, "state": corp_state(game, corp), "high": high, "mine": my,
                   "bidders": ma.active_bidders.iter().map(|p| g.site_id(*p)).collect::<Vec<_>>(),
                   "min": lo, "max": bid.and_then(|o| o.m.price.map(|r| r.hi)), "step": 10, "byCompany": by_company,
                   "perShareAtMin": lo / size, "holdings": holdings(corp), "payoutAtMin": game.g1817_num_shares_of(&me, corp) * (lo / size),
                   "owner": game.g1817_president(corp).map(|p| g.site_id(p)),
                   "ownerWhenLiquidated": game.g17().owner_when_liquidated.get(corp).and_then(|o| o.player_id()).map(|p| g.site_id(p)),
                   "action": bid.map(|o| o.action.clone()), "range": bid.map(|o| o.range())}),
        );
        return;
    }
    if let Some(buyer) = &ma.buyer {
        let take = of(mine, "take_loan").next().map(|o| loan_fact(g, o));
        let payoff = of(mine, "payoff_loan").next().map(|o| {
            let a = after(g, o);
            json!({"cashAfter": a.as_ref().map(|a| corp_cash(a, buyer)), "action": o.action})
        });
        m.insert(
            "acquisition".into(),
            json!({"phase": "loans", "buyer": buyer, "name": corp_name(g, buyer), "state": corp_state(game, buyer), "unpaidLoans": ma.unpaid_loans,
                   "take": take, "payoff": payoff, "loanValue": game.fam17().loan_value}),
        );
        return;
    }
    if let Some((p, corp, price)) = &ma.winner {
        let buyers: Vec<Value> = of(mine, "merge")
            .map(|o| {
                let b = sval(o.action.get("corporation"));
                json!({"corp": b, "name": corp_name(g, &b), "state": corp_state(game, &b), "max": game.g1817_max_bid_for_corporation(&b, corp), "action": o.action})
            })
            .collect();
        m.insert(
            "acquisition".into(),
            json!({"phase": "buyer", "corp": corp, "name": corp_name(g, corp), "price": price, "winner": g.site_id(*p), "state": corp_state(game, corp), "buyers": buyers}),
        );
    }
    let _ = ent;
}

fn operating_parts(g: &mut SiteGame, bi: usize, step: Step, ent: &Ent, mine: &[Offer], m: &mut Map<String, Value>) {
    let corp = match ent {
        Ent::Corp(c) => c.clone(),
        Ent::Company(co) => g.game.g1817_company_corp(co).unwrap_or_default(),
        Ent::Player(_) => g.game.g1817_or_entity().unwrap_or_default(),
    };
    let _ = bi;
    // loans (the operating corporation may take one any time in its turn; after its interest, the Loan window: pay
    // off, then take)
    let takes: Vec<Value> = of(mine, "take_loan").map(|o| loan_fact(g, o)).collect();
    let payoffs: Vec<Value> = of(mine, "payoff_loan")
        .map(|o| {
            let c = sval(o.action.get("entity"));
            let a = after(g, o);
            json!({"corp": c, "count": corp_state(&g.game, &c)["loans"], "cash": corp_cash(&g.game, &c), "cashAfter": a.as_ref().map(|a| corp_cash(a, &c)),
                   "price": g.game.g1817_price(&c), "priceAfter": a.as_ref().and_then(|a| a.g1817_price(&c)), "rateAfter": a.as_ref().map(|a| a.g1817_future_interest_rate()),
                   "action": o.action})
        })
        .collect();
    if !takes.is_empty() || !payoffs.is_empty() {
        m.insert("loans".into(), json!(takes));
        if !payoffs.is_empty() {
            m.insert("payoff".into(), json!(payoffs));
        }
    }
    // the interest this turn: the rate fixed for the round, what is owed, the loans it would take, liquidation if unpaid
    if !corp.is_empty() && super::started(&g.game, &corp) && g.game.r17().kind == RoundKind::Operating {
        let game = &g.game;
        let owed = game.g1817_interest_owed(&corp);
        let cash = corp_cash(game, &corp);
        let paid = game.or17().paid_loans.contains(&corp);
        let bp = game.g1817_buying_power(&corp);
        let mut auto_loans = 0;
        if !paid && owed > cash {
            // pay_interest!: loans while short and allowed (each raises what is owed)
            let n = game.g17().corps.get(&corp).map_or(0, |c| c.loans.len());
            let left = (game.g1817_maximum_loans(&corp).saturating_sub(n)).min(game.g17().loans.len());
            let mut c = cash;
            let mut k = 0;
            let mut o = owed;
            while o > c && k < left {
                k += 1;
                c += game.fam17().loan_value;
                o = game.g1817_interest_rate() * (n + k) as i32 * game.fam17().loan_value / 100;
            }
            auto_loans = k;
        }
        m.insert(
            "interest".into(),
            json!({"corp": corp, "rate": game.g1817_interest_rate(), "loans": corp_state(game, &corp)["loans"], "owed": owed, "cash": cash, "paid": paid,
                   "autoLoans": auto_loans, "unpayable": !paid && owed > bp, "buyingPower": bp}),
        );
    }
    // track: the corporation's lays and its companies' (mines, the PSM, ranches)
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
            let ab: Vec<Value> = by_company
                .into_iter()
                .map(|(co, hexes)| json!({"company": co, "name": company_name(g, &co), "owner": corp, "hexes": hexes, "teleport": false, "extra": true, "desc": ""}))
                .collect();
            m.insert("abilities".into(), json!(ab));
        }
        if let Some(&ci) = g.game.corp_idx.get(corp.as_str()) {
            m.insert("tilePower".into(), json!(g.game.corporations[ci].cash));
        }
    }
    // bridges: a company's `assign` of a hex
    let bridges: Vec<Value> = of(mine, "assign")
        .map(|o| json!({"company": o.action.get("entity"), "name": company_name(g, &sval(o.action.get("entity"))), "hex": o.action.get("target"), "action": o.action}))
        .collect();
    if !bridges.is_empty() {
        m.insert("bridges".into(), json!(bridges));
    }
    token_parts(g, mine, m, false);
    match step {
        Step::Route => {
            if of(mine, "run_routes").next().is_some() {
                m.insert("routes".into(), json!({"pending": true, "routerOnly": true}));
            }
        }
        Step::Dividend => {
            let divs: Vec<Value> = of(mine, "dividend").map(|o| json!({"kind": sval(o.action.get("kind")), "action": o.action, "preview": dividend_preview(g, &corp, o)})).collect();
            if !divs.is_empty() {
                m.insert("dividend".into(), json!(divs));
            }
        }
        _ => {}
    }
    // trains: the depot's, another corporation of the same president's (an open price)
    if of(mine, "buy_train").next().is_some() {
        let (trains, buy) = train_parts(g, &corp, mine);
        m.insert("trains".into(), trains);
        m.insert("trainBuy".into(), buy);
    }
    let discards: Vec<Value> = of(mine, "discard_train")
        .map(|o| json!({"corp": o.action.get("entity"), "train": o.action.get("train"), "name": super::act::train_info(g, &sval(o.action.get("train"))).0,
                        "own": sval(o.action.get("entity")) == corp, "action": o.action}))
        .collect();
    if !discards.is_empty() {
        m.insert("discard".into(), json!(discards));
    }
}

/// What a dividend does, on a copy: revenue, per share, to the treasury, each holder's (a short pays), the price move.
fn dividend_preview(g: &SiteGame, corp: &str, o: &Offer) -> Value {
    let game = &g.game;
    let Some(a) = after(g, o) else { return Value::Null };
    let revenue = game.g1817_total_revenue();
    let players: Vec<Value> = game
        .players
        .iter()
        .filter_map(|p| {
            let after_cash = a.players.iter().find(|x| x.id == p.id).map_or(p.cash, |x| x.cash);
            (after_cash != p.cash).then(|| json!({"id": g.site_id(p.id), "amount": after_cash - p.cash}))
        })
        .collect();
    let size = game.g17().shares.total_shares(corp).max(1);
    let per = match sval(o.action.get("kind")).as_str() {
        "payout" => revenue / size,
        "half" => (revenue - revenue / 2) / size,
        _ => 0,
    };
    json!({"kind": sval(o.action.get("kind")), "revenue": revenue, "perShare": per, "toTreasury": corp_cash(&a, corp) - corp_cash(game, corp),
           "players": players, "priceFrom": game.g1817_price(corp), "priceTo": a.g1817_price(corp)})
}

/// The depot's trains and the train purchase's facts.
fn train_parts(g: &mut SiteGame, corp: &str, mine: &[Offer]) -> (Value, Value) {
    let game = &g.game;
    let Some(&ci) = game.corp_idx.get(corp) else { return (json!([]), Value::Null) };
    let cash = game.corporations[ci].cash;
    let pres = super::corp_owner(game, corp);
    let pres_cash = pres.map_or(0, |p| player_cash(game, p));
    let discarded: Vec<String> = game.depot.discarded.iter().map(|t| t.id.clone()).collect();
    let bp = game.g1817_buying_power(corp);
    let mut trains = Vec::new();
    let mut others = Vec::new();
    for o in of(mine, "buy_train") {
        let Action::BuyTrain { train_name, price, from, variant, .. } = &o.m.action else { continue };
        let (name, owner) = super::act::train_info(g, train_name);
        if owner == "depot" || from == "depot" {
            let shown = variant.clone().unwrap_or(name.clone());
            // a train beyond the cash is paid with loans the purchase takes (G1817: `buying_power` counts them)
            let loans_needed = if *price > cash { ((price - cash) + game.fam17().loan_value - 1) / game.fam17().loan_value } else { 0 };
            trains.push(json!({"train": train_name, "name": shown, "variant": variant, "price": price, "discarded": discarded.contains(train_name),
                               "short": (price - cash).max(0), "loansNeeded": loans_needed, "mayContribute": false, "presCash": pres_cash,
                               "cheapest": null, "action": o.action}));
        } else {
            let owner_p = game.g1817_president(&owner);
            let face = (game.fam17().trains)().iter().find(|t| t.name == name).map_or(0, |t| t.price);
            let (min, max) = o.m.price.map_or((*price, *price), |r| (r.lo, r.hi));
            others.push(json!({"train": train_name, "name": name, "count": 1, "from": owner, "owner": owner_p.map(|p| g.site_id(p)),
                               "ownerName": owner_p.map(|p| player_name(g, g.site_id(p))), "min": min, "max": max, "face": face,
                               "fixed": if o.m.price.is_none() { json!(price) } else { Value::Null }, "action": o.action, "range": o.range()}));
        }
    }
    let buy = json!({"corp": corp, "cash": cash, "buyingPower": bp, "mustBuy": false, "presidentMayContribute": false,
                     "president": pres.map(|p| player_json(g, p)), "others": others, "exchanges": [], "sell": [],
                     "cheapest": null, "loans": {"count": corp_state(game, corp)["loans"], "max": game.g1817_maximum_loans(corp),
                     "value": game.fam17().loan_value, "rate": game.g1817_interest_rate()},
                     "noTrainLiquidates": corp_trains(game, corp) == 0});
    (json!(trains), buy)
}

/// The moves this player may make out of turn (Ruby's Acquire, PostConversion and PostConversionLoans check no turn;
/// while DiscardTrain blocks, any crowded corporation's discard and the operating corporation's loan).
fn out_of_turn_parts(g: &SiteGame, seat: u32, oot: &[Offer], m: &mut Map<String, Value>) {
    let list: Vec<Value> = oot
        .iter()
        .map(|o| {
            let t = atype(&o.action);
            let mut x = json!({"type": t, "action": o.action, "range": o.range()});
            match t {
                "bid" => x["corp"] = o.action["corporation"].clone(),
                "buy_shares" | "sell_shares" => {
                    let seat2: u32 = sval(o.action.get("entity")).parse().unwrap_or(seat);
                    x["price"] = json!(after(g, o).map_or(0, |a| (player_cash(&g.game, seat2) - player_cash(&a, seat2)).abs()));
                    x["percent"] = o.action["percent"].clone();
                }
                "discard_train" => x["name"] = json!(super::act::train_info(g, &sval(o.action.get("train"))).0),
                _ => {}
            }
            x
        })
        .collect();
    m.insert("outOfTurn".into(), json!(list));
}

/// The merger-pass program's choices (the Auto tab): the player's corporations for the merger and acquisition rounds.
pub fn merger_pass_fact(g: &SiteGame, seat: u32) -> Value {
    let game = &g.game;
    let mine: Vec<String> = game.g1817_presidencies(seat);
    let mr: Vec<&String> = mine.iter().filter(|c| game.g1817_merge_corporations().contains(c)).collect();
    let ar: Vec<&String> = mine.iter().filter(|c| game.corp_idx.get(c.as_str()).is_some_and(|&ci| game.corporations[ci].floated)).collect();
    json!({"rounds": [{"round": "MR", "name": "Merger and Conversion Round", "corps": mr}, {"round": "AR", "name": "Acquisition Round", "corps": ar}],
           "options": ["disable_others"]})
}

/// The tile lays on a hex for the operating corporation or one of its companies (`via`): each tile (Ruby's instance) in
/// each rotation, with its cost and action.
pub fn tile_options(g: &mut SiteGame, hex: &str, via: Option<&str>) -> Result<Value, String> {
    let mine = offers(g, CrossPlayerPolicy::RESTRICTED);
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
        let cost = after(g, o).map_or(0, |a| {
            let corp = g.operator_of(&sval(o.action.get("entity")));
            corp_cash(&g.game, &corp) - corp_cash(&a, &corp)
        });
        out.push(json!({"tile": id, "name": name, "rotation": o.action.get("rotation"), "cost": cost, "terrain": [], "action": o.action}));
    }
    Ok(json!(out))
}

/// The router's best run for the operating corporation (the one run `act` takes): {action, revenue, routes (+track)}.
pub fn auto_route(g: &mut SiteGame) -> Value {
    let Some((_, Step::Route, Ent::Corp(corp))) = super::active(&g.game) else { return Value::Null };
    if !g.game.g1817_route_actions(&Ent::Corp(corp.clone())).contains(&"run_routes") {
        return Value::Null;
    }
    let routes = super::act::router_run(g, &corp);
    let posted = json!({"type": "run_routes", "entity": corp, "entity_type": "corporation",
                        "routes": routes.iter().map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes})).collect::<Vec<_>>()});
    let checked = match super::act::checked_run(g, &posted) {
        Ok(x) => x,
        Err(_) => return Value::Null,
    };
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

/// Every offered move of the players to act (own-only), as site JSON (the out-of-turn moves aside).
pub fn legal_actions(g: &mut SiteGame) -> Value {
    let mut out: Vec<Value> = Vec::new();
    for pid in super::menu_players(g) {
        let m = menu(g, pid);
        if let Some(list) = m.get("moves").and_then(Value::as_array) {
            for x in list {
                if x.get("outOfTurn").and_then(Value::as_bool) == Some(true) {
                    continue;
                }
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
