//! 1871 stock-round tests: the Union Bank's purchase (once a round, its cash
//! first, its owner's for the rest), sales (after operating, 30% a turn, in
//! blocks, before a purchase, a row down each), the presidency swap of a
//! partial president's bundle, par (a tranche slot, the column-1 cells), the
//! PEIR hand-off when a PEIR-homed company floats, the exchanges, must-sell
//! over the cert limit. The states are built from an auction played to the
//! first stock round, then set by hand where a stock round after an
//! operating round is needed (the operating round is a later stage; the
//! corpus check, scripts/g1871_sr_check.py, plays every recorded stock round
//! from Ruby's state).

use std::collections::HashMap;

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::pool::Bundle;
use super::shares::ub_id;
use super::stock::TurnAct;
use super::{Ent, Pending, RoundKind, PEIR};

fn game(n: u32, seed: u64) -> BaseGame {
    let ids: Vec<u32> = (1..=n).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("P{i}"))).collect();
    let mut g = BaseGame::build_seeded(data::TITLE, ids, names, vec![], Some(seed));
    g.g71m().park_at_or = true;
    // the auction: the pile's first company offered, everyone passes
    let mut k = 0;
    while g.r71().kind == RoundKind::Auction {
        k += 1;
        assert!(k < 500);
        let p = cur(&g);
        let a = match &g.r71().auction.auctioning {
            None => Action::Offer { entity_id: p.to_string(), company_sym: g.g71().unsold[&p][0].clone() },
            Some(_) => Action::Pass { entity_id: p.to_string() },
        };
        g.process_action_internal(&a).unwrap();
    }
    g
}

fn cur(g: &BaseGame) -> u32 {
    match g.g1871_round_entity() {
        Some(Ent::Player(p)) => p,
        e => panic!("no player entity: {e:?}"),
    }
}

/// Make it `pid`'s turn (Round::Stock#start_entity for that player).
fn turn_of(g: &mut BaseGame, pid: u32) {
    let i = g.r71().entities.iter().position(|&p| p == pid).unwrap();
    let r = g.r71m();
    r.entity_index = i;
    for p in r.passed.iter_mut() {
        *p = false;
    }
    g.g1871_bsps_setup();
    g.g1871_skip_steps();
}

fn act(g: &mut BaseGame, a: Action, p: Pending) -> Result<(), GameError> {
    g.g1871_set_pending(p);
    g.g1871_process_action(&a)
}

fn act_buy(g: &mut BaseGame, pid: u32, corp: &str, share: usize, p: Pending) -> Result<(), GameError> {
    let a = buy(pid, corp, index(g, share));
    act(g, a, p)
}

fn buy(pid: u32, corp: &str, idx: usize) -> Action {
    Action::BuyShares {
        entity_id: pid.to_string(),
        corporation_sym: corp.to_string(),
        shares: vec![],
        percent: 10,
        source: "auto".into(),
        share_indices: vec![idx],
    }
}

fn sell(pid: u32, corp: &str, idx: &[usize], percent: i32) -> (Action, Pending) {
    (
        Action::SellShares {
            entity_id: pid.to_string(),
            corporation_sym: corp.to_string(),
            shares: vec![],
            percent: percent as u8,
            share_indices: idx.to_vec(),
        },
        Pending { percent: Some(percent), ..Pending::default() },
    )
}

/// The first `n` market shares of `corp` to `to`, free (with the presidency
/// check).
fn give(g: &mut BaseGame, corp: &str, n: usize, to: &EntityId) -> Vec<usize> {
    give_with(g, corp, n, to, true)
}

/// [`give`], with or without the presidency check.
fn give_with(g: &mut BaseGame, corp: &str, n: usize, to: &EntityId, president_change: bool) -> Vec<usize> {
    let ids: Vec<usize> = g.g71().shares.shares_of(&EntityId::market(), corp).into_iter().take(n).collect();
    for &i in &ids {
        g.g1871_transfer_shares(&[i], to, president_change);
    }
    ids
}

fn index(g: &BaseGame, i: usize) -> usize {
    g.g71().shares.all[i].index as usize
}

fn check_holders(g: &BaseGame) {
    super::fuzz::check_holders(g);
}

#[test]
fn the_union_bank_buys_once_a_round_its_cash_first() {
    let mut g = game(3, 11);
    let owner = g.g1871_ub_owner().expect("the Union Bank is sold in the auction");
    turn_of(&mut g, owner);
    let ml = g.g1871_mainline();
    let price = g.g1871_price(&ml).unwrap();
    g.g71m().ub_cash = 30;
    g.g1871_player_mut(owner).cash = 100;
    let i = g.g71().shares.shares_of(&EntityId::market(), &ml)[0];
    let ub = Pending { purchase_for: Some(-1), borrow_from: Some(owner as i64), ..Pending::default() };
    act_buy(&mut g, owner, &ml, i, ub.clone()).unwrap();
    assert_eq!(g.g71().shares.all[i].owner, ub_id());
    assert_eq!(g.g71().ub_cash, 0, "the Union Bank pays all it has");
    assert_eq!(g.g1871_player_cash(owner), 100 - (price - 30), "its owner the rest");
    assert!(g.r71().bank_bought);
    assert!(g.g71().leniencies.is_empty());
    check_holders(&g);
    // no second Union Bank purchase on offer this round
    turn_of(&mut g, owner);
    let moves = g.g1871_legal_moves();
    assert!(moves.iter().all(|m| m.pending.purchase_for.is_none()), "a second Union Bank purchase offered");
    // Ruby takes one (process_buy_shares does not check): a noted leniency
    let j = g.g71().shares.shares_of(&EntityId::market(), &ml)[0];
    g.g1871_player_mut(owner).cash = 500;
    act_buy(&mut g, owner, &ml, j, ub).unwrap();
    assert!(g.g71().leniencies.iter().any(|l| l.contains("second purchase for the Union Bank")));
}

#[test]
fn a_purchase_for_another_player_is_refused() {
    let mut g = game(3, 12);
    let p = cur(&g);
    let other = g.players.iter().map(|x| x.id).find(|&x| x != p).unwrap();
    let ml = g.g1871_mainline();
    let i = g.g71().shares.shares_of(&EntityId::market(), &ml)[0];
    let pend = Pending { purchase_for: Some(other as i64), ..Pending::default() };
    let before = g.g1871_snapshot_value(false).unwrap();
    assert!(act_buy(&mut g, p, &ml, i, pend).is_err());
    assert_eq!(g.g1871_snapshot_value(false).unwrap(), before);
}

#[test]
fn sales_after_operating_thirty_percent_a_turn_in_blocks() {
    let mut g = game(4, 13);
    let ml = g.g1871_mainline();
    let p = cur(&g);
    let me = EntityId::player(p);
    // (no presidency check: the seller stays a plain holder)
    let ids = give_with(&mut g, &ml, 4, &me, false);
    turn_of(&mut g, p);
    let (a, pe) = sell(p, &ml, &[index(&g, ids[0])], 10);
    assert!(act(&mut g, a, pe).is_err(), "no sale before the Mainline operated");
    g.g71m().corps.get_mut(&ml).unwrap().operated = true;
    turn_of(&mut g, p);
    let four: Vec<usize> = ids.iter().map(|&i| index(&g, i)).collect();
    let (a, pe) = sell(p, &ml, &four, 40);
    assert!(act(&mut g, a, pe).is_err(), "40% in a turn");
    let at = g.g71().corps[&ml].price.unwrap();
    let cash = g.g1871_player_cash(p);
    let price = g.g1871_price(&ml).unwrap();
    let (a, pe) = sell(p, &ml, &four[..3], 30);
    act(&mut g, a, pe).unwrap();
    assert_eq!(g.g1871_player_cash(p), cash + 3 * price);
    assert_eq!(g.g71().corps[&ml].price.unwrap(), (at.0 + 1, at.1), "one row down for the block");
    assert_eq!(g.r71().stock.current_actions, vec![TurnAct::Sell { corp: ml.clone(), percent: 30 }]);
    let (a, pe) = sell(p, &ml, &four[3..], 10);
    assert!(act(&mut g, a, pe).is_err(), "a second block of the same company in a turn");
    check_holders(&g);
    // the next turn: sold this round, so no buy of it; and no sale after a buy
    turn_of(&mut g, p);
    let i = g.g71().shares.shares_of(&EntityId::market(), &ml)[0];
    assert!(act_buy(&mut g, p, &ml, i, Pending::default()).is_err(), "a buy of a company sold this round");
}

#[test]
fn no_sale_after_a_purchase() {
    let mut g = game(3, 14);
    let (ml, sl) = (g.g1871_mainline(), g.g1871_shortline());
    let p = cur(&g);
    let ids = give(&mut g, &ml, 1, &EntityId::player(p));
    g.g71m().corps.get_mut(&ml).unwrap().operated = true;
    g.g1871_player_mut(p).cash = 500;
    turn_of(&mut g, p);
    let i = g.g71().shares.shares_of(&EntityId::market(), &sl)[0];
    act_buy(&mut g, p, &sl, i, Pending::default()).unwrap();
    if g.g1871_round_entity() == Some(Ent::Player(p)) {
        let (a, pe) = sell(p, &ml, &[index(&g, ids[0])], 10);
        assert!(act(&mut g, a, pe).is_err(), "sell_buy: no sale after a purchase");
    }
}

#[test]
fn a_presidents_partial_bundle_swaps_the_presidency() {
    let mut g = game(3, 15);
    let ml = g.g1871_mainline();
    let pres = g.g71().corps[&ml].owner.player_id().unwrap();
    let other = g.players.iter().map(|x| x.id).find(|&x| x != pres).unwrap();
    // the president down to the certificate and one share; another player at 20%
    let pres_e = EntityId::player(pres);
    for i in g.g71().shares.shares_of(&pres_e, &ml) {
        if !g.g71().shares.all[i].president {
            g.g1871_transfer_shares(&[i], &EntityId::market(), false);
        }
    }
    give(&mut g, &ml, 1, &pres_e);
    give(&mut g, &ml, 2, &EntityId::player(other));
    assert_eq!(g.g71().corps[&ml].owner, pres_e);
    g.g71m().corps.get_mut(&ml).unwrap().operated = true;
    turn_of(&mut g, pres);
    let mine = g.g71().shares.shares_of(&pres_e, &ml);
    // [plain 10%, the president's 20%] as a 20% bundle (all_bundles_for_corporation's partial bundle)
    let bundles = g.g1871_bundles_for_corporation(&pres_e, &ml);
    let partial = bundles.iter().find(|b| b.percent == 20 && b.shares.len() == 2).expect("the partial bundle").clone();
    assert!(g.g1871_can_sell(&pres_e, &partial));
    let idx: Vec<usize> = partial.shares.iter().map(|&i| index(&g, i)).collect();
    let (a, pe) = sell(pres, &ml, &idx, 20);
    act(&mut g, a, pe).unwrap();
    assert_eq!(g.g71().corps[&ml].owner, EntityId::player(other), "the 20% holder becomes president");
    assert_eq!(g.g71().shares.percent_of(&pres_e, &ml), 10, "the old president keeps 10%");
    assert_eq!(g.g71().shares.percent_of(&EntityId::player(other), &ml), 20);
    assert!(g.g71().shares.presidents_share(&ml).unwrap().owner == EntityId::player(other));
    assert!(mine.len() == 2);
    check_holders(&g);
}

#[test]
fn par_needs_a_tranche_slot_and_a_column_1_cell() {
    let mut g = game(3, 16);
    let p = cur(&g);
    g.g1871_player_mut(p).cash = 500;
    let corp = g.g71().corporations[2].clone();
    let par = |price: i32, id: &str| {
        (
            Action::Par { entity_id: p.to_string(), corporation_sym: corp.clone(), share_price: price },
            Pending { share_price_id: Some(id.to_string()), ..Pending::default() },
        )
    };
    let (a, pe) = par(80, "80,3,1");
    assert!(act(&mut g, a, pe).is_err(), "no tranche slot before the Mainline and the Shortline operate");
    let (ml, sl) = (g.g1871_mainline(), g.g1871_shortline());
    for c in [&ml, &sl] {
        g.g71m().corps.get_mut(c).unwrap().operated = true;
    }
    turn_of(&mut g, p);
    assert!(g.g1871_bsps_actions(&Ent::Player(p)).contains(&"par"));
    let (a, pe) = par(74, "74,4,1");
    act(&mut g, a, pe).unwrap();
    assert_eq!(g.g1871_price(&corp), Some(74));
    assert_eq!(g.g1871_player_cash(p), 500 - 148);
    assert_eq!(g.g71().corps[&corp].owner, EntityId::player(p));
    assert_eq!(g.g71().tranches[1], vec![Some(corp.clone())]);
    assert_eq!(g.g71().current_tranch_index, 2);
    assert!(g.g71().leniencies.is_empty());
    check_holders(&g);
}

#[test]
fn a_peir_company_floating_hands_off_its_peir_share() {
    let mut g = game(4, 17);
    let (ml, sl) = (g.g1871_mainline(), g.g1871_shortline());
    for c in [&ml, &sl] {
        g.g71m().corps.get_mut(c).unwrap().operated = true;
    }
    let corp = g.g71().corporations[2].clone();
    let p_company = g.g1871_p_company_of(&corp).unwrap();
    let peir_holder = g.companies[g.g1871_co_idx(&p_company).unwrap()].owner.clone();
    let p = cur(&g);
    g.g1871_player_mut(p).cash = 1000;
    let (a, pe) = (
        Action::Par { entity_id: p.to_string(), corporation_sym: corp.clone(), share_price: 80 },
        Pending { share_price_id: Some("80,3,1".into()), ..Pending::default() },
    );
    act(&mut g, a, pe).unwrap();
    // 50% sold by hand, then a buy to 60%: the float
    let buyer = g.players.iter().map(|x| x.id).find(|&x| x != p).unwrap();
    give(&mut g, &corp, 3, &EntityId::player(buyer));
    g.g1871_player_mut(buyer).cash = 1000;
    turn_of(&mut g, buyer);
    let i = g.g71().shares.shares_of(&EntityId::market(), &corp)[0];
    let home = g.g1871_home(&corp);
    let peir_tokens = g.corporations[g.g1871_ci(PEIR)].tokens.len();
    let held = g.g71().shares.percent_of(&peir_holder, &corp) + if peir_holder == EntityId::player(buyer) { 10 } else { 0 };
    act_buy(&mut g, buyer, &corp, i, Pending::default()).unwrap();
    assert!(g.corporations[g.g1871_ci(&corp)].floated);
    assert_eq!(g.corporations[g.g1871_ci(&corp)].cash, 800, "ten shares at 80");
    assert!(g.companies[g.g1871_co_idx(&p_company).unwrap()].closed);
    assert_eq!(g.g71().peir_shares.len(), 4);
    assert_eq!(g.g71().corps[PEIR].forced_share_percent, Some(25));
    for s in &g.g71().peir_shares {
        let i = g.g1871_share_by_id(s).unwrap();
        assert_eq!(g.g71().shares.all[i].percent, 25);
    }
    assert_eq!(g.corporations[g.g1871_ci(PEIR)].tokens.len(), peir_tokens - 1, "the PEIR token destroyed");
    let hi = g.hex_idx[home];
    let city_corps: Vec<String> =
        g.hexes[hi].tile.cities[0].tokens.iter().flatten().map(|t| t.corporation_id.clone()).collect();
    assert_eq!(city_corps, vec![corp.clone()], "the home token in its place");
    // the PEIR share's holder got a market share of the company
    assert_eq!(g.g71().shares.percent_of(&peir_holder, &corp), held + 10);
    check_holders(&g);
}

#[test]
fn an_exchange_closes_the_company_and_leaves_the_turn_open() {
    let mut g = game(3, 18);
    let co = ["MC", "VR", "SB"]
        .into_iter()
        .find(|c| g.g1871_co_idx(c).map_or(false, |i| g.companies[i].owner.player_id().is_some()))
        .unwrap();
    let owner = g.companies[g.g1871_co_idx(co).unwrap()].owner.player_id().unwrap();
    turn_of(&mut g, owner);
    let sl = g.g1871_shortline();
    let cands = g.g1871_exchange_candidates(co);
    assert_eq!(cands.len(), 1);
    let i = cands[0];
    assert!(!g.g71().shares.all[i].buyable);
    let a = Action::BuyShares {
        entity_id: co.to_string(),
        corporation_sym: sl.clone(),
        shares: vec![],
        percent: 10,
        source: "auto".into(),
        share_indices: vec![index(&g, i)],
    };
    act(&mut g, a, Pending { entity_type: Some("company".into()), ..Pending::default() }).unwrap();
    assert!(g.companies[g.g1871_co_idx(co).unwrap()].closed);
    assert_eq!(g.g71().shares.all[i].owner, EntityId::player(owner));
    assert!(g.g71().shares.all[i].buyable);
    if co == "VR" {
        assert!(g.g71().blockers.is_empty(), "VR's block on N18 lifted");
    }
    assert_eq!(g.r71().stock.current_actions, vec![TurnAct::Exchange]);
    assert_eq!(g.r71().last_to_act, None, "Ruby reads the closed company's player: nil");
    assert_eq!(g.g1871_round_entity(), Some(Ent::Player(owner)), "the turn goes on");
    // a pass now is no pass for the order
    act(&mut g, Action::Pass { entity_id: owner.to_string() }, Pending::default()).unwrap();
    assert!(!g.r71().pass_order.contains(&owner));
    assert!(!g.g1871_player_passed(owner));
    check_holders(&g);
}

#[test]
fn over_the_cert_limit_only_sales() {
    let mut g = game(3, 19);
    let ml = g.g1871_mainline();
    let p = cur(&g);
    give(&mut g, &ml, 2, &EntityId::player(p));
    g.g71m().corps.get_mut(&ml).unwrap().operated = true;
    g.g71m().cert_limit = Some(1);
    turn_of(&mut g, p);
    assert_eq!(g.g1871_bsps_actions(&Ent::Player(p)), vec!["sell_shares"]);
    // the player's moves are sales; Ruby's Exchange step (not blocking) still
    // lists the player's companies' exchanges
    let moves = g.g1871_legal_moves();
    assert!(moves.iter().any(|m| m.action.action_type() == "sell_shares"));
    for m in &moves {
        let exchange = m.action.action_type() == "buy_shares" && m.pending.entity_type.as_deref() == Some("company");
        assert!(m.action.action_type() == "sell_shares" || exchange, "{:?}", m.action);
        if exchange {
            assert!(!g.g1871_exchange_actions(&Ent::Company(m.action.entity_id().to_string())).is_empty());
        }
    }
}

#[test]
fn the_unlimited_pool_rule() {
    // `fit_in_bank?`: the market at most 80% after a sale (MARKET_SHARE_LIMIT);
    // no limit under `pdf_unlimited_pool`. (A stock-round sale never reaches
    // the limit: the market can pass 80% only with the president's
    // certificate, which `can_dump?` lets go only to another 20% holder, so
    // the two readings play the same; the port log says so.)
    for (rules, ok) in [(vec![], false), (vec!["pdf_unlimited_pool".to_string()], true)] {
        let mut g = game(3, 20);
        g.optional_rules = rules;
        let ml = g.g1871_mainline();
        let in_market = g.g71().shares.percent_of(&EntityId::market(), &ml);
        let b = Bundle { corp: ml.clone(), shares: vec![0], percent: 81 - in_market };
        assert_eq!(g.g1871_fit_in_bank(&b), ok, "rules {:?}", g.optional_rules);
        let b = Bundle { corp: ml, shares: vec![0], percent: 80 - in_market };
        assert!(g.g1871_fit_in_bank(&b));
    }
}

#[test]
fn the_presidents_certificate_is_never_sold_under_the_printed_rules() {
    for pdf in [false, true] {
        let mut g = game(3, 15);
        if pdf {
            g.optional_rules = vec!["pdf_no_presidents_certificate_sale".to_string()];
        }
        let ml = g.g1871_mainline();
        let pres = g.g71().corps[&ml].owner.player_id().unwrap();
        let other = g.players.iter().map(|x| x.id).find(|&x| x != pres).unwrap();
        let pres_e = EntityId::player(pres);
        for i in g.g71().shares.shares_of(&pres_e, &ml) {
            if !g.g71().shares.all[i].president {
                g.g1871_transfer_shares(&[i], &EntityId::market(), false);
            }
        }
        give(&mut g, &ml, 1, &pres_e);
        give(&mut g, &ml, 2, &EntityId::player(other));
        g.g71m().corps.get_mut(&ml).unwrap().operated = true;
        turn_of(&mut g, pres);
        let with_cert: Vec<Bundle> = g
            .g1871_bundles_for_corporation(&pres_e, &ml)
            .into_iter()
            .filter(|b| g.g1871_bundle_pres(b).is_some() && g.g1871_can_sell(&pres_e, b))
            .collect();
        assert_eq!(with_cert.is_empty(), pdf, "pdf {pdf}: {with_cert:?}");
        let offered = g.g1871_legal_moves().iter().any(|m| {
            matches!(&m.action, Action::SellShares { share_indices, .. } if share_indices.contains(&0))
        });
        assert_eq!(offered, !pdf);
    }
}

#[test]
fn presidency_ties_code_and_printed_reading() {
    for pdf in [false, true] {
        let mut g = game(3, 21);
        if pdf {
            g.optional_rules = vec!["pdf_presidency_ties_in_turn_order".to_string()];
        }
        let ml = g.g1871_mainline();
        let x = g.g71().corps[&ml].owner.player_id().unwrap();
        let others: Vec<u32> = g.players.iter().map(|p| p.id).filter(|&p| p != x).collect();
        let (y, z) = (others[0], others[1]);
        // every plain Mainline share to the market, then X 30% (the certificate and one), Y and Z 30% each
        for i in g.g71().shares.of_corp(&ml) {
            let s = &g.g71().shares.all[i];
            if !s.president && !s.owner.is_market() {
                g.g1871_transfer_shares(&[i], &EntityId::market(), false);
            }
        }
        give_with(&mut g, &ml, 1, &EntityId::player(x), false);
        give_with(&mut g, &ml, 3, &EntityId::player(y), false);
        give_with(&mut g, &ml, 3, &EntityId::player(z), false);
        // turn order Z, X, Y: after X comes Y; the first is Z
        let order = [z, x, y];
        g.players.sort_by_key(|p| order.iter().position(|&o| o == p.id).unwrap());
        g.r71m().entities = order.to_vec();
        g.g71m().corps.get_mut(&ml).unwrap().operated = true;
        turn_of(&mut g, x);
        let mine: Vec<usize> = g.g71().shares.shares_of(&EntityId::player(x), &ml);
        let plain = *mine.iter().find(|&&i| !g.g71().shares.all[i].president).unwrap();
        let (a, pe) = sell(x, &ml, &[index(&g, plain)], 10);
        act(&mut g, a, pe).unwrap();
        let want = if pdf { z } else { y };
        assert_eq!(g.g71().corps[&ml].owner, EntityId::player(want), "pdf {pdf}");
        check_holders(&g);
    }
}

/// Upstream c6f8bd434 ("[1871] Add support for auto-floating from market", 2026-12-14; its spec
/// auto_buy_shares_spec.rb "keeps an exchange private owner on turn with pass instead of buy_shares after buying"):
/// an exchange company's owner who can no longer buy keeps the turn with `pass` alone, and a player's `buy_shares`
/// is then refused (it was listed, through `can_exchange_any?`, before).
#[test]
fn an_exchange_owner_who_cannot_buy_keeps_the_turn_with_pass_only() {
    let mut g = game(3, 18);
    let co = ["MC", "VR", "SB"]
        .into_iter()
        .find(|c| g.g1871_co_idx(c).map_or(false, |i| g.companies[i].owner.player_id().is_some()))
        .unwrap();
    let owner = g.companies[g.g1871_co_idx(co).unwrap()].owner.player_id().unwrap();
    turn_of(&mut g, owner);
    let ml = g.g1871_mainline();
    let acts = g.g1871_bsps_actions(&Ent::Player(owner));
    assert!(acts.contains(&"buy_shares") && acts.contains(&"pass"), "{acts:?}");
    let first = g.g71().shares.shares_of(&EntityId::market(), &ml)[0];
    act_buy(&mut g, owner, &ml, first, Pending::default()).unwrap();
    assert_eq!(g.g1871_round_entity(), Some(Ent::Player(owner)), "the exchange keeps the turn open");
    let acts = g.g1871_bsps_actions(&Ent::Player(owner));
    assert!(!acts.contains(&"buy_shares"), "{acts:?}");
    assert!(acts.contains(&"pass"), "{acts:?}");
    // the generator offers no player purchase, and a posted one is refused as Ruby refuses it (the step's
    // actions no longer list buy_shares)
    assert!(g.g1871_legal_moves().iter().all(|m| !(m.action.action_type() == "buy_shares" && m.pending.entity_type.as_deref() != Some("company"))));
    let next = g.g71().shares.shares_of(&EntityId::market(), &ml)[0];
    assert!(act_buy(&mut g, owner, &ml, next, Pending::default()).is_err());
    // the company's exchange is still on offer
    assert!(g.g1871_legal_moves().iter().any(|m| m.pending.entity_type.as_deref() == Some("company")));
    check_holders(&g);
}
