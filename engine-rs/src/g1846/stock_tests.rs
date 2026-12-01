//! The stock round's in-crate tests: par (the president's certificate at
//! twice the par, the home token, IC's subsidy), the treasury and pool buys,
//! a president's sale (the price one step left, the presidency), the close
//! cell, the end-of-round moves, and R17 — the receivership certificate
//! buy, with one and with two shares held: the printed "virtual 10%" (rules
//! 7.13 NOTE; Caleb's decision, 2026-12-01), the certificates and the
//! `share_holders` hash agreeing (Ruby's own answer for the same two
//! positions, the hash 10% off with two shares held, is in
//! scripts/g1846_r17_ruby.rb). The checks
//! against Ruby are `scripts/ruby_diff.py --title 1846` and
//! tests/test_g1846_stock.py.

use std::collections::HashMap;

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::corp::Bundle;
use super::{Ent, RoundKind};

pub(crate) fn new_game(n: u32, seed: u64) -> BaseGame {
    let ids: Vec<u32> = (1..=n).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("P{i}"))).collect();
    BaseGame::build_seeded("1846", ids, names, Vec::new(), Some(seed))
}

/// Play the draft: each chooser takes a Pass card if offered one, else the
/// first card (the last company: taken at once).
pub(crate) fn to_stock_round(g: &mut BaseGame) {
    while g.r46().kind == RoundKind::Draft {
        let Some(Ent::Player(pid)) = g.g1846_round_entity() else { panic!("no drafter") };
        let offer = g.g1846_draft_available();
        let c = offer.iter().find(|c| c.starts_with("Pass")).unwrap_or(&offer[0]).clone();
        g.g1846_process_action(&Action::Bid { entity_id: pid.to_string(), company_sym: c, price: 0 }).unwrap();
    }
    assert_eq!(g.r46().kind, RoundKind::Stock);
}

/// Every corporation's `share_holders` equals its certificates (Ruby's
/// agree on every path; the receivership buy, R17, too since the printed "virtual 10%").
pub(crate) fn check_holders(g: &BaseGame) {
    let st = g.g46();
    for corp in &st.corporations {
        for (owner, pct) in st.shares.holders.get(corp).into_iter().flatten() {
            let certs = st.shares.percent_of(owner, corp);
            assert_eq!(certs, *pct, "{corp}: share_holders[{}] {pct} vs certificates {certs}", owner.0);
        }
        let total: i32 = st.shares.all.iter().filter(|s| &s.corp == corp && !s.owner.is_none()).map(|s| s.percent).sum();
        assert_eq!(total, 100, "{corp}: certificates sum to {total}");
    }
}

/// Make it `pid`'s turn in the stock round (Round::Stock#start_entity).
pub(crate) fn turn_of(g: &mut BaseGame, pid: u32) {
    let idx = g.r46().entities.iter().position(|e| e == &pid.to_string()).unwrap();
    let k = g.r46().steps.len();
    let r = g.r46m();
    r.entity_index = idx;
    for i in 0..k {
        r.passed[i] = false;
        r.acted[i] = false;
    }
    g.g1846_bsps_setup();
    g.g1846_sync_round_view();
}

pub(crate) fn par(g: &mut BaseGame, pid: u32, corp: &str, price: i32) {
    turn_of(g, pid);
    g.g1846_process_action(&Action::Par { entity_id: pid.to_string(), corporation_sym: corp.into(), share_price: price })
        .unwrap_or_else(|e| panic!("par {corp}: {}", e.message));
}

pub(crate) fn buy(g: &mut BaseGame, pid: u32, corp: &str, index: usize, percent: u8) -> Result<(), String> {
    g.g1846_process_action(&Action::BuyShares {
        entity_id: pid.to_string(),
        corporation_sym: corp.into(),
        shares: Vec::new(),
        percent,
        source: "auto".into(),
        share_indices: vec![index],
    })
    .map_err(|e| e.message)
}

fn sell(g: &mut BaseGame, pid: u32, corp: &str, indices: Vec<usize>, percent: u8) -> Result<(), String> {
    g.g1846_process_action(&Action::SellShares {
        entity_id: pid.to_string(),
        corporation_sym: corp.into(),
        shares: Vec::new(),
        percent,
        share_indices: indices,
    })
    .map_err(|e| e.message)
}

pub(crate) fn give_cash(g: &mut BaseGame, pid: u32, cash: i32) {
    g.g1846_player_mut(pid).cash = cash;
}

/// A corporation in play (not IC, so no subsidy).
pub(crate) fn a_corp(g: &BaseGame) -> String {
    g.g46().corporations.iter().find(|c| c.as_str() != "IC").unwrap().clone()
}

fn holder(g: &BaseGame, corp: &str, owner: &EntityId) -> i32 {
    g.g46().shares.holders.get(corp).and_then(|h| h.iter().find(|(o, _)| o == owner).map(|x| x.1)).unwrap_or(0)
}

#[test]
fn par_buys_the_presidents_certificate_and_places_the_home_token() {
    let mut g = new_game(4, 11);
    to_stock_round(&mut g);
    let corp = a_corp(&g);
    give_cash(&mut g, 1, 400);
    let bank = g.bank.cash;
    par(&mut g, 1, &corp, 100);
    let ci = g.g1846_ci(&corp);
    assert_eq!(g.g1846_player_cash(1), 200);
    assert_eq!(g.corporations[ci].cash, 200, "incremental: the treasury is paid");
    assert_eq!(g.bank.cash, bank);
    assert!(g.corporations[ci].floated, "20% sold floats it");
    assert_eq!(g.g1846_corp_owner(&corp), EntityId::player(1));
    assert_eq!(g.g1846_price(&corp), Some(100));
    assert!(g.corporations[ci].tokens[0].used, "the home token at float");
    assert_eq!(g.g1846_percent_of(&EntityId::player(1), &corp), 20);
    // one purchase a turn: a buy now is refused
    assert!(buy(&mut g, 1, &corp, 1, 10).is_err());
}

#[test]
fn ic_receives_its_par_price() {
    let mut g = new_game(5, 3);
    to_stock_round(&mut g);
    assert!(g.g46().corporations.iter().any(|c| c == "IC"));
    give_cash(&mut g, 2, 400);
    let bank = g.bank.cash;
    par(&mut g, 2, "IC", 80);
    let ci = g.g1846_ci("IC");
    assert_eq!(g.corporations[ci].cash, 160 + 80);
    assert_eq!(g.bank.cash, bank - 80);
    let abil = g.fam46().corporation_abilities_of("IC");
    let base = abil.iter().position(|a| a.remove == "par").unwrap();
    assert!(g.g46().removed_abilities.contains(&("IC".to_string(), base)));
}

#[test]
fn a_presidents_sale_moves_the_price_and_the_pool_drops_it_at_the_end() {
    let mut g = new_game(3, 21);
    to_stock_round(&mut g);
    let corp = a_corp(&g);
    give_cash(&mut g, 1, 600);
    give_cash(&mut g, 2, 600);
    par(&mut g, 1, &corp, 100);
    turn_of(&mut g, 2);
    buy(&mut g, 2, &corp, 1, 10).unwrap();
    turn_of(&mut g, 1);
    buy(&mut g, 1, &corp, 2, 10).unwrap();
    // the president sells one share before the corporation operated
    // (:p_any_operate); the price moves one step left (:left_block_pres)
    turn_of(&mut g, 1);
    let cash = g.g1846_player_cash(1);
    sell(&mut g, 1, &corp, vec![2], 10).unwrap();
    assert_eq!(g.g1846_player_cash(1), cash + 100);
    assert_eq!(g.g1846_price(&corp), Some(90));
    // a second block of the same corporation this turn is refused
    assert!(sell(&mut g, 1, &corp, vec![0], 10).is_err());
    // a non-president cannot sell before the corporation operated
    turn_of(&mut g, 2);
    assert!(sell(&mut g, 2, &corp, vec![1], 10).is_err());
    // the round ends: the pool's share drops it one more step
    for p in [1, 2, 3] {
        g.g1846_pass_player(p);
    }
    g.g1846_stock_finish_round();
    assert_eq!(g.g1846_price(&corp), Some(80));
}

#[test]
fn the_presidency_passes_on_a_sale() {
    let mut g = new_game(3, 31);
    to_stock_round(&mut g);
    let corp = a_corp(&g);
    for p in [1, 2] {
        give_cash(&mut g, p, 900);
    }
    par(&mut g, 1, &corp, 50);
    for i in [1, 2] {
        turn_of(&mut g, 2);
        buy(&mut g, 2, &corp, i, 10).unwrap();
    }
    // a tie keeps the president
    assert_eq!(g.g1846_corp_owner(&corp), EntityId::player(1));
    // P1 (20%, president) sells the president's certificate as 10% (a
    // partial bundle): P2 (20%) becomes president, takes the certificate
    // for its two 10%s, and the pool's first share returns to P1
    turn_of(&mut g, 1);
    sell(&mut g, 1, &corp, vec![0], 10).unwrap();
    assert_eq!(g.g1846_corp_owner(&corp), EntityId::player(2));
    assert_eq!(g.g1846_share(&corp, 0).unwrap().owner, EntityId::player(2));
    assert_eq!(g.g1846_shares_of(&EntityId::player(1), &corp), vec![1]);
    assert_eq!(g.g1846_percent_of(&EntityId::player(2), &corp), 20);
    assert_eq!(g.g1846_shares_of(&EntityId::market(), &corp), vec![2]);
    check_holders(&g);
}

#[test]
fn a_corporation_on_the_close_cell_closes() {
    let mut g = new_game(4, 41);
    to_stock_round(&mut g);
    let corp = a_corp(&g);
    give_cash(&mut g, 1, 400);
    par(&mut g, 1, &corp, 40);
    turn_of(&mut g, 1);
    buy(&mut g, 1, &corp, 1, 10).unwrap();
    // three steps left: 40 -> 10
    for _ in 0..3 {
        g.g1846_move_left(&corp);
    }
    assert_eq!(g.g1846_price(&corp), Some(10));
    let limit = g.cert_limit;
    let bank = g.bank.cash;
    let ci = g.g1846_ci(&corp);
    let treasury = g.corporations[ci].cash;
    turn_of(&mut g, 1);
    sell(&mut g, 1, &corp, vec![1], 10).unwrap();
    assert!(g.corporations[ci].closed);
    assert!(!g.g46().corporations.contains(&corp));
    assert_eq!(g.g1846_percent_of(&EntityId::player(1), &corp), 0);
    assert_eq!(g.bank.cash, bank - 10 + treasury, "the sale paid, the treasury back to the bank");
    assert!(g.cert_limit <= limit, "fewer corporations in play: the limit drops");
    assert!(g.hexes.iter().all(|h| h.tile.cities.iter().all(|c| c.tokens.iter().flatten().all(|t| t.corporation_id != corp))));
}

/// Put `corp` into receivership: its president's certificate in the pool,
/// the pool presiding (G1846's bankruptcy does this; its stage is the
/// operating round's), operated.
pub(crate) fn receivership(g: &mut BaseGame, corp: &str) {
    let st = g.g46m();
    let i = st.shares.find(corp, 0).unwrap();
    st.shares.transfer(i, &EntityId::market());
    let c = st.corps.get_mut(corp).unwrap();
    c.owner = EntityId::market();
    c.operated = true;
}

#[test]
fn r17_the_receivership_buy_with_one_share_held() {
    let mut g = new_game(3, 51);
    to_stock_round(&mut g);
    let corp = a_corp(&g);
    give_cash(&mut g, 1, 600);
    give_cash(&mut g, 2, 600);
    par(&mut g, 1, &corp, 100);
    turn_of(&mut g, 2);
    buy(&mut g, 2, &corp, 1, 10).unwrap();
    receivership(&mut g, &corp);
    assert!(g.g1846_receivership(&corp));
    // a player without a share cannot buy it
    give_cash(&mut g, 3, 600);
    turn_of(&mut g, 3);
    assert!(!g.g1846_can_buy(3, &Bundle { corp: corp.clone(), shares: vec![0], percent: 20, share_price: None }));
    // P2 (10%) buys it as the site sends it (20%), charged as one share
    turn_of(&mut g, 2);
    let cash = g.g1846_player_cash(2);
    let bank = g.bank.cash;
    buy(&mut g, 2, &corp, 0, 20).unwrap();
    assert_eq!(g.g1846_player_cash(2), cash - 100);
    assert_eq!(g.bank.cash, bank + 100);
    assert_eq!(g.g1846_corp_owner(&corp), EntityId::player(2));
    // the swap takes P2's first two certificates (its 10% and the 20%) to
    // the pool and gives the 20% back: P2 holds the president's certificate
    // alone, the pool its 10%; the hash agrees
    assert_eq!(g.g1846_shares_of(&EntityId::player(2), &corp), vec![0]);
    assert_eq!(g.g1846_shares_of(&EntityId::market(), &corp), vec![1]);
    assert_eq!(holder(&g, &corp, &EntityId::player(2)), 20);
    assert_eq!(holder(&g, &corp, &EntityId::market()), 10);
}

#[test]
fn r17_the_receivership_buy_with_two_shares_held() {
    let mut g = new_game(3, 52);
    to_stock_round(&mut g);
    let corp = a_corp(&g);
    give_cash(&mut g, 1, 600);
    give_cash(&mut g, 2, 900);
    par(&mut g, 1, &corp, 100);
    for i in [1, 2] {
        turn_of(&mut g, 2);
        buy(&mut g, 2, &corp, i, 10).unwrap();
    }
    receivership(&mut g, &corp);
    turn_of(&mut g, 2);
    let cash = g.g1846_player_cash(2);
    buy(&mut g, 2, &corp, 0, 20).unwrap();
    assert_eq!(g.g1846_player_cash(2), cash - 100);
    assert_eq!(g.g1846_corp_owner(&corp), EntityId::player(2));
    // rules 7.13 NOTE, the virtual 10% (Caleb's decision, 2026-12-01): P2
    // swaps its first 10% certificate into the pool for the 20% one, +10%
    // net (30%); the hash agrees. (Ruby's swap takes both 10%s: P2 keeps
    // 20% in certificates while its hash says 30%.)
    assert_eq!(g.g1846_percent_of(&EntityId::player(2), &corp), 30);
    assert_eq!(g.g1846_shares_of(&EntityId::player(2), &corp), vec![2, 0]);
    assert_eq!(g.g1846_shares_of(&EntityId::market(), &corp), vec![1]);
    assert_eq!(holder(&g, &corp, &EntityId::player(2)), 30);
    assert_eq!(holder(&g, &corp, &EntityId::market()), 10);
    check_holders(&g);
}

#[test]
fn the_operating_round_starts_with_the_payout_and_the_order() {
    for seed in 0..40u64 {
        let mut g = new_game(4, 600 + seed);
        to_stock_round(&mut g);
        // everyone passes; the privates pay at the operating round's start
        let cash: Vec<i32> = g.players.iter().map(|p| p.cash).collect();
        let revenue: Vec<i32> = g
            .players
            .iter()
            .map(|p| {
                g.g46().player_companies.get(&p.id).into_iter().flatten().map(|c| g.companies[g.g1846_co_idx(c).unwrap()].revenue).sum()
            })
            .collect();
        while g.r46().kind == RoundKind::Stock {
            let Some(Ent::Player(pid)) = g.g1846_round_entity() else { panic!() };
            g.g1846_process_action(&Action::Pass { entity_id: pid.to_string() }).unwrap();
        }
        assert_eq!(g.r46().kind, RoundKind::Operating);
        let after: Vec<i32> = g.players.iter().map(|p| p.cash).collect();
        for k in 0..cash.len() {
            assert_eq!(after[k], cash[k] + revenue[k]);
        }
        assert_eq!(&g.r46().entities[..2], &["MS".to_string(), "BIG4".to_string()]);
        let sc_player = g.g1846_co_idx("SC").map_or(false, |i| g.companies[i].owner.is_player());
        let snap = g.g1846_snapshot_value().unwrap();
        if sc_player {
            assert_eq!((snap["step"].as_str(), snap["ent"].as_str()), (Some("Assign"), Some("SC")));
        } else {
            assert_eq!((snap["step"].as_str(), snap["ent"].as_str()), (Some("TrackAndToken"), Some("MS")));
        }
    }
}
