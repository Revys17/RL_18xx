//! In-crate tests of the 1817 foundation: construction at every player
//! count Ruby allows, the setup as Ruby builds it (the vendored fixtures'
//! full initial states are checked against Ruby by
//! tests/test_g1817_setup.py), the seeded volatility draws, the round
//! skeleton and the initial auction.

use std::collections::HashMap;

use crate::actions::Action;
use crate::game::BaseGame;

use super::{RoundKind, Step};

fn new_game(players: usize, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=players as u32).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
    BaseGame::build_seeded("1817", ids, names, rules.iter().map(|s| s.to_string()).collect(), Some(seed))
}

fn bid(g: &mut BaseGame, p: u32, company: &str, price: i32) {
    let a = Action::Bid { entity_id: p.to_string(), company_sym: company.to_string(), price };
    g.process_action_internal(&a).unwrap_or_else(|e| panic!("bid {p} {company} {price}: {}", e.message));
}

fn pass(g: &mut BaseGame, p: u32) {
    let a = Action::Pass { entity_id: p.to_string() };
    g.process_action_internal(&a).unwrap_or_else(|e| panic!("pass {p}: {}", e.message));
}

fn acting(g: &BaseGame) -> Option<u32> {
    let i = g.g1817_active_step()?;
    match g.g1817_step_current_entity(i)? {
        super::Ent::Player(p) => Some(p),
        _ => None,
    }
}

#[test]
fn builds_at_every_ruby_player_count() {
    let cash = [420, 315, 252, 210, 180, 158, 140, 126, 115, 105];
    let certs = [21, 16, 13, 11, 9, 8, 7, 6, 6, 5];
    for n in 3..=12usize {
        let g = new_game(n, 1, &[]);
        assert_eq!(g.players.len(), n);
        assert!(g.players.iter().all(|p| p.cash == cash[n - 3]), "{n}p cash");
        assert_eq!(g.cert_limit, certs[n - 3], "{n}p cert limit");
        // BANK_CASH = :unlimited: the bank starts at 0 and pays the players
        assert_eq!(g.bank.cash, -(cash[n - 3] * n as i32), "{n}p bank");
        assert_eq!(g.r17().kind, RoundKind::Auction);
        assert_eq!(acting(&g), Some(1));
    }
}

#[test]
fn setup_holds_rubys_entities() {
    let g = new_game(4, 15528, &[]);
    let st = g.g17();
    // COMPANIES order, no volatility companies
    assert_eq!(
        st.companies,
        ["PSM", "ME", "OBC", "UBC", "TS", "MINC", "CM", "MAJC", "MINM", "MAIL", "MAJM"]
    );
    assert_eq!(g.companies.len(), 11);
    assert_eq!(st.pittsburgh_private.as_deref(), Some("PSM"));
    // 20 corporations of one 100% president's certificate in the treasury
    assert_eq!(g.corporations.len(), 20);
    assert_eq!(st.shares.all.len(), 20);
    for c in &g.corporations {
        assert!(c.shares.is_empty(), "shared certificates unused");
        let s = st.shares.presidents_share(&c.sym).unwrap();
        assert_eq!((s.percent, s.index, s.owner.0.clone()), (100, 0, format!("corp:{}", c.sym)));
        assert_eq!(st.shares.total_shares(&c.sym), 2);
    }
    assert_eq!(st.shares.all[0].id(), "A&S_0");
    // 70 loans, 5% to start
    assert_eq!((st.loans.len(), st.total_loans), (70, 70));
    assert_eq!(g.g1817_future_interest_rate(), 5);
    // the market: 32 cells, 0l, 3 × 0a, 40 .. 600; par cells high to low
    let cells: Vec<i32> = st.market.cells().map(|c| c.price).collect();
    assert_eq!(cells.len(), 32);
    assert!(st.market.cell((0, 0)).unwrap().liquidation());
    assert!((1..=3).all(|c| st.market.cell((0, c)).unwrap().acquisition()));
    assert_eq!(st.market.cell((0, 31)).unwrap().price, 600);
    let pars: Vec<i32> = st.market.par_prices.iter().map(|&a| st.market.cell(a).unwrap().price).collect();
    assert_eq!(pars, [200, 180, 165, 150, 135, 110, 100, 90, 80, 65, 60, 50]);
    // one unlimited 8-train card, as Ruby builds it
    assert_eq!(g.depot.trains.len(), 40 + 4 + 12 + 8 + 5 + 4 + 3 + 1);
    assert_eq!(g.depot.trains.last().unwrap().id, "8-0");
    // the auction: seed money $200, one row of every company
    let a = &g.r17().auction;
    assert_eq!(a.seed_money, Some(200));
    assert_eq!(a.tiered.len(), 1);
    assert_eq!(a.tiered[0], st.companies);
}

#[test]
fn volatility_draws_the_city_private_and_the_pyramid() {
    for seed in [1u64, 15528, 1_917_565_315] {
        let g = new_game(5, seed, &["volatility"]);
        let st = g.g17();
        // 11 + 13 companies, three of the four city-tile privates gone
        assert_eq!(st.companies.len(), 21, "seed {seed}");
        assert_eq!(g.companies.len(), 21);
        let pp = st.pittsburgh_private.clone().unwrap();
        assert!(["PSM", "P16", "P17", "P24"].contains(&pp.as_str()));
        for c in ["PSM", "P16", "P17", "P24"] {
            assert_eq!(st.companies.iter().any(|x| x == c), c == pp, "seed {seed} {c}");
        }
        let a = &g.r17().auction;
        assert_eq!(a.seed_money, None);
        assert_eq!(a.tiered.iter().map(|r| r.len()).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(a.tiered[0], [pp]);
        // no pass outside an auction under volatility
        assert_eq!(g.g1817_auction_actions(&super::Ent::Player(1)), ["bid"]);
    }
    // the draws follow the seed
    let a = new_game(5, 1, &["volatility"]);
    let b = new_game(5, 2, &["volatility"]);
    assert_ne!(a.r17().auction.tiered, b.r17().auction.tiered);
}

#[test]
fn auction_with_seed_money_runs_to_the_stock_round() {
    let mut g = new_game(3, 7, &[]);
    // P1 opens the Mountain Engineers ($40) at $0: the seed money covers it
    assert_eq!(g.g1817_auction_min_bid("ME"), 0);
    bid(&mut g, 1, "ME", 0);
    // everyone can afford $5: the auction goes on with player 2
    assert_eq!(acting(&g), Some(2));
    bid(&mut g, 2, "ME", 10);
    assert_eq!(acting(&g), Some(3));
    pass(&mut g, 3);
    assert_eq!(acting(&g), Some(1));
    pass(&mut g, 1);
    // player 2 wins at $10; the bank's seed money paid $30
    let i = g.g1817_co_idx("ME").unwrap();
    assert_eq!(g.companies[i].owner.0, "player:2");
    assert_eq!(g.g1817_player_cash(2), 410);
    assert_eq!(g.r17().auction.seed_money, Some(170));
    // the next player after the opener opens the next auction
    assert_eq!(acting(&g), Some(2));
    // a bid off the $5 grid is refused, as is one over the bidder's cash
    let off = Action::Bid { entity_id: "2".into(), company_sym: "PSM".into(), price: 3 };
    assert!(g.process_action_internal(&off).is_err());
    let rich = Action::Bid { entity_id: "2".into(), company_sym: "PSM".into(), price: 415 };
    assert!(g.process_action_internal(&rich).is_err());
    // all pass: the other privates close and the stock round starts
    pass(&mut g, 2);
    pass(&mut g, 3);
    pass(&mut g, 1);
    assert_eq!(g.r17().kind, RoundKind::Stock);
    assert!(g.companies.iter().filter(|c| c.sym != "ME").all(|c| c.closed));
    let bi = g.g1817_active_step().unwrap();
    assert_eq!(g.r17().steps[bi], Step::BuySellParShares);
    // priority: the player after the last to act in the auction
    assert_eq!(g.players[0].id, 2);
    assert_eq!(acting(&g), Some(2));
    // a pass by a player whose turn it is not is refused, and the game is
    // unchanged
    let before = g.g1817_snapshot_value();
    assert!(g.g1817_process_action(&Action::Pass { entity_id: "3".into() }).is_err());
    assert_eq!(before, g.g1817_snapshot_value());
}

#[test]
fn a_refused_action_changes_nothing() {
    let mut g = new_game(4, 3, &[]);
    let before = g.g1817_snapshot_value();
    let a = Action::Bid { entity_id: "2".into(), company_sym: "ME".into(), price: 0 };
    assert!(g.g1817_process_action(&a).is_err(), "not player 2's turn");
    let a = Action::Bid { entity_id: "1".into(), company_sym: "NOPE".into(), price: 0 };
    assert!(g.g1817_process_action(&a).is_err());
    assert_eq!(before, g.g1817_snapshot_value());
}

// ---------------------------------------------------------------------------
// The share pool's operations (corp.rs), on hand-built positions: each
// expectation is what Ruby's G1817 / SharePool code does there.
// ---------------------------------------------------------------------------

use crate::entities::EntityId;

/// A started corporation: price at the $100 cell, the president's
/// certificate with player `pres`, floated.
fn start(g: &mut BaseGame, corp: &str, pres: u32) {
    let at = g.g17().market.find_price(100).unwrap();
    g.g1817_move_to(corp, at, true);
    let c = g.g17m().corps.get_mut(corp).unwrap();
    c.ipoed = true;
    let b = super::corp::Bundle { corp: corp.into(), shares: vec![0], percent: 100 };
    g.g1817_pool_buy_shares(&EntityId::player(pres), &b).unwrap();
}

fn ids(g: &BaseGame, corp: &str) -> Vec<(String, i32, String)> {
    let sp = &g.g17().shares;
    sp.of_corp(corp).into_iter().map(|i| (sp.all[i].id(), sp.all[i].percent, sp.all[i].owner.0.clone())).collect()
}

fn give(g: &mut BaseGame, corp: &str, index: u32, to: u32) {
    let pct = g.g1817_share(corp, index).unwrap().percent;
    let b = super::corp::Bundle { corp: corp.into(), shares: vec![index], percent: pct };
    g.g1817_transfer_shares(&b, &EntityId::player(to), None, true, false);
}

#[test]
fn starting_a_corporation_pays_par_and_floats() {
    let mut g = new_game(3, 1, &[]);
    let cash = g.g1817_player_cash(1);
    start(&mut g, "A&S", 1);
    assert_eq!(g.g1817_player_cash(1), cash - 200);
    assert_eq!(g.corporations[g.g1817_ci("A&S")].cash, 200);
    assert!(g.corporations[g.g1817_ci("A&S")].floated);
    assert_eq!(g.g1817_president("A&S"), Some(1));
    assert_eq!(ids(&g, "A&S"), [("A&S_0".to_string(), 100, "player:1".to_string())]);
}

#[test]
fn sizing_and_conversion_change_the_certificates_in_place() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    g.g1817_size_corporation("A&S", 5).unwrap();
    let want5 = [("A&S_0", 40, "player:1"), ("A&S_1", 20, "corp:A&S"), ("A&S_2", 20, "corp:A&S"), ("A&S_3", 20, "corp:A&S")];
    let got: Vec<(String, i32, String)> = ids(&g, "A&S");
    assert_eq!(got, want5.iter().map(|(a, b, c)| (a.to_string(), *b, c.to_string())).collect::<Vec<_>>());
    assert_eq!(g.g17().shares.total_shares("A&S"), 5);
    assert_eq!(g.g17().corps["A&S"].max_ownership_percent, 60);
    assert!(g.g1817_size_corporation("A&S", 10).is_err(), "only a 2-share corporation is sized");
    // a 5-share corporation with a short converts: every share 10%, the short
    // -10%, the president's 20%, five new 10% shares numbered 4..8
    give(&mut g, "A&S", 1, 2);
    g.g17m().corps.get_mut("A&S").unwrap().operated = true;
    g.g1817_short(3, "A&S");
    let new = g.g1817_convert("A&S").unwrap();
    assert_eq!(new, [4, 5, 6, 7, 8]);
    let got = ids(&g, "A&S");
    let pct: Vec<(String, i32)> = got.iter().map(|(a, b, _)| (a.clone(), *b)).collect();
    assert_eq!(
        pct,
        [("A&S_0", 20), ("A&S_1", 10), ("A&S_2", 10), ("A&S_3", 10), ("A&S_11", -10), ("A&S_10", 10), ("A&S_4", 10),
         ("A&S_5", 10), ("A&S_6", 10), ("A&S_7", 10), ("A&S_8", 10)]
            .iter()
            .map(|(a, b)| (a.to_string(), *b))
            .collect::<Vec<_>>()
    );
    assert!(g.g1817_convert("A&S").is_err(), "a 10-share corporation cannot convert");
}

#[test]
fn a_short_is_a_pool_share_and_its_negative_twin() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    g.g1817_size_corporation("A&S", 5).unwrap();
    let bank = g.bank.cash;
    let cash = g.g1817_player_cash(2);
    g.g1817_short(2, "A&S");
    // Ruby: index max(top, 9) + 1 into the pool, + 2 for the player; the bank
    // pays the market price
    assert_eq!(g.g1817_share("A&S", 10).map(|s| (s.percent, s.owner.0.clone(), s.buyable)), Some((20, "market".into(), true)));
    assert_eq!(
        g.g1817_share("A&S", 11).map(|s| (s.percent, s.owner.0.clone(), s.buyable, s.counts_for_limit)),
        Some((-20, "player:2".into(), false, false))
    );
    assert_eq!(g.g1817_player_cash(2), cash + 100);
    assert_eq!(g.bank.cash, bank - 100);
    assert_eq!(g.g1817_num_certs(2), 0, "a short does not count for the limit");
    // the next short numbers from the new top
    g.g1817_short(3, "A&S");
    assert!(g.g1817_share("A&S", 12).is_some() && g.g1817_share("A&S", 13).is_some());
    // buying the pool share back cancels it against the short
    let b = super::corp::Bundle { corp: "A&S".into(), shares: vec![10], percent: 20 };
    g.g1817_pool_buy_shares(&EntityId::player(2), &b).unwrap();
    g.g1817_unshort(&EntityId::player(2), "A&S", 10);
    assert!(g.g1817_share("A&S", 10).is_none() && g.g1817_share("A&S", 11).is_none());
    assert_eq!(g.g1817_percent_of(&EntityId::player(2), "A&S"), 0);
    // the market cancels its own shorts against its long shares
    let pool = EntityId::market();
    let s13 = g.g17().shares.find("A&S", 13).unwrap();
    g.g17m().shares.transfer(s13, &pool);
    g.g1817_close_market_shorts();
    assert!(g.g1817_entity_shorts(&pool, "A&S").is_empty());
    assert_eq!(g.g1817_percent_of(&pool, "A&S"), 0);
}

#[test]
fn the_bank_closes_the_pools_shorts_with_treasury_shares() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    g.g1817_size_corporation("A&S", 5).unwrap();
    g.g1817_short(2, "A&S");
    // a bankrupt player's short goes to the pool (later stage): simulate it
    let s11 = g.g17().shares.find("A&S", 11).unwrap();
    g.g17m().shares.transfer(s11, &EntityId::market());
    let corp_cash = g.corporations[g.g1817_ci("A&S")].cash;
    g.g1817_close_bank_shorts();
    // the pool bought A&S_1 from the treasury (the bank paid the market
    // price to the corporation) and cancelled it against the short
    assert_eq!(g.corporations[g.g1817_ci("A&S")].cash, corp_cash + 100);
    assert!(g.g1817_share("A&S", 1).is_none() && g.g1817_share("A&S", 11).is_none());
    assert!(g.g1817_entity_shorts(&EntityId::market(), "A&S").is_empty());
}

#[test]
fn selling_part_of_the_presidents_certificate_swaps_the_presidency() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    g.g1817_size_corporation("A&S", 5).unwrap();
    give(&mut g, "A&S", 1, 2);
    give(&mut g, "A&S", 2, 2);
    g.g17m().corps.get_mut("A&S").unwrap().operated = true;
    // player 1's bundles: the 40% president's certificate and its 20% part
    let bundles = g.g1817_bundles_for_corporation(&EntityId::player(1), "A&S");
    assert_eq!(bundles.iter().map(|b| b.percent).collect::<Vec<_>>(), [20, 40]);
    let part = bundles[0].clone();
    assert!(g.g1817_can_dump(&EntityId::player(1), &part), "player 2 holds 40%");
    g.g1817_sell_shares_and_change_price(&part, true);
    // Ruby: player 2 presides with the president's certificate; their two
    // 20% shares went to the pool; one of them came back to player 1 (the
    // partial sale)
    assert_eq!(g.g1817_president("A&S"), Some(2));
    let got = ids(&g, "A&S");
    assert_eq!(got[0], ("A&S_0".to_string(), 40, "player:2".to_string()));
    assert_eq!(g.g1817_percent_of(&EntityId::player(1), "A&S"), 20);
    assert_eq!(g.g1817_percent_of(&EntityId::market(), "A&S"), 20);
    let holders = g.g17().shares.holders["A&S"].clone();
    let h = |o: &str| holders.iter().find(|(e, _)| e.0 == o).map(|x| x.1);
    assert_eq!((h("player:1"), h("player:2"), h("market")), (Some(20), Some(40), Some(20)));
}

#[test]
fn loans_move_the_price_and_follow_the_size() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    let at = g.g1817_at("A&S").unwrap();
    g.g1817_take_loan("A&S").unwrap();
    assert_eq!(g.g1817_at("A&S"), Some((at.0, at.1 - 1)));
    assert_eq!(g.g17().corps["A&S"].loans, [69]);
    assert_eq!(g.corporations[g.g1817_ci("A&S")].cash, 300);
    g.g1817_take_loan("A&S").unwrap();
    assert!(g.g1817_take_loan("A&S").is_err(), "a 2-share corporation takes at most 2 loans");
    g.g1817_payoff_loan("A&S", true).unwrap();
    assert_eq!(g.g1817_at("A&S"), Some((at.0, at.1 - 1)));
    assert_eq!(g.g17().loans.last(), Some(&68));
    // a price never moves into the liquidation cell, but liquidation forces it
    g.g1817_liquidate("A&S");
    assert!(g.g1817_cell("A&S").unwrap().liquidation());
}

#[test]
fn the_stock_rounds_end_moves_sold_out_and_pool_shares() {
    let mut g = new_game(3, 1, &["short_squeeze"]);
    start(&mut g, "A&S", 1);
    g.g1817_size_corporation("A&S", 5).unwrap();
    for i in 1..=3 {
        give(&mut g, "A&S", i, 2);
    }
    g.g17m().corps.get_mut("A&S").unwrap().operated = true;
    // players hold 120% (one short in the pool's twin): sold out, squeezed
    g.g1817_short(3, "A&S");
    let s10 = g.g17().shares.find("A&S", 10).unwrap();
    g.g17m().shares.transfer(s10, &EntityId::player(1));
    let at = g.g1817_at("A&S").unwrap();
    g.g1817_stock_finish_round();
    assert_eq!(g.g1817_at("A&S"), Some((at.0, at.1 + 2)), "sold out with short_squeeze: two right");
    // a pool share drops it one left per share
    let s10 = g.g17().shares.find("A&S", 10).unwrap();
    g.g17m().shares.transfer(s10, &EntityId::market());
    let at = g.g1817_at("A&S").unwrap();
    g.g1817_stock_finish_round();
    assert_eq!(g.g1817_at("A&S"), Some((at.0, at.1 + 1 - 1)), "sold out (100%) right, one pool share left");
}

// ---------------------------------------------------------------------------
// The operating round's money (docs/RUST_PORT_1817_1871_1846.md §1.2
// mechanisms 3, 4, 6, 7): checked against Ruby's code; the corpus replays
// check them in context (scripts/ruby_diff.py --title 1817).
// ---------------------------------------------------------------------------

/// An operating round with `corp` operating and `revenue` run.
fn operating(g: &mut BaseGame, corp: &str, revenue: i32) -> usize {
    g.g17m().round = super::RoundSt::new(RoundKind::Operating, 1, vec![corp.to_string()]);
    g.or17m().routes = vec![super::operating::RunRoute { train_id: "x".into(), revenue }];
    g.r17().step_index(Step::Dividend).unwrap()
}

#[test]
fn a_two_share_half_pay_withholds_a_float() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    let (corp_cash, p1) = (g.corporations[g.g1817_ci("A&S")].cash, g.g1817_player_cash(1));
    let i = operating(&mut g, "A&S", 75);
    g.g1817_process_dividend(i, "A&S", crate::actions::DividendKind::Half).unwrap();
    // withheld 37.5 → $37 (Spender#spend's to_i); 18.75 a share, the
    // president's two shares ceil(37.5) = $38; 37.5 < $100: no price move
    assert_eq!(g.corporations[g.g1817_ci("A&S")].cash, corp_cash + 37);
    assert_eq!(g.g1817_player_cash(1), p1 + 38);
    assert_eq!(g.g1817_price("A&S"), Some(100));
    assert!(g.g17().corps["A&S"].operated);
}

#[test]
fn a_short_pays_the_dividend_and_the_price_rule_is_one_dimensional() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    g.g1817_size_corporation("A&S", 5).unwrap();
    give(&mut g, "A&S", 1, 2);
    g.g17m().corps.get_mut("A&S").unwrap().operated = true;
    g.g1817_short(3, "A&S");
    let (p1, p2, p3, corp_cash) =
        (g.g1817_player_cash(1), g.g1817_player_cash(2), g.g1817_player_cash(3), g.corporations[g.g1817_ci("A&S")].cash);
    let i = operating(&mut g, "A&S", 200);
    g.g1817_process_dividend(i, "A&S", crate::actions::DividendKind::Payout).unwrap();
    // $40 a share: the president 2 shares, player 2 one, the shorter pays
    // one, the treasury's two pay the corporation; the pool gets nothing
    assert_eq!(g.g1817_player_cash(1), p1 + 80);
    assert_eq!(g.g1817_player_cash(2), p2 + 40);
    assert_eq!(g.g1817_player_cash(3), p3 - 40);
    assert_eq!(g.corporations[g.g1817_ci("A&S")].cash, corp_cash + 80);
    // $200 paid ≥ twice the $100 price: two cells right
    assert_eq!(g.g1817_price("A&S"), Some(120));
}

#[test]
fn no_dividend_moves_left_and_the_acquisition_zone_counts_forty() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    let i = operating(&mut g, "A&S", 0);
    g.g1817_process_dividend(i, "A&S", crate::actions::DividendKind::Withhold).unwrap();
    assert_eq!(g.g1817_price("A&S"), Some(90));
    // in the acquisition zone ($0) a $40 payout moves right once, $80 twice
    let at = g.g17().market.find_price(0).map(|(r, _)| (r, 3)).unwrap();
    g.g1817_move_to("A&S", at, true);
    let i = operating(&mut g, "A&S", 80);
    g.g1817_process_dividend(i, "A&S", crate::actions::DividendKind::Payout).unwrap();
    assert_eq!(g.g1817_price("A&S"), Some(45));
}

#[test]
fn unpaid_interest_liquidates_and_the_president_pays() {
    let mut g = new_game(3, 1, &[]);
    start(&mut g, "A&S", 1);
    g.g1817_take_loan("A&S").unwrap();
    g.g1817_take_loan("A&S").unwrap();
    let ci = g.g1817_ci("A&S");
    // spend the treasury: $0 left, two loans (the most a 2-share company holds)
    let cash = g.corporations[ci].cash;
    g.g1817_spend(&EntityId::corporation("A&S"), cash, &EntityId::bank());
    g.g17m().round = super::RoundSt::new(RoundKind::Operating, 1, vec!["A&S".into()]);
    g.g17m().interest_fixed = Some(5);
    let bt = g.r17().step_index(Step::BuyTrain).unwrap();
    g.r17m().passed[bt] = true;
    let p1 = g.g1817_player_cash(1);
    g.g1817_pay_interest("A&S").unwrap();
    // 5% of $200: the corporation can't pay and liquidates; its president pays
    assert!(g.g1817_cell("A&S").unwrap().liquidation());
    assert_eq!(g.g1817_player_cash(1), p1 - 10);
    assert_eq!(g.g17().owner_when_liquidated["A&S"], EntityId::player(1));
}

#[test]
fn twos_are_exported_together_and_the_first_eight_signals_the_end() {
    let mut g = new_game(3, 1, &[]);
    g.g17m().round = super::RoundSt::new(RoundKind::Operating, 1, Vec::new());
    g.g1817_or_round_finished();
    assert_eq!(g.depot.trains.first().map(|t| t.name.as_str()), Some("2+"));
    assert_eq!(g.phase.name, "2");
    // the first 8 in the set's second OR: the next set has 3 ORs
    while g.depot.trains.first().map_or(false, |t| t.name != "8") {
        let t = g.depot.trains[0].clone();
        g.g1817_remove_train(&t);
        g.g1817_phase_buying_train(&t);
    }
    assert_eq!(g.phase.name, "7");
    g.g17m().round.round_num = 2;
    let t = g.depot.trains[0].clone();
    assert_eq!(t.id, "8-0");
    g.g1817_remove_train(&t);
    g.g1817_phase_buying_train(&t);
    assert_eq!(g.phase.name, "8");
    assert_eq!(g.g17().final_operating_rounds, Some(3));
    assert_eq!(g.g17().game_end_trigger.as_ref().map(|t| t.1.as_str()), Some("one_more_full_or_set"));
    // the unlimited 8 left a copy
    assert_eq!(g.depot.trains.first().map(|t| t.id.as_str()), Some("8-1"));
}

#[test]
fn an_exported_train_stays_the_depots_and_its_rust_pays_the_inventor() {
    let mut g = new_game(3, 1, &["volatility"]);
    start(&mut g, "A&S", 1);
    g.g17m().round = super::RoundSt::new(RoundKind::Operating, 1, Vec::new());
    // every 2 exported while nobody's corporation owns the Inventor: no payout, the 2s kept as the depot's
    let twos = g.depot.trains.iter().filter(|t| t.name == "2").count();
    g.g1817_or_round_finished();
    assert_eq!(g.g17().exported_trains.iter().filter(|t| t.name == "2").count(), twos);
    assert!(g.g17().exported_trains.iter().all(|t| t.owner == EntityId::none()));
    let p14 = g.g1817_co_idx("P14").expect("the Inventor");
    g.companies[p14].owner = EntityId::corporation("A&S");
    let cash = g.corporations[g.g1817_ci("A&S")].cash;
    // export up to the first 4: $30 for the first 3, $40 for the 4 (the 2+ has no payout), and $20 when the 2s
    // rust on it
    while g.phase.name != "4" {
        g.g1817_or_round_finished();
    }
    assert_eq!(g.corporations[g.g1817_ci("A&S")].cash, cash + 30 + 40 + 20);
    assert!(!g.g17().exported_trains.iter().any(|t| t.name == "2"));
    // the exported 2+s stay the depot's (obsolete on the 4; only a discarded obsolete train rusts)
    assert!(g.g17().exported_trains.iter().any(|t| t.name == "2+"));
}

/// `n` of the depot's trains handed to `corp` (no phase change).
fn hand_trains(g: &mut BaseGame, corp: &str, n: u32) {
    for _ in 0..n {
        let t = g.depot.trains[0].clone();
        g.g1817_remove_train(&t);
        let mut t = t.clone();
        t.owner = EntityId::corporation(corp);
        let ci = g.g1817_ci(corp);
        g.corporations[ci].trains.push(t);
    }
}

/// The generator's moves as (entity, type).
fn gen_moves(g: &mut BaseGame) -> Vec<(String, &'static str)> {
    g.g1817_legal_moves_with(crate::title::CrossPlayerPolicy::RESTRICTED)
        .into_iter()
        .map(|m| (m.action.entity_id().to_string(), m.action.action_type()))
        .collect()
}

#[test]
fn discard_train_offers_the_acting_presidents_other_moves_only() {
    // A&S operates (president 1) after its track, token, run and dividend;
    // two other corporations are over the train limit
    let setup = |pres: [u32; 3]| {
        let mut g = new_game(3, 1, &[]);
        for (corp, p) in ["A&S", "Belt", "PW"].into_iter().zip(pres) {
            start(&mut g, corp, p);
        }
        g.g17m().round = super::RoundSt::new(RoundKind::Operating, 1, vec!["A&S".into(), "Belt".into(), "PW".into()]);
        for s in [Step::Track, Step::Token, Step::Route, Step::Dividend] {
            let i = g.r17().step_index(s).unwrap();
            g.r17m().passed[i] = true;
        }
        let over = g.g1817_train_limit() + 1;
        hand_trains(&mut g, "Belt", over);
        hand_trains(&mut g, "PW", over);
        g
    };
    let count = |m: &[(String, &str)], e: &str, t: &str| m.iter().filter(|(x, y)| x == e && *y == t).count();
    let over = (setup([1, 1, 2]).g1817_train_limit() + 1) as usize;
    // Belt discards first (Ruby's order). Its president also runs A&S: A&S's
    // loan (Ruby's Loan step takes it) is offered; PW's discards are another
    // president's, out of turn: replay-only
    let mut g = setup([1, 1, 2]);
    let i = g.g1817_active_step().unwrap();
    assert_eq!(g.r17().steps[i], Step::DiscardTrain);
    assert_eq!(g.g1817_step_current_entity(i), Some(super::Ent::Corp("Belt".into())));
    let m = gen_moves(&mut g);
    assert_eq!(count(&m, "Belt", "discard_train"), over);
    assert_eq!(count(&m, "A&S", "take_loan"), 1);
    assert_eq!(count(&m, "PW", "discard_train"), 0);
    assert_eq!(m.len(), over + 1);
    // ... and both engines' processing takes PW's discard out of turn
    let pw_train = g.corporations[g.g1817_ci("PW")].trains[0].id.clone();
    let mut c = g.clone_for_search_without_log();
    c.g1817_process_action(&Action::DiscardTrain { entity_id: "PW".into(), train_name: pw_train }).unwrap();
    // Belt and PW share a president who doesn't run A&S: PW's discards are
    // offered, A&S's loan isn't
    let mut g = setup([1, 2, 2]);
    let m = gen_moves(&mut g);
    assert_eq!(count(&m, "Belt", "discard_train"), over);
    assert_eq!(count(&m, "PW", "discard_train"), over);
    assert_eq!(count(&m, "A&S", "take_loan"), 0);
    assert_eq!(m.len(), 2 * over);
}

#[test]
fn out_of_turn_moves_are_the_other_entities_moves_ruby_takes() {
    // the position of `discard_train_offers_the_acting_presidents_other_moves_only`
    let setup = |pres: [u32; 3]| {
        let mut g = new_game(3, 1, &[]);
        for (corp, p) in ["A&S", "Belt", "PW"].into_iter().zip(pres) {
            start(&mut g, corp, p);
        }
        g.g17m().round = super::RoundSt::new(RoundKind::Operating, 1, vec!["A&S".into(), "Belt".into(), "PW".into()]);
        for s in [Step::Track, Step::Token, Step::Route, Step::Dividend] {
            let i = g.r17().step_index(s).unwrap();
            g.r17m().passed[i] = true;
        }
        let over = g.g1817_train_limit() + 1;
        hand_trains(&mut g, "Belt", over);
        hand_trains(&mut g, "PW", over);
        g
    };
    let oot = |g: &mut BaseGame| -> Vec<(u32, String, &'static str)> {
        g.g1817_out_of_turn_moves_with(crate::title::CrossPlayerPolicy::RESTRICTED)
            .into_iter()
            .map(|(p, m)| (p, m.action.entity_id().to_string(), m.action.action_type()))
            .collect()
    };
    let over = (setup([1, 1, 2]).g1817_train_limit() + 1) as usize;
    // Belt discards (president 1, who also runs A&S): another president's
    // crowded PW may discard out of turn, by player 2
    let mut g = setup([1, 1, 2]);
    let o = oot(&mut g);
    assert_eq!(o.len(), over);
    assert!(o.iter().all(|(p, e, t)| *p == 2 && e == "PW" && *t == "discard_train"));
    // Belt and PW share player 2; A&S's loan (Ruby's Loan step, which
    // doesn't block) is player 1's interjection
    let mut g = setup([1, 2, 2]);
    let o = oot(&mut g);
    assert_eq!(o, vec![(1, "A&S".to_string(), "take_loan")]);
    // each one applies, and the generator's own moves are not among them
    let own = gen_moves(&mut g);
    for m in g.g1817_out_of_turn_moves_with(crate::title::CrossPlayerPolicy::RULES) {
        assert!(!own.contains(&(m.1.action.entity_id().to_string(), m.1.action.action_type())));
        let mut c = g.clone_for_search_without_log();
        c.g1817_process_action(&m.1.action).unwrap();
    }
    // nobody interjects in the initial auction (its steps check the turn)
    let mut g = new_game(3, 1, &[]);
    assert_eq!(g.r17().kind, RoundKind::Auction);
    assert!(oot(&mut g).is_empty());
}
