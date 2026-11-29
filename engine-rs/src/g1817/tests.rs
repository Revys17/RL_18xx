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
    // the stock round's steps are not ported yet: the action is refused and
    // the game is unchanged
    let before = g.g1817_snapshot_value();
    assert!(g.g1817_process_action(&Action::Pass { entity_id: "2".into() }).is_err());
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
