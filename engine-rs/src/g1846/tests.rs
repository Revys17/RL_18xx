//! The foundation's in-crate tests: construction at Ruby's player range and
//! optional rules, the setup's entities (removals, cert limit, the minors,
//! the reservations and blocking tokens), and drafts played to the stock
//! round (every company owned and paid, the minors floated, a refused
//! action changing nothing). The checks against Ruby are
//! tests/test_g1846_setup.py and scripts/g1846_setup_check.py.

use std::collections::HashMap;

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::{Ent, RoundKind};

fn new_game(n: u32, rules: &[&str], seed: u64) -> BaseGame {
    let ids: Vec<u32> = (1..=n).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("P{i}"))).collect();
    BaseGame::build_seeded("1846", ids, names, rules.iter().map(|s| s.to_string()).collect(), Some(seed))
}

/// Play the draft with a deterministic pick: the `k`-th offered card
/// (cycling), or a pass on the last company every other time.
fn play_draft(g: &mut BaseGame, k: usize) -> usize {
    let mut moves = 0;
    let mut turn = 0usize;
    while g.r46().kind == RoundKind::Draft {
        let Some(Ent::Player(pid)) = g.g1846_round_entity() else { panic!("no drafter") };
        let offer = g.g1846_draft_available();
        let action = if g.g1846_draft_only_one() && turn % 2 == 0 {
            Action::Pass { entity_id: pid.to_string() }
        } else {
            let c = offer[(k + turn) % offer.len()].clone();
            Action::Bid { entity_id: pid.to_string(), company_sym: c, price: 0 }
        };
        g.g1846_process_action(&action).expect("draft move");
        turn += 1;
        moves += 1;
        assert!(moves < 500, "draft did not end");
    }
    moves
}

#[test]
fn construction_follows_rubys_range_and_rules() {
    for n in 3..=5 {
        let g = new_game(n, &[], 1);
        assert_eq!(g.players.len(), n as usize);
        // init_companies: COMPANIES + one Pass card per player, minus the removals
        let st = g.g46();
        let passes = st.companies.iter().filter(|c| c.starts_with("Pass")).count();
        assert_eq!(passes, n as usize);
        // orange and blue: 4 - (5 - n + 1) left each; GREEN: 3 - (5 - n)
        let real = st.companies.len() - passes;
        assert_eq!(real, 4 + 2 * (4 - (6 - n as usize)));
        assert_eq!(st.corporations.len(), 7 - (5 - n as usize));
        assert_eq!(st.round.draft.draw_size, n as usize + 2);
    }
    let fam = super::family::family_of("1846").unwrap();
    assert!(super::family::check_construction(fam, 2, &[]).is_err());
    assert!(super::family::check_construction(fam, 6, &[]).is_err());
    assert!(super::family::check_construction(fam, 4, &["first_ed".into(), "second_ed_co".into()]).is_err());
    assert!(super::family::check_construction(fam, 4, &["two_player".into()]).is_err());
    assert!(super::family::check_construction(fam, 4, &["second_ed_co".into()]).is_ok());
}

#[test]
fn first_edition_and_second_ed_co() {
    for seed in 0..20 {
        // first_ed: no Boomtown or Little Miami at all; 2 of 3 removed at 3p
        let g = new_game(3, &["first_ed"], seed);
        let st = g.g46();
        assert!(!st.companies.iter().any(|c| c == "BT" || c == "LM"));
        assert!(g.companies.iter().all(|c| c.sym != "BT" && c.sym != "LM"));
        assert_eq!(st.removals.iter().filter(|r| g.company_idx.contains_key(r.as_str())).count(), 4);
        // second_ed_co: Boomtown, Little Miami and C&O always stay
        let g = new_game(3, &["second_ed_co"], seed);
        let st = g.g46();
        for kept in ["BT", "LM"] {
            assert!(st.companies.iter().any(|c| c == kept), "seed {seed}: {kept} removed");
        }
        assert!(st.corporations.iter().any(|c| c == "C&O"));
        // 3p: ERIE and PRR are the GREEN group's two removals
        assert!(st.removals.iter().any(|c| c == "ERIE") && st.removals.iter().any(|c| c == "PRR"));
    }
}

#[test]
fn setup_places_minors_and_blocking_tokens() {
    let g = new_game(4, &[], 7);
    let st = g.g46();
    for m in ["MS", "BIG4"] {
        let c = &g.corporations[g.g1846_ci(m)];
        assert_eq!(c.trains.len(), 1);
        assert!(c.tokens[0].used);
        assert!(!c.floated);
    }
    assert_eq!(st.unbuyable_trains, vec!["2-0".to_string(), "2-1".to_string()]);
    assert_eq!(g.depot.trains.first().map(|t| t.id.as_str()), Some("2-2"));
    // 4p: 8 2-trains, 5 4s, 4 5s, 9 6s
    assert_eq!(g.depot.trains.len() + 2, 8 + 5 + 4 + 9);
    // the removed GREEN corporation holds its home with a token
    let removed: Vec<&String> = st.removals.iter().filter(|r| g.corp_idx.contains_key(r.as_str())).collect();
    assert_eq!(removed.len(), 1);
    let c = &g.corporations[g.g1846_ci(removed[0])];
    assert!(c.tokens[0].used);
    // cert limit: 4p with 6 corporations
    assert_eq!(g.cert_limit, 12);
    // C&WI's Chicago slot is reserved
    assert_eq!(g.g1846_city_res("D6", 3), vec![Some("C&WI".to_string())]);
}

#[test]
fn drafts_end_with_every_company_owned_and_paid() {
    for n in 3..=5u32 {
        for (k, rules) in [(0, vec![]), (1, vec!["first_ed"]), (2, vec!["second_ed_co"]), (3, vec![])] {
            for seed in [3u64, 11, 1846, 99_999] {
                let mut g = new_game(n, &rules, seed + k as u64);
                let start_cash: i32 = g.players.iter().map(|p| p.cash).sum::<i32>() + g.bank.cash;
                play_draft(&mut g, k);
                assert_eq!(g.r46().kind, RoundKind::Stock);
                let st = g.g46();
                let mut paid = 0;
                for c in st.companies.iter().filter(|c| !c.starts_with("Pass")) {
                    let co = &g.companies[g.company_idx[c.as_str()]];
                    let pid = co.owner.player_id().unwrap_or_else(|| panic!("{c} unowned"));
                    assert!(st.player_companies[&pid].contains(c));
                    paid += g.g1846_min_bid(c);
                }
                for c in st.companies.iter().filter(|c| c.starts_with("Pass")) {
                    assert_eq!(g.companies[g.company_idx[c.as_str()]].owner, EntityId::none());
                }
                let player_cash: i32 = g.players.iter().map(|p| p.cash).sum();
                assert_eq!(player_cash, 400 * n as i32 - paid);
                // the minors floated with their treasuries from the bank
                for (m, cash) in [("MS", 60), ("BIG4", 40)] {
                    let c = &g.corporations[g.g1846_ci(m)];
                    assert!(c.floated);
                    assert_eq!(c.cash, cash);
                }
                let total: i32 = g.players.iter().map(|p| p.cash).sum::<i32>()
                    + g.bank.cash
                    + g.corporations.iter().map(|c| c.cash).sum::<i32>();
                assert_eq!(total, start_cash);
                // the stock round waits on its first player (seat 1)
                assert_eq!(g.g1846_round_entity(), Some(Ent::Player(1)));
            }
        }
    }
}

#[test]
fn refused_actions_change_nothing() {
    let mut g = new_game(4, &[], 5);
    let before = g.g1846_snapshot_value().unwrap();
    // not the drafter's turn
    let Some(Ent::Player(pid)) = g.g1846_round_entity() else { panic!() };
    let other = if pid == 1 { 2 } else { 1 };
    let offer = g.g1846_draft_available();
    assert!(g
        .g1846_process_action(&Action::Bid { entity_id: other.to_string(), company_sym: offer[0].clone(), price: 0 })
        .is_err());
    // a card not offered
    let deck = g.r46().draft.companies.clone();
    let hidden = deck.last().unwrap().clone();
    assert!(g
        .g1846_process_action(&Action::Bid { entity_id: pid.to_string(), company_sym: hidden, price: 0 })
        .is_err());
    // a pass before the last company
    assert!(g.g1846_process_action(&Action::Pass { entity_id: pid.to_string() }).is_err());
    assert_eq!(g.g1846_snapshot_value().unwrap(), before);
    // the stock round waits on seat 1: another player's pass is refused
    play_draft(&mut g, 0);
    let before = g.g1846_snapshot_value().unwrap();
    assert!(g.g1846_process_action(&Action::Pass { entity_id: "2".into() }).is_err());
    assert_eq!(g.g1846_snapshot_value().unwrap(), before);
}

#[test]
fn the_last_company_goes_to_the_next_player_at_its_floor() {
    // Reach a position with one real company left, then pass it round.
    for seed in 0..200u64 {
        let mut g = new_game(3, &[], seed);
        let mut guard = 0;
        while g.r46().kind == RoundKind::Draft && !g.g1846_draft_only_one() {
            let Some(Ent::Player(pid)) = g.g1846_round_entity() else { panic!() };
            let offer = g.g1846_draft_available();
            // take real companies while more than one is left, then the Pass
            // cards, so that the last company stays alone in the deck
            let reals = g.r46().draft.companies.iter().filter(|c| !c.starts_with("Pass")).count();
            let pick = if reals > 1 {
                offer.iter().find(|c| !c.starts_with("Pass")).unwrap_or(&offer[0]).clone()
            } else {
                offer.iter().find(|c| c.starts_with("Pass")).unwrap_or(&offer[0]).clone()
            };
            g.g1846_process_action(&Action::Bid { entity_id: pid.to_string(), company_sym: pick, price: 0 }).unwrap();
            guard += 1;
            assert!(guard < 100);
        }
        if g.r46().kind != RoundKind::Draft {
            continue;
        }
        let last = g.r46().draft.companies[0].clone();
        let floor = g.g1846_min_auction_price(&last);
        let mut passes = 0;
        while g.r46().kind == RoundKind::Draft {
            let Some(Ent::Player(pid)) = g.g1846_round_entity() else { panic!() };
            let price = g.g1846_min_bid(&last);
            if price - 10 == floor {
                // this pass forces the next player
                let next = {
                    let r = g.r46();
                    r.entities[(r.entity_index + 1) % r.entities.len()].parse::<u32>().unwrap()
                };
                g.g1846_process_action(&Action::Pass { entity_id: pid.to_string() }).unwrap();
                let co = &g.companies[g.company_idx[last.as_str()]];
                assert_eq!(co.owner, EntityId::player(next));
                assert_eq!(g.g1846_min_bid(&last), floor);
                return;
            }
            g.g1846_process_action(&Action::Pass { entity_id: pid.to_string() }).unwrap();
            passes += 1;
            assert!(passes < 20);
        }
    }
    panic!("no seed reached a last company");
}
