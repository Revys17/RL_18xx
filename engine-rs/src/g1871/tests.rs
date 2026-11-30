//! 1871 foundation tests: construction at 3 and 4 players, the setup's
//! entities (Ruby's `@companies`, the P companies, the piles, the Union
//! Bank's shares, the PEIR's tokens, the tranches), auctions played to the
//! first stock round, refused actions changing nothing, the optional rules'
//! names.

use std::collections::HashMap;

use crate::actions::Action;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::shares::ub_id;
use super::{Ent, RoundKind};

fn game(n: u32, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=n).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("P{i}"))).collect();
    BaseGame::build_seeded(
        data::TITLE,
        ids,
        names,
        rules.iter().map(|s| s.to_string()).collect(),
        Some(seed),
    )
}

fn cur(g: &BaseGame) -> u32 {
    match g.g1871_round_entity() {
        Some(Ent::Player(p)) => p,
        e => panic!("no player entity: {e:?}"),
    }
}

/// Play the auction with a fixed policy: offer the pile's first company;
/// the first bidder bids the minimum when `bid` and it can, everyone else
/// passes. Returns the number of actions taken.
fn play_auction(g: &mut BaseGame, bid: bool) -> usize {
    let mut n = 0;
    while g.r71().kind == RoundKind::Auction {
        n += 1;
        assert!(n < 500, "auction did not end");
        let p = cur(g);
        let a = g.r71().auction.clone();
        let action = match &a.auctioning {
            None => {
                let c = g.g71().unsold[&p][0].clone();
                Action::Offer { entity_id: p.to_string(), company_sym: c }
            }
            Some(c) => {
                let min = g.g1871_min_bid(c);
                if bid && a.player1 == Some(p) && a.bids_on(c).is_empty() && g.g1871_player_cash(p) >= min {
                    Action::Bid { entity_id: p.to_string(), company_sym: c.clone(), price: min }
                } else {
                    Action::Pass { entity_id: p.to_string() }
                }
            }
        };
        g.process_action_internal(&action).unwrap_or_else(|e| panic!("{action:?}: {}", e.message));
    }
    n
}

#[test]
fn setup_entities_3_and_4_players() {
    for n in [3u32, 4] {
        let g = game(n, 12345, &[]);
        let st = g.g71();
        // COMPANIES (IB only at 4) + KM, then five P companies
        let base = if n == 3 { 11 } else { 12 };
        assert_eq!(st.companies.len(), base + 5);
        assert_eq!(st.peir_companies.len(), 5);
        assert!(st.companies.iter().any(|c| c == "IB") == (n == 4));
        // the piles: 5 each at 3 players, 4 at 4; the King's Mail in none
        let pile = if n == 3 { 5 } else { 4 };
        assert_eq!(st.unsold.len(), n as usize);
        for v in st.unsold.values() {
            assert_eq!(v.len(), pile);
            assert!(!v.iter().any(|c| c == "KM"));
        }
        assert_eq!(st.round.auction.companies.len(), pile * n as usize);
        // the Union Bank: the Mainline's _8 and the random corporation's _8
        let ml = g.g1871_mainline();
        let ub: Vec<String> = st.shares.all.iter().filter(|s| s.owner == ub_id()).map(|s| s.id()).collect();
        assert_eq!(ub, vec![format!("{ml}_8"), format!("{}_8", st.random_corporation)]);
        assert_ne!(st.random_corporation, ml);
        assert_ne!(st.random_corporation, g.g1871_shortline());
        // the PEIR: five tokens out, $200, the King's Mail
        let peir = &g.corporations[g.g1871_ci("PEIR")];
        assert_eq!(peir.tokens.iter().filter(|t| t.used).count(), 5);
        assert_eq!(peir.cash, 200);
        assert_eq!(st.corp_companies["PEIR"], vec!["KM".to_string()]);
        // the Shortline's three exchange shares stay in its treasury
        let sl = g.g1871_shortline();
        let reserved: Vec<String> =
            st.shares.all.iter().filter(|s| s.corp == sl && !s.buyable).map(|s| s.id()).collect();
        assert_eq!(reserved, vec![format!("{sl}_6"), format!("{sl}_7"), format!("{sl}_8")]);
        // tranches
        assert_eq!(st.current_tranch_index, 1);
        assert_eq!(st.market.par_prices.len(), 4);
    }
}

#[test]
fn auction_to_the_stock_round() {
    for n in [3u32, 4] {
        for seed in [1u64, 7, 99, 2024] {
            for bid in [false, true] {
                let mut g = game(n, seed, &[]);
                play_auction(&mut g, bid);
                let st = g.g71();
                assert_eq!(st.round.kind, RoundKind::Stock);
                assert!(st.unsold.values().all(|v| v.is_empty()));
                // every company but the King's Mail went to a player
                for c in &st.companies {
                    let i = g.g1871_co_idx(c).unwrap();
                    if c == "KM" {
                        continue;
                    }
                    assert!(g.companies[i].owner.player_id().is_some(), "{c} unsold");
                }
                // the Mainline floated with $920
                let ml = g.g1871_mainline();
                let mc = &g.corporations[g.g1871_ci(&ml)];
                assert!(mc.floated);
                assert_eq!(mc.cash, 920);
                // the first stock round: least cash first
                let cash: Vec<i32> = g.players.iter().map(|p| p.cash).collect();
                assert!(cash.windows(2).all(|w| w[0] <= w[1]), "{cash:?}");
                assert_eq!(st.round_counter, 1);
            }
        }
    }
}

#[test]
fn refused_actions_change_nothing() {
    let mut g = game(4, 31, &[]);
    let before = g.g1871_snapshot_value(false).unwrap();
    let p = cur(&g);
    let other = g.players.iter().map(|x| x.id).find(|&x| x != p).unwrap();
    // a bid before an offer; an offer by the wrong player; an unknown company
    for a in [
        Action::Bid { entity_id: p.to_string(), company_sym: "SL".into(), price: 200 },
        Action::Offer { entity_id: other.to_string(), company_sym: g.g71().unsold[&other][0].clone() },
        Action::Offer { entity_id: p.to_string(), company_sym: "KM".into() },
    ] {
        assert!(g.process_action_internal(&a).is_err(), "{a:?} accepted");
        assert_eq!(g.g1871_snapshot_value(false).unwrap(), before);
    }
    // a bid under the minimum, and over the bidder's cash
    let c = g.g71().unsold[&p][0].clone();
    g.process_action_internal(&Action::Offer { entity_id: p.to_string(), company_sym: c.clone() }).unwrap();
    let b = cur(&g);
    let mid = g.g1871_snapshot_value(false).unwrap();
    let min = g.g1871_min_bid(&c);
    for price in [min - 1, g.g1871_player_cash(b) + 1] {
        let a = Action::Bid { entity_id: b.to_string(), company_sym: c.clone(), price };
        assert!(g.process_action_internal(&a).is_err());
        assert_eq!(g.g1871_snapshot_value(false).unwrap(), mid);
    }
}

#[test]
fn optional_rules_named_and_checked() {
    use super::rules::{check_construction, pdf_rule};
    assert!(check_construction(3, &[]).is_ok());
    assert!(check_construction(2, &[]).is_err());
    assert!(check_construction(5, &[]).is_err());
    assert!(check_construction(4, &["pdf_km_revenue".into()]).is_ok());
    assert!(check_construction(4, &["pdf_km_revenue".into(), "code_km_revenue".into()]).is_err());
    assert!(check_construction(4, &["pdf_unlimited_pool".into()]).is_err(), "not implemented yet");
    assert!(check_construction(4, &["no_such_rule".into()]).is_err());
    assert!(!pdf_rule(&[], "km_revenue"));
    assert!(pdf_rule(&["pdf_km_revenue".into()], "km_revenue"));
    // the King's Mail's revenue under each reading
    let g = game(3, 5, &[]);
    assert_eq!(g.companies[g.g1871_co_idx("KM").unwrap()].revenue, 80);
    let g = game(3, 5, &["pdf_km_revenue"]);
    assert_eq!(g.companies[g.g1871_co_idx("KM").unwrap()].revenue, 60);
}

#[test]
fn bid_multiple_of_5_rule() {
    for (rules, ok) in [(&[][..], true), (&["pdf_bid_multiple_of_5"][..], false)] {
        let mut g = game(3, 77, rules);
        let p = cur(&g);
        let c = g.g71().unsold[&p][0].clone();
        g.process_action_internal(&Action::Offer { entity_id: p.to_string(), company_sym: c.clone() }).unwrap();
        let b = cur(&g);
        if g.r71().auction.auctioning.is_none() {
            continue; // the bidders auto-passed and the item was forced
        }
        let min = g.g1871_min_bid(&c);
        let a = Action::Bid { entity_id: b.to_string(), company_sym: c, price: min + 1 };
        assert_eq!(g.process_action_internal(&a).is_ok(), ok);
    }
}
