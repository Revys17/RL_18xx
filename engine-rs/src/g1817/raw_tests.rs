//! Caleb's rules decisions of 2026-12-01 for 1817 (docs/RUST_PORT_1817_1871_1846.md §11.48,
//! docs/SITE_ENGINE_RS_1817.md §14): Ruby's no-cap private auction stays the default with the printed cap as the
//! optional rule `capped_private_bids`; the printed rules for the final scores, the bankruptcy and the merger's
//! consent. One test per item, each quoting the rule it follows.

use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::fuzz::{new_game, pick, pick_price};
use super::legal::Move;
use super::{RoundKind, Step};

fn bid(g: &mut BaseGame, p: u32, company: &str, price: i32) -> Result<(), String> {
    let a = Action::Bid { entity_id: p.to_string(), company_sym: company.to_string(), price };
    g.g1817_process_action(&a).map_err(|e| e.message)
}

fn pass(g: &mut BaseGame, p: u32) {
    g.g1817_process_action(&Action::Pass { entity_id: p.to_string() }).unwrap();
}

/// The generator's bid range for `company` (the acting player's).
fn bid_range(g: &mut BaseGame, company: &str) -> (i32, i32) {
    let moves = g.g1817_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
    let m = moves
        .iter()
        .find(|m| matches!(&m.action, Action::Bid { company_sym, .. } if company_sym == company))
        .expect("a bid offered");
    let r = m.price.expect("a ranged bid");
    (r.lo, r.hi)
}

/// Rules 4.2: "No bid may be negative or exceed the face value of the private company." The optional rule
/// `capped_private_bids`; without it (Ruby's and 18xx.games's no-cap auction, the default) a bid may exceed the face
/// value -- the excess goes to the bank, the seed money isn't replenished, and the private counts at face value.
#[test]
fn rules_4_2_private_bids_capped_at_face_value_as_an_option() {
    // the default: no cap; a bid above face value is taken and its money goes to the bank
    let mut g = new_game(3, 7, &[]);
    let (_, hi) = bid_range(&mut g, "ME");
    assert_eq!(hi, 420, "no cap: up to the bidder's cash");
    let bank = g.bank.cash;
    let seed = g.r17().auction.seed_money;
    bid(&mut g, 1, "ME", 100).unwrap();
    pass(&mut g, 2);
    pass(&mut g, 3);
    let i = g.g1817_co_idx("ME").unwrap();
    assert_eq!(g.companies[i].owner, EntityId::player(1));
    assert_eq!(g.g1817_player_cash(1), 320, "the whole bid paid");
    assert_eq!(g.bank.cash, bank + 100, "the excess over face goes to the bank");
    assert_eq!(g.r17().auction.seed_money, seed, "the seed money is not replenished");
    assert_eq!(g.companies[i].value, 40, "the private still counts at its face value");

    // the option: bids up to face value only
    let mut g = new_game(3, 7, &["capped_private_bids"]);
    let (lo, hi) = bid_range(&mut g, "ME");
    assert_eq!((lo, hi), (0, 40));
    let e = bid(&mut g, 1, "ME", 45).unwrap_err();
    assert!(e.contains("1817 rules 4.2") && e.contains("face value"), "{e}");
    bid(&mut g, 1, "ME", 40).unwrap();
    // nobody may outbid the face value: the auction is won at once
    let i = g.g1817_co_idx("ME").unwrap();
    assert_eq!(g.companies[i].owner, EntityId::player(1));
    assert_eq!(g.g1817_player_cash(1), 380);
    // and the generator's ranges never pass a lot's face value
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..200 {
        if g.r17().kind != RoundKind::Auction {
            break;
        }
        let moves = g.g1817_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
        for m in &moves {
            if let (Action::Bid { company_sym, .. }, Some(r)) = (&m.action, m.price) {
                let face = g.companies[g.g1817_co_idx(company_sym).unwrap()].value;
                assert!(r.hi <= face, "{company_sym}: bid range up to {} over face {face}", r.hi);
            }
        }
        let m = pick_price(pick(&moves, &mut rng, 0.6), &mut rng);
        g.g1817_process_action(&m.action).unwrap();
    }
}

/// Rules 8: "Each player's total is the market value of his stock, less the value of his short shares, plus his
/// cash. Company assets and private companies count for nothing." (1.3 likewise.) Ruby's `Player#value` counts the
/// privates' face value.
#[test]
fn rules_8_privates_count_nothing_in_the_final_scores() {
    let mut g = new_game(3, 7, &[]);
    bid(&mut g, 1, "ME", 0).unwrap();
    bid(&mut g, 2, "ME", 10).unwrap();
    pass(&mut g, 3);
    pass(&mut g, 1);
    let i = g.g1817_co_idx("ME").unwrap();
    assert_eq!(g.companies[i].owner, EntityId::player(2));
    let scores = g.g1817_results();
    assert_eq!(scores[&2], g.g1817_player_value(2) - 40);
    assert_eq!(scores[&2], g.g1817_player_cash(2));
    assert_eq!(scores[&1], g.g1817_player_value(1));
}

