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
    // nobody may outbid the face value: the others stay in the auction (Ruby's: their cash reaches the minimum) and
    // their only move is a pass; then the bid at face value wins
    for p in [2, 3] {
        let moves = g.g1817_legal_moves_with(CrossPlayerPolicy::RULES);
        assert!(moves.iter().all(|m| m.action.action_type() == "pass"), "player {p}: {:?}", moves.iter().map(|m| m.action.action_type()).collect::<Vec<_>>());
        pass(&mut g, p);
    }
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
    // while the game runs, the results are the current values (Ruby's Player#value, the key's `result`)
    assert_eq!(g.g1817_results()[&2], g.g1817_player_value(2));
    // once it has ended, the privates count for nothing
    g.finished = true;
    let scores = g.g1817_results();
    assert_eq!(scores[&2], g.g1817_player_value(2) - 40);
    assert_eq!(scores[&2], g.g1817_player_cash(2));
    assert_eq!(scores[&1], g.g1817_player_value(1));
}

/// Walk whole games over the generator (RESTRICTED), `visit` at every position before the pick.
fn walk(players: u32, seed: u64, rules: &[&str], max: usize, mut visit: impl FnMut(&mut BaseGame, &[Move])) {
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    for _ in 0..max {
        if g.finished {
            break;
        }
        let moves = g.g1817_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
        assert!(!moves.is_empty(), "seed {seed}: no move");
        visit(&mut g, &moves);
        let m = pick_price(pick(&moves, &mut rng, 0.75), &mut rng);
        g.g1817_process_action(&m.action).unwrap_or_else(|e| panic!("seed {seed}: generated {:?} refused: {}", m.action, e.message));
    }
}

/// Rules 7.4: "A player in cash crisis must sell one share of stock at a time to the open market ... until he has
/// enough cash to make the payment. ... If the player has sold all the shares possible, and still can't make payment,
/// he is bankrupt ... Place all the player's stock shares, short shares, and private companies in the open market."
/// The bankruptcy is offered only once no sale can cover the debt (Ruby offers it throughout the crisis; a recorded
/// one replays); the leftovers are placed, no cash raised for anyone, and the privates pay nobody.
#[test]
fn rules_7_4_bankrupt_only_after_every_sale_and_the_leftovers_placed() {
    let (mut withheld, mut offered, mut placed) = (0usize, 0usize, 0usize);
    for seed in 0..24u64 {
        walk(3 + (seed % 4) as u32, 74_000 + seed, &[], 2500, |g, moves| {
            let Some(pid) = g.g1817_crisis_player() else { return };
            let has = moves.iter().any(|m| m.action.action_type() == "bankrupt");
            let cover = g.g1817_crisis_sales_cover(pid);
            assert_eq!(has, !cover, "bankrupt offered {has} while sales cover the debt {cover}");
            if cover {
                // a recorded bankruptcy here still replays (Ruby took it)
                let mut c = g.clone_for_search_without_log();
                if c.g1817_process_action(&Action::Bankrupt { entity_id: pid.to_string() }).is_ok() {
                    withheld += 1;
                }
                return;
            }
            offered += 1;
            // the bankruptcy: the player's leftovers placed, no cash raised, the privates the market's
            let me = EntityId::player(pid);
            let held: Vec<usize> = (0..g.companies.len()).filter(|&i| !g.companies[i].closed && g.companies[i].owner == me).collect();
            let mut c = g.clone_for_search_without_log();
            c.g1817_process_action(&Action::Bankrupt { entity_id: pid.to_string() }).unwrap();
            assert!(c.g17().shares.all.iter().all(|s| s.owner != me), "a share left with the bankrupt player");
            assert_eq!(c.g1817_player_cash(pid), 0);
            for i in held {
                assert_eq!(c.companies[i].owner, EntityId::market(), "{}", c.companies[i].sym);
                placed += 1;
            }
            // the market's privates pay nobody
            let bank = c.bank.cash;
            let paid: i32 = c.companies.iter().filter(|x| !x.closed && !x.owner.is_none() && !x.owner.is_market() && x.revenue > 0).map(|x| x.revenue).sum();
            c.g1817_payout_companies();
            assert_eq!(bank - c.bank.cash, paid);
        });
    }
    eprintln!("rules 7.4: bankruptcy withheld while sales cover {withheld}, offered {offered}, privates placed {placed}");
    assert!(offered > 0, "no bankruptcy in the walks");
}

/// Rules 7.1: "The presidents of both companies in a merger must agree to the merger." The site has no consent step,
/// so neither policy offers a merger with another president's corporation (Ruby merges any; a recorded one replays).
#[test]
fn rules_7_1_a_merger_needs_both_presidents() {
    let (mut checked, mut other) = (0usize, 0usize);
    for seed in 0..16u64 {
        walk(3 + (seed % 4) as u32, 71_000 + seed, &[], 2500, |g, _| {
            let Some(bi) = g.g1817_active_step() else { return };
            if g.r17().steps[bi] != Step::Conversion {
                return;
            }
            let Some(super::Ent::Corp(corp)) = g.g1817_step_current_entity(bi) else { return };
            let pres = g.g1817_corp_owner(&corp);
            let rules = g.g1817_legal_moves_with(CrossPlayerPolicy::RULES);
            for m in &rules {
                if let Action::Merge { corporation_sym, .. } = &m.action {
                    assert_eq!(g.g1817_corp_owner(corporation_sym), pres, "a merger with another president's corporation");
                }
            }
            checked += 1;
            if let Some(t) = g.g1817_mergeable(&corp).into_iter().find(|t| g.g1817_corp_owner(t) != pres) {
                let mut c = g.clone_for_search_without_log();
                c.g1817_process_action(&Action::Merge { entity_id: corp.clone(), corporation_sym: t })
                    .expect("a recorded merger with another president's corporation replays");
                other += 1;
            }
        });
    }
    eprintln!("rules 7.1: {checked} conversion positions, {other} with another president's mergeable corporation");
    assert!(checked > 0);
}
