//! Caleb's rules decisions of 2026-12-01 for 1846 (docs/RUST_PORT_1817_1871_1846.md §12.53,
//! docs/SITE_ENGINE_RS_1846.md §15): the printed rules (GMT 1846, 2021) by default, the designer's clarification
//! where they are silent, Ruby's reading as an optional rule only where it makes no gameplay difference
//! (`issue_until_dividends`). One test per item, each quoting the rule it follows.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::fuzz::{new_game, pick};
use super::legal::Move;
use super::stock_tests::{a_corp, buy, check_holders, give_cash, par, receivership, to_stock_round, turn_of};
use super::{Ent, RoundKind, Step};

/// The operating corporation's issue or redemption among `moves` (not BuyTrain's emergency issue).
fn issue_moves(g: &BaseGame, moves: &[Move]) -> usize {
    let Some(corp) = g.g1846_or_entity() else { return 0 };
    let bi = g.g1846_active_step();
    if bi.map(|i| g.r46().steps[i]) == Some(Step::BuyTrain) {
        return 0;
    }
    moves
        .iter()
        .filter(|m| match &m.action {
            Action::SellShares { entity_id, .. } | Action::BuyShares { entity_id, .. } => entity_id == &corp,
            _ => false,
        })
        .count()
}

/// Ruby's IssueShares would give the operating corporation an issue or a redemption now (the step open, a bundle,
/// and no earlier step blocking: the Steamboat's OR start, a pair's second lay).
fn ruby_offers_issue(g: &BaseGame) -> bool {
    let Some(corp) = g.g1846_or_entity() else { return false };
    let Some(i) = g.r46().steps.iter().position(|s| *s == Step::IssueShares) else { return false };
    let Some(bi) = g.g1846_active_step() else { return false };
    bi > i && g.g1846_step_active(i) && !g.g1846_issue_actions(&Ent::Corp(corp)).is_empty()
}

/// Walk a whole game over the generator (RESTRICTED), `visit` at every position before the pick; a bankruptcy is
/// taken when offered with probability `bankrupt`.
fn walk(players: u32, seed: u64, rules: &[&str], max: usize, bankrupt: f64, mut visit: impl FnMut(&BaseGame, &[Move])) -> BaseGame {
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    for _ in 0..max {
        if g.finished {
            break;
        }
        let moves = g.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
        assert!(!moves.is_empty(), "seed {seed}: no move");
        visit(&g, &moves);
        let bk = moves.iter().find(|m| m.action.action_type() == "bankrupt");
        let m = match bk {
            Some(b) if rng.gen::<f64>() < bankrupt => b.clone(),
            _ => {
                let rest: Vec<Move> = moves.iter().filter(|m| m.action.action_type() != "bankrupt").cloned().collect();
                if rest.is_empty() { moves[0].clone() } else { pick(&rest, &mut rng, 0.8).clone() }
            }
        };
        g.g1846_apply_move(&m).unwrap_or_else(|e| panic!("seed {seed}: generated {:?} refused: {}", m.action, e.message));
    }
    g
}

/// Rules 6.2: "To operate, a corporation does all these steps (in order): A. May either issue or redeem shares
/// to/from the Stock Market. B. May, in any order, lay tiles and/or place one token. C. Run routes ... At any time
/// during these steps, a corporation may buy one or more Private Companies and/or exercise the abilities of
/// purchased Private Companies." Once the corporation's own lay, station, track-step pass or run has begun step B,
/// the generator offers no issue or redemption; Ruby (and the optional rule `issue_until_dividends`) offers them until
/// Dividend; a recorded later one still replays, as Ruby took it.
#[test]
fn rules_6_2_issue_or_redeem_only_as_step_a() {
    let (mut open, mut closed, mut replayed) = (0usize, 0usize, 0usize);
    for seed in 0..6u64 {
        walk(3 + (seed % 3) as u32, 62_000 + seed, &[], 900, 0.0, |g, moves| {
            if g.r46().kind != RoundKind::Operating || g.g1846_or_entity().is_none() {
                return;
            }
            let n = issue_moves(g, moves);
            if g.or46().issue_closed {
                assert_eq!(n, 0, "an issue or redemption offered after step A");
                if ruby_offers_issue(g) {
                    closed += 1;
                    // the variant (Ruby's timing) offers them at the same position
                    let mut v = g.clone_for_search_without_log();
                    v.optional_rules.push(BaseGame::ISSUE_UNTIL_DIVIDENDS.to_string());
                    let vm = v.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
                    assert!(issue_moves(&v, &vm) > 0, "the variant offers no issue where Ruby would");
                    // a recorded one replays (the default's engine takes it, as Ruby did)
                    if replayed < 20 {
                        let m = vm.iter().find(|m| issue_moves(&v, std::slice::from_ref(*m)) == 1).unwrap();
                        let mut r = g.clone_for_search_without_log();
                        r.g1846_apply_move(m).expect("a recorded issue after step A replays");
                        replayed += 1;
                    }
                }
            } else if ruby_offers_issue(g) {
                assert!(n > 0, "step A: no issue or redemption offered where Ruby offers one");
                open += 1;
            }
        });
    }
    eprintln!("rules 6.2: offered at step A {open}, closed after it {closed} (Ruby would offer), replayed {replayed}");
    assert!(open > 0 && closed > 0 && replayed > 0);

    // with the optional rule the window never closes before Dividend
    let mut offered_late = 0usize;
    for seed in 0..3u64 {
        walk(4, 62_100 + seed, &["issue_until_dividends"], 700, 0.0, |g, moves| {
            if g.r46().kind != RoundKind::Operating || !ruby_offers_issue(g) {
                return;
            }
            assert!(issue_moves(g, moves) > 0, "issue_until_dividends: Ruby's timing");
            if g.or46().issue_closed {
                offered_late += 1;
            }
        });
    }
    assert!(offered_late > 0, "the variant never offered an issue after a lay");
}

/// Rules 7.13: "If a corporation's President certificate is in the Stock Market, modify the normal stock rules: A
/// player may not sell stock in this corporation." Refused by the engine, never generated (Ruby's menu leaves it out,
/// its processing takes it).
#[test]
fn rules_7_13_no_player_sells_a_receivership_corporations_stock() {
    let mut g = new_game(3, 713, &[]);
    to_stock_round(&mut g);
    let corp = a_corp(&g);
    give_cash(&mut g, 1, 600);
    give_cash(&mut g, 2, 600);
    par(&mut g, 1, &corp, 100);
    turn_of(&mut g, 2);
    buy(&mut g, 2, &corp, 1, 10).unwrap();
    receivership(&mut g, &corp);
    turn_of(&mut g, 2);
    let moves = g.g1846_legal_moves_with(CrossPlayerPolicy::RULES);
    assert!(!moves.iter().any(|m| matches!(&m.action, Action::SellShares { corporation_sym, .. } if corporation_sym == &corp)));
    let sale = Action::SellShares {
        entity_id: "2".into(),
        corporation_sym: corp.clone(),
        shares: Vec::new(),
        percent: 10,
        share_indices: vec![1],
    };
    let e = g.g1846_process_action(&sale).unwrap_err();
    assert!(e.message.contains("1846 rules 7.13"), "{}", e.message);
}

/// Rules 4.31: "Do the action starting with the highest price corporation, followed by the others in descending
/// price order, skipping any corporations already dealt with (whose stock price fell)", and 6.88's NOTE: "These sales
/// may produce other Presidency changes or alter the order in which corporations still to go that round will
/// operate." After a bankruptcy the rest of the round is re-sorted (base Ruby's Step::Bankrupt `recalculate_order`;
/// G1846's override doesn't).
#[test]
fn rules_4_31_a_bankruptcy_resorts_the_rest_of_the_round() {
    let mut checked = 0usize;
    for seed in 0..40u64 {
        let mut found: Option<BaseGame> = None;
        walk(3 + (seed % 3) as u32, 4_310 + seed, &[], 1500, 0.0, |g, moves| {
            if found.is_none() && moves.iter().any(|m| m.action.action_type() == "bankrupt") && g.r46().entities.len() > g.r46().entity_index + 2 {
                found = Some(g.clone_for_search_without_log());
            }
        });
        let Some(mut g) = found else { continue };
        // the corporations still to operate, reversed on the market: their prices swapped so that the last one is
        // now the dearest (as a bankruptcy's sales can leave them)
        let idx = g.r46().entity_index;
        let rest: Vec<String> = g.r46().entities[idx + 1..].iter().filter(|c| !g.g1846_is_minor(c)).cloned().collect();
        if rest.len() < 2 || g.turn == 1 && g.r46().round_num == 1 {
            continue;
        }
        let (a, b) = (rest[0].clone(), rest[rest.len() - 1].clone());
        let (pa, pb) = (g.g1846_at(&a).unwrap(), g.g1846_at(&b).unwrap());
        if g.g46().market.cell(pa).map(|c| c.price) == g.g46().market.cell(pb).map(|c| c.price) {
            continue;
        }
        g.g1846_move_to(&a, pb);
        g.g1846_move_to(&b, pa);
        let corp = g.g1846_or_entity().unwrap();
        g.g1846_process_action(&Action::Bankrupt { entity_id: corp }).expect("the offered bankruptcy");
        if g.r46().kind != RoundKind::Operating {
            continue;
        }
        let i = g.r46().entity_index;
        let after: Vec<String> = g.r46().entities[i + 1..].to_vec();
        let order: Vec<String> = g.g1846_operating_order_for(g.r46().round_num).into_iter().filter(|c| after.contains(c)).collect();
        assert_eq!(after, order, "seed {seed}: the rest of the round is not in stock price order");
        let pos = |c: &str| after.iter().position(|x| x == c);
        if let (Some(x), Some(y)) = (pos(&a), pos(&b)) {
            assert!(y < x, "seed {seed}: {b} (now the dearer) still after {a}");
        }
        checked += 1;
        if checked >= 3 {
            break;
        }
    }
    assert!(checked > 0, "no bankruptcy with two corporations left to operate was found");
}

/// Rules 7.13 NOTE: "A President certificate may not be directly bought from the Stock Market (as two shares).
/// However, if only the President certificate is in the Stock Market, a player holding a 10% share in that
/// corporation may purchase a virtual 10% share, swapping certificates appropriately." The buyer pays one share,
/// gives one 10% certificate to the Stock Market and takes the President certificate: +10% net, the certificates and
/// the holdings agree, the buyer presides.
#[test]
fn rules_7_13_note_the_virtual_10_percent() {
    for held in 1..=3usize {
        let mut g = new_game(3, 7_130 + held as u64, &[]);
        to_stock_round(&mut g);
        let corp = a_corp(&g);
        give_cash(&mut g, 1, 600);
        give_cash(&mut g, 2, 900);
        par(&mut g, 1, &corp, 100);
        for i in 1..=held {
            turn_of(&mut g, 2);
            buy(&mut g, 2, &corp, i, 10).unwrap();
        }
        receivership(&mut g, &corp);
        let p2 = EntityId::player(2);
        let before = g.g1846_percent_of(&p2, &corp);
        let certs = g.g1846_shares_of(&p2, &corp).len();
        assert!(before >= 10);
        let pool = g.g1846_percent_of(&EntityId::market(), &corp);
        turn_of(&mut g, 2);
        let cash = g.g1846_player_cash(2);
        buy(&mut g, 2, &corp, 0, 20).unwrap();
        assert_eq!(g.g1846_player_cash(2), cash - 100, "{held}: one share's price");
        assert_eq!(g.g1846_percent_of(&p2, &corp), before + 10, "{held}: +10% net");
        assert_eq!(g.g1846_percent_of(&EntityId::market(), &corp), pool - 10, "{held}: the market gives 20%, takes 10%");
        assert_eq!(g.g1846_corp_owner(&corp), p2);
        assert!(g.g1846_shares_of(&p2, &corp).contains(&0), "{held}: the President certificate");
        assert_eq!(g.g1846_shares_of(&p2, &corp).len(), certs, "{held}: one 10% certificate swapped for the 20%");
        check_holders(&g);
    }
}

/// Rules 6.32 (2021): "Alternatively, a corporation may redeem any or all of its shares in the Stock Market, paying
/// one value more than its current stock price ... (If its price is $550, pay $600.)"
#[test]
fn rules_6_32_redeeming_at_550_pays_600() {
    let mut done = false;
    for seed in 0..30u64 {
        let mut found: Option<BaseGame> = None;
        walk(4, 6_320 + seed, &[], 1200, 0.0, |g, _| {
            if found.is_some() || g.r46().kind != RoundKind::Operating || g.or46().issue_closed {
                return;
            }
            let Some(c) = g.g1846_or_entity() else { return };
            if g.g1846_is_minor(&c) || g.g1846_receivership(&c) || g.g1846_percent_of(&EntityId::market(), &c) == 0 {
                return;
            }
            let i = g.r46().steps.iter().position(|s| *s == Step::IssueShares).unwrap();
            if g.g1846_step_active(i) {
                found = Some(g.clone_for_search_without_log());
            }
        });
        let Some(mut g) = found else { continue };
        let corp = g.g1846_or_entity().unwrap();
        let last = (0, g.g46().market.rows[0].len() - 1);
        assert_eq!(g.g46().market.cell(last).unwrap().price, 550);
        g.g1846_move_to(&corp, last);
        let ci = g.g1846_ci(&corp);
        g.corporations[ci].cash = 5_000;
        let bundles = g.g1846_redeemable_shares(&corp);
        assert!(!bundles.is_empty());
        assert!(bundles.iter().all(|b| b.share_price == Some(600)), "the redemption price at $550 is $600");
        let moves = g.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
        let m = moves
            .iter()
            .find(|m| matches!(&m.action, Action::BuyShares { entity_id, .. } if entity_id == &corp))
            .expect("a redemption offered")
            .clone();
        let Action::BuyShares { percent, .. } = &m.action else { unreachable!() };
        let n = (*percent as i32 / 10).max(1);
        let cash = g.corporations[ci].cash;
        g.g1846_apply_move(&m).unwrap();
        assert_eq!(g.corporations[ci].cash, cash - 600 * n);
        done = true;
        break;
    }
    assert!(done, "no operating corporation with pool shares at its step A was found");
}

/// Rules 6.84: "The number of trains available for purchase in each game phase is also limited, except for Phase IV
/// trains, which are unlimited. NOTE: If Phase IV train certificates ever do run out, use Phase I train certificates
/// to represent the extra needed trains."
#[test]
fn rules_6_84_phase_iv_trains_are_unlimited() {
    let mut g = new_game(4, 684, &[]);
    let sixes: Vec<String> = g.depot.trains.iter().filter(|t| t.name == "6").map(|t| t.id.clone()).collect();
    assert_eq!(sixes.len(), 9, "Ruby's num_trains('6')");
    // every 6-train but the last leaves the depot; the last one bought leaves another
    for id in &sixes[..8] {
        g.g1846_remove_train(id);
    }
    let last = g.depot.trains.iter().find(|t| t.id == "6-8").cloned().unwrap();
    g.g1846_remove_train("6-8");
    g.g1846_restock_unlimited(&last);
    assert_eq!(g.depot.trains.iter().filter(|t| t.name == "6").map(|t| t.id.as_str()).collect::<Vec<_>>(), vec!["6-9"]);
    // not while another 6 is upcoming, and never for another train
    let nine = g.depot.trains.iter().find(|t| t.id == "6-9").cloned().unwrap();
    g.g1846_restock_unlimited(&nine);
    assert_eq!(g.depot.trains.iter().filter(|t| t.name == "6").count(), 1);
    let four = g.depot.trains.iter().find(|t| t.name == "4").cloned().unwrap();
    let fours = g.depot.trains.iter().filter(|t| t.name == "4").count();
    g.g1846_remove_train(&four.id);
    g.g1846_restock_unlimited(&four);
    assert_eq!(g.depot.trains.iter().filter(|t| t.name == "4").count(), fours - 1);
}

/// Rules 6.93: "An Independent Railroad's train cannot be run by its owning corporation in the round it is
/// purchased."
#[test]
fn rules_6_93_a_bought_minors_train_does_not_run_that_round() {
    let mut checked = 0usize;
    for seed in 0..20u64 {
        let mut found: Option<(BaseGame, Move)> = None;
        walk(4, 6_930 + seed, &[], 800, 0.0, |g, moves| {
            if found.is_some() {
                return;
            }
            if let Some(m) = moves.iter().find(|m| matches!(&m.action, Action::BuyCompany { company_sym, .. } if g.g46().minors.iter().any(|x| x == company_sym))) {
                found = Some((g.clone_for_search_without_log(), m.clone()));
            }
        });
        let Some((mut g, m)) = found else { continue };
        let Action::BuyCompany { entity_id: corp, company_sym: minor, .. } = m.action.clone() else { unreachable!() };
        let Some(train) = g.corporations[g.g1846_ci(&minor)].trains.first().map(|t| t.id.clone()) else { continue };
        g.g1846_apply_move(&m).unwrap();
        assert!(g.corporations[g.g1846_ci(&corp)].trains.iter().any(|t| t.id == train));
        assert!(!g.g1846_route_trains(&corp).iter().any(|t| t.id == train), "{minor}'s train runs for {corp} this round");
        checked += 1;
        if checked >= 3 {
            break;
        }
    }
    assert!(checked > 0, "no corporation bought a minor in the walks");
}

/// The designer's ruling (rulespal, 2017-01-13) where the rules are silent: a bankrupt player's private companies
/// "become property of the bank and stay inert until removed" (phase III). Their hex blocks and C&WI's reservation
/// stay; they pay nothing; nobody uses or buys them. Ruby closes them at once.
#[test]
fn ruling_a_bankrupt_players_privates_are_the_banks_and_inert() {
    // MC's block of B10 / B12 outlives its owner's bankruptcy
    let mut g = (0..200u64)
        .map(|s| new_game(4, 1_700 + s, &[]))
        .find(|g| g.g46().companies.iter().any(|c| c == "MC"))
        .expect("a game with MC");
    let mut moves = 0;
    while g.r46().kind == RoundKind::Draft {
        let ms = g.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
        g.g1846_apply_move(&ms[0]).unwrap();
        moves += 1;
        assert!(moves < 500);
    }
    let i = g.g1846_co_idx("MC").unwrap();
    let pid = g.companies[i].owner.player_id().expect("MC drafted by a player");
    g.g1846_company_to_bank_inert("MC");
    assert!(g.g1846_inert_company("MC"));
    assert_eq!(g.companies[i].owner, EntityId::bank());
    assert!(!g.companies[i].closed);
    assert!(!g.g46().player_companies.get(&pid).is_some_and(|v| v.iter().any(|c| c == "MC")));
    let b10 = g.hex_idx["B10"];
    let corp = a_corp(&g);
    assert_eq!(g.g1846_ability_blocking_hex(&Ent::Corp(corp.clone()), b10).as_deref(), Some("MC"), "the block stays");
    assert!(!g.g1846_purchasable_companies(&corp).iter().any(|c| c == "MC"), "nobody buys it");
    // it pays nothing
    let bank = g.bank.cash;
    let others: i32 = g
        .companies
        .iter()
        .filter(|c| !c.closed && (c.owner.is_player() || c.owner.is_corporation()) && c.revenue > 0)
        .map(|c| c.revenue)
        .sum();
    g.g1846_payout_companies();
    assert_eq!(bank - g.bank.cash, others, "only the owned privates are paid");
    // phase III removes it with the others
    g.g1846_event_close_companies();
    assert!(g.companies[i].closed);
    assert!(!g.g1846_inert_company("MC"));
    assert_eq!(g.g1846_ability_blocking_hex(&Ent::Corp(corp), b10), None);

    // and a bankruptcy makes the player's privates the bank's (walks: every bankruptcy whose player held one)
    let mut seen = 0usize;
    for seed in 0..40u64 {
        let mut before: Option<(BaseGame, Move)> = None;
        walk(3 + (seed % 3) as u32, 8_000 + seed, &[], 1500, 1.0, |g, moves| {
            if before.is_some() {
                return;
            }
            if let Some(m) = moves.iter().find(|m| m.action.action_type() == "bankrupt") {
                let corp = g.g1846_or_entity().unwrap();
                let p = g.g1846_corp_owner(&corp).player_id().unwrap();
                if !g.g46().player_companies.get(&p).map_or(true, |v| v.is_empty()) {
                    before = Some((g.clone_for_search_without_log(), m.clone()));
                }
            }
        });
        let Some((mut g, m)) = before else { continue };
        let corp = g.g1846_or_entity().unwrap();
        let p = g.g1846_corp_owner(&corp).player_id().unwrap();
        let held = g.g46().player_companies.get(&p).cloned().unwrap_or_default();
        g.g1846_apply_move(&m).unwrap();
        for c in &held {
            let ci = g.g1846_co_idx(c).unwrap();
            if !g.companies[ci].closed {
                assert!(g.g1846_inert_company(c), "seed {seed}: {c} not the bank's");
                assert_eq!(g.companies[ci].owner, EntityId::bank());
            }
        }
        seen += 1;
        if seen >= 2 {
            break;
        }
    }
    assert!(seen > 0, "no bankruptcy of a player holding a private in the walks");
}
