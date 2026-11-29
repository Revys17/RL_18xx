//! The in-crate fuzz of the 1817 generator (docs/RUST_PORT_1817_1871_1846.md
//! §4.3 step 7): random walks over the generator's moves from the setup
//! through the private auction and the first stock round, at every player
//! count Ruby allows, under the optional rules and both cross-player
//! policies. A walk fails on a panic, on a generated move (at any price of
//! its range) the engine refuses, and on a state of a ported round with no
//! move. It stops where the operating round's stage begins.
//!
//! The synthetic walks start the stock round in a later phase (5: sizes
//! 5 and 10) with the corporations marked as operated, so the generator and
//! the step reach what the first stock round of a real game never does —
//! the size choice, treasury and pool buys, sales and the presidency, shorts
//! and their buy-back, redemptions, the end-of-round moves. Those states are
//! not Ruby's (no real game is there yet); they check soundness (every move
//! offered applies) and that nothing panics.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::legal::Move;
use super::RoundKind;

pub(crate) fn new_game(players: u32, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=players).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
    BaseGame::build_seeded("1817", ids, names, rules.iter().map(|s| s.to_string()).collect(), Some(seed))
}

/// A price on the move's range (the low end, the high end or a grid point).
pub(crate) fn pick_price(m: &Move, rng: &mut StdRng) -> Move {
    match m.price {
        Some(r) => {
            let k = ((r.hi - r.lo).max(0) / r.step.max(1)) as i32;
            let p = match rng.gen_range(0..4) {
                0 => r.lo,
                1 => r.lo + k * r.step,
                _ => r.lo + rng.gen_range(0..=k) * r.step,
            };
            m.with_price(p)
        }
        None => m.clone(),
    }
}

/// Pick a move: a non-pass one most of the time.
pub(crate) fn pick<'a>(moves: &'a [Move], rng: &mut StdRng, busy: f64) -> &'a Move {
    let busy_moves: Vec<&Move> = moves.iter().filter(|m| m.action.action_type() != "pass").collect();
    if !busy_moves.is_empty() && rng.gen::<f64>() < busy {
        busy_moves[rng.gen_range(0..busy_moves.len())]
    } else {
        &moves[rng.gen_range(0..moves.len())]
    }
}

/// Walk until the first operating round (or `max_moves`). Returns the moves
/// applied and the action types seen.
pub(crate) fn walk(g: &mut BaseGame, seed: u64, policy: CrossPlayerPolicy, busy: f64, max_moves: usize) -> (usize, Vec<String>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen: Vec<String> = Vec::new();
    let mut n = 0;
    while n < max_moves && !g.finished && matches!(g.r17().kind, RoundKind::Auction | RoundKind::Stock) {
        let moves = g.g1817_legal_moves_with(policy);
        assert!(
            !moves.is_empty(),
            "seed {seed}: no move in {:?} (step {:?})",
            g.r17().kind,
            g.g1817_active_step().map(|i| g.r17().steps[i])
        );
        let m = pick_price(pick(&moves, &mut rng, busy), &mut rng);
        let t = m.action.action_type().to_string();
        if !seen.contains(&t) {
            seen.push(t);
        }
        g.g1817_process_action(&m.action)
            .unwrap_or_else(|e| panic!("seed {seed}: generated {:?} refused: {}", m.action, e.message));
        n += 1;
    }
    (n, seen)
}

const RULES: [&[&str]; 4] = [&[], &["volatility"], &["short_squeeze", "five_shorts"], &["modern_trains", "volatility"]];

#[test]
fn fuzz_walks_reach_the_operating_round() {
    let mut walks = 0;
    let mut total = 0;
    for players in 3..=6u32 {
        for (ri, rules) in RULES.iter().enumerate() {
            for (pi, policy) in [CrossPlayerPolicy::RESTRICTED, CrossPlayerPolicy::RULES].into_iter().enumerate() {
                for k in 0..2u64 {
                    let seed = 1817 + 100 * players as u64 + 10 * ri as u64 + 2 * pi as u64 + k;
                    let mut g = new_game(players, seed, rules);
                    let (n, _) = walk(&mut g, seed, policy, if k == 0 { 0.6 } else { 0.9 }, 3000);
                    assert_eq!(g.r17().kind, RoundKind::Operating, "{players}p seed {seed} {rules:?}: stopped after {n}");
                    walks += 1;
                    total += n;
                }
            }
        }
    }
    eprintln!("1817 fuzz: {walks} walks, {total} moves");
}

#[test]
fn fuzz_walks_at_seven_to_twelve_players() {
    for players in 7..=12u32 {
        for (ri, rules) in [RULES[0], RULES[1]].iter().enumerate() {
            let seed = 9000 + players as u64 * 10 + ri as u64;
            let mut g = new_game(players, seed, rules);
            let (n, _) = walk(&mut g, seed, CrossPlayerPolicy::RESTRICTED, 0.7, 3000);
            assert_eq!(g.r17().kind, RoundKind::Operating, "{players}p seed {seed}: stopped after {n}");
        }
    }
}

/// Play the auction, then put the stock round in phase 5 with every started
/// corporation operated: the walk then sizes, buys, sells, shorts and
/// redeems.
#[test]
fn fuzz_synthetic_later_stock_round() {
    let mut types: Vec<String> = Vec::new();
    for players in 3..=6u32 {
        for (ri, rules) in RULES.iter().enumerate() {
            let seed = 5000 + players as u64 * 10 + ri as u64;
            let mut g = new_game(players, seed, rules);
            let mut rng = StdRng::seed_from_u64(seed);
            // the auction, then the first stock round's corporations started
            while g.r17().kind == RoundKind::Auction {
                let moves = g.g1817_legal_moves();
                let m = pick_price(pick(&moves, &mut rng, 0.7), &mut rng);
                g.g1817_process_action(&m.action).unwrap();
            }
            g.phase.name = "5".to_string();
            for step in 0..400 {
                if g.r17().kind != RoundKind::Stock {
                    break;
                }
                // the started corporations of even-coded name (and not
                // forming) have operated: they can be sold and shorted
                let forming = g.sr().winning_bid.as_ref().map(|w| w.corp.clone());
                let started: Vec<String> = g
                    .g17()
                    .corps
                    .iter()
                    .filter(|(s, c)| c.ipoed && !c.operated && s.as_bytes()[0] % 2 == 0 && forming.as_deref() != Some(s.as_str()))
                    .map(|(s, _)| s.clone())
                    .collect();
                for s in started {
                    g.g17m().corps.get_mut(&s).unwrap().operated = true;
                }
                let moves = g.g1817_legal_moves();
                assert!(!moves.is_empty(), "{players}p seed {seed}: no move");
                let m = pick_price(pick(&moves, &mut rng, 0.85), &mut rng);
                let t = m.action.action_type().to_string();
                if !types.contains(&t) {
                    types.push(t);
                }
                g.g1817_process_action(&m.action)
                    .unwrap_or_else(|e| panic!("{players}p seed {seed}: generated {:?} refused: {}", m.action, e.message));
                // the certificates and share_holders agree for every corporation
                for c in &g.corporations {
                    let sp = &g.g17().shares;
                    let sum: i32 = sp.all.iter().filter(|s| s.corp == c.sym).map(|s| s.percent).sum();
                    let held: i32 = sp.holders.get(&c.sym).map(|h| h.iter().map(|x| x.1).sum()).unwrap_or(0);
                    assert_eq!(sum, held, "{players}p seed {seed}: {} certificates vs share_holders", c.sym);
                    if g.g17().corps[&c.sym].ipoed {
                        assert_eq!(sum, 100, "{players}p seed {seed}: {} sums to {sum}", c.sym);
                    }
                }
            }
        }
    }
    eprintln!("synthetic stock round: {types:?}");
    for t in ["choose", "buy_shares", "sell_shares", "short", "bid", "assign", "place_token", "take_loan"] {
        assert!(types.iter().any(|x| x == t), "the synthetic walks never offered {t}: {types:?}");
    }
}

/// Walk through the private auction, the first stock round and the first
/// operating round, up to the merger round (its stage comes next).
pub(crate) fn walk_through_or(
    g: &mut BaseGame,
    seed: u64,
    policy: CrossPlayerPolicy,
    busy: f64,
    max_moves: usize,
    types: &mut Vec<String>,
) -> usize {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut n = 0;
    while n < max_moves && !g.finished && matches!(g.r17().kind, RoundKind::Auction | RoundKind::Stock | RoundKind::Operating) {
        let moves = g.g1817_legal_moves_with(policy);
        if moves.is_empty() {
            // the candidates and why each was refused
            let bi = g.g1817_active_step().unwrap();
            let ent = g.g1817_step_current_entity(bi).unwrap();
            let mut cands = Vec::new();
            g.g1817_gen_or(bi, &ent, policy, &mut cands);
            let why: Vec<String> = cands
                .iter()
                .map(|m| {
                    let mut c = g.clone_for_search_without_log();
                    format!("{:?} -> {:?}", m.action, c.g1817_process_action(&m.action).err().map(|e| e.message))
                })
                .collect();
            panic!(
                "seed {seed}: no move in {:?} (step {:?}, entity {ent:?}): {why:?}",
                g.r17().kind,
                g.r17().steps[bi]
            );
        }
        let m = pick_price(pick(&moves, &mut rng, busy), &mut rng);
        let t = m.action.action_type().to_string();
        if g.r17().kind == RoundKind::Operating && !types.contains(&t) {
            types.push(t);
        }
        g.g1817_process_action(&m.action)
            .unwrap_or_else(|e| panic!("seed {seed}: generated {:?} refused: {}", m.action, e.message));
        n += 1;
    }
    n
}

#[test]
fn fuzz_walks_through_the_first_operating_round() {
    let mut types: Vec<String> = Vec::new();
    let mut walks = 0;
    let mut total = 0;
    for players in 3..=6u32 {
        for (ri, rules) in RULES.iter().enumerate() {
            for (pi, policy) in [CrossPlayerPolicy::RESTRICTED, CrossPlayerPolicy::RULES].into_iter().enumerate() {
                let seed = 21817 + 100 * players as u64 + 10 * ri as u64 + pi as u64;
                let mut g = new_game(players, seed, rules);
                let n = walk_through_or(&mut g, seed, policy, 0.8, 6000, &mut types);
                assert!(
                    g.finished || matches!(g.r17().kind, RoundKind::Merger | RoundKind::Acquisition),
                    "{players}p seed {seed} {rules:?}: stopped in {:?} after {n}",
                    g.r17().kind
                );
                walks += 1;
                total += n;
            }
        }
    }
    eprintln!("1817 OR fuzz: {walks} walks, {total} moves, OR types {types:?}");
    // (no train runs in the first operating round: trains are bought at a
    // turn's end; the synthetic walks run them)
    for t in ["lay_tile", "place_token", "buy_train", "pass", "take_loan"] {
        assert!(types.iter().any(|x| x == t), "the OR walks never offered {t}: {types:?}");
    }
}

/// The first operating round in a later phase: at its start the depot's
/// trains up to the first `head` are exported (each as if bought: the
/// phases change, trains rust), so corporations buy later trains, upgrade
/// tiles, discard and default on interest.
#[test]
fn fuzz_synthetic_later_operating_round() {
    let mut types: Vec<String> = Vec::new();
    for (hi, head) in ["3", "4", "5", "6", "8"].iter().enumerate() {
        for players in 3..=6u32 {
            for (ri, rules) in RULES.iter().enumerate() {
                let seed = 31817 + 1000 * hi as u64 + players as u64 * 10 + ri as u64;
                let mut g = new_game(players, seed, rules);
                let mut rng = StdRng::seed_from_u64(seed);
                while matches!(g.r17().kind, RoundKind::Auction | RoundKind::Stock) {
                    let moves = g.g1817_legal_moves();
                    let m = pick_price(pick(&moves, &mut rng, 0.8), &mut rng);
                    g.g1817_process_action(&m.action).unwrap();
                }
                // export up to the head train (phases, rusting), give every
                // corporation some money for later trains
                while g.depot.trains.first().map_or(false, |t| t.name != *head) {
                    let t = g.depot.trains[0].clone();
                    g.g1817_remove_train(&t);
                    g.g1817_phase_buying_train(&t);
                }
                // every floated corporation has money and the head train (as
                // if bought: the operating round's trains are bought last, so
                // the first round runs no train otherwise)
                let floated: Vec<String> = g.corporations.iter().filter(|c| c.floated).map(|c| c.sym.clone()).collect();
                for c in floated {
                    let ci = g.g1817_ci(&c);
                    g.corporations[ci].cash += 900;
                    if g.corporations[ci].trains.len() < g.g1817_train_limit() as usize {
                        if let Some(t) = g.depot.trains.first().cloned() {
                            g.g1817_remove_train(&t);
                            let mut t2 = t.clone();
                            t2.owner = crate::entities::EntityId::corporation(&c);
                            g.corporations[ci].trains.push(t2);
                            g.g1817_phase_buying_train(&t);
                        }
                    }
                }
                let n = walk_through_or(&mut g, seed, CrossPlayerPolicy::RULES, 0.85, 4000, &mut types);
                assert!(
                    g.finished || matches!(g.r17().kind, RoundKind::Merger | RoundKind::Acquisition),
                    "{head} {players}p seed {seed}: stopped in {:?} after {n}",
                    g.r17().kind
                );
            }
        }
    }
    eprintln!("synthetic later operating round: {types:?}");
    for t in ["lay_tile", "buy_train", "run_routes", "dividend", "payoff_loan"] {
        assert!(types.iter().any(|x| x == t), "the synthetic OR walks never offered {t}: {types:?}");
    }
}

/// Walk every round (the merger and acquisition rounds included) until the
/// game ends or `max_moves`; returns the moves and the types seen per round.
pub(crate) fn walk_game(
    g: &mut BaseGame,
    seed: u64,
    policy: CrossPlayerPolicy,
    busy: f64,
    max_moves: usize,
    types: &mut Vec<String>,
) -> usize {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut n = 0;
    while n < max_moves && !g.finished {
        let moves = g.g1817_legal_moves_with(policy);
        if moves.is_empty() {
            let bi = g.g1817_active_step();
            panic!(
                "seed {seed}: no move in {:?} (step {:?}, entity {:?})",
                g.r17().kind,
                bi.map(|i| g.r17().steps[i]),
                bi.and_then(|i| g.g1817_step_current_entity(i))
            );
        }
        let m = pick_price(pick(&moves, &mut rng, busy), &mut rng);
        let t = format!("{}:{}", g.r17().kind.ruby_name(), m.action.action_type());
        if !types.contains(&t) {
            types.push(t);
        }
        g.g1817_process_action(&m.action)
            .unwrap_or_else(|e| panic!("seed {seed}: generated {:?} refused: {}", m.action, e.message));
        n += 1;
    }
    n
}

#[test]
fn fuzz_full_games() {
    let mut types: Vec<String> = Vec::new();
    let mut finished = 0;
    let mut total = 0;
    for players in 3..=6u32 {
        for (ri, rules) in RULES.iter().enumerate() {
            for (pi, policy) in [CrossPlayerPolicy::RESTRICTED, CrossPlayerPolicy::RULES].into_iter().enumerate() {
                let seed = 41817 + 100 * players as u64 + 10 * ri as u64 + pi as u64;
                let mut g = new_game(players, seed, rules);
                total += walk_game(&mut g, seed, policy, 0.75, 5000, &mut types);
                if g.finished {
                    finished += 1;
                }
            }
        }
    }
    types.sort();
    eprintln!("1817 full-game fuzz: {total} moves, {finished} games finished, types {types:?}");
    for t in ["Merger:pass", "Acquisition:pass", "Operating:run_routes", "Operating:dividend"] {
        assert!(types.iter().any(|x| x == t), "the full-game walks never offered {t}");
    }
}
