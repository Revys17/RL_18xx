//! The in-crate fuzz of the 1871 generator: random walks over the
//! generator's moves from the setup through the auction and the first stock
//! round (the engine parks at the operating round's start: a later stage),
//! at 3 and 4 players, under the printed-rules options and both cross-player
//! policies. A walk fails on a panic, on a generated move the engine refuses,
//! on a state of a ported round with no move, and on certificates and
//! `share_holders` that disagree.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::game::BaseGame;
use crate::title::g1871_data as data;
use crate::title::CrossPlayerPolicy;

use super::legal::Move;
use super::RoundKind;

pub(crate) fn new_game(players: u32, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=players).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
    let mut g = BaseGame::build_seeded(data::TITLE, ids, names, rules.iter().map(|s| s.to_string()).collect(), Some(seed));
    g.g71m().park_at_or = true;
    g
}

/// A move picked: a non-pass one with chance `busy`; a ranged move at its
/// low end, its high end or a step inside.
pub(crate) fn pick(moves: &[Move], rng: &mut StdRng, busy: f64) -> Move {
    let busy_moves: Vec<&Move> = moves.iter().filter(|m| m.action.action_type() != "pass").collect();
    let m = if !busy_moves.is_empty() && rng.gen::<f64>() < busy {
        busy_moves[rng.gen_range(0..busy_moves.len())]
    } else {
        &moves[rng.gen_range(0..moves.len())]
    };
    match m.price {
        Some(r) if r.hi > r.lo => {
            let k = (r.hi - r.lo) / r.step.max(1);
            let x = rng.gen::<f64>();
            let p = if x < 0.4 { r.lo } else if x < 0.5 { r.lo + k * r.step } else { r.lo + rng.gen_range(0..=k) * r.step };
            m.with_price(p)
        }
        _ => m.clone(),
    }
}

/// Every corporation's `share_holders` agree with its certificates (no
/// deleted certificate counted).
pub(crate) fn check_holders(g: &BaseGame) {
    let st = g.g71();
    for (corp, holders) in &st.shares.holders {
        // (a closed PEIR keeps its last `share_holders`, as Ruby's
        // `readjust_peir` returns before clearing them)
        if g.corporations[g.g1871_ci(corp)].closed {
            continue;
        }
        for (o, pct) in holders {
            let real = st.shares.percent_of(o, corp);
            assert_eq!(real, *pct, "{corp}: share_holders[{}] = {pct}, certificates {real}", o.0);
        }
        let total: i32 = st.shares.all.iter().filter(|s| &s.corp == corp && !s.deleted).map(|s| s.percent).sum();
        let held: i32 = holders.iter().map(|(_, p)| *p).sum();
        assert_eq!(total, held, "{corp}: share_holders sum {held}, certificates {total}");
    }
}

/// Walk until the operating round (or `max_moves`). Returns the moves
/// applied and the action types seen.
pub(crate) fn walk(g: &mut BaseGame, seed: u64, policy: CrossPlayerPolicy, busy: f64, max_moves: usize) -> (usize, Vec<String>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen: Vec<String> = Vec::new();
    let mut n = 0;
    while n < max_moves && !g.finished && matches!(g.r71().kind, RoundKind::Auction | RoundKind::Stock) {
        let moves = g.g1871_legal_moves_with(policy);
        assert!(!moves.is_empty(), "seed {seed}: no move in {:?}", g.r71().kind);
        let m = pick(&moves, &mut rng, busy);
        let t = format!("{}{}", m.action.action_type(), if m.pending.purchase_for.is_some() { "/ub" } else { "" });
        if !seen.contains(&t) {
            seen.push(t);
        }
        g.g1871_apply_move(&m)
            .unwrap_or_else(|e| panic!("seed {seed}: generated {:?} {:?} refused: {}", m.action, m.pending, e.message));
        assert!(g.g71().leniencies.is_empty(), "seed {seed}: a generated move took a Ruby leniency: {:?}", g.g71().leniencies);
        check_holders(g);
        n += 1;
    }
    (n, seen)
}

const RULES: [&[&str]; 4] = [
    &[],
    &["pdf_bid_multiple_of_5"],
    &["pdf_forced_buy_ties_from_auctioneer", "pdf_first_sr_ties_from_last_auctioneer"],
    &["pdf_unlimited_pool", "pdf_km_revenue", "pdf_no_presidents_certificate_sale", "pdf_presidency_ties_in_turn_order"],
];

#[test]
fn g1871_fuzz_walks_to_the_operating_round() {
    let mut seen_all: Vec<String> = Vec::new();
    let (mut total, mut reached) = (0, 0);
    for players in 3..=4u32 {
        for (ri, rules) in RULES.iter().enumerate() {
            for k in 0..12u64 {
                let seed = 7100 + 100 * players as u64 + 20 * ri as u64 + k;
                let policy = if k % 2 == 0 { CrossPlayerPolicy::RESTRICTED } else { CrossPlayerPolicy::RULES };
                let busy = [0.5, 0.8, 0.95][(k % 3) as usize];
                let mut g = new_game(players, seed, rules);
                let (n, seen) = walk(&mut g, seed, policy, busy, 3000);
                total += n;
                if g.r71().kind == RoundKind::Operating {
                    reached += 1;
                }
                for t in seen {
                    if !seen_all.contains(&t) {
                        seen_all.push(t);
                    }
                }
            }
        }
    }
    seen_all.sort();
    eprintln!("g1871 fuzz: {total} moves, {reached} / 96 walks reached the operating round; types {seen_all:?}");
    assert_eq!(reached, 96, "every walk reaches the operating round");
    for t in ["offer", "bid", "pass", "buy_shares", "buy_shares/ub"] {
        assert!(seen_all.iter().any(|s| s == t), "no walk played {t}");
    }
}

#[test]
fn g1871_policies_agree_before_the_operating_round() {
    for players in 3..=4u32 {
        for k in 0..4u64 {
            let seed = 7300 + 10 * players as u64 + k;
            let mut g = new_game(players, seed, &[]);
            let mut rng = StdRng::seed_from_u64(seed);
            let mut n = 0;
            while matches!(g.r71().kind, RoundKind::Auction | RoundKind::Stock) && n < 3000 {
                let a = g.g1871_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
                let b = g.g1871_legal_moves_with(CrossPlayerPolicy::RULES);
                let wa: Vec<String> = a.iter().map(|m| format!("{}{:?}", g.g1871_move_wire(m), m.price.map(|r| (r.lo, r.hi, r.step)))).collect();
                let wb: Vec<String> = b.iter().map(|m| format!("{}{:?}", g.g1871_move_wire(m), m.price.map(|r| (r.lo, r.hi, r.step)))).collect();
                assert_eq!(wa, wb, "{players}p seed {seed} move {n}: the policies differ");
                let m = pick(&a, &mut rng, 0.8);
                g.g1871_apply_move(&m).unwrap();
                n += 1;
            }
        }
    }
}

/// A game that plays every round (the operating round not parked).
pub(crate) fn new_game_full(players: u32, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=players).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
    BaseGame::build_seeded(data::TITLE, ids, names, rules.iter().map(|s| s.to_string()).collect(), Some(seed))
}

/// Walk a whole game (to its end or `max_moves`): every generated move
/// applies with no Ruby leniency, the certificates agree with `share_holders`,
/// and every position of an unfinished game has a move. Returns the moves
/// applied and the action types seen.
pub(crate) fn walk_full(g: &mut BaseGame, seed: u64, policy: CrossPlayerPolicy, busy: f64, max_moves: usize) -> (usize, Vec<String>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen: Vec<String> = Vec::new();
    let mut n = 0;
    while n < max_moves && !g.finished {
        let moves = g.g1871_legal_moves_with(policy);
        assert!(!moves.is_empty(), "seed {seed}: no move at {:?} {:?}", g.r71().kind, g.g1871_active_step().map(|i| g.r71().steps[i]));
        let m = pick(&moves, &mut rng, busy);
        let t = m.action.action_type().to_string();
        if !seen.contains(&t) {
            seen.push(t);
        }
        g.g1871_apply_move(&m)
            .unwrap_or_else(|e| panic!("seed {seed}: generated {:?} {:?} refused: {}", m.action, m.pending, e.message));
        assert!(g.g71().leniencies.is_empty(), "seed {seed}: a generated move took a Ruby leniency: {:?}", g.g71().leniencies);
        check_holders(g);
        n += 1;
    }
    (n, seen)
}

#[test]
fn g1871_fuzz_whole_games() {
    let mut seen_all: Vec<String> = Vec::new();
    let (mut total, mut ended) = (0, 0);
    let cases = 8u64;
    for players in 3..=4u32 {
        for k in 0..cases / 2 {
            let seed = 7500 + 10 * players as u64 + k;
            let rules: &[&str] = if k % 2 == 0 { &[] } else { RULES[3] };
            let policy = if k % 2 == 0 { CrossPlayerPolicy::RESTRICTED } else { CrossPlayerPolicy::RULES };
            let mut g = new_game_full(players, seed, rules);
            let (n, seen) = walk_full(&mut g, seed, policy, 0.85, 6000);
            total += n;
            ended += g.finished as u32;
            for t in seen {
                if !seen_all.contains(&t) {
                    seen_all.push(t);
                }
            }
        }
    }
    seen_all.sort();
    eprintln!("g1871 whole-game fuzz: {total} moves, {ended} / {cases} games ended; types {seen_all:?}");
    for t in ["lay_tile", "place_token", "run_routes", "dividend", "buy_train"] {
        assert!(seen_all.iter().any(|s| s == t), "no walk played {t}");
    }
}
