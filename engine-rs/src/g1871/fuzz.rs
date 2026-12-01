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

/// The `long` pick of the whole-game walks (scripts/g1871_fuzz.py's `--pick long`): trains and payouts favoured,
/// sales rare, never a voluntary bankruptcy, so that walks reach the later phases (the splits, the treasuries).
fn pick_long(moves: &[Move], rng: &mut StdRng) -> Move {
    use crate::actions::{Action, DividendKind};
    let w: Vec<f64> = moves
        .iter()
        .map(|m| match &m.action {
            Action::BuyTrain { .. } => 3.0,
            Action::Dividend { kind, .. } => {
                if *kind == DividendKind::Payout {
                    3.0
                } else {
                    0.2
                }
            }
            Action::SellShares { .. } => 0.05,
            Action::Bankrupt { .. } => 0.0,
            Action::Par { .. } => 0.3,
            Action::Split { .. } => 0.5,
            Action::Pass { .. } => 0.4,
            _ => 1.0,
        })
        .collect();
    let tot: f64 = w.iter().sum();
    let mut k = rng.gen_range(0..moves.len());
    if tot > 0.0 {
        let mut x = rng.gen::<f64>() * tot;
        for (i, wi) in w.iter().enumerate() {
            if x < *wi {
                k = i;
                break;
            }
            x -= wi;
        }
    }
    let m = &moves[k];
    match m.price {
        Some(r) if r.hi > r.lo => m.with_price(if rng.gen::<f64>() < 0.5 { r.lo } else { r.lo + rng.gen_range(0..=((r.hi - r.lo) / r.step.max(1)).min(12)) * r.step }),
        _ => m.clone(),
    }
}

/// One whole-game walk under `pdf_emr_treasury_first` (with `rules`), checking the printed rules' forced-buy order
/// (7.6.4) at every position where the operating corporation's treasury sale is due: the only sale offered is that
/// issue (every buyable treasury share, one sale), and no president's or Union Bank's sale, no bankruptcy and no
/// depot train the corporation's cash can't pay; no treasury dead end is ever noted. Returns (due positions, the
/// issues made, whether the game ended).
pub(crate) fn walk_emr_first(players: u32, seed: u64, rules: &[&str], policy: CrossPlayerPolicy) -> (usize, usize, bool) {
    use crate::actions::Action;
    let mut g = new_game_full(players, seed, rules);
    assert!(g.g1871_pdf("emr_treasury_first"));
    let mut rng = StdRng::seed_from_u64(seed ^ 0x7164);
    let (mut due, mut issued, mut n) = (0, 0, 0);
    while n < 6000 && !g.finished {
        let moves = g.g1871_legal_moves_with(policy);
        assert!(!moves.is_empty(), "seed {seed}: no move at {:?}", g.g1871_active_step().map(|i| g.r71().steps[i]));
        let cur = g.g1871_or_entity();
        let buy_train = g.g1871_active_step().map(|i| g.r71().steps[i]) == Some(super::Step::BuyTrain);
        if let Some(c) = cur.as_deref().filter(|c| buy_train && g.g1871_emr_treasury_due(c)) {
            due += 1;
            let want = g.g1871_emergency_issuable_bundles(c);
            let cash = g.corporations[g.g1871_ci(c)].cash;
            let mut sales = 0;
            for m in &moves {
                match &m.action {
                    Action::SellShares { entity_id, share_indices, .. } => {
                        assert_eq!(entity_id, c, "seed {seed} @{n}: another's sale before {c}'s treasury: {:?}", m.action);
                        assert_eq!(share_indices.len(), want[0].shares.len(), "seed {seed} @{n}: a part of {c}'s treasury");
                        sales += 1;
                    }
                    Action::Bankrupt { .. } => panic!("seed {seed} @{n}: a bankruptcy before {c}'s treasury sale"),
                    Action::BuyTrain { from, price, .. } if from == "depot" => {
                        assert!(*price <= cash, "seed {seed} @{n}: a contribution before {c}'s treasury sale");
                    }
                    _ => {}
                }
            }
            assert_eq!(sales, 1, "seed {seed} @{n}: {c}'s treasury sale offered once");
        }
        // (the treasury's issue taken often where it is due, so that the walks go on to the president's money)
        let issue = moves.iter().find(|m| matches!(&m.action, Action::SellShares { entity_id, .. } if Some(entity_id) == cur.as_ref()));
        let m = match issue {
            Some(m) if rng.gen::<f64>() < 0.7 => m.clone(),
            _ => pick_long(&moves, &mut rng),
        };
        if matches!(&m.action, Action::SellShares { entity_id, .. } if Some(entity_id) == cur.as_ref()) {
            issued += 1;
        }
        g.g1871_apply_move(&m)
            .unwrap_or_else(|e| panic!("seed {seed}: generated {:?} {:?} refused: {}", m.action, m.pending, e.message));
        assert!(g.g71().leniencies.is_empty(), "seed {seed}: a generated move took a Ruby leniency: {:?}", g.g71().leniencies);
        assert!(
            !g.g71().ruby_dead_ends.iter().any(|d| d.contains("treasury sells")),
            "seed {seed}: the treasury dead end under pdf_emr_treasury_first"
        );
        check_holders(&g);
        n += 1;
    }
    (due, issued, g.finished)
}

/// `pdf_emr_treasury_first` (PDF 7.6.4's order: the company's treasury, then the president): long whole-game walks,
/// alone and with every printed-rules option, both policies, 3 and 4 players (seeds whose walks reach a forced buy
/// with a treasury to sell; `scan_1871_emr_seeds` finds them).
#[test]
fn g1871_emr_treasury_first_walks() {
    const ALL_PDF: &[&str] = &[
        "pdf_km_revenue",
        "pdf_bid_multiple_of_5",
        "pdf_forced_buy_ties_from_auctioneer",
        "pdf_first_sr_ties_from_last_auctioneer",
        "pdf_unlimited_pool",
        "pdf_no_presidents_certificate_sale",
        "pdf_presidency_ties_in_turn_order",
        "pdf_vr_owner_only",
        "pdf_ub_emr_order",
        "pdf_emr_treasury_first",
    ];
    let (mut due, mut issued, mut ended) = (0, 0, 0);
    for &(players, seed, all, rules) in EMR_SEEDS {
        let set: &[&str] = if all { ALL_PDF } else { &["pdf_emr_treasury_first"] };
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (d, i, e) = walk_emr_first(players, seed, set, policy);
        eprintln!("    ({players}, {seed}, {all}, {rules}): due {d}, issued {i}, ended {e}");
        due += d;
        issued += i;
        ended += e as usize;
    }
    eprintln!("g1871 pdf_emr_treasury_first walks: {} walks, {ended} ended, {due} positions with the treasury due, {issued} issues", EMR_SEEDS.len());
    assert_eq!(ended, EMR_SEEDS.len(), "every walk ends");
    assert!(due > 0 && issued > 0, "no walk reached a treasury sale: re-scan the seeds");
}

/// (players, seed, every printed-rules option?, rules policy?) for `g1871_emr_treasury_first_walks`.
const EMR_SEEDS: &[(u32, u64, bool, bool)] = &[(3, 8112, false, false), (4, 8106, false, true), (3, 8119, true, true), (4, 8115, true, false)];

/// Finds seeds for EMR_SEEDS: the due positions and issues of the walks for seeds `G1871_SCAN_FROM` ..
/// `G1871_SCAN_TO` (default 8100 .. 8140).
#[test]
#[ignore]
fn scan_1871_emr_seeds() {
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    for seed in env("G1871_SCAN_FROM", 8100)..env("G1871_SCAN_TO", 8140) {
        for players in 3..=4u32 {
            let (d, i, e) = walk_emr_first(players, seed, &["pdf_emr_treasury_first"], CrossPlayerPolicy::RULES);
            eprintln!("    ({players}, {seed}) due {d} issued {i} ended {e}");
        }
    }
}
