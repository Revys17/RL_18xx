//! The 1817 neutrality pin (docs/RUST_PORT_1817_1871_1846.md §4.3 step 14, the terms with the training
//! session): fixed-seed walks of the 1817 generator, hashed, pinned. Each walk plays the generator's moves
//! from the setup through the private auction and the first stock round, at 3-6 players, under four
//! optional-rule combinations and both cross-player policies, and hashes every position's moves (sorted 18xx.games
//! dicts and price ranges), the move and price chosen, and the state where the walk ends (`g1817_snapshot`).
//!
//! The first pin's walks stop at the first operating round, so the later stages leave its digests unchanged;
//! a change to what the auction or the first stock round offers or does moves them. The full-game pin
//! (`training_neutrality_1817_full_walks`, added with the operating, merger and acquisition rounds) walks the same
//! cases (seeds + 1000) through every round to the game's end: any rules or generator change moves it. The
//! legal-move walks (`training_neutrality_1817_legal_move_walks`, the training session's check as for 1822, at the
//! end of the file) hash every position's moves in the GENERATOR'S ORDER under BOTH policies, with a pick that
//! keeps companies alive so that every walk reaches the 8 phase: a change to the generator's order moves them too. Like
//! `crate::neutrality`'s pins: nothing here depends on hash-map order, and a digest is re-pinned only for an
//! intended change, said so in its commit. Each walk prints its line to paste:
//!
//!   cargo test --release --no-default-features --features python neutrality_1817 -- --nocapture

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::title::CrossPlayerPolicy;

use super::fuzz::new_game;
use super::RoundKind;

/// FNV-1a, 64 bits (stable across Rust versions and platforms).
struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= x as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.bytes(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.bytes(s.as_bytes());
    }
}

/// The optional-rule combinations of the walks.
const RULES_1817: [&[&str]; 4] = [&[], &["volatility"], &["short_squeeze", "five_shorts"], &["modern_trains", "volatility"]];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pick {
    Uniform,
    Busy,
}

/// One walk: its digest, the moves applied, and the round it ended in.
fn walk_1817(players: u32, seed: u64, rules: &[&str], policy: CrossPlayerPolicy, pick: Pick, max_moves: usize) -> (u64, usize, String) {
    walk_1817_rounds(players, seed, rules, policy, pick, max_moves, false)
}

/// A walk; `all_rounds`: through every round (the operating, merger and acquisition rounds too) to the game's
/// end or `max_moves`, else only the auction and the first stock round.
fn walk_1817_rounds(
    players: u32,
    seed: u64,
    rules: &[&str],
    policy: CrossPlayerPolicy,
    pick: Pick,
    max_moves: usize,
    all_rounds: bool,
) -> (u64, usize, String) {
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut h = Fnv::new();
    let mut moves = 0usize;
    while moves < max_moves && !g.finished && (all_rounds || matches!(g.r17().kind, RoundKind::Auction | RoundKind::Stock)) {
        let legal = g.g1817_legal_moves_with(policy);
        let mut rows: Vec<(String, Option<(i32, i32, i32)>, usize)> = legal
            .iter()
            .enumerate()
            .map(|(i, m)| (g.g1817_move_wire(m).to_string(), m.price.map(|r| (r.lo, r.hi, r.step)), i))
            .collect();
        rows.sort();
        if rows.is_empty() {
            break;
        }
        h.u64(rows.len() as u64);
        for (w, r, _) in &rows {
            h.str(w);
            match r {
                Some((lo, hi, step)) => {
                    h.i64(*lo as i64);
                    h.i64(*hi as i64);
                    h.i64(*step as i64);
                }
                None => h.i64(i64::MIN),
            }
        }
        let k = match pick {
            Pick::Uniform => rng.gen_range(0..rows.len()),
            Pick::Busy => {
                let busy: Vec<usize> = (0..rows.len()).filter(|&i| !rows[i].0.contains("\"type\":\"pass\"")).collect();
                if !busy.is_empty() && rng.gen::<f64>() < 0.8 {
                    busy[rng.gen_range(0..busy.len())]
                } else {
                    rng.gen_range(0..rows.len())
                }
            }
        };
        let m = &legal[rows[k].2];
        let m = match m.price {
            Some(r) => {
                let n = ((r.hi - r.lo).max(0) / r.step.max(1)) as i32;
                m.with_price(r.lo + rng.gen_range(0..=n) * r.step.max(1))
            }
            None => m.clone(),
        };
        h.u64(k as u64);
        h.str(&g.g1817_move_wire(&m).to_string());
        g.g1817_process_action(&m.action)
            .unwrap_or_else(|e| panic!("1817 {players}p seed {seed}: generated move refused: {}", e.message));
        moves += 1;
    }
    h.str(&end_state(&g));
    (h.0, moves, g.r17().kind.ruby_name().to_string())
}

/// The walk's end, as fixed fields of the snapshot (so a field later stages add to the snapshot does not move
/// the digest): the round, step and entity, the players (cash, passed, order), the bank, each corporation's
/// price, cash, size, certificates, loans, tokens and president, the companies' owners, the loans left.
fn end_state(g: &crate::game::BaseGame) -> String {
    let s = g.g1817_snapshot_value().unwrap_or_default();
    let corps: Vec<serde_json::Value> = s["corps"]
        .as_object()
        .map(|m| {
            m.iter()
                .map(|(k, c)| serde_json::json!([k, c["p"], c["cash"], c["total_shares"], c["shares"], c["loans"]]))
                .collect()
        })
        .unwrap_or_default();
    let companies: Vec<serde_json::Value> =
        s["companies"].as_array().map(|a| a.iter().map(|c| serde_json::json!([c["sym"], c["owner"], c["closed"]])).collect()).unwrap_or_default();
    serde_json::json!([
        s["round"], s["step"], s["ent"], s["players"], s["order"], s["bank"], corps, s["corp_tokens"], s["corp_owner"],
        companies, s["loans"]["available"]
    ])
    .to_string()
}

const MAX_MOVES_1817: usize = 3000;
/// 16 walks: 3-6 players x the four rule combinations, alternating the policy and the pick.
const WALKS_1817: u64 = 16;

fn cases_1817() -> Vec<(u32, u64, usize, bool, Pick)> {
    (0..WALKS_1817)
        .map(|k| {
            let players = 3 + (k % 4) as u32;
            let combo = (k / 4) as usize;
            let rules = (k + k / 4) % 2 == 1;
            let pick = if k % 2 == 0 { Pick::Busy } else { Pick::Uniform };
            (players, 1817 + k, combo, rules, pick)
        })
        .collect()
}

/// (players, seed, rule combination (RULES_1817), rules policy?, pick, digest): pinned at the stock round's
/// stage of the 1817 port (branch port/g1817).
#[rustfmt::skip]
const PINNED_1817: &[(u32, u64, usize, bool, Pick, u64)] = {
    use Pick::*;
    &[
        (3, 1817, 0, false, Busy, 0x29680366e4e2f79e), // 29 moves, ends in Operating
        (4, 1818, 0, true, Uniform, 0x6a0bbd10216e6181), // 53 moves, ends in Operating
        (5, 1819, 0, false, Busy, 0xe44cfc8dd5ced9e2), // 46 moves, ends in Operating
        (6, 1820, 0, true, Uniform, 0xf4d5ec97b130d922), // 62 moves, ends in Operating
        (3, 1821, 1, true, Busy, 0x140259bff414714e), // 53 moves, ends in Operating
        (4, 1822, 1, false, Uniform, 0xc791da7232832f9c), // 64 moves, ends in Operating
        (5, 1823, 1, true, Busy, 0xc0e703cea6a43431), // 60 moves, ends in Operating
        (6, 1824, 1, false, Uniform, 0xaa2e326684d8b90c), // 59 moves, ends in Operating
        (3, 1825, 2, false, Busy, 0x121ab28042351822), // 62 moves, ends in Operating
        (4, 1826, 2, true, Uniform, 0x94d689fa910c254b), // 54 moves, ends in Operating
        (5, 1827, 2, false, Busy, 0x8b6ab974c005cf36), // 55 moves, ends in Operating
        (6, 1828, 2, true, Uniform, 0x2668d1271564c19c), // 74 moves, ends in Operating
        (3, 1829, 3, true, Busy, 0x43177522acceb658), // 64 moves, ends in Operating
        (4, 1830, 3, false, Uniform, 0x872d7704080399e0), // 84 moves, ends in Operating
        (5, 1831, 3, true, Busy, 0xa2c7a9396c096728), // 62 moves, ends in Operating
        (6, 1832, 3, false, Uniform, 0xb0d78f712caa58cc), // 90 moves, ends in Operating
    ]
};

#[test]
fn training_neutrality_1817_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    for (players, seed, combo, rules, pick) in cases_1817() {
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (digest, n, round) = walk_1817(players, seed, RULES_1817[combo], policy, pick, MAX_MOVES_1817);
        total += n;
        eprintln!("        ({players}, {seed}, {combo}, {rules}, {pick:?}, 0x{digest:016x}), // {n} moves, ends in {round}");
        got.push((players, seed, combo, rules, pick, digest));
    }
    eprintln!("training neutrality 1817: {} walks, {total} moves", got.len());
    assert_eq!(got.len(), PINNED_1817.len(), "the pinned 1817 list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1817) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1817 list's order changed");
        assert_eq!(
            g.5, p.5,
            "1817's generator or rules changed: {}p seed {} rules {:?} policy rules {} {:?}",
            g.0, g.1, RULES_1817[g.2], g.3, g.4
        );
    }
}

const MAX_MOVES_1817_FULL: usize = 1500;

/// (players, seed, rule combination, rules policy?, pick, digest) of the full-game walks: pinned at the
/// operating, merger and acquisition rounds' stage of the 1817 port (branch port/g1817). Each walks every round
/// to the game's end or 1,500 moves. Re-pinned (intended, 7 of 16 walks) for Caleb's printed-rule decisions of
/// 2026-12-01 (§11.48: the bankruptcy only after every sale, its leftovers placed, mergers of one president only,
/// privates $0 in the final scores).
#[rustfmt::skip]
const PINNED_1817_FULL: &[(u32, u64, usize, bool, Pick, u64)] = {
    use Pick::*;
    &[
        (3, 2817, 0, false, Busy, 0xf112e71e08e44026), // 79 moves, ends in Operating
        (4, 2818, 0, true, Uniform, 0xabc4d71288853078), // 94 moves, ends in Stock
        (5, 2819, 0, false, Busy, 0x81bab030d4f99e1b), // 131 moves, ends in Stock
        (6, 2820, 0, true, Uniform, 0x124183508856f1b7), // 198 moves, ends in Stock
        (3, 2821, 1, true, Busy, 0xf99b908a51e0e353), // 72 moves, ends in Operating
        (4, 2822, 1, false, Uniform, 0xdd3f1e8f4440faf5), // 171 moves, ends in Operating
        (5, 2823, 1, true, Busy, 0x4199a4b90409a65e), // 101 moves, ends in Stock
        (6, 2824, 1, false, Uniform, 0x9c67305827115713), // 244 moves, ends in Acquisition
        (3, 2825, 2, false, Busy, 0xc100d6293a101385), // 61 moves, ends in Stock
        (4, 2826, 2, true, Uniform, 0xff5397e5418ce4de), // 348 moves, ends in Acquisition
        (5, 2827, 2, false, Busy, 0xc781a713c42161f0), // 79 moves, ends in Stock
        (6, 2828, 2, true, Uniform, 0x39874b737babb781), // 140 moves, ends in Stock
        (3, 2829, 3, true, Busy, 0xce8d37e671b33767), // 98 moves, ends in Acquisition
        (4, 2830, 3, false, Uniform, 0xd2c8266e90097883), // 218 moves, ends in Acquisition
        (5, 2831, 3, true, Busy, 0x446151ed5df420ac), // 88 moves, ends in Stock
        (6, 2832, 3, false, Uniform, 0xf929e73efe3dd05e), // 182 moves, ends in Stock
    ]
};

/// The full-game pin: the same 16 cases (seeds + 1000) through every round.
#[test]
fn training_neutrality_1817_full_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    for (players, seed, combo, rules, pick) in cases_1817() {
        let seed = seed + 1000;
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (digest, n, round) =
            walk_1817_rounds(players, seed, RULES_1817[combo], policy, pick, MAX_MOVES_1817_FULL, true);
        total += n;
        eprintln!("        ({players}, {seed}, {combo}, {rules}, {pick:?}, 0x{digest:016x}), // {n} moves, ends in {round}");
        got.push((players, seed, combo, rules, pick, digest));
    }
    eprintln!("training neutrality 1817 (full games): {} walks, {total} moves", got.len());
    assert_eq!(got.len(), PINNED_1817_FULL.len(), "the pinned 1817 full-game list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1817_FULL) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1817 full-game list's order changed");
        assert_eq!(
            g.5, p.5,
            "1817's generator or rules changed: {}p seed {} rules {:?} policy rules {} {:?}",
            g.0, g.1, RULES_1817[g.2], g.3, g.4
        );
    }
}

/// The same walk twice gives the same digest (no hash-map order in the generator or the engine).
#[test]
fn training_neutrality_1817_walk_is_deterministic() {
    let a = walk_1817(4, 7, RULES_1817[1], CrossPlayerPolicy::RESTRICTED, Pick::Busy, 300);
    let b = walk_1817(4, 7, RULES_1817[1], CrossPlayerPolicy::RESTRICTED, Pick::Busy, 300);
    assert_eq!((a.0, a.1), (b.0, b.1));
}

// =====================================================================================================================
// The 1817 legal-move walk (docs/RUST_PORT_1817_1871_1846.md §11.43): the training session's check as for 1822 --
// fixed-seed walks hashing, at every position, the moves IN THE GENERATOR'S ORDER under BOTH cross-player policies
// (each move's position in the list -- 1817 has no RL layout, so its index is that position --, its 18xx.games dict
// and its price range), the index and price chosen, the engine's action log, the end state and the result. Unlike
// the two pins above (sorted move dicts, random play that ends most games by a bankruptcy within a few sets), the
// pick keeps companies alive (routes run, trains bought, few loans, sales and shorts), so the walks reach the late
// game: the 8 phase, the final phase's end, conversions, mergers, acquisitions and shorts. A change to what any
// round offers, to the order the generator lists it in, or to what a move does moves the digests.
//
//   cargo test --release --no-default-features --features python neutrality_1817_legal -- --nocapture

/// The legal-move walks' optional-rule combinations: none; all four; the two shorts rules with modern trains;
/// volatility.
const RULES_1817_LEGAL: [&[&str]; 4] = [
    &[],
    &["short_squeeze", "five_shorts", "modern_trains", "volatility"],
    &["short_squeeze", "five_shorts", "modern_trains"],
    &["volatility"],
];

/// The steady pick's chance of each kind of move where it is offered (else the walk passes where it may).
const STEADY_1817: &[(&str, f64)] = &[
    ("place_token", 0.6),
    ("lay_tile", 0.7),
    ("payoff_loan", 0.45),
    ("convert", 0.3),
    ("merge", 0.12),
    ("buy_shares", 0.4),
    ("bid", 0.3),
    ("assign", 0.25),
    ("sell_shares", 0.03),
    ("short", 0.04),
    ("take_loan", 0.04),
];

/// The steady pick: the move's index in `moves` (never `bankrupt` while anything else is offered).
fn pick_steady(g: &crate::game::BaseGame, moves: &[super::legal::Move], rng: &mut StdRng) -> usize {
    let types: Vec<&str> = moves.iter().map(|m| m.action.action_type()).collect();
    let of = |t: &str| -> Vec<usize> { (0..moves.len()).filter(|&i| types[i] == t).collect() };
    let one = |v: &[usize], rng: &mut StdRng| v[rng.gen_range(0..v.len())];
    let real: Vec<usize> = (0..moves.len()).filter(|&i| types[i] != "bankrupt").collect();
    if real.is_empty() {
        return 0;
    }
    // routes are always run; the dividend mostly paid; a depot train bought when one is offered
    if let Some(&i) = of("run_routes").first() {
        return i;
    }
    let div = of("dividend");
    if !div.is_empty() {
        let r = rng.gen::<f64>();
        let want = if r < 0.7 { "payout" } else if r < 0.85 { "half" } else { "withhold" };
        return div
            .iter()
            .copied()
            .find(|&i| g.g1817_move_wire(&moves[i])["kind"] == want)
            .unwrap_or_else(|| one(&div, rng));
    }
    for t in ["choose", "discard_train", "remove_token"] {
        let v = of(t);
        if !v.is_empty() {
            return one(&v, rng);
        }
    }
    let depot: Vec<usize> = of("buy_train").into_iter().filter(|&i| moves[i].price.is_none()).collect();
    if !depot.is_empty() && rng.gen::<f64>() < 0.85 {
        return one(&depot, rng);
    }
    let others: Vec<usize> = of("buy_train").into_iter().filter(|&i| moves[i].price.is_some()).collect();
    if !others.is_empty() && rng.gen::<f64>() < 0.05 {
        return one(&others, rng);
    }
    // the acquisition round's winner merges into a buyer when one is offered
    if g.r17().kind == RoundKind::Acquisition {
        let v = of("merge");
        if !v.is_empty() {
            return one(&v, rng);
        }
    }
    for &(t, p) in STEADY_1817 {
        let v = of(t);
        if !v.is_empty() && rng.gen::<f64>() < p {
            return one(&v, rng);
        }
    }
    let pass = of("pass");
    if !pass.is_empty() {
        return pass[0];
    }
    let calm: Vec<usize> = real.iter().copied().filter(|&i| !matches!(types[i], "take_loan" | "sell_shares" | "short")).collect();
    if !calm.is_empty() {
        one(&calm, rng)
    } else {
        one(&real, rng)
    }
}

/// A price on the move's range: the low end most of the time, else a grid point near it, else anywhere.
fn pick_price_steady(m: &super::legal::Move, rng: &mut StdRng) -> super::legal::Move {
    match m.price {
        Some(r) => {
            let n = ((r.hi - r.lo).max(0) / r.step.max(1)) as i32;
            let x = rng.gen::<f64>();
            let k = if x < 0.6 { 0 } else if x < 0.9 { rng.gen_range(0..=n.min(4)) } else { rng.gen_range(0..=n) };
            m.with_price(r.lo + k * r.step.max(1))
        }
        None => m.clone(),
    }
}

fn hash_moves(h: &mut Fnv, g: &crate::game::BaseGame, moves: &[super::legal::Move]) {
    h.u64(moves.len() as u64);
    for (i, m) in moves.iter().enumerate() {
        h.u64(i as u64);
        h.str(&g.g1817_move_wire(m).to_string());
        match m.price {
            Some(r) => {
                h.i64(r.lo as i64);
                h.i64(r.hi as i64);
                h.i64(r.step as i64);
            }
            None => h.i64(i64::MIN),
        }
    }
}

/// What a legal-move walk saw: its digest, the moves applied, and where it ended.
#[derive(Debug, Clone)]
struct LegalWalk {
    digest: u64,
    moves: usize,
    positions_rules_only: usize,
    finished: bool,
    reason: String,
    round: String,
    phase: String,
    kinds: std::collections::BTreeMap<String, usize>,
}

/// One legal-move walk: both policies' lists hashed at every position, the walk's policy picking.
fn walk_1817_legal(players: u32, seed: u64, rules: &[&str], rules_policy: bool, max_moves: usize) -> LegalWalk {
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut h = Fnv::new();
    let mut moves = 0usize;
    let mut rules_only = 0usize;
    let mut kinds = std::collections::BTreeMap::new();
    while moves < max_moves && !g.finished {
        let restricted = g.g1817_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
        let all = g.g1817_legal_moves_with(CrossPlayerPolicy::RULES);
        hash_moves(&mut h, &g, &restricted);
        hash_moves(&mut h, &g, &all);
        if all.len() != restricted.len() {
            rules_only += 1;
        }
        let legal = if rules_policy { &all } else { &restricted };
        if legal.is_empty() {
            panic!("1817 {players}p seed {seed}: no move in {:?}", g.r17().kind);
        }
        let k = pick_steady(&g, legal, &mut rng);
        let m = pick_price_steady(&legal[k], &mut rng);
        h.u64(k as u64);
        h.str(&g.g1817_move_wire(&m).to_string());
        *kinds.entry(format!("{}:{}", g.r17().kind.ruby_name(), m.action.action_type())).or_insert(0) += 1;
        g.g1817_process_action(&m.action)
            .unwrap_or_else(|e| panic!("1817 {players}p seed {seed}: generated move refused: {}", e.message));
        moves += 1;
    }
    h.u64(g.action_log.len() as u64);
    for a in &g.action_log {
        h.str(&serde_json::to_string(a).expect("action JSON"));
    }
    h.str(&end_state(&g));
    h.u64(g.finished as u64);
    let result: std::collections::BTreeMap<u32, i32> = g.g1817_results().into_iter().collect();
    for (p, v) in result {
        h.u64(p as u64);
        h.i64(v as i64);
    }
    let s = g.g1817_snapshot_value().unwrap_or_default();
    LegalWalk {
        digest: h.0,
        moves,
        positions_rules_only: rules_only,
        finished: g.finished,
        reason: s["game_end_reason"].as_str().unwrap_or("").to_string(),
        round: g.r17().kind.ruby_name().to_string(),
        phase: g.phase.name.clone(),
        kinds,
    }
}

const MAX_MOVES_1817_LEGAL: usize = 2500;

/// 16 walks: 3-6 players x the four combinations, the policy alternating so that each player count and each
/// combination is walked under both.
fn cases_1817_legal() -> Vec<(u32, u64, usize, bool)> {
    (0..16u64)
        .map(|k| {
            let players = 3 + (k % 4) as u32;
            let combo = (k / 4) as usize;
            let rules = (k + k / 4) % 2 == 1;
            (players, 5817 + k, combo, rules)
        })
        .collect()
}

/// (players, seed, rule combination (RULES_1817_LEGAL), rules policy?, digest): pinned on branch port/g1817 at
/// eda31c6's engine (the port's last engine commit 752d9ed), the training session's check before review; re-pinned
/// (intended, 10 of 16 walks) on rules/raw-1846-1817 for Caleb's printed-rule decisions of 2026-12-01 (§11.48).
/// Combined digest 0xf54b15700063b56f before, 0x1e5cb72e1379b74f after.
#[rustfmt::skip]
const PINNED_1817_LEGAL: &[(u32, u64, usize, bool, u64)] = &[
    (3, 5817, 0, false, 0x7c0417bd6b35f14f), // 214 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 0 positions
    (4, 5818, 0, true, 0xffb459559432bc3a), // 220 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 0 positions
    (5, 5819, 0, false, 0xbd9a311b76bfa6d6), // 215 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 13 positions
    (6, 5820, 0, true, 0x96d366cfcfcaa633), // 1016 moves, finished (final_phase), ends in Acquisition (phase 8), rules-only moves at 44 positions
    (3, 5821, 1, true, 0x02f391abd9ec191b), // 668 moves, finished (final_phase), ends in Acquisition (phase 8), rules-only moves at 25 positions
    (4, 5822, 1, false, 0xdc1b1df3c4070be8), // 153 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 0 positions
    (5, 5823, 1, true, 0xa537f72be33c23ca), // 1580 moves, finished (final_phase), ends in Acquisition (phase 8), rules-only moves at 85 positions
    (6, 5824, 1, false, 0xf6d052989ebf1517), // 422 moves, finished (final_phase), ends in Acquisition (phase 8), rules-only moves at 7 positions
    (3, 5825, 2, false, 0x6821fffcadb061c9), // 526 moves, finished (final_phase), ends in Acquisition (phase 8), rules-only moves at 10 positions
    (4, 5826, 2, true, 0x25e1ac6dae6ce91c), // 617 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 20 positions
    (5, 5827, 2, false, 0x67d9bc56a783a8b6), // 255 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 0 positions
    (6, 5828, 2, true, 0x77193218f5a74641), // 306 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 6 positions
    (3, 5829, 3, true, 0x4b0718083f45f85e), // 302 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 5 positions
    (4, 5830, 3, false, 0xae0b160f248c3c6c), // 569 moves, finished (final_phase), ends in Acquisition (phase 8), rules-only moves at 5 positions
    (5, 5831, 3, true, 0x26b1a26f153dba97), // 373 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 0 positions
    (6, 5832, 3, false, 0x9561e0c0283c9df5), // 381 moves, finished (dnf), ends in Stock (phase 8), rules-only moves at 3 positions
];

/// The legal-move walks: 16 cases (3-6 players, the four combinations, both policies) through every round to the
/// game's end or 2,500 moves, both policies' lists in the generator's order at every position.
#[test]
fn training_neutrality_1817_legal_move_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    let mut finished = 0;
    let mut all = Fnv::new();
    let mut kinds: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for (players, seed, combo, rules) in cases_1817_legal() {
        let w = walk_1817_legal(players, seed, RULES_1817_LEGAL[combo], rules, MAX_MOVES_1817_LEGAL);
        total += w.moves;
        for (k, v) in &w.kinds {
            *kinds.entry(k.clone()).or_insert(0) += v;
        }
        finished += w.finished as usize;
        all.u64(w.digest);
        eprintln!(
            "    ({players}, {seed}, {combo}, {rules}, 0x{:016x}), // {} moves, {}, ends in {} (phase {}), rules-only moves at {} positions",
            w.digest,
            w.moves,
            if w.finished { format!("finished ({})", w.reason) } else { "cut".to_string() },
            w.round,
            w.phase,
            w.positions_rules_only
        );
        got.push((players, seed, combo, rules, w.digest));
    }
    eprintln!(
        "training neutrality 1817 (legal-move walks): {} walks, {total} moves, {finished} finished, digest 0x{:016x}",
        got.len(),
        all.0
    );
    eprintln!("    moves played (round:type): {kinds:?}");
    assert_eq!(got.len(), PINNED_1817_LEGAL.len(), "the pinned 1817 legal-move list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1817_LEGAL) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1817 legal-move list's order changed");
        assert_eq!(
            g.4, p.4,
            "1817's generator, its order or its rules changed: {}p seed {} rules {:?} policy rules {}",
            g.0, g.1, RULES_1817_LEGAL[g.2], g.3
        );
    }
}

/// The same legal-move walk twice gives the same digest (the generator's order depends on no hash-map order).
#[test]
fn training_neutrality_1817_legal_move_walk_is_deterministic() {
    let a = walk_1817_legal(5, 11, RULES_1817_LEGAL[1], true, 400);
    let b = walk_1817_legal(5, 11, RULES_1817_LEGAL[1], true, 400);
    assert_eq!((a.digest, a.moves), (b.digest, b.moves));
}
