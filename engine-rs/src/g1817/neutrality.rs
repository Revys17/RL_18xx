//! The 1817 neutrality pin (docs/RUST_PORT_1817_1871_1846.md §4.3 step 14, the terms with the training
//! session): fixed-seed walks of the 1817 generator, hashed, pinned. Each walk plays the generator's moves
//! from the setup through the private auction and the first stock round, at 3-6 players, under four
//! optional-rule combinations and both cross-player policies, and hashes every position's moves (sorted 18xx.games
//! dicts and price ranges), the move and price chosen, and the state where the walk ends (`g1817_snapshot`).
//!
//! The first pin's walks stop at the first operating round, so the later stages leave its digests unchanged;
//! a change to what the auction or the first stock round offers or does moves them. The full-game pin
//! (`training_neutrality_1817_full_walks`, added with the operating, merger and acquisition rounds) walks the same
//! cases (seeds + 1000) through every round to the game's end: any rules or generator change moves it. Like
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
/// to the game's end or 1,500 moves.
#[rustfmt::skip]
const PINNED_1817_FULL: &[(u32, u64, usize, bool, Pick, u64)] = {
    use Pick::*;
    &[
        (3, 2817, 0, false, Busy, 0xf112e71e08e44026), // 79 moves, ends in Operating
        (4, 2818, 0, true, Uniform, 0xabc4d71288853078), // 94 moves, ends in Stock
        (5, 2819, 0, false, Busy, 0x81bab030d4f99e1b), // 131 moves, ends in Stock
        (6, 2820, 0, true, Uniform, 0x3cb03ec818137a6b), // 198 moves, ends in Stock
        (3, 2821, 1, true, Busy, 0xf99b908a51e0e353), // 72 moves, ends in Operating
        (4, 2822, 1, false, Uniform, 0x9dfbbc7a4cbf4bde), // 171 moves, ends in Operating
        (5, 2823, 1, true, Busy, 0x4199a4b90409a65e), // 101 moves, ends in Stock
        (6, 2824, 1, false, Uniform, 0xbf2032d3753beda7), // 244 moves, ends in Acquisition
        (3, 2825, 2, false, Busy, 0x44b9ab59e0a8413f), // 61 moves, ends in Stock
        (4, 2826, 2, true, Uniform, 0xff5397e5418ce4de), // 348 moves, ends in Acquisition
        (5, 2827, 2, false, Busy, 0xc781a713c42161f0), // 79 moves, ends in Stock
        (6, 2828, 2, true, Uniform, 0x39874b737babb781), // 140 moves, ends in Stock
        (3, 2829, 3, true, Busy, 0xce8d37e671b33767), // 98 moves, ends in Acquisition
        (4, 2830, 3, false, Uniform, 0xd4d0ac58c905f7ed), // 218 moves, ends in Acquisition
        (5, 2831, 3, true, Busy, 0xaf6e313819d6d182), // 88 moves, ends in Stock
        (6, 2832, 3, false, Uniform, 0x3266050b4d265391), // 182 moves, ends in Stock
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
