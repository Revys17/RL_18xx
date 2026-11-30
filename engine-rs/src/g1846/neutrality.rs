//! The 1846 neutrality pin (docs/RUST_PORT_1817_1871_1846.md §4.3 step 14, the terms with the training
//! session, §12.1): fixed-seed walks of the 1846 generator, hashed, pinned. Each walk plays the generator's moves
//! from the setup through the draft and the first stock round, at 3-5 players, under each optional-rule set (none,
//! `first_ed`, `second_ed_co`) and both cross-player policies, and hashes every position's moves (sorted
//! 18xx.games dicts and price ranges), the move chosen, and fixed fields of the state where the walk ends.
//!
//! The first pin's walks stop at the first operating round, so the operating round's stage left their digests
//! unchanged; a change to what the draft or the first stock round offers or does moves them. The second pin
//! (`training_neutrality_1846_full_walks`, the operating round's stage) walks the same cases (seeds + 1000)
//! through every round to the game's end: any change to the rules or the generator of any round moves it. Like `crate::neutrality`'s pins:
//! nothing here depends on hash-map order, and a digest is re-pinned only for an intended change, said so in its
//! commit. Each walk prints its line to paste:
//!
//!   cargo test --release --no-default-features --features python neutrality_1846 -- --nocapture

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

/// The optional-rule sets of the walks.
const RULES_1846: [&[&str]; 3] = [&[], &["first_ed"], &["second_ed_co"]];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pick {
    Uniform,
    Busy,
}

/// One walk: its digest, the moves applied, and the round it ended in.
fn walk_1846(players: u32, seed: u64, rules: &[&str], policy: CrossPlayerPolicy, pick: Pick) -> (u64, usize, String) {
    walk_1846_to(players, seed, rules, policy, pick, false, MAX_MOVES_1846)
}

/// A walk to the first operating round, or (`full`) through every round to the game's end or `max` moves.
fn walk_1846_to(
    players: u32,
    seed: u64,
    rules: &[&str],
    policy: CrossPlayerPolicy,
    pick: Pick,
    full: bool,
    max: usize,
) -> (u64, usize, String) {
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut h = Fnv::new();
    let mut moves = 0usize;
    while moves < max && !g.finished && (full || matches!(g.r46().kind, RoundKind::Draft | RoundKind::Stock)) {
        let legal = g.g1846_legal_moves_with(policy);
        let mut rows: Vec<(String, Option<(i32, i32, i32)>, usize)> = legal
            .iter()
            .enumerate()
            .map(|(i, m)| (g.g1846_move_wire(m).to_string(), m.price.map(|r| (r.lo, r.hi, r.step)), i))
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
        let m = legal[rows[k].2].clone();
        h.u64(k as u64);
        h.str(&g.g1846_move_wire(&m).to_string());
        g.g1846_apply_move(&m)
            .unwrap_or_else(|e| panic!("1846 {players}p seed {seed}: generated move refused: {}", e.message));
        moves += 1;
    }
    h.str(&end_state(&g));
    (h.0, moves, g.r46().kind.ruby_name().to_string())
}

/// The walk's end, as fixed fields of the snapshot (so a field later stages add to the snapshot does not move
/// the digest): the round, step and entity, the players (cash, passed), the order, the bank, the cert limit, the
/// companies (owner, price), each corporation's price, cash, certificates and tokens, the minors.
fn end_state(g: &crate::game::BaseGame) -> String {
    let s = g.g1846_snapshot_value().unwrap_or_default();
    let corps: Vec<serde_json::Value> = s["corps"]
        .as_object()
        .map(|m| m.iter().map(|(k, c)| serde_json::json!([k, c["p"], c["cash"], c["fl"], c["shares"], c["tokens"]])).collect())
        .unwrap_or_default();
    let companies: Vec<serde_json::Value> = s["companies"]
        .as_array()
        .map(|a| a.iter().map(|c| serde_json::json!([c["sym"], c["owner"], c["min_bid"], c["closed"]])).collect())
        .unwrap_or_default();
    let minors: Vec<serde_json::Value> = s["minors"]
        .as_object()
        .map(|m| m.iter().map(|(k, c)| serde_json::json!([k, c["owner"], c["cash"], c["fl"]])).collect())
        .unwrap_or_default();
    serde_json::json!([
        s["round"], s["step"], s["ent"], s["players"], s["order"], s["bank"], s["cert_limit"], companies, corps, minors
    ])
    .to_string()
}

const MAX_MOVES_1846: usize = 2000;

/// 18 walks: 3-5 players x the three rule sets x both policies (the pick alternating).
fn cases_1846() -> Vec<(u32, u64, usize, bool, Pick)> {
    let mut out = Vec::new();
    let mut k = 0u64;
    for players in 3..=5u32 {
        for combo in 0..3usize {
            for rules in [false, true] {
                let pick = if k % 2 == 0 { Pick::Busy } else { Pick::Uniform };
                out.push((players, 1846 + k, combo, rules, pick));
                k += 1;
            }
        }
    }
    out
}

/// (players, seed, rule set (RULES_1846), rules policy?, pick, digest): pinned at the stock round's stage of the
/// 1846 port (branch port/g1846).
#[rustfmt::skip]
const PINNED_1846: &[(u32, u64, usize, bool, Pick, u64)] = {
    use Pick::*;
    &[
        (3, 1846, 0, false, Busy, 0x1f75e2c0f8428d93), // 33 moves, ends in Operating
        (3, 1847, 0, true, Uniform, 0x3be4bc77faca5f6d), // 15 moves, ends in Operating
        (3, 1848, 1, false, Busy, 0x63a311e04959b2dc), // 22 moves, ends in Operating
        (3, 1849, 1, true, Uniform, 0xc0cd80958236c8d2), // 14 moves, ends in Operating
        (3, 1850, 2, false, Busy, 0xaee3727876f9c042), // 18 moves, ends in Operating
        (3, 1851, 2, true, Uniform, 0xafed313ca2f18c43), // 16 moves, ends in Operating
        (4, 1852, 0, false, Busy, 0x9e9d1092077c39aa), // 47 moves, ends in Operating
        (4, 1853, 0, true, Uniform, 0x283ca0f753b48ef1), // 20 moves, ends in Operating
        (4, 1854, 1, false, Busy, 0x675533612640ac70), // 24 moves, ends in Operating
        (4, 1855, 1, true, Uniform, 0x133dd72f1725a782), // 19 moves, ends in Operating
        (4, 1856, 2, false, Busy, 0xf277ff74fe57d69e), // 23 moves, ends in Operating
        (4, 1857, 2, true, Uniform, 0x0a8fafb00f8e5c80), // 18 moves, ends in Operating
        (5, 1858, 0, false, Busy, 0x000d984ed448de98), // 30 moves, ends in Operating
        (5, 1859, 0, true, Uniform, 0x6d68ae022445b77a), // 31 moves, ends in Operating
        (5, 1860, 1, false, Busy, 0x447e5c69bc7d2987), // 40 moves, ends in Operating
        (5, 1861, 1, true, Uniform, 0x862c8f0815fdb9ce), // 25 moves, ends in Operating
        (5, 1862, 2, false, Busy, 0x8de8f596a7f68ba3), // 32 moves, ends in Operating
        (5, 1863, 2, true, Uniform, 0xee2295dc68fd510a), // 23 moves, ends in Operating
    ]
};

#[test]
fn training_neutrality_1846_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    for (players, seed, combo, rules, pick) in cases_1846() {
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (digest, n, round) = walk_1846(players, seed, RULES_1846[combo], policy, pick);
        total += n;
        eprintln!("        ({players}, {seed}, {combo}, {rules}, {pick:?}, 0x{digest:016x}), // {n} moves, ends in {round}");
        got.push((players, seed, combo, rules, pick, digest));
    }
    eprintln!("training neutrality 1846: {} walks, {total} moves", got.len());
    assert_eq!(got.len(), PINNED_1846.len(), "the pinned 1846 list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1846) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1846 list's order changed");
        assert_eq!(
            g.5, p.5,
            "1846's generator or rules changed: {}p seed {} rules {:?} policy rules {} {:?}",
            g.0, g.1, RULES_1846[g.2], g.3, g.4
        );
    }
}

const MAX_MOVES_1846_FULL: usize = 3000;

/// The full-game walks: the same 18 cases (seeds + 1000) through every round to the game's end (or 3,000 moves):
/// every position's sorted move dicts and price ranges, the move chosen (a ranged move at its low end) and the end
/// state. Pinned at the operating round's stage of the 1846 port (branch port/g1846); re-pinned (intended) when the
/// presidents' BuyTrain sales were cut to the printed rules' emergency sales, and when a company pair's blocking
/// SpecialTrack began to offer the corporation's other companies' moves (fix round 1, port log §12.38); and when the
/// generator began to hold back a sale into a recorded Ruby dead end (fix round 2, §12.41: four walks), and a sale of
/// a receivership corporation's shares, which Ruby's menu lacks (§12.41: twelve walks), and when a close-cell close
/// that ends the game at once in Ruby (all closed) stopped counting as a dead end (§12.41: one walk).
#[rustfmt::skip]
const PINNED_1846_FULL: &[(u32, u64, usize, bool, Pick, u64)] = {
    use Pick::*;
    &[
        (3, 2846, 0, false, Busy, 0xb00c070f4a2dcb54), // 197 moves, ends in Operating
        (3, 2847, 0, true, Uniform, 0xf6cb54adb0196daa), // 154 moves, ends in Stock
        (3, 2848, 1, false, Busy, 0x9b3176185d779e9d), // 333 moves, ends in Stock
        (3, 2849, 1, true, Uniform, 0x64e85274e62e46fa), // 222 moves, ends in Operating
        (3, 2850, 2, false, Busy, 0xf1766c8abcf11fb0), // 223 moves, ends in Operating
        (3, 2851, 2, true, Uniform, 0x91c8d723ccfb74d5), // 316 moves, ends in Stock
        (4, 2852, 0, false, Busy, 0xee669e69b646efc7), // 511 moves, ends in Operating
        (4, 2853, 0, true, Uniform, 0x68239025a8c69d73), // 411 moves, ends in Operating
        (4, 2854, 1, false, Busy, 0xe1f69a0f1940cbd9), // 576 moves, ends in Operating
        (4, 2855, 1, true, Uniform, 0xe15dd35c555fcdfd), // 851 moves, ends in Operating
        (4, 2856, 2, false, Busy, 0x24a808cdc704a3be), // 355 moves, ends in Operating
        (4, 2857, 2, true, Uniform, 0xbfda256c93e70139), // 516 moves, ends in Operating
        (5, 2858, 0, false, Busy, 0x4473cc4a638dde78), // 426 moves, ends in Operating
        (5, 2859, 0, true, Uniform, 0x734ddd7339f2f9a8), // 482 moves, ends in Operating
        (5, 2860, 1, false, Busy, 0x3ebca54a01b8e373), // 705 moves, ends in Stock
        (5, 2861, 1, true, Uniform, 0xfb126248bd36032c), // 639 moves, ends in Stock
        (5, 2862, 2, false, Busy, 0xf3eab43fe3bfb1bf), // 583 moves, ends in Operating
        (5, 2863, 2, true, Uniform, 0x64c0c4d5c1515ffe), // 425 moves, ends in Stock
    ]
};

#[test]
fn training_neutrality_1846_full_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    for (players, seed, combo, rules, pick) in cases_1846() {
        let seed = seed + 1000;
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (digest, n, round) = walk_1846_to(players, seed, RULES_1846[combo], policy, pick, true, MAX_MOVES_1846_FULL);
        total += n;
        eprintln!("        ({players}, {seed}, {combo}, {rules}, {pick:?}, 0x{digest:016x}), // {n} moves, ends in {round}");
        got.push((players, seed, combo, rules, pick, digest));
    }
    eprintln!("training neutrality 1846 (full games): {} walks, {total} moves", got.len());
    assert_eq!(got.len(), PINNED_1846_FULL.len(), "the pinned 1846 full list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1846_FULL) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1846 full list's order changed");
        assert_eq!(
            g.5, p.5,
            "1846's generator or rules changed: {}p seed {} rules {:?} policy rules {} {:?} (full game)",
            g.0, g.1, RULES_1846[g.2], g.3, g.4
        );
    }
}

/// The walks are deterministic (the same digest twice).
#[test]
fn training_neutrality_1846_walk_is_deterministic() {
    for (players, seed, combo, rules, pick) in cases_1846().into_iter().take(3) {
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let a = walk_1846(players, seed, RULES_1846[combo], policy, pick);
        let b = walk_1846(players, seed, RULES_1846[combo], policy, pick);
        assert_eq!(a, b);
    }
}
