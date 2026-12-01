//! The 1871 neutrality pin (the terms with the training session, docs/RUST_PORT_1817_1871_1846.md §13): fixed-seed
//! walks of the 1871 generator, hashed, pinned. Each walk plays the generator's moves from the setup through the
//! auction and the first stock round to the operating round's start (a later stage of the port: the engine parks
//! there), at 3 and 4 players, under the code's rules and under printed-rules options, and both cross-player
//! policies; it hashes every position's moves in the GENERATOR'S ORDER (each move's 18xx.games dict and price range),
//! the move chosen (a ranged move at a price drawn in its range), and fixed fields of the state where the walk ends.
//! A change to what the auction or the stock round offers, to the order the generator lists it in, or to what a move
//! does moves the digests. These first 16 walks stop at the operating round's start (parked) and are unchanged since
//! stage 2. The whole-game pins (mechanisms B) play every round to the game's end: 8 walks with the busy pick
//! (`training_neutrality_1871_full_walks`) and 4 with the `long` pick, two of them to the D's end
//! (`training_neutrality_1871_long_walks`; `scan_1871_long_seeds`, ignored, finds seeds for a re-pin). Each re-pin
//! is said so in its commit. Like `crate::neutrality`'s pins: nothing here depends on hash-map order.
//! Each walk prints its line to paste:
//!
//!   cargo test --release --no-default-features --features python neutrality_1871 -- --nocapture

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

/// The optional-rule sets of the walks: the code's readings, and the printed rules' that the auction and the
/// stock round read.
const RULES_1871: [&[&str]; 2] = [
    &[],
    &[
        "pdf_bid_multiple_of_5",
        "pdf_forced_buy_ties_from_auctioneer",
        "pdf_first_sr_ties_from_last_auctioneer",
        "pdf_unlimited_pool",
        "pdf_no_presidents_certificate_sale",
        "pdf_presidency_ties_in_turn_order",
    ],
];

const MAX_MOVES_1871: usize = 2000;

/// One walk: its digest, the moves applied, and the round it ended in.
fn walk_1871(players: u32, seed: u64, rules: &[&str], policy: CrossPlayerPolicy, busy: f64) -> (u64, usize, String) {
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut h = Fnv::new();
    let mut moves = 0usize;
    while moves < MAX_MOVES_1871 && !g.finished && matches!(g.r71().kind, RoundKind::Auction | RoundKind::Stock) {
        let legal = g.g1871_legal_moves_with(policy);
        if legal.is_empty() {
            break;
        }
        h.u64(legal.len() as u64);
        for m in &legal {
            h.str(&g.g1871_move_wire(m).to_string());
            match m.price {
                Some(r) => {
                    h.i64(r.lo as i64);
                    h.i64(r.hi as i64);
                    h.i64(r.step as i64);
                }
                None => h.i64(i64::MIN),
            }
        }
        let k = if busy < 0.0 {
            let w: Vec<f64> = legal.iter().map(long_weight).collect();
            let total: f64 = w.iter().sum();
            if total <= 0.0 {
                rng.gen_range(0..legal.len())
            } else {
                let mut x = rng.gen::<f64>() * total;
                let mut k = legal.len() - 1;
                for (i, wi) in w.iter().enumerate() {
                    if x < *wi {
                        k = i;
                        break;
                    }
                    x -= wi;
                }
                k
            }
        } else {
            let busy_idx: Vec<usize> = (0..legal.len()).filter(|&i| legal[i].action.action_type() != "pass").collect();
            if !busy_idx.is_empty() && rng.gen::<f64>() < busy {
                busy_idx[rng.gen_range(0..busy_idx.len())]
            } else {
                rng.gen_range(0..legal.len())
            }
        };
        let mut m = legal[k].clone();
        if let Some(r) = m.price {
            let n = (r.hi - r.lo) / r.step.max(1);
            m = m.with_price(r.lo + rng.gen_range(0..=n.min(8)) * r.step);
        }
        h.u64(k as u64);
        h.str(&g.g1871_move_wire(&m).to_string());
        g.g1871_apply_move(&m)
            .unwrap_or_else(|e| panic!("1871 {players}p seed {seed}: generated move refused: {}", e.message));
        moves += 1;
    }
    h.str(&end_state(&g));
    (h.0, moves, g.r71().kind.ruby_name().to_string())
}

/// The walk's end, as fixed fields of the snapshot (a field later stages add to the snapshot does not move the
/// digest): the round, the players (cash, passed), the order, the Union Bank, the bank, the companies (owner,
/// value, closed), each corporation's price, cash, floated, president and certificates.
fn end_state(g: &crate::game::BaseGame) -> String {
    let s = g.g1871_snapshot_value(false).unwrap_or_default();
    let corps: Vec<serde_json::Value> = s["corps"]
        .as_object()
        .map(|m| m.iter().map(|(k, c)| serde_json::json!([k, c["p"], c["cash"], c["fl"], c["owner"], c["shares"]])).collect())
        .unwrap_or_default();
    let companies: Vec<serde_json::Value> = s["companies"]
        .as_array()
        .map(|a| a.iter().map(|c| serde_json::json!([c["sym"], c["owner"], c["value"], c["closed"]])).collect())
        .unwrap_or_default();
    serde_json::json!([s["round"], s["players"], s["order"], s["ub"], s["bank"], companies, corps]).to_string()
}

/// 16 walks: 3 and 4 players x the two rule sets x both policies x two picks (busy 0.5 and 0.9).
fn cases_1871() -> Vec<(u32, u64, usize, bool, u32)> {
    let mut out = Vec::new();
    let mut k = 0u64;
    for players in 3..=4u32 {
        for combo in 0..2usize {
            for rules in [false, true] {
                for busy in [5u32, 9] {
                    out.push((players, 1871 + k, combo, rules, busy));
                    k += 1;
                }
            }
        }
    }
    out
}

/// (players, seed, rule set (RULES_1871), rules policy?, busy x 10, digest): pinned at the stock round's stage of
/// the 1871 port (branch port/g1871).
#[rustfmt::skip]
const PINNED_1871: &[(u32, u64, usize, bool, u32, u64)] = &[
    (3, 1871, 0, false, 5, 0xc67827083aa3f225), // 56 moves, ends in Operating
    (3, 1872, 0, false, 9, 0x4e1375f649e5b371), // 100 moves, ends in Operating
    (3, 1873, 0, true, 5, 0x539ccae66575eb30), // 69 moves, ends in Operating
    (3, 1874, 0, true, 9, 0x0326ca627a8d40a1), // 108 moves, ends in Operating
    (3, 1875, 1, false, 5, 0x751828e59f5ebebf), // 55 moves, ends in Operating
    (3, 1876, 1, false, 9, 0x55be656726221124), // 61 moves, ends in Operating
    (3, 1877, 1, true, 5, 0x65f6f7df2e1828c5), // 51 moves, ends in Operating
    (3, 1878, 1, true, 9, 0xc7895cc0a2958482), // 51 moves, ends in Operating
    (4, 1879, 0, false, 5, 0xce08d7c542e0fe3b), // 65 moves, ends in Operating
    (4, 1880, 0, false, 9, 0xe2259662583391c0), // 121 moves, ends in Operating
    (4, 1881, 0, true, 5, 0x60a03fdf539105c8), // 58 moves, ends in Operating
    (4, 1882, 0, true, 9, 0x2218062874617993), // 92 moves, ends in Operating
    (4, 1883, 1, false, 5, 0xaa57ea71d4ca6b8e), // 46 moves, ends in Operating
    (4, 1884, 1, false, 9, 0x524e6ed0d873211b), // 52 moves, ends in Operating
    (4, 1885, 1, true, 5, 0xf3e07eac03ea2d74), // 56 moves, ends in Operating
    (4, 1886, 1, true, 9, 0x2052db964a3e9f60), // 58 moves, ends in Operating
];

#[test]
fn training_neutrality_1871_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    for (players, seed, combo, rules, busy) in cases_1871() {
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (digest, n, round) = walk_1871(players, seed, RULES_1871[combo], policy, busy as f64 / 10.0);
        total += n;
        eprintln!("    ({players}, {seed}, {combo}, {rules}, {busy}, 0x{digest:016x}), // {n} moves, ends in {round}");
        got.push((players, seed, combo, rules, busy, digest));
    }
    eprintln!("training neutrality 1871: {} walks, {total} moves", got.len());
    assert_eq!(got.len(), PINNED_1871.len(), "the pinned 1871 list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1871) {
        assert_eq!((g.0, g.1, g.2, g.3, g.4), (p.0, p.1, p.2, p.3, p.4), "the pinned 1871 list's order changed");
        assert_eq!(
            g.5, p.5,
            "1871's generator or rules changed: {}p seed {} rules {:?} policy rules {} busy {}",
            g.0, g.1, RULES_1871[g.2], g.3, g.4
        );
    }
}

/// The walks are deterministic (the same digest twice), and both policies give the same moves before the
/// operating round (the same digest from the same seed).
#[test]
fn training_neutrality_1871_walk_is_deterministic() {
    for (players, seed, combo, _rules, busy) in cases_1871().into_iter().take(4) {
        let a = walk_1871(players, seed, RULES_1871[combo], CrossPlayerPolicy::RESTRICTED, busy as f64 / 10.0);
        let b = walk_1871(players, seed, RULES_1871[combo], CrossPlayerPolicy::RESTRICTED, busy as f64 / 10.0);
        let c = walk_1871(players, seed, RULES_1871[combo], CrossPlayerPolicy::RULES, busy as f64 / 10.0);
        assert_eq!(a, b);
        assert_eq!(a, c, "the policies differ before the operating round");
    }
}

// ---------------------------------------------------------------------------
// The full-game pin (mechanisms B): the same hashing over whole games
// ---------------------------------------------------------------------------

const MAX_MOVES_1871_FULL: usize = 3000;

/// The full walks' rule sets: the code's readings, and every printed-rules option (the operating round's too).
const RULES_1871_FULL: [&[&str]; 2] = [
    &[],
    &[
        "pdf_km_revenue",
        "pdf_bid_multiple_of_5",
        "pdf_forced_buy_ties_from_auctioneer",
        "pdf_first_sr_ties_from_last_auctioneer",
        "pdf_unlimited_pool",
        "pdf_no_presidents_certificate_sale",
        "pdf_presidency_ties_in_turn_order",
        "pdf_vr_owner_only",
        "pdf_ub_emr_order",
    ],
];

/// One whole-game walk (every round, the operating round not parked) to the game's end or
/// MAX_MOVES_1871_FULL: its digest, the moves applied, and how it ended.
/// The `long` pick's weight of a move (`busy` < 0): trains and payouts favoured, sales rare, never a
/// voluntary bankruptcy (scripts/g1871_fuzz.py's `--pick long`), so that walks reach the D's end.
fn long_weight(m: &super::legal::Move) -> f64 {
    use crate::actions::{Action, DividendKind};
    match &m.action {
        Action::Dividend { kind, .. } => {
            if *kind == DividendKind::Payout {
                3.0
            } else {
                0.2
            }
        }
        Action::BuyTrain { .. } => 3.0,
        Action::SellShares { .. } => 0.05,
        Action::Bankrupt { .. } => 0.0,
        Action::Par { .. } => 0.3,
        Action::Split { .. } => 0.5,
        Action::Pass { .. } => 0.4,
        _ => 1.0,
    }
}

fn walk_1871_full(players: u32, seed: u64, rules: &[&str], policy: CrossPlayerPolicy, busy: f64) -> (u64, usize, String) {
    let mut g = super::fuzz::new_game_full(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut h = Fnv::new();
    let mut moves = 0usize;
    while moves < MAX_MOVES_1871_FULL && !g.finished {
        let legal = g.g1871_legal_moves_with(policy);
        if legal.is_empty() {
            break;
        }
        h.u64(legal.len() as u64);
        for m in &legal {
            h.str(&g.g1871_move_wire(m).to_string());
            match m.price {
                Some(r) => {
                    h.i64(r.lo as i64);
                    h.i64(r.hi as i64);
                    h.i64(r.step as i64);
                }
                None => h.i64(i64::MIN),
            }
        }
        let busy_idx: Vec<usize> = (0..legal.len()).filter(|&i| legal[i].action.action_type() != "pass").collect();
        let k = if !busy_idx.is_empty() && rng.gen::<f64>() < busy {
            busy_idx[rng.gen_range(0..busy_idx.len())]
        } else {
            rng.gen_range(0..legal.len())
        };
        let mut m = legal[k].clone();
        if let Some(r) = m.price {
            let n = (r.hi - r.lo) / r.step.max(1);
            m = m.with_price(r.lo + rng.gen_range(0..=n.min(8)) * r.step);
        }
        h.u64(k as u64);
        h.str(&g.g1871_move_wire(&m).to_string());
        g.g1871_apply_move(&m)
            .unwrap_or_else(|e| panic!("1871 {players}p seed {seed}: generated move refused: {}", e.message));
        moves += 1;
    }
    h.str(&end_state(&g));
    let end = if g.finished {
        format!("finished ({})", g.g71().game_end_reason.clone().unwrap_or_default())
    } else {
        format!("cut in {}", g.r71().kind.ruby_name())
    };
    (h.0, moves, end)
}

/// 8 whole-game walks: 3 and 4 players x the two rule sets x both policies (busy 0.8).
fn cases_1871_full() -> Vec<(u32, u64, usize, bool)> {
    let mut out = Vec::new();
    let mut k = 0u64;
    for players in 3..=4u32 {
        for combo in 0..2usize {
            for rules in [false, true] {
                out.push((players, 2871 + k, combo, rules));
                k += 1;
            }
        }
    }
    out
}

/// 4 whole-game walks with the `long` pick (seeds whose games last to the D's end).
const CASES_1871_LONG: [(u32, u64, usize, bool); 4] = [(3, 3874, 1, false), (3, 3930, 1, true), (4, 3873, 0, true), (4, 3879, 1, true)];

/// (players, seed, rule set (RULES_1871_FULL), rules policy?, digest): pinned at mechanisms B (the operating round).
const PINNED_1871_FULL: &[(u32, u64, usize, bool, u64)] = &[
    (3, 2871, 0, false, 0x55548d3ed7a0150f), // 247 moves, finished (bankrupt)
    (3, 2872, 0, true, 0x54923eb86deddc47),  // 563 moves, finished (bankrupt)
    (3, 2873, 1, false, 0x0765b9a7143eb8b2), // 183 moves, finished (bankrupt)
    (3, 2874, 1, true, 0x52e210613328cfd4),  // 281 moves, finished (bankrupt)
    (4, 2875, 0, false, 0x2f1a858dd5cd2bd8), // 344 moves, finished (bankrupt)
    (4, 2876, 0, true, 0xfd47b10d009fcaa1),  // 377 moves, finished (bankrupt)
    (4, 2877, 1, false, 0x5a12013e31114c76), // 531 moves, finished (bankrupt)
    (4, 2878, 1, true, 0xfec5651797684972),  // 639 moves, finished (bankrupt)
];
/// The same for CASES_1871_LONG.
const PINNED_1871_LONG: &[(u32, u64, usize, bool, u64)] = &[
    (3, 3874, 1, false, 0xcf8e3624ae9b8016), // 865 moves, finished (final_phase)
    (3, 3930, 1, true, 0xe239d3d448f79afa),  // 1347 moves, finished (final_phase)
    (4, 3873, 0, true, 0x39df962b3412b740),  // 655 moves, finished (bankrupt)
    (4, 3879, 1, true, 0x8434586fb7331ba0),  // 854 moves, finished (bankrupt)
];

#[test]
fn training_neutrality_1871_full_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    for (players, seed, combo, rules) in cases_1871_full() {
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (digest, n, end) = walk_1871_full(players, seed, RULES_1871_FULL[combo], policy, 0.8);
        total += n;
        eprintln!("    ({players}, {seed}, {combo}, {rules}, 0x{digest:016x}), // {n} moves, {end}");
        got.push((players, seed, combo, rules, digest));
    }
    eprintln!("training neutrality 1871 (whole games): {} walks, {total} moves", got.len());
    assert_eq!(got.len(), PINNED_1871_FULL.len(), "the pinned 1871 full list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1871_FULL) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1871 full list's order changed");
        assert_eq!(g.4, p.4, "1871's generator or rules changed: {}p seed {} rules {:?} policy rules {}", g.0, g.1, RULES_1871_FULL[g.2], g.3);
    }
}

#[test]
fn training_neutrality_1871_long_walks() {
    let mut got = Vec::new();
    let mut ends = Vec::new();
    for (players, seed, combo, rules) in CASES_1871_LONG {
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (digest, n, end) = walk_1871_full(players, seed, RULES_1871_FULL[combo], policy, -1.0);
        eprintln!("    ({players}, {seed}, {combo}, {rules}, 0x{digest:016x}), // {n} moves, {end}");
        got.push((players, seed, combo, rules, digest));
        ends.push(end);
    }
    assert!(ends.iter().any(|e| e.contains("final_phase")), "no long walk reaches the D's end: {ends:?}");
    assert_eq!(got.len(), PINNED_1871_LONG.len(), "the pinned 1871 long list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1871_LONG) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1871 long list's order changed");
        assert_eq!(g.4, p.4, "1871's generator or rules changed: {}p seed {} rules {:?} policy rules {}", g.0, g.1, RULES_1871_FULL[g.2], g.3);
    }
}

/// Finds seeds for CASES_1871_LONG (a re-pin's helper): the long pick's end for seeds 3871..3911 (or
/// `G1871_SCAN_FROM` .. `G1871_SCAN_TO`) at each case's shape.
#[test]
#[ignore]
fn scan_1871_long_seeds() {
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    for seed in env("G1871_SCAN_FROM", 3871)..env("G1871_SCAN_TO", 3911) {
        let (players, combo, rules) = (3 + (seed % 2) as u32, ((seed / 2) % 2) as usize, seed % 3 == 0);
        let policy = if rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (_, n, end) = walk_1871_full(players, seed, RULES_1871_FULL[combo], policy, -1.0);
        eprintln!("    ({players}, {seed}, {combo}, {rules}) // {n} moves, {end}");
    }
}
