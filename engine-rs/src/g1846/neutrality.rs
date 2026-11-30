//! The 1846 neutrality pin (docs/RUST_PORT_1817_1871_1846.md §4.3 step 14, the terms with the training
//! session, §12.1): fixed-seed walks of the 1846 generator, hashed, pinned. Each walk plays the generator's moves
//! from the setup through the draft and the first stock round, at 3-5 players, under each optional-rule set (none,
//! `first_ed`, `second_ed_co`) and both cross-player policies, and hashes every position's moves (sorted
//! 18xx.games dicts and price ranges), the move chosen, and fixed fields of the state where the walk ends.
//!
//! The first pin's walks stop at the first operating round, so the operating round's stage left their digests
//! unchanged; a change to what the draft or the first stock round offers or does moves them. The second pin
//! (`training_neutrality_1846_full_walks`, the operating round's stage) walks the same cases (seeds + 1000)
//! through every round to the game's end: any change to the rules or the generator of any round moves it. The
//! third (`training_neutrality_1846_legal_move_walks`, the training session's check as for 1822 and 1817, at the end
//! of the file, added when the port was finished for review) hashes every position's moves in the GENERATOR'S ORDER
//! under BOTH policies, with a pick that keeps corporations alive so that every walk reaches the bank's break: a
//! change to the generator's order moves it too. Like `crate::neutrality`'s pins:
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

// ---------------------------------------------------------------------------------------------------------------
// The legal-move walks (the training session's check, as for 1822 and 1817): at every position the RESTRICTED list
// and the `rules` list, each in the GENERATOR'S ORDER (each move's index, its 18xx.games dict and its price range),
// then the index and the move chosen from the walk's policy. Unlike the two pins above (sorted move dicts, random
// play), the pick keeps corporations alive (routes run, dividends mostly paid, depot trains bought, few sales), so the
// walks reach the late game: the later phases, the receiverships, the bank's break. A change to what any round
// offers, to the order the generator lists it in, or to what a move does moves the digests.
//
//   cargo test --release --no-default-features --features python neutrality_1846_legal -- --nocapture

/// The steady pick's chance of each kind of move where it is offered (else the walk passes where it may). An
/// operating round's `buy_shares` / `sell_shares` is a corporation's redemption / issue (`or_` keys).
const STEADY_1846: &[(&str, f64)] = &[
    ("bid", 0.9),
    ("place_token", 0.6),
    ("lay_tile", 0.7),
    ("par", 0.35),
    ("buy_shares", 0.4),
    ("buy_company", 0.3),
    ("assign", 0.25),
    ("or_sell_shares", 0.05),
    ("or_buy_shares", 0.05),
    ("sell_shares", 0.03),
];

/// The steady pick's kind of a move: its action type, an operating round's share move prefixed `or_`.
fn steady_kind(g: &crate::game::BaseGame, m: &super::legal::Move) -> String {
    let t = m.action.action_type();
    if g.r46().kind == RoundKind::Operating && matches!(t, "buy_shares" | "sell_shares") {
        format!("or_{t}")
    } else {
        t.to_string()
    }
}

/// The steady pick: the move's index in `moves` (never `bankrupt` while anything else is offered).
fn pick_steady(g: &crate::game::BaseGame, moves: &[super::legal::Move], rng: &mut StdRng) -> usize {
    let kinds: Vec<String> = moves.iter().map(|m| steady_kind(g, m)).collect();
    let of = |t: &str| -> Vec<usize> { (0..moves.len()).filter(|&i| kinds[i] == t).collect() };
    let one = |v: &[usize], rng: &mut StdRng| v[rng.gen_range(0..v.len())];
    let real: Vec<usize> = (0..moves.len()).filter(|&i| kinds[i] != "bankrupt").collect();
    if real.is_empty() {
        return 0;
    }
    // routes are always run; the dividend mostly paid; a forced discard taken; a depot train mostly bought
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
            .find(|&i| g.g1846_move_wire(&moves[i])["kind"] == want)
            .unwrap_or_else(|| one(&div, rng));
    }
    let discard = of("discard_train");
    if !discard.is_empty() {
        return one(&discard, rng);
    }
    let depot: Vec<usize> = of("buy_train").into_iter().filter(|&i| moves[i].price.is_none()).collect();
    if !depot.is_empty() && rng.gen::<f64>() < 0.85 {
        return one(&depot, rng);
    }
    let others: Vec<usize> = of("buy_train").into_iter().filter(|&i| moves[i].price.is_some()).collect();
    if !others.is_empty() && rng.gen::<f64>() < 0.05 {
        return one(&others, rng);
    }
    for &(t, p) in STEADY_1846 {
        let v = of(t);
        if !v.is_empty() && rng.gen::<f64>() < p {
            return one(&v, rng);
        }
    }
    let pass = of("pass");
    if !pass.is_empty() {
        return pass[0];
    }
    let calm: Vec<usize> =
        real.iter().copied().filter(|&i| !matches!(kinds[i].as_str(), "sell_shares" | "or_sell_shares")).collect();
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
            let n = (r.hi - r.lo).max(0) / r.step.max(1);
            let x = rng.gen::<f64>();
            let k = if x < 0.6 { 0 } else if x < 0.9 { rng.gen_range(0..=n.min(4)) } else { rng.gen_range(0..=n) };
            m.with_price(r.lo + k * r.step.max(1))
        }
        None => m.clone(),
    }
}

/// A list in the generator's order: its length, then each move's index, dict and range.
fn hash_moves(h: &mut Fnv, g: &crate::game::BaseGame, moves: &[super::legal::Move]) {
    h.u64(moves.len() as u64);
    for (i, m) in moves.iter().enumerate() {
        h.u64(i as u64);
        h.str(&g.g1846_move_wire(m).to_string());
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
    /// Positions where a receivership corporation acts, and the Ruby dead ends the walk recorded (neither hashed).
    receivership: usize,
    dead_ends: u32,
}

/// One legal-move walk: both policies' lists hashed at every position, the walk's policy picking.
fn walk_1846_legal(players: u32, seed: u64, rules: &[&str], rules_policy: bool, max_moves: usize) -> LegalWalk {
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut h = Fnv::new();
    let mut moves = 0usize;
    let mut rules_only = 0usize;
    let mut kinds = std::collections::BTreeMap::new();
    let mut receivership = 0usize;
    while moves < max_moves && !g.finished {
        let restricted = g.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
        let all = g.g1846_legal_moves_with(CrossPlayerPolicy::RULES);
        hash_moves(&mut h, &g, &restricted);
        hash_moves(&mut h, &g, &all);
        if all.len() != restricted.len() {
            rules_only += 1;
        }
        let legal = if rules_policy { &all } else { &restricted };
        if legal.is_empty() {
            panic!("1846 {players}p seed {seed}: no move in {:?}", g.r46().kind);
        }
        let k = pick_steady(&g, legal, &mut rng);
        let m = pick_price_steady(&legal[k], &mut rng);
        if g.g1846_receivership(m.action.entity_id()) {
            receivership += 1;
        }
        h.u64(k as u64);
        h.str(&g.g1846_move_wire(&m).to_string());
        *kinds.entry(format!("{}:{}", g.r46().kind.ruby_name(), m.action.action_type())).or_insert(0) += 1;
        g.g1846_apply_move(&m)
            .unwrap_or_else(|e| panic!("1846 {players}p seed {seed}: generated move refused: {}", e.message));
        moves += 1;
    }
    h.str(&end_state(&g));
    h.u64(g.finished as u64);
    let result: std::collections::BTreeMap<u32, i32> = g.g1846_results().into_iter().collect();
    for (p, v) in result {
        h.u64(p as u64);
        h.i64(v as i64);
    }
    let s = g.g1846_snapshot_value().unwrap_or_default();
    LegalWalk {
        digest: h.0,
        moves,
        positions_rules_only: rules_only,
        finished: g.finished,
        reason: s["game_end_reason"].as_str().unwrap_or("").to_string(),
        round: g.r46().kind.ruby_name().to_string(),
        phase: g.phase.name.clone(),
        kinds,
        receivership,
        dead_ends: g.g46().ruby_dead_ends,
    }
}

const MAX_MOVES_1846_LEGAL: usize = 3000;

/// 18 walks: 3-5 players x the three rule sets x both policies (each player count and each rule set walked under
/// both).
fn cases_1846_legal() -> Vec<(u32, u64, usize, bool)> {
    (0..18u64)
        .map(|k| {
            let players = 3 + (k % 3) as u32;
            let combo = (k / 6) as usize;
            let rules = k % 6 >= 3;
            (players, 5846 + k, combo, rules)
        })
        .collect()
}

/// (players, seed, rule set (RULES_1846), rules policy?, digest): pinned on branch port/g1846 when the port was
/// finished for review (the engine of the port's last engine commit, 23343f6).
#[rustfmt::skip]
const PINNED_1846_LEGAL: &[(u32, u64, usize, bool, u64)] = &[
    (3, 5846, 0, false, 0x6daa35c86324b39f), // 417 moves, finished (bank), ends in Operating (phase II), rules-only moves at 103 positions
    (4, 5847, 0, false, 0xf5994ce7766b0118), // 695 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 246 positions
    (5, 5848, 0, false, 0xc1f919d42d3212c7), // 613 moves, finished (bank), ends in Operating (phase III), rules-only moves at 268 positions
    (3, 5849, 0, true, 0x007f356eae07215d), // 391 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 63 positions
    (4, 5850, 0, true, 0x1718c9eae448a70a), // 579 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 120 positions
    (5, 5851, 0, true, 0x3abac67539944e64), // 697 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 145 positions
    (3, 5852, 1, false, 0x1f825831e97068f6), // 265 moves, finished (bank), ends in Operating (phase II), rules-only moves at 76 positions
    (4, 5853, 1, false, 0x5d252d01e0002aa0), // 442 moves, finished (bank), ends in Operating (phase III), rules-only moves at 209 positions
    (5, 5854, 1, false, 0x41bb931f3cfd7ac9), // 753 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 209 positions
    (3, 5855, 1, true, 0x3ac00850069b249b), // 555 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 124 positions
    (4, 5856, 1, true, 0x1c11b4f9e2e8158e), // 660 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 142 positions
    (5, 5857, 1, true, 0xf3fa2eed25e779a8), // 756 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 184 positions
    (3, 5858, 2, false, 0xfd771cdc49d4a414), // 575 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 129 positions
    (4, 5859, 2, false, 0x04b23210b81ecf82), // 452 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 116 positions
    (5, 5860, 2, false, 0xe17723871df99e41), // 704 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 194 positions
    (3, 5861, 2, true, 0xd20be61611c8b6b9), // 468 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 89 positions
    (4, 5862, 2, true, 0x60c7b604d239c3e7), // 571 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 142 positions
    (5, 5863, 2, true, 0xcc261b87d98133f0), // 787 moves, finished (bank), ends in Operating (phase IV), rules-only moves at 179 positions
];

/// The legal-move walks: 18 cases (3-5 players, the three rule sets, both policies) through every round to the
/// game's end or 3,000 moves, both policies' lists in the generator's order at every position.
#[test]
fn training_neutrality_1846_legal_move_walks() {
    let mut got = Vec::new();
    let mut total = 0;
    let mut finished = 0;
    let mut all = Fnv::new();
    let mut kinds: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let (mut receivership, mut dead_ends, mut rules_only) = (0usize, 0u32, 0usize);
    for (players, seed, combo, rules) in cases_1846_legal() {
        let w = walk_1846_legal(players, seed, RULES_1846[combo], rules, MAX_MOVES_1846_LEGAL);
        total += w.moves;
        for (k, v) in &w.kinds {
            *kinds.entry(k.clone()).or_insert(0) += v;
        }
        finished += w.finished as usize;
        receivership += w.receivership;
        dead_ends += w.dead_ends;
        rules_only += w.positions_rules_only;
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
        "training neutrality 1846 (legal-move walks): {} walks, {total} moves, {finished} finished, digest 0x{:016x}",
        got.len(),
        all.0
    );
    eprintln!(
        "    positions with rules-only moves {rules_only}, receivership moves {receivership}, Ruby dead ends recorded {dead_ends}"
    );
    eprintln!("    moves played (round:type): {kinds:?}");
    assert_eq!(got.len(), PINNED_1846_LEGAL.len(), "the pinned 1846 legal-move list and the cases differ: re-pin (module doc)");
    for (g, p) in got.iter().zip(PINNED_1846_LEGAL) {
        assert_eq!((g.0, g.1, g.2, g.3), (p.0, p.1, p.2, p.3), "the pinned 1846 legal-move list's order changed");
        assert_eq!(
            g.4, p.4,
            "1846's generator, its order or its rules changed: {}p seed {} rules {:?} policy rules {}",
            g.0, g.1, RULES_1846[g.2], g.3
        );
    }
}

/// The same legal-move walk twice gives the same digest (the generator's order depends on no hash-map order).
#[test]
fn training_neutrality_1846_legal_move_walk_is_deterministic() {
    let a = walk_1846_legal(4, 11, RULES_1846[1], true, 400);
    let b = walk_1846_legal(4, 11, RULES_1846[1], true, 400);
    assert_eq!((a.digest, a.moves), (b.digest, b.moves));
}
