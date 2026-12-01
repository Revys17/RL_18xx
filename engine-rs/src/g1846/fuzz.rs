//! The in-crate fuzz of the 1846 generator (docs/RUST_PORT_1817_1871_1846.md
//! §4.3 step 7): random walks over the generator's moves from the setup
//! through the draft and the first stock round, at 3-5 players, under each
//! optional rule and both cross-player policies. A walk fails on a panic, on
//! a generated move the engine refuses, on a state of a ported round with no
//! move, and on certificates and `share_holders` that disagree where Ruby's
//! agree (every path but the receivership buy keeps them equal). The first
//! walks stop where the operating round begins; `g1846_fuzz_whole_games`
//! plays whole games (every round, every generated move applied, a ranged
//! move at a random price) to their end.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::legal::Move;
use super::stock_tests::check_holders;
use super::RoundKind;

pub(crate) fn new_game(players: u32, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=players).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
    BaseGame::build_seeded("1846", ids, names, rules.iter().map(|s| s.to_string()).collect(), Some(seed))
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
    while n < max_moves && !g.finished && matches!(g.r46().kind, RoundKind::Draft | RoundKind::Stock) {
        let moves = g.g1846_legal_moves_with(policy);
        assert!(
            !moves.is_empty(),
            "seed {seed}: no move in {:?} (step {:?})",
            g.r46().kind,
            g.g1846_active_step().map(|i| g.r46().steps[i])
        );
        let m = pick(&moves, &mut rng, busy).clone();
        let t = m.action.action_type().to_string();
        if !seen.contains(&t) {
            seen.push(t);
        }
        g.g1846_apply_move(&m)
            .unwrap_or_else(|e| panic!("seed {seed}: generated {:?} refused: {}", m.action, e.message));
        check_holders(g);
        n += 1;
    }
    (n, seen)
}

const RULES: [&[&str]; 3] = [&[], &["first_ed"], &["second_ed_co"]];

#[test]
fn g1846_fuzz_walks_to_the_operating_round() {
    let mut seen_all: Vec<String> = Vec::new();
    let mut total = 0;
    let mut reached = 0;
    for players in 3..=5u32 {
        for (ri, rules) in RULES.iter().enumerate() {
            for k in 0..6u64 {
                let seed = 4600 + 100 * players as u64 + 10 * ri as u64 + k;
                let policy = if k % 2 == 0 { CrossPlayerPolicy::RESTRICTED } else { CrossPlayerPolicy::RULES };
                let busy = [0.5, 0.75, 0.9][(k % 3) as usize];
                let mut g = new_game(players, seed, rules);
                let (n, seen) = walk(&mut g, seed, policy, busy, 2000);
                total += n;
                for t in seen {
                    if !seen_all.contains(&t) {
                        seen_all.push(t);
                    }
                }
                assert!(n < 2000, "{players}p seed {seed}: the walk did not reach the operating round");
                if g.r46().kind == RoundKind::Operating {
                    reached += 1;
                }
            }
        }
    }
    eprintln!("1846 fuzz: {reached} walks reached the operating round, {total} moves, types {seen_all:?}");
    for t in ["bid", "pass", "par", "buy_shares", "sell_shares"] {
        assert!(seen_all.iter().any(|s| s == t), "no walk generated {t}");
    }
    assert_eq!(reached, 54);
}

/// Both policies offer the same moves in the draft and the stock round
/// (no move there involves another player's holdings).
#[test]
fn g1846_policies_agree_before_the_operating_round() {
    for players in 3..=5u32 {
        let mut g = new_game(players, 46 + players as u64, &[]);
        let mut rng = StdRng::seed_from_u64(players as u64);
        let mut n = 0;
        while matches!(g.r46().kind, RoundKind::Draft | RoundKind::Stock) && n < 2000 {
            let a = g.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
            let b = g.g1846_legal_moves_with(CrossPlayerPolicy::RULES);
            let wa: Vec<String> = a.iter().map(|m| g.g1846_move_wire(m).to_string()).collect();
            let wb: Vec<String> = b.iter().map(|m| g.g1846_move_wire(m).to_string()).collect();
            assert_eq!(wa, wb);
            let m = pick(&a, &mut rng, 0.8).clone();
            g.g1846_apply_move(&m).unwrap();
            n += 1;
        }
        assert_eq!(g.r46().kind, RoundKind::Operating);
    }
}

/// The generator's moves are exactly the engine's: every buy and sell it
/// leaves out is one the engine refuses or a sale it holds back (into a Ruby
/// dead end; the sales of every bundle, and a buy of every certificate of
/// every holder, are tried on clones).
#[test]
fn g1846_generator_is_complete_on_shares() {
    for seed in 0..6u64 {
        let mut g = new_game(3 + (seed % 3) as u32, 900 + seed, &[]);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut n = 0;
        while matches!(g.r46().kind, RoundKind::Draft | RoundKind::Stock) && n < 2000 {
            let moves = g.g1846_legal_moves();
            if g.r46().kind == RoundKind::Stock {
                let Some(pid) = g.g1846_bsps_current_player() else { break };
                let me = EntityId::player(pid);
                let wires: Vec<String> = moves.iter().map(|m| g.g1846_move_wire(m).to_string()).collect();
                let corps = g.g46().corporations.clone();
                for c in &corps {
                    for b in g.g1846_bundles_for_corporation(&me, c) {
                        let m = g.g1846_share_move(&pid.to_string(), &b, true);
                        let mut cl = g.clone_for_search_without_log();
                        let ok = cl.g1846_apply_move(&m).is_ok();
                        let offered = wires.contains(&g.g1846_move_wire(&m).to_string());
                        // (a sale into a Ruby dead end is held back while
                        // another move is left)
                        if !ok || !g.g1846_held_back(&m) {
                            assert_eq!(ok, offered, "sell {b:?}");
                        }
                    }
                    // a buy: some offered buy of the same corporation and
                    // holder applies exactly when any certificate's does
                    for holder in [EntityId::corporation(c), EntityId::market()] {
                        let any = g.g1846_shares_of(&holder, c).into_iter().any(|i| {
                            let pct = g.g1846_share(c, i).map_or(10, |s| s.percent);
                            let b = super::corp::Bundle { corp: c.clone(), shares: vec![i], percent: pct, share_price: None };
                            let m = g.g1846_share_move(&pid.to_string(), &b, false);
                            let mut cl = g.clone_for_search_without_log();
                            cl.g1846_apply_move(&m).is_ok()
                        });
                        let offered = moves.iter().any(|m| match &m.action {
                            crate::actions::Action::BuyShares { corporation_sym, share_indices, .. } => {
                                corporation_sym == c
                                    && share_indices.first().map_or(false, |&i| {
                                        g.g1846_share(c, i as u32).map_or(false, |s| s.owner == holder)
                                    })
                            }
                            _ => false,
                        });
                        assert_eq!(any, offered, "buy of {c} from {}", holder.0);
                    }
                }
            }
            let m = pick(&moves, &mut rng, 0.8).clone();
            g.g1846_apply_move(&m).unwrap();
            n += 1;
        }
    }
}

/// R17 through the generator: the receivership president's certificate is
/// offered in the site's shape (the certificate's 20%), and only to a
/// player holding a share.
#[test]
fn g1846_generator_offers_the_receivership_buy() {
    use super::stock_tests as st;
    let mut g = st::new_game(3, 52);
    st::to_stock_round(&mut g);
    let corp = st::a_corp(&g);
    st::give_cash(&mut g, 1, 600);
    st::give_cash(&mut g, 2, 900);
    st::give_cash(&mut g, 3, 900);
    st::par(&mut g, 1, &corp, 100);
    st::turn_of(&mut g, 2);
    st::buy(&mut g, 2, &corp, 1, 10).unwrap();
    st::receivership(&mut g, &corp);
    let want = format!("\"percent\":20,\"shares\":[\"{corp}_0\"]");
    st::turn_of(&mut g, 2);
    let wires: Vec<String> = g.g1846_legal_moves().iter().map(|m| g.g1846_move_wire(m).to_string()).collect();
    assert!(wires.iter().any(|w| w.contains(&want)), "{wires:?}");
    st::turn_of(&mut g, 3);
    let wires: Vec<String> = g.g1846_legal_moves().iter().map(|m| g.g1846_move_wire(m).to_string()).collect();
    assert!(!wires.iter().any(|w| w.contains(&want)), "{wires:?}");
}

/// A player's sale of a receivership corporation's shares: Ruby's
/// `process_sell_shares` takes it while its menu (G1846#sellable_bundles)
/// lists none; rules 7.13 ("A player may not sell stock in this
/// corporation"; Caleb's decision, 2026-12-01): the engine refuses it and
/// the generator never offers it, not even held back (before, it was held
/// back and replay took it; no recorded game has one).
#[test]
fn g1846_generator_never_offers_a_receivership_sale() {
    use super::stock_tests as st;
    let mut g = st::new_game(3, 52);
    st::to_stock_round(&mut g);
    let corp = st::a_corp(&g);
    st::give_cash(&mut g, 1, 600);
    st::give_cash(&mut g, 2, 900);
    st::par(&mut g, 1, &corp, 100);
    st::turn_of(&mut g, 2);
    st::buy(&mut g, 2, &corp, 1, 10).unwrap();
    st::receivership(&mut g, &corp);
    st::turn_of(&mut g, 2);
    let bundles = g.g1846_bundles_for_corporation(&EntityId::player(2), &corp);
    assert!(!bundles.is_empty());
    let moves = g.g1846_legal_moves();
    assert!(!moves.is_empty());
    let wires: Vec<String> = moves.iter().map(|m| g.g1846_move_wire(m).to_string()).collect();
    for b in &bundles {
        let m = g.g1846_share_move("2", b, true);
        assert!(!g.g1846_held_back(&m));
        assert!(!wires.contains(&g.g1846_move_wire(&m).to_string()), "{wires:?}");
        let mut c = g.clone_for_search_without_log();
        let e = c.g1846_apply_move(&m).unwrap_err();
        assert!(e.message.contains("1846 rules 7.13"), "{}", e.message);
    }
}

/// Walk whole games (every round) over the generator's moves. Returns the
/// moves applied and the action types seen.
pub(crate) fn walk_full(g: &mut BaseGame, seed: u64, policy: CrossPlayerPolicy, busy: f64, max_moves: usize) -> (usize, Vec<String>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen: Vec<String> = Vec::new();
    let mut n = 0;
    while n < max_moves && !g.finished {
        let moves = g.g1846_legal_moves_with(policy);
        assert!(
            !moves.is_empty(),
            "seed {seed}: no move in {:?} {} (step {:?}, entity {:?})",
            g.r46().kind,
            g.r46().round_num,
            g.g1846_active_step().map(|i| g.r46().steps[i]),
            g.g1846_active_step().and_then(|i| g.g1846_step_current_entity(i))
        );
        let m = pick(&moves, &mut rng, busy).clone();
        let m = match m.price {
            Some(r) if r.hi > r.lo => m.with_price(rng.gen_range(r.lo..=r.hi)),
            _ => m,
        };
        let t = m.action.action_type().to_string();
        if !seen.contains(&t) {
            seen.push(t);
        }
        g.g1846_apply_move(&m)
            .unwrap_or_else(|e| panic!("seed {seed} move {n}: generated {:?} refused: {}", m.action, e.message));
        n += 1;
    }
    (n, seen)
}

#[test]
fn g1846_fuzz_whole_games() {
    let mut seen_all: Vec<String> = Vec::new();
    let mut total = 0;
    let mut ended = 0;
    let n_walks = std::env::var("G1846_FUZZ_WALKS").ok().and_then(|s| s.parse().ok()).unwrap_or(18u64);
    for k in 0..n_walks {
        let players = 3 + (k % 3) as u32;
        let rules = RULES[((k / 3) % 3) as usize];
        let seed = 7000 + k;
        let policy = if k % 2 == 0 { CrossPlayerPolicy::RESTRICTED } else { CrossPlayerPolicy::RULES };
        let busy = [0.6, 0.8, 0.9][(k % 3) as usize];
        let mut g = new_game(players, seed, rules);
        let (n, seen) = walk_full(&mut g, seed, policy, busy, 3000);
        total += n;
        if g.finished {
            ended += 1;
        }
        eprintln!("walk {k}: {players}p {rules:?} {n} moves, finished {} ({:?})", g.finished, g.g46().game_end_reason);
        for t in seen {
            if !seen_all.contains(&t) {
                seen_all.push(t);
            }
        }
    }
    eprintln!("1846 whole-game fuzz: {ended} of {n_walks} ended, {total} moves, types {seen_all:?}");
    assert_eq!(ended, n_walks, "a walk did not reach the game's end in 3,000 moves");
    for t in ["lay_tile", "place_token", "run_routes", "dividend", "buy_train", "buy_company", "assign", "bankrupt"] {
        assert!(seen_all.iter().any(|s| s == t), "no walk generated {t}");
    }
}

/// The emergency-sale lookahead goes any number of sales deep (port log
/// §12.41). The regression walk `ebuy_sale_chain_into_dead_end` two moves
/// from its end (GT must buy a train; its president's sale of GT and then of
/// B&O leads into Ruby's `must_spend` dead end), with one more certificate
/// given to the president (the pool's PRR_2): now every chain of the
/// president's emergency sales — three corporations deep — ends where Ruby
/// has no way on, though after each first sale a second one leaves Ruby a
/// further sale (the one-sale lookahead of fix round 1 offered them all).
/// The generator holds every sale back and offers the trains GT's money
/// reaches.
#[cfg(feature = "site")]
#[test]
fn g1846_emergency_lookahead_goes_every_sale_deep() {
    use crate::actions::Action;
    let p = format!("{}/../tests/fixtures/1846_games/regression/ebuy_sale_chain_into_dead_end.json", env!("CARGO_MANIFEST_DIR"));
    let d: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap();
    let rules: Vec<&str> =
        d["settings"]["optional_rules"].as_array().map(|a| a.iter().map(|r| r.as_str().unwrap()).collect()).unwrap_or_default();
    let mut g = new_game(d["players"].as_array().unwrap().len() as u32, d["settings"]["seed"].as_u64().unwrap(), &rules);
    let acts = d["actions"].as_array().unwrap();
    for a in &acts[..acts.len() - 2] {
        let act = crate::site::json::action_from_json(a).unwrap();
        let sp = a.get("share_price").and_then(|v| v.as_i64()).map(|x| x as i32);
        let pct = a.get("percent").and_then(|v| v.as_i64()).map(|x| x as i32);
        if matches!(act, Action::BuyShares { .. } | Action::SellShares { .. }) {
            g.g1846_set_pending(sp, pct);
        }
        g.g1846_process_action(&act).unwrap();
    }
    let op = g.g1846_or_entity().unwrap();
    assert_eq!(op, "GT");
    assert!(g.g1846_ebuy_pending(&op));
    let pid = g.g1846_corp_owner(&op).player_id().unwrap();
    let me = EntityId::player(pid);
    let k = g.g46().shares.find("PRR", 2).unwrap();
    assert!(g.g46().shares.all[k].owner.is_market());
    g.g46m().shares.transfer(k, &me);

    // the president's emergency sales the generator would offer (Ruby's check and the printed rules')
    let sales = |g: &BaseGame| -> Vec<Move> {
        let mut out = Vec::new();
        for c in g.g46().corporations.clone() {
            for b in g.g1846_bundles_for_corporation(&me, &c) {
                if g.g1846_ebuy_can_sell(pid, &b) && g.g1846_ebuy_sale_printed(pid, &b) {
                    out.push(g.g1846_share_move(&pid.to_string(), &b, true));
                }
            }
        }
        out
    };
    // brute force: does any chain of such sales reach a way on (a train, an issue, the bankruptcy)?
    fn any_way_on(g: &BaseGame, op: &str, sales: &dyn Fn(&BaseGame) -> Vec<Move>, depth: usize, deepest: &mut usize) -> bool {
        *deepest = (*deepest).max(depth);
        if g.g1846_ebuy_way_on_now(op) {
            return true;
        }
        sales(g).iter().any(|m| {
            let mut a = g.clone_for_search_without_log();
            a.g1846_apply_move(m).is_ok() && a.g1846_ebuy_pending(op) && any_way_on(&a, op, sales, depth + 1, deepest)
        })
    }
    let first = sales(&g);
    let corps: std::collections::BTreeSet<String> = first
        .iter()
        .map(|m| match &m.action {
            Action::SellShares { corporation_sym, .. } => corporation_sym.clone(),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(corps.len(), 3, "{corps:?}");
    // (GT's own cash reaches a 4-train: the president may sell only because Ruby's `needed_cash` is the dearest
    // depot train)
    assert!(g.g1846_ebuy_way_on_now(&op));
    let mut deepest = 0;
    for m in &first {
        assert!(g.g1846_held_back(m), "{}", g.g1846_move_wire(m));
        let mut a = g.clone_for_search_without_log();
        a.g1846_apply_move(m).unwrap();
        assert!(a.g1846_ebuy_pending(&op));
        // no chain of further sales after it reaches a way on
        assert!(!any_way_on(&a, &op, &sales, 1, &mut deepest), "{}", g.g1846_move_wire(m));
        // one sale ahead, Ruby still has a further sale: a one-sale lookahead finds a way on
        assert!(sales(&a).iter().any(|m2| {
            let mut b = a.clone_for_search_without_log();
            b.g1846_apply_move(m2).is_ok() && b.g1846_ebuy_way_on(&op)
        }));
    }
    assert_eq!(deepest, 3);
    for policy in [CrossPlayerPolicy::RESTRICTED, CrossPlayerPolicy::RULES] {
        let moves = g.g1846_legal_moves_with(policy);
        assert!(!moves.is_empty());
        assert!(moves.iter().all(|m| matches!(&m.action, Action::BuyTrain { entity_id, .. } if entity_id == "GT")));
    }
}
