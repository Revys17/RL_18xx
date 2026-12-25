//! 1822PNW's site layer on its fixtures (RL_18xx `tests/fixtures/1822PNW`, vendored in `site/fixtures/g1822/` as
//! `1822PNW_*`; the same 17 games as rl18xx-next `spec/fixtures/1822PNW`, renumbered: players 1..n, which collide
//! with the minors' syms on purpose): replays to their results, menus against the generator's RESTRICTED set at
//! every position, the authority's verdicts on the recorded moves, the stored runs against the records, and pinned
//! generated walks (docs/SITE_ENGINE_RS_1822.md §9).

use super::super::game::SiteGame;
use crate::title::CrossPlayerPolicy;
use serde_json::{json, Value};

pub const FIXTURES: &[&str] = &[
    "1822PNW_165580",
    "1822PNW_179700",
    "1822PNW_586",
    "1822PNW_game_end_bank",
    "1822PNW_game_end_stock_market",
    "1822PNW_game_end_stock_market_bank_same_turn",
    "1822PNW_merger_final_minor_merged_before_its_turn",
    "1822PNW_merger_high_value_minors",
    "1822PNW_mill_ski_coal",
    "1822PNW_no_tokens_left",
    "1822PNW_p19_merge_coal_company_1",
    "1822PNW_p19_merge_coal_company_2",
    "1822PNW_p19_merge_coal_company_3",
    "1822PNW_p19_merge_coal_company_4",
    "1822PNW_p19_on_hex_with_cost",
    "1822PNW_p20_replaces_closed_minor",
    "1822PNW_rockport_token",
];

pub fn fixture(name: &str) -> Value {
    let p = format!("{}/site/fixtures/g1822/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap()
}

/// Debugging aid: each fixture's replay, result, binding check and authority verdicts in one line
/// (PNW_ONLY=<fixture> for one).
#[test]
#[ignore]
fn pnw_probe() {
    let only = std::env::var("PNW_ONLY").ok();
    for name in FIXTURES.iter().filter(|n| only.as_deref().is_none_or(|o| o == **n)) {
        let data = fixture(name);
        let mut g = match SiteGame::load(&data) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("{name}: load {e}");
                continue;
            }
        };
        g.run_to(None);
        let want: Value = data["result"].clone();
        let got: serde_json::Map<String, Value> = g.result().into_iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
        eprintln!("{name}: finished {} stopped {:?} result {}", g.finished(), g.stopped.as_ref().map(|s| (s.action_id, s.message.clone())), Value::Object(got.clone()) == want);
        let mut r = super::check::Report::default();
        if let Err(e) = super::check::check_game(name, &data, &mut r) {
            eprintln!("  check: {e}");
        }
        eprintln!("  check: {}", r.json());
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let c = super::super::authority::corpus_check(&mut g);
        let refused: Vec<String> = c["refused"].as_array().unwrap().iter().filter(|x| x["action"]["type"] != "run_routes").take(6).map(|x| format!("@{} {} {}", x["id"], x["action"]["type"], x["error"])).collect();
        let (mut higher, mut same, mut lower) = (0, 0, 0);
        for x in c["refused"].as_array().unwrap().iter().filter(|x| x["action"]["type"] == "run_routes") {
            let rec: i64 = x["action"]["routes"].as_array().unwrap().iter().map(|r| r["revenue"].as_i64().unwrap_or(0)).sum();
            let e = x["error"].as_str().unwrap_or("");
            let router: i64 = e.rsplit('$').next().and_then(|t| t.trim_end_matches(')').parse().ok()).unwrap_or(-1);
            match router.cmp(&rec) {
                std::cmp::Ordering::Greater => higher += 1,
                std::cmp::Ordering::Equal => same += 1,
                std::cmp::Ordering::Less => {
                    lower += 1;
                    eprintln!("  ROUTER LOWER @{} rec {rec} router {router}", x["id"]);
                }
            }
        }
        eprintln!("  refused runs: router higher {higher}, equal {same}, lower {lower}");
        eprintln!("  authority: moves {} accepted {} refused {} {:?}", c["moves"], c["accepted"], c["refused"].as_array().unwrap().len(), refused);
        eprintln!("  autos {}/{} differ {}", c["autos"]["equal"], c["autos"]["checked"], c["autos"]["differ"].as_array().unwrap().iter().take(3).map(|x| x.to_string()).collect::<Vec<_>>().join(" | "));
        eprintln!("  runs {}/{} differ {}", c["runs"]["equal"], c["runs"]["checked"], c["runs"]["differ"].as_array().unwrap().iter().take(3).map(|x| x.to_string()).collect::<Vec<_>>().join(" | "));
    }
}

/// Debugging aid: at PNW_ONLY's action PNW_AT, the recorded action, the generator's moves of its type and the menu.
#[test]
#[ignore]
fn pnw_at() {
    let name = std::env::var("PNW_ONLY").unwrap();
    let at: i64 = std::env::var("PNW_AT").unwrap().parse().unwrap();
    let full = fixture(&name);
    let a = full["actions"].as_array().unwrap().iter().find(|x| x["id"] == json!(at)).unwrap().clone();
    let mut g = SiteGame::load(&super::super::cli::truncate(&full, Some(at - 1))).unwrap();
    g.run_to(None);
    eprintln!("recorded: {a}");
    eprintln!("step {:?}", super::active(&g.game).map(|(_, s, e)| (s, e)));
    for (m, w) in super::act::rules_moves(&mut g) {
        if w["type"] == a["type"] {
            eprintln!("  offered: {w} price {:?} share_price {:?}", m.price.map(|r| (r.lo, r.hi, r.step)), m.share_price);
        }
    }
    for pid in super::active_players(&g) {
        let mut m = super::menu::menu(&mut g, pid);
        if let Some(o) = m.as_object_mut() {
            o.remove("moves");
        }
        eprintln!("menu {pid}: {}", serde_json::to_string(&m).unwrap().chars().take(3000).collect::<String>());
    }
    let mut c = g.clone();
    eprintln!("act: {:?}", c.act(&a).map(|x| x.0));
}

/// Debugging aid: at PNW_ONLY's run PNW_AT, the recorded routes priced by the engine's pricer, and the router's run.
#[test]
#[ignore]
fn pnw_run_at() {
    let name = std::env::var("PNW_ONLY").unwrap();
    let at: i64 = std::env::var("PNW_AT").unwrap().parse().unwrap();
    let full = fixture(&name);
    let a = full["actions"].as_array().unwrap().iter().find(|x| x["id"] == json!(at)).unwrap().clone();
    let mut g = SiteGame::load(&super::super::cli::truncate(&full, Some(at - 1))).unwrap();
    g.run_to(None);
    let corp = a["entity"].as_str().unwrap().to_string();
    let Ok(crate::actions::Action::RunRoutes { routes, .. }) = super::super::json::action_from_json(&a) else { panic!() };
    let bare: Vec<crate::actions::RouteData> = routes.iter().map(|r| crate::actions::RouteData { revenue: None, ..r.clone() }).collect();
    eprintln!("recorded: {}", a["routes"]);
    eprintln!("engine prices the record: {:?}", g.game.g1822_price_recorded_routes(&corp, &bare).map_err(|e| e.message));
    let ar = super::menu::auto_route(&mut g);
    eprintln!("router: {} {}", ar["revenue"], ar["action"]["routes"]);
    eprintln!("trains: {:?}", g.game.corporations[g.game.ci(&corp)].trains.iter().map(|t| (t.id.clone(), t.name.clone())).collect::<Vec<_>>());
}

#[test]
fn pnw_fixtures_replay_to_their_results() {
    for name in FIXTURES {
        let data = fixture(name);
        let mut g = SiteGame::load(&data).unwrap_or_else(|e| panic!("{name}: {e}"));
        g.run_to(None);
        assert!(g.stopped.is_none(), "{name}: stopped at {:?}", g.stopped);
        assert!(g.finished(), "{name}: not finished");
        let mut want: Vec<(String, i64)> = data["result"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap())).collect();
        let mut got: Vec<(String, i64)> = g.result().into_iter().map(|(k, v)| (k.to_string(), v as i64)).collect();
        want.sort();
        got.sort();
        assert_eq!(got, want, "{name}: result");
    }
}

/// The binding check (`check.rs`) on every PNW fixture position: the site's menus (own-only, no fallback) equal the
/// engine's RESTRICTED set, every fact's action is a menu move and every move has a fact (the merge, the conversion,
/// P20's choice, the assigns, the cubes among them).
#[test]
fn pnw_menus_equal_the_restricted_set_at_every_fixture_position() {
    let mut r = super::check::Report::default();
    for name in FIXTURES {
        super::check::check_game(name, &fixture(name), &mut r).unwrap();
    }
    eprintln!("1822PNW menus vs RESTRICTED on the fixtures: {}", r.json());
    assert!(r.menu_only.is_empty() && r.engine_only.is_empty(), "the site's menus and the RESTRICTED set differ");
    assert!(r.foreign.is_empty(), "a fact offers an action the menu's moves don't");
    assert!(r.uncovered.is_empty(), "moves without a fact: {:?}", r.uncovered);
    assert_eq!(r.equal + r.fallback, r.positions);
}

/// The fixtures' refused records that aren't runs (R10) or out-of-order discards (R11): old records Ruby's UI no
/// longer posts and one the generator doesn't offer (docs/SITE_ENGINE_RS_1822.md §9): an issue at a price before
/// Ruby's market drop, a merge's token prompt answered with a share count (Ruby takes it as "exchange"), a P11 upgrade
/// after the company's yellow lay.
pub const PNW_OTHER_REFUSALS: &[(&str, i64, &str)] = &[
    ("1822PNW_p19_merge_coal_company_3", 85, "sell_shares"),
    ("1822PNW_p20_replaces_closed_minor", 487, "choose"),
    ("1822PNW_merger_final_minor_merged_before_its_turn", 644, "lay_tile"),
];

/// Every recorded move decided at its position as `site_engine move` decides it: all accepted but runs other than the
/// router's (R10), the out-of-order discards (R11) and `PNW_OTHER_REFUSALS`.
#[test]
fn pnw_recorded_moves_pass_the_authority() {
    let (mut moves, mut accepted, mut runs, mut discards) = (0u64, 0u64, 0u64, 0u64);
    let mut other: Vec<(String, i64, String)> = Vec::new();
    for name in FIXTURES {
        let data = fixture(name);
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let r = super::super::authority::corpus_check(&mut g);
        moves += r["moves"].as_u64().unwrap();
        accepted += r["accepted"].as_u64().unwrap();
        assert!(r["stopped"].is_null(), "{name}: {}", r["stopped"]);
        // (corpus_check lists at most 60 refusals a game: the counts are the moves less the accepted ones)
        let refused = r["moves"].as_u64().unwrap() - r["accepted"].as_u64().unwrap();
        assert!(refused < 60, "{name}: {refused} refusals, more than corpus_check lists");
        for x in r["refused"].as_array().unwrap() {
            match x["action"]["type"].as_str() {
                Some("run_routes") => {
                    assert!(x["error"].as_str().unwrap().contains("Only the best run can be posted"), "{name}: {x}");
                    runs += 1
                }
                Some("discard_train") => discards += 1,
                Some(t) => other.push((name.to_string(), x["id"].as_i64().unwrap(), t.to_string())),
                None => panic!("{name}: {x}"),
            }
        }
    }
    eprintln!("1822PNW authority on the fixtures: {moves} moves, {accepted} accepted, {runs} runs not the router's, {discards} out-of-order discards, others {other:?}");
    assert_eq!(discards, 2);
    let want: Vec<(String, i64, String)> = PNW_OTHER_REFUSALS.iter().map(|(n, i, t)| (n.to_string(), *i, t.to_string())).collect();
    let mut other = other;
    other.sort();
    let mut want = want;
    want.sort();
    assert_eq!(other, want);
    assert_eq!(moves, accepted + runs + discards + want.len() as u64);
}

/// FNV-1a 64.
struct Fnv(u64);
impl Fnv {
    fn str(&mut self, s: &str) {
        for &x in (s.len() as u64).to_le_bytes().iter().chain(s.as_bytes()) {
            self.0 = (self.0 ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// A fixed-seed walk of a family title through the generator (`policy`) under `rules`: every position's moves and
/// the router's run hashed (as `tests.rs` walks 1822CA).
pub fn walk(title: &str, players: u32, seed: u64, policy: CrossPlayerPolicy, rules: &[&str], max_moves: usize) -> (u64, usize, bool) {
    let ids: Vec<u32> = (1..=players).map(|i| 1000 + i).collect();
    let names = ids.iter().map(|&i| (i, format!("Player {}", i - 1000))).collect();
    let rules = rules.iter().map(|r| r.to_string()).collect();
    let mut g = crate::game::BaseGame::build_seeded(title, ids, names, rules, Some(seed));
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut n = 0;
    while !g.finished && n < max_moves {
        let moves = g.g1822_legal_moves_with(policy);
        if moves.is_empty() {
            break;
        }
        for m in &moves {
            h.str(&crate::game::BaseGame::g1822_move_string(m));
        }
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // (prefer anything but a pass, so the walk goes somewhere)
        let busy: Vec<usize> = (0..moves.len()).filter(|&i| moves[i].action.action_type() != "pass").collect();
        let pool = if busy.is_empty() || (rng >> 33) % 5 == 0 { (0..moves.len()).collect::<Vec<_>>() } else { busy };
        let pick = &moves[pool[((rng >> 33) as usize) % pool.len()]];
        let mut mv = pick.clone();
        if let Some(r) = pick.price {
            let k = ((rng >> 17) as i32).rem_euclid(((r.hi - r.lo) / r.step.max(1)) + 1);
            mv = pick.with_price(r.lo + k * r.step.max(1));
        }
        g.g1822_apply_move(&mv).unwrap_or_else(|e| panic!("{title} {players}p seed {seed}: {}", e.message));
        n += 1;
    }
    h.str(&format!("{}|{}|{}", g.finished, g.phase.name, g.bank.cash));
    (h.0, n, g.finished)
}

/// 1822PNW walks pinned when its site layer was built (RL_18xx 2fd77dc: nothing outside `src/site` but the wasm
/// registry's cfg arm, which no test build compiles): with site_rules off nothing of the site layer may move them.
/// Re-pin (and say so) only for an intended change of the PNW generator or router:
///   cargo test --release --no-default-features --features site pnw_walks_are_pinned -- --nocapture
#[test]
fn pnw_walks_are_pinned() {
    let cases: &[(u32, u64, bool, &[&str])] = &[
        (3, 1822, false, &[]),
        (4, 1823, true, &[]),
        (5, 1824, false, &["remove_three_ls"]),
        (3, 1825, true, &["starting_packet"]),
    ];
    let mut got = Vec::new();
    for &(p, seed, policy_rules, rules) in cases {
        let policy = if policy_rules { CrossPlayerPolicy::RULES } else { CrossPlayerPolicy::RESTRICTED };
        let (d, n, fin) = walk("1822PNW", p, seed, policy, rules, 900);
        let fin = if fin { "finished" } else { "not finished" };
        eprintln!("1822PNW walk {p}p seed {seed} rules policy {policy_rules} {rules:?}: {d:#018x} ({n} moves, {fin})");
        got.push(d);
    }
    assert_eq!(got, PINNED_PNW, "1822PNW walks changed");
}

/// The digests of `pnw_walks_are_pinned`.
const PINNED_PNW: &[u64] = &[0x995653867b99e0a6, 0x3bc071dd0fea0ee1, 0x97222d9dce9d44b9, 0x3965645bad2ef996];

/// A stored run's string split into its stops ("A8-D11-D13") and its bonus parts (" ($60) (+$30 Mill) ").
fn run_str_parts(s: &str) -> (Vec<String>, String) {
    let (stops, rest) = match s.find(" (") {
        Some(i) => (&s[..i], &s[i..]),
        None => (s, ""),
    };
    (stops.split('-').map(str::to_string).collect(), rest.to_string())
}

/// The recorded runs the authority takes, stored as Ruby stores them: each route's revenue the record's, its string's
/// bonus parts (G1822's destination bonus, 1822PNW's mill, lumber baron, ski haus and portage) the record's, its stops
/// the record's, in the record's order or another (old records, written before the site's Ruby wrote the stops in the
/// order the train reaches them; a run stored in the router's form, `act::checked_run`).
#[test]
fn pnw_stored_runs_match_the_records() {
    let (mut checked, mut equal, mut reversed) = (0, 0, 0);
    let mut split: Vec<String> = Vec::new();
    let mut parts: Vec<String> = Vec::new();
    for name in FIXTURES {
        let data = fixture(name);
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() {
            let a = g.raw[g.pos].clone();
            if g.kept[g.pos] && a["type"] == "run_routes" && !g.game.finished {
                let mut copy = g.clone();
                copy.raw.truncate(copy.pos);
                copy.kept.truncate(copy.pos);
                if let Ok(d) = super::super::authority::decide(&mut copy, &a, None, 0) {
                    checked += 1;
                    let rec = a["routes"].as_array().cloned().unwrap_or_default();
                    let mine = d.action["routes"].as_array().cloned().unwrap_or_default();
                    let by_train = |v: &[Value], t: &Value| v.iter().find(|r| r["train"] == *t).cloned().unwrap_or(Value::Null);
                    let mut same = true;
                    for r in &rec {
                        let m = by_train(&mine, &r["train"]);
                        if r["revenue"] != m["revenue"] {
                            split.push(format!("{name} @{} {}: record {} stored {}", a["id"], r["train"], r["revenue"], m["revenue"]));
                            same = false;
                        }
                        let (rs, rp) = run_str_parts(r["revenue_str"].as_str().unwrap_or(""));
                        let (ms, mp) = run_str_parts(m["revenue_str"].as_str().unwrap_or(""));
                        if rp != mp {
                            parts.push(format!("{name} @{} {}: record {:?} stored {:?}", a["id"], r["train"], r["revenue_str"], m["revenue_str"]));
                            same = false;
                        } else if rs != ms {
                            // (the record's own stops in another order: an old record's string, or the router's form of
                            // the run stored, another track between the same stops)
                            let (mut x, mut y) = (rs.clone(), ms.clone());
                            x.sort();
                            y.sort();
                            assert_eq!(x, y, "{name} @{}: stops", a["id"]);
                            reversed += 1;
                        }
                    }
                    if same {
                        equal += 1;
                    }
                }
            }
            g.process_next();
        }
    }
    eprintln!("1822PNW stored runs: {checked} taken, {equal} with every route's revenue and bonus words the record's ({reversed} routes' stops in another order: old strings or the router's form)");
    eprintln!("revenue split differently ({}): {split:#?}", split.len());
    eprintln!("bonus words differ ({}): {parts:#?}", parts.len());
    assert!(parts.is_empty());
}

/// Generated 1822PNW games through the site layer (`generate.rs`: moves from the site's own menus, or from Ruby's whole
/// set with cross-player deals, posted by `act`): no generated move refused, the written game replays to the walk's
/// key, and the binding check holds at every position, after cross-player deals too.
#[test]
fn pnw_generated_games_replay_and_hold_the_binding_check() {
    let cases: &[(usize, &[&str], u64, bool)] = &[
        (3, &[], 9101, false),
        (4, &[], 9102, true),
        (5, &["remove_two_ls"], 9103, false),
        (3, &["starting_packet"], 9104, true),
    ];
    for &(players, rules, seed, rules_policy) in cases {
        let game = super::generate::generate("1822PNW", players, rules, seed, 320, 0.8, rules_policy);
        let info = &game["generated"];
        eprintln!("gen 1822PNW {players}p {rules:?} seed {seed} rules policy {rules_policy}: {} moves, {} cross, phase {}, refused {}, dead end {}",
                  info["moves"], info["cross"], info["phase"], info["refused"].as_array().map_or(0, Vec::len), info["deadEnd"]);
        assert!(info["refused"].as_array().is_some_and(Vec::is_empty), "refused: {}", info["refused"]);
        assert!(info["deadEnd"].is_null(), "dead end: {}", info["deadEnd"]);
        assert_eq!(info["moves"], json!(320));
        super::generate::replays(&game).unwrap();
        let mut r = super::check::Report::default();
        super::check::check_game(&format!("gen-{seed}"), &game, &mut r).unwrap();
        assert!(r.menu_only.is_empty() && r.engine_only.is_empty() && r.foreign.is_empty() && r.uncovered.is_empty(), "{}", r.json());
        assert_eq!(r.equal + r.fallback, r.positions);
    }
}

/// The log's PNW beats (Ruby's words): a Merger round's header and skips, a merge and its three choices, a conversion,
/// a builder cube, an assignment, a regional railway's float.
#[test]
fn pnw_log_has_rubys_beats() {
    let text = |name: &str| -> String {
        let mut g = SiteGame::load(&fixture(name)).unwrap();
        let mut lines: Vec<String> = g.start_log.clone();
        while !g.done() {
            if let Some(s) = g.process_next() {
                lines.extend(s.log);
            }
        }
        lines.join("\n")
    };
    let a = text("1822PNW_p19_merge_coal_company_1");
    for want in ["-- Merger Round 3.1 (of 1) --", "2 passes merge corporation", "8 and 2 merge into SWW", "SWW receives $40, trains ([\"2\"]) from 8",
                 "SWW receives $45, companies (P19-", "Mine token from 2", "SWW is parred at $100", "Player 1 gets 3 shares of SWW and $10",
                 "SWW replaces the 8 token in H11", "SWW replaces the 2 token in B19"] {
        assert!(a.contains(want), "p19_merge_coal_company_1: no {want:?}");
    }
    let b = text("1822PNW_game_end_bank");
    for want in ["SPS places builder cube on O14", "P15-Paper Mill (City Revenue) is assigned to F9", "has no valid companies to merge with and is skipped",
                 "Player 2 wins the bid REGIONAL: C. Vancouver Regional Railway for $100", "C places a token on O10 (Vancouver, WA)",
                 "Player 1 pars NP at $100", "Associated minor 20 closes", "ORNC moves one token from exchange to available"] {
        assert!(b.contains(want), "game_end_bank: no {want:?}");
    }
    let c = text("1822PNW_179700");
    for want in ["2 replaces 1 as the associated minor for CPR", "1 is removed from the game", "CPR's home is now Republic (B19)"] {
        assert!(c.contains(want), "179700: no {want:?}");
    }
}

/// Debugging aid: the position after PNW_ONLY's action PNW_AT: the active step, the generator's moves (Ruby's set) and
/// the step auto actions predicted.
#[test]
#[ignore]
fn pnw_after() {
    let name = std::env::var("PNW_ONLY").unwrap();
    let at: i64 = std::env::var("PNW_AT").unwrap().parse().unwrap();
    let full = fixture(&name);
    let mut g = SiteGame::load(&super::super::cli::truncate(&full, Some(at))).unwrap();
    g.run_to(None);
    eprintln!("step {:?}", super::active(&g.game).map(|(_, s, e)| (s, e)));
    for (m, w) in super::act::rules_moves(&mut g) {
        eprintln!("  move: {w} {:?}", m.price.map(|r| (r.lo, r.hi)));
    }
    eprintln!("autos: {:?}", super::autos::auto_actions(&mut g, 0));
    if let Some((_, _, crate::g1822::Ent::Corp(c))) = super::active(&g.game) {
        eprintln!("potentially mergeable: {:?}", g.game.g1822_potentially_mergeable(&c));
        for m in g.game.g1822_potentially_mergeable(&c) {
            eprintln!("  {m}: pay {:?}", g.game.g1822_pay_choices(&c, &m));
        }
    }
}

/// A run posted (or stored) with `subsidy: 0` where a mail contract pays (the dev bots post 0; old records lack it):
/// the authority stores Ruby's subsidy (`routes_subsidy`, MRI's too) and says it repriced the post, and the dividend
/// pays the subsidy the routes earn whatever the stored number, as Ruby's Dividend does (no_tokens_left @448: SWW's
/// three routes, P9 USPS, $45).
#[test]
fn pnw_a_runs_subsidy_is_rubys_whatever_was_posted() {
    let full = fixture("1822PNW_no_tokens_left");
    let run = full["actions"].as_array().unwrap().iter().find(|a| a["id"] == json!(448)).unwrap().clone();
    assert!(run.get("subsidy").is_none_or(|s| s == &json!(0)));
    let mut g = SiteGame::load(&super::super::cli::truncate(&full, Some(447))).unwrap();
    g.run_to(None);
    let mut posted = run.clone();
    posted["subsidy"] = json!(0);
    let d = super::super::authority::decide(&mut g, &posted, None, 0).unwrap();
    assert_eq!(d.action["subsidy"], json!(45));
    assert_eq!(d.repriced, vec![json!({"path": "subsidy", "posted": 0, "stored": 45})]);
    // the record (subsidy 0) and the stored run (45) replay to the same treasury after the dividend
    let after = |subsidy: i64| -> i64 {
        let mut data = super::super::cli::truncate(&full, Some(449));
        for a in data["actions"].as_array_mut().unwrap() {
            if a["id"] == json!(448) {
                a["subsidy"] = json!(subsidy);
            }
        }
        let mut g = SiteGame::load(&data).unwrap();
        g.run_to(None);
        g.game.corporations[g.game.ci("SWW")].cash as i64
    };
    assert_eq!(after(0), after(45));
}
