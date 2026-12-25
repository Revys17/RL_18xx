//! 1822PNW's site layer on its fixtures (RL_18xx `tests/fixtures/1822PNW`, vendored in `site/fixtures/g1822/` as
//! `1822PNW_*`; the same 17 games as rl18xx-next `spec/fixtures/1822PNW`, renumbered: players 1..n, which collide
//! with the minors' syms on purpose): replays to their results, menus against the generator's RESTRICTED set at
//! every position, the authority's verdicts on the recorded moves, the stored runs against the records, and pinned
//! generated walks (docs/SITE_ENGINE_RS_1822.md §9).

use super::super::game::SiteGame;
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
