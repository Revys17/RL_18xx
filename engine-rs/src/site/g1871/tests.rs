//! 1871's site layer on the site's fixtures (rl18xx-next `public/fixtures/1871`, vendored in `site/fixtures/g1871`).

use super::super::game::SiteGame;
use serde_json::{json, Value};

fn fixtures() -> Vec<(String, Value)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1871");
    let mut out: Vec<(String, Value)> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().to_string(), serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn fixture(name: &str) -> Value {
    fixtures().into_iter().find(|(n, _)| n == name).unwrap().1
}

/// A fixture cut just before action `at` (the stored game the server holds there), replayed.
fn cut(name: &str, at: i64) -> SiteGame {
    let mut data = fixture(name);
    let acts: Vec<Value> = data["actions"].as_array().unwrap().iter().filter(|a| a["id"].as_i64().unwrap() < at).cloned().collect();
    data["actions"] = json!(acts);
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    assert!(g.stopped.is_none(), "{:?}", g.stopped);
    g
}

fn title() -> &'static str {
    crate::title::g1871_data::TITLE
}

#[test]
fn fixtures_replay_to_their_results() {
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap_or_else(|e| panic!("{name}: {e}"));
        g.run_to(None);
        assert!(g.stopped.is_none(), "{name}: stopped {:?}", g.stopped);
        assert!(g.finished(), "{name}: not finished");
        let want: std::collections::BTreeMap<String, i64> =
            data["result"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap())).collect();
        let got: std::collections::BTreeMap<String, i64> = g.result().into_iter().map(|(k, v)| (k.to_string(), v as i64)).collect();
        assert_eq!(got, want, "{name}: result");
        assert_eq!(g.end_reason().unwrap_or(""), data["game_end_reason"].as_str().unwrap_or(""), "{name}: end reason");
        assert!(!g.log.is_empty(), "{name}: a log");
    }
}

#[test]
fn the_site_takes_three_or_four_players_and_the_printed_rules_switches() {
    let game = |n: usize, rules: Value| {
        json!({"id": 1, "title": title(), "players": (1..=n).map(|i| json!({"id": i, "name": format!("P{i}")})).collect::<Vec<_>>(),
               "settings": {"optional_rules": rules, "seed": 7}, "actions": []})
    };
    for n in 3..=4 {
        for rules in [json!([]), json!(["pdf_km_revenue"]), json!(["pdf_vr_owner_only", "pdf_emr_treasury_first"]), json!(["code_km_revenue"])] {
            assert!(SiteGame::load(&game(n, rules.clone())).is_ok(), "{n} {rules}");
        }
    }
    for (n, rules) in [(2, json!([])), (5, json!([])), (4, json!(["no_such_rule"])), (4, json!(["pdf_km_revenue", "code_km_revenue"]))] {
        let e = SiteGame::load(&game(n, rules.clone())).err().unwrap();
        assert!(e.starts_with("unsupported:"), "{n} {rules}: {e}");
    }
    // the lobby's options: one per switch, the reading that is not the default (today: the PDF's)
    let opts = super::rule_options();
    assert_eq!(opts.len(), crate::g1871::rules::PDF_RULES.len());
    for o in &opts {
        let sym = o["sym"].as_str().unwrap();
        let suffix = o["switch"].as_str().unwrap();
        let pdf_default = crate::g1871::rules::PDF_RULES.iter().find(|r| r.0 == suffix).unwrap().1;
        assert_eq!(sym, if pdf_default { format!("code_{suffix}") } else { format!("pdf_{suffix}") });
        assert!(!o["desc"].as_str().unwrap().is_empty() && !o["short_name"].as_str().unwrap().is_empty(), "{o}");
    }
}

#[test]
fn menus_equal_the_restricted_set_at_every_fixture_position() {
    let mut r = super::check::Report::default();
    for (name, data) in fixtures() {
        super::check::check_game(&name, &data, &mut r).unwrap();
    }
    let j = r.json();
    eprintln!("{}", serde_json::to_string_pretty(&j).unwrap());
    assert!(r.menu_only.is_empty() && r.engine_only.is_empty(), "{j}");
    assert_eq!(r.equal + r.fallback, r.positions, "{j}");
    assert!(r.foreign.is_empty(), "{j}");
    assert!(r.uncovered.is_empty(), "{j}");
    assert_eq!(r.cross_named, r.cross_positions, "{j}");
    assert!(r.ub_leaks.is_empty(), "{j}");
    assert!(r.positions > 1000, "{j}");
}

#[test]
fn every_recorded_move_is_decided_as_the_authority_decides_it() {
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let out = super::super::authority::corpus_check(&mut g);
        eprintln!("{name}: {}", serde_json::to_string(&json!({"moves": out["moves"], "accepted": out["accepted"], "autos": out["autos"]["checked"],
            "autosEqual": out["autos"]["equal"], "runs": out["runs"]["checked"], "runsEqual": out["runs"]["equal"],
            "refused": out["refused"].as_array().map(|v| v.iter().take(4).cloned().collect::<Vec<_>>())})).unwrap());
        assert!(out["stopped"].is_null(), "{name}: {}", out["stopped"]);
        // every refused move is a run other than the router's (the site takes only the router's run)
        for r in out["refused"].as_array().unwrap() {
            assert_eq!(r["action"]["type"], "run_routes", "{name}: {r}");
        }
        // the auto actions are Ruby's: the one class apart is a program's reason naming a player by the name stored when
        // the game was played (the fixtures' players were renamed "Player n" since)
        let strip = |r: &Value| -> String {
            let s = r.as_str().unwrap_or("");
            [" bought on corporation", " has bought,", " must sell shares"].iter().find_map(|k| s.find(k).map(|i| s[i..].to_string())).unwrap_or(s.to_string())
        };
        for d in out["autos"]["differ"].as_array().unwrap() {
            let (rec, rust) = (d["recorded"].as_array().unwrap(), d["rust"].as_array().unwrap());
            assert_eq!(rec.len(), rust.len(), "{name}: {d}");
            for (a, b) in rec.iter().zip(rust.iter()) {
                assert_eq!((&a["type"], &a["entity"], strip(&a["reason"])), (&b["type"], &b["entity"], strip(&b["reason"])), "{name}: {d}");
            }
        }
    }
}

#[test]
fn the_union_bank_is_a_pseudo_seat_never_a_player() {
    // the fixtures' Union Bank purchases: its shares and owner in the snapshot's g1871.unionBank, nowhere a player
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let mut seen_shares = false;
        while !g.done() {
            g.process_next();
            if g.finished() {
                break;
            }
            let s = super::view::snapshot(&g, g.current_action_id);
            let ub = &s["g1871"]["unionBank"];
            assert_eq!(ub["id"], json!(-1));
            seen_shares |= ub["certs"].as_object().is_some_and(|m| !m.is_empty());
            assert!(s["players"].as_array().unwrap().iter().all(|p| p["id"] != json!(-1)), "{name}");
            let k = super::key::key(&mut g, None);
            assert!(k["players"].as_array().unwrap().iter().all(|p| p["id"] != json!(-1)), "{name}");
        }
        assert!(seen_shares, "{name}: the Union Bank held shares");
    }
}

#[test]
fn the_key_and_views_build_everywhere_and_the_cli_answers() {
    let data = fixture("1871_game_end_final_phase.json");
    let (code, out) = super::super::cli::keys(&json!({"game": data}));
    assert_eq!(code, 0);
    let n = out["positions"].as_array().unwrap().len();
    assert!(n > 500, "{n}");
    let (code, v) = super::super::cli::run("version", "");
    assert_eq!(code, 0);
    assert!(v["titles"].as_array().unwrap().contains(&json!(title())), "{v}");
    let mut g = cut("1871_game_end_final_phase.json", 200);
    let _ = super::super::view::static_info(&g);
    let p = super::menu_player(&g).unwrap();
    let m = super::menu::menu(&mut g, p);
    assert!(m.is_object(), "{m}");
}

fn generated() -> Vec<(String, Value)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1871_gen");
    let mut out: Vec<(String, Value)> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().to_string(), serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[test]
fn generated_games_replay_to_their_keys_and_menus_equal_the_restricted_set() {
    let mut r = super::check::Report::default();
    for (name, data) in generated() {
        super::generate::replays(&data).unwrap_or_else(|e| panic!("{name}: {e}"));
        super::check::check_game(&name, &data, &mut r).unwrap();
    }
    let j = r.json();
    eprintln!("{}", serde_json::to_string_pretty(&j).unwrap());
    assert!(r.menu_only.is_empty() && r.engine_only.is_empty(), "{j}");
    assert_eq!(r.equal + r.fallback, r.positions, "{j}");
    assert!(r.foreign.is_empty() && r.uncovered.is_empty() && r.ub_leaks.is_empty(), "{j}");
    assert_eq!(r.cross_named, r.cross_positions, "{j}");
    assert!(r.ub_turns > 0, "the Union Bank presides an operating company in the generated games: {j}");
}

/// The server's `acting` (the state) is the players the menus offer moves to at every position, and Ruby's (the key's):
/// where the Union Bank presides the company to act, its owner (Ruby's `acting_for_player`), the bot view's entity's
/// player the Union Bank's -1 (Ruby's `entity.player`).
#[test]
fn the_acting_list_is_the_menus_and_rubys() {
    let mut ub_positions = 0;
    for (name, data) in fixtures().into_iter().chain(generated()) {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        loop {
            if !g.finished() && super::active(&g.game).is_some() {
                let key = super::super::shadow::key_now(&mut g);
                let state = super::super::authority::state(&mut g, &key);
                let menus = super::menu_players(&g);
                assert_eq!(state["acting"], json!(menus), "{name} @{}", g.current_action_id);
                // (Ruby's active_players: the Union Bank's owner at a corporation the Union Bank presides)
                assert_eq!(key["acting"], state["acting"], "{name} @{}", g.current_action_id);
                if let Some((_, _, crate::g1871::Ent::Corp(c))) = super::active(&g.game) {
                    if super::ub_presides(&g.game, &c) {
                        let owner = super::ub_owner(&g.game).map(|p| g.site_id(p));
                        assert_eq!(key["acting"], json!([owner]), "{name} @{}", g.current_action_id);
                        // (the bot view's entity is the corporation, its player Ruby's entity.player: the Union Bank)
                        let view = super::super::authority::bot_view(&mut g);
                        assert_eq!(view["entity"]["player"], json!(-1), "{name} @{}: {view}", g.current_action_id);
                        assert_eq!(view["acting"], key["acting"], "{name} @{}", g.current_action_id);
                        ub_positions += 1;
                    }
                }
                for p in &menus {
                    let m = super::menu::menu(&mut g, *p);
                    assert!(m["moves"].as_array().is_some_and(|v| !v.is_empty()) || m.get("deadEnd").is_some(), "{name} @{}", g.current_action_id);
                }
            }
            if g.done() {
                break;
            }
            while !g.done() && g.process_next().is_none() {}
        }
    }
    assert!(ub_positions > 0);
}

/// The Vernon River Bridge on N18: under the code's reading a lay there by a company whose player doesn't own VR
/// carries the consent fact (the log action to post first, in upstream's site's words); the log and then the lay are
/// accepted. Under `pdf_vr_owner_only` no such lay is offered at any position.
#[test]
fn the_vernon_river_bridge_needs_consent_or_its_owner() {
    let mut seen = 0;
    for (name, data) in generated() {
        let owner_only = data["settings"]["optional_rules"].as_array().unwrap().iter().any(|r| r == "pdf_vr_owner_only");
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        loop {
            if !g.finished() {
                for p in super::menu_players(&g) {
                    let m = super::menu::menu(&mut g, p);
                    let n18: Vec<&Value> = m["moves"].as_array().into_iter().flatten().filter(|x| x["action"]["hex"] == "N18").collect();
                    let vr_open = g.game.g1871_co_idx("VR").is_some_and(|i| !g.game.companies[i].closed);
                    let vr_owner = g.game.g1871_co_idx("VR").and_then(|i| g.game.companies[i].owner.player_id());
                    if !n18.is_empty() && vr_open && vr_owner != Some(g.seat(p)) {
                        assert!(!owner_only, "{name} @{}: an N18 lay offered under pdf_vr_owner_only", g.current_action_id);
                        let c = &m["consent"][0];
                        assert_eq!(c["hex"], "N18", "{name} @{}: {m}", g.current_action_id);
                        assert_eq!(c["log"]["type"], "log");
                        assert!(c["log"]["message"].as_str().unwrap().starts_with("• confirmed receiving consent from "), "{c}");
                        // posted first, then the lay: both taken
                        let mut copy = g.clone();
                        copy.raw.truncate(copy.pos);
                        copy.kept.truncate(copy.pos);
                        copy.act(&c["log"]).unwrap();
                        copy.act(&n18[0]["action"]).unwrap();
                        seen += 1;
                    }
                }
            }
            if g.done() {
                break;
            }
            while !g.done() && g.process_next().is_none() {}
        }
    }
    assert!(seen > 0, "a consent position in the generated games");
}

/// A stored run's `revenue_str` is the site's Ruby's (Game::Base#revenue_str over `Route#visited_hexes`, rl18xx-next
/// c57803b): the stops in the order the train reaches them, whatever order the route's `hexes` list them in. Found by
/// rl18xx-next's Ruby check of a live re-post (a scrape game's runs: "F14-D14" and "V12-U13-T12" / "T12-V12" in Ruby,
/// the hexes joined "D14-F14" and "V12-T12" before).
#[test]
fn a_stored_runs_revenue_str_follows_the_stops() {
    use crate::actions::RouteData;
    let route = |hexes: &[&str], conns: &[&[&str]]| RouteData {
        train_name: "2H-0".into(),
        hexes: hexes.iter().map(|h| h.to_string()).collect(),
        revenue: Some(0),
        connections: conns.iter().map(|c| c.iter().map(|h| h.to_string()).collect()).collect(),
        nodes: Vec::new(),
    };
    assert_eq!(super::act::revenue_str_of(&route(&["D14", "F14"], &[&["F14", "E15", "D14"]])), "F14-D14");
    assert_eq!(super::act::revenue_str_of(&route(&["V12", "T12"], &[&["T12", "T10", "U11", "V12"]])), "T12-V12");
    assert_eq!(super::act::revenue_str_of(&route(&["V12", "U13", "T12"], &[&["U13", "V12"], &["T12", "U13"]])), "V12-U13-T12");
    // every run the authority stores in the fixtures and generated games: its revenue_str is its stops in turn
    let mut runs = 0;
    for (name, data) in fixtures().into_iter().chain(generated()) {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() {
            if let Some((_, crate::g1871::Step::Route, crate::g1871::Ent::Corp(c))) = super::active(&g.game) {
                if super::act::runs_now(&g, &c) {
                    let a = super::act::router_action(&mut g, &c);
                    for r in a["routes"].as_array().into_iter().flatten() {
                        let rd: RouteData = serde_json::from_value(json!({"train_name": r["train"], "hexes": r["hexes"], "revenue": r["revenue"],
                                                                          "connections": r["connections"]})).unwrap();
                        assert_eq!(r["revenue_str"], json!(super::act::revenue_str_of(&rd)), "{name} @{}", g.current_action_id);
                        runs += 1;
                    }
                }
            }
            while !g.done() && g.process_next().is_none() {}
        }
    }
    assert!(runs > 100, "{runs}");
}

/// A share move is stored with the certificates posted when the generator's matching move names others of the same
/// holder, size and percent and the engine takes the posted ones: the player's choice, as Ruby takes it (found by
/// rl18xx-next's authority replay: a scrape game's Shortline treasury sale of three buyable shares stored as the
/// generator's bundle holding a reserved exchange share, and an exchange's reserved share). At every position of the
/// fixtures and generated games where a menu's sale of a player's shares leaves an equal certificate of the same
/// holder out, the sale posted with that one swapped in is taken and stored as posted.
#[test]
fn a_share_move_keeps_the_certificates_posted() {
    let mut seen = 0;
    for (name, data) in fixtures().into_iter().chain(generated()) {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() && seen < 40 {
            for p in super::menu_players(&g) {
                let m = super::menu::menu(&mut g, p);
                let sale = m["moves"].as_array().into_iter().flatten().find_map(|x| {
                    let a = &x["action"];
                    if a["type"] != "sell_shares" || a["entity_type"] != "player" {
                        return None;
                    }
                    let ids: Vec<String> = a["shares"].as_array()?.iter().filter_map(|s| s.as_str().map(str::to_string)).collect();
                    let st = g.game.g71();
                    let first = st.shares.all[g.game.g1871_share_by_id(&ids[0])?].clone();
                    if first.president {
                        return None;
                    }
                    // another certificate of the same corporation, holder and percent the sale leaves out
                    let other = st.shares.shares_of(&first.owner, &first.corp).into_iter().map(|i| &st.shares.all[i]).find(|s| {
                        !s.president && s.percent == first.percent && s.buyable == first.buyable && !ids.contains(&s.id())
                    })?;
                    let mut swapped = ids.clone();
                    swapped[0] = other.id();
                    let mut posted = a.clone();
                    posted["shares"] = json!(swapped);
                    Some(posted)
                });
                if let Some(posted) = sale {
                    let mut copy = g.clone();
                    copy.raw.truncate(copy.pos);
                    copy.kept.truncate(copy.pos);
                    let (stored, _) = copy.act(&posted).unwrap_or_else(|e| panic!("{name} @{}: {e} {posted}", g.current_action_id));
                    assert_eq!(stored["shares"], posted["shares"], "{name} @{}", g.current_action_id);
                    seen += 1;
                }
            }
            while !g.done() && g.process_next().is_none() {}
        }
    }
    assert!(seen >= 10, "{seen}");
}

/// Flipping a printed-rules default (one line in `rules.rs` `PDF_RULES`) makes the lobby offer `code_<x>` under the
/// code reading's own name and words, the printed reading's words its default: no name says the opposite of what the
/// rule does (the verification of 2026-12-01 found "18xx.games code: Bids in multiples of $5" offered for any bid).
#[test]
fn a_flipped_default_offers_the_code_reading_under_its_own_name() {
    let today = super::rule_options();
    let flipped = super::rule_options_with(|_| true);
    assert_eq!(today.len(), 12);
    assert_eq!(flipped.len(), 12);
    for (t, f) in today.iter().zip(&flipped) {
        let sw = t["switch"].as_str().unwrap();
        let w = super::RULE_WORDS.iter().find(|w| w.0 == sw).unwrap_or_else(|| panic!("{sw}: no words"));
        // today's default is the code's: the printed reading offered, under its name
        assert_eq!(t["sym"], json!(format!("pdf_{sw}")), "{t}");
        assert_eq!(t["short_name"], json!(format!("Printed rules: {}", w.1 .0)), "{t}");
        assert_eq!(t["desc"], json!(w.1 .1), "{t}");
        assert_eq!(t["default"], json!(w.2 .1), "{t}");
        // flipped: the code's reading offered, under its own name and words
        assert_eq!(f["sym"], json!(format!("code_{sw}")), "{f}");
        assert_eq!(f["reading"], json!("code"), "{f}");
        assert_eq!(f["short_name"], json!(format!("18xx.games: {}", w.2 .0)), "{f}");
        assert_eq!(f["desc"], json!(w.2 .1), "{f}");
        assert_eq!(f["default"], json!(w.1 .1), "{f}");
        assert_eq!(f["defaultName"], json!(format!("Printed rules: {}", w.1 .0)), "{f}");
        // the two readings are named apart, and each name is its own reading's
        assert_ne!(w.1 .0, w.2 .0, "{sw}");
        assert!(!f["short_name"].as_str().unwrap().contains("Printed") && !f["desc"].as_str().unwrap().contains("printed rules,"), "{f}");
        assert!(t["desc"].as_str().unwrap().contains("printed") && !t["desc"].as_str().unwrap().contains("18xx.games"), "{t}");
        assert!(f["desc"].as_str().unwrap().contains("18xx.games"), "{f}");
    }
    // a mixed flip: only the flipped switch changes
    let one = super::rule_options_with(|s| s == "bid_multiple_of_5");
    for (t, o) in today.iter().zip(&one) {
        if t["switch"] == json!("bid_multiple_of_5") {
            assert_eq!(o["sym"], json!("code_bid_multiple_of_5"));
            assert_eq!(o["short_name"], json!("18xx.games: Bids of any amount"));
        } else {
            assert_eq!(t, o);
        }
    }
}

/// The train step's sales: where the company must buy a train they fund it (`mustSell`, `trainBuy.mustBuy`); where it
/// needn't (it has a train, the PEIR, no route) Ruby still offers them while it can't pay the cheapest train, and the
/// menu says so truthfully (`freeSell`, each sale `fundsTrain: false`): after any such sale no train the president's
/// money would pay is offered, in the engine's Ruby set (the verification of 2026-12-01: live game 27 @642).
#[test]
fn a_train_steps_sales_say_whether_they_fund_a_train() {
    let (mut forced, mut free, mut free_sales) = (0, 0, 0);
    for (name, data) in fixtures().into_iter().chain(generated()) {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        loop {
            if !g.finished() {
                if let Some((_, crate::g1871::Step::BuyTrain, _)) = super::active(&g.game) {
                    let corp = g.game.g1871_or_entity().unwrap();
                    for p in super::menu_players(&g) {
                        let m = super::menu::menu(&mut g, p);
                        let sells = m["sell"].as_array().cloned().unwrap_or_default();
                        if sells.is_empty() {
                            assert!(m.get("mustSell").is_none() && m.get("freeSell").is_none(), "{name} @{}", g.current_action_id);
                            continue;
                        }
                        let must = g.game.g1871_must_buy_train(&corp);
                        assert_eq!(m["trainBuy"]["mustBuy"], json!(must), "{name} @{}", g.current_action_id);
                        if must {
                            forced += 1;
                            assert!(m["mustSell"]["forced"] == json!(true) && m.get("freeSell").is_none(), "{name} @{}: {m}", g.current_action_id);
                            continue;
                        }
                        free += 1;
                        assert!(m.get("mustSell").is_none(), "{name} @{}: {m}", g.current_action_id);
                        let fs = &m["freeSell"];
                        assert_eq!(fs["fundsTrain"], json!(false), "{fs}");
                        assert!(fs["words"].as_str().unwrap().contains("no sale lets"), "{fs}");
                        assert_eq!(m["trainBuy"]["presidentMayContribute"], json!(false));
                        let (offers, _) = super::menu::offers(&mut g);
                        for x in &sells {
                            assert_eq!(x["fundsTrain"], json!(false), "{x}");
                            let o = offers.iter().find(|o| o.action == x["action"]).unwrap();
                            let mut c = g.game.clone_for_search_without_log();
                            c.g1871_apply_move(&o.m).unwrap();
                            free_sales += 1;
                            let cash = c.corporations[c.corp_idx[&corp]].cash;
                            for mv in c.g1871_legal_moves_with(crate::title::CrossPlayerPolicy::RULES) {
                                if let crate::actions::Action::BuyTrain { price, from, .. } = &mv.action {
                                    assert!(*price <= cash || from != "depot", "{name} @{}: {x} then {:?}", g.current_action_id, mv.action);
                                }
                            }
                            if x["blocksOtherTrains"] == json!(true) {
                                assert!(!c.g1871_buyable_trains(&corp).iter().any(|(o, _)| o.is_some()));
                            }
                        }
                    }
                }
            }
            if g.done() {
                break;
            }
            while !g.done() && g.process_next().is_none() {}
        }
    }
    eprintln!("forced {forced}, free {free} ({free_sales} sales)");
    assert!(forced > 0 && free > 0, "forced {forced}, free {free}");
}

/// The P companies (the PEIR's, made at the setup) and the item up are named in the menus (the bankrupt fixture @3 had
/// `{sym: "P2", name: ""}` and a forced buy reading "must buy  at its face value"); another company's train carries its
/// face value; StaticInfo says what RA, RF, ML and SL come with (the drawn Mainline's and Shortline's shares).
#[test]
fn companies_are_named_and_say_what_they_come_with() {
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let mut piles = 0;
        for _ in 0..40 {
            if g.done() {
                break;
            }
            for p in super::menu_players(&g) {
                let m = super::menu::menu(&mut g, p);
                for c in m["offer"]["pile"].as_array().into_iter().flatten() {
                    piles += 1;
                    assert!(!c["name"].as_str().unwrap_or("").is_empty(), "{name}: {c}");
                }
                let s = m.to_string();
                assert!(!s.contains("  at its face value") && !s.contains("buy  for") && !s.contains("\"name\":\"\""), "{name} @{}: {s}", g.current_action_id);
            }
            while !g.done() && g.process_next().is_none() {}
        }
        assert!(piles > 0, "{name}");
        let info = super::super::view::static_info(&g);
        let ml = g.game.g1871_mainline();
        let sl = g.game.g1871_shortline();
        let comes = |sym: &str| info["companies"].as_array().unwrap().iter().find(|c| c["sym"] == json!(sym)).unwrap()["comesWith"].clone();
        assert_eq!(comes("RA"), json!([{"corp": ml, "pct": 10, "president": false}]), "{name}");
        assert_eq!(comes("RF"), json!([{"corp": ml, "pct": 10, "president": false}]), "{name}");
        assert_eq!(comes("ML"), json!([{"corp": ml, "pct": 20, "president": true}]), "{name}");
        assert_eq!(comes("SL"), json!([{"corp": sl, "pct": 20, "president": true}]), "{name}");
        assert_eq!(comes("MC"), json!([]), "{name}");
    }
    // another company's train: its face value
    let mut seen = 0;
    for (_, data) in fixtures().into_iter().chain(generated()) {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() {
            if let Some((_, crate::g1871::Step::BuyTrain, _)) = super::active(&g.game) {
                for p in super::menu_players(&g) {
                    let m = super::menu::menu(&mut g, p);
                    for o in m["trainBuy"]["others"].as_array().into_iter().flatten() {
                        seen += 1;
                        assert!(o["faceValue"].as_i64().is_some_and(|v| v > 0), "{o}");
                    }
                }
            }
            while !g.done() && g.process_next().is_none() {}
        }
    }
    assert!(seen > 0);
}

/// An emergency issue sells Ruby's bundle: the treasury's buyable shares, never the Shortline's reserved exchange shares
/// (`g1871_treasury_bundles`). `site/fixtures/g1871_cases/emr_reserved_264026.json` is scrape game 264026 up to its action
/// 358, anonymized: there A, the Shortline, must buy a train with A_7 and A_8 reserved (MC's and SB's exchange shares)
/// and A_2, A_5, A_3 in its treasury, and the record issues A_2, A_5 and A_3, Ruby's `emergency_issuable_bundles`. The
/// generator's cumulative bundles over the whole treasury used to start with the reserved two (its 30% was A_7, A_8,
/// A_2, and it offered 40% and 50% with both), so the site's "issue" fact posted a bundle Ruby never builds.
#[test]
fn an_emergency_issue_sells_the_buyable_treasury_shares_only() {
    use crate::actions::Action;
    use crate::entities::EntityId;
    use crate::title::CrossPlayerPolicy;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1871_cases/emr_reserved_264026.json");
    let data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rec = data["actions"].as_array().unwrap().last().unwrap().clone();
    assert_eq!((rec["id"].as_i64(), rec["type"].as_str(), rec["entity"].as_str()), (Some(358), Some("sell_shares"), Some("A")));
    let sorted = |v: &Value| -> Vec<String> {
        let mut x: Vec<String> = v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
        x.sort();
        x
    };
    let ruby = vec!["A_2".to_string(), "A_3".to_string(), "A_5".to_string()];
    assert_eq!(sorted(&rec["shares"]), ruby);
    let mut before = data.clone();
    before["actions"] = json!(data["actions"].as_array().unwrap()[..data["actions"].as_array().unwrap().len() - 1]);
    let mut g = SiteGame::load(&before).unwrap();
    g.site_log = false;
    g.run_to(None);
    assert!(g.stopped.is_none(), "{:?}", g.stopped);

    // the treasury: two reserved exchange shares, three buyable ones
    let st = g.game.g71();
    let tre: Vec<(String, bool)> =
        st.shares.shares_of(&EntityId::corporation("A"), "A").into_iter().map(|i| (st.shares.all[i].id(), st.shares.all[i].buyable)).collect();
    let reserved: Vec<&str> = tre.iter().filter(|x| !x.1).map(|x| x.0.as_str()).collect();
    assert_eq!(reserved, ["A_7", "A_8"], "{tre:?}");
    assert_eq!(tre.len(), 5, "{tre:?}");
    let ruby_bundle: Vec<String> = {
        let b = g.game.g1871_emergency_issuable_bundles("A");
        assert_eq!(b.len(), 1);
        let mut v: Vec<String> = b[0].shares.iter().map(|&i| st.shares.all[i].id()).collect();
        v.sort();
        v
    };
    assert_eq!(ruby_bundle, ruby);

    // the generator (Ruby's set and the title's): 10%, 20% and 30% of the buyable shares; the 30% is Ruby's bundle
    for policy in [CrossPlayerPolicy::RULES, g.game.title_def().generator_cross_player()] {
        let issues: Vec<(u8, Vec<String>)> = g
            .game
            .g1871_legal_moves_with(policy)
            .into_iter()
            .filter_map(|m| match &m.action {
                Action::SellShares { entity_id, percent, .. } if entity_id == "A" => Some((*percent, m.shares.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(issues.iter().map(|x| x.0).collect::<Vec<_>>(), [10, 20, 30], "{issues:?}");
        for (_, sh) in &issues {
            assert!(sh.iter().all(|s| !reserved.contains(&s.as_str())), "a reserved exchange share offered: {issues:?}");
        }
        let mut whole = issues[2].1.clone();
        whole.sort();
        assert_eq!(whole, ruby);
    }

    // the site's menu: the "issue" fact's moves are the same, its 30% posts Ruby's bundle
    let p = super::menu_players(&g)[0];
    let m = super::menu::menu(&mut g, p);
    let issue = m["issue"].as_array().unwrap_or_else(|| panic!("no issue fact: {m}"));
    assert_eq!(issue.iter().map(|x| x["percent"].as_i64().unwrap()).collect::<Vec<_>>(), [10, 20, 30]);
    for x in issue {
        assert!(sorted(&x["action"]["shares"]).iter().all(|s| !reserved.contains(&s.as_str())), "{x}");
    }
    assert_eq!(sorted(&issue[2]["action"]["shares"]), ruby);
    assert!(m["trainBuy"]["canIssue"].as_bool().unwrap(), "{}", m["trainBuy"]);

    // the record (Ruby's bundle) is stored as posted, and so is the menu's own move: the same certificates
    for posted in [rec.clone(), issue[2]["action"].clone()] {
        let mut copy = g.clone();
        copy.raw.truncate(copy.pos);
        copy.kept.truncate(copy.pos);
        let (stored, _) = copy.act(&posted).unwrap_or_else(|e| panic!("{e} {posted}"));
        assert_eq!(sorted(&stored["shares"]), ruby, "{stored}");
        assert_eq!(stored["percent"], json!(30));
    }
}

/// Upstream c6f8bd434 ("[1871] Add support for auto-floating from market", 2026-12-14; its spec
/// auto_buy_shares_spec.rb "disables the program for a corporation that has not been started"): a buy program for a
/// company not started is disabled at once ("<corp> has not been started yet"), before Base's end condition, where
/// it would have bought the company's market share (a buy Ruby's `can_buy?` takes); a started company's is not.
#[test]
fn a_buy_program_for_a_company_not_started_is_disabled_at_once() {
    use crate::g1871::{Ent, RoundKind, Step};
    let name = "1871_game_end_final_phase.json";
    let ids: Vec<i64> = fixture(name)["actions"].as_array().unwrap().iter().map(|a| a["id"].as_i64().unwrap()).collect();
    let mut found = None;
    for &at in &ids {
        let g = cut(name, at);
        if g.game.r71().kind == RoundKind::Stock {
            if let Some((_, Step::BuySellParSplitShares, Ent::Player(p))) = super::active(&g.game) {
                found = Some((at, g, p));
                break;
            }
        }
    }
    let (at, g, p) = found.expect("a stock round turn");
    let site = g.site_id(p);
    let st = g.game.g71();
    let unstarted = st.corporations.iter().find(|c| !st.corps[*c].ipoed && c.as_str() != crate::g1871::PEIR).cloned().unwrap();
    let started = st.corporations.iter().find(|c| st.corps[*c].ipoed && c.as_str() != crate::g1871::PEIR).cloned().unwrap();
    for (corp, disabled) in [(unstarted, true), (started, false)] {
        let mut g2 = cut(name, at);
        g2.apply(&json!({"type": "program_buy_shares", "entity": site, "entity_type": "player", "corporation": corp,
                         "until_condition": "float", "from_market": true}))
            .unwrap();
        let autos = super::autos::auto_actions(&mut g2, 0);
        let reason = format!("{corp} has not been started yet");
        let off = autos.iter().any(|a| a["type"] == "program_disable" && a["reason"] == json!(reason));
        assert_eq!(off, disabled, "{corp}: {autos:?}");
        if disabled {
            assert_eq!(autos.len(), 1, "{autos:?}");
        }
    }
}

/// One auction move can sell two companies, each logged at its own price in Ruby's words and order.
/// `site/fixtures/g1871_cases/auction_two_sales_1378.json` is rl18xx-next's dev game 1378 (three bots) up to its action
/// 52, anonymized: there Player 3 bids $45 on Merchants and Co., Player 1 can't pay $50 and passes at once, so the bid
/// wins; Player 3's pile then has one company left, PEIR - Alberton - 2, offered at once, and as neither bidder can pay
/// $85, its receiver, Player 3, must buy it at face, $80. The log said "wins" for both, each at the move's $125.
/// Actions 50 (a receiver's forced buy, then the next pile's last company offered at once) and 51 (a forced buy on the
/// richest player) are Ruby's too. Ruby's lines here are the site Ruby's on this fixture, but for its round-change lines
/// ("has priority deal", "has no valid actions and passes"), a beat the site doesn't write.
#[test]
fn an_auction_move_selling_two_companies_logs_each_sale_at_its_price() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1871_cases/auction_two_sales_1378.json");
    let data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut g = SiteGame::load(&data).unwrap();
    let cash3 = |g: &SiteGame| g.game.players.iter().find(|p| p.name == "Player 3").unwrap().cash;
    let mut logs = std::collections::BTreeMap::new();
    let mut before_52 = None;
    while !g.done() {
        if g.raw.get(g.pos).and_then(|a| a["id"].as_i64()) == Some(52) {
            before_52 = Some(cash3(&g));
        }
        if let Some(step) = g.process_next() {
            logs.insert(step.action_id, step.log);
        }
    }
    assert!(g.stopped.is_none(), "{:?}", g.stopped);
    assert_eq!(before_52.unwrap() - cash3(&g), 125, "the move's total: $45 + $80");
    assert_eq!(
        logs[&52],
        [
            "Player 3 bids $45 for Merchants and Co.",
            "Player 1 does not have $50 ($35)",
            "Player 1 passes on Merchants and Co.",
            "Player 3 wins Merchants and Co. for $45",
            "Player 3 offers PEIR - Alberton - 2",
            "Player 1 does not have $85 ($35)",
            "Player 1 passes on PEIR - Alberton - 2",
            "Player 2 does not have $85 ($40)",
            "Player 2 passes on PEIR - Alberton - 2",
            "Player 3 is forced to buy PEIR - Alberton - 2 for $80",
            "-- Stock Round 1 --",
        ]
    );
    assert_eq!(
        logs[&50],
        [
            "Player 3 offers PEIR - Charlottetown - 7",
            "Player 1 does not have $85 ($35)",
            "Player 1 passes on PEIR - Charlottetown - 7",
            "Player 2 does not have $85 ($40)",
            "Player 2 passes on PEIR - Charlottetown - 7",
            "Player 3 is forced to buy PEIR - Charlottetown - 7 for $80",
            "Player 1 offers PEIR - Mount Stewart - 3",
            "Player 2 does not have $85 ($40)",
            "Player 2 passes on PEIR - Mount Stewart - 3",
        ]
    );
    assert_eq!(
        logs[&51],
        [
            "Player 3 passes on PEIR - Mount Stewart - 3",
            "Player 3 is forced to buy PEIR - Mount Stewart - 3 for $80 - highest cash",
            "Player 2 offers Merchants and Co.",
        ]
    );
    // the owners, as the engine has them
    let owner = |sym: &str| g.game.companies.iter().find(|c| c.sym == sym).unwrap().owner.player_id();
    let p3 = g.game.players.iter().find(|p| p.name == "Player 3").unwrap().id;
    for sym in ["MC", "P2", "P3", "P7"] {
        assert_eq!(owner(sym), Some(p3), "{sym}");
    }
}
