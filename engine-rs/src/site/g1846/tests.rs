//! 1846's site layer on the site's fixtures (rl18xx-next `public/fixtures/1846`, vendored in `site/fixtures/g1846`).

use super::super::game::SiteGame;
use serde_json::{json, Value};

fn fixtures() -> Vec<(String, Value)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1846");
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

/// A fixture cut just before action `at` (the stored game the server holds there), replayed.
fn cut(name: &str, at: i64) -> SiteGame {
    let (_, mut data) = fixtures().into_iter().find(|(n, _)| n == name).unwrap();
    let acts: Vec<Value> = data["actions"].as_array().unwrap().iter().filter(|a| a["id"].as_i64().unwrap() < at).cloned().collect();
    data["actions"] = json!(acts);
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    assert!(g.stopped.is_none(), "{:?}", g.stopped);
    g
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
        let reason = data["game_end_reason"].as_str().unwrap_or("");
        assert_eq!(g.end_reason().unwrap_or(""), if reason == "manually_ended" { "manually_ended" } else { reason }, "{name}: end reason");
    }
}

#[test]
fn the_site_takes_three_to_five_players_and_the_two_rules() {
    let game = |n: usize, rules: Value| {
        json!({"id": 1, "title": "1846", "players": (1..=n).map(|i| json!({"id": i, "name": format!("P{i}")})).collect::<Vec<_>>(),
               "settings": {"optional_rules": rules, "seed": 7}, "actions": []})
    };
    for n in 3..=5 {
        for rules in [json!([]), json!(["first_ed"]), json!(["second_ed_co"])] {
            assert!(SiteGame::load(&game(n, rules.clone())).is_ok(), "{n} {rules}");
        }
    }
    for (n, rules) in [(2, json!([])), (6, json!([])), (4, json!(["two_player"])), (4, json!(["first_ed", "second_ed_co"])), (4, json!(["no_such_rule"]))] {
        let e = SiteGame::load(&game(n, rules.clone())).err().unwrap();
        assert!(e.starts_with("unsupported:"), "{n} {rules}: {e}");
    }
    let mut v = game(4, json!([]));
    v["title"] = json!("1846 2p Variant");
    assert!(SiteGame::load(&v).err().unwrap().starts_with("unsupported:"));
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
    assert_eq!(r.equal + r.fallback + r.auto_run, r.positions, "{j}");
    assert!(r.foreign.is_empty(), "{j}");
    assert!(r.uncovered.is_empty(), "{j}");
    assert_eq!(r.cross_named, r.cross_positions, "{j}");
    assert_eq!(r.draft_hidden, r.draft_positions, "{j}");
}

#[test]
fn the_blind_draft_shows_the_chooser_their_cards_only() {
    let (name, data) = fixtures().into_iter().find(|(n, _)| n == "3099.json").unwrap();
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    // after a few picks
    for _ in 0..4 {
        while !g.done() && g.process_next().is_none() {}
    }
    assert!(super::view::drafting(&g.game), "{name}");
    let chooser = super::menu_player(&g).unwrap();
    let m = super::super::menu::menu(&mut g, chooser);
    let offered = m["draft"]["offered"].as_array().unwrap();
    assert_eq!(offered.len(), g.game.r46().draft.draw_size, "{m}");
    assert!(offered.iter().all(|c| c["price"].is_i64()), "{m}");
    for p in g.players.iter().map(|p| p.0).filter(|p| *p != chooser).collect::<Vec<_>>() {
        assert!(super::super::menu::menu(&mut g, p).is_null(), "player {p} sees a menu during another's pick");
    }
    let snap = super::view::snapshot(&g, g.current_action_id);
    assert!(snap["companies"].as_array().unwrap().iter().all(|c| c["owner"].is_null()), "{}", snap["companies"]);
    assert!(snap["g1846"]["draft"]["deckSize"].as_u64().unwrap() > 0);
    // the board's step names no company for a pick
    let step = g.raw.iter().rev().find(|a| a["type"] == "bid").unwrap().clone();
    let lite = super::view::action_lite(&g, &step);
    assert!(lite.get("company").is_none(), "{lite}");
}

#[test]
fn recorded_moves_match_the_authority() {
    // every recorded move of the fixtures decided by the authority at its position: accepted but for runs other than
    // the router's and the receivership's runs (the site makes those itself)
    let mut total = 0;
    let mut refused_other = Vec::new();
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let r = super::super::authority::corpus_check(&mut g);
        total += r["moves"].as_u64().unwrap();
        for x in r["refused"].as_array().unwrap() {
            let t = x["action"]["type"].as_str().unwrap_or("");
            if t != "run_routes" {
                refused_other.push(format!("{name}: {x}"));
            }
        }
    }
    assert!(total > 3000, "{total}");
    assert!(refused_other.is_empty(), "{refused_other:?}");
}

#[test]
fn generated_games_replay_to_their_keys() {
    for (i, rules) in super::generate::rule_sets().into_iter().enumerate() {
        for players in 3..=5 {
            let seed = 100 + i as u64 * 10 + players as u64;
            let game = super::generate::generate_with(players, &rules, seed, 400, 0.8, i == 1, true);
            assert!(game["generated"]["refused"].as_array().unwrap().is_empty(), "{}", game["generated"]);
            super::generate::replays(&game).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        }
    }
}
