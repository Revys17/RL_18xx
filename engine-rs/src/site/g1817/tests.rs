//! 1817's site layer on the site's fixtures (rl18xx-next `public/fixtures/1817`, vendored in `site/fixtures/g1817`).

use super::super::game::SiteGame;
use serde_json::{json, Value};

fn fixtures() -> Vec<(String, Value)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1817");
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
    }
}

#[test]
fn the_site_takes_three_to_six_players_and_the_four_rules() {
    let game = |n: usize, rules: Value| {
        json!({"id": 1, "title": "1817", "players": (1..=n).map(|i| json!({"id": i, "name": format!("P{i}")})).collect::<Vec<_>>(),
               "settings": {"optional_rules": rules, "seed": 7}, "actions": []})
    };
    for n in 3..=6 {
        assert!(SiteGame::load(&game(n, json!(["short_squeeze", "five_shorts", "modern_trains", "volatility"]))).is_ok(), "{n}");
    }
    for n in [2, 7, 12] {
        let e = SiteGame::load(&game(n, json!([]))).err().unwrap();
        assert!(e.starts_with("unsupported:"), "{n}: {e}");
    }
    let e = SiteGame::load(&game(4, json!(["no_such_rule"]))).err().unwrap();
    assert!(e.starts_with("unsupported:"), "{e}");
}

#[test]
fn menus_equal_the_restricted_set_at_every_fixture_position() {
    let mut r = super::check::Report::default();
    for (name, data) in fixtures() {
        super::check::check_game(&name, &data, &mut r).unwrap();
    }
    let j = r.json();
    eprintln!("{}", serde_json::to_string_pretty(&j).unwrap());
    assert_eq!(r.equal, r.positions, "{j}");
    assert!(r.foreign.is_empty(), "{j}");
    assert!(r.uncovered.is_empty(), "{j}");
    assert_eq!(r.oot_equal, r.oot_positions, "{j}");
    assert_eq!(r.cross_named, r.cross_positions, "{j}");
}
