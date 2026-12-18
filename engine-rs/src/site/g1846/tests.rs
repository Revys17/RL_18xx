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

/// A game recorded under Ruby's rules (the site's fixtures, the scrape) with the optional rule that is Ruby's timing,
/// `issue_until_dividends` (§15: issue / redeem until dividends; the default is the printed rule 6.2, step A only), so
/// its recorded moves are on offer where they were played.
pub(crate) fn rubys_timing(mut data: Value) -> Value {
    let mut rules: Vec<Value> = data["settings"]["optional_rules"].as_array().cloned().unwrap_or_default();
    if !rules.iter().any(|r| r == "issue_until_dividends") {
        rules.push(json!("issue_until_dividends"));
    }
    data["settings"]["optional_rules"] = json!(rules);
    data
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
    // the router's and the receivership's runs (the site makes those itself). The fixtures were played under Ruby's
    // issue timing: replayed with `issue_until_dividends` (without it, every issue or redemption after the
    // corporation's lay, station or run is refused by the printed rule 6.2: `rules_6_2_...` below)
    let mut total = 0;
    let mut refused_other = Vec::new();
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&rubys_timing(data)).unwrap();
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

fn gen_game() -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1846_gen/gen-1846-5.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// The receivership's run is the site's automatic move (Caleb's decision): the move that brings a corporation in
/// receivership to its Route step carries the router's run as an auto action; a game stored standing there asks
/// nobody (the site's acting list is empty, no menu), the key keeps Ruby's acting (every player), and any next post
/// (a chat message) makes the run.
#[test]
fn a_receivership_runs_automatically() {
    let data = gen_game();
    let acts = data["actions"].as_array().unwrap().clone();
    let k = acts
        .iter()
        .position(|a| a["auto_actions"].as_array().is_some_and(|x| x.iter().any(|y| y["type"] == "run_routes")))
        .expect("a receivership run");
    let strip = |a: &Value| -> Value {
        let mut b = a.clone();
        let o = b.as_object_mut().unwrap();
        o.remove("auto_actions");
        o.remove("id");
        b
    };
    let bare = |v: &Value| -> Vec<Value> {
        v.as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|mut x| {
                x.as_object_mut().unwrap().remove("created_at");
                x
            })
            .collect()
    };
    // the move decided again on the stored game before it: Rust's auto actions are the runs
    let mut before = data.clone();
    before["actions"] = json!(acts[..k].to_vec());
    let mut g = SiteGame::load(&before).unwrap();
    g.site_log = false;
    g.run_to(None);
    let d = super::super::authority::decide(&mut g, &strip(&acts[k]), acts[k]["user"].as_u64(), 1).unwrap();
    assert_eq!(bare(&d.action["auto_actions"]), bare(&acts[k]["auto_actions"]));
    assert!(super::receivership_run(&g.game).is_none());
    // a game stored standing at the receivership's Route step (its auto actions not made)
    let mut legacy = data.clone();
    let mut cut: Vec<Value> = acts[..=k].to_vec();
    cut[k].as_object_mut().unwrap().remove("auto_actions");
    legacy["actions"] = json!(cut);
    let mut g = SiteGame::load(&legacy).unwrap();
    g.site_log = false;
    g.run_to(None);
    let corp = super::receivership_run(&g.game).expect("a receivership at its Route step");
    assert!(super::receivership(&g.game, &corp));
    assert_eq!(super::site_acting(&g), Some(Vec::new()));
    assert!(super::site_active_players(&g).is_empty());
    let key = super::super::shadow::key_now(&mut g);
    assert_eq!(key["acting"].as_array().unwrap().len(), g.game.players.iter().filter(|p| !p.bankrupt).count(), "{}", key["acting"]);
    assert_eq!(super::super::authority::state(&mut g, &key)["acting"], json!([]));
    for p in g.players.iter().map(|p| p.0).collect::<Vec<_>>() {
        assert!(super::super::menu::menu(&mut g, p).is_null(), "player {p} is asked to run {corp}");
    }
    let snap = super::view::snapshot(&g, g.current_action_id);
    assert_eq!(snap["activePlayers"], json!([]));
    assert!(snap["g1846"]["receivership"].as_array().unwrap().contains(&json!(corp)), "{}", snap["g1846"]["receivership"]);
    // a player's post of the router's run is taken (Ruby lets any player post it); a chat message makes it too
    let mut g2 = g.clone();
    let mut run = super::act::router_action(&mut g2, &corp);
    run.as_object_mut().unwrap().remove("created_at");
    let d = super::super::authority::decide(&mut g2, &run, Some(1), 2).unwrap();
    assert_eq!(d.action["type"], "run_routes");
    let d = super::super::authority::decide(&mut g, &json!({"type": "message", "entity": 1, "entity_type": "player", "message": "go on"}), Some(1), 3).unwrap();
    let autos = d.action["auto_actions"].as_array().unwrap();
    assert!(autos.iter().any(|a| a["type"] == "run_routes" && a["entity"] == json!(corp)), "{autos:?}");
    assert!(super::receivership_run(&g.game).is_none());
    // the generated game (made by the site's menus before §15, while Ruby's closing of a bankrupt player's privates
    // held) replays to action 380, its lay in B10, which Michigan Central -- the bank's and inert since its owner's
    // bankruptcy, the designer's ruling -- still blocks
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    let stop = g.stopped.clone().expect("the lay MC blocks");
    assert_eq!(stop.action_id, 380, "{stop:?}");
    assert!(stop.message.contains("B10 is blocked by Michigan Central") && stop.message.contains("1846 ruling"), "{stop:?}");
}

/// A held-back move the printed rules allow (a sale into Ruby's dead end) is taken when posted; and the own-only rule
/// leaves a corporation that may only buy another president's train with a dead end that names it.
#[test]
fn cross_player_moves_are_left_out_of_menus_and_taken_when_posted() {
    // 10264 @42: GT may buy BIG4 (another player's minor) and others' privates in Ruby's set: left out, named
    let mut g = cut("10264.json", 43);
    let pid = super::menu_player(&g).unwrap();
    let m = super::super::menu::menu(&mut g, pid);
    let left = m["othersLeftOut"].as_array().unwrap();
    assert!(left.iter().any(|x| x["sym"] == "BIG4" && x["kind"] == "minor"), "{m}");
    assert!(!m["moves"].as_array().unwrap().iter().any(|x| x["action"]["company"] == "BIG4"), "{m}");
    // posted (an Opal page, a bot): Ruby's set takes it
    let corp = m["actor"]["id"].as_str().unwrap().to_string();
    let posted = json!({"type": "buy_company", "entity": corp, "entity_type": "corporation", "company": "BIG4", "price": 1});
    let stored = super::super::authority::check(&mut g, &posted).unwrap();
    assert_eq!(stored["company"], "BIG4");
}

/// The port's regression walks (tests/fixtures/1846_*/regression, site games), cut before action `at`.
fn regression_cut(file: &str, at: i64) -> (SiteGame, Value) {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tests/fixtures").join(file);
    let mut data: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let acts = data["actions"].as_array().unwrap().clone();
    let k = acts.iter().position(|a| a["id"].as_i64() == Some(at)).unwrap();
    let mut posted = acts[k].clone();
    for f in ["id", "created_at", "user", "auto_actions"] {
        posted.as_object_mut().unwrap().remove(f);
    }
    data["actions"] = json!(acts[..k].to_vec());
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    assert!(g.stopped.is_none());
    (g, posted)
}

/// A move the generator holds back because Ruby's game stops after it (the printed rules allow it) is taken when
/// posted; a menu offers it only where nothing else is (flagged `heldBack`).
#[test]
fn held_back_moves_are_taken_when_posted() {
    for (file, at, offered) in [
        // a sale onto the stock round's close cell (port §12.12)
        ("1846_stock/regression/close_leaves_ruby_stuck.json", 77, false),
        // a $0 buy of the last corporation a bankruptcy left on the close cell (§12.42)
        ("1846_games/regression/close_cell_lone_corporation_buy.json", 235, false),
        // an emergency sale into Ruby's must_spend dead end, the only way on (§12.41)
        ("1846_games/regression/ebuy_sale_chain_into_dead_end.json", 397, true),
    ] {
        let (mut g, posted) = regression_cut(file, at);
        let pid = posted["entity"].as_u64().map(|p| p as u32).or_else(|| super::menu_player(&g)).unwrap();
        let m = super::super::menu::menu(&mut g, pid);
        let listed = m["moves"].as_array().into_iter().flatten().find(|x| x["action"]["type"] == posted["type"] && x["action"]["shares"] == posted["shares"]);
        assert_eq!(listed.is_some(), offered, "{file} @{at}: {m}");
        if let Some(x) = listed {
            assert_eq!(x["heldBack"], json!(true), "{file} @{at}");
        }
        let stored = super::super::authority::check(&mut g, &posted).unwrap_or_else(|e| panic!("{file} @{at}: {e}"));
        assert_eq!(stored["type"], posted["type"]);
    }
}

/// A corporation in receivership without a valid route (Ruby's dead end 9: it refuses the empty run and the pass): the
/// site's automatic run is the empty run, and the engine withholds nothing.
#[test]
fn a_receivership_without_a_route_runs_nothing() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/1846_games/regression/receivership_no_valid_route.json");
    let data: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    let corp = super::receivership_run(&g.game).expect("a receivership at its Route step");
    let autos = super::autos::auto_actions(&mut g, 1);
    assert_eq!(autos.len(), 1);
    assert_eq!(autos[0]["entity"], json!(corp));
    assert_eq!(autos[0]["routes"], json!([]));
    let d = super::super::authority::decide(&mut g, &json!({"type": "message", "entity": 1, "entity_type": "player", "message": "on"}), Some(1), 2).unwrap();
    assert_eq!(d.action["auto_actions"][0]["type"], "run_routes");
    assert!(super::receivership_run(&g.game).is_none() || super::receivership_run(&g.game) != Some(corp));
}

#[test]
fn a_presidents_certificate_sale_is_stored_with_its_percent() {
    // a bundle with the president's certificate is offered whole and partial (Ruby's partial_bundles_for_presidents_share:
    // the same certificates at 40 sell them all, at 30 swap a share back): the posted percent picks the move, as
    // Ruby's ShareBundle.new(shares, percent) does. 1846_game_end_reason_bankrupt @251: Player 3 sells GT_3, GT_7 and
    // GT_0 whole (40); 1846_game_end_reason_all_closed @410: Player 2 sells GT_0 as 10 (the partial bundle).
    for (name, at, want) in [("1846_game_end_reason_bankrupt.json", 251, 40), ("1846_game_end_reason_all_closed.json", 410, 10)] {
        let (_, data) = fixtures().into_iter().find(|(n, _)| n == name).unwrap();
        let rec = data["actions"].as_array().unwrap().iter().find(|a| a["id"] == at).unwrap().clone();
        assert_eq!(rec["type"], "sell_shares");
        assert_eq!(rec["percent"], want, "{name} @{at}");
        let mut g = cut(name, at);
        let stored = super::act::check_move(&mut g, &rec).unwrap_or_else(|e| panic!("{name} @{at}: {e}"));
        assert_eq!(stored["percent"], want, "{name} @{at}: {stored}");
        assert_eq!(stored["shares"], rec["shares"], "{name} @{at}: {stored}");
        // the other bundle of the same certificates is a different move: stored with its own percent
        let mut other = rec.clone();
        other["percent"] = json!(if want == 40 { 30 } else { 20 });
        if let Ok(s) = super::act::check_move(&mut g, &other) {
            assert_eq!(s["percent"], other["percent"], "{name} @{at}: {s}");
        }
    }
    // a page that leaves the percent out posts the whole bundle (Ruby: the certificates' sum)
    let mut g = cut("1846_game_end_reason_bankrupt.json", 251);
    let (_, data) = fixtures().into_iter().find(|(n, _)| n == "1846_game_end_reason_bankrupt.json").unwrap();
    let mut rec = data["actions"].as_array().unwrap().iter().find(|a| a["id"] == 251).unwrap().clone();
    rec.as_object_mut().unwrap().remove("percent");
    let stored = super::act::check_move(&mut g, &rec).unwrap();
    assert_eq!(stored["percent"], 40, "{stored}");
}

#[test]
fn a_program_an_earlier_move_of_the_same_second_made_sees_this_moves_buy() {
    // site/fixtures/g1846_cases/same_second_program.json: Player 2's buy program for PRR ends at action 21 and its
    // auto_pass_after makes a share-pass program by an auto action (no id; created at the move's second); at 22, in
    // the same second, Player 4 buys PRR_2. Ruby's check loads the game (every time a whole second: the program's equals
    // the buy's, so `action < program` is false) and disables the program; only a program made in the move being
    // decided counts as later than the move's actions (Ruby's live Time.now), which this one isn't
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1846_cases/same_second_program.json");
    let mut data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let all = data["actions"].as_array().unwrap().clone();
    let last = all.last().unwrap().clone();
    data["actions"] = json!(all[..all.len() - 1].to_vec());
    let second = last["created_at"].as_i64().unwrap();
    let made = all[all.len() - 2]["auto_actions"].as_array().unwrap().iter().find(|a| a["type"] == "program_share_pass").unwrap().clone();
    assert_eq!(made["entity"], 2);
    let mut posted = last.clone();
    for k in ["id", "user", "created_at", "auto_actions"] {
        posted.as_object_mut().unwrap().remove(k);
    }
    for now in [made["created_at"].as_i64().unwrap(), second] {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        g.run_to(None);
        assert!(g.stopped.is_none(), "{:?}", g.stopped);
        let d = super::super::authority::decide(&mut g, &posted, Some(4), now).unwrap();
        let autos: Vec<(String, Value, String)> = d.action["auto_actions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| (a["type"].as_str().unwrap().to_string(), a["entity"].clone(), a["reason"].as_str().unwrap_or("").to_string()))
            .collect();
        assert_eq!(
            autos,
            vec![
                ("pass".to_string(), json!(1), String::new()),
                ("program_disable".to_string(), json!(2), "Player 4 bought on corporation PRR and is unsecure".to_string())
            ],
            "now {now}"
        );
    }
}

#[test]
fn the_bot_view_names_a_minor_other_as_ruby_does() {
    // rl18xx-next lib/bot_view.rb: player, corporation, company, else "other"; MS and BIG4 are Ruby's Engine::Minor.
    // 10264 after action 34: MS lays track in OR 1.1; later in the round the corporations operate
    let mut g = cut("10264.json", 35);
    let v = super::super::authority::bot_view(&mut g);
    assert_eq!(v["entity"]["id"], "MS", "{v}");
    assert_eq!(v["entity"]["type"], "other", "{v}");
    assert!(v["entity"]["player"].is_u64(), "{v}");
    let mut types = std::collections::BTreeSet::new();
    for at in 35..80 {
        let mut g = cut("10264.json", at);
        let v = super::super::authority::bot_view(&mut g);
        types.insert(v["entity"]["type"].as_str().unwrap_or("").to_string());
    }
    assert!(types.contains("corporation") && types.contains("other") && !types.contains("minor"), "{types:?}");
}

/// A minor a corporation bought (Ruby's BuyCompany: `@game.minors.delete(minor)`, its cash, train and station the
/// buyer's) is gone from the snapshot: `corps[]` has it closed with no president, its former owner's `president` list
/// drops it, as `g1846.minors` does (10264: IC buys BIG4 at 179). At every fixture position after the draft, a minor
/// open in `corps[]` is one `g1846.minors` lists, and a player's `president` list names only open corporations.
#[test]
fn a_bought_minor_is_closed_in_the_snapshot() {
    let before = cut("10264.json", 179);
    let snap = super::view::snapshot(&before, before.current_action_id);
    let big4 = snap["corps"].as_array().unwrap().iter().find(|c| c["sym"] == "BIG4").unwrap().clone();
    assert_eq!(big4["closed"], json!(false), "{big4}");
    assert!(!big4["president"].is_null(), "{big4}");
    let after = cut("10264.json", 180);
    let snap = super::view::snapshot(&after, after.current_action_id);
    let big4 = snap["corps"].as_array().unwrap().iter().find(|c| c["sym"] == "BIG4").unwrap().clone();
    assert_eq!(big4["closed"], json!(true), "{big4}");
    assert!(big4["president"].is_null(), "{big4}");
    assert!(snap["g1846"]["minors"].get("BIG4").is_none(), "{}", snap["g1846"]["minors"]);
    for p in snap["players"].as_array().unwrap() {
        assert!(!p["president"].as_array().unwrap().contains(&json!("BIG4")), "{p}");
    }
    let mut positions = 0;
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() {
            if g.process_next().is_none() {
                continue;
            }
            if super::view::drafting(&g.game) {
                continue;
            }
            positions += 1;
            let snap = super::view::snapshot(&g, g.current_action_id);
            let minors = snap["g1846"]["minors"].as_object().cloned().unwrap_or_default();
            let corps = snap["corps"].as_array().unwrap();
            for c in corps.iter().filter(|c| c["type"] == "minor" && c["closed"] == json!(false)) {
                assert!(minors.contains_key(c["sym"].as_str().unwrap()), "{name} @{}: {c}", g.current_action_id);
            }
            for p in snap["players"].as_array().unwrap() {
                for s in p["president"].as_array().unwrap() {
                    let c = corps.iter().find(|c| &c["sym"] == s).unwrap();
                    assert_eq!(c["closed"], json!(false), "{name} @{}: {p}", g.current_action_id);
                }
            }
        }
    }
    assert!(positions > 3000, "{positions}");
}

/// The lays the rules allow but the treasury can't pay for (`menu::dear_lays`, greyed in the tile picker with the
/// words why, as the 1822 family's; package C's parity: hexes Opal's tile selector rings whose lay the treasury can't
/// pay with a terrain's or border's cost, which Ruby refuses when laid, e.g. 10264 @35: "MS has 40 and cannot spend
/// 60"). At every operating position of the fixtures where the operator may lay: each dear lay is not offered, costs
/// more than the treasury, and is refused when applied now for that reason alone ("... cannot spend ..."); the menu's
/// `tileDear` hexes are never ringed and say why; `dearTileOptions` gives a ringed hex's dear rotations with no
/// action; and the offers are unchanged by asking.
#[test]
fn dear_lays_are_the_rules_lays_the_treasury_cant_pay() {
    use crate::actions::Action;
    use crate::g1846::legal::Move;
    use std::collections::BTreeSet;
    let (mut positions, mut dear_n, mut menus_dear, mut picker_dear) = (0, 0, 0, 0);
    let (mut total_ms, mut worst_ms) = (0.0f64, 0.0f64);
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let ids: Vec<i64> = data["actions"].as_array().unwrap().iter().filter_map(|a| a["id"].as_i64()).collect();
        for id in ids {
            g.run_to(Some(id));
            if g.done() || g.stopped.is_some() {
                break;
            }
            let Some(corp) = g.game.g1846_or_entity() else { continue };
            if !g.game.g1846_tt_actions(&crate::g1846::Ent::Corp(corp.clone())).contains(&"lay_tile") {
                continue;
            }
            positions += 1;
            let cash = g.game.corporations[g.game.corp_idx[corp.as_str()]].cash;
            let lay = |a: &Value| (a["hex"].as_str().unwrap_or("").to_string(), a["tile"].as_str().unwrap_or("").to_string(), a["rotation"].as_u64().unwrap_or(9));
            let own = |a: &Value| a["type"] == "lay_tile" && a["entity"].as_str() == Some(corp.as_str());
            let offered: BTreeSet<_> = super::menu::offers(&mut g).0.iter().filter(|o| own(&o.action)).map(|o| lay(&o.action)).collect();
            let t0 = std::time::Instant::now();
            let dear = super::menu::dear_lays(&mut g);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            (total_ms, worst_ms) = (total_ms + ms, worst_ms.max(ms));
            for d in &dear {
                dear_n += 1;
                let (hex, tile, rot) = lay(d);
                assert!(d["cost"].as_i64().unwrap() > cash as i64, "{name} @{id}: {d}");
                assert!(!offered.contains(&(hex.clone(), tile.clone(), rot)), "{name} @{id}: offered and dear: {d}");
                assert!(d["why"].as_str().is_some_and(|w| w.contains(" has $")), "{name} @{id}: {d}");
                let m = Move::plain(Action::LayTile { entity_id: corp.clone(), hex_id: hex, tile_id: tile, rotation: rot as u8 });
                let mut c = g.game.clone_for_search_without_log();
                let err = c.g1846_apply_move(&m).expect_err("a dear lay applied now");
                assert!(format!("{err:?}").contains("cannot spend"), "{name} @{id}: {d}: {err:?}");
            }
            if let Some(pid) = super::menu_player(&g) {
                let m = super::super::menu::menu(&mut g, pid);
                let ringed: BTreeSet<String> = m["tileHexes"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect();
                for d in m["tileDear"].as_array().into_iter().flatten() {
                    menus_dear += 1;
                    assert!(!ringed.contains(d["hex"].as_str().unwrap()), "{name} @{id}: {d} ringed");
                    assert!(d["why"].as_str().is_some_and(|w| w.contains(" has $")), "{name} @{id}: {d}");
                }
                // (two ringed hexes with dear rotations a position: each call finds the dear lays again)
                for hex in ringed.iter().filter(|h| dear.iter().any(|d| d["hex"] == json!(h))).take(2) {
                    let opts = super::super::menu::dear_tile_options(&mut g, hex, None);
                    for o in opts.as_array().unwrap() {
                        picker_dear += 1;
                        assert!(o["action"].is_null() && o["dear"]["why"].is_string(), "{name} @{id}: {o}");
                        assert!(dear.iter().any(|d| d["hex"] == json!(hex) && d["tile"] == o["tile"] && d["rotation"] == o["rotation"]), "{name} @{id}: {o}");
                    }
                }
            }
            let again: BTreeSet<_> = super::menu::offers(&mut g).0.iter().filter(|o| own(&o.action)).map(|o| lay(&o.action)).collect();
            assert_eq!(offered, again, "{name} @{id}: the offers moved");
        }
    }
    eprintln!("dear lays: {positions} positions, {dear_n} dear lays, {menus_dear} tileDear hexes, {picker_dear} greyed in the picker; dear_lays {:.1} ms a call on average, {worst_ms:.1} ms at worst", total_ms / positions.max(1) as f64);
    assert!(positions > 100 && dear_n > 0 && picker_dear > 0, "{positions} positions, {dear_n} dear lays, {picker_dear} greyed");
}

/// The tile picker's options name each tile's colour (the shared `tile_options` shape).
#[test]
fn tile_options_name_the_tiles_colour() {
    let mut n = 0;
    for (_, data) in fixtures().into_iter().take(4) {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() {
            if g.process_next().is_none() {
                continue;
            }
            let Some(pid) = super::menu_player(&g) else { continue };
            let m = super::super::menu::menu(&mut g, pid);
            for hex in m["tileHexes"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).take(2).collect::<Vec<_>>() {
                let opts = super::super::menu::tile_options(&mut g, &hex, None).unwrap();
                for o in opts.as_array().unwrap() {
                    n += 1;
                    assert!(["yellow", "green", "brown", "gray"].contains(&o["color"].as_str().unwrap_or("")), "{o}");
                }
            }
        }
    }
    assert!(n > 100, "{n}");
}

/// §15, rules 6.2 by default ("To operate, a corporation does all these steps (in order): A. May either issue or
/// redeem shares ... B. May, in any order, lay tiles and/or place one token"): every recorded issue or redemption of
/// the fixtures that came after the corporation's lay, station or run is refused with the rule's words, the hand's
/// `issueTiming` says why, and with `issue_until_dividends` (Ruby's timing) the same move is taken.
#[test]
fn rules_6_2_an_issue_after_step_a_is_refused_and_the_variant_takes_it() {
    let mut refused = 0;
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let r = super::super::authority::corpus_check(&mut g);
        for x in r["refused"].as_array().unwrap() {
            let t = x["action"]["type"].as_str().unwrap_or("");
            if matches!(t, "sell_shares" | "buy_shares") && x["action"]["entity_type"] == "corporation" {
                assert!(x["error"].as_str().unwrap().contains("1846 rules 6.2"), "{name}: {x}");
                refused += 1;
            }
        }
    }
    assert!(refused > 20, "{refused}");
    // 10264 @43: GT issues after its lay -- the menu has no issue and says why; Ruby's timing offers it
    let (_, data) = fixtures().into_iter().find(|(n, _)| n == "10264.json").unwrap();
    let posted_at = data["actions"].as_array().unwrap().iter().find(|a| a["id"] == 43).unwrap().clone();
    for until in [false, true] {
        let mut d = if until { rubys_timing(data.clone()) } else { data.clone() };
        let acts: Vec<Value> = d["actions"].as_array().unwrap().iter().filter(|a| a["id"].as_i64().unwrap() < 43).cloned().collect();
        d["actions"] = json!(acts);
        let mut g = SiteGame::load(&d).unwrap();
        g.site_log = false;
        g.run_to(None);
        let pid = super::menu_player(&g).unwrap();
        let m = super::super::menu::menu(&mut g, pid);
        let mut posted = posted_at.clone();
        for f in ["id", "created_at", "user", "auto_actions"] {
            posted.as_object_mut().unwrap().remove(f);
        }
        let got = super::super::authority::check(&mut g, &posted);
        if until {
            assert!(m["issue"].as_array().is_some_and(|x| !x.is_empty()), "{m}");
            assert_eq!(m["issueTiming"]["rule"], "until_dividends", "{m}");
            assert!(got.is_ok(), "{got:?}");
        } else {
            assert!(m.get("issue").is_none(), "{m}");
            assert_eq!(m["issueTiming"]["closed"], true, "{m}");
            assert!(m["issueTiming"]["words"].as_str().unwrap().contains("1846 rules 6.2"), "{m}");
            assert!(got.unwrap_err().contains("1846 rules 6.2"));
        }
    }
}

/// The view's `ic` (docs/SITE_ENGINE_RS_1846.md §16), Ruby's `hex.tile.icons.map(&:name)`, at every position of the
/// fixtures: on the map's tile the engine's icons of the hex (`G46State.icons`), on a laid tile its sticky ones only
/// (Ruby's `Hex#lay`: IC's `ic` icons stay on the map's tile), in Ruby's order; and two openings as Ruby (Opal) has
/// them (the site's `test/rust/specs.cjs` checks every hex at every 5th action against Ruby's tile).
#[test]
fn the_view_sends_each_hexs_icons_as_rubys_tile_has_them() {
    let sticky = |hex: &str, name: &str| -> bool {
        let fam = crate::title::g1846::FAMILY.hex_dsl_all;
        let dsl = fam.iter().find(|(c, _, _)| *c == hex).map_or("", |(_, d, _)| *d);
        super::view::dsl_icons_sticky(dsl).iter().any(|(n, s)| n == name && *s)
    };
    let (mut positions, mut laid_with_icons, mut pre_with_icons) = (0, 0, 0);
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&rubys_timing(data)).unwrap();
        g.site_log = false;
        loop {
            positions += 1;
            let hexes = super::view::hex_states(&g);
            for (hi, h) in g.game.hexes.iter().enumerate() {
                let ic: Vec<String> = hexes[&h.id]["ic"].as_array().map(|v| v.iter().map(|x| x.as_str().unwrap().to_string()).collect()).unwrap_or_default();
                assert_eq!(hexes[&h.id].get("ic").is_some(), !ic.is_empty(), "{name} {}: an empty `ic` is left out", h.id);
                assert_eq!(ic, super::view::tile_icons(&g.game, hi));
                let left = g.game.g46().icons.get(&h.id).cloned().unwrap_or_default();
                if crate::g1846::track::tile_laid(&h.tile) {
                    let want: Vec<String> = left.iter().filter(|n| sticky(&h.id, n)).cloned().collect();
                    assert_eq!(ic, want, "{name} @{} {} (laid {})", g.current_action_id, h.id, h.tile.id);
                    assert!(!ic.iter().any(|n| n == "ic"), "{name} {}", h.id);
                    laid_with_icons += usize::from(!ic.is_empty());
                } else {
                    assert_eq!(ic, left, "{name} @{} {}", g.current_action_id, h.id);
                    pre_with_icons += usize::from(!ic.is_empty());
                }
            }
            if g.done() {
                break;
            }
            while !g.done() && g.process_next().is_none() {}
        }
        assert!(g.stopped.is_none(), "{name}: {:?}", g.stopped);
    }
    eprintln!("ic: {positions} positions, hex positions with icons: {pre_with_icons} on the map's tile, {laid_with_icons} on a laid tile");
    assert!(laid_with_icons > 100 && pre_with_icons > 1000, "{laid_with_icons} {pre_with_icons}");
    // 10264's opening (Ruby's, Opal's setup): the Lake Shore Line and the Steamboat in play, Little Miami removed --
    // D14 keeps its port and the LSL's icon, G13 has none, IC's hexes their `ic`
    let (_, data) = fixtures().into_iter().find(|(n, _)| n == "10264.json").unwrap();
    let g = SiteGame::load(&data).unwrap();
    let hexes = super::view::hex_states(&g);
    assert_eq!(hexes["D14"]["ic"], json!(["port", "lsl"]), "{}", hexes["D14"]);
    assert!(hexes["G13"].get("ic").is_none(), "{}", hexes["G13"]);
    assert_eq!(hexes["E5"]["ic"], json!(["ic"]));
    assert_eq!(hexes["I1"]["ic"], json!(["port", "meat", "20"]));
}
