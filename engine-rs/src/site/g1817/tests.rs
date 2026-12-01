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

/// A fixture cut just before action `at` (the stored game the server holds there), replayed.
fn cut(name: &str, at: i64) -> SiteGame {
    let (_, mut data) = fixtures().into_iter().find(|(n, _)| n == name).unwrap();
    let acts: Vec<Value> = data["actions"].as_array().unwrap().iter().filter(|a| a["id"].as_i64().unwrap() < at).cloned().collect();
    data["actions"] = json!(acts);
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    assert!(g.stopped.is_none());
    g
}

#[test]
fn an_integer_choice_is_stored_as_a_number() {
    // 15528 @304: the auction's winner chooses J's size (2 or 5 shares); a page may post the size as a string
    let mut g = cut("15528.json", 304);
    let stored = super::super::authority::check(&mut g, &json!({"type": "choose", "entity": 655, "entity_type": "player", "choice": "5"})).unwrap();
    assert_eq!(stored["choice"], json!(5));
    let stored = super::super::authority::check(&mut g, &json!({"type": "choose", "entity": 655, "entity_type": "player", "choice": 2})).unwrap();
    assert_eq!(stored["choice"], json!(2));
    let e = super::super::authority::check(&mut g, &json!({"type": "choose", "entity": 655, "entity_type": "player", "choice": 10})).unwrap_err();
    assert!(e.starts_with("refused:"), "{e}");
    // and the menu offers the sizes with what each needs
    let m = super::super::menu::menu(&mut g, 655);
    let sizes: Vec<i64> = m["sizeChoice"]["options"].as_array().unwrap().iter().map(|o| o["size"].as_i64().unwrap()).collect();
    assert_eq!(sizes, [2, 5]);
    assert_eq!(m["sizeChoice"]["options"][1]["action"]["choice"], json!(5));
}

#[test]
fn moves_out_of_turn_are_offered_and_accepted() {
    // 15528 @266: A&S converted; its president buys first, but Ruby's PostConversion takes any player's buy
    let mut g = cut("15528.json", 266);
    assert_eq!(super::active_players(&g), vec![5159]);
    let m = super::super::menu::menu(&mut g, 655);
    let oot = m["outOfTurn"].as_array().unwrap();
    assert!(oot.iter().any(|x| x["type"] == "buy_shares"), "{m}");
    let posted = json!({"type": "buy_shares", "entity": 655, "entity_type": "player", "shares": ["A&S_1"], "percent": 20});
    let (stored, _) = g.act(&posted).unwrap();
    assert_eq!(stored["type"], "buy_shares");
    assert_eq!(stored["entity"], json!(655));
}

#[test]
fn a_ruby_dead_end_is_refused_with_the_printed_rules_words() {
    // 15528 @302: a stock round; H was started in SR1. Ruby opens an auction on it and raises at the win
    let mut g = cut("15528.json", 302);
    let pid = super::menu_player(&g).unwrap();
    let e = super::super::authority::check(&mut g, &json!({"type": "bid", "entity": pid, "entity_type": "player", "corporation": "H", "price": 200})).unwrap_err();
    assert!(e.contains("cannot be parred"), "{e}");
}

#[test]
fn recorded_moves_and_programs_match_the_authority() {
    // every recorded move of the fixture with programs (share pass, merger pass) through the authority, Rust's auto
    // actions against the recorded ones; runs other than the router's are refused (the site's rule)
    let (_, data) = fixtures().into_iter().find(|(n, _)| n == "1817_game_end_bankrupt.json").unwrap();
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    let r = super::super::authority::corpus_check(&mut g);
    assert_eq!(r["autos"]["checked"], r["autos"]["equal"], "{}", r["autos"]);
    assert!(r["autos"]["checked"].as_u64().unwrap() >= 50);
    for x in r["refused"].as_array().unwrap() {
        assert_eq!(x["action"]["type"], "run_routes", "{x}");
    }
}

#[test]
fn cross_player_deals_are_accepted_but_not_offered() {
    // the first fixture position where Ruby's set has a deal the site leaves out: the menu names it, the authority
    // takes it (an Opal page or a bot may post it)
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() {
            if !g.finished() {
                if let Some(pid) = super::menu_player(&g) {
                    let m = super::super::menu::menu(&mut g, pid);
                    if m.get("othersLeftOut").is_some() {
                        let own = super::menu::offers(&mut g, crate::title::CrossPlayerPolicy::RESTRICTED);
                        let all = super::menu::offers(&mut g, crate::title::CrossPlayerPolicy::RULES);
                        let deal = all.into_iter().find(|o| !own.iter().any(|x| x.action == o.action)).unwrap();
                        let mut a = deal.action.clone();
                        if let Some(r) = deal.m.price {
                            a["price"] = json!(r.lo);
                        }
                        assert!(!m["moves"].as_array().unwrap().iter().any(|x| x["action"] == deal.action), "{name}");
                        let stored = super::super::authority::check(&mut g, &a).unwrap_or_else(|e| panic!("{name}: {e}"));
                        assert_eq!(stored["type"], a["type"]);
                        return;
                    }
                }
            }
            g.process_next();
        }
    }
    panic!("no fixture position with a cross-player deal");
}

#[test]
fn passes_say_what_they_cost() {
    // somewhere in the fixtures a pass pays interest or liquidates: the menu says so before the move
    let mut seen = std::collections::BTreeSet::new();
    for (_, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        while !g.done() {
            if !g.finished() {
                if let Some(pid) = super::menu_player(&g) {
                    let m = super::super::menu::menu(&mut g, pid);
                    if let Some(c) = m.pointer("/pass/consequence") {
                        let w = c["words"].as_str().unwrap().to_string();
                        seen.insert(if w.contains("liquidated") { "liquidated" } else if w.contains("loan") { "loans" } else { "interest" });
                    }
                }
            }
            g.process_next();
        }
    }
    assert!(seen.contains("interest"), "{seen:?}");
}

#[test]
fn a_bankrupt_presidents_corporation_is_offered_to_every_player() {
    // a generated game (Ruby's set, seed 4027): player 5 goes bankrupt in a cash crisis in H's operating turn (@133);
    // H, without a president, finishes its turn: Ruby's `active_players` is every player not bankrupt, and so are the
    // site's menus
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("site/fixtures/g1817_gen/gen-1817-4027-140.json");
    let mut data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let acts: Vec<Value> = data["actions"].as_array().unwrap().iter().filter(|a| a["id"].as_i64().unwrap() < 135).cloned().collect();
    data["actions"] = json!(acts);
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    assert_eq!(super::active(&g.game).map(|(_, _, e)| e), Some(crate::g1817::Ent::Corp("H".into())));
    assert_eq!(super::menu_players(&g), vec![2, 3, 4, 1]);
    for pid in [1, 2, 3, 4] {
        let m = super::super::menu::menu(&mut g, pid);
        assert!(m["moves"].as_array().is_some_and(|v| v.iter().any(|x| x["type"] == "lay_tile")), "{pid}");
    }
    assert!(super::super::menu::menu(&mut g, 5).is_null());
    let (stored, _) = g.act(&json!({"type": "pass", "entity": "H", "entity_type": "corporation", "user": 3})).unwrap();
    assert_eq!(stored["type"], "pass");
}

/// The board's tile keys (Snapshot `hexes[h].k`): a laid tile is drawn by its supply name ("6@2", the title pack's
/// key), a hex not yet laid on by its own preprinted drawing ("B5@0"), as the site's Opal snapshot names them.
#[test]
fn laid_tiles_are_keyed_by_their_supply_name() {
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap_or_else(|e| panic!("{name}: {e}"));
        g.run_to(None);
        let view = super::super::view::snapshot(&g, 0);
        let mut laid = 0;
        for h in &g.game.hexes {
            let k = view["hexes"][&h.id]["k"].as_str().unwrap_or_else(|| panic!("{name}: {} has no key", h.id)).to_string();
            let want = if crate::g1817::track::tile_laid(&h.tile) {
                laid += 1;
                format!("{}@{}", h.tile.id.rsplit_once('-').map_or(h.tile.name.as_str(), |x| x.0), h.tile.rotation)
            } else {
                format!("{}@{}", super::super::json::tile_name(&h.tile.name).unwrap_or(&h.id), h.tile.rotation)
            };
            assert_eq!(k, want, "{name}: {}", h.id);
            assert!(!crate::g1817::track::tile_laid(&h.tile) || !k.starts_with(&format!("{}@", h.id)), "{name}: {} drawn as its preprinted tile", h.id);
        }
        assert!(laid > 20, "{name}: {laid} tiles laid");
    }
}

/// The key after actions the engine doesn't process, as Ruby's (rl18xx-next `lib/engine_shadow.rb`, the twin): Ruby's
/// round processes every action, so a game ended by hand keeps the priority deal of the round it ended in, and a
/// message, a log line, a program or the manual end in an operating round sets `@cash_crisis_player` to the operator's
/// president (`G1817::Round::Operating#after_process`).
#[test]
fn the_key_after_actions_the_engine_does_not_process() {
    // 20758 ends by hand (370) in a stock round: Ruby's priority deal goes to the player after the last to act
    let (_, data) = fixtures().into_iter().find(|(n, _)| n == "20758.json").unwrap();
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g.run_to(None);
    assert!(g.finished());
    let last = data["actions"].as_array().unwrap().last().cloned();
    assert_eq!(last.as_ref().unwrap()["type"], "end_game");
    let k = super::key::key(&mut g, last.as_ref());
    assert_eq!(k["priority"], json!(5472), "{}", k["priority"]);
    // 15528: the first operating-round position whose operator's president isn't the cash crisis's start (a new
    // operating round starts with none); a chat message there makes it the president, as Ruby's after_process
    let (_, data) = fixtures().into_iter().find(|(n, _)| n == "15528.json").unwrap();
    let acts = data["actions"].as_array().unwrap().clone();
    let mut at = None;
    {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        for a in &acts {
            g.run_to(Some(a["id"].as_i64().unwrap()));
            let game = &g.game;
            if let Some(corp) = game.g1817_or_entity() {
                let president = game.g1817_corp_player(&corp);
                if president.is_some() && game.or17().cash_crisis_player != president {
                    at = Some((a["id"].as_i64().unwrap(), president.unwrap()));
                    break;
                }
            }
        }
    }
    let (id, president) = at.expect("an operating round's start");
    let mut g = cut("15528.json", id + 1);
    let before = super::key::key(&mut g, None);
    assert_ne!(before["cash_crisis"], json!(president));
    g.append(&json!({"type": "message", "entity": president, "entity_type": "player", "message": "hi", "id": id + 1})).unwrap();
    let after = super::key::key(&mut g, None);
    assert_eq!(after["cash_crisis"], json!(president), "after a message at {}", id + 1);
}

/// Who acts once a game is over (set_game_state's `acting`, the bot view's) and the priority deal then, as Ruby's: its
/// Message step blocks once the game is over and names the round's player at its index (an acquisition round's, a
/// stock round's), else the active step's entity's player (rl18xx-next's authority_replay found the first two).
#[test]
fn a_finished_games_acting_and_priority_are_rubys() {
    // (Ruby's active_players_id and priority_deal_player at each fixture's end)
    let want = [
        ("15528.json", 1594, 1594),
        ("16281.json", 289, 524),
        ("16852.json", 642, 642),
        ("1817_game_end_bankrupt.json", 4738, 4738),
        ("20758.json", 4227, 5472),
    ];
    for (name, data) in fixtures() {
        let (_, acting, priority) = want.iter().find(|w| w.0 == name).unwrap();
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        g.run_to(None);
        assert!(g.finished(), "{name}");
        assert_eq!(super::finished_acting(&g), vec![*acting], "{name}: acting");
        assert_eq!(super::key::priority(&g), Some(*priority), "{name}: priority");
        assert_eq!(super::super::authority::bot_view(&mut g)["acting"], json!([acting]), "{name}: the bot view");
    }
}

/// A corporation's home station, placed as its auction opens while other players may still bid (no president yet):
/// Ruby's `active_players` is every player not bankrupt, and so is the shadow key's `acting` (Ruby's check unchanged);
/// the site's menu gives the move to the player who opened the auction, and the server's `acting` (the authority's
/// state) and the snapshot's `activePlayers` say so, so nobody else is told it is their turn with an empty hand (the
/// verification: game 23 @28). The authority still takes the move from any player, as Ruby does. (An auction that its
/// opening bid wins at once has its president already: Ruby names the winner, as the site does.)
#[test]
fn a_new_corporations_home_station_is_the_openers_turn() {
    let mut homes = 0;
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let mut positions = 0;
        while !g.done() {
            let Some(step) = g.process_next() else { continue };
            if g.finished() {
                continue;
            }
            positions += 1;
            let key = super::super::shadow::key_now(&mut g);
            let state = super::super::authority::state(&mut g, &key);
            let Some(site) = super::site_acting(&g) else {
                assert_eq!(state["acting"], key["acting"], "{name} @{}", step.action_id);
                continue;
            };
            homes += 1;
            let at = format!("{name} @{}", step.action_id);
            assert_eq!(super::active(&g.game).map(|(_, s, _)| s), Some(crate::g1817::Step::HomeToken), "{at}");
            let all = super::active_players(&g);
            assert!(all.len() > 1, "{at}");
            assert_eq!(key["acting"], json!(all), "{at}: the key keeps Ruby's");
            assert_eq!(site, super::menu_players(&g), "{at}");
            assert_eq!(site.len(), 1, "{at}");
            assert_eq!(state["acting"], json!(site), "{at}");
            assert_eq!(super::super::view::snapshot(&g, step.action_id)["activePlayers"], json!(site), "{at}");
            let opener = site[0];
            assert!(super::super::menu::menu(&mut g, opener)["homeToken"].is_object(), "{at}");
            for pid in all.iter().copied().filter(|p| *p != opener) {
                let m = super::super::menu::menu(&mut g, pid);
                assert!(m.is_null() || m["homeToken"].is_null(), "{at}: {pid} {m}");
            }
            // any player's post of it is Ruby's and the authority's: the home station of the menu's first city
            let m = super::super::menu::menu(&mut g, opener);
            let place = m["tokens"][0]["action"].clone();
            assert!(super::super::authority::check(&mut g, &place).is_ok(), "{at}: {place}");
        }
        assert!(g.stopped.is_none(), "{name}");
        eprintln!("{name}: {positions} positions");
    }
    assert!(homes > 0, "no new corporation's home station with its auction still open");
    eprintln!("{homes} home stations of an open auction");
}

fn new_table(n: usize, rules: Value) -> SiteGame {
    let data = json!({"id": 1, "title": "1817", "players": (1..=n).map(|i| json!({"id": i, "name": format!("P{i}")})).collect::<Vec<_>>(),
                      "settings": {"optional_rules": rules, "seed": 7}, "actions": []});
    let mut g = SiteGame::load(&data).unwrap();
    g.site_log = false;
    g
}

/// §14, rules 4.2 as the optional rule `capped_private_bids` ("No bid may be negative or exceed the face value of the
/// private company"): the hand's bids stop at the face value and say so, a bid above it is refused with the rule's
/// words; without it (the default, Ruby's no cap) the hand goes up to the bidder's cash.
#[test]
fn rules_4_2_capped_private_bids_in_the_hand_and_the_authority() {
    for capped in [false, true] {
        let mut g = new_table(3, if capped { json!(["capped_private_bids"]) } else { json!([]) });
        let m = super::super::menu::menu(&mut g, 1);
        let lots = m["auction"].as_array().unwrap();
        assert!(!lots.is_empty(), "{m}");
        for lot in lots {
            let (value, max) = (lot["value"].as_i64().unwrap(), lot["maxBid"].as_i64().unwrap());
            if capped {
                assert!(max <= value && lot["cap"] == json!(value), "{lot}");
            } else {
                assert!(max > value && lot["cap"].is_null(), "{lot}");
            }
        }
        assert_eq!(m.get("bidCap").is_some(), capped, "{m}");
        let lot = &lots[0];
        let over = lot["value"].as_i64().unwrap() + 5;
        let posted = json!({"type": "bid", "entity": 1, "entity_type": "player", "company": lot["sym"], "price": over});
        let got = super::super::authority::check(&mut g, &posted);
        if capped {
            assert!(got.unwrap_err().contains("1817 rules 4.2"));
        } else {
            assert!(got.is_ok(), "{got:?}");
        }
        let snap = super::view::snapshot(&g, g.current_action_id);
        assert_eq!(snap["g1817"]["options"]["cappedPrivateBids"], json!(capped), "{}", snap["g1817"]["options"]);
    }
}

/// §14, rules 7.4 ("If the player has sold all the shares possible, and still can't make payment, he is bankrupt")
/// and 7.1 ("The presidents of both companies in a merger must agree to the merger"): at every fixture position where
/// a player in a cash crisis could still cover the debt by selling, a posted bankruptcy is refused with 7.4's words;
/// at every merger round position where another president's corporation is mergeable, a posted merger with it is
/// refused with 7.1's words. (Ruby takes both; the recorded games replay.)
#[test]
fn rules_7_4_and_7_1_refusals_in_the_authority() {
    let (mut bankrupt, mut merge) = (0, 0);
    for (name, data) in fixtures() {
        let mut g = SiteGame::load(&data).unwrap();
        g.site_log = false;
        let mut n = 0;
        while !g.done() && n < 4000 {
            let game = &g.game;
            if let Some(pid) = game.g1817_crisis_player() {
                if game.g1817_crisis_sales_cover(pid) && bankrupt < 5 {
                    let posted = json!({"type": "bankrupt", "entity": pid - g.seat_offset, "entity_type": "player"});
                    let e = super::super::authority::check(&mut g.clone(), &posted).unwrap_err();
                    assert!(e.contains("1817 rules 7.4"), "{name}: {e}");
                    bankrupt += 1;
                }
            }
            let game = &g.game;
            if let Some(bi) = game.g1817_active_step() {
                if game.r17().steps[bi] == crate::g1817::Step::Conversion && merge < 5 {
                    if let Some(crate::g1817::Ent::Corp(corp)) = game.g1817_step_current_entity(bi) {
                        let pres = game.g1817_corp_owner(&corp);
                        if let Some(t) = game.g1817_mergeable(&corp).into_iter().find(|t| game.g1817_corp_owner(t) != pres) {
                            let posted = json!({"type": "merge", "entity": corp, "entity_type": "corporation", "corporation": t});
                            let e = super::super::authority::check(&mut g.clone(), &posted).unwrap_err();
                            assert!(e.contains("1817 rules 7.1"), "{name}: {e}");
                            merge += 1;
                        }
                    }
                }
            }
            g.process_next();
            n += 1;
        }
    }
    eprintln!("refused: bankruptcies while sales cover {bankrupt}, mergers with another president {merge}");
    assert!(bankrupt + merge > 0, "no such position in the fixtures");
}
