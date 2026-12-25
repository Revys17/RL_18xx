//! The 1822 family's log lines against Ruby's (docs/SITE_ENGINE_RS_1822.md §9.10): each beat the site layer writes in
//! Ruby's words and order, at the position Ruby writes it, on the site's fixtures and dev games (players renamed).

use super::super::game::SiteGame;
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let p = format!("{}/site/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap()
}

/// Every step's log lines of a game: (action id, lines), the start's as id 0.
fn steps(data: &Value) -> Vec<(i64, Vec<String>)> {
    let mut g = SiteGame::load(data).unwrap();
    let mut out = vec![(0, g.start_log.clone())];
    while !g.done() {
        if let Some(s) = g.process_next() {
            out.push((s.action_id, s.log));
        }
    }
    out
}

/// The lines one action wrote.
fn at(steps: &[(i64, Vec<String>)], id: i64) -> Vec<String> {
    steps.iter().find(|s| s.0 == id).map(|s| s.1.clone()).unwrap_or_else(|| panic!("no step {id}"))
}

/// Debugging aid: every step's lines of each game in LOG_DUMP_IN (a dir of game JSON) to LOG_DUMP_OUT/<file>
/// ({steps: [{actionId, log}]}), for the comparison against Opal's / MRI's lines.
#[test]
#[ignore]
fn log_dump() {
    let dir = std::env::var("LOG_DUMP_IN").unwrap();
    let out = std::env::var("LOG_DUMP_OUT").unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    files.sort();
    for f in files {
        let data: Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let Ok(mut g) = SiteGame::load(&data) else { continue };
        let mut st = vec![json!({"actionId": 0, "log": g.start_log.clone()})];
        while !g.done() {
            if let Some(s) = g.process_next() {
                st.push(json!({"actionId": s.action_id, "log": s.log}));
            }
        }
        let name = f.file_name().unwrap().to_str().unwrap().to_string();
        std::fs::write(format!("{out}/{name}"), json!({"steps": st, "stopped": g.stopped.as_ref().map(|s| s.action_id)}).to_string()).unwrap();
    }
}


/// The lines of the given steps of a fixture (`g1822/<name>` or `g1822_cases/<name>`).
fn lines_at(name: &str, ids: &[i64]) -> Vec<Vec<String>> {
    let st = steps(&fixture(name));
    ids.iter().map(|id| at(&st, *id)).collect()
}

fn owned(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// (a) 1822PNW's Merger round: a minor that has just merged is passed over silently (Round#skip_steps skips a closed
/// entity without `log_skip`), so after ORNC's merge of 18 and 16 the skipped minors are 10, 12, 11 and 2, not 16.
#[test]
fn a_merged_minor_is_not_logged_as_skipped() {
    let got = lines_at("g1822/1822PNW_165580", &[410]);
    assert_eq!(
        got[0],
        owned(&[
            "ORNC replaces the 18 token in O8",
            "ORNC moves one token from exchange to available",
            "10 has no valid companies to merge with and is skipped",
            "12 has no valid companies to merge with and is skipped",
            "11 has no valid companies to merge with and is skipped",
            "2 has no valid companies to merge with and is skipped",
            "-- Stock Round 5 --",
        ])
    );
}

/// (b) 1822PNW's portage fee (G1822PNW::Step::Dividend#process_dividend): the portage owner's line before the run's
/// payout, here inside a minor's run (its automatic dividend).
#[test]
fn a_portage_fee_is_logged_before_the_payout() {
    let got = lines_at("g1822/1822PNW_165580", &[475]);
    assert_eq!(
        got[0],
        owned(&[
            "11 runs a 2 train for $60: J5-O8 (-$20 Portage) ",
            "ORNC receives $20 usage fee for portage tiles",
            "11 runs for $60 and pays half",
            "11 withholds $30",
            "11 pays out $30 = $15 per share ($30 to Player 1)",
            "11's share price moves right from $75 to $80",
        ])
    );
}

/// (c) P16, P18 and P19 lay as themselves (G1822PNW::Step::SpecialTrack's `lay_tile(action)`: the company is the
/// spender), not as their owner "18 (P16)".
#[test]
fn portage_boom_town_and_coal_lays_name_the_company() {
    let got = lines_at("g1822/1822PNW_165580", &[280, 617, 815]);
    assert_eq!(got[0], owned(&["P16-Pacific Portage Company (Special Tile Placement) lays tile #PNW2 with rotation 0 on N9"]));
    assert_eq!(
        got[1],
        owned(&[
            "P18-Boom Town (Special Tile Upgrade) lays tile #PNW3 with rotation 0 on J11",
            "P18-Boom Town (Special Tile Upgrade) closes",
            "6 skips place a token",
        ])
    );
    assert_eq!(got[2], owned(&["P19-Rockport Coal Mine (Special Tile Placement) lays tile #PNW4 with rotation 1 on M14"]));
}

/// (d) P20 (Backroom Negotiations) acquired: Ruby only closes it (no "acquires ... from" line).
#[test]
fn p20_only_closes() {
    let got = lines_at("g1822/1822PNW_179700", &[194]);
    assert_eq!(got[0], owned(&["P20-Backroom Negotiations (Minor Status Upgrade) closes"]));
}

/// (e) P21's exchange token (G1822PNW#company_made_choice_p21): the token's line, then the company closes.
#[test]
fn p21_exchange_token_is_logged() {
    let got = lines_at("g1822/1822PNW_179700", &[1136]);
    assert_eq!(got[0], owned(&["ORNC moves one token from exchange to available", "P21-Credit Mobilier (Move Card/Exchange Token) closes"]));
}

/// (f) G1822::Step::MinorAcquisition's last choice, family-wide: the payment (the owner's name, or a bid-box minor's or
/// a regional's price to the bank), "X acquired Y receiving ..." and the minor's close. An Array interpolated into
/// the line is written as the Opal page writes it (`trains (2)`, `a token on hex A7`).
#[test]
fn a_minor_acquisition_is_logged_as_ruby_does() {
    // 1822: two shares and money from MR
    assert_eq!(
        lines_at("g1822/1822_33845", &[591])[0],
        owned(&["Player 4 receives 2 shares and £40 from MR", "MR acquired 24 receiving £55, trains (2), one token from exchange to available", "24 closes"])
    );
    // 1822CA: the minor's token replaced by the major's
    assert_eq!(
        lines_at("g1822/1822CA_3", &[391])[0],
        owned(&["Player 2 receives 2 shares from PGE", "PGE acquired 30 receiving $30, trains (2), a token on hex A7", "30 closes"])
    );
    // 1822CA, :9301's game 1372 @1655: one share, the owner paid
    assert_eq!(
        lines_at("g1822_cases/acquisition_1372", &[1655])[0],
        owned(&["Player 1 receives 1 share and $240 from CNoR", "CNoR acquired 8 receiving $320, trains (3), a token on hex AE15", "8 closes"])
    );
    // 1822PNW, :9301's game 1384: GNR acquires minor 19; CPR a bid-box minor; NP the regional railway C (from the bank)
    let got = lines_at("g1822_cases/acquisitions_1384", &[1310, 1472, 1505]);
    assert_eq!(got[0], owned(&["Player 1 receives 2 shares and $80 from GNR", "GNR acquired 19 receiving $105, trains (6), one token from exchange to available", "19 closes"]));
    assert_eq!(got[1], owned(&["CPR pays $200 to the bank", "CPR acquired 3 receiving a token on hex D11", "3 closes"]));
    assert_eq!(got[2], owned(&["NP pays $200 to the bank", "NP acquired C receiving a token on hex O10", "C closes"]));
    // 1822PNW: a regional where the major already has a station, the owner paying the difference
    assert_eq!(
        lines_at("g1822/1822PNW_mill_ski_coal", &[539])[0],
        owned(&[
            "Player 2 receives 2 shares and pay $20 to GNR",
            "GNR acquired B receiving one token from exchange to available since GNR cant have 2 tokens in the same city",
            "B closes",
        ])
    );
}

/// An Array interpolated into a line is written as the Opal page writes it (Opal's `Array#to_s`, `join(",")`), what
/// 18xx.games' players read: a merge's "trains (2,L)" (G1822PNW#transfer_posessions) and an acquisition's
/// "trains (LP,6)" -- not the server's MRI `trains (["2", "L"])` (§9.10).
#[test]
fn arrays_in_a_line_are_written_as_the_opal_page_writes_them() {
    assert_eq!(
        lines_at("g1822/1822PNW_165580", &[407])[0],
        owned(&[
            "18 and 16 merge into ORNC",
            "ORNC receives $25, companies (P16-Pacific Portage Company (Special Tile Placement)), trains (2,L) from 18",
            "ORNC receives $30, trains (2) from 16",
        ])
    );
    assert_eq!(
        &lines_at("g1822/1822_33845", &[1492])[0][..3],
        &owned(&["Player 4 receives £400 from NER", "NER acquired 19 receiving trains (LP,6), one token from exchange to available", "19 closes"])[..]
    );
}

/// The operating beats around them (§9.10): the stock round's end (the bid boxes, the minors' presidents, the new
/// player order with each player's cash before the companies' revenue, the companies' revenue, who operates and its
/// home station), a minor's run (its dividend, its steps skipped, the next operator), a concession's par, a type's
/// rust with the depot's and the removed cards, the bank breaking and a dividend's steps.
#[test]
fn the_operating_beats_are_rubys() {
    let got = lines_at("g1822/1822_33845", &[119, 124, 296, 547, 1589]);
    assert_eq!(&got[0][..2], &owned(&["Player 1 passes", "Player 1 wins the bid CONCESSION: LNWR for £120"])[..]);
    assert_eq!(
        &got[0][6..10],
        &owned(&["Player 2 pars 15 at £50", "Player 2 buys a 100% share of 15 from the Treasury for £100", "Player 2 becomes the president of 15", "15 floats"])[..]
    );
    assert_eq!(
        &got[0][25..],
        &owned(&[
            "-- New player order: Player 3 (£390), Player 2 (£315), Player 4 (£270), Player 1 (£180)",
            "-- Operating Round 1.1 (of 1) --",
            "Player 3 collects £10 from P12-L&SR (Extra Tile Lay)",
            "Player 4 collects £10 from CONCESSION: MR",
            "Player 1 collects £5 from P1-BEC (5-Train)",
            "Player 1 collects £10 from CONCESSION: LNWR",
            "Player 1 collects £10 from P18-C&HPR (Station Swap)",
            "Player 2 operates 15",
            "15 places a token on M38",
        ])[..]
    );
    assert_eq!(
        got[1],
        owned(&[
            "15 runs a L train for £40: M38",
            "15 runs for £40 and pays half",
            "15 withholds £20",
            "15 pays out £20 = £10 per share (£20 to Player 2)",
            "15's share price moves right from £50 to £60",
            "15 skips buy trains",
            "Player 4 operates 24",
            "24 places a token on D35",
        ])
    );
    assert_eq!(
        got[2],
        owned(&[
            "Player 2 pars LBSCR at £100",
            "Player 2 exchanges CONCESSION: LBSCR and £100 for a 20% share of LBSCR from the Treasury",
            "Player 2 becomes the president of LBSCR",
            "LBSCR floats",
            "Player 2 declines to sell shares",
        ])
    );
    assert_eq!(
        got[3],
        owned(&[
            "LNWR buys a 3 train for £200 from The Depot",
            "-- Phase 3 (Operating Rounds: 2 | Train Limit: minor: 2, major: 4 | Available Tiles: Yellow, Green) --",
            "-- Event: L trains rust (6 x1, The Depot x10, 7 x1) --",
        ])
    );
    assert_eq!(
        got[4],
        owned(&[
            "MR earns subsidy of £80",
            "-- The bank has broken --",
            "MR pays out £810 = £81 per share (£486 to Player 4, £243 to Player 1, £81 to Player 2)",
            "MR's share price moves right from £360 to £450 (2 steps)",
            "MR automatically skips buy trains because it has no room for more trains",
            "MR skips acquire a minor",
            "MR skips issue or redeem shares",
            "Player 3 operates NBR",
            "NBR skips acquire private companies",
        ])
    );
}

/// StaticInfo's map layout: Ruby's LAYOUT, the family's flat, 1822PNW's pointy.
#[test]
fn static_info_names_each_titles_layout() {
    for (name, want) in [("g1822/1822_33845", "flat"), ("g1822/1822CA_1", "flat"), ("g1822/1822PNW_165580", "pointy")] {
        let g = SiteGame::load(&fixture(name)).unwrap();
        assert_eq!(super::view::static_info(&g)["layout"], json!(want), "{name}");
    }
}
