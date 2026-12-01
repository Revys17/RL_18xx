//! 1871 foundation tests: construction at 3 and 4 players, the setup's
//! entities (Ruby's `@companies`, the P companies, the piles, the Union
//! Bank's shares, the PEIR's tokens, the tranches), auctions played to the
//! first stock round, refused actions changing nothing, the optional rules'
//! names.

use std::collections::HashMap;

use crate::actions::Action;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::shares::ub_id;
use super::{Ent, RoundKind};

fn game(n: u32, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=n).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("P{i}"))).collect();
    BaseGame::build_seeded(
        data::TITLE,
        ids,
        names,
        rules.iter().map(|s| s.to_string()).collect(),
        Some(seed),
    )
}

fn cur(g: &BaseGame) -> u32 {
    match g.g1871_round_entity() {
        Some(Ent::Player(p)) => p,
        e => panic!("no player entity: {e:?}"),
    }
}

/// Play the auction with a fixed policy: offer the pile's first company;
/// the first bidder bids the minimum when `bid` and it can, everyone else
/// passes. Returns the number of actions taken.
fn play_auction(g: &mut BaseGame, bid: bool) -> usize {
    let mut n = 0;
    while g.r71().kind == RoundKind::Auction {
        n += 1;
        assert!(n < 500, "auction did not end");
        let p = cur(g);
        let a = g.r71().auction.clone();
        let action = match &a.auctioning {
            None => {
                let c = g.g71().unsold[&p][0].clone();
                Action::Offer { entity_id: p.to_string(), company_sym: c }
            }
            Some(c) => {
                let min = g.g1871_min_bid(c);
                if bid && a.player1 == Some(p) && a.bids_on(c).is_empty() && g.g1871_player_cash(p) >= min {
                    Action::Bid { entity_id: p.to_string(), company_sym: c.clone(), price: min }
                } else {
                    Action::Pass { entity_id: p.to_string() }
                }
            }
        };
        g.process_action_internal(&action).unwrap_or_else(|e| panic!("{action:?}: {}", e.message));
    }
    n
}

#[test]
fn setup_entities_3_and_4_players() {
    for n in [3u32, 4] {
        let g = game(n, 12345, &[]);
        let st = g.g71();
        // COMPANIES (IB only at 4) + KM, then five P companies
        let base = if n == 3 { 11 } else { 12 };
        assert_eq!(st.companies.len(), base + 5);
        assert_eq!(st.peir_companies.len(), 5);
        assert!(st.companies.iter().any(|c| c == "IB") == (n == 4));
        // the piles: 5 each at 3 players, 4 at 4; the King's Mail in none
        let pile = if n == 3 { 5 } else { 4 };
        assert_eq!(st.unsold.len(), n as usize);
        for v in st.unsold.values() {
            assert_eq!(v.len(), pile);
            assert!(!v.iter().any(|c| c == "KM"));
        }
        assert_eq!(st.round.auction.companies.len(), pile * n as usize);
        // the Union Bank: the Mainline's _8 and the random corporation's _8
        let ml = g.g1871_mainline();
        let ub: Vec<String> = st.shares.all.iter().filter(|s| s.owner == ub_id()).map(|s| s.id()).collect();
        assert_eq!(ub, vec![format!("{ml}_8"), format!("{}_8", st.random_corporation)]);
        assert_ne!(st.random_corporation, ml);
        assert_ne!(st.random_corporation, g.g1871_shortline());
        // the PEIR: five tokens out, $200, the King's Mail
        let peir = &g.corporations[g.g1871_ci("PEIR")];
        assert_eq!(peir.tokens.iter().filter(|t| t.used).count(), 5);
        assert_eq!(peir.cash, 200);
        assert_eq!(st.corp_companies["PEIR"], vec!["KM".to_string()]);
        // the Shortline's three exchange shares stay in its treasury
        let sl = g.g1871_shortline();
        let reserved: Vec<String> =
            st.shares.all.iter().filter(|s| s.corp == sl && !s.buyable).map(|s| s.id()).collect();
        assert_eq!(reserved, vec![format!("{sl}_6"), format!("{sl}_7"), format!("{sl}_8")]);
        // tranches
        assert_eq!(st.current_tranch_index, 1);
        assert_eq!(st.market.par_prices.len(), 4);
    }
}

#[test]
fn auction_to_the_stock_round() {
    for n in [3u32, 4] {
        for seed in [1u64, 7, 99, 2024] {
            for bid in [false, true] {
                let mut g = game(n, seed, &[]);
                play_auction(&mut g, bid);
                let st = g.g71();
                assert_eq!(st.round.kind, RoundKind::Stock);
                assert!(st.unsold.values().all(|v| v.is_empty()));
                // every company but the King's Mail went to a player
                for c in &st.companies {
                    let i = g.g1871_co_idx(c).unwrap();
                    if c == "KM" {
                        continue;
                    }
                    assert!(g.companies[i].owner.player_id().is_some(), "{c} unsold");
                }
                // the Mainline floated with $920
                let ml = g.g1871_mainline();
                let mc = &g.corporations[g.g1871_ci(&ml)];
                assert!(mc.floated);
                assert_eq!(mc.cash, 920);
                // the first stock round: least cash first
                let cash: Vec<i32> = g.players.iter().map(|p| p.cash).collect();
                assert!(cash.windows(2).all(|w| w[0] <= w[1]), "{cash:?}");
                assert_eq!(st.round_counter, 1);
            }
        }
    }
}

#[test]
fn refused_actions_change_nothing() {
    let mut g = game(4, 31, &[]);
    let before = g.g1871_snapshot_value(false).unwrap();
    let p = cur(&g);
    let other = g.players.iter().map(|x| x.id).find(|&x| x != p).unwrap();
    // a bid before an offer; an offer by the wrong player; an unknown company
    for a in [
        Action::Bid { entity_id: p.to_string(), company_sym: "SL".into(), price: 200 },
        Action::Offer { entity_id: other.to_string(), company_sym: g.g71().unsold[&other][0].clone() },
        Action::Offer { entity_id: p.to_string(), company_sym: "KM".into() },
    ] {
        assert!(g.process_action_internal(&a).is_err(), "{a:?} accepted");
        assert_eq!(g.g1871_snapshot_value(false).unwrap(), before);
    }
    // a bid under the minimum, and over the bidder's cash
    let c = g.g71().unsold[&p][0].clone();
    g.process_action_internal(&Action::Offer { entity_id: p.to_string(), company_sym: c.clone() }).unwrap();
    let b = cur(&g);
    let mid = g.g1871_snapshot_value(false).unwrap();
    let min = g.g1871_min_bid(&c);
    for price in [min - 1, g.g1871_player_cash(b) + 1] {
        let a = Action::Bid { entity_id: b.to_string(), company_sym: c.clone(), price };
        assert!(g.process_action_internal(&a).is_err());
        assert_eq!(g.g1871_snapshot_value(false).unwrap(), mid);
    }
}

#[test]
fn optional_rules_named_and_checked() {
    use super::rules::{check_construction, pdf_rule};
    assert!(check_construction(3, &[]).is_ok());
    assert!(check_construction(2, &[]).is_err());
    assert!(check_construction(5, &[]).is_err());
    assert!(check_construction(4, &["pdf_km_revenue".into()]).is_ok());
    assert!(check_construction(4, &["pdf_km_revenue".into(), "code_km_revenue".into()]).is_err());
    assert!(check_construction(4, &["pdf_unlimited_pool".into()]).is_ok());
    // (every difference is built since the operating round's stage)
    assert!(check_construction(4, &["pdf_vr_owner_only".into(), "pdf_ub_emr_order".into()]).is_ok());
    assert!(check_construction(4, &["no_such_rule".into()]).is_err());
    assert!(!pdf_rule(&[], "km_revenue"));
    assert!(pdf_rule(&["pdf_km_revenue".into()], "km_revenue"));
    // the King's Mail's revenue under each reading
    let g = game(3, 5, &[]);
    assert_eq!(g.companies[g.g1871_co_idx("KM").unwrap()].revenue, 80);
    let g = game(3, 5, &["pdf_km_revenue"]);
    assert_eq!(g.companies[g.g1871_co_idx("KM").unwrap()].revenue, 60);
}

/// `pdf_starting_cash` and `pdf_private_values`: the PDF's setup chart and company cards (the values before the
/// designer's 2023 change, e9dd351ea).
#[test]
fn pdf_starting_cash_and_private_values() {
    let values = |g: &BaseGame| -> Vec<(String, i32)> {
        ["MC", "VR", "IB", "RA", "RF", "SB", "HSE", "ML", "SBC", "SL", "UB"]
            .iter()
            .filter_map(|s| g.g1871_co_idx(s).map(|i| (s.to_string(), g.companies[i].value)))
            .collect()
    };
    let code: Vec<(String, i32)> = [("MC", 40), ("VR", 40), ("IB", 40), ("RA", 110), ("RF", 120), ("SB", 90), ("HSE", 110), ("ML", 160), ("SBC", 100), ("SL", 160), ("UB", 120)]
        .iter()
        .map(|(s, v)| (s.to_string(), *v))
        .collect();
    let pdf: Vec<(String, i32)> = [("MC", 40), ("VR", 40), ("IB", 40), ("RA", 110), ("RF", 140), ("SB", 70), ("HSE", 130), ("ML", 160), ("SBC", 120), ("SL", 160), ("UB", 160)]
        .iter()
        .map(|(s, v)| (s.to_string(), *v))
        .collect();
    for players in [3u32, 4] {
        let cash = |g: &BaseGame| g.players.iter().map(|p| p.cash).collect::<Vec<_>>();
        let n = players as usize;
        let strip_ib = |v: &Vec<(String, i32)>| -> Vec<(String, i32)> {
            v.iter().filter(|(s, _)| n == 4 || s != "IB").cloned().collect()
        };
        // the code's readings (the default, and named)
        for rules in [&[][..], &["code_starting_cash", "code_private_values"][..]] {
            let g = game(players, 9, rules);
            assert_eq!(values(&g), strip_ib(&code));
            assert_eq!(cash(&g), vec![if n == 4 { 480 } else { 580 }; n]);
            assert_eq!(g.bank.cash, -cash(&g).iter().sum::<i32>() - 200, "the unlimited bank paid the players and the PEIR's $200");
        }
        // the PDF's
        let g = game(players, 9, &["pdf_starting_cash"]);
        assert_eq!(cash(&g), vec![if n == 4 { 460 } else { 580 }; n]);
        assert_eq!(g.bank.cash, -cash(&g).iter().sum::<i32>() - 200, "the unlimited bank paid the players and the PEIR's $200");
        assert_eq!(values(&g), strip_ib(&code));
        let g = game(players, 9, &["pdf_private_values"]);
        assert_eq!(values(&g), strip_ib(&pdf));
        assert_eq!(cash(&g), vec![if n == 4 { 480 } else { 580 }; n]);
        // the auction reads them: an offered company's minimum bid is its face value + 5
        let mut g = game(players, 9, &["pdf_private_values"]);
        for _ in 0..40 {
            if g.r71().kind != RoundKind::Auction {
                break;
            }
            if let Some(c) = g.r71().auction.auctioning.clone() {
                let face = pdf.iter().find(|(s, _)| *s == c).map(|(_, v)| *v);
                if let (Some(face), None) = (face, g.r71().auction.highest(&c)) {
                    assert_eq!(g.g1871_min_bid(&c), face + 5, "{c}");
                }
            }
            let m = g.g1871_legal_moves_with(crate::title::CrossPlayerPolicy::RULES)[0].clone();
            g.g1871_apply_move(&m).unwrap();
        }
    }
    use super::rules::check_construction;
    assert!(check_construction(4, &["pdf_starting_cash".into(), "code_starting_cash".into()]).is_err());
    assert!(check_construction(4, &["pdf_private_values".into(), "pdf_starting_cash".into()]).is_ok());
}

#[test]
fn bid_multiple_of_5_rule() {
    for (rules, ok) in [(&[][..], true), (&["pdf_bid_multiple_of_5"][..], false)] {
        let mut g = game(3, 77, rules);
        let p = cur(&g);
        let c = g.g71().unsold[&p][0].clone();
        g.process_action_internal(&Action::Offer { entity_id: p.to_string(), company_sym: c.clone() }).unwrap();
        let b = cur(&g);
        if g.r71().auction.auctioning.is_none() {
            continue; // the bidders auto-passed and the item was forced
        }
        let min = g.g1871_min_bid(&c);
        let a = Action::Bid { entity_id: b.to_string(), company_sym: c, price: min + 1 };
        assert_eq!(g.process_action_internal(&a).is_ok(), ok);
    }
}

#[test]
fn tiles_parse_as_their_dsl() {
    // every tile of tiles.rb (the PEI tiles' DSL as written, the standard ones
    // from Engine::Config::Tile): as many cities, towns and paths as the DSL
    // has, the city slots and revenue, the label
    let cat = crate::title::g1871::tile_catalog();
    for (name, _count, color, dsl, _hidden) in data::TILES {
        let t = cat.get(*name).unwrap_or_else(|| panic!("tile {name} missing"));
        let parts: Vec<&str> = dsl.split(';').map(str::trim).collect();
        let n = |p: &str| parts.iter().filter(|x| x.starts_with(p)).count();
        assert_eq!(t.cities.len(), n("city="), "{name} cities");
        assert_eq!(t.towns.len(), n("town="), "{name} towns");
        assert_eq!(t.paths.len(), n("path="), "{name} paths");
        assert_eq!(t.color, crate::title::g1822::color_of(color), "{name} color");
        let label = parts.iter().find_map(|p| p.strip_prefix("label=")).map(str::to_string);
        assert_eq!(t.label, label, "{name} label");
        for (i, c) in t.cities.iter().enumerate() {
            let rev = crate::g1846::dsl_revenue(dsl, "city", i, color).unwrap_or(0);
            assert_eq!(c.revenue, rev, "{name} city {i} revenue");
            let slots = parts.iter().filter(|x| x.starts_with("city=")).nth(i).and_then(|x| {
                x.split(',').find_map(|kv| kv.strip_prefix("slots:")).map(|v| v.parse::<u8>().unwrap())
            });
            assert_eq!(c.slots, slots.unwrap_or(1), "{name} city {i} slots");
        }
    }
    // the custom PEI tiles: 16, the gray CX of Charlottetown among them
    assert_eq!(data::TILES.iter().filter(|t| t.0.starts_with("PEI")).count(), 16);
    assert_eq!(cat["PEI15"].label.as_deref(), Some("CX"));
}

#[test]
fn the_map_holds_rubys_double_towns() {
    // the ten double-town hexes of map.rb ("town=revenue:0;town=revenue:0")
    let g = game(3, 1, &[]);
    let doubles: Vec<String> =
        g.hexes.iter().filter(|h| h.tile.towns.len() == 2).map(|h| h.id.clone()).collect();
    let mut want: Vec<String> = data::HEX_DSL
        .iter()
        .filter(|(_, dsl, _)| dsl.matches("town=").count() == 2)
        .map(|(c, _, _)| c.to_string())
        .collect();
    let mut got = doubles;
    got.sort();
    want.sort();
    assert_eq!(got, want);
    assert_eq!(want.len(), 10);
}

#[test]
fn forced_buy_ties_code_and_pdf() {
    // seat 3 offers; seats 4 and 1 bid (both pass); seat 2 receives and can't
    // pay: the richest buys. Seats 1 and 4 tie: Ruby's `max_by(&:cash)` takes
    // seat 1 (seat order), the printed rules from the auctioneer (3, 4, 1, 2)
    // take seat 4.
    for (rules, want) in [(&[][..], 1u32), (&["pdf_forced_buy_ties_from_auctioneer"][..], 4u32)] {
        let mut g = game(4, 4242, rules);
        g.r71m().entity_index = 2;
        let c = g.g71().unsold[&3][0].clone();
        let v = g.g1871_company_value(&c);
        for (p, cash) in [(1u32, v + 50), (2, 0), (3, 0), (4, v + 50)] {
            g.g1871_player_mut(p).cash = cash;
        }
        g.process_action_internal(&Action::Offer { entity_id: "3".into(), company_sym: c.clone() }).unwrap();
        assert_eq!(cur(&g), 4);
        g.process_action_internal(&Action::Pass { entity_id: "4".into() }).unwrap();
        g.process_action_internal(&Action::Pass { entity_id: "1".into() }).unwrap();
        let owner = g.companies[g.g1871_co_idx(&c).unwrap()].owner.player_id();
        assert_eq!(owner, Some(want), "{rules:?}");
        assert!(g.r71().auction.auctioning.as_deref() != Some(c.as_str()));
    }
}

#[test]
fn nobody_can_pay_the_privates_pay_out() {
    // every player below the face value: the privates in players' hands pay
    // (the King's Mail left out) until the richest can buy
    let mut g = game(3, 99, &[]);
    // give seat 2 a paying private first, then make everyone poor
    let p = cur(&g);
    let c0 = g.g71().unsold[&p][0].clone();
    g.process_action_internal(&Action::Offer { entity_id: p.to_string(), company_sym: c0.clone() }).unwrap();
    while g.r71().auction.auctioning.is_some() {
        let q = cur(&g);
        g.process_action_internal(&Action::Pass { entity_id: q.to_string() }).unwrap();
    }
    let next = cur(&g);
    let c = g.g71().unsold[&next][0].clone();
    let v = g.g1871_company_value(&c);
    let revenue: i32 = g.companies.iter().filter(|x| x.owner.is_player()).map(|x| x.revenue).sum();
    if revenue == 0 || v == 0 {
        return; // nothing pays: this seed's first sale was a P company or the UB
    }
    for pl in [1u32, 2, 3] {
        g.g1871_player_mut(pl).cash = 0;
    }
    let before_bank = g.bank.cash;
    g.process_action_internal(&Action::Offer { entity_id: next.to_string(), company_sym: c.clone() }).unwrap();
    // both bidders auto-pass (no cash), the receiver can't pay: payouts
    let owner = g.companies[g.g1871_co_idx(&c).unwrap()].owner.player_id();
    assert!(owner.is_some(), "the forced company was bought");
    assert!(g.bank.cash < before_bank + v, "the bank paid privates out");
}

#[test]
fn nobody_can_ever_pay_the_engines_way_out() {
    // every player under the face value and no private in a player's hand:
    // the payouts pay nothing, Ruby loops forever and PDF 5.2.4 has no exit;
    // the engine's (rules::AUCTION_STALL, Caleb's call): the richest player
    // buys the item for all their cash, noted as a Ruby dead end
    assert_eq!(super::rules::AUCTION_STALL, super::rules::AuctionStall::RichestPaysAllCash);
    let mut g = game(3, 99, &[]);
    for pl in [1u32, 2, 3] {
        g.g1871_player_mut(pl).cash = 0;
    }
    let p = cur(&g);
    let rich = if p == 1 { 2 } else { 1 };
    g.g1871_player_mut(rich).cash = 3;
    let c = g.g71().unsold[&p][0].clone();
    assert!(g.g1871_company_value(&c) > 3, "{c}");
    let bank = g.bank.cash;
    g.process_action_internal(&Action::Offer { entity_id: p.to_string(), company_sym: c.clone() }).unwrap();
    assert_eq!(g.companies[g.g1871_co_idx(&c).unwrap()].owner.player_id(), Some(rich), "the richest player has it");
    assert_eq!(g.g1871_player_cash(rich), 0);
    assert_eq!(g.bank.cash, bank + 3, "all the richest player's cash to the bank, no payout");
    assert_eq!(g.g71().ruby_dead_ends.len(), 1);
    assert!(g.g71().ruby_dead_ends[0].contains("loops forever"));
    // the auction goes on: the next auctioneer has a move
    assert!(!g.g1871_legal_moves().is_empty());
}

#[test]
fn first_sr_ties_code_and_pdf() {
    // equal cash after the auction: Ruby's order keeps the seats (seat 1
    // first); the variant reads "the auctioneer" as the last item's and starts
    // there (seat 3: 3, 4, 1, 2)
    for (rules, want) in [(&[][..], vec![1u32, 2, 3, 4]), (&["pdf_first_sr_ties_from_last_auctioneer"][..], vec![3, 4, 1, 2])] {
        let mut g = game(4, 8, rules);
        for p in 1..=4u32 {
            g.g1871_player_mut(p).cash = 100;
        }
        g.r71m().auction.last_auctioneer = Some(3);
        g.g1871_reorder_players_after_auction();
        assert_eq!(g.players.iter().map(|p| p.id).collect::<Vec<_>>(), want, "{rules:?}");
    }
    // least cash first whatever the rule
    let mut g = game(3, 8, &["pdf_first_sr_ties_from_last_auctioneer"]);
    for (p, c) in [(1u32, 300), (2, 100), (3, 200)] {
        g.g1871_player_mut(p).cash = c;
    }
    g.g1871_reorder_players_after_auction();
    assert_eq!(g.players.iter().map(|p| p.id).collect::<Vec<_>>(), vec![2, 3, 1]);
}
