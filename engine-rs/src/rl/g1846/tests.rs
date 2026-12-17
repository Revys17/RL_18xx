//! 1846's layout from title data, and the index function against the
//! generator (design §2.8): every move the index API offers has an index, a
//! state's indices are distinct, each index's descriptor says what its move
//! does, decode(index) gives back the move, applying by index leaves the
//! same state as applying the move, both ends of every price range apply,
//! and the train moves the API drops (one per type) are interchangeable.

use std::collections::{BTreeMap, HashMap, HashSet};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::super::descriptor::{flags, Descriptor, EntKind, Family, PriceKind, CHOICES, NONE};
use super::super::generator::{price_cells, priced, IndexedMove};
use super::super::rl_layout;
use super::super::RlLayout;
use super::{city_slots, move_key, per_type_block, tile_name, VARIANT_OTHER, VERSION};
use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::g1846::legal::Move;
use crate::g1846::trains::TrainAt;
use crate::g1846::{Ent, RoundKind};
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

const TITLE: &str = "1846";

fn lo() -> &'static RlLayout {
    rl_layout(TITLE).unwrap_or_else(|e| panic!("1846 is bridge-ready: {e}"))
}

fn new_game(players: usize, seed: u64, rules: &[&str]) -> BaseGame {
    let ids: Vec<u32> = (1..=players as u32).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
    BaseGame::build_seeded(TITLE, ids, names, rules.iter().map(|s| s.to_string()).collect(), Some(seed))
}

/// The blocks: contiguous, every descriptor distinct, nothing dead, price
/// kinds exactly on the price-bearing blocks.
#[test]
fn layout_blocks() {
    let lo = lo();
    assert_eq!(lo.version, VERSION);
    let mut offset = 0;
    for b in &lo.blocks {
        assert_eq!(b.offset, offset, "{}", b.spec.name);
        offset += b.size;
    }
    assert_eq!(lo.total, offset);
    assert_eq!(lo.descriptors.len(), lo.total as usize);
    let rows: HashSet<[i32; 14]> = lo.descriptors.iter().map(|d| d.to_row()).collect();
    assert_eq!(rows.len(), lo.total as usize, "descriptors are unique");
    assert!(lo.descriptors.iter().all(|d| !d.is_dead()));
    for b in &lo.blocks {
        let want = match b.spec.name.as_str() {
            "BuyCompany" => Some(PriceKind::CompanyPurchase),
            "BuyTrain.corp" | "BuyTrain.corp.variant" => Some(PriceKind::TrainTransfer),
            _ => None,
        };
        assert_eq!(b.spec.price, want, "{}", b.spec.name);
    }
    assert_eq!(lo.vocab.trains, vec!["2", "4", "3/5", "5", "4/6", "6", "7/8"], "the trains with their N/M variants");
    let lays: u32 = lo.blocks.iter().filter(|b| b.spec.family == Family::LayTile).map(|b| b.size).sum();
    eprintln!(
        "1846 {}: {} indices ({} lays, {:.1}%), {} blocks, fingerprint {}",
        lo.version,
        lo.total,
        lays,
        100.0 * lays as f64 / lo.total as f64,
        lo.blocks.len(),
        lo.fingerprint_hex()
    );
    for b in &lo.blocks {
        let axes: Vec<String> = b.spec.axes.iter().map(|a| format!("{}({})", a.name(), a.len())).collect();
        eprintln!(
            "  {:24} {:16} {:>6} {:>6} {:18} {}",
            b.spec.name,
            b.spec.family.name(),
            b.offset,
            b.size,
            b.spec.price.map_or("-", |k| k.name()),
            axes.join(" x ")
        );
    }
    let slots = city_slots(crate::title::resolve(TITLE));
    eprintln!("  city slots: {} ({} per hex)", slots.len(), slots.len() / lo.vocab.hexes.len());
}

/// `index_of` against the descriptors, by hand.
#[test]
fn index_of_matches_the_descriptors() {
    let lo = lo();
    let v = &lo.vocab;
    let ent = |d: &Descriptor, slot: u8| -> Option<&str> {
        let (kind, i) = if slot == 0 { (d.ent0_kind, d.ent0) } else { (d.ent1_kind, d.ent1) };
        let list = match kind {
            k if k == EntKind::Corporation.id() => &v.corporations,
            k if k == EntKind::Company.id() => &v.companies,
            k if k == EntKind::Train.id() => &v.trains,
            _ => return None,
        };
        Some(list[i as usize])
    };
    let d = lo.descriptors[lo.index_of("Draft", &["Pass (2)"]).unwrap() as usize];
    assert_eq!((d.family_enum(), ent(&d, 0), d.price_kind), (Family::Draft, Some("Pass (2)"), NONE));
    let d = lo.descriptors[lo.index_of("Draft", &["BIG4"]).unwrap() as usize];
    assert_eq!((d.ent0_kind, ent(&d, 0)), (EntKind::Company.id(), Some("BIG4")));
    let d = lo.descriptors[lo.index_of("Par", &["IC", "137"]).unwrap() as usize];
    assert_eq!((ent(&d, 0), d.param), (Some("IC"), 137));
    assert!(lo.index_of("Par", &["MS", "100"]).is_none(), "minors never par");
    let d = lo.descriptors[lo.index_of("BuyShares.president", &["ERIE", "source:market"]).unwrap() as usize];
    assert_eq!(
        (d.family_enum(), ent(&d, 0), CHOICES[d.choice as usize], d.flags),
        (Family::BuyShares, Some("ERIE"), "source:market", flags::PRESIDENT_CERT)
    );
    let d = lo.descriptors[lo.index_of("IssueShares", &["30"]).unwrap() as usize];
    assert_eq!((d.family_enum(), d.param, d.ent0), (Family::IssueShares, 30, NONE));
    let d = lo.descriptors[lo.index_of("BuyCompany", &["MS"]).unwrap() as usize];
    assert_eq!((ent(&d, 0), d.price_kind), (Some("MS"), PriceKind::CompanyPurchase.id()));
    assert!(lo.index_of("BuyCompany", &["Pass (1)"]).is_none(), "a Pass card is never bought");
    let d = lo.descriptors[lo.index_of("Assign", &["SC", "G19"]).unwrap() as usize];
    assert_eq!((v.companies[d.via as usize], v.hexes[d.hex as usize]), ("SC", "G19"));
    let d = lo.descriptors[lo.index_of("Assign.corporation", &["SC", "BIG4"]).unwrap() as usize];
    assert_eq!((d.family_enum(), v.companies[d.via as usize], ent(&d, 0)), (Family::Assign, "SC", Some("BIG4")));
    let d = lo.descriptors[lo.index_of("PlaceToken:C&WI", &["C&WI", "D6.3"]).unwrap() as usize];
    assert_eq!((v.companies[d.via as usize], v.hexes[d.hex as usize], d.city), ("C&WI", "D6", 3));
    let d = lo.descriptors[lo.index_of("LayTile:LSL", &["LSL", "E17", "619", "4"]).unwrap() as usize];
    assert_eq!(
        (v.companies[d.via as usize], v.hexes[d.hex as usize], v.tiles[d.tile as usize], d.rot),
        ("LSL", "E17", "619", 4)
    );
    assert!(lo.index_of("LayTile:MC", &["MC", "B10", "57", "0"]).is_none(), "MC lays 7, 8, 9 only");
    assert!(lo.index_of("LayTile:MC", &["MC", "D6", "7", "0"]).is_none(), "MC lays on B10 / B12 only");
    let d = lo.descriptors[lo.index_of("BuyTrain.depot", &["3/5"]).unwrap() as usize];
    assert_eq!((d.family_enum(), ent(&d, 0)), (Family::BuyTrainDepot, Some("3/5")));
    let d = lo.descriptors[lo.index_of("BuyTrain.pool.variant", &["4", VARIANT_OTHER]).unwrap() as usize];
    assert_eq!(
        (d.family_enum(), ent(&d, 0), CHOICES[d.choice as usize]),
        (Family::BuyTrainPool, Some("4"), VARIANT_OTHER)
    );
    let d = lo.descriptors[lo.index_of("BuyTrain.corp.variant", &["PRR", "7/8", VARIANT_OTHER]).unwrap() as usize];
    assert_eq!(
        (d.family_enum(), ent(&d, 0), ent(&d, 1), CHOICES[d.choice as usize], d.price_kind),
        (Family::BuyTrainCorp, Some("PRR"), Some("7/8"), VARIANT_OTHER, PriceKind::TrainTransfer.id())
    );
    assert!(lo.index_of("BuyTrain.corp.variant", &["PRR", "2", VARIANT_OTHER]).is_none(), "a 2 has no variant");
    let d = lo.descriptors[lo.index_of("BuyTrain.corp", &["BIG4", "2"]).unwrap() as usize];
    assert_eq!((ent(&d, 0), ent(&d, 1), d.choice), (Some("BIG4"), Some("2"), NONE));
}

/// The 1830 factored path refuses 1846; the generator API takes it (and only
/// with 1846's move type).
#[test]
fn the_index_paths_stay_apart() {
    let mut g = new_game(4, 1, &[]);
    let msg = |e: crate::actions::GameError| e.message;
    assert!(msg(g.factored_layout().err().unwrap()).contains("generator"));
    assert!(g.rl_generator_layout().is_ok());
    assert!(!g.rl_g1846_indexed_moves(CrossPlayerPolicy::RESTRICTED).unwrap().is_empty());
    assert!(g.rl_indexed_moves(CrossPlayerPolicy::RESTRICTED).is_err(), "the 1867 move type refuses 1846");
    assert!(g.rl_g1822_indexed_moves(CrossPlayerPolicy::RESTRICTED).is_err(), "the 1822 move type refuses 1846");
    let t = crate::title::resolve(TITLE);
    // the token encoder covers 1846 since its version 4; the legacy flat encoder never will
    assert!(t.rl_layout_ready() && !t.rl_encoder_ready() && t.rl_token_encoder_ready());
}

/// The shared ability maps give 1846 nothing, in every build: `abilities::ability_maps` is built over the RL
/// registry `title::all_titles()`, which holds 1846 in the native builds (training, the server) but not in the
/// site's wasm build (`site-titles`, where 1846 stays a rules title). The shared site code asks those maps about
/// any game's companies (`crate::abilities::*` with the game's title: `src/site/view.rs`, `menu.rs`, `rules.rs`,
/// `log.rs`), so a filled 1846 `CompanyDef::abilities` would make native and wasm answer differently. 1846 reads its
/// abilities from its own family table (`crate::g1846::family`, `COMPANY_ABILITIES`); keep `CompanyDef::abilities`
/// empty while the two registries differ (or move 1846 into the wasm registry first).
#[test]
fn shared_company_abilities_stay_empty_for_1846() {
    use crate::title::GameTitle;
    let t = crate::title::g1846::G1846;
    let registries_differ = !cfg!(feature = "site-titles");
    assert!(
        crate::title::all_titles().iter().any(|x| x.name() == TITLE),
        "this test runs on a build whose RL registry holds 1846"
    );
    let companies = t.companies();
    assert!(companies.len() >= 12, "the privates, the minors' cards and the Pass cards");
    for c in &companies {
        assert!(
            !registries_differ || c.abilities.is_empty(),
            "1846's CompanyDef {} has shared abilities: the native and wasm ability maps would differ \
             (1846 is in all_titles() natively, a rules title under site-titles); keep them in crate::g1846's table",
            c.sym
        );
        assert!(crate::abilities::company_abilities(TITLE, c.sym).is_empty(), "{}", c.sym);
    }
    // what a site query of an 1846 company answers natively = what the wasm build (no 1846 entry) answers
    for c in &companies {
        assert!(crate::abilities::blocks_hexes(TITLE, c.sym).is_none(), "{}", c.sym);
        assert!(crate::abilities::tile_lay(TITLE, c.sym).is_none(), "{}", c.sym);
        assert!(crate::abilities::teleport(TITLE, c.sym).is_none(), "{}", c.sym);
        assert!(!crate::abilities::no_buy(TITLE, c.sym), "{}", c.sym);
    }
    // 1846's own table has them (the engine's abilities are not lost, just not shared)
    let fam = crate::g1846::family::family_of(TITLE).expect("1846's family table");
    assert!(!fam.company_abilities_of("MC").is_empty() && !fam.company_abilities_of("C&WI").is_empty());
}

// ---------------------------------------------------------------------------
// The index function against the generator
// ---------------------------------------------------------------------------

/// Whether descriptor `d` (of the index `m` maps to) says what `m` does.
fn agrees(lo: &RlLayout, d: &Descriptor, g: &BaseGame, m: &Move) -> Result<(), String> {
    let v = &lo.vocab;
    let ent = |kind: i32, i: i32| -> Option<&str> {
        let list = match kind {
            k if k == EntKind::Corporation.id() => &v.corporations,
            k if k == EntKind::Company.id() => &v.companies,
            k if k == EntKind::Train.id() => &v.trains,
            _ => return None,
        };
        (i >= 0).then(|| list[i as usize])
    };
    let e0 = ent(d.ent0_kind, d.ent0);
    let e1 = ent(d.ent1_kind, d.ent1);
    let via = (d.via >= 0).then(|| v.companies[d.via as usize]);
    let hex = (d.hex >= 0).then(|| v.hexes[d.hex as usize]);
    let tile = (d.tile >= 0).then(|| v.tiles[d.tile as usize]);
    let choice = (d.choice >= 0).then(|| CHOICES[d.choice as usize]);
    let check = |ok: bool, what: &str| if ok { Ok(()) } else { Err(what.to_string()) };
    check((d.price_kind != NONE) == m.price.is_some(), "price kind iff the move has a range")?;
    let company = |id: &str| matches!(g.g1846_entity(id), Ent::Company(_));
    let by = |id: &str| if company(id) { Some(id.to_string()) } else { None };
    use Action as A;
    match (d.family_enum(), &m.action) {
        (Family::Pass, A::Pass { .. }) => Ok(()),
        (Family::Draft, A::Bid { company_sym, .. }) => {
            check(e0 == Some(company_sym.as_str()) && g.r46().kind == RoundKind::Draft, "draft card")
        }
        (Family::Par, A::Par { corporation_sym, share_price, .. }) => {
            check(e0 == Some(corporation_sym.as_str()) && d.param == *share_price, "par")
        }
        (Family::BuyShares, A::BuyShares { entity_id, corporation_sym, share_indices, .. }) => {
            let s = g.g1846_share(corporation_sym, share_indices[0] as u32).ok_or("no certificate")?;
            let src = if s.owner.is_market() {
                "source:market"
            } else if s.owner == EntityId::corporation(corporation_sym) {
                "source:ipo"
            } else {
                return Err("certificate holder".into());
            };
            check(
                entity_id != corporation_sym
                    && e0 == Some(corporation_sym.as_str())
                    && choice == Some(src)
                    && (d.flags & flags::PRESIDENT_CERT != 0) == s.president,
                "buy shares",
            )
        }
        (Family::RedeemShares, A::BuyShares { entity_id, corporation_sym, percent, .. }) => {
            check(entity_id == corporation_sym && d.param == *percent as i32 && e0.is_none(), "redeem")
        }
        (Family::SellShares, A::SellShares { entity_id, corporation_sym, percent, .. }) => check(
            entity_id != corporation_sym && e0 == Some(corporation_sym.as_str()) && d.param == *percent as i32,
            "sell",
        ),
        (Family::IssueShares, A::SellShares { entity_id, corporation_sym, percent, .. }) => {
            check(entity_id == corporation_sym && d.param == *percent as i32 && e0.is_none(), "issue")
        }
        (Family::BuyCompany, A::BuyCompany { company_sym, .. }) => {
            check(e0 == Some(company_sym.as_str()) && d.price_kind == PriceKind::CompanyPurchase.id(), "buy company")
        }
        (Family::Assign, A::Assign { entity_id, target, target_type }) => {
            if target_type == "hex" {
                check(via == Some(entity_id.as_str()) && hex == Some(target.as_str()) && e0.is_none(), "assign hex")
            } else {
                check(
                    via == Some(entity_id.as_str()) && e0 == Some(target.as_str()) && hex.is_none(),
                    "assign corporation",
                )
            }
        }
        (Family::PlaceToken, A::PlaceToken { entity_id, hex_id, city_index }) => check(
            via.map(str::to_string) == by(entity_id) && hex == Some(hex_id.as_str()) && d.city == *city_index as i32,
            "token city",
        ),
        (Family::LayTile, A::LayTile { entity_id, hex_id, tile_id, rotation }) => check(
            via.map(str::to_string) == by(entity_id)
                && e0.is_none()
                && hex == Some(hex_id.as_str())
                && tile == Some(tile_name(tile_id))
                && d.rot == *rotation as i32,
            "lay",
        ),
        (
            f @ (Family::BuyTrainDepot | Family::BuyTrainPool | Family::BuyTrainCorp),
            A::BuyTrain { train_name: id, from, variant, exchange: None, .. },
        ) => {
            let (at, t) = g.g1846_find_train(id).ok_or("unknown train")?;
            let got = variant.clone().unwrap_or_else(|| t.name.clone());
            let other = got != t.name;
            // the train taken: its type is `got`'s N/M partner when the choice says so
            let partner = g.fam46().train_variants.iter().find_map(|(b, v, _, _, _)| {
                if *b == got.as_str() {
                    Some(*v)
                } else if *v == got.as_str() {
                    Some(*b)
                } else {
                    None
                }
            });
            // (the depot's next train is its base type: the block names the
            // variant bought, never a choice)
            let want = (other && f != Family::BuyTrainDepot).then_some(VARIANT_OTHER);
            check(choice == want, "the variant choice")?;
            if other {
                check(partner == Some(t.name.as_str()), "the train taken is the other variant")?;
            }
            match (f, at) {
                (Family::BuyTrainDepot, TrainAt::Upcoming) => {
                    check(from == "depot" && e0 == Some(got.as_str()), "depot")
                }
                (Family::BuyTrainPool, TrainAt::Discarded) => {
                    check(from == "depot" && e0 == Some(got.as_str()), "pool")
                }
                (Family::BuyTrainCorp, TrainAt::Corp(o)) => check(
                    *from == o
                        && e0 == Some(o.as_str())
                        && e1 == Some(got.as_str())
                        && d.price_kind == PriceKind::TrainTransfer.id(),
                    "corp train",
                ),
                (f, at) => Err(format!("{f:?} for a train at {at:?}")),
            }
        }
        (Family::DiscardTrain, A::DiscardTrain { train_name: id, .. }) => {
            let (_, t) = g.g1846_find_train(id).ok_or("unknown train")?;
            check(e0 == Some(t.name.as_str()), "discard")
        }
        (Family::Dividend, A::Dividend { kind, .. }) => check(
            choice
                == Some(match kind {
                    DividendKind::Payout => "dividend:payout",
                    DividendKind::Half => "dividend:half",
                    DividendKind::Withhold => "dividend:withhold",
                }),
            "dividend",
        ),
        (Family::RunRoutes, A::RunRoutes { .. }) => Ok(()),
        (Family::Bankrupt, A::Bankrupt { .. }) => Ok(()),
        (f, a) => Err(format!("family {f:?} for {a:?}")),
    }
}

/// Sort the arrays a hash set serializes to, so iteration order does not
/// count.
fn canon(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, x) in m.iter_mut() {
                if matches!(k.as_str(), "connected_nodes" | "reachable_hexes" | "connected_paths") {
                    if let serde_json::Value::Array(a) = x {
                        a.sort_by_key(|e| e.to_string());
                    }
                }
                canon(x);
            }
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(canon),
        _ => {}
    }
}

/// The state, for "apply by index == apply by move" (serde_json values:
/// maps with sorted keys; hash sets sorted by [`canon`]).
fn digest(g: &BaseGame) -> String {
    let tiles: Vec<&crate::graph::Tile> = g.hexes.iter().map(|h| &h.tile).collect();
    let mut v = serde_json::json!({
        "players": g.players,
        "corporations": g.corporations,
        "companies": g.companies,
        "tiles": tiles,
        "depot": g.depot,
        "bank": g.bank,
        "phase": g.phase.name,
        "finished": g.finished,
        "g1846": g.g1846,
    });
    canon(&mut v);
    v.to_string()
}

/// [`digest`] with every train id replaced by its type's name, every
/// corporation's trains (and the discard pool) as a multiset, and every
/// train's `operated` flag cleared: two states that differ only in WHICH of
/// several trains of one type moved compare equal. (Trains of one type of
/// one corporation differ at most in `operated`, Ruby's "ran this OR": a
/// corporation that has not run yet this OR holds only trains that have not
/// run -- each operator's trains are reset at the OR's start and trains
/// change hands only in the operating corporation's BuyTrain, after its
/// run -- so a difference means both corporations have run, and no rule
/// reads the flag again before the next OR's reset.)
fn digest_by_type(g: &BaseGame) -> String {
    let mut g = g.clone_for_search();
    let mut type_of: HashMap<String, String> = HashMap::new();
    let mut by_type = |t: &mut crate::entities::Train| {
        let ty = format!("{}#", t.name);
        type_of.insert(t.id.clone(), ty.clone());
        t.id = ty;
        t.operated = false;
    };
    for c in &mut g.corporations {
        c.trains.iter_mut().for_each(&mut by_type);
        c.trains.sort_by(|a, b| a.name.cmp(&b.name));
    }
    g.depot.trains.iter_mut().chain(g.depot.discarded.iter_mut()).for_each(&mut by_type);
    g.depot.discarded.sort_by(|a, b| a.name.cmp(&b.name));
    if let Some(st) = g.g1846.as_deref_mut() {
        for list in [&mut st.obsolete_trains, &mut st.unbuyable_trains] {
            for id in list.iter_mut() {
                if let Some(ty) = type_of.get(id) {
                    *id = ty.clone();
                }
            }
            list.sort();
        }
    }
    digest(&g)
}

#[derive(Default, Debug)]
pub(crate) struct Stats {
    walks: usize,
    finished: usize,
    states: usize,
    moves_indexed: usize,
    max_legal: usize,
    decoded: usize,
    prices_checked: usize,
    /// Train moves the index API dropped as another of one type, each
    /// checked to leave the kept move's state (train ids aside).
    dropped_same_type: usize,
    by_block: BTreeMap<String, usize>,
    played_by_block: BTreeMap<String, usize>,
}

impl Stats {
    fn merge(&mut self, o: Stats) {
        self.walks += o.walks;
        self.finished += o.finished;
        self.states += o.states;
        self.moves_indexed += o.moves_indexed;
        self.max_legal = self.max_legal.max(o.max_legal);
        self.decoded += o.decoded;
        self.prices_checked += o.prices_checked;
        self.dropped_same_type += o.dropped_same_type;
        for (k, v) in o.by_block {
            *self.by_block.entry(k).or_default() += v;
        }
        for (k, v) in o.played_by_block {
            *self.played_by_block.entry(k).or_default() += v;
        }
    }
}

/// A random price of a ranged move: an end half the time, else uniform.
fn random_price(m: &Move, rng: &mut StdRng) -> Option<i32> {
    let r = m.price?;
    let steps = (r.hi - r.lo) / r.step.max(1);
    Some(match rng.gen_range(0..4) {
        0 => r.lo,
        1 => r.hi,
        _ => r.lo + r.step.max(1) * rng.gen_range(0..=steps),
    })
}

/// The moves the index API drops (one per train type) against the ones it
/// keeps: each dropped move leaves the state its kept twin leaves, train
/// ids aside. Returns how many were dropped.
fn check_dropped(g: &BaseGame, kept: &[IndexedMove<Move>], policy: CrossPlayerPolicy) -> Result<usize, String> {
    let full = g.clone_for_search().g1846_legal_moves_with(policy);
    if full.len() == kept.len() {
        return Ok(0);
    }
    let full_len = full.len();
    let mut first: HashMap<(String, Vec<String>), Move> = HashMap::new();
    let mut dropped = 0;
    for m in full {
        let key = move_key(g, &m).map_err(|e| e.message)?;
        if !per_type_block(&key.0) {
            continue;
        }
        match first.get(&key) {
            None => {
                first.insert(key, m);
            }
            Some(k) => {
                dropped += 1;
                // (a ranged move at its low end: both share the range)
                if k.price != m.price {
                    return Err(format!("dropped {:?} prices unlike its twin {:?}", m.action, k.action));
                }
                let mut a = g.clone_for_search();
                let mut b = g.clone_for_search();
                a.g1846_apply_move(k).map_err(|e| e.message)?;
                b.g1846_apply_move(&m).map_err(|e| e.message)?;
                let (x, y) = (digest_by_type(&a), digest_by_type(&b));
                if x != y {
                    let i = x.bytes().zip(y.bytes()).position(|(p, q)| p != q).unwrap_or(x.len().min(y.len()));
                    let ctx = |s: &str| s[i.saturating_sub(300)..(i + 200).min(s.len())].to_string();
                    return Err(format!(
                        "dropped {:?} leaves another state than {:?}\n  kept:    ...{}...\n  dropped: ...{}...",
                        m.action,
                        k.action,
                        ctx(&x),
                        ctx(&y)
                    ));
                }
            }
        }
    }
    if kept.len() + dropped != full_len {
        return Err(format!(
            "the API's {} moves are not the generator's {full_len} less {dropped} dropped",
            kept.len()
        ));
    }
    Ok(dropped)
}

/// One walk through the index API: at every decision, the state's indexed
/// moves (every move indexed, indices distinct), each descriptor against
/// its move, the dropped same-type train moves, both ends of every price
/// range applied on clones, decode of the chosen move through the API, and
/// apply-by-index against apply-by-move. The walk advances by index.
pub(crate) fn index_walk(
    players: usize,
    seed: u64,
    rules: &[&str],
    max_moves: usize,
    policy: CrossPlayerPolicy,
) -> Result<Stats, String> {
    index_walk_observed(players, seed, rules, max_moves, policy, &mut |_| {})
}

/// [`index_walk`] with `observe` called on every state it reaches (each
/// decision's, before the move, and the finished game): the token encoder's
/// 1846 tests encode the walks' positions (`rl::encode::tests`).
pub(crate) fn index_walk_observed(
    players: usize,
    seed: u64,
    rules: &[&str],
    max_moves: usize,
    policy: CrossPlayerPolicy,
    observe: &mut dyn FnMut(&BaseGame),
) -> Result<Stats, String> {
    let lo = lo();
    let mut g = new_game(players, seed, rules);
    let mut rng = StdRng::seed_from_u64(seed ^ 0x1846_5A5A);
    let mut st = Stats { walks: 1, ..Stats::default() };
    let at = |n: usize| format!("1846 {players}p seed {seed} {rules:?} {policy:?} move {n}");
    for n in 0..max_moves {
        observe(&g);
        if g.finished {
            break;
        }
        let indexed: Vec<IndexedMove<Move>> =
            g.rl_g1846_indexed_moves(policy).map_err(|e| format!("{}: {e}", at(n)))?;
        if indexed.is_empty() {
            return Err(format!("{}: no legal moves", at(n)));
        }
        st.states += 1;
        st.max_legal = st.max_legal.max(indexed.len());
        st.dropped_same_type += check_dropped(&g, &indexed, policy).map_err(|e| format!("{}: {e}", at(n)))?;
        for x in &indexed {
            let d = lo.descriptors[x.index as usize];
            agrees(lo, &d, &g, &x.mv)
                .map_err(|e| format!("{}: index {} {:?}: {e}\n{d:?}", at(n), x.index, x.mv.action))?;
            let block = lo.block_of(x.index).unwrap().spec.name.clone();
            *st.by_block.entry(block).or_default() += 1;
            if let Some(r) = x.mv.price {
                // a range of the move's own grid, priced through the kind's cells
                let kind = super::super::descriptor::PRICE_KINDS[d.price_kind as usize];
                if r.lo > r.hi || r.step != 1 || price_cells(kind, r).is_none() {
                    return Err(format!("{}: {:?}: range {r:?}", at(n), x.mv.action));
                }
                for p in [r.lo, r.hi] {
                    let mut c = g.clone_for_search();
                    c.g1846_apply_move(&x.mv.with_price(p)).map_err(|e| {
                        format!("{}: {:?} at price {p} of [{}, {}]: {e}", at(n), x.mv.action, r.lo, r.hi)
                    })?;
                    st.prices_checked += 1;
                }
            }
        }
        st.moves_indexed += indexed.len();
        let non_pass: Vec<&IndexedMove<Move>> =
            indexed.iter().filter(|x| !matches!(x.mv.action, Action::Pass { .. } | Action::Bankrupt { .. })).collect();
        let x = if !non_pass.is_empty() && rng.gen_range(0..4) != 0 {
            non_pass[rng.gen_range(0..non_pass.len())]
        } else {
            &indexed[rng.gen_range(0..indexed.len())]
        };
        let price = random_price(&x.mv, &mut rng);
        let chosen = priced(x.mv.clone(), price).map_err(|e| e.message)?;
        let decoded =
            g.rl_g1846_move_for_index(x.index, price, policy).map_err(|e| format!("{}: decode: {e}", at(n)))?;
        if format!("{:?}", decoded.action) != format!("{:?}", chosen.action) || decoded.price != chosen.price {
            return Err(format!("{}: decode({}) = {:?}, not {:?}", at(n), x.index, decoded.action, chosen.action));
        }
        st.decoded += 1;
        let (block, _) = move_key(&g, &chosen).map_err(|e| e.message)?;
        *st.played_by_block.entry(block).or_default() += 1;
        let wire = g.g1846_move_wire(&chosen);
        let mut by_move = g.clone_for_search();
        by_move.g1846_apply_move(&chosen).map_err(|e| format!("{}: apply {:?}: {e}", at(n), chosen.action))?;
        let logged =
            g.rl_g1846_apply_index(x.index, price, policy).map_err(|e| format!("{}: apply index: {e}", at(n)))?;
        if logged != wire || g.action_log.last() != Some(&wire) {
            return Err(format!("{}: logged {logged} for {wire}", at(n)));
        }
        let (a, b) = (digest(&g), digest(&by_move));
        if a != b {
            let i = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
            let ctx = |s: &str| s[i.saturating_sub(200)..(i + 200).min(s.len())].to_string();
            return Err(format!(
                "{}: apply by index != apply by move for {:?}\n  by index: ...{}...\n  by move:  ...{}...",
                at(n),
                chosen.action,
                ctx(&a),
                ctx(&b)
            ));
        }
    }
    st.finished = g.finished as usize;
    if !g.finished {
        return Err(format!("{}: the walk did not end in {max_moves} moves", at(max_moves)));
    }
    Ok(st)
}

pub(crate) type Walk = (usize, u64, &'static [&'static str], CrossPlayerPolicy);

/// Walks on a few threads (`G1846_INDEX_THREADS`, default 8: the machine is
/// shared); all must pass.
pub(crate) fn run(walks: Vec<Walk>, max_moves: usize) -> Stats {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let threads: usize = std::env::var("G1846_INDEX_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, Result<Stats, String>)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, walks.len().max(1)) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(p, seed, rules, pol)) = walks.get(i) else { break };
                let r = std::panic::catch_unwind(|| index_walk(p, seed, rules, max_moves, pol))
                    .unwrap_or_else(|_| Err(format!("PANIC in walk {p}p seed {seed} {rules:?} {pol:?}")));
                results.lock().unwrap().push((i, r));
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(i, _)| *i);
    let mut total = Stats::default();
    let mut failures = Vec::new();
    for (_, r) in results {
        match r {
            Ok(s) => total.merge(s),
            Err(e) => failures.push(e),
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    total
}

/// The rule sets: base, the two editions' options (exclusive), and the
/// issue / redeem timing option (`issue_until_dividends`, the engine's own:
/// Ruby's timing), alone and with an edition.
const RULES: [&[&str]; 5] =
    [&[], &["first_ed"], &["second_ed_co"], &["issue_until_dividends"], &["second_ed_co", "issue_until_dividends"]];

/// `seeds` walks per (player count 3-5, rule set, policy).
pub(crate) fn walks(seeds: u64) -> Vec<Walk> {
    let mut w = Vec::new();
    for p in 3..=5usize {
        for (ri, rules) in RULES.iter().enumerate() {
            for k in 1..=seeds {
                let seed = 46_000 + k * 104_729 + 100 * ri as u64 + p as u64;
                w.push((p, seed, *rules, CrossPlayerPolicy::RESTRICTED));
                w.push((p, seed + 7_000, *rules, CrossPlayerPolicy::RULES));
            }
        }
    }
    w
}

fn report(st: &Stats, what: &str) {
    eprintln!("1846 index fuzz ({what}): {st:#?}");
}

/// Every player count x rule set x policy, one seed each, every game to its
/// end.
#[test]
fn index_fuzz_1846() {
    let st = run(walks(1), 3000);
    report(&st, "1 seed");
    assert_eq!(st.finished, st.walks);
    for block in [
        "Pass",
        "Draft",
        "Par",
        "BuyShares",
        "SellShares",
        "IssueShares",
        "RedeemShares",
        "BuyCompany",
        "Assign",
        "PlaceToken",
        "BuyTrain.depot",
        "BuyTrain.corp",
        "DiscardTrain",
        "Dividend",
        "RunRoutes",
        "LayTile",
    ] {
        assert!(st.by_block.get(block).copied().unwrap_or(0) > 0, "never offered: {block}: {:?}", st.by_block);
    }
}

/// The verification run behind `docs/rl_descriptors.md`'s numbers:
/// `G1846_INDEX_SEEDS=5 cargo test --release --no-default-features
/// rl::g1846::tests::index_fuzz_many -- --ignored --nocapture`.
#[test]
#[ignore]
fn index_fuzz_many() {
    let seeds: u64 = std::env::var("G1846_INDEX_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let st = run(walks(seeds), 3000);
    report(&st, &format!("{seeds} seeds x 2 policies per player count and rule set"));
    assert_eq!(st.finished, st.walks);
}
