//! 1871's layout from title data, and the index function against the
//! generator (design §2.8): every move the index API offers has an index, a
//! state's indices are distinct, each index's descriptor says what its move
//! does, decode(index) gives back the move, applying by index leaves the
//! same state as applying the move, both ends of every price range apply,
//! and the train moves the API drops (one per type) are interchangeable.

use std::collections::{BTreeMap, HashMap, HashSet};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::super::descriptor::{flags, Descriptor, EntKind, Family, PriceKind, CHOICES, NONE, PRICE_KINDS};
use super::super::generator::{price_cells, priced, IndexedMove};
use super::super::rl_layout;
use super::super::RlLayout;
use super::{find_train, is_unran, move_key, per_type_block, UB, VERSION};
use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::g1871::legal::Move;
use crate::g1871::split as sp;
use crate::g1871::Ent;
use crate::game::BaseGame;
use crate::title::g1871_data as data;
use crate::title::CrossPlayerPolicy;

const TITLE: &str = data::TITLE;

fn lo() -> &'static RlLayout {
    rl_layout(TITLE).unwrap_or_else(|e| panic!("1871 is bridge-ready: {e}"))
}

pub(crate) fn new_game(players: usize, seed: u64, rules: &[&str]) -> BaseGame {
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
            "Bid" => Some(PriceKind::Bid),
            "BuyCompany" => Some(PriceKind::CompanyPurchase),
            "BuyTrain.corp" | "BuyTrain.corp.unran" => Some(PriceKind::TrainTransfer),
            "Choose.money" => Some(PriceKind::Amount),
            _ => None,
        };
        assert_eq!(b.spec.price, want, "{}", b.spec.name);
        assert_eq!(b.spec.flags & flags::UNRAN_TRAIN != 0, b.spec.name.ends_with(".unran"), "{}", b.spec.name);
    }
    assert_eq!(lo.vocab.trains, vec!["2H", "3H", "4H", "5H", "6H", "2+", "3+", "4+", "7", "D"]);
    assert_eq!(&lo.vocab.companies[12..], &["P1", "P2", "P3", "P4", "P5", "P6", "P7"], "the PEIR companies follow");
    assert_eq!(lo.vocab.corporations.len(), 14);
    let lays: u32 = lo.blocks.iter().filter(|b| b.spec.family == Family::LayTile).map(|b| b.size).sum();
    eprintln!(
        "1871 {}: {} indices ({} lays, {:.1}%), {} blocks, fingerprint {}",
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
    let slots = super::super::g1846::city_slots(crate::title::resolve(TITLE));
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
    let ch = |d: &Descriptor| (d.choice >= 0).then(|| CHOICES[d.choice as usize]);
    let d = lo.descriptors[lo.index_of("Offer", &["P3"]).unwrap() as usize];
    assert_eq!((d.family_enum(), ent(&d, 0), d.price_kind), (Family::Offer, Some("P3"), NONE));
    assert!(lo.index_of("Offer", &["KM"]).is_none(), "the King's Mail is never auctioned");
    let d = lo.descriptors[lo.index_of("Bid", &["UB"]).unwrap() as usize];
    assert_eq!((d.family_enum(), ent(&d, 0), d.price_kind), (Family::BidCompany, Some("UB"), PriceKind::Bid.id()));
    let d = lo.descriptors[lo.index_of("Par", &["MS", "74"]).unwrap() as usize];
    assert_eq!((ent(&d, 0), d.param, d.via), (Some("MS"), 74, NONE));
    assert!(lo.index_of("Par", &["PEIR", "80"]).is_none() && lo.index_of("Par", &["CB", "80"]).is_none());
    let d = lo.descriptors[lo.index_of("Par.ub", &[UB, "C", "58"]).unwrap() as usize];
    assert_eq!((d.family_enum(), v.companies[d.via as usize], ent(&d, 0), d.param), (Family::Par, "UB", Some("C"), 58));
    let d = lo.descriptors[lo.index_of("BuyShares.ub", &[UB, "PEIR", "source:market"]).unwrap() as usize];
    assert_eq!(
        (d.family_enum(), v.companies[d.via as usize], ent(&d, 0), ch(&d)),
        (Family::BuyShares, "UB", Some("PEIR"), Some("source:market"))
    );
    let d = lo.descriptors[lo.index_of("SellShares", &["PEIR", "33"]).unwrap() as usize];
    assert_eq!((ent(&d, 0), d.param), (Some("PEIR"), 33));
    let d = lo.descriptors[lo.index_of("SellShares.ub", &[UB, "So", "30"]).unwrap() as usize];
    assert_eq!((v.companies[d.via as usize], ent(&d, 0), d.param), ("UB", Some("So"), 30));
    let d = lo.descriptors[lo.index_of("ExchangeShares", &["IB", "Gt"]).unwrap() as usize];
    assert_eq!((d.family_enum(), v.companies[d.via as usize], ent(&d, 0)), (Family::ExchangeShares, "IB", Some("Gt")));
    // the company SB (Shipbuilding) and the corporation SB (Stratford Branch)
    let d = lo.descriptors[lo.index_of("ExchangeShares", &["SB", "SB"]).unwrap() as usize];
    assert_eq!((d.via, d.ent0_kind), (v.companies.iter().position(|c| *c == "SB").unwrap() as i32, 1));
    let d = lo.descriptors[lo.index_of("Split", &["HRB"]).unwrap() as usize];
    assert_eq!((d.family_enum(), ent(&d, 0)), (Family::Split, Some("HRB")));
    assert!(lo.index_of("Split", &["PEIR"]).is_none(), "the PEIR never splits");
    let d = lo.descriptors[lo.index_of("Choose.branch", &["WB", "split:branch"]).unwrap() as usize];
    assert_eq!((d.family_enum(), ent(&d, 0), ch(&d)), (Family::Choose, Some("WB"), Some("split:branch")));
    let d = lo.descriptors[lo.index_of("Choose.token", &["L16.0", "split:token"]).unwrap() as usize];
    assert_eq!((v.hexes[d.hex as usize], d.city, ch(&d)), ("L16", 0, Some("split:token")));
    let d = lo.descriptors[lo.index_of("Choose.par", &["65", "split:par"]).unwrap() as usize];
    assert_eq!((d.param, ch(&d)), (65, Some("split:par")));
    let d = lo.descriptors[lo.index_of("Choose.train.unran", &["4+", "split:train"]).unwrap() as usize];
    assert_eq!((ent(&d, 0), ch(&d), d.flags), (Some("4+"), Some("split:train"), flags::UNRAN_TRAIN));
    let d = lo.descriptors[lo.index_of("Choose.money", &["split:money"]).unwrap() as usize];
    assert_eq!((ch(&d), d.price_kind), (Some("split:money"), PriceKind::Amount.id()));
    let d = lo.descriptors[lo.index_of("Choose.split", &["split:hunslet_no"]).unwrap() as usize];
    assert_eq!((d.family_enum(), ch(&d)), (Family::Choose, Some("split:hunslet_no")));
    let d = lo.descriptors[lo.index_of("BuyCompany", &["HSE"]).unwrap() as usize];
    assert_eq!((ent(&d, 0), d.price_kind), (Some("HSE"), PriceKind::CompanyPurchase.id()));
    assert!(lo.index_of("BuyCompany", &["RA"]).is_none(), "only the Hunslet is sold to a corporation");
    let d = lo.descriptors[lo.index_of("BuyTrain.depot:HSE", &["HSE", "5H"]).unwrap() as usize];
    assert_eq!((d.family_enum(), v.companies[d.via as usize], ent(&d, 0)), (Family::BuyTrainDepot, "HSE", Some("5H")));
    let d = lo.descriptors[lo.index_of("BuyTrain.corp.unran", &["A", "4+"]).unwrap() as usize];
    assert_eq!(
        (d.family_enum(), ent(&d, 0), ent(&d, 1), d.flags, d.price_kind),
        (Family::BuyTrainCorp, Some("A"), Some("4+"), flags::UNRAN_TRAIN, PriceKind::TrainTransfer.id())
    );
    assert!(lo.index_of("DiscardTrain.unran", &["3H"]).is_none(), "only a 4+ is told apart unrun");
    let d = lo.descriptors[lo.index_of("IssueShares", &["40"]).unwrap() as usize];
    assert_eq!((d.family_enum(), d.param, d.ent0), (Family::IssueShares, 40, NONE));
    let d = lo.descriptors[lo.index_of("LayTile", &["L16", "7", "2"]).unwrap() as usize];
    assert_eq!((v.hexes[d.hex as usize], v.tiles[d.tile as usize], d.rot), ("L16", "7", 2));
}

/// The 1830 factored path refuses 1871; the generator API takes it (and only
/// with 1871's move type).
#[test]
fn the_index_paths_stay_apart() {
    let mut g = new_game(4, 1, &[]);
    let msg = |e: crate::actions::GameError| e.message;
    assert!(msg(g.factored_layout().err().unwrap()).contains("generator"));
    assert!(g.rl_generator_layout().is_ok());
    assert!(!g.rl_g1871_indexed_moves(CrossPlayerPolicy::RESTRICTED).unwrap().is_empty());
    assert!(g.rl_indexed_moves(CrossPlayerPolicy::RESTRICTED).is_err(), "the 1867 move type refuses 1871");
    assert!(g.rl_g1822_indexed_moves(CrossPlayerPolicy::RESTRICTED).is_err(), "the 1822 move type refuses 1871");
    assert!(g.rl_g1846_indexed_moves(CrossPlayerPolicy::RESTRICTED).is_err(), "the 1846 move type refuses 1871");
    let t = crate::title::resolve(TITLE);
    assert!(t.rl_layout_ready() && !t.rl_encoder_ready());
}

/// The shared ability maps give 1871 nothing, in every build: as 1846's (see
/// `rl::g1846::tests::shared_company_abilities_stay_empty_for_1846`), 1871
/// is in the RL registry natively but a rules title in the site's wasm build,
/// so its `CompanyDef::abilities` must stay empty (1871 reads its own
/// `COMPANY_ABILITIES`).
#[test]
fn shared_company_abilities_stay_empty_for_1871() {
    use crate::title::GameTitle;
    let t = crate::title::g1871::G1871;
    assert!(crate::title::all_titles().iter().any(|x| x.name() == TITLE));
    for c in t.rl_companies() {
        assert!(c.abilities.is_empty(), "{}", c.sym);
        assert!(crate::abilities::company_abilities(TITLE, c.sym).is_empty(), "{}", c.sym);
        assert!(crate::abilities::blocks_hexes(TITLE, c.sym).is_none(), "{}", c.sym);
        assert!(!crate::abilities::no_buy(TITLE, c.sym), "{}", c.sym);
    }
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
    let ent_of = g.g1871_entity_typed(m.action.entity_id(), m.pending.entity_type.as_deref());
    let for_ub = m.pending.purchase_for == Some(-1);
    check((for_ub || ent_of == Ent::UnionBank) == (via == Some(UB)), "the Union Bank's moves name it as via")?;
    if for_ub {
        check(m.pending.borrow_from.is_some(), "a Union Bank purchase names its lender")?;
    }
    let unran_flag = d.flags & flags::UNRAN_TRAIN != 0;
    let train = |id: &str| -> Result<(Option<String>, String, bool), String> {
        let (at, t) = find_train(g, id).ok_or("unknown train")?;
        Ok((at, t.name.clone(), is_unran(g, t)))
    };
    use Action as A;
    match (d.family_enum(), &m.action) {
        (Family::Pass, A::Pass { .. }) => Ok(()),
        (Family::Offer, A::Offer { entity_id, company_sym }) => check(
            e0 == Some(company_sym.as_str())
                && g.g71().unsold.get(&entity_id.parse::<u32>().unwrap_or(0)).map_or(false, |p| p.contains(company_sym)),
            "offer of the auctioneer's own company",
        ),
        (Family::BidCompany, A::Bid { company_sym, .. }) => check(
            e0 == Some(company_sym.as_str()) && g.r71().auction.auctioning.as_deref() == Some(company_sym.as_str()),
            "bid on the company up",
        ),
        (Family::Par, A::Par { corporation_sym, share_price, .. }) => {
            check(e0 == Some(corporation_sym.as_str()) && d.param == *share_price, "par")
        }
        (Family::BuyShares, A::BuyShares { corporation_sym, share_indices, .. }) => {
            let st = g.g71();
            let si = st.shares.find(corporation_sym, share_indices[0] as u32).ok_or("no certificate")?;
            let s = &st.shares.all[si];
            let src = if s.owner.is_market() {
                "source:market"
            } else if s.owner == EntityId::corporation(corporation_sym) {
                "source:ipo"
            } else {
                return Err("certificate holder".into());
            };
            check(
                matches!(ent_of, Ent::Player(_)) && e0 == Some(corporation_sym.as_str()) && choice == Some(src),
                "buy shares",
            )
        }
        (Family::ExchangeShares, A::BuyShares { entity_id, corporation_sym, .. }) => check(
            matches!(ent_of, Ent::Company(_)) && via == Some(entity_id.as_str()) && e0 == Some(corporation_sym.as_str()),
            "exchange",
        ),
        (Family::SellShares, A::SellShares { corporation_sym, percent, .. }) => check(
            (matches!(ent_of, Ent::Player(_)) || (ent_of == Ent::UnionBank && via == Some(UB)))
                && e0 == Some(corporation_sym.as_str())
                && d.param == *percent as i32,
            "sell",
        ),
        (Family::IssueShares, A::SellShares { entity_id, corporation_sym, percent, .. }) => {
            check(entity_id == corporation_sym && d.param == *percent as i32 && e0.is_none(), "issue")
        }
        (Family::Split, A::Split { corporation_sym, .. }) => check(e0 == Some(corporation_sym.as_str()), "split"),
        (Family::Choose, A::Choose { choice: c, .. }) => {
            let parent = g.r71().split_corporation.clone().ok_or("a choice outside the split")?;
            match g.r71().split {
                sp::SPLIT_PICK_BRANCH => check(choice == Some("split:branch") && e0 == Some(c.as_str()), "branch"),
                sp::SPLIT_PICK_TOKENS if c == "done" => check(choice == Some("split:tokens_done"), "tokens done"),
                sp::SPLIT_PICK_TOKENS => {
                    let t = &g.corporations[g.g1871_ci(&parent)].tokens[c.parse::<usize>().map_err(|_| "token")?];
                    check(choice == Some("split:token") && hex == Some(t.city_hex_id.as_str()), "token")
                }
                sp::SPLIT_PICK_PAR => {
                    let at = g.g71().market.by_id(c).ok_or("cell")?;
                    check(choice == Some("split:par") && Some(d.param) == g.g71().market.cell(at).map(|x| x.price), "par")
                }
                sp::SPLIT_PICK_TRAINS if c == "done" => check(choice == Some("split:trains_done"), "trains done"),
                sp::SPLIT_PICK_TRAINS => {
                    let (at, name, unran) = train(c)?;
                    check(
                        choice == Some("split:train")
                            && e0 == Some(name.as_str())
                            && unran == unran_flag
                            && at.as_deref() == Some(parent.as_str()),
                        "train",
                    )
                }
                sp::SPLIT_PICK_MONEY => check(
                    choice == Some("split:money") && d.price_kind == PriceKind::Amount.id(),
                    "money",
                ),
                sp::SPLIT_PICK_HUNSLET => check(
                    choice == Some(if c == "yes" { "split:hunslet_yes" } else { "split:hunslet_no" }),
                    "hunslet",
                ),
                s => Err(format!("a choice in split state {s}")),
            }
        }
        (Family::BuyCompany, A::BuyCompany { company_sym, .. }) => {
            check(e0 == Some(company_sym.as_str()) && d.price_kind == PriceKind::CompanyPurchase.id(), "buy company")
        }
        (Family::PlaceToken, A::PlaceToken { hex_id, city_index, .. }) => {
            check(via.is_none() && hex == Some(hex_id.as_str()) && d.city == *city_index as i32, "token city")
        }
        (Family::LayTile, A::LayTile { hex_id, tile_id, rotation, .. }) => check(
            via.is_none()
                && hex == Some(hex_id.as_str())
                && tile == Some(super::super::g1846::tile_name(tile_id))
                && d.rot == *rotation as i32,
            "lay",
        ),
        (Family::BuyTrainDepot, A::BuyTrain { train_name: id, from, .. }) => {
            let (at, name, _) = train(id)?;
            check(at.is_none() && from == "depot" && e0 == Some(name.as_str()) && via.is_none(), "depot")
        }
        (Family::BuyTrainDepot, A::PurchaseTrain { entity_id }) => {
            let t = g.g1871_depot_trains().into_iter().next().ok_or("no depot train")?;
            check(via == Some(entity_id.as_str()) && e0 == Some(t.name.as_str()), "the Hunslet's train")
        }
        (Family::BuyTrainCorp, A::BuyTrain { train_name: id, from, .. }) => {
            let (at, name, unran) = train(id)?;
            check(
                at.as_deref() == Some(from.as_str())
                    && e0 == Some(from.as_str())
                    && e1 == Some(name.as_str())
                    && unran == unran_flag
                    && d.price_kind == PriceKind::TrainTransfer.id(),
                "corp train",
            )
        }
        (Family::DiscardTrain, A::DiscardTrain { train_name: id, .. }) => {
            let (_, name, unran) = train(id)?;
            check(e0 == Some(name.as_str()) && unran == unran_flag, "discard")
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
        "g1871": g.g1871,
    });
    canon(&mut v);
    v.to_string()
}

/// [`digest`] with every train id replaced by its type's name (and, for a
/// 4+, whether it has ever run), every list of trains as a multiset, every
/// train's `operated` flag cleared, and `ever_operated` kept for the 4+ only
/// (the one type whose history a rule reads: `G1871#rust`): two states that
/// differ only in WHICH of several interchangeable trains moved compare
/// equal.
fn digest_by_type(g: &BaseGame) -> String {
    let mut g = g.clone_for_search();
    let ever: Vec<String> = g.g71().trains.ever_operated.clone();
    let mut type_of: HashMap<String, String> = HashMap::new();
    let mut by_type = |t: &mut crate::entities::Train| {
        let ran = super::UNRAN_TYPES.contains(&t.name.as_str()) && ever.contains(&t.id);
        let ty = format!("{}#{}", t.name, if ran { "ran" } else { "" });
        type_of.insert(t.id.clone(), ty.clone());
        t.id = ty;
        t.operated = false;
    };
    for c in &mut g.corporations {
        c.trains.iter_mut().for_each(&mut by_type);
        c.trains.sort_by(|a, b| a.id.cmp(&b.id));
    }
    g.depot.trains.iter_mut().chain(g.depot.discarded.iter_mut()).for_each(&mut by_type);
    if let Some(st) = g.g1871.as_deref_mut() {
        st.trains.removed.iter_mut().for_each(&mut by_type);
        st.trains.removed.sort_by(|a, b| a.id.cmp(&b.id));
        st.trains.ghosts.iter_mut().for_each(|(_, t)| by_type(t));
        st.trains.ghosts.sort_by(|a, b| (&a.0, &a.1.id).cmp(&(&b.0, &b.1.id)));
        st.trains.ever_operated.retain(|id| type_of.get(id).map_or(false, |t| t.ends_with("#ran")));
        for list in [&mut st.trains.obsolete, &mut st.trains.unbuyable, &mut st.trains.ever_operated] {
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

/// A random price of a ranged move: an end half the time, else on its grid.
fn random_price(m: &Move, rng: &mut StdRng) -> Option<i32> {
    let r = m.price?;
    let steps = (r.hi - r.lo) / r.step.max(1);
    Some(match rng.gen_range(0..4) {
        0 => r.lo,
        1 => r.lo + r.step.max(1) * steps,
        _ => r.lo + r.step.max(1) * rng.gen_range(0..=steps),
    })
}

/// The moves the index API drops (one per train type) against the ones it
/// keeps: each dropped move leaves the state its kept twin leaves, train
/// ids aside. Returns how many were dropped.
fn check_dropped(g: &BaseGame, kept: &[IndexedMove<Move>], policy: CrossPlayerPolicy) -> Result<usize, String> {
    let full = g.clone_for_search().g1871_legal_moves_with(policy);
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
                if k.price != m.price {
                    return Err(format!("dropped {:?} prices unlike its twin {:?}", m.action, k.action));
                }
                let mut a = g.clone_for_search();
                let mut b = g.clone_for_search();
                a.g1871_apply_move(k).map_err(|e| e.message)?;
                b.g1871_apply_move(&m).map_err(|e| e.message)?;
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
/// 1871 tests encode the walks' positions.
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
    let mut rng = StdRng::seed_from_u64(seed ^ 0x1871_5A5A);
    let mut st = Stats { walks: 1, ..Stats::default() };
    let at = |n: usize| format!("1871 {players}p seed {seed} {rules:?} {policy:?} move {n}");
    for n in 0..max_moves {
        observe(&g);
        if g.finished {
            break;
        }
        let indexed: Vec<IndexedMove<Move>> =
            g.rl_g1871_indexed_moves(policy).map_err(|e| format!("{}: {e}", at(n)))?;
        if indexed.is_empty() {
            return Err(format!("{}: no legal moves", at(n)));
        }
        st.states += 1;
        st.max_legal = st.max_legal.max(indexed.len());
        st.dropped_same_type += check_dropped(&g, &indexed, policy).map_err(|e| format!("{}: {e}", at(n)))?;
        for x in &indexed {
            let d = lo.descriptors[x.index as usize];
            agrees(lo, &d, &g, &x.mv)
                .map_err(|e| format!("{}: index {} {:?} {:?}: {e}\n{d:?}", at(n), x.index, x.mv.action, x.mv.pending))?;
            let block = lo.block_of(x.index).unwrap().spec.name.clone();
            *st.by_block.entry(block).or_default() += 1;
            if let Some(r) = x.mv.price {
                // a range on the move's own grid, priced through the kind's cells
                let kind = PRICE_KINDS[d.price_kind as usize];
                if r.lo > r.hi || r.step < 1 || (r.hi - r.lo) % r.step != 0 || price_cells(kind, r).is_none() {
                    return Err(format!("{}: {:?}: range {r:?}", at(n), x.mv.action));
                }
                for p in [r.lo, r.hi] {
                    let mut c = g.clone_for_search();
                    c.g1871_apply_move(&x.mv.with_price(p)).map_err(|e| {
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
            g.rl_g1871_move_for_index(x.index, price, policy).map_err(|e| format!("{}: decode: {e}", at(n)))?;
        if format!("{:?}", decoded.action) != format!("{:?}", chosen.action)
            || decoded.price != chosen.price
            || format!("{:?}", decoded.pending) != format!("{:?}", chosen.pending)
        {
            return Err(format!("{}: decode({}) = {:?}, not {:?}", at(n), x.index, decoded.action, chosen.action));
        }
        st.decoded += 1;
        let (block, _) = move_key(&g, &chosen).map_err(|e| e.message)?;
        *st.played_by_block.entry(block).or_default() += 1;
        let wire = g.g1871_move_wire(&chosen);
        let mut by_move = g.clone_for_search();
        by_move.g1871_apply_move(&chosen).map_err(|e| format!("{}: apply {:?}: {e}", at(n), chosen.action))?;
        let logged =
            g.rl_g1871_apply_index(x.index, price, policy).map_err(|e| format!("{}: apply index: {e}", at(n)))?;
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
        if !g.g71().leniencies.is_empty() {
            return Err(format!("{}: a Ruby leniency taken: {:?}", at(n), g.g71().leniencies));
        }
    }
    st.finished = g.finished as usize;
    if !g.finished {
        return Err(format!("{}: the walk did not end in {max_moves} moves", at(max_moves)));
    }
    Ok(st)
}

pub(crate) type Walk = (usize, u64, &'static [&'static str], CrossPlayerPolicy);

/// Walks on a few threads (`G1871_INDEX_THREADS`, default 8: the machine is
/// shared); all must pass.
pub(crate) fn run(walks: Vec<Walk>, max_moves: usize) -> Stats {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let threads: usize = std::env::var("G1871_INDEX_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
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

/// The rule sets: the code's readings (the rules RL trains and imports
/// with: the user, 2026-12-01), and every printed-rules option at once (the
/// layout must hold whatever the options do: a bid on the $5 grid, the
/// treasury-first forced buy, ...).
pub(crate) const RULES: [&[&str]; 2] = [
    &[],
    &[
        "pdf_km_revenue",
        "pdf_bid_multiple_of_5",
        "pdf_forced_buy_ties_from_auctioneer",
        "pdf_first_sr_ties_from_last_auctioneer",
        "pdf_unlimited_pool",
        "pdf_no_presidents_certificate_sale",
        "pdf_presidency_ties_in_turn_order",
        "pdf_vr_owner_only",
        "pdf_ub_emr_order",
        "pdf_emr_treasury_first",
        "pdf_starting_cash",
        "pdf_private_values",
    ],
];

/// `seeds` walks per (player count 3-4, policy) under the code's rules, and
/// one per player count under every printed-rules option (`options`).
pub(crate) fn walks(seeds: u64, options: bool) -> Vec<Walk> {
    let mut w = Vec::new();
    for p in 3..=4usize {
        for k in 1..=seeds {
            let seed = 71_000 + k * 104_729 + p as u64;
            w.push((p, seed, RULES[0], CrossPlayerPolicy::RESTRICTED));
            w.push((p, seed + 7_000, RULES[0], CrossPlayerPolicy::RULES));
        }
        if options {
            let seed = 79_000 + p as u64;
            w.push((p, seed, RULES[1], CrossPlayerPolicy::RESTRICTED));
            w.push((p, seed + 7_000, RULES[1], CrossPlayerPolicy::RULES));
        }
    }
    w
}

fn report(st: &Stats, what: &str) {
    eprintln!("1871 index fuzz ({what}): {st:#?}");
}

/// 3 and 4 players x both policies under the code's rules (two seeds each)
/// and every printed-rules option (one each), every game to its end.
#[test]
fn index_fuzz_1871() {
    let st = run(walks(2, true), 4000);
    report(&st, "2 seeds + the options");
    assert_eq!(st.finished, st.walks);
    for block in [
        "Pass",
        "Offer",
        "Bid",
        "Par",
        "BuyShares",
        "SellShares",
        "ExchangeShares",
        "Split",
        "Choose.branch",
        "Choose.par",
        "Choose.money",
        "Choose.split",
        "PlaceToken",
        "BuyTrain.depot",
        "BuyTrain.corp",
        "Dividend",
        "RunRoutes",
        "LayTile",
    ] {
        assert!(st.by_block.get(block).copied().unwrap_or(0) > 0, "never offered: {block}: {:?}", st.by_block);
    }
}

/// The verification run behind `docs/rl_descriptors.md`'s numbers:
/// `G1871_INDEX_SEEDS=10 cargo test --release --no-default-features
/// rl::g1871::tests::index_fuzz_many -- --ignored --nocapture`.
#[test]
#[ignore]
fn index_fuzz_many() {
    let seeds: u64 = std::env::var("G1871_INDEX_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(10);
    let st = run(walks(seeds, true), 4000);
    report(&st, &format!("{seeds} seeds x 2 policies per player count, + the options"));
    assert_eq!(st.finished, st.walks);
}
