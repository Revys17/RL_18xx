//! 1846's RL layout (`1846-v1`, `docs/rl_descriptors.md` §10): a registry
//! layout whose blocks and axes come from the title data (the `GameTitle`
//! and the 1846 family table: the companies' abilities, the trains' N/M
//! variants, the market's par cells), and the index function that maps a
//! move of 1846's legal-move generator (`g1846/legal.rs`, `legal_or.rs`) to
//! its index.
//!
//! Every move the index API offers maps to exactly one index; a state's
//! moves map to distinct indices (the fuzz in the tests verifies both). A
//! price-bearing move (a company bought at $1 .. face, another
//! corporation's train at $1 .. the buyer's cash) is ONE index whose legal
//! range comes from the move; its price goes to a price head. What a move
//! needs beyond its index is state: whose pass it is, which certificate a
//! buy takes, a token's or a lay's cost, the draft card's price.
//!
//! Schema use (the appended ids are 1846's, `descriptor.rs`):
//!
//! * **The draft** (blind: the chooser is offered only their own cards) is
//!   the appended family `Draft`, `ent0` = the card (a private, a minor's
//!   card MS / BIG4, or a Pass card); its pass on the last card is `Pass`.
//! * **Train variants**: a train's type is its current name (the vocabulary
//!   lists the N/M variants after each train: `GameTitle::rl_train_types`),
//!   and the train field names the type the BUYER gets. Ruby lets a buyer
//!   take another corporation's train, or a discarded one, as either variant
//!   of its pair, so a purchase that turns the train into its other variant
//!   is its own block (`BuyTrain.pool.variant`, `BuyTrain.corp.variant`,
//!   choice `train_variant:other`: the train taken is the other variant of
//!   the one named). The depot's next train is always its base type; its
//!   variants are named directly (`BuyTrain.depot` 4 or 3/5, as 1822 names
//!   the L card's 2).
//! * **One move per train type**: 1846's generator offers every train of a
//!   crowded corporation to discard and every train another corporation
//!   holds; trains of one type are interchangeable (the type is the name, so
//!   the variant too), so the index API keeps the first of each
//!   ([`rl_moves`]), as the 1867 and 1822 generators offer one per type. The
//!   fuzz checks that the moves it drops leave the same state as the one it
//!   keeps, train ids aside.
//! * The receivership buy of the president's certificate in the pool is
//!   `BuyShares.president` (flag `president_cert`); a corporation's issue,
//!   emergency issue and redemption are `IssueShares` / `RedeemShares`
//!   (percent); a president's emergency sale is `SellShares`; company lays
//!   (LSL, MC, O&I, Little Miami) and C&WI's token have `via`; the
//!   assignments (MPC, the Steamboat, Boomtown) are `Assign` to a hex or
//!   (`Assign.corporation`) to a corporation or minor.

use std::collections::{BTreeSet, HashSet};

use super::descriptor::{flags, EntKind, Family, PriceKind};
use super::layout::{Axis, BlockSpec, RlLayout, Vocab};
use crate::actions::{Action, DividendKind, GameError};
use crate::entities::EntityId;
use crate::g1846::abilities::AbilityDef;
use crate::g1846::family::Family as G1846Family;
use crate::g1846::legal::Move;
use crate::g1846::trains::TrainAt;
use crate::g1846::Ent;
use crate::game::BaseGame;
use crate::title::{CorpType, CrossPlayerPolicy, GameTitle, MarketZone};

/// The layout version. Bump it (and re-convert data) whenever an index
/// changes meaning; the fingerprint test pins it.
pub const VERSION: &str = "1846-v1";

/// The dividend kinds the Dividend step offers (generator order).
const DIVIDENDS: [&str; 3] = ["dividend:payout", "dividend:half", "dividend:withhold"];
const SOURCES: [&str; 2] = ["source:ipo", "source:market"];
/// A train bought as the other variant of its N/M pair.
pub const VARIANT_OTHER: &str = "train_variant:other";

fn fam(title: &dyn GameTitle) -> Result<&'static G1846Family, String> {
    crate::g1846::family::family_of(title.name()).ok_or_else(|| format!("{}: not a 1846-family title", title.name()))
}

/// The companies whose abilities include one of `kind` (not passive), in
/// title order, with those abilities.
fn companies_with(title: &dyn GameTitle, f: &G1846Family, kind: &str) -> Vec<(&'static str, Vec<&'static AbilityDef>)> {
    let mut out = Vec::new();
    for c in title.companies() {
        let abs: Vec<&'static AbilityDef> =
            f.company_abilities_of(c.sym).iter().filter(|a| a.kind == kind && !a.passive).collect();
        if !abs.is_empty() {
            out.push((c.sym, abs));
        }
    }
    out
}

/// The market's par prices (cells of a par type), ascending.
fn par_prices(title: &dyn GameTitle) -> Vec<i32> {
    let mut v: Vec<i32> = title
        .market_grid()
        .iter()
        .flatten()
        .flatten()
        .filter(|c| c.zones.iter().any(|z| matches!(z, MarketZone::Par | MarketZone::Par1 | MarketZone::Par2)))
        .map(|c| c.price)
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// City slots `(hex, city)` in map order: every hex gets as many slots as
/// the most cities any tile of the title has (its manifest and every
/// preprinted tile: Chicago's four), so no upgrade or company token can
/// name a slot the layout lacks (the 1822 family's superset). A token's
/// `city` is the city's position on the hex's current tile.
pub fn city_slots(title: &dyn GameTitle) -> Vec<(&'static str, usize)> {
    let ids: Vec<u32> = vec![1, 2, 3];
    let names = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
    let g = BaseGame::build_titled(title.name(), ids, names);
    let catalog = title.tile_catalog();
    let mut most = 1usize;
    for (name, _) in title.tile_counts() {
        if let Some(d) = catalog.get(name) {
            most = most.max(BaseGame::tile_from_def(d, 0).cities.len());
        }
    }
    for h in &g.hexes {
        most = most.max(h.tile.cities.len());
    }
    let mut out = Vec::new();
    for def in title.hex_definitions() {
        out.extend((0..most).map(|c| (def.coord, c)));
    }
    out
}

/// The train types that have an N/M partner (both of each pair), in
/// vocabulary order.
fn variant_types(f: &G1846Family, vocab: &Vocab) -> Vec<&'static str> {
    vocab
        .trains
        .iter()
        .copied()
        .filter(|t| f.train_variants.iter().any(|(base, v, _, _, _)| base == t || v == t))
        .collect()
}

/// The block specs of `1846-v1`, in index order (the small blocks first,
/// the tile lays last).
pub fn block_specs(title: &dyn GameTitle) -> Result<Vec<BlockSpec>, String> {
    use Axis::*;
    let f = fam(title)?;
    let vocab = Vocab::for_title(title);
    let majors = || Axis::corporations(0, title, Some(CorpType::Major));
    // Majors and the minors (MS, BIG4): a train's seller, an assignment's
    // target.
    let corps = || Axis::corporations(0, title, None);
    let trains = |slot: u8| Axis::trains(slot, title);
    let unit = title
        .corporations()
        .iter()
        .filter(|c| c.corp_type == CorpType::Major)
        .flat_map(|c| c.shares.iter().copied())
        .min()
        .ok_or("no major shares")? as i32;
    // Every share unit up to 100% (the pool limit keeps sales, issues and
    // redemptions at 50% or less; the axis leaves room).
    let percents: Vec<i32> = (1..=100 / unit).map(|k| k * unit).collect();
    let cities = city_slots(title);
    let pass_cards: Vec<&'static str> = (f.pass_cards)().iter().map(|c| c.sym).collect();
    // The companies a corporation can buy: the privates and the minors'
    // cards (never a Pass card).
    let buyable: Vec<&'static str> = vocab.companies.iter().copied().filter(|c| !pass_cards.contains(c)).collect();
    let company_ent = |syms: Vec<&'static str>| Ent { slot: 0, kind: EntKind::Company, syms };
    let variants = variant_types(f, &vocab);
    if variants.is_empty() {
        return Err("no train variants in the family table".into());
    }

    let mut s: Vec<BlockSpec> = vec![
        BlockSpec::new("Pass", Family::Pass, vec![]),
        // The draft: every card (the privates, the minors' cards, the Pass
        // cards); the price is the state's.
        BlockSpec::new("Draft", Family::Draft, vec![Axis::companies(0, title, false)]),
        BlockSpec::new("Par", Family::Par, vec![majors(), Param(par_prices(title))]),
        BlockSpec::new("BuyShares", Family::BuyShares, vec![majors(), Choice(SOURCES.to_vec())]),
        // A receivership corporation's president's certificate in the pool
        // (bought as the site sends it: the certificate's 20%).
        BlockSpec::new("BuyShares.president", Family::BuyShares, vec![majors(), Choice(vec![SOURCES[1]])])
            .flagged(flags::PRESIDENT_CERT),
        BlockSpec::new("SellShares", Family::SellShares, vec![majors(), Param(percents.clone())]),
        // The operating corporation's own shares: an issue (IssueShares, or
        // the emergency issue in BuyTrain) or a redemption.
        BlockSpec::new("IssueShares", Family::IssueShares, vec![Param(percents.clone())]),
        BlockSpec::new("RedeemShares", Family::RedeemShares, vec![Param(percents)]),
        BlockSpec::new("BuyCompany", Family::BuyCompany, vec![company_ent(buyable)]).priced(PriceKind::CompanyPurchase),
    ];
    // Assignments: MPC's, the Steamboat's and Boomtown's hexes, and the
    // corporation (or minor) the Steamboat is assigned to.
    let assign_hex: Vec<&'static str> = companies_with(title, f, "assign_hexes").into_iter().map(|(c, _)| c).collect();
    if !assign_hex.is_empty() {
        s.push(BlockSpec::new("Assign", Family::Assign, vec![Via(assign_hex), Axis::map_hexes(title)]));
    }
    let assign_corp: Vec<&'static str> =
        companies_with(title, f, "assign_corporation").into_iter().map(|(c, _)| c).collect();
    if !assign_corp.is_empty() {
        s.push(BlockSpec::new("Assign.corporation", Family::Assign, vec![Via(assign_corp), corps()]));
    }
    // Tokens: the corporation's, then each company's (C&WI's in Chicago).
    s.push(BlockSpec::new("PlaceToken", Family::PlaceToken, vec![City(cities.clone())]));
    for (co, abs) in companies_with(title, f, "token") {
        let hexes: BTreeSet<&str> = abs.iter().flat_map(|a| a.hexes.iter().copied()).collect();
        let slots: Vec<(&'static str, usize)> = cities.iter().copied().filter(|(h, _)| hexes.contains(h)).collect();
        if slots.is_empty() {
            return Err(format!("{co}: a token ability without a city slot"));
        }
        s.push(BlockSpec::new(format!("PlaceToken:{co}"), Family::PlaceToken, vec![Via(vec![co]), City(slots)]));
    }
    // Trains (the type the buyer gets; `.variant`: the train taken is the
    // other variant of its pair).
    s.push(BlockSpec::new("BuyTrain.depot", Family::BuyTrainDepot, vec![trains(0)]));
    s.push(BlockSpec::new("BuyTrain.pool", Family::BuyTrainPool, vec![trains(0)]));
    s.push(BlockSpec::new(
        "BuyTrain.pool.variant",
        Family::BuyTrainPool,
        vec![Ent { slot: 0, kind: EntKind::Train, syms: variants.clone() }, Choice(vec![VARIANT_OTHER])],
    ));
    s.push(
        BlockSpec::new("BuyTrain.corp", Family::BuyTrainCorp, vec![corps(), trains(1)])
            .priced(PriceKind::TrainTransfer),
    );
    s.push(
        BlockSpec::new(
            "BuyTrain.corp.variant",
            Family::BuyTrainCorp,
            vec![corps(), Ent { slot: 1, kind: EntKind::Train, syms: variants }, Choice(vec![VARIANT_OTHER])],
        )
        .priced(PriceKind::TrainTransfer),
    );
    s.push(BlockSpec::new("DiscardTrain", Family::DiscardTrain, vec![trains(0)]));
    s.push(BlockSpec::new("Dividend", Family::Dividend, vec![Choice(DIVIDENDS.to_vec())]));
    s.push(BlockSpec::new("RunRoutes", Family::RunRoutes, vec![]));
    s.push(BlockSpec::new("Bankrupt", Family::Bankrupt, vec![]));
    // Tile lays: the operating corporation's, then each company's over the
    // hexes and tiles its abilities name (the manifest where none names any).
    let manifest = vocab.tiles.clone();
    s.push(BlockSpec::new("LayTile", Family::LayTile, vec![Axis::map_hexes(title), Axis::tiles(title), Rotation]));
    for (co, abs) in companies_with(title, f, "tile_lay") {
        let named_hexes: BTreeSet<&str> = abs.iter().flat_map(|a| a.hexes.iter().copied()).collect();
        let hexes: Vec<&'static str> = if abs.iter().any(|a| a.hexes.is_empty()) {
            vocab.hexes.clone()
        } else {
            vocab.hexes.iter().copied().filter(|h| named_hexes.contains(h)).collect()
        };
        let named_tiles: BTreeSet<&str> = abs.iter().flat_map(|a| a.tiles.iter().copied()).collect();
        let tiles: Vec<&'static str> = if abs.iter().any(|a| a.tiles.is_empty()) {
            manifest.clone()
        } else {
            manifest.iter().copied().filter(|t| named_tiles.contains(t)).collect()
        };
        s.push(BlockSpec::new(
            format!("LayTile:{co}"),
            Family::LayTile,
            vec![Via(vec![co]), Hex(hexes), Tile(tiles), Rotation],
        ));
    }
    Ok(s)
}

/// The layout.
pub fn registry(title: &'static dyn GameTitle) -> Result<RlLayout, String> {
    RlLayout::build(title.name(), VERSION, Vocab::for_title(title), block_specs(title)?)
}

/// A tile instance id's tile name ("57-3" -> "57").
pub(crate) fn tile_name(id: &str) -> &str {
    match id.rsplit_once('-') {
        Some((name, n)) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => id,
    }
}

fn is_company(g: &BaseGame, id: &str) -> bool {
    matches!(g.g1846_entity(id), Ent::Company(_))
}

/// The block and axis entries of a move: the index function of `1846-v1`
/// (with [`RlLayout::index_of`]). Reads the state BEFORE the move for what
/// the action names by id (a certificate's holder, a train's type and
/// where it is).
pub fn move_key(g: &BaseGame, m: &Move) -> Result<(String, Vec<String>), GameError> {
    use Action as A;
    let err = |what: &str| GameError::new(format!("{VERSION} cannot index {:?}: {what}", m.action));
    let k = |b: &str, e: Vec<String>| (b.to_string(), e);
    Ok(match &m.action {
        A::Pass { .. } => k("Pass", vec![]),
        A::Bid { company_sym, .. } => {
            if g.g1846.is_none() || g.r46().kind != crate::g1846::RoundKind::Draft {
                return Err(err("a bid outside the draft"));
            }
            k("Draft", vec![company_sym.clone()])
        }
        A::Par { corporation_sym, share_price, .. } => k("Par", vec![corporation_sym.clone(), share_price.to_string()]),
        A::BuyShares { entity_id, corporation_sym, percent, share_indices, .. } => {
            if entity_id == corporation_sym {
                k("RedeemShares", vec![percent.to_string()])
            } else {
                let i = *share_indices.first().ok_or_else(|| err("a buy without a certificate"))?;
                let s = g.g1846_share(corporation_sym, i as u32).ok_or_else(|| err("unknown certificate"))?;
                let src = if s.owner.is_market() {
                    SOURCES[1]
                } else if s.owner == EntityId::corporation(corporation_sym) {
                    SOURCES[0]
                } else {
                    return Err(err("a certificate neither in the treasury nor in the pool"));
                };
                let block = if s.president { "BuyShares.president" } else { "BuyShares" };
                k(block, vec![corporation_sym.clone(), src.to_string()])
            }
        }
        A::SellShares { entity_id, corporation_sym, percent, .. } => {
            if entity_id == corporation_sym {
                k("IssueShares", vec![percent.to_string()])
            } else {
                k("SellShares", vec![corporation_sym.clone(), percent.to_string()])
            }
        }
        A::BuyCompany { company_sym, .. } => k("BuyCompany", vec![company_sym.clone()]),
        A::Assign { entity_id, target, target_type } => {
            if target_type == "hex" {
                k("Assign", vec![entity_id.clone(), target.clone()])
            } else {
                k("Assign.corporation", vec![entity_id.clone(), target.clone()])
            }
        }
        A::PlaceToken { entity_id, hex_id, city_index } => {
            let slot = format!("{hex_id}.{city_index}");
            if is_company(g, entity_id) {
                (format!("PlaceToken:{entity_id}"), vec![entity_id.clone(), slot])
            } else {
                k("PlaceToken", vec![slot])
            }
        }
        A::LayTile { entity_id, hex_id, tile_id, rotation } => {
            let place = vec![hex_id.clone(), tile_name(tile_id).to_string(), rotation.to_string()];
            if is_company(g, entity_id) {
                let mut e = vec![entity_id.clone()];
                e.extend(place);
                (format!("LayTile:{entity_id}"), e)
            } else {
                k("LayTile", place)
            }
        }
        A::BuyTrain { train_name: id, from, variant, exchange, .. } => {
            if exchange.is_some() {
                return Err(err("1846 has no trade-in"));
            }
            let (at, t) = g.g1846_find_train(id).ok_or_else(|| err("unknown train"))?;
            // the type the buyer gets, and whether the train taken is the
            // other variant of its pair
            let got = variant.clone().unwrap_or_else(|| t.name.clone());
            let other = got != t.name;
            match at {
                TrainAt::Upcoming => {
                    if from != "depot" {
                        return Err(err("the depot's train from elsewhere"));
                    }
                    k("BuyTrain.depot", vec![got])
                }
                TrainAt::Discarded => {
                    if from != "depot" {
                        return Err(err("a discarded train from elsewhere"));
                    }
                    if other {
                        k("BuyTrain.pool.variant", vec![got, VARIANT_OTHER.to_string()])
                    } else {
                        k("BuyTrain.pool", vec![got])
                    }
                }
                TrainAt::Corp(owner) => {
                    if *from != owner {
                        return Err(err("a corporation's train sold by another"));
                    }
                    if other {
                        k("BuyTrain.corp.variant", vec![owner, got, VARIANT_OTHER.to_string()])
                    } else {
                        k("BuyTrain.corp", vec![owner, got])
                    }
                }
            }
        }
        A::DiscardTrain { train_name: id, .. } => {
            let (_, t) = g.g1846_find_train(id).ok_or_else(|| err("unknown train"))?;
            k("DiscardTrain", vec![t.name])
        }
        A::Dividend { kind, .. } => {
            let d = match kind {
                DividendKind::Payout => DIVIDENDS[0],
                DividendKind::Half => DIVIDENDS[1],
                DividendKind::Withhold => DIVIDENDS[2],
            };
            k("Dividend", vec![d.to_string()])
        }
        A::RunRoutes { .. } => k("RunRoutes", vec![]),
        A::Bankrupt { .. } => k("Bankrupt", vec![]),
        _ => return Err(err("no 1846 block for this action type")),
    })
}

/// The index of a generator move in `1846-v1`.
pub fn move_index(lo: &RlLayout, g: &BaseGame, m: &Move) -> Result<u32, GameError> {
    let (block, entries) = move_key(g, m)?;
    let refs: Vec<&str> = entries.iter().map(String::as_str).collect();
    lo.index_of(&block, &refs)
        .ok_or_else(|| GameError::new(format!("{VERSION}: {block} {entries:?} is not in the layout ({:?})", m.action)))
}

/// Whether a move picks one train of a type the state can hold several of
/// (a discard, another corporation's train): moves of these blocks with one
/// key are interchangeable.
fn per_type_block(block: &str) -> bool {
    matches!(block, "DiscardTrain" | "BuyTrain.corp" | "BuyTrain.corp.variant")
}

/// The index API's moves: the generator's (`g1846_legal_moves_with`), the
/// first of each train type kept where it offers every train
/// ([`per_type_block`]). Any other two moves with one key stay, so that
/// the index API raises on them (a layout bug the fuzz would find).
pub fn rl_moves(g: &mut BaseGame, policy: CrossPlayerPolicy) -> Result<Vec<Move>, GameError> {
    let moves = g.g1846_legal_moves_with(policy);
    let mut seen: HashSet<(String, Vec<String>)> = HashSet::new();
    let mut out = Vec::with_capacity(moves.len());
    for m in moves {
        let key = move_key(g, &m)?;
        if per_type_block(&key.0) && !seen.insert(key) {
            continue;
        }
        out.push(m);
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests;
