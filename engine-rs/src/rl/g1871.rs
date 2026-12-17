//! 1871's RL layout (`1871-v1`, `docs/rl_descriptors.md` §11): a registry
//! layout whose blocks and axes come from the title data (the `GameTitle`:
//! the companies with the PEIR companies P1-P7 the setup creates, the town
//! companies, the PEIR and the six branches, the trains, the market's par
//! cells), and the index function that maps a move of 1871's legal-move
//! generator (`g1871/legal.rs`, `legal_or.rs`) to its index.
//!
//! Every move the index API offers maps to exactly one index; a state's
//! moves map to distinct indices (the fuzz in the tests verifies both). A
//! price-bearing move (a bid, the Hunslet bought at $1 .. $200, another
//! corporation's train at $1 .. the buyer's cash, the split's money) is ONE
//! index whose legal range comes from the move; its price goes to a price
//! head. What a move needs beyond its index is state: whose turn it is,
//! which certificate a buy takes, a token's or a lay's cost, the depot's
//! next train.
//!
//! Schema use (the appended ids are 1871's, `descriptor.rs`):
//!
//! * **The auction**: the auctioneer's `offer` of a company of their own
//!   pile is the appended family `Offer` (`ent0` = the company); the bids on
//!   it are `Bid.company` (price kind `bid`); a pass is `Pass`.
//! * **The Union Bank** (Ruby's pseudo-player -1, not a seat) acts through
//!   its company: a purchase or par made for it (`purchase_for: -1`, its
//!   owner lending: `borrow_from`) and its emergency sale are the `.ub`
//!   blocks, `via` = the Union Bank company (`UB`), whose token the encoder
//!   makes the holder of the Union Bank's shares and cash.
//! * **Exchanges** (MC, VR, SB for a reserved Shortline share; IB for a
//!   market share) are `ExchangeShares`, `via` = the company, `ent0` = the
//!   corporation.
//! * **The split** is the appended family `Split` (`ent0` = the corporation
//!   split), then its choices, family `Choose` with a `split:*` choice: the
//!   branch (`ent0`), a station swapped (`hex` / `city` of the parent's
//!   token), the stations done, the branch's par (`param` $), a train
//!   (`ent0` = its type), the trains done, the money (price kind `amount`,
//!   0 .. the parent's cash), the Hunslet yes / no.
//! * **The Hunslet's `purchase_train`** (the company closes, its
//!   corporation buys the depot's next train at its price) is
//!   `BuyTrain.depot` with `via` = the Hunslet; the train field names the
//!   type the state's next depot train is.
//! * A corporation's emergency issue is `IssueShares` (percent); a
//!   president's emergency sale `SellShares`.
//! * **One move per train type**: the generator offers every train of a
//!   crowded corporation to discard, every train another corporation holds
//!   and every train of a splitting parent; trains of one type are
//!   interchangeable but for one thing, whether a 4+ has ever run (Ruby's
//!   `G1871#rust`: an unrun 4+ goes obsolete when the D comes, a run one
//!   rusts), so the index API keeps the first of each (type, ran) pair
//!   ([`rl_moves`]) and an unrun 4+ is its own block (flag `unran_train`).
//!   The fuzz checks that the moves it drops leave the same state as the
//!   one it keeps, train ids aside.

use std::collections::HashSet;

use super::descriptor::{flags, EntKind, Family, PriceKind};
use super::layout::{Axis, BlockSpec, RlLayout, Vocab};
use crate::actions::{Action, DividendKind, GameError};
use crate::entities::{EntityId, Train};
use crate::g1871::legal::Move;
use crate::g1871::split as sp;
use crate::g1871::Ent;
use crate::game::BaseGame;
use crate::title::g1871_data as data;
use crate::title::{CrossPlayerPolicy, GameTitle, MarketZone};

/// The layout version. Bump it (and re-convert data) whenever an index
/// changes meaning; the fingerprint test pins it.
pub const VERSION: &str = "1871-v1";

/// The dividend kinds the Dividend step offers (the PEIR also half).
const DIVIDENDS: [&str; 3] = ["dividend:payout", "dividend:half", "dividend:withhold"];
/// A certificate's source: a corporation's treasury, the market.
const SOURCES: [&str; 2] = ["source:ipo", "source:market"];
/// The Union Bank company, the `via` of the Union Bank's moves.
pub const UB: &str = crate::g1871::UB_COMPANY;
/// The King's Mail (the PEIR's company: never auctioned, never bought).
const KM: &str = crate::g1871::KM;
/// The companies whose exchange takes a certificate (G1871: MC, VR and SB a
/// reserved Shortline share, `COMPANY_ABILITIES`' `exchange`; the Ice Boats a
/// market share, game.rb's own).
const EXCHANGERS: [&str; 4] = ["MC", "VR", "SB", "IB"];
/// The train types whose unrun trains go obsolete instead of rusting
/// (G1871#rust: the 4+).
pub const UNRAN_TYPES: [&str; 1] = ["4+"];
/// The split's one-off choices (`Choose.split`).
const SPLIT_ENDS: [&str; 4] = ["split:tokens_done", "split:trains_done", "split:hunslet_yes", "split:hunslet_no"];

/// The town companies (a home hex), in title order.
fn towns(title: &dyn GameTitle) -> Vec<&'static str> {
    title.corporations().iter().filter(|c| !c.home_hex.is_empty()).map(|c| c.sym).collect()
}

/// The branches (CORPORATION_EXTRA's capitalization `none`), in title order.
fn branches(title: &dyn GameTitle) -> Vec<&'static str> {
    title
        .corporations()
        .iter()
        .filter(|c| data::CORPORATION_EXTRA.iter().any(|(s, cap, _, _)| *s == c.sym && *cap == "none"))
        .map(|c| c.sym)
        .collect()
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

/// Every percent a bundle can hold: the multiples of the smallest share up
/// to 100%, and the PEIR's shrinking shares (`readjust_peir`: `100 / n`% each
/// with n of its certificates left, so k of them `k * (100 / n)`%).
fn percents(title: &dyn GameTitle) -> Result<Vec<i32>, String> {
    let corps = title.corporations();
    let unit = corps.iter().flat_map(|c| c.shares.iter().copied()).min().ok_or("no shares")? as i32;
    let mut v: Vec<i32> = (1..=100 / unit).map(|k| k * unit).collect();
    let peir = corps.iter().find(|c| c.sym == crate::g1871::PEIR).ok_or("no PEIR")?;
    let n_peir = peir.shares.len() as i32;
    for n in 1..=n_peir {
        for k in 1..=n {
            v.push(k * (100 / n));
        }
    }
    v.sort_unstable();
    v.dedup();
    Ok(v)
}

/// The block specs of `1871-v1`, in index order (the small blocks first,
/// the tile lays last).
pub fn block_specs(title: &dyn GameTitle) -> Result<Vec<BlockSpec>, String> {
    use Axis::*;
    let vocab = Vocab::for_title(title);
    let corps = || Axis::corporations(0, title, None);
    let town_axis = || Ent { slot: 0, kind: EntKind::Corporation, syms: towns(title) };
    let trains = |slot: u8| Axis::trains(slot, title);
    let unran = |slot: u8| Ent {
        slot,
        kind: EntKind::Train,
        syms: vocab.trains.iter().copied().filter(|t| UNRAN_TYPES.contains(t)).collect(),
    };
    let company_ent = |syms: Vec<&'static str>| Ent { slot: 0, kind: EntKind::Company, syms };
    let ub = || Via(vec![UB]);
    let pcts = percents(title)?;
    let pars = par_prices(title);
    if pars.is_empty() {
        return Err("no par prices".into());
    }
    let cities = super::g1846::city_slots(title);
    // the auction: every company but the King's Mail (the privates and the
    // PEIR companies)
    let auctioned: Vec<&'static str> = vocab.companies.iter().copied().filter(|c| *c != KM).collect();
    // the companies a corporation can buy: those with a price range (the
    // Hunslet, $1 .. $200)
    let buyable: Vec<&'static str> = data::COMPANY_EXTRA
        .iter()
        .filter(|(_, _, lo, hi)| lo.is_some() && hi.is_some())
        .map(|(s, _, _, _)| *s)
        .collect();
    let exchangers: Vec<&'static str> =
        vocab.companies.iter().copied().filter(|c| EXCHANGERS.contains(c)).collect();
    // the corporations a split may name: every one but the PEIR
    let splittable: Vec<&'static str> =
        vocab.corporations.iter().copied().filter(|c| *c != crate::g1871::PEIR).collect();
    let hse = sp::HSE;

    let s: Vec<BlockSpec> = vec![
        BlockSpec::new("Pass", Family::Pass, vec![]),
        BlockSpec::new("Offer", Family::Offer, vec![company_ent(auctioned.clone())]),
        BlockSpec::new("Bid", Family::BidCompany, vec![company_ent(auctioned)]).priced(PriceKind::Bid),
        BlockSpec::new("Par", Family::Par, vec![town_axis(), Param(pars.clone())]),
        BlockSpec::new("Par.ub", Family::Par, vec![ub(), town_axis(), Param(pars.clone())]),
        BlockSpec::new("BuyShares", Family::BuyShares, vec![corps(), Choice(SOURCES.to_vec())]),
        BlockSpec::new("BuyShares.ub", Family::BuyShares, vec![ub(), corps(), Choice(SOURCES.to_vec())]),
        BlockSpec::new("SellShares", Family::SellShares, vec![corps(), Param(pcts.clone())]),
        BlockSpec::new("SellShares.ub", Family::SellShares, vec![ub(), corps(), Param(pcts.clone())]),
        BlockSpec::new("ExchangeShares", Family::ExchangeShares, vec![Via(exchangers), corps()]),
        // the operating corporation's own treasury: its emergency issue
        BlockSpec::new("IssueShares", Family::IssueShares, vec![Param(pcts)]),
        BlockSpec::new(
            "Split",
            Family::Split,
            vec![Ent { slot: 0, kind: EntKind::Corporation, syms: splittable }],
        ),
        BlockSpec::new(
            "Choose.branch",
            Family::Choose,
            vec![Ent { slot: 0, kind: EntKind::Corporation, syms: branches(title) }, Choice(vec!["split:branch"])],
        ),
        BlockSpec::new("Choose.token", Family::Choose, vec![City(cities.clone()), Choice(vec!["split:token"])]),
        BlockSpec::new("Choose.par", Family::Choose, vec![Param(pars), Choice(vec!["split:par"])]),
        BlockSpec::new("Choose.train", Family::Choose, vec![trains(0), Choice(vec!["split:train"])]),
        BlockSpec::new("Choose.train.unran", Family::Choose, vec![unran(0), Choice(vec!["split:train"])])
            .flagged(flags::UNRAN_TRAIN),
        BlockSpec::new("Choose.money", Family::Choose, vec![Choice(vec!["split:money"])]).priced(PriceKind::Amount),
        BlockSpec::new("Choose.split", Family::Choose, vec![Choice(SPLIT_ENDS.to_vec())]),
        BlockSpec::new("BuyCompany", Family::BuyCompany, vec![company_ent(buyable)]).priced(PriceKind::CompanyPurchase),
        BlockSpec::new("PlaceToken", Family::PlaceToken, vec![City(cities)]),
        BlockSpec::new("BuyTrain.depot", Family::BuyTrainDepot, vec![trains(0)]),
        BlockSpec::new(format!("BuyTrain.depot:{hse}"), Family::BuyTrainDepot, vec![Via(vec![hse]), trains(0)]),
        BlockSpec::new("BuyTrain.corp", Family::BuyTrainCorp, vec![corps(), trains(1)])
            .priced(PriceKind::TrainTransfer),
        BlockSpec::new("BuyTrain.corp.unran", Family::BuyTrainCorp, vec![corps(), unran(1)])
            .priced(PriceKind::TrainTransfer)
            .flagged(flags::UNRAN_TRAIN),
        BlockSpec::new("DiscardTrain", Family::DiscardTrain, vec![trains(0)]),
        BlockSpec::new("DiscardTrain.unran", Family::DiscardTrain, vec![unran(0)]).flagged(flags::UNRAN_TRAIN),
        BlockSpec::new("Dividend", Family::Dividend, vec![Choice(DIVIDENDS.to_vec())]),
        BlockSpec::new("RunRoutes", Family::RunRoutes, vec![]),
        BlockSpec::new("Bankrupt", Family::Bankrupt, vec![]),
        BlockSpec::new("LayTile", Family::LayTile, vec![Axis::map_hexes(title), Axis::tiles(title), Rotation]),
    ];
    Ok(s)
}

/// The layout.
pub fn registry(title: &'static dyn GameTitle) -> Result<RlLayout, String> {
    RlLayout::build(title.name(), VERSION, Vocab::for_title(title), block_specs(title)?)
}

/// Where a train is: the depot (`None`), or the corporation that lists it (or
/// the closed PEIR whose ghost it is).
pub(crate) fn find_train<'a>(g: &'a BaseGame, id: &str) -> Option<(Option<String>, &'a Train)> {
    if let Some(t) = g.depot.trains.iter().find(|t| t.id == id) {
        return Some((None, t));
    }
    for c in &g.corporations {
        if let Some(t) = c.trains.iter().find(|t| t.id == id) {
            return Some((Some(c.sym.clone()), t));
        }
    }
    g.g71().trains.ghosts.iter().find(|(_, t)| t.id == id).map(|(o, t)| (Some(o.clone()), t))
}

/// Whether a train is an unrun one of a type whose unrun trains go obsolete
/// (an unrun 4+: [`UNRAN_TYPES`]).
pub(crate) fn is_unran(g: &BaseGame, t: &Train) -> bool {
    UNRAN_TYPES.contains(&t.name.as_str()) && !g.g71().trains.ever_operated.iter().any(|x| *x == t.id)
}

/// The block and axis entries of a move: the index function of `1871-v1`
/// (with [`RlLayout::index_of`]). Reads the state BEFORE the move for what
/// the action names by id (a certificate's holder, a train's type, a split
/// token's city, the depot's next train).
pub fn move_key(g: &BaseGame, m: &Move) -> Result<(String, Vec<String>), GameError> {
    use Action as A;
    let err = |what: &str| GameError::new(format!("{VERSION} cannot index {:?}: {what}", m.action));
    let k = |b: &str, e: Vec<String>| (b.to_string(), e);
    let ent = g.g1871_entity_typed(m.action.entity_id(), m.pending.entity_type.as_deref());
    let for_ub = match m.pending.purchase_for {
        None => false,
        Some(-1) => true,
        Some(_) => return Err(err("a purchase for another player")),
    };
    let train_key = |block: &str, pre: Vec<String>, id: &str| -> Result<(String, Vec<String>), GameError> {
        let (_, t) = find_train(g, id).ok_or_else(|| err("unknown train"))?;
        let mut e = pre;
        e.push(t.name.clone());
        Ok(if is_unran(g, t) { (format!("{block}.unran"), e) } else { (block.to_string(), e) })
    };
    Ok(match &m.action {
        A::Pass { .. } => k("Pass", vec![]),
        A::Offer { company_sym, .. } => k("Offer", vec![company_sym.clone()]),
        A::Bid { company_sym, .. } => k("Bid", vec![company_sym.clone()]),
        A::Par { corporation_sym, share_price, .. } => {
            if for_ub {
                k("Par.ub", vec![UB.to_string(), corporation_sym.clone(), share_price.to_string()])
            } else {
                k("Par", vec![corporation_sym.clone(), share_price.to_string()])
            }
        }
        A::BuyShares { corporation_sym, share_indices, .. } => match ent {
            Ent::Company(co) => k("ExchangeShares", vec![co, corporation_sym.clone()]),
            Ent::Player(_) => {
                let i = *share_indices.first().ok_or_else(|| err("a buy without a certificate"))?;
                let st = g.g71();
                let si = st.shares.find(corporation_sym, i as u32).ok_or_else(|| err("unknown certificate"))?;
                let s = &st.shares.all[si];
                if s.president {
                    return Err(err("a president's certificate bought"));
                }
                let src = if s.owner.is_market() {
                    SOURCES[1]
                } else if s.owner == EntityId::corporation(corporation_sym) {
                    SOURCES[0]
                } else {
                    return Err(err("a certificate neither in a treasury nor in the market"));
                };
                if for_ub {
                    k("BuyShares.ub", vec![UB.to_string(), corporation_sym.clone(), src.to_string()])
                } else {
                    k("BuyShares", vec![corporation_sym.clone(), src.to_string()])
                }
            }
            _ => return Err(err("a buy by neither a player nor a company")),
        },
        A::SellShares { corporation_sym, percent, .. } => match ent {
            Ent::Player(_) => k("SellShares", vec![corporation_sym.clone(), percent.to_string()]),
            Ent::UnionBank => k("SellShares.ub", vec![UB.to_string(), corporation_sym.clone(), percent.to_string()]),
            Ent::Corp(c) if c == *corporation_sym => k("IssueShares", vec![percent.to_string()]),
            _ => return Err(err("a sale by another corporation or a company")),
        },
        A::Split { corporation_sym, .. } => k("Split", vec![corporation_sym.clone()]),
        A::Choose { choice, .. } => {
            let parent = g.r71().split_corporation.clone().ok_or_else(|| err("a choice outside the split"))?;
            let ends = |c: &str| k("Choose.split", vec![c.to_string()]);
            match g.r71().split {
                sp::SPLIT_PICK_BRANCH => k("Choose.branch", vec![choice.clone(), "split:branch".into()]),
                sp::SPLIT_PICK_TOKENS if choice == "done" => ends("split:tokens_done"),
                sp::SPLIT_PICK_TOKENS => {
                    let idx: usize = choice.parse().map_err(|_| err("a token choice that is no index"))?;
                    let pc = &g.corporations[g.g1871_ci(&parent)];
                    let t = pc.tokens.get(idx).ok_or_else(|| err("no such token"))?;
                    let hi = *g.hex_idx.get(t.city_hex_id.as_str()).ok_or_else(|| err("the token's hex"))?;
                    let city = g.hexes[hi]
                        .tile
                        .cities
                        .iter()
                        .position(|c| c.tokens.iter().flatten().any(|x| x.corporation_id == parent))
                        .ok_or_else(|| err("the parent's token is in no city of its hex"))?;
                    k("Choose.token", vec![format!("{}.{city}", t.city_hex_id), "split:token".into()])
                }
                sp::SPLIT_PICK_PAR => {
                    let at = g.g71().market.by_id(choice).ok_or_else(|| err("no such market cell"))?;
                    let price = g.g71().market.cell(at).map(|c| c.price).ok_or_else(|| err("no such market cell"))?;
                    k("Choose.par", vec![price.to_string(), "split:par".into()])
                }
                sp::SPLIT_PICK_TRAINS if choice == "done" => ends("split:trains_done"),
                sp::SPLIT_PICK_TRAINS => {
                    let (b, mut e) = train_key("Choose.train", vec![], choice)?;
                    e.push("split:train".into());
                    (b, e)
                }
                sp::SPLIT_PICK_MONEY => k("Choose.money", vec!["split:money".into()]),
                sp::SPLIT_PICK_HUNSLET if choice == "yes" => ends("split:hunslet_yes"),
                sp::SPLIT_PICK_HUNSLET if choice == "no" => ends("split:hunslet_no"),
                s => return Err(err(&format!("a choice in split state {s}"))),
            }
        }
        A::BuyCompany { company_sym, .. } => k("BuyCompany", vec![company_sym.clone()]),
        A::PlaceToken { hex_id, city_index, .. } => k("PlaceToken", vec![format!("{hex_id}.{city_index}")]),
        A::LayTile { hex_id, tile_id, rotation, .. } => {
            k("LayTile", vec![hex_id.clone(), super::g1846::tile_name(tile_id).to_string(), rotation.to_string()])
        }
        A::BuyTrain { train_name: id, from, exchange, .. } => {
            if exchange.is_some() {
                return Err(err("1871 has no trade-in"));
            }
            let (at, t) = find_train(g, id).ok_or_else(|| err("unknown train"))?;
            match at {
                None => {
                    if from != "depot" {
                        return Err(err("the depot's train from elsewhere"));
                    }
                    k("BuyTrain.depot", vec![t.name.clone()])
                }
                Some(owner) => {
                    if *from != owner {
                        return Err(err("a corporation's train sold by another"));
                    }
                    train_key("BuyTrain.corp", vec![owner], id)?
                }
            }
        }
        A::PurchaseTrain { entity_id } => {
            let t = g.g1871_depot_trains().into_iter().next().ok_or_else(|| err("no depot train"))?;
            k(&format!("BuyTrain.depot:{entity_id}"), vec![entity_id.clone(), t.name])
        }
        A::DiscardTrain { train_name: id, .. } => train_key("DiscardTrain", vec![], id)?,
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
        _ => return Err(err("no 1871 block for this action type")),
    })
}

/// The index of a generator move in `1871-v1`.
pub fn move_index(lo: &RlLayout, g: &BaseGame, m: &Move) -> Result<u32, GameError> {
    let (block, entries) = move_key(g, m)?;
    let refs: Vec<&str> = entries.iter().map(String::as_str).collect();
    lo.index_of(&block, &refs)
        .ok_or_else(|| GameError::new(format!("{VERSION}: {block} {entries:?} is not in the layout ({:?})", m.action)))
}

/// Whether a move picks one train of a type a corporation can hold several
/// of (a discard, another corporation's train, a splitting parent's train):
/// moves of these blocks with one key are interchangeable.
pub(crate) fn per_type_block(block: &str) -> bool {
    matches!(
        block,
        "DiscardTrain"
            | "DiscardTrain.unran"
            | "BuyTrain.corp"
            | "BuyTrain.corp.unran"
            | "Choose.train"
            | "Choose.train.unran"
    )
}

/// The index API's moves: the generator's (`g1871_legal_moves_with`), the
/// first of each train type (and ran / unran 4+) kept where it offers every
/// train ([`per_type_block`]). Any other two moves with one key stay, so
/// that the index API raises on them (a layout bug the fuzz would find).
pub fn rl_moves(g: &mut BaseGame, policy: CrossPlayerPolicy) -> Result<Vec<Move>, GameError> {
    let moves = g.g1871_legal_moves_with(policy);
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

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl BaseGame {
    /// 1871: what the index function reads of a train, `(holder, type,
    /// unran)` -- the corporation that holds it (or the closed PEIR whose
    /// ghost it is) or `"depot"`, its type, and whether it is an unrun 4+ --
    /// or None for a train the game does not hold. Two trains with one key
    /// are one index (`rl_moves`): a recorded discard, another corporation's
    /// train or a split's train matches its index through this.
    fn rl_g1871_train_key(&self, train_id: &str) -> Option<(String, String, bool)> {
        self.g1871.as_ref()?;
        let (at, t) = find_train(self, train_id)?;
        Some((at.unwrap_or_else(|| "depot".to_string()), t.name.clone(), is_unran(self, t)))
    }
}

#[cfg(test)]
pub(crate) mod tests;
