//! 1871 "The Old Prince 1871" — a Ruby-faithful step machine over the shared
//! `BaseGame` state, with its own share pool and market.
//! docs/RUST_PORT_1817_1871_1846.md §2 is the plan; its "13. Port log (1871)"
//! section is this module's record.
//!
//! **The reference is tobymao/18xx master** (Caleb, 2026-11-30: the newest
//! upstream, not the site's fork), `lib/engine/game/g_1871` and the shared
//! code it runs. Where the designer's printed rules (the prototype PDF) differ
//! from that code, the PDF's reading is an optional rule of the engine
//! (`rules.rs`); by default the engine does what the code does, which the
//! recorded games need.
//!
//! Why a separate machine (as `crate::g1822`, `crate::g1817` and
//! `crate::g1846` are): 1871's pile-and-offer auction, the Union Bank
//! pseudo-player, the PEIR, tranches, a market that pays the company, the
//! split and the exchanges would each be an edit to the shared 1830 / 1867
//! rounds the training reads; here none is. Replay fidelity depends on
//! exactly WHICH step consumes each recorded action, so this module mirrors
//! Ruby's `Round::Base#process_action` / `skip_steps` / `after_process` with
//! per-step `passed` flags and per-step state, and each Ruby step ports as one
//! unit.
//!
//! **The Union Bank** is Ruby's `Player.new(-1, 'Union Bank')`, appended to
//! `@players`: out of every round's entities, the seats, the order and the
//! results, but a share holder (`shares::UB`, "player:-1"), with its own cash
//! ([`G1871State::ub_cash`]); the shared `BaseGame::players` hold the real
//! players only, and Ruby's `@players` is theirs with the UB last (Ruby
//! deletes and re-appends it on every reorder).
//!
//! Shared state lives where the other titles keep it (players, corporations'
//! cash / trains / tokens, companies, hexes, depot, phase on `BaseGame`); the
//! 1871-only state lives in [`G1871State`] on `BaseGame::g1871`. Shared code
//! reaches this module through a handful of gates keyed on
//! `BaseGame::g1871.is_some()` (the constructor, `process_action_internal`,
//! `calculate_results`) — the other titles never take them.
//!
//! **Hidden auto steps are the engine's**: the auction's auto-pass of a bidder
//! who can't afford the minimum and its auto-offer of a pile's last item are
//! made inside the step, as Ruby's `@round.process_action` makes them; a
//! record never carries them.
//!
//! Status: data, setup and seeding as Ruby's (the company shuffle that picks
//! the Mainline, the Shortline and the Union Bank's random share; the PEIR
//! tokens and P companies; the neutral token; the piles), the round sequence,
//! the initial auction (`auction.rs`), and the stock round (`stock.rs`: buy,
//! sell, par, the Union Bank's purchases, the exchanges; the share pool with
//! money and presidency swaps in `pool.rs`; the PEIR's hand-off and shrinking
//! share count in `peir.rs`). The split (SplitCorporation, `split` /
//! `choose`) and the operating round are later stages: a `split` is refused,
//! and so is the action that would end a stock round (the operating round
//! is not ported yet) unless the setup check's `park_at_or` stops the engine
//! at the operating round's start.

pub mod auction;
#[cfg(test)]
mod fuzz;
pub mod graph;
pub mod legal;
pub mod legal_or;
pub mod load;
pub mod market;
#[cfg(test)]
mod neutrality;
pub mod operating;
pub mod peir;
pub mod pool;
pub mod py;
pub mod route;
pub mod rules;
pub mod shares;
pub mod split;
pub mod stock;
pub mod tile_rules;
pub mod tokens;
pub mod track;
pub mod trains;
#[cfg(test)]
mod stock_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::g1822::RubyRand;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

pub use auction::AuctionSt;
use market::Market;
pub use stock::{Pending, StockSt};
use shares::{ub_id, SharePool};

pub fn err<T>(msg: impl Into<String>) -> Result<T, GameError> {
    Err(GameError::new(msg.into()))
}

/// A hex's map colour (HEXES' group: red, blue, white, gray, yellow, green).
pub fn map_color(coord: &str) -> &'static str {
    data::HEX_DSL.iter().find(|(c, _, _)| *c == coord).map_or("white", |(_, _, color)| *color)
}

/// The PEIR's sym.
pub const PEIR: &str = "PEIR";
/// The King's Mail (the PEIR's company).
pub const KM: &str = "KM";
/// The Union Bank company (the private that owns the pseudo-player).
pub const UB_COMPANY: &str = "UB";
/// The neutral token's corporation (G11, Malpeque Shipyard).
pub const NEUTRAL: &str = "N";
pub const NEUTRAL_HEX: &str = "G11";

// ---------------------------------------------------------------------------
// Rounds and steps
// ---------------------------------------------------------------------------

/// The live round's kind (Ruby `@round.class`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoundKind {
    /// G1871::Round::Auction (`init_round`).
    Auction,
    /// G1871::Round::Stock.
    Stock,
    /// Engine::Round::Operating (`operating.rs`). With `park_at_or` (the
    /// stock-round checks' hook) the engine stops at its start instead (no
    /// step, every action refused).
    Operating,
}

impl RoundKind {
    /// Ruby's class name (`@round.class.name.split('::').last`).
    pub fn ruby_name(self) -> &'static str {
        match self {
            RoundKind::Auction => "Auction",
            RoundKind::Stock => "Stock",
            RoundKind::Operating => "Operating",
        }
    }
}

/// The Ruby step classes of 1871's rounds (game.rb `init_round`,
/// `stock_round`, `operating_round`), in their lists' order. Round::Base's
/// DEFAULT_STEPS (EndGame, Message, Program) never block and take only the
/// actions the replay drops (`end_game`, `message`, `program_*`), so they
/// are not listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step {
    /// G1871::Step::Auction.
    Auction,
    /// G1871::Step::Exchange (the stock round's).
    Exchange,
    /// G1871::Step::SplitCorporation.
    SplitCorporation,
    /// G1871::Step::BuySellParSplitShares.
    BuySellParSplitShares,
    // -- the operating round --
    /// G1871::Step::HunsletPurchaseTrain (non-blocking; `blocks?` true, so
    /// `skip_steps` passes it, which its `active?` ignores).
    HunsletPurchaseTrain,
    /// Engine::Step::Bankrupt (non-blocking).
    Bankrupt,
    /// Engine::Step::Exchange (non-blocking; no 1871 exchange is usable in an
    /// operating round: every one is `owning_player_sr_turn`).
    OrExchange,
    /// Engine::Step::SpecialTrack (no 1871 company lays track).
    SpecialTrack,
    /// Engine::Step::BuyCompany (non-blocking).
    BuyCompany,
    /// Engine::Step::Track.
    Track,
    /// Engine::Step::Token.
    Token,
    /// Engine::Step::Route.
    Route,
    /// G1871::Step::Dividend.
    Dividend,
    /// Engine::Step::DiscardTrain.
    DiscardTrain,
    /// G1871::Step::BuyTrain.
    BuyTrain,
    /// Engine::Step::BuyCompany with `blocks: true`.
    BuyCompanyBlocks,
}

impl Step {
    pub const ALL: [Step; 4] = [Step::Auction, Step::Exchange, Step::SplitCorporation, Step::BuySellParSplitShares];

    /// The Ruby class name (`step.class.name.split('::').last`).
    pub fn ruby_name(self) -> &'static str {
        match self {
            Step::Auction => "Auction",
            Step::Exchange | Step::OrExchange => "Exchange",
            Step::SplitCorporation => "SplitCorporation",
            Step::BuySellParSplitShares => "BuySellParSplitShares",
            Step::HunsletPurchaseTrain => "HunsletPurchaseTrain",
            Step::Bankrupt => "Bankrupt",
            Step::SpecialTrack => "SpecialTrack",
            Step::BuyCompany | Step::BuyCompanyBlocks => "BuyCompany",
            Step::Track => "Track",
            Step::Token => "Token",
            Step::Route => "Route",
            Step::Dividend => "Dividend",
            Step::DiscardTrain => "DiscardTrain",
            Step::BuyTrain => "BuyTrain",
        }
    }
}

/// The step lists (game.rb `init_round`, `stock_round`, `operating_round`).
pub fn round_steps(kind: RoundKind) -> Vec<Step> {
    use Step::*;
    match kind {
        RoundKind::Auction => vec![Auction],
        RoundKind::Stock => vec![Exchange, SplitCorporation, BuySellParSplitShares],
        RoundKind::Operating => vec![
            HunsletPurchaseTrain,
            Bankrupt,
            OrExchange,
            SpecialTrack,
            BuyCompany,
            Track,
            Token,
            Route,
            Dividend,
            DiscardTrain,
            BuyTrain,
            BuyCompanyBlocks,
        ],
    }
}

/// An acting entity (Ruby's `action.entity`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ent {
    Player(u32),
    /// The Union Bank (id -1).
    UnionBank,
    Corp(String),
    Company(String),
}

/// The live round (Ruby `@round`): entities, entity index, steps with their
/// `passed` / `acted` flags, and the steps' state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoundSt {
    pub kind: RoundKind,
    pub round_num: u8,
    /// Ruby `@entities`: the players (the Union Bank never; Round::Auction
    /// and Round::Stock reject it), by id.
    pub entities: Vec<u32>,
    pub entity_index: usize,
    pub steps: Vec<Step>,
    pub passed: Vec<bool>,
    pub acted: Vec<bool>,
    /// Ruby `@round.last_to_act` (player id).
    pub last_to_act: Option<u32>,
    /// Ruby `@round.pass_order`.
    pub pass_order: Vec<u32>,
    /// Ruby `@round.at_start`.
    pub at_start: bool,
    /// The auction step's state.
    pub auction: AuctionSt,
    /// G1871::Round::Stock `@bank_bought` (the Union Bank's once-per-round
    /// purchase made).
    pub bank_bought: bool,
    /// BuySellParShares' round state (`current_actions`, `players_sold`).
    #[serde(default)]
    pub stock: StockSt,
    /// G1871::Round::Stock's split: `@split` (0: none; 1-6 the choice under
    /// way), `@split_corporation`, `@split_branch` (`split.rs`).
    #[serde(default)]
    pub split: u8,
    #[serde(default)]
    pub split_corporation: Option<String>,
    #[serde(default)]
    pub split_branch: Option<String>,
    /// The operating round's `@entities` (corporation syms, the operating
    /// order) and its and its steps' state (`operating.rs`).
    #[serde(default)]
    pub or_entities: Vec<String>,
    #[serde(default)]
    pub oper: operating::OperSt,
    /// Ruby `@active_step` (the round's memo: `@active_step ||=`, cleared by
    /// `clear_cache!`); read in the operating round, where Ruby's stale memo
    /// can matter.
    #[serde(skip)]
    pub memo: StepMemo,
}

/// Ruby's memoized `Round#active_step` (`@active_step ||= ...`, cleared by
/// `clear_cache!`): set by the first `active_step` after a clear, kept while
/// it is a step (a nil answer is recomputed). Interior mutability: Ruby sets
/// it from readers. (As `g1846::StepMemo`.)
#[derive(Debug, Default)]
pub struct StepMemo(std::sync::atomic::AtomicI64);

impl StepMemo {
    pub fn get(&self) -> Option<usize> {
        let v = self.0.load(std::sync::atomic::Ordering::Relaxed);
        if v > 0 {
            Some((v - 1) as usize)
        } else {
            None
        }
    }
    pub fn set(&self, i: Option<usize>) {
        self.0.store(i.map_or(0, |i| i as i64 + 1), std::sync::atomic::Ordering::Relaxed);
    }
}

impl Clone for StepMemo {
    fn clone(&self) -> Self {
        StepMemo(std::sync::atomic::AtomicI64::new(self.0.load(std::sync::atomic::Ordering::Relaxed)))
    }
}

impl RoundSt {
    pub fn new(kind: RoundKind, round_num: u8, entities: Vec<u32>) -> Self {
        let steps = round_steps(kind);
        let n = steps.len();
        RoundSt {
            kind,
            round_num,
            entities,
            entity_index: 0,
            steps,
            passed: vec![false; n],
            acted: vec![false; n],
            last_to_act: None,
            pass_order: Vec::new(),
            at_start: false,
            auction: AuctionSt::default(),
            bank_bought: false,
            stock: StockSt::default(),
            split: 0,
            split_corporation: None,
            split_branch: None,
            or_entities: Vec::new(),
            oper: operating::OperSt::default(),
            memo: StepMemo::default(),
        }
    }

    pub fn step_index(&self, step: Step) -> Option<usize> {
        self.steps.iter().position(|s| *s == step)
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Per-corporation state the shared `Corporation` has no field for.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorpSt {
    /// Ruby `ipoed`.
    pub ipoed: bool,
    /// Ruby `operated?`.
    pub operated: bool,
    /// The market cell (row, column) of `share_price`; None before its par.
    pub price: Option<(usize, usize)>,
    /// `par_price` (row, column).
    pub par: Option<(usize, usize)>,
    /// Ruby `Corporation#owner` (the president; `player:-1` for the Union
    /// Bank; none before anyone is president).
    pub owner: EntityId,
    /// `float_percent` (the Mainline's is set to 50 at setup).
    pub float_percent: i32,
    /// `capitalization` ("full"; the branches' "none"; a split parent's
    /// "incremental").
    pub capitalization: String,
    /// `float_excludes_market` / `float_includes_reserved`.
    pub float_excludes_market: bool,
    pub float_includes_reserved: bool,
    /// `max_ownership_percent`.
    pub max_ownership_percent: i32,
    /// `forced_share_percent` (the PEIR's, set as its shares shrink).
    pub forced_share_percent: Option<i32>,
    /// `full_name` (the Mainline's and the Shortline's get " ML" / " SL").
    pub full_name: String,
    /// `operating_history`'s keys ([turn, round number] of each operating
    /// round the corporation paid or withheld in).
    #[serde(default)]
    pub op_history: Vec<(u32, u8)>,
}

/// The 1871 game's own state (see the module docs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct G1871State {
    /// Ruby `@seed`.
    pub seed: u64,
    /// Ruby `@rand` (the LCG state after the draws so far).
    pub rng: RubyRand,
    /// Ruby `@companies` (ids, Ruby order: `init_companies` — COMPANIES, the
    /// Ice Boats only at 4 players — then the five P companies
    /// `setup_preround` appends).
    pub companies: Vec<String>,
    /// Ruby `@corporations` (syms) after `setup_preround`: the Mainline, the
    /// Shortline, the five other town companies by their private number, the
    /// PEIR, the six branches.
    pub corporations: Vec<String>,
    /// `@random_corporation` (the Union Bank's second share's company).
    pub random_corporation: String,
    /// `@peir_corporation_shares`: (town company, "PEIR_i"), Ruby order.
    pub peir_corporation_shares: Vec<(String, String)>,
    /// `@peir_company_shares`: ("P<n>", "PEIR_i"), Ruby order.
    pub peir_company_shares: Vec<(String, String)>,
    /// `@peir_companies` (the P companies' ids).
    pub peir_companies: Vec<String>,
    /// `@peir_shares` (the PEIR's share ids still in the game, Ruby order).
    pub peir_shares: Vec<String>,
    /// The Union Bank's cash (Ruby `@union_bank.cash`).
    pub ub_cash: i32,
    /// Ruby `Player#companies` (each player's companies, the order they
    /// reached the player).
    pub player_companies: BTreeMap<u32, Vec<String>>,
    /// Ruby `Player#unsold_companies` (each player's auction pile).
    pub unsold: BTreeMap<u32, Vec<String>>,
    /// Ruby `Player#passed?` (Passer), by player id.
    pub passed_players: Vec<u32>,
    /// Every certificate and each corporation's `share_holders`.
    pub shares: SharePool,
    /// The 2-D market and its cell occupants.
    pub market: Market,
    pub corps: BTreeMap<String, CorpSt>,
    /// `Corporation#companies` (the PEIR's King's Mail; later the Hunslet).
    pub corp_companies: BTreeMap<String, Vec<String>>,
    /// Tranches (`Engine::Game::Tranches`): `@tranches` rows of slots
    /// (None = open), and `@current_tranch_index`.
    pub tranches: Vec<Vec<Option<String>>>,
    pub current_tranch_index: usize,
    /// Ruby City#reservations, positional by slot, keyed "HEX#city".
    pub city_reservations: BTreeMap<String, Vec<Option<String>>>,
    /// `tile.blockers` per hex (the Vernon River Bridge's N18: a
    /// `blocks_hexes_consent` ability).
    pub blockers: BTreeMap<String, Vec<String>>,
    /// Ruby `@operating_rounds`.
    pub operating_rounds: u8,
    /// Ruby `@round_counter`.
    pub round_counter: u32,
    pub game_end_reason: Option<String>,
    /// Ruby leniencies the replay accepted (an action Ruby processes that the
    /// printed rules or the site's menus would not offer), each with the move
    /// number; the port log lists the kinds.
    #[serde(default)]
    pub leniencies: Vec<String>,
    /// The live round.
    pub round: RoundSt,
    /// The next action's fields the shared `Action` has no room for
    /// ([`Pending`]); taken by the action.
    #[serde(default)]
    pub pending: Option<Pending>,
    /// Ruby `@cert_limit` once it is recomputed (None: CERT_LIMIT by the
    /// player count; see `g1871_cert_limit`).
    #[serde(default)]
    pub cert_limit: Option<i32>,
    /// The stock-round checks' hook: the stock round's end stops in an
    /// `Operating` round with no step.
    #[serde(default)]
    pub park_at_or: bool,
    /// The trains' Ruby state the shared `Train` has no field for
    /// (`trains.rs`).
    #[serde(default)]
    pub trains: trains::TrainsSt,
    /// The phase's index in PHASES (`Phase#@index`).
    #[serde(default)]
    pub phase_index: usize,
    /// `@game_end_trigger` ([reason, timing]) and `@final_turn`.
    #[serde(default)]
    pub game_end_trigger: Option<(String, String)>,
    #[serde(default)]
    pub final_turn: Option<u32>,
    /// Ruby's Graph caches (`can_token?`'s `@tokens`, `route_info`'s
    /// `@routes`, the last full compute), kept until the next `Graph#clear`
    /// (`graph.rs`).
    #[serde(skip)]
    pub rb_tokens: graph::Memo71,
    #[serde(skip)]
    pub rb_routes: graph::Memo71,
    #[serde(skip)]
    pub rb_graphs: graph::GraphMemo,
    /// Ruby's dead ends the engine met and went past by the printed rules
    /// (the port log lists the kinds; `trains.rs` `g1871_emr_dead_end`).
    #[serde(default)]
    pub ruby_dead_ends: Vec<String>,
    /// Set on the clone `g1871_emr_dead_end` probes: Ruby's rules only, no
    /// printed-rules way out of a dead end.
    #[serde(skip)]
    pub no_relief: bool,
}

impl BaseGame {
    pub(crate) fn g71(&self) -> &G1871State {
        self.g1871.as_deref().expect("1871 game")
    }
    pub(crate) fn g71m(&mut self) -> &mut G1871State {
        self.g1871.as_deref_mut().expect("1871 game")
    }
    pub(crate) fn r71(&self) -> &RoundSt {
        &self.g71().round
    }
    pub(crate) fn r71m(&mut self) -> &mut RoundSt {
        &mut self.g71m().round
    }

    /// Whether the PDF's reading of rule `suffix` is in force (`rules.rs`).
    pub(crate) fn g1871_pdf(&self, suffix: &str) -> bool {
        rules::pdf_rule(&self.optional_rules, suffix)
    }

    /// Resolve an action's entity string: a player id ("-1" is the Union
    /// Bank), else a corporation, else a company. (The company SB,
    /// Shipbuilding, shares its sym with the corporation SB, the Stratford
    /// Branch: an action naming "SB" with a company-only action type is the
    /// company's, see `g1871_entity_for`.)
    pub(crate) fn g1871_entity(&self, id: &str) -> Ent {
        if id == "-1" {
            return Ent::UnionBank;
        }
        if let Ok(p) = id.parse::<u32>() {
            if self.players.iter().any(|pl| pl.id == p) {
                return Ent::Player(p);
            }
        }
        if self.corp_idx.contains_key(id) {
            return Ent::Corp(id.to_string());
        }
        Ent::Company(id.to_string())
    }

    /// [`Self::g1871_entity`] with the action's `entity_type` (the company
    /// SB against the corporation SB).
    pub(crate) fn g1871_entity_typed(&self, id: &str, entity_type: Option<&str>) -> Ent {
        match entity_type {
            Some("company") => Ent::Company(id.to_string()),
            Some("corporation") if self.corp_idx.contains_key(id) => Ent::Corp(id.to_string()),
            _ => self.g1871_entity(id),
        }
    }

    pub(crate) fn g1871_player_passed(&self, pid: u32) -> bool {
        self.g71().passed_players.contains(&pid)
    }
    pub(crate) fn g1871_pass_player(&mut self, pid: u32) {
        if !self.g1871_player_passed(pid) {
            self.g71m().passed_players.push(pid);
        }
    }
    pub(crate) fn g1871_unpass_player(&mut self, pid: u32) {
        self.g71m().passed_players.retain(|&p| p != pid);
    }

    pub(crate) fn g1871_player_cash(&self, pid: u32) -> i32 {
        self.players.iter().find(|p| p.id == pid).map_or(0, |p| p.cash)
    }
    pub(crate) fn g1871_player_mut(&mut self, pid: u32) -> &mut crate::entities::Player {
        self.players.iter_mut().find(|p| p.id == pid).expect("1871: unknown player")
    }

    pub(crate) fn g1871_co_idx(&self, sym: &str) -> Option<usize> {
        self.company_idx.get(sym).copied()
    }
    pub(crate) fn g1871_ci(&self, sym: &str) -> usize {
        *self.corp_idx.get(sym).unwrap_or_else(|| panic!("1871: unknown corporation {sym}"))
    }

    /// Ruby `Company#name`.
    pub(crate) fn g1871_company_name(&self, sym: &str) -> String {
        self.g1871_co_idx(sym).map_or_else(|| sym.to_string(), |i| self.companies[i].name.clone())
    }
    /// Ruby `Company#value`.
    pub(crate) fn g1871_company_value(&self, sym: &str) -> i32 {
        self.g1871_co_idx(sym).map_or(0, |i| self.companies[i].value)
    }

    /// `game.mainline` (`@corporations[0]`).
    pub(crate) fn g1871_mainline(&self) -> String {
        self.g71().corporations[0].clone()
    }
    /// `game.shortline` (`@corporations[1]`).
    pub(crate) fn g1871_shortline(&self) -> String {
        self.g71().corporations[1].clone()
    }

    /// G1871#share_by_id: "mainline_<i>" and "shortline_<i>" name the
    /// Mainline's and the Shortline's shares; the position in the pool.
    pub(crate) fn g1871_share_by_id(&self, id: &str) -> Option<usize> {
        let id = if let Some(rest) = id.strip_prefix("mainline") {
            format!("{}{}", self.g1871_mainline(), rest)
        } else if let Some(rest) = id.strip_prefix("shortline") {
            format!("{}{}", self.g1871_shortline(), rest)
        } else {
            id.to_string()
        };
        let (corp, idx) = id.rsplit_once('_')?;
        self.g71().shares.find(corp, idx.parse().ok()?)
    }

    /// The market price of a corporation (its cell's), None before its par.
    pub(crate) fn g1871_price(&self, corp: &str) -> Option<i32> {
        let at = self.g71().corps.get(corp)?.price?;
        self.g71().market.cell(at).map(|c| c.price)
    }

    /// Ruby `@players` as ids, the Union Bank (-1) last.
    pub(crate) fn g1871_ruby_players(&self) -> Vec<i64> {
        let mut v: Vec<i64> = self.players.iter().map(|p| p.id as i64).collect();
        v.push(-1);
        v
    }
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

impl BaseGame {
    /// Ruby `Game::Base#initialize` as G1871 customizes it: `init_companies`
    /// (the Ice Boats only at 4 players), `init_corporations` (every
    /// certificate in its corporation), the unlimited bank paying the
    /// starting cash, `init_train_handler`, `init_hexes` (the town companies'
    /// home reservations; the Vernon River Bridge's block on N18), then
    /// `setup_preround` (the shuffle: Mainline, Shortline, the Union Bank's
    /// random share; the pars at 92 and 86; their home tokens; the Union
    /// Bank; the tranches; the neutral token; the PEIR tokens and the P
    /// companies), `init_round` (the auction: the piles, Ruby's RNG), and
    /// `G1871#setup` (the Shortline's reserved shares, the King's Mail and
    /// the PEIR's $200, every buyable share to the market, the Union Bank's
    /// two shares). Called once by the constructor for 1871.
    pub(crate) fn g1871_setup(&mut self, seed: u64) {
        let n = self.players.len();
        // The shared hex builder makes a preprinted green tile white outside
        // the 1822 family; 1871's two (M15, P12) are green (their next tile is
        // brown).
        for h in &mut self.hexes {
            if map_color(&h.id) == "green" && !h.tile.id.is_empty() && h.tile.id.starts_with("preprinted_") {
                h.tile.color = crate::tiles::TileColor::Green;
            }
        }

        // init_companies: COMPANIES minus `min_players` above the count.
        let ruby_companies: Vec<String> = data::COMPANY_EXTRA
            .iter()
            .filter(|(_, min_players, _, _)| min_players.map_or(true, |m| n >= m as usize))
            .map(|(sym, _, _, _)| sym.to_string())
            .collect();
        self.companies.retain(|c| ruby_companies.contains(&c.sym));
        if self.g1871_pdf("km_revenue") {
            // the PDF: "It pays $60 an operating round to the PEIR"
            if let Some(c) = self.companies.iter_mut().find(|c| c.sym == KM) {
                c.revenue = 60;
            }
        }
        if self.g1871_pdf("private_values") {
            // the PDF's company cards (11.3): the face values before the
            // designer's 2023 change
            for (sym, value) in rules::PDF_PRIVATE_VALUES {
                if let Some(c) = self.companies.iter_mut().find(|c| c.sym == *sym) {
                    c.value = *value;
                }
            }
        }
        if n == 4 && self.g1871_pdf("starting_cash") {
            // the PDF's setup chart: $460 at 4 players (the code's 480)
            for p in &mut self.players {
                p.cash = rules::PDF_STARTING_CASH_4P;
            }
            self.starting_cash = rules::PDF_STARTING_CASH_4P;
        }

        // init_corporations (CORPORATIONS order; the shares of each in its
        // own treasury, `share_holders[corp] = 100`).
        let mut corps = BTreeMap::new();
        let mut corporations = Vec::new();
        for cd in data::corporations() {
            let extra = data::CORPORATION_EXTRA.iter().find(|(s, _, _, _)| *s == cd.sym).expect("corporation extra");
            corps.insert(
                cd.sym.to_string(),
                CorpSt {
                    ipoed: false,
                    operated: false,
                    price: None,
                    par: None,
                    owner: EntityId::none(),
                    float_percent: cd.float_percent as i32,
                    capitalization: extra.1.to_string(),
                    float_excludes_market: extra.2,
                    float_includes_reserved: extra.3,
                    max_ownership_percent: cd.max_ownership_percent as i32,
                    forced_share_percent: None,
                    full_name: cd.name.to_string(),
                    op_history: Vec::new(),
                },
            );
            corporations.push(cd.sym.to_string());
        }
        for c in &mut self.corporations {
            c.shares.clear();
        }

        // init_bank (BANK_CASH :unlimited: 0, never broken) and
        // init_starting_cash (the bank pays each player).
        let paid: i32 = self.players.iter().map(|p| p.cash).sum();
        self.bank.cash = -paid;

        // init_train_handler: `num` cards of each train ("unlimited": one),
        // ids "<name>-<index>".
        let mut depot = Vec::new();
        for td in data::trains() {
            for i in 0..td.count {
                let mut t = crate::entities::Train::new(td.name.to_string(), td.distance, td.price);
                t.id = format!("{}-{}", td.name, i);
                depot.push(t);
            }
        }
        self.depot.trains = depot;

        let entities: Vec<u32> = self.players.iter().map(|p| p.id).collect();
        let state = G1871State {
            seed,
            rng: RubyRand::new(seed),
            companies: ruby_companies,
            corporations,
            random_corporation: String::new(),
            peir_corporation_shares: Vec::new(),
            peir_company_shares: Vec::new(),
            peir_companies: Vec::new(),
            peir_shares: Vec::new(),
            ub_cash: 0,
            player_companies: BTreeMap::new(),
            unsold: BTreeMap::new(),
            passed_players: Vec::new(),
            shares: SharePool::default(),
            market: Market::new(data::MARKET),
            corps,
            corp_companies: BTreeMap::new(),
            tranches: Vec::new(),
            current_tranch_index: 0,
            city_reservations: BTreeMap::new(),
            blockers: BTreeMap::new(),
            operating_rounds: self.phase.operating_rounds,
            round_counter: 0,
            game_end_reason: None,
            leniencies: Vec::new(),
            round: RoundSt::new(RoundKind::Auction, 1, entities),
            pending: None,
            cert_limit: None,
            park_at_or: false,
            trains: trains::TrainsSt::default(),
            phase_index: 0,
            game_end_trigger: None,
            final_turn: None,
            rb_tokens: graph::Memo71::default(),
            rb_routes: graph::Memo71::default(),
            rb_graphs: graph::GraphMemo::default(),
            ruby_dead_ends: Vec::new(),
            no_relief: false,
        };
        self.g1871 = Some(Box::new(state));
        self.turn = 1;

        // init_hexes: every corporation with coordinates reserves its home
        // city (the seven town companies); the Vernon River Bridge's
        // `blocks_hexes_consent` blocks N18.
        for cd in data::corporations() {
            if !cd.home_hex.is_empty() {
                self.g1871_add_reservation(cd.home_hex, cd.sym);
            }
        }
        for (sym, abil) in data::COMPANY_ABILITIES {
            if !self.g71().companies.iter().any(|c| c == sym) {
                continue;
            }
            for a in abil.iter() {
                let kind = a.iter().find(|(k, _)| *k == "type").map(|(_, v)| *v).unwrap_or("");
                if kind == "blocks_hexes" || kind == "blocks_hexes_consent" {
                    let hexes = a.iter().find(|(k, _)| *k == "hexes").map(|(_, v)| *v).unwrap_or("[]");
                    let hexes: Vec<String> = serde_json::from_str(hexes).unwrap_or_default();
                    for h in hexes {
                        self.g71m().blockers.entry(h).or_default().push(sym.to_string());
                    }
                }
            }
        }

        self.g1871_setup_preround();

        // init_round: the auction round (its entities: the players, the Union
        // Bank rejected); Auction#setup deals the piles (Ruby's RNG).
        self.g1871_auction_setup();

        self.g1871_game_setup();
    }

    /// Tile#add_reservation!(corp, nil) on a single-city hex: City#get_slot
    /// (the first slot with neither a token nor a reservation), inserted.
    fn g1871_add_reservation(&mut self, hex: &str, corp: &str) {
        let Some(&hi) = self.hex_idx.get(hex) else { return };
        if self.hexes[hi].tile.cities.is_empty() {
            return;
        }
        let slot = self.g1871_get_slot(hi, 0, corp).unwrap_or(0);
        let v = self.g71m().city_reservations.entry(format!("{hex}#0")).or_default();
        while v.len() < slot {
            v.push(None);
        }
        v.insert(slot, Some(corp.to_string()));
    }

    /// City#get_slot(corporation): its reservation, else the first slot with
    /// neither a token nor a reservation.
    pub(crate) fn g1871_get_slot(&self, hi: usize, ci: usize, corp: &str) -> Option<usize> {
        let hex = &self.hexes[hi];
        let city = &hex.tile.cities[ci];
        let res = self.g71().city_reservations.get(&format!("{}#{ci}", hex.id)).cloned().unwrap_or_default();
        let reservation = res.iter().position(|r| r.as_deref() == Some(corp));
        let open = (0..city.tokens.len()).find(|&i| city.tokens[i].is_none() && res.get(i).map_or(true, |r| r.is_none()));
        reservation.or(open)
    }

    /// City#exchange_token(token): the token into `get_slot` (the
    /// reservation stays).
    fn g1871_exchange_token(&mut self, hex: &str, corp: &str, token: crate::entities::Token) {
        let Some(&hi) = self.hex_idx.get(hex) else { return };
        let Some(slot) = self.g1871_get_slot(hi, 0, corp) else { return };
        let city = &mut self.hexes[hi].tile.cities[0];
        while city.tokens.len() <= slot {
            city.tokens.push(None);
        }
        city.tokens[slot] = Some(token);
    }

    /// A corporation's token `idx` placed on its home city (Token#place +
    /// City#exchange_token).
    fn g1871_place_corp_token(&mut self, corp: &str, idx: usize, hex: &str) {
        let ci = self.g1871_ci(corp);
        let mut tok = self.corporations[ci].tokens[idx].clone();
        tok.used = true;
        tok.city_hex_id = hex.to_string();
        self.corporations[ci].tokens[idx].used = true;
        self.corporations[ci].tokens[idx].city_hex_id = hex.to_string();
        self.g1871_exchange_token(hex, corp, tok);
    }

    /// The home hex of a corporation (CORPORATIONS' `coordinates`).
    pub(crate) fn g1871_home(&self, corp: &str) -> &'static str {
        data::corporations().iter().find(|c| c.sym == corp).map_or("", |c| c.home_hex)
    }

    /// G1871#setup_preround.
    fn g1871_setup_preround(&mut self) {
        // @corporations[0..6].sort_by { rand } (7 draws): the 1st is the
        // Mainline, the 2nd the Shortline, the 3rd the random corporation
        let first7: Vec<String> = self.g71().corporations[..7].to_vec();
        let rest: Vec<String> = self.g71().corporations[7..].to_vec();
        let st = self.g71m();
        let mut keyed: Vec<(u64, usize, String)> =
            first7.into_iter().enumerate().map(|(i, c)| (st.rng.next(), i, c)).collect();
        keyed.sort_by_key(|(r, i, _)| (*r, *i));
        let shuffled: Vec<String> = keyed.into_iter().map(|(_, _, c)| c).collect();
        st.random_corporation = shuffled[2].clone();
        // unsort 2..6 by NUMBERS
        let number = |c: &str| data::NUMBERS.iter().find(|(s, _)| *s == c).map_or(99, |(_, n)| *n);
        let mut others: Vec<String> = shuffled[2..].to_vec();
        others.sort_by_key(|c| number(c));
        let mut corporations = shuffled[..2].to_vec();
        corporations.extend(others);
        corporations.extend(rest);
        st.corporations = corporations.clone();

        let ml = corporations[0].clone();
        let sl = corporations[1].clone();
        // the names: "<full name minus its last char>ML" / "SL"
        for (c, tag) in [(&ml, "ML"), (&sl, "SL")] {
            let cs = st.corps.get_mut(c).expect("corp");
            let mut name: String = cs.full_name.clone();
            name.pop();
            cs.full_name = format!("{name}{tag}");
        }
        st.corps.get_mut(&ml).unwrap().float_percent = 50;
        // par_corporation (STOCK_MARKET_TOKEN_TIMING :par): the Mainline at
        // [1, 1] (92), the Shortline at [2, 1] (86)
        for (c, at) in [(&ml, (1usize, 1usize)), (&sl, (2usize, 1usize))] {
            st.market.arrive(c, at);
            let cs = st.corps.get_mut(c).unwrap();
            cs.par = Some(at);
            cs.price = Some(at);
        }
        // the Mainline's and the Shortline's first tokens on their homes
        let (mlh, slh) = (self.g1871_home(&ml), self.g1871_home(&sl));
        self.g1871_place_corp_token(&ml, 0, mlh);
        self.g1871_place_corp_token(&sl, 0, slh);

        // the Union Bank: Player.new(-1, 'Union Bank') appended (its cash 0)

        // tranches [[ML, SL], [nil], [nil, nil], [nil, nil, nil]]
        let st = self.g71m();
        st.tranches = vec![vec![Some(ml.clone()), Some(sl.clone())], vec![None], vec![None, None], vec![None, None, None]];
        st.current_tranch_index = st.tranches.iter().position(|t| t.iter().any(Option::is_none)).unwrap_or(0);

        // @peir_corporation_shares / @peir_company_shares: the five other
        // town companies by their number, "PEIR_<i>"
        let others: Vec<String> = corporations[2..7].to_vec();
        for (i, c) in others.iter().enumerate() {
            st.peir_corporation_shares.push((c.clone(), format!("PEIR_{i}")));
            st.peir_company_shares.push((format!("P{}", number(c)), format!("PEIR_{i}")));
        }

        // the neutral token in G11 (blocks tokens, routes pass)
        let mut neutral = crate::entities::Token::new(NEUTRAL.to_string(), 0);
        neutral.used = true;
        neutral.token_type = "neutral".to_string();
        neutral.city_hex_id = NEUTRAL_HEX.to_string();
        self.g1871_exchange_token(NEUTRAL_HEX, NEUTRAL, neutral);

        // the five other homes: the reservation removed, a PEIR token
        // placed; the P companies created and appended to @companies
        for (i, c) in others.iter().enumerate() {
            let home = self.g1871_home(c);
            if let Some(v) = self.g71m().city_reservations.get_mut(&format!("{home}#0")) {
                if let Some(pos) = v.iter().position(|r| r.as_deref() == Some(c.as_str())) {
                    v[pos] = None;
                }
            }
            self.g1871_place_corp_token(PEIR, i, home);
            let full = self.g71().corps[c].full_name.clone();
            let sym = format!("P{}", number(c));
            let mut co = crate::entities::Company::new(sym.clone(), format!("PEIR - {full}"), 80, 0);
            co.no_buy = true;
            self.companies.push(co);
            let st = self.g71m();
            st.peir_companies.push(sym.clone());
            st.companies.push(sym);
        }
        self.company_idx =
            std::sync::Arc::new(self.companies.iter().enumerate().map(|(i, c)| (c.sym.clone(), i)).collect());

        // the shares (`cache_objects`' @_shares follows the reordered
        // @corporations)
        let percents: BTreeMap<&str, &[u8]> = data::corporations().iter().map(|c| (c.sym, c.shares)).collect();
        let order = self.g71().corporations.clone();
        let st = self.g71m();
        for c in &order {
            st.shares.add_corporation(c, percents[c.as_str()]);
        }
    }

    /// G1871#setup (after `init_round`).
    fn g1871_game_setup(&mut self) {
        let sl = self.g1871_shortline();
        // shortline.shares.last(3): not buyable (the exchange shares)
        let sl_own = self.g71().shares.shares_of(&EntityId::corporation(&sl), &sl);
        for &i in sl_own.iter().rev().take(3) {
            self.g71m().shares.all[i].buyable = false;
        }
        // the King's Mail to the PEIR; the PEIR's $200
        if let Some(i) = self.g1871_co_idx(KM) {
            self.companies[i].owner = EntityId::corporation(PEIR);
        }
        self.g71m().corp_companies.entry(PEIR.to_string()).or_default().push(KM.to_string());
        let pi = self.g1871_ci(PEIR);
        self.corporations[pi].cash += 200;
        self.bank.cash -= 200;
        // @peir_shares = peir.shares (before they move to the market)
        let peir_own = self.g71().shares.shares_of(&EntityId::corporation(PEIR), PEIR);
        let ids: Vec<String> = peir_own.iter().map(|&i| self.g71().shares.all[i].id()).collect();
        self.g71m().peir_shares = ids;
        // the PEIR: `floated?` (float_percent 0) is true from the start
        self.corporations[pi].floated = true;

        // every buyable share of each corporation to the market
        // (transfer_shares: price 0; no presidency yet)
        let order = self.g71().corporations.clone();
        for c in &order {
            let own = self.g71().shares.shares_of(&EntityId::corporation(c), c);
            let buyable: Vec<usize> = own.into_iter().filter(|&i| self.g71().shares.all[i].buyable).collect();
            self.g1871_transfer_shares(&buyable, &EntityId::market(), true);
        }

        // the Union Bank receives mainline_8 and the random corporation's _8
        let random = self.g71().random_corporation.clone();
        for id in ["mainline_8".to_string(), format!("{random}_8")] {
            if let Some(i) = self.g1871_share_by_id(&id) {
                self.g1871_buy_shares_free(&ub_id(), &[i], true);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The share pool's operations at setup and in the auction (with money and
// presidency swaps: `pool.rs`)
// ---------------------------------------------------------------------------

impl BaseGame {
    /// SharePool#transfer_shares(bundle, to, price: 0): the certificates (all
    /// of one owner) with their whole percent, no money; the presidency
    /// check with `allow_president_change` (`pool.rs`).
    pub(crate) fn g1871_transfer_shares(&mut self, shares: &[usize], to: &EntityId, allow_president_change: bool) {
        if shares.is_empty() {
            return;
        }
        let corp = self.g71().shares.all[shares[0]].corp.clone();
        let pct: i32 = shares.iter().map(|&i| self.g71().shares.all[i].percent).sum();
        let b = pool::Bundle { corp, shares: shares.to_vec(), percent: pct };
        // (no money moves, so the transfer cannot fail)
        let _ = self.g1871_transfer(&b, to, None, None, allow_president_change);
    }

    /// G1871#player_distance_for_president: the Union Bank always loses
    /// (`players.size + 1`, the Union Bank counted in `@players`); otherwise
    /// the seat distance over `players.reject(&:bankrupt)` (the Union Bank
    /// last among them).
    pub(crate) fn g1871_player_distance_for_president(&self, a: &EntityId, b: &EntityId) -> i64 {
        if a.is_none() || b.is_none() {
            return 0;
        }
        if *a == ub_id() || *b == ub_id() {
            return self.g1871_ruby_players().len() as i64 + 1;
        }
        let mut live: Vec<EntityId> =
            self.players.iter().filter(|p| !p.bankrupt).map(|p| EntityId::player(p.id)).collect();
        live.push(ub_id());
        let ia = live.iter().position(|x| x == a).unwrap_or(0) as i64;
        let ib = live.iter().position(|x| x == b).unwrap_or(0) as i64;
        if ia < ib {
            ib - ia
        } else {
            ib - (ia - live.len() as i64)
        }
    }

    /// SharePool#buy_shares(entity, bundle, exchange: :free): the
    /// certificates at no price (`pool.rs`).
    pub(crate) fn g1871_buy_shares_free(&mut self, to: &EntityId, shares: &[usize], allow_president_change: bool) {
        if shares.is_empty() {
            return;
        }
        let corp = self.g71().shares.all[shares[0]].corp.clone();
        let pct: i32 = shares.iter().map(|&i| self.g71().shares.all[i].percent).sum();
        let b = pool::Bundle { corp, shares: shares.to_vec(), percent: pct };
        // (free: no money moves; the setup's and the auction's free shares
        // float no PEIR company, so this cannot fail)
        let _ = self.g1871_pool_buy(to, &b, true, None, allow_president_change);
    }

    /// Corporation#floated? (`@floated ||= ...`): sticky once true.
    pub(crate) fn g1871_floated(&mut self, corp: &str) -> bool {
        let floated = self.g1871_floated_now(corp);
        if floated {
            let ci = self.g1871_ci(corp);
            self.corporations[ci].floated = true;
        }
        floated
    }

    /// What Ruby's `floated?` answers now (the sticky flag, else the float
    /// condition), without setting the flag.
    pub(crate) fn g1871_floated_now(&self, corp: &str) -> bool {
        let ci = self.g1871_ci(corp);
        if self.corporations[ci].floated {
            return true;
        }
        let st = self.g71();
        let cs = &st.corps[corp];
        let me = EntityId::corporation(corp);
        let sp = st.shares.share_percent_forced(corp, cs.forced_share_percent);
        let ipo_pct = st.shares.percent_of(&me, corp);
        let in_market = if cs.float_excludes_market { st.shares.num_market_shares(corp) * sp } else { 0 };
        // percent_in_reserved: num_ipo_reserved_shares * share_percent
        let reserved: i32 = st
            .shares
            .shares_of(&me, corp)
            .iter()
            .filter(|&&i| !st.shares.all[i].buyable)
            .map(|&i| st.shares.all[i].percent)
            .sum();
        let in_reserved = if cs.float_includes_reserved && sp > 0 { shares::ruby_div(reserved, sp) * sp } else { 0 };
        ipo_pct <= 100 - cs.float_percent - in_market + in_reserved
    }

    /// G1871#float_corporation: Game::Base's (STOCK_MARKET_TOKEN_TIMING
    /// :par, so no market move; `:full` capitalization: the bank pays the
    /// company its `par_price` — the market price, `always_market_price` —
    /// times its ten shares; `:incremental` / `:none` nothing), then the PEIR
    /// hand-off for a PEIR-homed company (`peir.rs`).
    pub(crate) fn g1871_float_corporation(&mut self, corp: &str) {
        self.g1871_capitalize(corp);
        if let Err(e) = self.g1871_peir_handoff(corp) {
            self.g1871_record_leniency(format!("{corp}'s PEIR hand-off: {}", e.message));
        }
    }

    /// Game::Base#float_corporation's capitalisation.
    fn g1871_capitalize(&mut self, corp: &str) {
        let cap = self.g71().corps[corp].capitalization.clone();
        if cap == "incremental" || cap == "none" {
            return;
        }
        let par = self.g1871_cell_price(self.g1871_par_price_cell(corp)).unwrap_or(0);
        let total = self.g71().shares.total_shares(corp);
        let amount = par * total;
        let ci = self.g1871_ci(corp);
        self.corporations[ci].cash += amount;
        self.bank.cash -= amount;
    }

    /// Note an action Ruby processes that the engine takes as Ruby does but
    /// that the printed rules or the site's menus would not offer (or a part
    /// of a later stage reached early): kept with the move number.
    pub(crate) fn g1871_record_leniency(&mut self, what: String) {
        let n = self.move_number;
        self.g71m().leniencies.push(format!("@{n}: {what}"));
    }
}

// ---------------------------------------------------------------------------
// The round machine
// ---------------------------------------------------------------------------

impl BaseGame {
    /// Ruby `Game::Base#process_single_action` for a 1871 game, atomically:
    /// a rejected action leaves the game exactly as it was.
    pub(crate) fn g1871_process_action(&mut self, action: &Action) -> Result<(), GameError> {
        if self.finished {
            return err("Game is already finished");
        }
        // the action's extra fields (`Pending`), consumed by it
        let pending = self.g71m().pending.take().unwrap_or_default();
        let backup = self.clone_for_search_without_log();
        let r = self.g1871_process_inner(action, &pending);
        match r {
            Ok(()) => {
                self.move_number += 1;
                self.g1871_sync_round_view();
                Ok(())
            }
            Err(e) => {
                let log = std::mem::take(&mut self.action_log);
                *self = backup;
                self.action_log = log;
                Err(e)
            }
        }
    }

    fn g1871_process_inner(&mut self, action: &Action, pending: &Pending) -> Result<(), GameError> {
        if self.r71().kind == RoundKind::Operating && self.g71().park_at_or {
            return err(format!("1871: parked at the operating round ({})", action.action_type()));
        }
        self.g1871_round_process_with(action, pending)?;
        // action_processed: Game::Base's close cell (1871's market has none)
        // process_single_action: game_end_check (an immediate end), then the
        // round loop with the same [reason, timing].
        let trigger = self.g1871_game_end_check();
        if let Some((reason, timing)) = &trigger {
            if timing == "immediate" {
                self.g1871_end_game(reason);
            }
        }
        self.g1871_transition_loop(trigger)
    }

    /// Ruby `Round::Base#process_action`: the first active step that can
    /// process the action or blocks (a blocking step that can't refuses it),
    /// `acted`, the step's `process_*`, `@at_start = false`, `skip_steps`,
    /// the round's `after_process`. The auction's and the split's hidden auto
    /// actions come back here (Ruby's `@round.process_action` inside the
    /// step).
    pub(crate) fn g1871_round_process(&mut self, action: &Action) -> Result<(), GameError> {
        self.g1871_round_process_with(action, &Pending::default())
    }

    /// [`Self::g1871_round_process`] with the action's extra fields.
    pub(crate) fn g1871_round_process_with(&mut self, action: &Action, pending: &Pending) -> Result<(), GameError> {
        self.g1871_clear_cache();
        if self.finished {
            return err(format!("Cannot process action {}: the game is over", action.action_type()));
        }
        let ent = self.g1871_entity_typed(action.entity_id(), pending.entity_type.as_deref());
        let atype = action.action_type();
        let n = self.r71().steps.len();
        let mut chosen = None;
        for i in 0..n {
            if !self.g1871_step_active(i) {
                continue;
            }
            let process = self.g1871_step_actions(i, &ent).contains(&atype);
            let blocking = self.g1871_step_blocking(i);
            if blocking && !process {
                return err(format!(
                    "Blocking step {} cannot process action {} (entity {})",
                    self.r71().steps[i].ruby_name(),
                    atype,
                    action.entity_id()
                ));
            }
            if blocking || process {
                chosen = Some(i);
                break;
            }
        }
        let Some(i) = chosen else {
            return err(format!("No step found for action {} (entity {})", atype, action.entity_id()));
        };
        self.r71m().acted[i] = true;
        self.g1871_step_process(i, &ent, action, pending)?;
        self.r71m().at_start = false;
        self.g1871_skip_steps();
        self.g1871_clear_cache();
        self.g1871_after_process(action)
    }

    // -- the steps ------------------------------------------------------------

    /// Ruby `step.active?`.
    pub(crate) fn g1871_step_active(&self, i: usize) -> bool {
        let r = self.r71();
        match r.steps[i] {
            // Auction#active?: `!@companies.empty?`
            Step::Auction => !r.auction.companies.is_empty(),
            // SplitCorporation#active?: `@round.split_active?`
            Step::SplitCorporation => self.g1871_split_active(),
            // HunsletPurchaseTrain#active?: `!@hunslet.closed?`
            Step::HunsletPurchaseTrain => {
                self.g1871_co_idx(split::HSE).map_or(false, |k| !self.companies[k].closed)
            }
            // DiscardTrain#active?: `!crowded_corps.empty?`
            Step::DiscardTrain => !self.g1871_crowded_corps().is_empty(),
            _ => !r.passed[i],
        }
    }

    /// Ruby `step.blocks?`.
    pub(crate) fn g1871_step_blocks(&self, i: usize) -> bool {
        !matches!(
            self.r71().steps[i],
            Step::Exchange | Step::OrExchange | Step::Bankrupt | Step::SpecialTrack | Step::BuyCompany
        )
    }

    /// Ruby `step.current_entity` (`active_entities[0]`).
    pub(crate) fn g1871_step_current_entity(&self, i: usize) -> Option<Ent> {
        match self.r71().steps[i] {
            Step::SplitCorporation => self.g1871_split_player().map(Ent::Player),
            Step::DiscardTrain => self.g1871_crowded_corps().into_iter().next().map(Ent::Corp),
            _ => self.g1871_round_entity(),
        }
    }

    /// `entities[entity_index]` as an entity.
    pub(crate) fn g1871_round_entity(&self) -> Option<Ent> {
        let r = self.r71();
        if r.kind == RoundKind::Operating {
            return r.or_entities.get(r.entity_index).map(|c| Ent::Corp(c.clone()));
        }
        r.entities.get(r.entity_index).map(|&p| Ent::Player(p))
    }

    /// Ruby `step.blocking?` = `blocks? && !current_actions.empty?`
    /// (`current_actions`: nothing for a closed entity); HunsletPurchaseTrain
    /// never blocks.
    pub(crate) fn g1871_step_blocking(&self, i: usize) -> bool {
        if !self.g1871_step_blocks(i) || self.r71().steps[i] == Step::HunsletPurchaseTrain {
            return false;
        }
        match self.g1871_step_current_entity(i) {
            Some(Ent::Corp(c)) if self.corporations[self.g1871_ci(&c)].closed => false,
            Some(e) => !self.g1871_step_actions(i, &e).is_empty(),
            None => false,
        }
    }

    /// Ruby `step.actions(entity)`.
    pub(crate) fn g1871_step_actions(&self, i: usize, ent: &Ent) -> Vec<&'static str> {
        match self.r71().steps[i] {
            Step::Auction => self.g1871_auction_actions(ent),
            Step::BuySellParSplitShares => self.g1871_bsps_actions(ent),
            Step::Exchange => self.g1871_exchange_actions(ent),
            Step::SplitCorporation => self.g1871_split_step_actions(ent),
            s => self.g1871_or_step_actions(s, ent),
        }
    }

    fn g1871_step_process(&mut self, i: usize, ent: &Ent, action: &Action, pending: &Pending) -> Result<(), GameError> {
        match self.r71().steps[i] {
            Step::Auction => self.g1871_auction_process(ent, action),
            Step::BuySellParSplitShares => self.g1871_bsps_process(ent, action, pending),
            Step::Exchange => self.g1871_exchange_process(ent, action, pending),
            Step::SplitCorporation => self.g1871_split_process(ent, action),
            _ => self.g1871_or_step_process(i, ent, action, pending),
        }
    }

    /// Ruby `step.pass!` (Passer#pass!, with the steps' overrides).
    pub(crate) fn g1871_step_pass(&mut self, i: usize) {
        match self.r71().steps[i] {
            Step::BuySellParSplitShares => {
                self.r71m().passed[i] = true;
                self.g1871_bsps_pass();
            }
            Step::BuyTrain => {
                let o = &mut self.r71m().oper;
                o.last_share_sold_price = None;
                o.last_share_issued_price = None;
                self.r71m().passed[i] = true;
            }
            Step::Dividend => self.g1871_dividend_pass(i),
            _ => self.r71m().passed[i] = true,
        }
    }

    /// Ruby `step.skip!` (Step::Base's: `pass!`; Dividend's: a withhold).
    fn g1871_step_skip(&mut self, i: usize) {
        match self.r71().steps[i] {
            Step::Dividend => {
                if let Err(e) = self.g1871_dividend_skip(i) {
                    self.g1871_record_leniency(format!("the Dividend step's skip failed: {}", e.message));
                    self.r71m().passed[i] = true;
                }
            }
            _ => self.g1871_step_pass(i),
        }
    }

    /// Ruby `Round::Base#skip_steps`: each active, blocking-capable step
    /// before the first blocking one is skipped (nothing while the round's
    /// entity is closed).
    pub(crate) fn g1871_skip_steps(&mut self) {
        if let Some(Ent::Corp(c)) = self.g1871_round_entity() {
            if self.corporations[self.g1871_ci(&c)].closed {
                return;
            }
        }
        for i in 0..self.r71().steps.len() {
            if !self.g1871_step_active(i) || !self.g1871_step_blocks(i) {
                continue;
            }
            if self.g1871_step_blocking(i) {
                break;
            }
            self.g1871_step_skip(i);
        }
    }

    /// Ruby `round.active_step`: the first active blocking step; in the
    /// operating round Ruby's memo (`@active_step ||=`) is kept while it holds
    /// a step.
    pub(crate) fn g1871_active_step(&self) -> Option<usize> {
        if self.r71().kind != RoundKind::Operating {
            return self.g1871_active_step_fresh();
        }
        if let Some(i) = self.r71().memo.get() {
            return Some(i);
        }
        let v = self.g1871_active_step_fresh();
        self.r71().memo.set(v);
        v
    }

    /// The first active blocking step now (no memo).
    pub(crate) fn g1871_active_step_fresh(&self) -> Option<usize> {
        (0..self.r71().steps.len()).find(|&i| self.g1871_step_active(i) && self.g1871_step_blocking(i))
    }

    /// Ruby `clear_cache!`.
    pub(crate) fn g1871_clear_cache(&self) {
        if let Some(st) = self.g1871.as_deref() {
            st.round.memo.set(None);
        }
    }

    /// Ruby `@round.after_process(action)` (Round::Auction has none;
    /// Round::Stock moves to the next player once no step is active;
    /// Round::Operating's ends the operator's turn).
    fn g1871_after_process(&mut self, action: &Action) -> Result<(), GameError> {
        match self.r71().kind {
            RoundKind::Auction => Ok(()),
            RoundKind::Stock => {
                if self.g1871_active_step().is_none() {
                    self.g1871_stock_next_entity()?;
                }
                Ok(())
            }
            RoundKind::Operating => self.g1871_or_after_process(action),
        }
    }

    /// Whether the live round is finished (Ruby `@round.finished?`).
    pub(crate) fn g1871_round_finished(&self) -> bool {
        if self.finished {
            return true;
        }
        match self.r71().kind {
            RoundKind::Auction => self.g1871_active_step().is_none(),
            // Round::Stock#finished?: every player passed
            RoundKind::Stock => self.r71().entities.iter().all(|&p| self.g1871_player_passed(p)),
            RoundKind::Operating if self.g71().park_at_or => false,
            RoundKind::Operating => self.g1871_or_finished(),
        }
    }

    /// The `while @round.finished? && !@finished` loop of
    /// `process_single_action`, with the `[reason, timing]` the action's
    /// `game_end_check` returned (Ruby keeps those locals for the loop).
    pub(crate) fn g1871_transition_loop(&mut self, trigger: Option<(String, String)>) -> Result<(), GameError> {
        let (reason, timing) = trigger.unzip();
        for _ in 0..10_000 {
            if self.finished || !self.g1871_round_finished() {
                return Ok(());
            }
            // @round.entities.each(&:unpass!)
            if self.r71().kind != RoundKind::Operating {
                for p in self.r71().entities.clone() {
                    self.g1871_unpass_player(p);
                }
            }
            if self.g1871_end_now(timing.as_deref()) {
                self.g1871_end_game(reason.as_deref().unwrap_or_default());
                return Ok(());
            }
            if self.turn >= 100 {
                self.g1871_end_game("dnf");
                return Ok(());
            }
            // transition_to_next_round!: store_player_info, next_round!
            self.g1871_store_player_info();
            self.g1871_next_round()?;
        }
        err("1871: round transitions did not settle")
    }

    /// Game::Base `next_round!` (the auction: `when init_round.class`, G1871's
    /// `init_round` memoized, so no new round and no RNG draw), then
    /// `finalize_round_setup` (`at_start`, the round's `setup`).
    pub(crate) fn g1871_next_round(&mut self) -> Result<(), GameError> {
        match self.r71().kind {
            RoundKind::Auction => {
                self.g1871_reorder_players_after_auction();
                self.g1871_new_stock_round();
                self.g1871_stock_setup()
            }
            RoundKind::Stock => self.g1871_end_stock_round(),
            RoundKind::Operating => {
                let round_num = self.r71().round_num;
                if round_num < self.g71().operating_rounds {
                    self.g1871_new_operating_round(round_num + 1);
                    self.g1871_operating_setup();
                    Ok(())
                } else {
                    self.turn += 1;
                    self.g1871_new_stock_round();
                    self.g1871_stock_setup()
                }
            }
        }
    }

    /// G1871#reorder_players after the auction: `@players` without the Union
    /// Bank sorted by `[cash, index in the current order]` (least cash
    /// first; ties by the order, seat 1 first). Under
    /// `pdf_first_sr_ties_from_last_auctioneer` ties go in turn order from
    /// the last item's auctioneer.
    fn g1871_reorder_players_after_auction(&mut self) {
        let current: Vec<u32> = self.players.iter().map(|p| p.id).collect();
        let n = current.len();
        let start = if self.g1871_pdf("first_sr_ties_from_last_auctioneer") {
            self.r71().auction.last_auctioneer.and_then(|a| current.iter().position(|&p| p == a)).unwrap_or(0)
        } else {
            0
        };
        let rank = |p: u32| -> usize {
            let i = current.iter().position(|&x| x == p).unwrap_or(0);
            (i + n - start) % n
        };
        let mut keyed: Vec<(i32, usize, crate::entities::Player)> =
            self.players.drain(..).map(|p| (p.cash, rank(p.id), p)).collect();
        keyed.sort_by_key(|(c, r, _)| (*c, *r));
        self.players = keyed.into_iter().map(|(_, _, p)| p).collect();
        self.player_order = self.players.iter().map(|p| p.id).collect();
        self.priority_deal_player = self.players[0].id;
    }

    fn g1871_new_stock_round(&mut self) {
        self.g71m().round_counter += 1;
        let players: Vec<u32> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
        self.g71m().round = RoundSt::new(RoundKind::Stock, 1, players);
    }

    /// Mirror the live round into the shared `Round` / `round_state` so
    /// generic readers (PyO3 `round()`, `debug_state`, the active entity)
    /// see it.
    pub(crate) fn g1871_sync_round_view(&mut self) {
        let r = self.r71().clone();
        let current = self.g1871_active_step().and_then(|i| self.g1871_step_current_entity(i));
        self.round_state.round_type = r.kind.ruby_name().to_string();
        self.round_state.round_num = r.round_num;
        self.round_state.active_entity_id = match &current {
            Some(Ent::Player(p)) => EntityId::player(*p),
            Some(Ent::UnionBank) => ub_id(),
            Some(Ent::Corp(c)) => EntityId::corporation(c),
            Some(Ent::Company(c)) => EntityId(format!("company:{c}")),
            None => EntityId::none(),
        };
        let ids: Vec<u32> = self.players.iter().map(|p| p.id).collect();
        let cur_pid = match current {
            Some(Ent::Player(p)) => p,
            Some(Ent::Corp(c)) => self.g1871_acting_for(&self.g71().corps[&c].owner).unwrap_or(ids[0]),
            _ => r.entities.get(r.entity_index).copied().unwrap_or(ids[0]),
        };
        let mut s = crate::rounds::StockState::new(&ids, ids[0]);
        s.current_player_index = s.player_order.iter().position(|&p| p == cur_pid).unwrap_or(0);
        s.turn = self.turn;
        self.round = crate::rounds::Round::Stock(s);
    }

    /// The legal action types for the acting entity (Ruby `actions_for` over
    /// the round's current entity).
    pub(crate) fn g1871_action_types(&self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        let Some(bi) = self.g1871_active_step() else { return Vec::new() };
        let Some(ent) = self.g1871_step_current_entity(bi) else { return Vec::new() };
        let mut out: Vec<String> = Vec::new();
        for i in 0..self.r71().steps.len() {
            if self.g1871_step_active(i) {
                for t in self.g1871_step_actions(i, &ent) {
                    if !out.iter().any(|x| x == t) {
                        out.push(t.to_string());
                    }
                }
                if self.g1871_step_blocking(i) {
                    break;
                }
            }
        }
        out
    }

    /// Ruby `@game.end_game!`: finished, `store_player_info` (the Union Bank
    /// company's value), `@round_counter += 1`.
    pub(crate) fn g1871_end_game(&mut self, reason: &str) {
        if self.finished {
            return;
        }
        self.g71m().game_end_reason = Some(reason.to_string());
        self.finished = true;
        self.g1871_store_player_info();
        self.g71m().round_counter += 1;
    }

    /// Game::Base#game_end_check over GAME_END_CHECK (`bankrupt`
    /// :immediate — BANKRUPTCY_ENDS_GAME_AFTER :one: any player bankrupt;
    /// `final_phase` :one_more_full_or_set — the phase is the last, D), with
    /// GAME_END_TIMING_PRIORITY; `@final_turn = turn + 1` once a
    /// `one_more_full_or_set` trigger is set.
    pub(crate) fn g1871_game_end_check(&mut self) -> Option<(String, String)> {
        let pri = crate::title::g1871_data::GAME_END_TIMING_PRIORITY;
        let rank = |t: &str| pri.iter().position(|x| *x == t).unwrap_or(pri.len());
        let last_phase = crate::title::g1871_data::phases().len().saturating_sub(1);
        for &(reason, after) in crate::title::g1871_data::GAME_END_CHECK {
            let hit = match reason {
                "bankrupt" => self.players.iter().any(|p| p.bankrupt),
                "final_phase" => self.g71().phase_index == last_phase,
                _ => false,
            };
            if !hit {
                continue;
            }
            if let Some((_, cur)) = &self.g71().game_end_trigger {
                if rank(after) >= rank(cur) {
                    continue;
                }
            }
            self.g71m().game_end_trigger = Some((reason.to_string(), after.to_string()));
        }
        let trig = self.g71().game_end_trigger.clone();
        if let Some((_, after)) = &trig {
            if after == "one_more_full_or_set" && self.g71().final_turn.is_none() {
                let t = self.turn + 1;
                self.g71m().final_turn = Some(t);
            }
        }
        trig
    }

    /// Game::Base#end_now?(after) (`round_end`: the operating round).
    fn g1871_end_now(&self, after: Option<&str>) -> bool {
        let Some(after) = after else { return false };
        match after {
            "immediate" | "current_round" => true,
            _ => {
                if self.r71().kind != RoundKind::Operating {
                    return false;
                }
                if after == "current_or" {
                    return true;
                }
                let final_or = self.r71().round_num == self.g71().operating_rounds;
                if final_or && after == "one_more_full_or_set" {
                    return Some(self.turn) == self.g71().final_turn;
                }
                final_or
            }
        }
    }

    /// The Union Bank's value (Ruby `@union_bank.value`, Player#value: its
    /// cash and its shares of ipoed companies; it holds no company).
    pub(crate) fn g1871_ub_value(&self) -> i32 {
        self.g71().ub_cash + self.g1871_shares_value(&ub_id())
    }

    /// Player#value's shares: `shares.select { |s| s.corporation.ipoed }
    /// .sum(&:price)` (Share#price: price per share x shares, rounded up; a
    /// share in its corporation's own treasury at par, else at the market).
    fn g1871_shares_value(&self, holder: &EntityId) -> i32 {
        let st = self.g71();
        let mut v = 0;
        for s in st.shares.owned_by(holder) {
            let Some(cs) = st.corps.get(&s.corp) else { continue };
            if !cs.ipoed {
                continue;
            }
            let at = if s.owner == EntityId::corporation(&s.corp) { cs.par } else { cs.price };
            let price = at.and_then(|at| st.market.cell(at)).map_or(0, |c| c.price);
            let sp = st.shares.share_percent_forced(&s.corp, cs.forced_share_percent);
            if sp == 0 {
                continue;
            }
            let num = s.percent as f64 / sp as f64;
            v += (price as f64 * num).ceil() as i32;
        }
        v
    }

    /// G1871#player_value(player): Ruby `Player#value` (cash + shares of
    /// ipoed companies + companies at their value), after setting the Union
    /// Bank company's value to the Union Bank's own when the player owns it.
    /// (The end-of-game scoring is the operating round stage's.)
    pub(crate) fn g1871_player_value(&self, pid: u32) -> i32 {
        let mut v = self.g1871_player_cash(pid) + self.g1871_shares_value(&EntityId::player(pid));
        for c in self.g71().player_companies.get(&pid).into_iter().flatten() {
            v += if c == UB_COMPANY && self.g1871_owns_ub(pid) { self.g1871_ub_value() } else { self.g1871_company_value(c) };
        }
        v
    }

    /// Game::Base#store_player_info at a round's end: `player_value(p)` for
    /// every player, which (G1871#player_value) sets the Union Bank company's
    /// value to the Union Bank's worth for its owner — a value the companies'
    /// listing shows from then on.
    pub(crate) fn g1871_store_player_info(&mut self) {
        let Some(i) = self.g1871_co_idx(UB_COMPANY) else { return };
        if self.companies[i].owner.player_id().is_some() {
            self.companies[i].value = self.g1871_ub_value();
        }
    }

    pub(crate) fn g1871_results(&self) -> std::collections::HashMap<u32, i32> {
        self.players.iter().map(|p| (p.id, self.g1871_player_value(p.id))).collect()
    }
}
