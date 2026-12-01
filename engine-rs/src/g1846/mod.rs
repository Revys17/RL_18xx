//! 1846 (and, later, its `G1846::Game` subclasses: 18 Los Angeles, ...) — a
//! Ruby-faithful step machine over the shared `BaseGame` state, with its own
//! share pool. docs/RUST_PORT_1817_1871_1846.md §8 is the plan; its "Port
//! log (1846)" section is this module's record.
//!
//! Why a separate machine (as `crate::g1822` and `crate::g1817` are for
//! their families): 1846's draft, removals, minors, issue / redeem,
//! receivership and the company's bankruptcy would each be an edit to the
//! shared 1830 / 1867 rounds the training reads; here none is. Replay
//! fidelity depends on exactly WHICH step consumes each recorded action, so
//! this module mirrors Ruby's `Round::Base#process_action` / `skip_steps` /
//! `after_process` with per-step `passed` flags and per-step state, and each
//! Ruby step ports as one unit (`actions`, `active?`, `blocks?`,
//! `process_*`, `skip!`, `pass!`).
//!
//! Shared state lives where the other titles keep it (players,
//! corporations' and minors' cash / trains / tokens, companies, hexes,
//! depot, phase on `BaseGame`); the 1846-only state (Ruby's `@companies`,
//! `@corporations`, `@minors` and `@removals` lists, the share pool, the
//! 1-D market, the cities' reservations, the hexes' icons, the live round's
//! step states) lives in [`G1846State`] on `BaseGame::g1846`. Shared code
//! reaches this module through a handful of gates keyed on
//! `BaseGame::g1846.is_some()` (the constructor, `process_action_internal`,
//! `calculate_results`) — the other titles never take them.
//!
//! The family seam: [`family::Family`] holds Ruby's `self.class::`
//! constants per title, [`family::Variant`] names the subclasses that
//! override methods (only base 1846 exists today).
//!
//! Status: data, setup and seeding as Ruby's (the deck shuffle before
//! `Game#setup`, the removal draws, the GREEN group, the minors' trains and
//! tokens), the round sequence and every round's step list, the draft
//! (`DraftDistribution`, the blind picks and the last-company pass rule;
//! the foundation stage), and the stock round (`stock.rs`, on the share
//! pool's operations in `corp.rs`: par, buys from the treasury and the
//! pool, block sales, the receivership certificate buy, the market's
//! moves, the close cell) with the operating round's start (the privates'
//! payout, the operating order, the Steamboat's hold); the generator for
//! both rounds (`legal.rs`). The operating round's steps are declared with
//! their Ruby action lists and refuse to process ("not ported yet") until
//! their stage lands.

pub mod abil;
pub mod abilities;
pub mod corp;
pub mod draft;
pub mod family;
#[cfg(test)]
mod fuzz;
pub mod graph;
pub mod legal;
pub mod legal_or;
pub mod market;
#[cfg(test)]
mod neutrality;
pub mod operating;
pub mod py;
pub mod route;
pub mod shares;
pub mod stock;
#[cfg(test)]
mod stock_tests;
pub mod tile_rules;
pub mod tokens;
pub mod track;
pub mod trains;
#[cfg(test)]
mod raw_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::g1822::RubyRand;
use crate::game::BaseGame;

pub use draft::DraftSt;
use market::Market;
use shares::SharePool;
pub use stock::StockSt;

pub fn err<T>(msg: impl Into<String>) -> Result<T, GameError> {
    Err(GameError::new(msg.into()))
}

// ---------------------------------------------------------------------------
// Rounds and steps
// ---------------------------------------------------------------------------

/// The live round's kind (Ruby `@round.class`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoundKind {
    /// `Engine::Round::Draft` (`init_round`, reverse order).
    Draft,
    /// `Engine::Round::Stock`.
    Stock,
    /// `G1846::Round::Operating`.
    Operating,
}

impl RoundKind {
    /// Ruby's class name (`@round.class.name.split('::').last`, as
    /// scripts/ruby_dump.rb writes it).
    pub fn ruby_name(self) -> &'static str {
        match self {
            RoundKind::Draft => "Draft",
            RoundKind::Stock => "Stock",
            RoundKind::Operating => "Operating",
        }
    }
}

/// The Ruby step classes of 1846's rounds (game.rb `init_round`,
/// `stock_round`, `operating_round`), in their lists' order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step {
    // -- draft --
    /// G1846::Step::DraftDistribution.
    DraftDistribution,
    // -- stock --
    /// Engine::Step::DiscardTrain (stock, operating).
    DiscardTrain,
    /// G1846::Step::Assign (stock, operating).
    Assign,
    /// G1846::Step::BuySellParShares.
    BuySellParShares,
    // -- operating --
    /// G1846::Step::Bankrupt.
    Bankrupt,
    /// Engine::Step::SpecialToken.
    SpecialToken,
    /// G1846::Step::SpecialTrack.
    SpecialTrack,
    /// G1846::Step::BuyCompany (the first, non-blocking one).
    BuyCompany,
    /// G1846::Step::IssueShares.
    IssueShares,
    /// G1846::Step::TrackAndToken.
    TrackAndToken,
    /// Engine::Step::Route.
    Route,
    /// G1846::Step::Dividend.
    Dividend,
    /// G1846::Step::BuyTrain.
    BuyTrain,
    /// G1846::Step::BuyCompany with `blocks: true` (the round's last step).
    BuyCompanyBlocks,
}

impl Step {
    /// Every step class (the two BuyCompany entries are one Ruby class).
    pub const ALL: [Step; 14] = [
        Step::DraftDistribution,
        Step::DiscardTrain,
        Step::Assign,
        Step::BuySellParShares,
        Step::Bankrupt,
        Step::SpecialToken,
        Step::SpecialTrack,
        Step::BuyCompany,
        Step::IssueShares,
        Step::TrackAndToken,
        Step::Route,
        Step::Dividend,
        Step::BuyTrain,
        Step::BuyCompanyBlocks,
    ];

    /// The Ruby class name (`step.class.name.split('::').last`).
    pub fn ruby_name(self) -> &'static str {
        match self {
            Step::DraftDistribution => "DraftDistribution",
            Step::DiscardTrain => "DiscardTrain",
            Step::Assign => "Assign",
            Step::BuySellParShares => "BuySellParShares",
            Step::Bankrupt => "Bankrupt",
            Step::SpecialToken => "SpecialToken",
            Step::SpecialTrack => "SpecialTrack",
            Step::BuyCompany | Step::BuyCompanyBlocks => "BuyCompany",
            Step::IssueShares => "IssueShares",
            Step::TrackAndToken => "TrackAndToken",
            Step::Route => "Route",
            Step::Dividend => "Dividend",
            Step::BuyTrain => "BuyTrain",
        }
    }
}

/// The step lists (game.rb `init_round`, `stock_round`, `operating_round`).
pub fn round_steps(kind: RoundKind) -> Vec<Step> {
    use Step::*;
    match kind {
        RoundKind::Draft => vec![DraftDistribution],
        RoundKind::Stock => vec![DiscardTrain, Assign, BuySellParShares],
        RoundKind::Operating => vec![
            Bankrupt,
            Assign,
            SpecialToken,
            SpecialTrack,
            BuyCompany,
            IssueShares,
            TrackAndToken,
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
    /// A corporation or a minor (MS, BIG4).
    Corp(String),
    Company(String),
}

impl Ent {
    pub fn id(&self) -> String {
        match self {
            Ent::Player(p) => p.to_string(),
            Ent::Corp(c) | Ent::Company(c) => c.clone(),
        }
    }
}

/// The live round (Ruby `@round`): entities, entity index, steps with their
/// `passed` / `acted` flags, and the steps' state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoundSt {
    pub kind: RoundKind,
    pub round_num: u8,
    /// Player ids (draft, stock) or corporation / minor syms (operating),
    /// as strings; Ruby `@entities`.
    pub entities: Vec<String>,
    pub entity_index: usize,
    pub steps: Vec<Step>,
    pub passed: Vec<bool>,
    pub acted: Vec<bool>,
    /// Ruby `@round.last_to_act` (player id).
    pub last_to_act: Option<u32>,
    /// Ruby `@round.pass_order`.
    pub pass_order: Vec<u32>,
    /// DraftDistribution's state.
    pub draft: DraftSt,
    /// BuySellParShares' round state.
    #[serde(default)]
    pub stock: StockSt,
    /// The operating round's state (Round::Operating and its steps).
    #[serde(default)]
    pub oper: operating::OperSt,
    /// Ruby `@round.at_start` (true from the round's setup until its first
    /// action is processed).
    #[serde(default)]
    pub at_start: bool,
    /// Ruby `@active_step` (the round's memo: `@active_step ||=`, cleared by
    /// `clear_cache!`).
    #[serde(skip)]
    pub memo: StepMemo,
}

/// Ruby's memoized `Round#active_step` (`@active_step ||= ...`, cleared by
/// `clear_cache!`): set by the first `active_step` after a clear, kept while
/// it is a step (a nil answer is recomputed), so a later read can answer a
/// step that no longer blocks — Ruby's behaviour, which the replay follows.
/// Interior mutability: Ruby sets it from readers.
#[derive(Debug, Default)]
pub struct StepMemo(std::sync::atomic::AtomicI64);

impl StepMemo {
    const UNSET: i64 = 0;
    fn get(&self) -> Option<usize> {
        let v = self.0.load(std::sync::atomic::Ordering::Relaxed);
        if v > 0 {
            Some((v - 1) as usize)
        } else {
            None
        }
    }
    fn set(&self, i: Option<usize>) {
        self.0.store(i.map_or(Self::UNSET, |i| i as i64 + 1), std::sync::atomic::Ordering::Relaxed);
    }
}

impl Clone for StepMemo {
    fn clone(&self) -> Self {
        StepMemo(std::sync::atomic::AtomicI64::new(self.0.load(std::sync::atomic::Ordering::Relaxed)))
    }
}

impl RoundSt {
    pub fn new(kind: RoundKind, round_num: u8, entities: Vec<String>) -> Self {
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
            draft: DraftSt::default(),
            stock: StockSt::default(),
            oper: operating::OperSt::default(),
            at_start: false,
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
    /// Ruby `ipoed` (parred).
    pub ipoed: bool,
    /// Ruby `operated?`.
    pub operated: bool,
    /// The market cell (row, column); None before its par (Ruby
    /// `share_price`).
    pub price: Option<(usize, usize)>,
    /// Ruby `Corporation#owner` (the president: set by `transfer_shares`;
    /// none before its par, and in receivership).
    pub owner: EntityId,
}

impl Default for CorpSt {
    fn default() -> Self {
        CorpSt { ipoed: false, operated: false, price: None, owner: EntityId::none() }
    }
}

/// The 1846 family's own state (see the module docs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct G1846State {
    /// Ruby `@seed`.
    pub seed: u64,
    /// Ruby `@rand` (the LCG state after the draws so far).
    pub rng: RubyRand,
    /// Ruby `@companies` (ids, Ruby order: `init_companies` — COMPANIES, the
    /// 2nd edition ones left out under `first_ed`, then the Pass cards —
    /// minus `setup`'s removals).
    pub companies: Vec<String>,
    /// Ruby `@corporations` (syms in play: CORPORATIONS minus `setup`'s
    /// GREEN removals).
    pub corporations: Vec<String>,
    /// Ruby `@minors` (MS, BIG4).
    pub minors: Vec<String>,
    /// Ruby `@removals` (the removed companies and corporations, ids, in
    /// the order `remove_from_group!` rejected them).
    pub removals: Vec<String>,
    /// The removal draws as Ruby logged them ("Removing A, B"): each group's
    /// names in draw order.
    pub removal_log: Vec<Vec<String>>,
    /// Ruby `Player#companies` (each player's companies, the order they
    /// reached the player: the draft's payment at its end, later purchases).
    pub player_companies: BTreeMap<u32, Vec<String>>,
    /// Every certificate and each corporation's `share_holders`.
    pub shares: SharePool,
    /// The 1-D market and its cell occupants.
    pub market: Market,
    pub corps: BTreeMap<String, CorpSt>,
    /// Ruby City#reservations, positional by slot, keyed "HEX#city".
    pub city_reservations: BTreeMap<String, Vec<Option<String>>>,
    /// Ruby Tile#reservations (tile-level), keyed by hex.
    pub tile_reservations: BTreeMap<String, Vec<String>>,
    /// Ruby `tile.icons` names per hex (the preprinted DSL's `icon=`s; Opal's
    /// `remove_icons` applied, see `g1846_setup`).
    pub icons: BTreeMap<String, Vec<String>>,
    /// Abilities an entity lost (`remove_ability`): (entity id, the index in
    /// its abilities' data). A closed company's abilities are all gone
    /// (`close!`) without being listed here.
    pub removed_abilities: Vec<(String, usize)>,
    /// Trains Ruby marks `buyable = false` (the minors' free 2-trains).
    pub unbuyable_trains: Vec<String>,
    /// Ruby `Player#passed?` (Passer), by player id.
    pub passed_players: Vec<u32>,
    /// Ruby `@operating_rounds` (the set's OR count).
    pub operating_rounds: u8,
    /// Ruby `@round_counter`.
    pub round_counter: u32,
    /// Ruby `@draft_finished` (read by the 2p variant only; kept as Ruby).
    pub draft_finished: bool,
    /// Ruby `@game_end_trigger`: (reason, timing).
    pub game_end_trigger: Option<(String, String)>,
    pub game_end_reason: Option<String>,
    /// Ruby `@final_turn`.
    pub final_turn: Option<u32>,
    /// Set when an action took the game where Ruby cannot follow and the
    /// engine went on by the printed rules (the port log lists each case):
    /// what happened, at which move.
    #[serde(default)]
    pub ruby_dead_end: Option<String>,
    /// How many times the engine has gone on by the printed rules where Ruby
    /// stops (each case counted, the first kept in `ruby_dead_end`): the
    /// generator holds back a sale after which this count grows.
    #[serde(default)]
    pub ruby_dead_ends: u32,
    /// The abilities' run-time state (`abil.rs`), by "owner#index".
    #[serde(default)]
    pub abil: BTreeMap<String, abil::AbilRt>,
    /// A bankrupt player's private companies (Caleb's decision, 2026-12-01, on the designer's ruling, rulespal
    /// 2017-01-13): the bank's, inert until phase III removes them -- they pay nothing and nobody uses or buys them,
    /// while their hex blocks (MC, O&I), C&WI's reservation and the assignments stay. Ruby closes them at once.
    #[serde(default)]
    pub inert_companies: Vec<String>,
    /// `Corporation#companies` (purchase order).
    #[serde(default)]
    pub corp_companies: BTreeMap<String, Vec<String>>,
    /// `hex.assignments` / `corporation.assignments` (company ids, insertion
    /// order).
    #[serde(default)]
    pub hex_assign: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub corp_assign: BTreeMap<String, Vec<String>>,
    /// The tiles' borders with a cost still standing (`tile.borders`, moved
    /// to each laid tile; a border paid for is deleted on both sides):
    /// (edge, type, cost) per hex.
    #[serde(default)]
    pub borders: BTreeMap<String, Vec<(u8, String, i32)>>,
    /// Instances created of each unlimited tile beyond the first
    /// (`add_extra_tile`).
    #[serde(default)]
    pub tile_extra: BTreeMap<String, u32>,
    /// The trains Ruby marks `obsolete`.
    #[serde(default)]
    pub obsolete_trains: Vec<String>,
    /// G1846 `@last_action` (what the forfeit rule reads).
    #[serde(default)]
    pub last_action: Option<operating::LastAction>,
    /// G1846's Little Miami ivars.
    #[serde(default)]
    pub lm: operating::LmSt,
    /// The raw fields of the action being processed (`operating::Pending`).
    #[serde(default)]
    pub pending: Option<operating::Pending>,
    /// Ruby's Graph caches (`graph.rs`): `can_token?`'s `@tokens`,
    /// `route_info`'s `@routes`, the last full compute per corporation.
    #[serde(skip)]
    pub rb_tokens: graph::Memo46,
    #[serde(skip)]
    pub rb_routes: graph::Memo46,
    #[serde(skip)]
    pub rb_graphs: graph::GraphMemo,
    /// `@corporations_are_closing` (close_corporations_in_close_cell!'s
    /// re-entry guard).
    #[serde(default)]
    pub closing: bool,
    /// The live round.
    pub round: RoundSt,
}

impl BaseGame {
    /// The family table of this (1846-family) game.
    pub(crate) fn fam46(&self) -> &'static family::Family {
        family::family_of(&self.title).expect("1846-family title")
    }
    pub(crate) fn g46(&self) -> &G1846State {
        self.g1846.as_deref().expect("1846-family game")
    }
    pub(crate) fn g46m(&mut self) -> &mut G1846State {
        self.g1846.as_deref_mut().expect("1846-family game")
    }
    /// Record a Ruby dead end where the engine goes on by the printed rules:
    /// the first one's words are kept (`ruby_dead_end`), each one counted.
    pub(crate) fn g1846_record_ruby_dead_end(&mut self, what: String) {
        let g = self.g46m();
        g.ruby_dead_ends += 1;
        g.ruby_dead_end.get_or_insert(what);
    }
    pub(crate) fn r46(&self) -> &RoundSt {
        &self.g46().round
    }
    pub(crate) fn r46m(&mut self) -> &mut RoundSt {
        &mut self.g46m().round
    }

    /// Whether optional rule `sym` is on (Ruby `@optional_rules.include?`).
    pub(crate) fn g1846_rule(&self, sym: &str) -> bool {
        self.optional_rules.iter().any(|r| r == sym)
    }
    /// The site's optional rule `issue_until_dividends` ("Issue or redeem until dividends (18xx.games)"): Ruby's
    /// timing, issue / redeem at any point of the turn before Dividend. Off (the default), the printed rule 6.2:
    /// only as step A, before the corporation's own lay, station, track-step pass or run.
    pub const ISSUE_UNTIL_DIVIDENDS: &'static str = "issue_until_dividends";

    /// Whether the operating corporation may still issue or redeem now (rules 6.2, or the optional rule): the
    /// generator's test. IssueShares' own step state is Ruby's either way (its buying power, its `actions`).
    pub(crate) fn g1846_issue_window_open(&self) -> bool {
        self.g1846_rule(Self::ISSUE_UNTIL_DIVIDENDS) || !self.or46().issue_closed
    }

    /// G1846#first_edition?
    pub(crate) fn g1846_first_edition(&self) -> bool {
        self.g1846_rule("first_ed")
    }

    /// Resolve an action's entity string: a player id, else a corporation or
    /// a minor (the minors MS and BIG4 share their syms with the companies
    /// MS and BIG4, which never act themselves), else a company.
    pub(crate) fn g1846_entity(&self, id: &str) -> Ent {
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

    pub(crate) fn g1846_player_passed(&self, pid: u32) -> bool {
        self.g46().passed_players.contains(&pid)
    }
    pub(crate) fn g1846_unpass_player(&mut self, pid: u32) {
        self.g46m().passed_players.retain(|&p| p != pid);
    }

    pub(crate) fn g1846_player_mut(&mut self, pid: u32) -> &mut crate::entities::Player {
        self.players.iter_mut().find(|p| p.id == pid).expect("1846: unknown player")
    }
    pub(crate) fn g1846_player_cash(&self, pid: u32) -> i32 {
        self.players.iter().find(|p| p.id == pid).map_or(0, |p| p.cash)
    }

    pub(crate) fn g1846_co_idx(&self, sym: &str) -> Option<usize> {
        self.company_idx.get(sym).copied()
    }
    pub(crate) fn g1846_ci(&self, sym: &str) -> usize {
        *self.corp_idx.get(sym).unwrap_or_else(|| panic!("1846: unknown corporation {sym}"))
    }

    /// Ruby `Company#name`.
    pub(crate) fn g1846_company_name(&self, sym: &str) -> String {
        self.g1846_co_idx(sym).map_or_else(|| sym.to_string(), |i| self.companies[i].name.clone())
    }

    /// Ruby `Company#min_bid` (`value - discount`).
    pub(crate) fn g1846_min_bid(&self, sym: &str) -> i32 {
        self.g1846_co_idx(sym).map_or(0, |i| self.companies[i].value - self.companies[i].discount)
    }

    /// Ruby `Company#min_auction_price` (`-discount` as constructed: the
    /// minors' $80 and $60, 0 for the others and the Pass cards).
    pub(crate) fn g1846_min_auction_price(&self, sym: &str) -> i32 {
        let f = self.fam46();
        (f.companies)().iter().chain((f.pass_cards)().iter()).find(|c| c.sym == sym).map_or(0, |c| -c.discount)
    }

    /// Ruby `company.treasury` (`opts[:treasury] || @value`).
    pub(crate) fn g1846_company_treasury(&self, sym: &str) -> i32 {
        self.g1846_co_idx(sym).map_or(0, |i| self.companies[i].value)
    }

    /// Ruby `company.close!`: closed, its abilities gone, out of its owner's
    /// list, no owner.
    /// A bankrupt player's private (rules: the designer's ruling): the bank's, inert until phase III removes it.
    pub(crate) fn g1846_inert_company(&self, sym: &str) -> bool {
        self.g46().inert_companies.iter().any(|c| c == sym)
            && self.g1846_co_idx(sym).is_some_and(|i| !self.companies[i].closed)
    }

    /// The bankruptcy's companies (the designer's ruling, rulespal 2017-01-13: "become property of the bank and
    /// stay inert until removed"; Ruby closes them): each private the player owns goes to the bank with its
    /// abilities kept -- the hex blocks and C&WI's reservation keep working until phase III's `close_companies`
    /// removes it; nothing pays it and no ability of its can be used (none has an owner that may use it), and no
    /// corporation may buy it (6.91: privates are bought from players).
    pub(crate) fn g1846_company_to_bank_inert(&mut self, sym: &str) {
        let Some(i) = self.g1846_co_idx(sym) else { return };
        if self.companies[i].closed {
            return;
        }
        if let Some(pid) = self.companies[i].owner.player_id() {
            if let Some(v) = self.g46m().player_companies.get_mut(&pid) {
                v.retain(|c| c != sym);
            }
        }
        self.companies[i].owner = EntityId::bank();
        if !self.g46().inert_companies.iter().any(|c| c == sym) {
            self.g46m().inert_companies.push(sym.to_string());
        }
    }

    pub(crate) fn g1846_close_company(&mut self, sym: &str) {
        if let Some(i) = self.g1846_co_idx(sym) {
            // `all_abilities.dup.each { remove_ability }`: the reservations'
            // teardown frees their slots (C&WI's in Chicago)
            if !self.companies[i].closed {
                for a in self.g1846_own_abilities(sym, true) {
                    self.g1846_remove_ability(&a);
                }
            }
            if let Some(pid) = self.companies[i].owner.player_id() {
                if let Some(v) = self.g46m().player_companies.get_mut(&pid) {
                    v.retain(|c| c != sym);
                }
            }
            if let Some(c) = self.companies[i].owner.corp_sym().map(str::to_string) {
                if let Some(v) = self.g46m().corp_companies.get_mut(&c) {
                    v.retain(|x| x != sym);
                }
            }
            self.companies[i].closed = true;
            self.companies[i].owner = EntityId::none();
        }
    }

    /// The map.rb colour of a hex (HEXES' group: white, gray, red, yellow,
    /// blue).
    pub(crate) fn g1846_hex_map_color(&self, coord: &str) -> &'static str {
        self.fam46().hex_dsl_all.iter().find(|(c, _, _)| *c == coord).map_or("white", |(_, _, color)| *color)
    }

    /// The preprinted revenue of the `n`-th `kind` part (`city`, `town`,
    /// `offboard`) of a hex's map.rb DSL in the tile colour `color` (Ruby
    /// `revenue[color]`; a flat revenue is every colour's). None if the hex
    /// has no such part.
    pub(crate) fn g1846_dsl_revenue(&self, coord: &str, kind: &str, n: usize, color: &str) -> Option<i32> {
        let (_, dsl, _) = self.fam46().hex_dsl_all.iter().find(|(c, _, _)| *c == coord)?;
        dsl_revenue(dsl, kind, n, color)
    }
}

/// The revenue of the `n`-th `kind=` part of a tile DSL in the tile colour
/// `color` (Ruby `RevenueCenter#parse_revenue`: "30", or
/// "yellow_30|brown_50" per colour; None for a colour a phased revenue
/// doesn't name).
pub fn dsl_revenue(dsl: &str, kind: &str, n: usize, color: &str) -> Option<i32> {
    let prefix = format!("{kind}=");
    let part = dsl.split(';').map(str::trim).filter(|p| p.starts_with(&prefix)).nth(n)?;
    let rev = part[prefix.len()..].split(',').find_map(|kv| kv.strip_prefix("revenue:"))?;
    if !rev.contains('|') {
        return rev.parse().ok();
    }
    rev.split('|').find_map(|tier| {
        let (c, v) = tier.split_once('_')?;
        if c == color {
            v.parse().ok()
        } else {
            None
        }
    })
}

/// The icon names of a preprinted hex's DSL, in order (Ruby `Part::Icon`:
/// `name || image.split('/')[-1]`).
pub fn dsl_icons(dsl: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in dsl.split(';').map(str::trim) {
        let Some(attrs) = part.strip_prefix("icon=") else { continue };
        let mut image = "";
        let mut name = None;
        for kv in attrs.split(',') {
            let (k, v) = kv.split_once(':').unwrap_or((kv, ""));
            match k.trim() {
                "image" => image = v.trim(),
                "name" => name = Some(v.trim().to_string()),
                _ => {}
            }
        }
        out.push(name.unwrap_or_else(|| image.rsplit('/').next().unwrap_or(image).to_string()));
    }
    out
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

impl BaseGame {
    /// Ruby `Game::Base#initialize` as G1846 customizes it: `init_companies`
    /// (the Pass cards; `first_ed` without Boomtown and Little Miami),
    /// `init_minors`, `init_corporations` (their certificates in the
    /// treasury), the bank by player count, `init_train_handler`
    /// (`num_trains`), `init_hexes` (the corporations' home reservations,
    /// then the reservation abilities), then `init_round` (the draft round:
    /// DraftDistribution#setup shuffles the deck — Ruby's RNG, BEFORE
    /// `Game#setup`, so the companies removed next are shuffled too), then
    /// `G1846#setup` (the orange and blue groups' removals, the GREEN
    /// group's, the cert limit, the minors' free 2-trains and home tokens).
    /// Called once by the constructor for 1846-family titles.
    pub(crate) fn g1846_setup(&mut self, seed: u64) {
        let fam = self.fam46();
        let n = self.players.len() as u8;
        let first_ed = self.g1846_first_edition();

        // init_companies: COMPANIES (first_ed: Boomtown and Little Miami
        // closed and left out), then one Pass card per player.
        let mut ruby_companies: Vec<String> = (fam.companies)()
            .iter()
            .map(|c| c.sym.to_string())
            .filter(|s| !(first_ed && fam.second_ed_companies.contains(&s.as_str())))
            .collect();
        ruby_companies.extend((fam.pass_cards)().iter().take(n as usize).map(|c| c.sym.to_string()));
        self.companies.retain(|c| ruby_companies.contains(&c.sym));
        self.company_idx =
            std::sync::Arc::new(self.companies.iter().enumerate().map(|(i, c)| (c.sym.clone(), i)).collect());

        // init_corporations: each corporation's certificates (20% president
        // + 8 × 10%, owned by the corporation: CAPITALIZATION :incremental,
        // the treasury is the corporation itself), in @corporations order.
        // The shared certificates are not used for a 1846 game; the minors
        // (Ruby `Minor`) have none.
        let minors: Vec<String> = fam.minors.iter().map(|s| s.to_string()).collect();
        let mut shares = SharePool::default();
        let mut corps = BTreeMap::new();
        let mut corporations = Vec::new();
        for cd in self.title_def().corporations() {
            if minors.iter().any(|m| m == cd.sym) {
                continue;
            }
            shares.add_corporation(cd.sym, cd.shares);
            corps.insert(cd.sym.to_string(), CorpSt::default());
            corporations.push(cd.sym.to_string());
        }
        for c in &mut self.corporations {
            c.shares.clear();
        }

        // init_bank / init_starting_cash: BANK_CASH[players] pays each
        // player STARTING_CASH.
        let paid: i32 = self.players.iter().map(|p| p.cash).sum();
        self.bank.cash = (fam.bank_cash)(n) - paid;

        // init_train_handler: G1846#num_trains by player count; ids
        // "<name>-<index>".
        let mut depot = Vec::new();
        for td in (fam.trains)() {
            for i in 0..(fam.num_trains)(td.name, n) {
                let mut t = crate::entities::Train::new(td.name.to_string(), td.distance, td.price);
                t.id = format!("{}-{}", td.name, i);
                depot.push(t);
            }
        }
        self.depot.trains = depot;

        // A blue hex (D16, Lake Erie) has no DSL: the shared build made it a
        // white blank. Ruby's IMPASSABLE_HEX_COLORS (blue, gray, red) are
        // never laid on; `TileColor` has no blue, so it takes red, as the
        // shared build does for the other titles' blue hexes.
        for h in &mut self.hexes {
            if fam.hex_dsl_all.iter().any(|(c, dsl, color)| *c == h.id && *color == "blue" && dsl.is_empty()) {
                h.tile.color = crate::tiles::TileColor::Red;
            }
        }

        // The preprinted borders with a cost (`border=edge:,type:,cost:`;
        // Tile#borders, which Hex#lay moves to each new tile).
        let mut borders: BTreeMap<String, Vec<(u8, String, i32)>> = BTreeMap::new();
        for (coord, dsl, _) in fam.hex_dsl_all {
            for part in dsl.split(';').map(str::trim) {
                let Some(attrs) = part.strip_prefix("border=") else { continue };
                let (mut edge, mut kind, mut cost) = (0u8, String::new(), 0i32);
                for kv in attrs.split(',') {
                    let (k, v) = kv.split_once(':').unwrap_or((kv, ""));
                    match k.trim() {
                        "edge" => edge = v.trim().parse().unwrap_or(0),
                        "type" => kind = v.trim().to_string(),
                        "cost" => cost = v.trim().parse().unwrap_or(0),
                        _ => {}
                    }
                }
                borders.entry(coord.to_string()).or_default().push((edge, kind, cost));
            }
        }
        // The preprinted icons (Part::Icon names), per hex.
        let mut icons = BTreeMap::new();
        for (coord, dsl, _) in fam.hex_dsl_all {
            let v = dsl_icons(dsl);
            if !v.is_empty() {
                icons.insert(coord.to_string(), v);
            }
        }

        let players: Vec<String> = self.players.iter().map(|p| p.id.to_string()).collect();
        // Round::Draft (reverse_order: true): the players, last seat first.
        let mut draft_entities = players.clone();
        draft_entities.reverse();
        let state = G1846State {
            seed,
            rng: RubyRand::new(seed),
            companies: ruby_companies,
            corporations,
            minors,
            removals: Vec::new(),
            removal_log: Vec::new(),
            player_companies: BTreeMap::new(),
            shares,
            market: Market::new(fam.market),
            corps,
            city_reservations: BTreeMap::new(),
            tile_reservations: BTreeMap::new(),
            icons,
            removed_abilities: Vec::new(),
            unbuyable_trains: Vec::new(),
            passed_players: Vec::new(),
            operating_rounds: self.phase.operating_rounds,
            round_counter: 0,
            draft_finished: false,
            game_end_trigger: None,
            game_end_reason: None,
            final_turn: None,
            ruby_dead_end: None,
            ruby_dead_ends: 0,
            abil: BTreeMap::new(),
            inert_companies: Vec::new(),
            corp_companies: BTreeMap::new(),
            hex_assign: BTreeMap::new(),
            corp_assign: BTreeMap::new(),
            borders,
            tile_extra: BTreeMap::new(),
            obsolete_trains: Vec::new(),
            last_action: None,
            lm: operating::LmSt::default(),
            pending: None,
            rb_tokens: graph::Memo46::default(),
            rb_routes: graph::Memo46::default(),
            rb_graphs: graph::GraphMemo::default(),
            closing: false,
            round: RoundSt::new(RoundKind::Draft, 1, draft_entities),
        };
        self.g1846 = Some(Box::new(state));
        self.turn = 1;

        // init_hexes: the corporations' home reservations (Ruby
        // `reservation_corporations`, every corporation of CORPORATIONS),
        // then the corporations' and the companies' reservation abilities.
        self.g1846_init_reservations();

        // init_round: the draft round; DraftDistribution#setup shuffles
        // the deck (`@game.companies.sort_by { @game.rand }`).
        self.g1846_draft_setup();

        // G1846#setup.
        self.g1846_game_setup();
    }

    /// G1846#setup (after `init_round`).
    fn g1846_game_setup(&mut self) {
        let fam = self.fam46();
        let n = self.players.len();
        let first_ed = self.g1846_first_edition();
        self.turn = 1;
        if first_ed {
            // remove_icons(BOOMTOWN_HEXES, ABILITY_ICONS['BT']) and Little
            // Miami's (Opal's string keys; see `g1846_remove_icons`).
            self.g1846_remove_icons(fam.boomtown_hexes, fam.ability_icon("BT"));
            self.g1846_remove_icons(fam.little_miami_hexes, fam.ability_icon("LM"));
        }
        // orange_group / blue_group: `ORANGE_GROUP.take(3)` under first_ed.
        let take = |g: &'static [&'static str]| -> Vec<&'static str> {
            if first_ed {
                g.iter().take(3).copied().collect()
            } else {
                g.to_vec()
            }
        };
        for (group, ability_kind) in [(take(fam.orange_group), "tile_lay"), (take(fam.blue_group), "assign_hexes")] {
            // num_removals: `5 - players` (+1 for the orange and blue
            // groups unless first_ed).
            let k = 5 - n + if first_ed { 0 } else { 1 };
            let removed = self.g1846_remove_from_group(&group, k);
            for name in removed {
                let Some(sym) = self.g46().companies.iter().find(|s| self.g1846_company_name(s) == name).cloned()
                else {
                    continue;
                };
                // The block: the ability's icons go (Opal), the company
                // closes and leaves the deck; `entities.reject!` takes it out
                // of @companies, `@removals << entity`.
                let hexes: Vec<&'static str> = fam
                    .company_abilities_of(&sym)
                    .iter()
                    .find(|a| a.kind == ability_kind)
                    .map(|a| a.hexes.to_vec())
                    .unwrap_or_default();
                if !hexes.is_empty() {
                    self.g1846_remove_icons(&hexes, fam.ability_icon(&sym));
                }
                self.g1846_close_company(&sym);
                self.r46m().draft.companies.retain(|c| c != &sym);
            }
            // (entities.reject! keeps @companies' order; @removals in
            // @companies order)
            self.g1846_reject_removed_companies();
        }
        // corporation_removal_groups: [GREEN_GROUP] (2p: NORTH, SOUTH).
        let removed = self.g1846_remove_from_group(fam.green_group, 5 - n);
        let mut order: Vec<String> = self.g46().corporations.clone();
        order.retain(|c| removed.iter().any(|r| r == c));
        for corp in order {
            // place_home_token(corporation): a permanent blocking token.
            self.g1846_place_home_token(&corp);
            // (the tile_lay ability's icons: IC's, never in GREEN)
            // abilities(corporation, :reservation) { remove_ability }: the
            // reservation's teardown frees its city slot.
            let abil = fam.corporation_abilities_of(&corp);
            for (i, a) in abil.iter().enumerate() {
                if a.kind == "reservation" {
                    self.g1846_teardown_reservation(&corp, a);
                    self.g46m().removed_abilities.push((corp.clone(), i));
                }
            }
            // place_second_token: 2p only.
            self.g46m().corporations.retain(|c| c != &corp);
            self.g46m().removals.push(corp.clone());
        }
        // @cert_limit = init_cert_limit (the corporations in play).
        let corps_in_play = self.g46().corporations.len();
        self.cert_limit = fam.cert_limit(n as u8, corps_in_play);
        // setup_company_price_up_to_face: min 1, max face (read by
        // buy_company's price range later).
        // The minors: a free 2-train each (not buyable) and the home token.
        let minors = self.g46().minors.clone();
        for m in minors {
            if let Some(pos) = self.depot.trains.iter().position(|_| true) {
                let mut t = self.depot.trains.remove(pos);
                t.owner = EntityId::corporation(&m);
                self.g46m().unbuyable_trains.push(t.id.clone());
                let ci = self.g1846_ci(&m);
                self.corporations[ci].trains.push(t);
            }
            let home = self.title_def().corporations().iter().find(|c| c.sym == m).map(|c| c.home_hex).unwrap_or("");
            if let Some(&hi) = self.hex_idx.get(home) {
                let _ = self.g1846_put_token(&m, 0, hi, 0);
            }
        }
    }

    /// G1846#remove_from_group!: the group (minus the `second_ed_co` names)
    /// `sort_by { rand }` (a draw per name, even when nothing is removed),
    /// the first `k` of it. Returns the names drawn for removal.
    fn g1846_remove_from_group(&mut self, group: &[&'static str], k: usize) -> Vec<String> {
        let fam = self.fam46();
        let mut removals_group: Vec<&str> = group.to_vec();
        if self.g1846_rule("second_ed_co") {
            removals_group.retain(|g| !fam.second_ed_co_kept.contains(g));
        }
        let st = self.g46m();
        let mut keyed: Vec<(u64, usize, &str)> =
            removals_group.iter().enumerate().map(|(i, g)| (st.rng.next(), i, *g)).collect();
        keyed.sort_by_key(|(r, i, _)| (*r, *i));
        let removals: Vec<String> = keyed.into_iter().take(k).map(|(_, _, g)| g.to_string()).collect();
        if !removals.is_empty() {
            st.removal_log.push(removals.clone());
        }
        removals
    }

    /// `entities.reject!` over @companies for the closed removals, with
    /// `@removals << entity` in @companies order.
    fn g1846_reject_removed_companies(&mut self) {
        let comps = self.g46().companies.clone();
        let mut keep = Vec::new();
        for c in comps {
            let closed = self.g1846_co_idx(&c).map_or(false, |i| self.companies[i].closed);
            if closed {
                self.g46m().removals.push(c);
            } else {
                keep.push(c);
            }
        }
        self.g46m().companies = keep;
    }

    /// G1846#remove_icons(hex_list, icon_name): every icon of that name
    /// leaves the hexes. The engine follows Opal here (the browser's
    /// engine, which made the records): MRI's `ABILITY_ICONS[company.id]`
    /// looks up a String in a Hash with Symbol keys and gets nil, and its
    /// `ability.type == 'tile_lay'` compares a Symbol with a String, so the
    /// server's Ruby removes no icon at setup; in Opal a Symbol is a String,
    /// so the icons go. No rule reads these icons (the E/W bonus sums the
    /// numeric ones, the Steamboat counts `port` only while it is in play),
    /// so the two engines' games are the same (the port log lists this).
    pub(crate) fn g1846_remove_icons(&mut self, hexes: &[&str], icon: Option<&str>) {
        let Some(icon) = icon else { return };
        for h in hexes {
            if let Some(v) = self.g46m().icons.get_mut(*h) {
                v.retain(|i| i != icon);
            }
        }
        self.g46m().icons.retain(|_, v| !v.is_empty());
    }
}

// ---------------------------------------------------------------------------
// The step machine (Ruby Round::Base)
// ---------------------------------------------------------------------------

impl BaseGame {
    /// Ruby `Game::Base#process_single_action` for a 1846-family game,
    /// atomically: a rejected action leaves the game exactly as it was.
    pub(crate) fn g1846_process_action(&mut self, action: &Action) -> Result<(), GameError> {
        if self.finished {
            return err("Game is already finished");
        }
        let backup = self.clone_for_search_without_log();
        let r = self.g1846_process_inner(action);
        self.g46m().pending = None;
        match r {
            Ok(()) => {
                self.move_number += 1;
                self.g1846_sync_round_view();
                Ok(())
            }
            Err(e) => {
                let log = std::mem::take(&mut self.action_log);
                *self = backup;
                self.action_log = log;
                self.g46m().pending = None;
                Err(e)
            }
        }
    }

    fn g1846_process_inner(&mut self, action: &Action) -> Result<(), GameError> {
        // preprocess_action (the forfeit, Little Miami's first check)
        self.g1846_preprocess_action(action)?;
        self.g1846_round_process(action)?;
        // action_processed (IC's subsidy, the forfeit, Little Miami, the
        // close cell, @last_action)
        self.g1846_action_processed_full(action)?;
        // Ruby's dead ends on a closed last operator and on a stale memoized
        // step (the printed rules)
        self.g1846_or_closed_last_entity();
        self.g1846_or_settle_stale_memo();
        // process_single_action: game_end_check (an immediate end), then the
        // round loop.
        let trigger = self.g1846_game_end_check();
        if let Some((reason, timing)) = &trigger {
            if timing == "immediate" {
                self.g1846_end_game(reason);
            }
        }
        self.g1846_transition_loop(trigger.clone())?;
        // a new operating round's turn can start on a stale memo too; the
        // loop goes on as Ruby's would have (the same end check's locals)
        while self.g1846_or_settle_stale_memo() {
            self.g1846_transition_loop(trigger.clone())?;
        }
        // Ruby's dead end after an emergency sale (recorded; the variant rule
        // lifted in g1846_buyable_train_variants)
        self.g1846_or_flag_ebuy_stuck();
        Ok(())
    }

    /// [`Self::g1846_or_stale_memo`] until the round's turn is not on a stale
    /// memo (each turn it ends can start the next one on one). Returns
    /// whether it acted.
    fn g1846_or_settle_stale_memo(&mut self) -> bool {
        let mut acted = false;
        for _ in 0..64 {
            if !self.g1846_or_stale_memo() {
                break;
            }
            acted = true;
        }
        acted
    }

    /// Ruby `Round::Base#process_action`: the first active step that can
    /// process the action or blocks (a blocking step that can't refuses it),
    /// `acted`, the step's `process_*`, `@at_start = false`, `skip_steps`,
    /// the cache cleared, the round's `after_process`.
    pub(crate) fn g1846_round_process(&mut self, action: &Action) -> Result<(), GameError> {
        self.g1846_clear_cache();
        if self.finished {
            return err(format!("Cannot process action {}: the game is over", action.action_type()));
        }
        let ent = self.g1846_entity(action.entity_id());
        let atype = action.action_type();
        let n = self.r46().steps.len();
        let mut chosen = None;
        for i in 0..n {
            if !self.g1846_step_active(i) {
                continue;
            }
            let process = self.g1846_step_actions(i, &ent).contains(&atype);
            let blocking = self.g1846_step_blocking(i);
            if blocking && !process {
                return err(format!(
                    "Blocking step {} cannot process action {} (entity {})",
                    self.r46().steps[i].ruby_name(),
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
        self.r46m().acted[i] = true;
        // rules 6.2: the operator's own lay, station or track-step pass (TrackAndToken) or its run (Route) begins
        // step B or a later one, so its issue / redemption (step A) is over for the turn (marked before the step
        // runs: a step that ends the turn sets the next operator up afresh)
        if self.r46().kind == RoundKind::Operating
            && matches!(self.r46().steps[i], Step::TrackAndToken | Step::Route)
            && matches!(&ent, Ent::Corp(c) if Some(c) == self.g1846_or_entity().as_ref())
        {
            self.or46m().issue_closed = true;
        }
        self.g1846_step_process(i, &ent, action)?;
        self.r46m().at_start = false;
        self.g1846_skip_steps();
        self.g1846_clear_cache();
        self.g1846_after_process(action)
    }

    /// `game_end_check_all_closed?`: `(@corporations + @companies).reject(&:closed?).empty?`.
    pub(crate) fn g1846_all_closed(&self) -> bool {
        let st = self.g46();
        st.corporations.iter().all(|c| self.corporations[self.g1846_ci(c)].closed)
            && st.companies.iter().all(|c| self.g1846_co_idx(c).map_or(true, |i| self.companies[i].closed))
    }

    /// Game::Base#game_end_check over G1846's `game_end_check_values`
    /// (GAME_END_CHECK without the 2p variant's `final_train`), with
    /// GAME_END_TIMING_PRIORITY.
    pub(crate) fn g1846_game_end_check(&mut self) -> Option<(String, String)> {
        const PRIORITY: [&str; 5] = ["immediate", "current_round", "current_or", "full_or", "one_more_full_or_set"];
        let rank = |t: &str| PRIORITY.iter().position(|x| *x == t).unwrap_or(PRIORITY.len());
        for &(reason, after) in self.fam46().game_end_check {
            let hit = match reason {
                // bankruptcy_limit_reached? (BANKRUPTCY_ENDS_GAME_AFTER
                // :all_but_one)
                "bankrupt" => self.players.iter().filter(|p| !p.bankrupt).count() == 1,
                // @bank.broken? (sticky: Bank#check_cash breaks it)
                "bank" => self.bank_broken,
                "all_closed" => self.g1846_all_closed(),
                // 2p only (game_end_check_values drops it)
                _ => false,
            };
            if !hit {
                continue;
            }
            if let Some((_, cur)) = &self.g46().game_end_trigger {
                if rank(after) >= rank(cur) {
                    continue;
                }
            }
            self.g46m().game_end_trigger = Some((reason.to_string(), after.to_string()));
        }
        let trig = self.g46().game_end_trigger.clone();
        if let Some((_, after)) = &trig {
            if after == "one_more_full_or_set" && self.g46().final_turn.is_none() {
                let t = self.turn + 1;
                self.g46m().final_turn = Some(t);
            }
        }
        trig
    }

    /// Game::Base#end_now?(after) (`round_end`: the operating round).
    fn g1846_end_now(&self, after: Option<&str>) -> bool {
        let Some(after) = after else { return false };
        match after {
            "immediate" | "current_round" => true,
            _ => {
                if self.r46().kind != RoundKind::Operating {
                    return false;
                }
                if after == "current_or" {
                    return true;
                }
                let final_or = self.r46().round_num == self.g46().operating_rounds;
                if final_or && after == "one_more_full_or_set" {
                    return Some(self.turn) == self.g46().final_turn;
                }
                final_or
            }
        }
    }

    // -- the memoized active step --------------------------------------------

    /// Ruby `round.active_step` (no entity): the memo while it holds a step,
    /// else the first active blocking step (memoized).
    pub(crate) fn g1846_active_step(&self) -> Option<usize> {
        if let Some(i) = self.r46().memo.get() {
            return Some(i);
        }
        let v = self.g1846_active_step_fresh();
        self.r46().memo.set(v);
        v
    }

    /// The first active blocking step now (no memo).
    pub(crate) fn g1846_active_step_fresh(&self) -> Option<usize> {
        (0..self.r46().steps.len()).find(|&i| self.g1846_step_active(i) && self.g1846_step_blocking(i))
    }

    /// Ruby `clear_cache!`.
    pub(crate) fn g1846_clear_cache(&self) {
        self.r46().memo.set(None);
    }

    // -- the steps ------------------------------------------------------------

    /// Ruby `step.active?`.
    pub(crate) fn g1846_step_active(&self, i: usize) -> bool {
        let r = self.r46();
        match r.steps[i] {
            // Engine::Step::DiscardTrain: while a corporation is over its
            // train limit
            Step::DiscardTrain => !self.g1846_crowded_corps().is_empty(),
            // G1846::Step::Assign#active?: `blocking_for_steamboat? || super`
            Step::Assign => self.g1846_blocking_for_steamboat() || !r.passed[i],
            _ => !r.passed[i],
        }
    }

    /// Ruby `step.blocks?`.
    pub(crate) fn g1846_step_blocks(&self, i: usize) -> bool {
        match self.r46().steps[i] {
            // G1846::Step::Assign#blocks?: `blocking_for_steamboat?`
            Step::Assign => self.g1846_blocking_for_steamboat(),
            // SpecialTrack#blocks?: `@company`
            Step::SpecialTrack => self.or46().st_company.is_some(),
            Step::Bankrupt | Step::SpecialToken | Step::BuyCompany | Step::IssueShares => false,
            _ => true,
        }
    }

    /// Ruby `step.current_entity` (`active_entities[0]`).
    pub(crate) fn g1846_step_current_entity(&self, i: usize) -> Option<Ent> {
        match self.r46().steps[i] {
            Step::Assign if self.g1846_blocking_for_steamboat() => {
                return Some(Ent::Company(stock::STEAMBOAT.to_string()));
            }
            Step::SpecialTrack => {
                if let Some(c) = &self.or46().st_company {
                    return Some(Ent::Company(c.clone()));
                }
            }
            Step::DiscardTrain => return self.g1846_crowded_corps().first().map(|c| Ent::Corp(c.clone())),
            _ => {}
        }
        self.g1846_round_entity()
    }

    /// `entities[entity_index]` as an entity.
    pub(crate) fn g1846_round_entity(&self) -> Option<Ent> {
        let r = self.r46();
        let id = r.entities.get(r.entity_index)?;
        Some(match r.kind {
            RoundKind::Operating => Ent::Corp(id.clone()),
            _ => Ent::Player(id.parse().ok()?),
        })
    }

    /// Ruby `step.blocking?` = `blocks? && !current_actions.empty?`
    /// (`current_actions`: none for a closed current entity).
    pub(crate) fn g1846_step_blocking(&self, i: usize) -> bool {
        if !self.g1846_step_blocks(i) {
            return false;
        }
        match self.g1846_step_current_entity(i) {
            Some(Ent::Corp(c)) if self.g1846_closed(&c) => false,
            Some(Ent::Company(c)) if self.g1846_co_idx(&c).map_or(true, |x| self.companies[x].closed) => false,
            Some(e) => !self.g1846_step_actions(i, &e).is_empty(),
            None => false,
        }
    }

    /// Ruby `step.actions(entity)`.
    pub(crate) fn g1846_step_actions(&self, i: usize, ent: &Ent) -> Vec<&'static str> {
        let step = self.r46().steps[i];
        match step {
            Step::DraftDistribution => self.g1846_draft_actions(ent),
            Step::BuySellParShares => self.g1846_bsps_actions(ent),
            Step::Assign => self.g1846_assign_actions(ent),
            Step::DiscardTrain => self.g1846_discard_actions(ent),
            Step::Bankrupt => self.g1846_bankrupt_actions(ent),
            Step::SpecialToken => self.g1846_special_token_actions(ent),
            Step::SpecialTrack => self.g1846_special_track_actions(ent),
            Step::BuyCompany => self.g1846_buy_company_actions(ent, false),
            Step::BuyCompanyBlocks => self.g1846_buy_company_actions(ent, true),
            Step::IssueShares => self.g1846_issue_actions(ent),
            Step::TrackAndToken => self.g1846_tt_actions(ent),
            Step::Route => self.g1846_route_actions(ent),
            Step::Dividend => self.g1846_dividend_actions(ent),
            Step::BuyTrain => self.g1846_buy_train_actions(ent),
        }
    }

    fn g1846_step_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let step = self.r46().steps[i];
        // Step#process_pass (log, pass!) for the steps without their own
        if let Action::Pass { .. } = action {
            match step {
                Step::DraftDistribution | Step::BuySellParShares | Step::Assign | Step::SpecialTrack => {}
                _ => {
                    self.g1846_step_pass(i);
                    return Ok(());
                }
            }
        }
        match step {
            Step::DraftDistribution => self.g1846_draft_process(ent, action),
            Step::BuySellParShares => self.g1846_bsps_process(ent, action),
            Step::Assign => self.g1846_assign_process(ent, action),
            Step::DiscardTrain => self.g1846_discard_process(action),
            Step::Bankrupt => self.g1846_bankrupt_process(ent),
            Step::SpecialToken => self.g1846_special_token_process(ent, action),
            Step::SpecialTrack => self.g1846_special_track_process(ent, action),
            Step::BuyCompany | Step::BuyCompanyBlocks => self.g1846_buy_company_process(ent, action),
            Step::IssueShares => self.g1846_issue_process(i, ent, action),
            Step::TrackAndToken => self.g1846_tt_process(i, ent, action),
            Step::Route => self.g1846_route_process(i, ent, action),
            Step::Dividend => self.g1846_dividend_process(i, ent, action),
            Step::BuyTrain => self.g1846_buy_train_process(i, ent, action),
        }
    }

    /// Ruby `step.pass!` (Passer#pass!, with the steps' overrides).
    pub(crate) fn g1846_step_pass(&mut self, i: usize) {
        match self.r46().steps[i] {
            Step::BuySellParShares => self.g1846_bsps_pass(),
            // G1846 Assign#pass!: `@round.start_operating` (in an operating
            // round; never reached in the stock round)
            Step::Assign => {
                if self.r46().kind == RoundKind::Operating {
                    self.g1846_or_start_operating();
                }
            }
            Step::Dividend => self.g1846_dividend_pass(i),
            Step::BuyTrain => {
                let o = self.or46m();
                o.last_share_sold_price = None;
                o.last_share_issued_price = None;
                self.r46m().passed[i] = true;
            }
            _ => self.r46m().passed[i] = true,
        }
    }

    /// Ruby `step.skip!` (default: `pass!`).
    fn g1846_step_skip(&mut self, i: usize) {
        match self.r46().steps[i] {
            // G1846 Dividend#skip!
            Step::Dividend => {
                let _ = self.g1846_dividend_skip(i);
            }
            // G1846 BuyTrain#skip!: the receivership train buy (no pass)
            Step::BuyTrain => {
                let _ = self.g1846_receivership_train_buy(true);
            }
            _ => self.g1846_step_pass(i),
        }
    }

    /// Ruby `Round::Base#skip_steps` (nothing while the round's entity is
    /// closed).
    pub(crate) fn g1846_skip_steps(&mut self) {
        if self.r46().kind == RoundKind::Operating {
            if let Some(e) = self.g1846_or_entity() {
                if self.g1846_closed(&e) {
                    return;
                }
            }
        }
        for i in 0..self.r46().steps.len() {
            if !self.g1846_step_active(i) || !self.g1846_step_blocks(i) {
                continue;
            }
            if self.g1846_step_blocking(i) {
                break;
            }
            self.g1846_step_skip(i);
        }
    }

    /// Ruby `@round.after_process(action)` (Round::Draft has none;
    /// Round::Stock moves to the next player once no step is active).
    fn g1846_after_process(&mut self, action: &Action) -> Result<(), GameError> {
        match self.r46().kind {
            RoundKind::Stock => {
                if self.g1846_active_step().is_none() {
                    self.g1846_stock_next_entity();
                }
                Ok(())
            }
            RoundKind::Operating => self.g1846_or_after_process(action),
            RoundKind::Draft => Ok(()),
        }
    }

    /// Ruby `@round.setup` (finalize_round_setup: `at_start` first).
    pub(crate) fn g1846_round_setup(&mut self) {
        self.r46m().at_start = true;
        match self.r46().kind {
            // Round::Stock#setup: skip_steps; next_entity! unless active_step
            RoundKind::Stock => {
                self.g1846_skip_steps();
                if self.g1846_active_step().is_none() {
                    self.g1846_stock_next_entity();
                }
            }
            RoundKind::Operating => self.g1846_operating_setup(),
            RoundKind::Draft => self.g1846_skip_steps(),
        }
    }

    /// Whether the live round is finished (Ruby `@round.finished?`).
    pub(crate) fn g1846_round_finished(&self) -> bool {
        if self.finished {
            return true;
        }
        match self.r46().kind {
            // Round::Stock#finished?: every player passed
            RoundKind::Stock => {
                self.r46().entities.iter().all(|p| p.parse::<u32>().map_or(false, |p| self.g1846_player_passed(p)))
            }
            RoundKind::Operating => self.g1846_or_finished(),
            RoundKind::Draft => self.g1846_active_step().is_none(),
        }
    }

    /// The `while @round.finished? && !@finished` loop of
    /// `process_single_action`, with the `game_end_reason, end_timing` the
    /// action's `game_end_check` returned (Ruby keeps those two locals for
    /// the whole loop). A game whose players can do nothing cycles until
    /// `@turn` reaches 100: dnf.
    pub(crate) fn g1846_transition_loop(&mut self, trigger: Option<(String, String)>) -> Result<(), GameError> {
        let (reason, timing) = trigger.unzip();
        for _ in 0..100_000 {
            if self.finished || !self.g1846_round_finished() {
                return Ok(());
            }
            // @round.entities.each(&:unpass!)
            let ents: Vec<String> = self.r46().entities.clone();
            for e in ents {
                if let Ok(p) = e.parse::<u32>() {
                    self.g1846_unpass_player(p);
                }
            }
            if self.g1846_end_now(timing.as_deref()) {
                self.g1846_end_game(reason.as_deref().unwrap_or_default());
                return Ok(());
            }
            if self.turn >= 100 {
                self.g1846_end_game("dnf");
                return Ok(());
            }
            self.g1846_next_round()?;
            self.g1846_round_setup();
        }
        err("1846: round transitions did not settle")
    }

    /// Game::Base `next_round!` (G1846's override is the 2p variant's).
    pub(crate) fn g1846_next_round(&mut self) -> Result<(), GameError> {
        match self.r46().kind {
            RoundKind::Draft => {
                // `when init_round.class`: Ruby builds a throwaway draft
                // round to compare classes; its DraftDistribution#setup
                // shuffles @companies again (RNG advanced, nothing kept).
                let k = self.g46().companies.len();
                for _ in 0..k {
                    self.g46m().rng.next();
                }
                // init_round_finished (nothing), reorder_players, new_stock_round
                self.g1846_reorder_players();
                self.g1846_new_stock_round();
            }
            RoundKind::Stock => {
                let ors = self.phase.operating_rounds;
                self.g46m().operating_rounds = ors;
                self.g1846_reorder_players();
                self.g1846_new_operating_round(1);
            }
            RoundKind::Operating => {
                let n = self.r46().round_num;
                if n < self.g46().operating_rounds {
                    self.g1846_new_operating_round(n + 1);
                } else {
                    self.turn += 1;
                    self.g1846_new_stock_round();
                }
            }
        }
        Ok(())
    }

    /// Base `reorder_players` with NEXT_SR_PLAYER_ORDER :after_last_to_act:
    /// rotate @players to the non-bankrupt player at the round's entity
    /// index.
    pub(crate) fn g1846_reorder_players(&mut self) {
        let idx = self.r46().entity_index;
        let live: Vec<u32> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
        let Some(&pid) = live.get(idx) else { return };
        let Some(at) = self.players.iter().position(|p| p.id == pid) else { return };
        self.players.rotate_left(at);
        self.player_order = self.players.iter().map(|p| p.id).collect();
        self.priority_deal_player = self.players[0].id;
    }

    fn g1846_new_stock_round(&mut self) {
        self.g46m().round_counter += 1;
        let players: Vec<String> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id.to_string()).collect();
        self.g46m().round = RoundSt::new(RoundKind::Stock, 1, players);
    }

    fn g1846_new_operating_round(&mut self, round_num: u8) {
        self.g46m().round_counter += 1;
        // operating_round(round_num) sets @round_num before the round reads
        // operating_order
        let order = self.g1846_operating_order_for(round_num);
        self.g46m().round = RoundSt::new(RoundKind::Operating, round_num, order);
    }

    /// Mirror the live round into the shared `Round` / `round_state` so
    /// generic readers (PyO3 `round()`, `debug_state`, the active entity)
    /// see it.
    pub(crate) fn g1846_sync_round_view(&mut self) {
        let r = self.r46().clone();
        let current = self.g1846_active_step().and_then(|i| self.g1846_step_current_entity(i));
        self.round_state.round_type = r.kind.ruby_name().to_string();
        self.round_state.round_num = r.round_num;
        self.round_state.active_entity_id = match &current {
            Some(Ent::Player(p)) => EntityId::player(*p),
            Some(Ent::Corp(c)) => EntityId::corporation(c),
            Some(Ent::Company(c)) => EntityId(format!("company:{c}")),
            None => EntityId::none(),
        };
        match r.kind {
            RoundKind::Draft | RoundKind::Stock => {
                let ids: Vec<u32> = self.players.iter().map(|p| p.id).collect();
                let cur_pid = match current {
                    Some(Ent::Player(p)) => p,
                    _ => r.entities.get(r.entity_index).and_then(|s| s.parse().ok()).unwrap_or(ids[0]),
                };
                let mut s = crate::rounds::StockState::new(&ids, ids[0]);
                s.current_player_index = s.player_order.iter().position(|&p| p == cur_pid).unwrap_or(0);
                s.turn = self.turn;
                self.round = crate::rounds::Round::Stock(s);
            }
            RoundKind::Operating => {
                let mut s =
                    crate::rounds::OperatingState::new(r.round_num, self.g46().operating_rounds, r.entities.clone());
                s.entity_index = r.entity_index;
                self.round = crate::rounds::Round::Operating(s);
            }
        }
    }

    /// The legal action types for the acting entity (Ruby `actions_for`
    /// over the round's current entity).
    pub(crate) fn g1846_action_types(&self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        let Some(bi) = self.g1846_active_step() else { return Vec::new() };
        let Some(ent) = self.g1846_step_current_entity(bi) else { return Vec::new() };
        let mut out: Vec<String> = Vec::new();
        for i in 0..=bi {
            if self.g1846_step_active(i) {
                for t in self.g1846_step_actions(i, &ent) {
                    if !out.iter().any(|x| x == t) {
                        out.push(t.to_string());
                    }
                }
            }
        }
        out
    }
    /// Ruby `@game.end_game!` bookkeeping.
    pub(crate) fn g1846_end_game(&mut self, reason: &str) {
        self.g46m().game_end_reason = Some(reason.to_string());
        self.finished = true;
    }

    /// The market price of a corporation (its cell's), None before its par.
    pub(crate) fn g1846_price(&self, corp: &str) -> Option<i32> {
        let at = self.g46().corps.get(corp)?.price?;
        self.g46().market.cell(at).map(|c| c.price)
    }

    /// Ruby `Player#value`: cash + every certificate at its market price
    /// (`Share#price`) + the player's companies at face value.
    pub(crate) fn g1846_player_value(&self, pid: u32) -> i32 {
        let me = EntityId::player(pid);
        let mut v = self.g1846_player_cash(pid);
        let st = self.g46();
        for s in st.shares.all.iter().filter(|s| s.owner == me) {
            let Some(price) = self.g1846_price(&s.corp) else { continue };
            let sp = st.shares.share_percent(&s.corp);
            if sp == 0 {
                continue;
            }
            // Share#price: (price_per_share * num_shares(ceil: false)).ceil
            let num = s.percent as f64 / sp as f64;
            v += (price as f64 * num).ceil() as i32;
        }
        for c in st.player_companies.get(&pid).into_iter().flatten() {
            if let Some(i) = self.g1846_co_idx(c) {
                v += self.companies[i].value;
            }
        }
        v
    }

    pub(crate) fn g1846_results(&self) -> std::collections::HashMap<u32, i32> {
        self.players.iter().map(|p| (p.id, self.g1846_player_value(p.id))).collect()
    }
}
