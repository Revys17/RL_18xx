//! 1817 (and, later, its `G1817::Game` subclasses: 1817NA, 1817WO, 18DE,
//! 18USA, ...) — a Ruby-faithful step machine over the shared `BaseGame`
//! state, with its own share pool. docs/RUST_PORT_1817_1871_1846.md is the
//! plan; its "Port log" section is this module's record.
//!
//! Why a separate machine (as `crate::g1822` is for the 1822 family): 1817
//! changes the share model (a corporation's size changes in place, a short
//! is a negative certificate), the round loop (a Merger and Conversion round
//! and an Acquisition round after every operating round), the market (1-D
//! with loan moves, acquisition and liquidation cells) and bankruptcy
//! (corporations liquidate, `:all_but_one`). Every one of those would be an
//! edit to the shared 1830 / 1867 rounds the training reads; here none is.
//! Replay fidelity depends on exactly WHICH step consumes each recorded
//! action, so this module mirrors Ruby's `Round::Base#process_action` /
//! `skip_steps` / `after_process` with per-step `passed` flags and per-step
//! state, and each Ruby step ports as one unit (`actions`, `active?`,
//! `blocks?`, `process_*`, `skip!`, `pass!`).
//!
//! Shared state lives where the other titles keep it (players, corporations'
//! cash / trains / tokens, companies, hexes, depot, phase on `BaseGame`);
//! the 1817-only state (the share pool with signed certificates, the 1-D
//! market, the loans and the interest rate, the live round's step states)
//! lives in [`G1817State`] on `BaseGame::g1817`. Shared code reaches this
//! module through a handful of gates keyed on `BaseGame::g1817.is_some()`
//! (the constructor, `process_action_internal`, `calculate_results`) — the
//! other titles never take them.
//!
//! The family seam: [`family::Family`] holds Ruby's `self.class::`
//! constants per title, [`family::Variant`] names the subclasses that
//! override methods (only base 1817 exists today).
//!
//! Status (the foundation stage): data, setup and seeding as Ruby's, the
//! round sequence and every round's step list, and the initial auction
//! (`SelectionAuction`, seed money and the volatility pyramid). The other
//! steps are declared with their Ruby action lists and refuse to process
//! ("not ported yet") until their stage lands.

pub mod abilities;
pub mod acquisition;
pub mod auction;
pub mod corp;
pub mod crisis;
pub mod family;
pub mod graph;
pub mod legal;
pub mod legal_ma;
pub mod legal_or;
pub mod market;
pub mod merge_ops;
pub mod merger;
pub mod operating;
pub mod py;
pub mod route;
pub mod shares;
pub mod stock;
pub mod tile_rules;
pub mod tokens;
pub mod track;
pub mod trains;
#[cfg(test)]
mod fuzz;
#[cfg(test)]
mod neutrality;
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

pub use auction::AuctionSt;
use market::Market;
pub use merge_ops::MaSt;
pub use operating::OperSt;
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
    /// `Engine::Round::Auction` (`new_auction_round`).
    Auction,
    /// `G1817::Round::Stock`.
    Stock,
    /// `G1817::Round::Operating`.
    Operating,
    /// `G1817::Round::Merger` ("Merger and Conversion Round", MR).
    Merger,
    /// `G1817::Round::Acquisition` (AR).
    Acquisition,
}

impl RoundKind {
    /// Ruby's class name (`@round.class.name.split('::').last`, as
    /// scripts/ruby_dump.rb writes it).
    pub fn ruby_name(self) -> &'static str {
        match self {
            RoundKind::Auction => "Auction",
            RoundKind::Stock => "Stock",
            RoundKind::Operating => "Operating",
            RoundKind::Merger => "Merger",
            RoundKind::Acquisition => "Acquisition",
        }
    }
}

/// The Ruby step classes of 1817's rounds (game.rb `new_auction_round`,
/// `stock_round`, `operating_round`, `next_round!`), in their lists' order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step {
    // -- auction --
    /// G1817::Step::SelectionAuction.
    SelectionAuction,
    // -- stock --
    /// Engine::Step::DiscardTrain (stock, operating, merger, acquisition).
    DiscardTrain,
    /// Engine::Step::HomeToken.
    HomeToken,
    /// G1817::Step::BuySellParShares.
    BuySellParShares,
    // -- operating --
    /// G1817::Step::Bankrupt (operating, acquisition).
    Bankrupt,
    /// G1817::Step::CashCrisis (operating, acquisition).
    CashCrisis,
    /// G1817::Step::Loan.
    Loan,
    /// G1817::Step::SpecialTrack.
    SpecialTrack,
    /// G1817::Step::Assign.
    Assign,
    /// G1817::Step::Track.
    Track,
    /// Engine::Step::Token.
    Token,
    /// Engine::Step::Route.
    Route,
    /// G1817::Step::Dividend.
    Dividend,
    /// G1817::Step::BuyTrain.
    BuyTrain,
    // -- merger and conversion --
    /// G1817::Step::ReduceTokens (merger, acquisition).
    ReduceTokens,
    /// G1817::Step::PostConversion.
    PostConversion,
    /// G1817::Step::PostConversionLoans.
    PostConversionLoans,
    /// G1817::Step::Conversion.
    Conversion,
    // -- acquisition --
    /// G1817::Step::Acquire.
    Acquire,
}

impl Step {
    /// Every step class.
    pub const ALL: [Step; 19] = [
        Step::SelectionAuction,
        Step::DiscardTrain,
        Step::HomeToken,
        Step::BuySellParShares,
        Step::Bankrupt,
        Step::CashCrisis,
        Step::Loan,
        Step::SpecialTrack,
        Step::Assign,
        Step::Track,
        Step::Token,
        Step::Route,
        Step::Dividend,
        Step::BuyTrain,
        Step::ReduceTokens,
        Step::PostConversion,
        Step::PostConversionLoans,
        Step::Conversion,
        Step::Acquire,
    ];

    /// The Ruby class name (`step.class.name.split('::').last`).
    pub fn ruby_name(self) -> &'static str {
        match self {
            Step::SelectionAuction => "SelectionAuction",
            Step::DiscardTrain => "DiscardTrain",
            Step::HomeToken => "HomeToken",
            Step::BuySellParShares => "BuySellParShares",
            Step::Bankrupt => "Bankrupt",
            Step::CashCrisis => "CashCrisis",
            Step::Loan => "Loan",
            Step::SpecialTrack => "SpecialTrack",
            Step::Assign => "Assign",
            Step::Track => "Track",
            Step::Token => "Token",
            Step::Route => "Route",
            Step::Dividend => "Dividend",
            Step::BuyTrain => "BuyTrain",
            Step::ReduceTokens => "ReduceTokens",
            Step::PostConversion => "PostConversion",
            Step::PostConversionLoans => "PostConversionLoans",
            Step::Conversion => "Conversion",
            Step::Acquire => "Acquire",
        }
    }

}

/// The step lists (game.rb).
pub fn round_steps(kind: RoundKind) -> Vec<Step> {
    use Step::*;
    match kind {
        RoundKind::Auction => vec![SelectionAuction],
        RoundKind::Stock => vec![DiscardTrain, HomeToken, BuySellParShares],
        RoundKind::Operating => vec![
            Bankrupt, CashCrisis, Loan, SpecialTrack, Assign, Track, Token, Route, Dividend, DiscardTrain, BuyTrain,
        ],
        RoundKind::Merger => vec![ReduceTokens, DiscardTrain, PostConversion, PostConversionLoans, Conversion],
        RoundKind::Acquisition => vec![ReduceTokens, Bankrupt, CashCrisis, DiscardTrain, Acquire],
    }
}

/// An acting entity (Ruby's `action.entity`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ent {
    Player(u32),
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
    /// Player ids (auction, stock, acquisition) or corporation syms
    /// (operating, merger), as strings; Ruby `@entities`.
    pub entities: Vec<String>,
    pub entity_index: usize,
    pub steps: Vec<Step>,
    pub passed: Vec<bool>,
    pub acted: Vec<bool>,
    /// Ruby `@round.last_to_act` (player id).
    pub last_to_act: Option<u32>,
    /// Ruby `@round.pass_order`.
    pub pass_order: Vec<u32>,
    /// The acquisition round's `@offering` (corporations, Ruby order).
    pub offering: Vec<String>,
    /// SelectionAuction's state.
    pub auction: AuctionSt,
    /// The stock round's steps' state (BuySellParShares, HomeToken).
    pub stock: StockSt,
    /// The operating round's state (its round state and steps' ivars).
    pub oper: OperSt,
    /// The merger and acquisition rounds' state.
    pub ma: MaSt,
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
            offering: Vec::new(),
            auction: AuctionSt::default(),
            stock: StockSt::default(),
            oper: OperSt::default(),
            ma: MaSt::default(),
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
    /// Ruby `ipoed` (started by the stock round's auction).
    pub ipoed: bool,
    /// Ruby `operated?`.
    pub operated: bool,
    /// The market cell (row, column); None before its start (Ruby
    /// `share_price`).
    pub price: Option<(usize, usize)>,
    /// `max_ownership_percent` (100 for a 2-share corporation, 60 once
    /// sized or converted to 5 / 10 shares).
    pub max_ownership_percent: i32,
    /// Its loans (ids from the bank's pool, Ruby `entity.loans`).
    pub loans: Vec<u32>,
    /// Ruby `Corporation#owner` (the president: set by `transfer_shares`;
    /// none before its start).
    pub owner: EntityId,
}

impl Default for CorpSt {
    fn default() -> Self {
        CorpSt {
            ipoed: false,
            operated: false,
            price: None,
            max_ownership_percent: 100,
            loans: Vec::new(),
            owner: EntityId::none(),
        }
    }
}

/// The 1817 family's own state (see the module docs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct G1817State {
    /// Ruby `@seed`.
    pub seed: u64,
    /// Ruby `@rand` (the LCG state after the draws so far).
    pub rng: RubyRand,
    /// Ruby `@companies` (ids, Ruby order: `game_companies` after
    /// `setup_preround`'s volatility removals).
    pub companies: Vec<String>,
    /// Ruby `@pittsburgh_private` (PSM, or volatility's surviving city-tile
    /// private).
    pub pittsburgh_private: Option<String>,
    /// Every certificate and each corporation's `share_holders`.
    pub shares: SharePool,
    /// The 1-D market and its cell occupants.
    pub market: Market,
    pub corps: BTreeMap<String, CorpSt>,
    /// Ruby `@loans`: the bank's loan pool (ids; `take_loan` pops the last,
    /// `payoff_loan` pushes back).
    pub loans: Vec<u32>,
    /// Ruby `@total_loans`.
    pub total_loans: u32,
    /// Ruby `@interest_fixed` (the rate fixed at an OR's start, kept
    /// through its MR and AR; nil in the SR).
    pub interest_fixed: Option<i32>,
    /// Ruby `Player#passed?` (Passer), by player id.
    pub passed_players: Vec<u32>,
    /// Ruby `@operating_rounds` (the set's OR count).
    pub operating_rounds: u8,
    /// Ruby `@final_operating_rounds` (set by the first 8-train).
    pub final_operating_rounds: Option<u8>,
    /// Ruby `@round_counter`.
    pub round_counter: u32,
    /// Ruby `@game_end_trigger`: (reason, timing).
    pub game_end_trigger: Option<(String, String)>,
    /// Ruby `@owner_when_liquidated` (corporation → its president then).
    pub owner_when_liquidated: BTreeMap<String, EntityId>,
    /// Ruby `@stock_prices_start_merger` (corporation → its market cell
    /// before the merger round; None for no price).
    pub stock_prices_start_merger: BTreeMap<String, Option<(usize, usize)>>,
    /// The company abilities used up (company, ability type): Ruby's
    /// `ability.use!` with `remove_when_used_up` (the Train Station's
    /// `additional_token`).
    pub used_abilities: Vec<(String, String)>,
    pub game_end_reason: Option<String>,
    /// Ruby `@final_turn` (`game_end_set_final_turn!`).
    pub final_turn: Option<u32>,
    /// The hexes' assignments (`Hex#assign!`: mine, ranch, bridge).
    pub assignments: BTreeMap<String, Vec<String>>,
    /// The ids of the trains marked obsolete (`Train#obsolete`).
    pub obsolete_trains: Vec<String>,
    /// G1817 `@payouts` (the Inventor's unpaid train types; nil until a
    /// corporation owns it).
    pub inventor_payouts: Option<BTreeMap<String, i32>>,
    /// The companies' abilities' uses (`"<company>:<type>"` → count).
    pub ability_uses: BTreeMap<String, u32>,
    /// Lays of each unlimited tile (each `add_extra_tile` makes one more
    /// copy: the supply's instances are `<name>-0 ..= <name>-<lays>`).
    pub tile_lays: BTreeMap<String, u32>,
    /// The trains of corporations the bank liquidated: Ruby's
    /// `reset_corporation` leaves them with the old corporation object, so
    /// they stay in `@depot.trains` (they rust, and `Depot#available` counts
    /// them: another corporation may buy one; `buyable_trains` does not
    /// offer them). Owner `<sym>@old`.
    #[serde(default)]
    pub ghost_trains: Vec<crate::entities::Train>,
    /// The trains exported at the operating rounds' ends: Ruby's
    /// `Depot#export!` only takes them out of `@upcoming`, so they stay in
    /// `@depot.trains` with the depot as owner until they rust, and that
    /// `rust` is a `remove_train` the Inventor is paid for.
    #[serde(default)]
    pub exported_trains: Vec<crate::entities::Train>,
    /// Ruby's Graph caches: `can_token?` and `route_info` (graph::Memo17).
    #[serde(default)]
    pub rb_tokens: graph::Memo17,
    #[serde(default)]
    pub rb_routes: graph::Memo17,
    /// ... and the connected sets of each corporation's last full compute
    /// (graph::GraphMemo).
    #[serde(skip)]
    pub rb_graphs: graph::GraphMemo,
    /// The live round.
    pub round: RoundSt,
}

impl BaseGame {
    /// The family table of this (1817-family) game.
    pub(crate) fn fam17(&self) -> &'static family::Family {
        family::family_of(&self.title).expect("1817-family title")
    }
    pub(crate) fn g17(&self) -> &G1817State {
        self.g1817.as_deref().expect("1817-family game")
    }
    pub(crate) fn g17m(&mut self) -> &mut G1817State {
        self.g1817.as_deref_mut().expect("1817-family game")
    }
    pub(crate) fn r17(&self) -> &RoundSt {
        &self.g17().round
    }
    pub(crate) fn r17m(&mut self) -> &mut RoundSt {
        &mut self.g17m().round
    }

    /// The site's optional rule `capped_private_bids` ("Private bids capped at face value": the printed rule 4.2);
    /// Ruby has no cap, the default (Caleb's decision, 2026-12-01).
    pub const CAPPED_PRIVATE_BIDS: &'static str = "capped_private_bids";

    /// Whether optional rule `sym` is on (Ruby `@optional_rules.include?`).
    pub(crate) fn g1817_rule(&self, sym: &str) -> bool {
        self.optional_rules.iter().any(|r| r == sym)
    }
    pub(crate) fn g1817_volatility(&self) -> bool {
        self.g1817_rule("volatility")
    }

    /// Resolve an action's entity string: a player id, else a corporation
    /// (corporations first: the company and the corporation both named "ME"
    /// — Mountain Engineers and the Morristown and Erie — and the company has
    /// no action of its own), else a company.
    pub(crate) fn g1817_entity(&self, id: &str) -> Ent {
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

    pub(crate) fn g1817_player_passed(&self, pid: u32) -> bool {
        self.g17().passed_players.contains(&pid)
    }
    pub(crate) fn g1817_pass_player(&mut self, pid: u32) {
        if !self.g1817_player_passed(pid) {
            self.g17m().passed_players.push(pid);
        }
    }
    pub(crate) fn g1817_unpass_player(&mut self, pid: u32) {
        self.g17m().passed_players.retain(|&p| p != pid);
    }

    pub(crate) fn g1817_player_mut(&mut self, pid: u32) -> &mut crate::entities::Player {
        self.players.iter_mut().find(|p| p.id == pid).expect("1817: unknown player")
    }
    pub(crate) fn g1817_player_cash(&self, pid: u32) -> i32 {
        self.players.iter().find(|p| p.id == pid).map_or(0, |p| p.cash)
    }

    /// Ruby `player.spend(amount, @bank)` (BANK_CASH = :unlimited: the bank
    /// is never short).
    pub(crate) fn g1817_player_pays_bank(&mut self, pid: u32, amount: i32) {
        self.g1817_player_mut(pid).cash -= amount;
        self.bank.cash += amount;
    }

    pub(crate) fn g1817_co_idx(&self, sym: &str) -> Option<usize> {
        self.company_idx.get(sym).copied()
    }

    /// Ruby `company.close!` (the company leaves play; its owner keeps no
    /// claim to it).
    pub(crate) fn g1817_close_company(&mut self, sym: &str) {
        if let Some(i) = self.g1817_co_idx(sym) {
            self.companies[i].closed = true;
            self.companies[i].owner = EntityId::none();
        }
    }

    /// Ruby `future_interest_rate` (InterestOnLoans + G1817): 5% per
    /// LOANS_PER_INCREMENT loans taken, between MIN_LOAN and MAX_LOAN.
    pub(crate) fn g1817_future_interest_rate(&self) -> i32 {
        let f = self.fam17();
        let mut taken = self.g17().total_loans as i32 - self.g17().loans.len() as i32;
        let mut interest = 0;
        let mut r = f.min_loan;
        while r <= f.max_loan {
            taken -= f.loans_per_increment;
            if taken <= 0 {
                interest = r;
                break;
            }
            r += f.loan_interest_increments;
        }
        interest.max(f.min_loan).min(f.max_loan)
    }

    /// The map.rb colour of a hex (HEXES' group: red, white, gray, yellow,
    /// blue).
    pub(crate) fn g1817_hex_map_color(&self, coord: &str) -> &'static str {
        self.fam17().hex_dsl_all.iter().find(|(c, _, _)| *c == coord).map_or("white", |(_, _, color)| *color)
    }

    /// The preprinted revenue of the `n`-th `kind` part (`city`, `town`,
    /// `offboard`) of a hex's map.rb DSL in the tile colour `color` (Ruby
    /// `revenue[color]`; a flat revenue is every colour's). None if the hex
    /// has no such part.
    pub(crate) fn g1817_dsl_revenue(&self, coord: &str, kind: &str, n: usize, color: &str) -> Option<i32> {
        let (_, dsl, _) = self.fam17().hex_dsl_all.iter().find(|(c, _, _)| *c == coord)?;
        dsl_revenue(dsl, kind, n, color)
    }

    /// Ruby `interest_rate` (`@interest_fixed || future_interest_rate`).
    pub(crate) fn g1817_interest_rate(&self) -> i32 {
        self.g17().interest_fixed.unwrap_or_else(|| self.g1817_future_interest_rate())
    }
}

/// The revenue of the `n`-th `kind=` part of a tile DSL in the tile colour
/// `color` (Ruby `RevenueCenter#parse_revenue`: "30", or
/// "yellow_30|green_40|..." per colour). The shared tile parser keeps one
/// revenue per city, so the phased cities of 1817's map (Cleveland D9) and
/// its phased town (B13) are read here.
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

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

impl BaseGame {
    /// Ruby `Game::Base#initialize` as G1817 customizes it: `init_companies`
    /// (`game_companies`), `init_loans`, `init_corporations` (their
    /// certificates in `@_shares`), the unlimited bank, `setup_preround`
    /// (volatility's city-tile private, Ruby's RNG), then `init_round`
    /// (the auction round; SelectionAuction#setup draws the volatility
    /// pyramid). Called once by the constructor for 1817-family titles.
    pub(crate) fn g1817_setup(&mut self, seed: u64) {
        let fam = self.fam17();
        let volatility = self.g1817_volatility();

        // init_companies (game_companies): COMPANIES, + VOLATILITY_COMPANIES
        // under the rule. The shared catalogue holds both; Ruby never
        // instantiates the volatility companies without the rule.
        let mut ruby_companies: Vec<String> = (fam.companies)().iter().map(|c| c.sym.to_string()).collect();
        if volatility {
            ruby_companies.extend((fam.volatility_companies)().iter().map(|c| c.sym.to_string()));
        }
        self.companies.retain(|c| ruby_companies.contains(&c.sym));
        self.company_idx =
            std::sync::Arc::new(self.companies.iter().enumerate().map(|(i, c)| (c.sym.clone(), i)).collect());

        // init_loans: (MIN_LOAN..MAX_LOAN).step(LOAN_INTEREST_INCREMENTS)
        // .sum { loans_per_increment } loans of @loan_value, ids 0..n.
        let mut total_loans = 0;
        let mut r = fam.min_loan;
        while r <= fam.max_loan {
            total_loans += fam.loans_per_increment;
            r += fam.loan_interest_increments;
        }
        let loans: Vec<u32> = (0..total_loans as u32).collect();

        // init_corporations: each corporation's certificates (`shares: [100]`:
        // one 100% president's certificate, owned by the corporation, its own
        // ipo_owner), in @corporations order. The shared certificates are
        // not used for a 1817 game (signed percents, sizes in place).
        let mut shares = SharePool::default();
        let mut corps = BTreeMap::new();
        for cd in self.title_def().corporations() {
            shares.add_corporation(cd.sym, cd.shares);
            corps.insert(
                cd.sym.to_string(),
                CorpSt { max_ownership_percent: cd.max_ownership_percent as i32, ..CorpSt::default() },
            );
        }
        for c in &mut self.corporations {
            c.shares.clear();
        }

        // init_bank / init_starting_cash: an unlimited bank starts at 0 and
        // pays the players' cash (it goes negative; Bank#check is off).
        if fam.bank_unlimited {
            let paid: i32 = self.players.iter().map(|p| p.cash).sum();
            self.bank.cash = fam.bank_cash - paid;
        }

        let mut rng = RubyRand::new(seed);
        let mut pittsburgh_private = None;
        if volatility {
            // setup_preround: the four city-tile privates `sort_by! { rand }`;
            // the first stays (@pittsburgh_private), the others close and
            // leave @companies.
            let mut city: Vec<(u64, usize, String)> = ruby_companies
                .iter()
                .filter(|c| fam.volatility_city_tile_companies.contains(&c.as_str()))
                .enumerate()
                .map(|(i, c)| (rng.next(), i, c.clone()))
                .collect();
            city.sort_by_key(|(k, i, _)| (*k, *i));
            let mut it = city.into_iter().map(|(_, _, c)| c);
            pittsburgh_private = it.next();
            for c in it {
                // c.close!; @companies.delete(c)
                ruby_companies.retain(|x| x != &c);
            }
            self.companies.retain(|c| ruby_companies.contains(&c.sym));
            self.company_idx =
                std::sync::Arc::new(self.companies.iter().enumerate().map(|(i, c)| (c.sym.clone(), i)).collect());
        } else if ruby_companies.iter().any(|c| c == fam.pittsburgh_private) {
            pittsburgh_private = Some(fam.pittsburgh_private.to_string());
        }

        // A blue hex (C12, Lake Erie) has no DSL: the shared build made it a
        // white blank. Ruby's IMPASSABLE_HEX_COLORS (blue, gray, red) are
        // never laid on; `TileColor` has no blue, so it takes red, as the
        // shared build does for the other titles' blue hexes.
        for h in &mut self.hexes {
            if fam.hex_dsl_all.iter().any(|(c, dsl, color)| *c == h.id && *color == "blue" && dsl.is_empty()) {
                h.tile.color = crate::tiles::TileColor::Red;
            }
        }

        // init_train_handler: `num: 'unlimited'` builds ONE card (num_trains:
        // the events' `when`, else 1); the depot adds a copy when the last is
        // bought (Depot#remove_train, clone_unlimited). The shared constructor
        // materialized a pool of them.
        for td in (fam.trains)() {
            if td.count == u32::MAX {
                let mut seen = 0;
                self.depot.trains.retain(|t| {
                    if t.name != td.name {
                        return true;
                    }
                    seen += 1;
                    seen <= 1
                });
            }
        }

        let players: Vec<String> = self.players.iter().map(|p| p.id.to_string()).collect();
        let state = G1817State {
            seed,
            rng,
            companies: ruby_companies,
            pittsburgh_private,
            shares,
            market: Market::new(fam.market),
            corps,
            loans,
            total_loans: total_loans as u32,
            interest_fixed: None,
            passed_players: Vec::new(),
            operating_rounds: self.phase.operating_rounds,
            final_operating_rounds: None,
            round_counter: 0,
            game_end_trigger: None,
            owner_when_liquidated: BTreeMap::new(),
            stock_prices_start_merger: BTreeMap::new(),
            used_abilities: Vec::new(),
            game_end_reason: None,
            final_turn: None,
            assignments: BTreeMap::new(),
            obsolete_trains: Vec::new(),
            inventor_payouts: None,
            ability_uses: BTreeMap::new(),
            tile_lays: BTreeMap::new(),
            ghost_trains: Vec::new(),
            exported_trains: Vec::new(),
            rb_tokens: graph::Memo17::default(),
            rb_routes: graph::Memo17::default(),
            rb_graphs: graph::GraphMemo::default(),
            round: RoundSt::new(RoundKind::Auction, 1, players),
        };
        self.g1817 = Some(Box::new(state));
        self.turn = 1;
        self.loans_remaining = total_loans as u32;
        // init_round: the auction round, its steps' setup.
        self.g1817_auction_setup();
        let _ = self.g1817_round_setup();
    }
}

// ---------------------------------------------------------------------------
// The step machine (Ruby Round::Base)
// ---------------------------------------------------------------------------

impl BaseGame {
    /// Ruby `Round::Base#process_action` for a 1817-family game, atomically:
    /// a rejected action leaves the game exactly as it was.
    pub(crate) fn g1817_process_action(&mut self, action: &Action) -> Result<(), GameError> {
        if self.finished {
            return err("Game is already finished");
        }
        let backup = self.clone_for_search_without_log();
        match self.g1817_process_inner(action) {
            Ok(()) => {
                self.move_number += 1;
                self.g1817_sync_round_view();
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

    fn g1817_process_inner(&mut self, action: &Action) -> Result<(), GameError> {
        let ent = self.g1817_entity(action.entity_id());
        let atype = action.action_type();
        let n = self.r17().steps.len();
        let mut chosen = None;
        for i in 0..n {
            if !self.g1817_step_active(i) {
                continue;
            }
            let process = self.g1817_step_actions(i, &ent).contains(&atype);
            let blocking = self.g1817_step_blocking(i);
            if blocking && !process {
                return err(format!(
                    "Blocking step {} cannot process action {} (entity {})",
                    self.r17().steps[i].ruby_name(),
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
        self.r17m().acted[i] = true;
        self.g1817_step_process(i, &ent, action)?;
        if self.r17().kind == RoundKind::Acquisition && self.g1817_acquire_reached() {
            // (Acquire#active_entities' re-checks, which Ruby makes while
            // skip_steps asks who acts — only once skip_steps gets to
            // Acquire: while ReduceTokens, CashCrisis or DiscardTrain still
            // blocks, as in a chain of cash crises, they wait)
            self.g1817_acq_recheck()?;
        }
        self.g1817_skip_steps();
        self.g1817_after_process(action)?;
        // process_single_action: game_end_check (an immediate end), then the
        // round loop.
        let trigger = self.g1817_game_end_check();
        if let Some((reason, timing)) = &trigger {
            if timing == "immediate" {
                self.g1817_end_game(reason);
            }
        }
        self.g1817_transition_loop(trigger)
    }

    /// Game::Base#game_end_check (GAME_END_CHECK: bankrupt :immediate,
    /// final_phase :one_more_full_or_set; GAME_END_TIMING_PRIORITY): the
    /// trigger and `@final_turn`.
    pub(crate) fn g1817_game_end_check(&mut self) -> Option<(String, String)> {
        const PRIORITY: [&str; 5] = ["immediate", "current_round", "current_or", "full_or", "one_more_full_or_set"];
        let rank = |t: &str| PRIORITY.iter().position(|x| *x == t).unwrap_or(PRIORITY.len());
        for &(reason, after) in self.fam17().game_end_check {
            let hit = match reason {
                "bankrupt" => self.players.iter().filter(|p| !p.bankrupt).count() == 1,
                "final_phase" => (self.fam17().phases)().last().map_or(false, |p| p.name == self.phase.name),
                _ => false,
            };
            if !hit {
                continue;
            }
            if let Some((_, cur)) = &self.g17().game_end_trigger {
                if rank(after) >= rank(cur) {
                    continue;
                }
            }
            self.g17m().game_end_trigger = Some((reason.to_string(), after.to_string()));
        }
        let trig = self.g17().game_end_trigger.clone();
        if let Some((_, after)) = &trig {
            if after == "one_more_full_or_set" && self.g17().final_turn.is_none() {
                let t = self.turn + 1;
                self.g17m().final_turn = Some(t);
            }
        }
        trig
    }

    /// Game::Base#end_now?(after) (G1817's round_end: the acquisition round).
    fn g1817_end_now(&self, after: Option<&str>) -> bool {
        let Some(after) = after else { return false };
        match after {
            "immediate" | "current_round" => true,
            _ => {
                if self.r17().kind != RoundKind::Acquisition {
                    return false;
                }
                if after == "current_or" {
                    return true;
                }
                let final_or = self.r17().round_num == self.g17().operating_rounds;
                if final_or && after == "one_more_full_or_set" {
                    return Some(self.turn) == self.g17().final_turn;
                }
                final_or
            }
        }
    }

    /// Ruby `step.active?`.
    pub(crate) fn g1817_step_active(&self, i: usize) -> bool {
        let r = self.r17();
        match r.steps[i] {
            // HomeToken#active?: a home token is pending (whatever `passed`)
            Step::HomeToken => !r.stock.pending_tokens.is_empty(),
            // Engine::Step::DiscardTrain: while a corporation is over its
            // train limit
            Step::DiscardTrain => !self.g1817_crowded_corps().is_empty(),
            // G1817 Bankrupt / CashCrisis#active?: a player with negative
            // cash (from the round's cash crisis player on)
            Step::Bankrupt | Step::CashCrisis => self.g1817_crisis_player().is_some(),
            // ReduceTokens#active?: a token reduction pending
            Step::ReduceTokens => r.ma.removing_tokens.is_some(),
            // PostConversion#active?: a corporation just converted or merged
            Step::PostConversion => r.ma.converted.is_some(),
            Step::PostConversionLoans => r.ma.converted.is_some() && !r.passed[i],
            _ => !r.passed[i],
        }
    }

    /// Ruby `step.blocks?`.
    pub(crate) fn g1817_step_blocks(&self, i: usize) -> bool {
        match self.r17().steps[i] {
            // Loan#blocks?: a payoff, or (interest paid) a loan to take
            Step::Loan => self.g1817_loan_blocks(),
            // SpecialTrack#blocks? (`@company`: no 1817 lay ability holds
            // the step), Assign, Bankrupt: never
            Step::SpecialTrack | Step::Assign | Step::Bankrupt => false,
            _ => true,
        }
    }

    /// Ruby `step.current_entity` (`active_entities[0]`).
    pub(crate) fn g1817_step_current_entity(&self, i: usize) -> Option<Ent> {
        match self.r17().steps[i] {
            Step::SelectionAuction => self.g1817_auction_current_entity(),
            Step::HomeToken => self.r17().stock.pending_tokens.first().map(|p| Ent::Corp(p.corp.clone())),
            Step::BuySellParShares => self.g1817_bsps_current(),
            Step::DiscardTrain => self.g1817_crowded_corps().into_iter().next().map(Ent::Corp),
            Step::Bankrupt | Step::CashCrisis => self.g1817_crisis_player().map(Ent::Player),
            Step::ReduceTokens => self.g1817_reduce_current().map(Ent::Corp),
            Step::PostConversion => self.g1817_pc_current().map(Ent::Player),
            Step::PostConversionLoans => self.g1817_pcl_current().map(Ent::Corp),
            Step::Conversion => self.g1817_conversion_current(),
            Step::Acquire => self.g1817_acq_current(),
            _ => self.g1817_round_entity(),
        }
    }

    /// `entities[entity_index]` as an entity.
    pub(crate) fn g1817_round_entity(&self) -> Option<Ent> {
        let r = self.r17();
        let id = r.entities.get(r.entity_index)?;
        Some(match r.kind {
            RoundKind::Operating | RoundKind::Merger => Ent::Corp(id.clone()),
            _ => Ent::Player(id.parse().ok()?),
        })
    }

    /// Ruby `step.blocking?` = `blocks? && !current_actions.empty?`.
    pub(crate) fn g1817_step_blocking(&self, i: usize) -> bool {
        if !self.g1817_step_blocks(i) {
            return false;
        }
        match self.g1817_step_current_entity(i) {
            Some(e) => !self.g1817_step_actions(i, &e).is_empty(),
            None => false,
        }
    }

    /// Ruby `round.active_step` (the first active blocking step).
    pub(crate) fn g1817_active_step(&self) -> Option<usize> {
        (0..self.r17().steps.len()).find(|&i| self.g1817_step_active(i) && self.g1817_step_blocking(i))
    }

    /// Ruby `step.actions(entity)`.
    pub(crate) fn g1817_step_actions(&self, i: usize, ent: &Ent) -> Vec<&'static str> {
        let step = self.r17().steps[i];
        match step {
            Step::SelectionAuction => self.g1817_auction_actions(ent),
            Step::HomeToken => {
                if self.g1817_step_current_entity(i).as_ref() == Some(ent) {
                    vec!["place_token"]
                } else {
                    Vec::new()
                }
            }
            Step::BuySellParShares => self.g1817_bsps_actions(ent),
            Step::DiscardTrain => self.g1817_discard_actions(ent),
            Step::Bankrupt => self.g1817_bankrupt_actions(ent),
            Step::CashCrisis => self.g1817_crisis_actions(ent),
            Step::Loan => self.g1817_loan_actions(ent),
            Step::SpecialTrack => self.g1817_special_track_actions(ent),
            Step::Assign => self.g1817_assign_actions(ent),
            Step::Track => self.g1817_track_actions(ent),
            Step::Token => self.g1817_token_actions(ent),
            Step::Route => self.g1817_route_actions(ent),
            Step::Dividend => self.g1817_dividend_actions(ent),
            Step::BuyTrain => self.g1817_buy_train_actions(ent),
            Step::ReduceTokens => {
                if self.g1817_reduce_current().map(Ent::Corp).as_ref() == Some(ent) {
                    vec!["remove_token"]
                } else {
                    Vec::new()
                }
            }
            Step::PostConversion => self.g1817_pc_actions(ent),
            Step::PostConversionLoans => self.g1817_pcl_actions(ent),
            Step::Conversion => self.g1817_conversion_actions(ent),
            Step::Acquire => self.g1817_acquire_actions(ent),
        }
    }

    fn g1817_step_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        match self.r17().steps[i] {
            Step::SelectionAuction => self.g1817_auction_process(ent, action),
            Step::HomeToken => self.g1817_home_token_process(ent, action),
            Step::BuySellParShares => self.g1817_bsps_process(ent, action),
            Step::DiscardTrain => self.g1817_discard_process(action),
            Step::Bankrupt => self.g1817_bankrupt_process(ent, action),
            Step::CashCrisis => self.g1817_crisis_process(ent, action),
            Step::Loan => self.g1817_loan_process(i, ent, action),
            Step::SpecialTrack => self.g1817_special_track_process(ent, action),
            Step::Assign => self.g1817_assign_process(ent, action),
            Step::Track => self.g1817_track_process(i, ent, action),
            Step::Token => self.g1817_token_process(i, ent, action),
            Step::Route => self.g1817_route_process(i, ent, action),
            Step::Dividend => self.g1817_dividend_process(i, ent, action),
            Step::BuyTrain => self.g1817_buy_train_process(i, ent, action),
            Step::ReduceTokens => self.g1817_reduce_process(ent, action),
            Step::PostConversion => self.g1817_pc_process(ent, action),
            Step::PostConversionLoans => self.g1817_pcl_process(i, ent, action),
            Step::Conversion => self.g1817_conversion_process(i, ent, action),
            Step::Acquire => self.g1817_acquire_process(ent, action),
        }
    }

    /// Whether Ruby's `skip_steps` gets to the Acquire step (and so asks its
    /// `active_entities`): Acquire is active, and no step before it is
    /// active and blocking. An earlier step that is active and blocks but
    /// has nothing to do is skipped by `skip_steps`, so it doesn't stop it.
    fn g1817_acquire_reached(&self) -> bool {
        let Some(ai) = self.r17().step_index(Step::Acquire) else { return false };
        if !self.g1817_step_active(ai) {
            return false;
        }
        (0..ai).all(|i| !(self.g1817_step_active(i) && self.g1817_step_blocking(i)))
    }

    /// Ruby `Round::Base#skip_steps`.
    pub(crate) fn g1817_skip_steps(&mut self) {
        for i in 0..self.r17().steps.len() {
            if !self.g1817_step_active(i) || !self.g1817_step_blocks(i) {
                continue;
            }
            if self.g1817_step_blocking(i) {
                break;
            }
            self.g1817_step_skip(i);
        }
    }

    /// Ruby `step.skip!` (default `pass!`).
    fn g1817_step_skip(&mut self, i: usize) {
        match self.r17().steps[i] {
            Step::BuySellParShares => {
                let _ = self.g1817_bsps_pass();
            }
            // Dividend#skip!: a withhold (the price moves left)
            Step::Dividend => self.g1817_dividend_skip(i),
            Step::BuyTrain => self.g1817_buy_train_pass(i),
            _ => self.r17m().passed[i] = true,
        }
    }

    /// Ruby `@round.after_process(action)` (Round::Auction has none;
    /// Round::Stock moves to the next player once no step is active; the
    /// operating round's in operating.rs).
    fn g1817_after_process(&mut self, action: &Action) -> Result<(), GameError> {
        match self.r17().kind {
            RoundKind::Stock => {
                if self.g1817_active_step().is_none() {
                    self.g1817_stock_next_entity();
                }
            }
            RoundKind::Operating => self.g1817_or_after_process(action)?,
            RoundKind::Merger => self.g1817_mr_after_process(),
            _ => {}
        }
        Ok(())
    }

    /// Ruby `@round.setup` (finalize_round_setup).
    pub(crate) fn g1817_round_setup(&mut self) -> Result<(), GameError> {
        match self.r17().kind {
            RoundKind::Stock => {
                // Round::Stock#setup: skip_steps; next_entity! unless
                // active_step.
                self.g1817_skip_steps();
                if self.g1817_active_step().is_none() {
                    self.g1817_stock_next_entity();
                }
            }
            RoundKind::Operating => self.g1817_or_setup(),
            RoundKind::Merger => self.g1817_mr_setup(),
            // Acquire#setup (setup_auction; the round's own setup is empty)
            RoundKind::Acquisition => self.g1817_acq_setup_auction()?,
            _ => self.g1817_skip_steps(),
        }
        Ok(())
    }

    /// Whether the live round is finished (Ruby `@round.finished?`).
    pub(crate) fn g1817_round_finished(&self) -> bool {
        if self.finished {
            return true;
        }
        match self.r17().kind {
            // Round::Stock#finished?: every player passed
            RoundKind::Stock => self.g1817_stock_finished(),
            RoundKind::Operating => self.g1817_or_finished(),
            _ => self.g1817_active_step().is_none(),
        }
    }

    /// The `while @round.finished? && !@finished` loop of
    /// `process_single_action`, with the `game_end_reason, end_timing` the
    /// action's `game_end_check` returned: Ruby keeps those two locals for
    /// the whole loop, so a trigger set during the transitions (the first 8
    /// exported at an operating round's end) ends nothing until the next
    /// action. A game whose players can do nothing (every corporation gone)
    /// cycles until `@turn` reaches 100: dnf.
    pub(crate) fn g1817_transition_loop(&mut self, trigger: Option<(String, String)>) -> Result<(), GameError> {
        let (reason, timing) = trigger.unzip();
        for _ in 0..100_000 {
            if self.finished || !self.g1817_round_finished() {
                return Ok(());
            }
            // @round.entities.each(&:unpass!)
            let ents: Vec<String> = self.r17().entities.clone();
            for e in ents {
                if let Ok(p) = e.parse::<u32>() {
                    self.g1817_unpass_player(p);
                }
            }
            if self.g1817_end_now(timing.as_deref()) {
                self.g1817_end_game(reason.as_deref().unwrap_or_default());
                return Ok(());
            }
            if self.turn >= 100 {
                self.g1817_end_game("dnf");
                return Ok(());
            }
            self.g1817_next_round()?;
            self.g1817_round_setup()?;
        }
        err("1817: round transitions did not settle")
    }

    /// game.rb `next_round!`.
    pub(crate) fn g1817_next_round(&mut self) -> Result<(), GameError> {
        match self.r17().kind {
            RoundKind::Auction => {
                // `when init_round.class`: Ruby builds a throwaway auction
                // round to compare classes; its SelectionAuction#setup draws
                // the volatility pyramid again (RNG advanced, nothing else
                // kept).
                if self.g1817_volatility() {
                    let n = self.companies.iter().filter(|c| !c.closed).count();
                    for _ in 0..n {
                        self.g17m().rng.next();
                    }
                }
                self.g1817_reorder_players();
                self.g1817_new_stock_round();
            }
            RoundKind::Stock => {
                let ors = self.g17().final_operating_rounds.unwrap_or(self.phase.operating_rounds);
                self.g17m().operating_rounds = ors;
                self.g1817_reorder_players();
                self.g1817_new_operating_round(1);
            }
            RoundKind::Operating => {
                // or_round_finished (the export), then the share prices at
                // the merger round's start
                self.g1817_or_round_finished();
                let snap: BTreeMap<String, Option<(usize, usize)>> =
                    self.corporations.iter().map(|c| (c.sym.clone(), self.g1817_at(&c.sym))).collect();
                self.g17m().stock_prices_start_merger = snap;
                let n = self.r17().round_num;
                self.g1817_new_round(RoundKind::Merger, n);
            }
            RoundKind::Merger => {
                let n = self.r17().round_num;
                self.g1817_new_round(RoundKind::Acquisition, n);
            }
            RoundKind::Acquisition => {
                let n = self.r17().round_num;
                if n < self.g17().operating_rounds {
                    self.g1817_new_operating_round(n + 1);
                } else {
                    self.turn += 1;
                    self.g1817_new_stock_round();
                }
            }
        }
        Ok(())
    }

    /// Base `reorder_players` with NEXT_SR_PLAYER_ORDER :after_last_to_act:
    /// rotate @players to the non-bankrupt player at the round's entity
    /// index.
    pub(crate) fn g1817_reorder_players(&mut self) {
        let idx = self.r17().entity_index;
        let live: Vec<u32> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
        let Some(&pid) = live.get(idx) else { return };
        let Some(at) = self.players.iter().position(|p| p.id == pid) else { return };
        self.players.rotate_left(at);
        self.player_order = self.players.iter().map(|p| p.id).collect();
        self.priority_deal_player = self.players[0].id;
    }

    fn g1817_new_stock_round(&mut self) {
        self.g17m().round_counter += 1;
        // stock_round: close_bank_shorts; @interest_fixed = nil.
        self.g1817_close_bank_shorts();
        self.g17m().interest_fixed = None;
        let players: Vec<String> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id.to_string()).collect();
        self.g17m().round = RoundSt::new(RoundKind::Stock, 1, players);
    }

    fn g1817_new_operating_round(&mut self, round_num: u8) {
        self.g17m().round_counter += 1;
        // operating_round: @interest_fixed = interest_rate (fixed for the OR,
        // its MR and its AR).
        self.g17m().interest_fixed = None;
        let rate = self.g1817_interest_rate();
        self.g17m().interest_fixed = Some(rate);
        self.g1817_or_revenue_change();
        let order = self.g1817_operating_order();
        self.g17m().round = RoundSt::new(RoundKind::Operating, round_num, order);
    }

    fn g1817_new_round(&mut self, kind: RoundKind, round_num: u8) {
        let entities = match kind {
            RoundKind::Merger => self.g1817_merge_corporations(),
            RoundKind::Acquisition => {
                self.players.iter().filter(|p| !self.g1817_presidencies(p.id).is_empty()).map(|p| p.id.to_string()).collect()
            }
            _ => Vec::new(),
        };
        let mut r = RoundSt::new(kind, round_num, entities);
        if kind == RoundKind::Acquisition {
            let mut offering = self.g1817_floated_sorted();
            offering.reverse();
            r.offering = offering;
        }
        self.g17m().round = r;
    }

    /// Ruby `Corporation#sort_order_key` order of the floated corporations:
    /// price descending, then further right, then the earlier arrival, then
    /// the name.
    pub(crate) fn g1817_floated_sorted(&self) -> Vec<String> {
        let mut v: Vec<(i32, i64, usize, usize, String)> = Vec::new();
        for c in &self.corporations {
            if !c.floated || c.closed {
                continue;
            }
            let Some(at) = self.g17().corps.get(&c.sym).and_then(|s| s.price) else { continue };
            let price = self.g17().market.cell(at).map_or(0, |x| x.price);
            let arrival = self.g17().market.arrival_index(&c.sym, at);
            v.push((-price, -(at.1 as i64), at.0, arrival, c.sym.clone()));
        }
        v.sort();
        v.into_iter().map(|t| t.4).collect()
    }

    /// G1817#operating_order: the floated corporations in sort order, those
    /// in the liquidation cell left out.
    pub(crate) fn g1817_operating_order(&self) -> Vec<String> {
        self.g1817_floated_sorted()
            .into_iter()
            .filter(|c| {
                let at = self.g17().corps.get(c).and_then(|s| s.price);
                !at.and_then(|a| self.g17().market.cell(a)).map_or(false, |x| x.liquidation())
            })
            .collect()
    }

    /// G1817#merge_corporations, sorted: floated, not in the liquidation or
    /// acquisition cells.
    pub(crate) fn g1817_merge_corporations(&self) -> Vec<String> {
        self.g1817_floated_sorted()
            .into_iter()
            .filter(|c| {
                let at = self.g17().corps.get(c).and_then(|s| s.price);
                at.and_then(|a| self.g17().market.cell(a)).map_or(false, |x| x.normal_movement() && !x.acquisition())
            })
            .collect()
    }

    /// Ruby `player.presidencies` (the corporations whose president's
    /// certificate the player holds).
    pub(crate) fn g1817_presidencies(&self, pid: u32) -> Vec<String> {
        let me = EntityId::player(pid);
        let mut v: Vec<String> =
            self.g17().shares.all.iter().filter(|s| s.president && s.owner == me).map(|s| s.corp.clone()).collect();
        v.dedup();
        v
    }

    /// Mirror the live round into the shared `Round` / `round_state` so
    /// generic readers (PyO3 `round()`, `debug_state`, the active entity)
    /// see it.
    pub(crate) fn g1817_sync_round_view(&mut self) {
        let r = self.r17().clone();
        let current = self.g1817_active_step().and_then(|i| self.g1817_step_current_entity(i));
        self.round_state.round_type = r.kind.ruby_name().to_string();
        self.round_state.round_num = r.round_num;
        self.round_state.active_entity_id = match &current {
            Some(Ent::Player(p)) => EntityId::player(*p),
            Some(Ent::Corp(c)) => EntityId::corporation(c),
            Some(Ent::Company(c)) => EntityId(format!("company:{c}")),
            None => EntityId::none(),
        };
        match r.kind {
            RoundKind::Auction | RoundKind::Stock | RoundKind::Acquisition => {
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
            RoundKind::Operating | RoundKind::Merger => {
                let mut s =
                    crate::rounds::OperatingState::new(r.round_num, self.g17().operating_rounds, r.entities.clone());
                s.entity_index = r.entity_index;
                self.round = crate::rounds::Round::Operating(s);
            }
        }
    }

    /// The legal action types for the acting entity (Ruby `actions_for`
    /// over the round's current entity).
    pub(crate) fn g1817_action_types(&self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        let Some(bi) = self.g1817_active_step() else { return Vec::new() };
        let Some(ent) = self.g1817_step_current_entity(bi) else { return Vec::new() };
        let mut out: Vec<String> = Vec::new();
        for i in 0..=bi {
            if self.g1817_step_active(i) {
                for t in self.g1817_step_actions(i, &ent) {
                    if !out.iter().any(|x| x == t) {
                        out.push(t.to_string());
                    }
                }
            }
        }
        out
    }

    /// Ruby `@game.end_game!` bookkeeping.
    pub(crate) fn g1817_end_game(&mut self, reason: &str) {
        self.g17m().game_end_reason = Some(reason.to_string());
        self.finished = true;
    }

    /// The market price of a corporation (its cell's), None before its start.
    pub(crate) fn g1817_price(&self, corp: &str) -> Option<i32> {
        let at = self.g17().corps.get(corp)?.price?;
        self.g17().market.cell(at).map(|c| c.price)
    }

    /// Ruby `Player#value` for 1817: cash + every certificate of an ipoed
    /// corporation at its market price (shorts negative) + the companies'
    /// face value (no player debt or penalty in 1817).
    pub(crate) fn g1817_player_value(&self, pid: u32) -> i32 {
        let me = EntityId::player(pid);
        let mut v = self.g1817_player_cash(pid);
        let st = self.g17();
        for s in st.shares.all.iter().filter(|s| s.owner == me) {
            if !st.corps.get(&s.corp).map_or(false, |c| c.ipoed) {
                continue;
            }
            let Some(price) = self.g1817_price(&s.corp) else { continue };
            let sp = st.shares.share_percent(&s.corp);
            if sp == 0 {
                continue;
            }
            // Share#price: (price_per_share * num_shares(ceil: false)).ceil
            let num = s.percent as f64 / sp as f64;
            v += (price as f64 * num).ceil() as i32;
        }
        for c in &self.companies {
            if !c.closed && c.owner == me {
                v += c.value;
            }
        }
        v
    }

    /// The results: once the game has ended, the final scores (rules 8: "Each player's total is the market value of
    /// his stock, less the value of his short shares, plus his cash. Company assets and private companies count for
    /// nothing"; 1.3 likewise; Caleb's decision, 2026-12-01) -- Ruby's `Player#value` less the face value of the
    /// companies the player still holds; while it runs, the players' current values (Ruby's `Player#value`, which
    /// Ruby's `result` and the site's key read at every position).
    pub(crate) fn g1817_results(&self) -> std::collections::HashMap<u32, i32> {
        let score = |p: u32| if self.finished { self.g1817_player_score(p) } else { self.g1817_player_value(p) };
        self.players.iter().map(|p| (p.id, score(p.id))).collect()
    }

    /// A player's final score ([`Self::g1817_results`]): Ruby's `Player#value` without the privates.
    pub(crate) fn g1817_player_score(&self, pid: u32) -> i32 {
        let me = EntityId::player(pid);
        let privates: i32 = self.companies.iter().filter(|c| !c.closed && c.owner == me).map(|c| c.value).sum();
        self.g1817_player_value(pid) - privates
    }
}
