//! 1871's printed rules against Ruby's code: the engine's switchable rules.
//!
//! The reference for replay is Ruby (tobymao/18xx master): the recorded games
//! were played under it, so by default the engine does what the code does.
//! Where the designer's prototype rules (the PDF, `GAME_RULES_URL`) say
//! something else, the PDF's reading is an optional rule of the engine, named
//! `pdf_<what>`, and Ruby's reading can be forced with `code_<what>`
//! (docs/RUST_PORT_1817_1871_1846.md §13: the evidence for each, for Caleb).
//!
//! **Defaults are one line each**: [`PDF_RULES`]' second field says whether
//! the PDF's reading is on when a game names neither `pdf_<what>` nor
//! `code_<what>`. Upstream Ruby has no optional rules for 1871 (meta.rb has
//! no OPTIONAL_RULES), so a recorded game names none of these. If a default
//! is flipped to the PDF's reading, replaying a recorded game needs
//! `code_<what>` named (the replay tools pass a record's
//! `settings.optional_rules` through).
//!
//! The third field says whether the engine implements the rule yet; a rule
//! not implemented is refused at construction (`check_construction`), never
//! silently ignored.

/// (suffix, PDF reading on by default, implemented). The optional-rule names
/// are `pdf_<suffix>` and `code_<suffix>`.
pub const PDF_RULES: &[(&str, bool, bool)] = &[
    // The King's Mail pays $60 an OR (PDF 7.7 and the KM card: "pays $60
    // every OR"); the code pays its `revenue: 80`.
    ("km_revenue", false, true),
    // A bid is a multiple of $5 (PDF 5.2.2: "at least $5 over face value and
    // be a multiple of 5"); the code takes any amount from the minimum up
    // (MUST_BID_INCREMENT_MULTIPLE false).
    ("bid_multiple_of_5", false, true),
    // A forced buy no player can make goes to the player with the most cash,
    // ties broken in player order starting from the auctioneer (PDF 5.2.4);
    // the code's `entities.max_by(&:cash)` breaks ties by seat from seat 1.
    ("forced_buy_ties_from_auctioneer", false, true),
    // The first stock round's order: least cash first, ties in the previous
    // turn order starting with the auctioneer (PDF 5.2.6). The code breaks
    // ties by seat from seat 1, which is the PDF's reading when "the
    // auctioneer" is the start player or the next auctioneer (every pile has
    // the same size, so the auction ends with seat 1 to offer). This variant
    // reads it as the last item's auctioneer.
    ("first_sr_ties_from_last_auctioneer", false, true),
    // The bank pool has no limit (PDF cheat sheet: "No limit to bank pool");
    // the code's MARKET_SHARE_LIMIT is 80 (`fit_in_bank?`: a sale that would
    // put more than 80% of a company in the market is refused).
    ("unlimited_pool", false, true),
    // The president's certificate is never sold (PDF 6.4: "The player does
    // not sell the president's certificate. It may only be transferred
    // between players and the Union Bank."); the code sells it in a bundle
    // (`all_bundles_for_corporation`'s partial bundle: the 20% certificate
    // counted as 10%, or whole) once another holder has 20% (`can_dump?`),
    // and the presidency passes. (The stock round's.)
    ("no_presidents_certificate_sale", false, true),
    // A presidency tie between players who do not hold the certificate goes
    // to the first in turn order (PDF 6.6: "Ties are broken in favor of the
    // current owner of the President's Certificate, then by player turn
    // order"; the Union Bank never wins a tie). The code
    // (`player_distance_for_president`) takes the first in turn order AFTER
    // the old president, the usual 18xx reading; the text does not say
    // where turn order starts, so this is the literal reading as a variant.
    ("presidency_ties_in_turn_order", false, true),
    // Track on N18 only with the Vernon River Bridge owner's permission until
    // VR closes (PDF 12.2). Ruby's engine never blocks N18
    // (`blocks_hexes_consent` is not a `blocks_hexes` the tracker checks): the
    // site's UI asks the laying player to confirm they have the owner's
    // consent and logs it ("confirmed receiving consent from ..."), the
    // honour system the recorded games used. This rule is the strict reading
    // an engine can enforce without a consent dialogue: nobody but the VR
    // owner's own companies lays on N18 while VR is open (consent assumed
    // refused). (`track.rs`.)
    ("vr_owner_only", false, true),
    // The Union Bank's forced train buy: the UB pays as much as it can and
    // sells shares if needed before its owner contributes (the UB card).
    // Since upstream cc975d0c8 ("[1871] fixes EMR for Union Bank",
    // 2026-12-15, PR #12685, which fixed #8831 and most of #11197) the code
    // does too: the owner sells only once the UB has nothing left to sell
    // and the UB's and the corporation's cash are short of the cheapest
    // train (`ub_owner_must_help?`), a $0 contribution is skipped, and the
    // bankruptcy test counts the UB's, the corporation's and the owner's money
    // once each. What is left of the PDF's reading here: the UB's sales and
    // the owner's are tracked apart (the code's one sale of a company's
    // shares a turn, MUST_SELL_IN_BLOCKS, is shared by the two), and the
    // owner's sale raises only what the UB's and the corporation's cash
    // leave short (the code's `selling_minimum_shares?` counts the owner's
    // and the corporation's cash only). (`trains.rs`.)
    ("ub_emr_order", false, true),
    // The forced train buy's order (PDF 7.6.4: the company's cash, then "the
    // company must first sell all of its own shares held in its treasury"
    // in one sale, then the president contributes and sells; the cheat
    // sheet: "EMR: company issues treasury shares, then president must
    // contribute"). The code sets MUST_EMERGENCY_ISSUE_BEFORE_EBUY, and since
    // upstream cc975d0c8 G1871's BuyTrain#can_sell? has the base guard back
    // (`must_issue_before_ebuy?`): no one but the company sells while its
    // issue is due. The company may still sell any part of its buyable
    // treasury whenever it must buy a train, its cash short or not (Ruby's
    // engine takes even the Shortline's reserved exchange shares; the
    // generator offers the bundles of its buyable ones, Ruby's: `trains.rs`
    // `g1871_treasury_bundles`), and Ruby's money test leaves the president's
    // shares out while the issue is due (a bankruptcy before the issue, which
    // the generator never offers). This rule: the company's sale is
    // `emergency_issuable_bundles`' bundle (all its buyable treasury shares,
    // only when its cash is under the cheapest depot train), and the
    // president's (or the Union Bank's) sales, the contribution and the
    // bankruptcy wait for it where it can be made.
    // (`trains.rs` `g1871_emr_treasury_due`.)
    ("emr_treasury_first", false, true),
    // The 4-player starting cash: $460 (PDF 3, the setup chart, and the
    // cheat sheet: "$580 | $460"); the code's STARTING_CASH is 480 since
    // the designer's own e9dd351ea (2023-02-15, "4 player starting cash ->
    // 480", PR #8847), after the PDF (2022-03-15). 3 players: $580 both.
    // (`mod.rs` `g1871_setup`.)
    ("starting_cash", false, true),
    // The private companies' face values: Railcar Ferry $140, Shipbuilding
    // $70, Hunslet Steam Engine $130, Schreiber and Burpee Construction
    // $120, Union Bank $160 (PDF 11.3, the company cards); the code's are
    // 120 / 90 / 110 / 100 / 120 since the same commit ("Minor changes to
    // private face values"; the code's first version had the PDF's but the
    // Union Bank's 140). The others agree. A face value is the auction's
    // floor (a bid at least $5 over it), the forced buy's price, and a
    // player's worth until the company closes. (`mod.rs` `g1871_setup`.)
    ("private_values", false, true),
];

/// The PDF's private face values (`pdf_private_values`): (company, value).
pub const PDF_PRIVATE_VALUES: &[(&str, i32)] = &[("RF", 140), ("SB", 70), ("HSE", 130), ("SBC", 120), ("UB", 160)];

/// The PDF's 4-player starting cash (`pdf_starting_cash`).
pub const PDF_STARTING_CASH_4P: i32 = 460;

/// The auction's forced buy that no player can ever pay: every player's
/// cash is under the item's face value and the privates in players' hands
/// pay nothing (the P companies and the Union Bank have no revenue; the
/// paying privates are still in the piles). PDF 5.2.4 pays those privates
/// "until a player is able to purchase the item", which never happens; Ruby
/// (`force_on_highest_cash`) loops forever. Neither the text nor the code has
/// a way out, so the engine's is a choice, Caleb's (one line: [`AUCTION_STALL`];
/// docs/RUST_PORT_1817_1871_1846.md §13.36 lists the options). Reached only by
/// bidding nearly all the table's cash away early (no recorded game).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuctionStall {
    /// The player with the most cash (5.2.4's tie-break: `pdf_forced_buy_ties_from_auctioneer`
    /// or the code's) buys the item for all the cash they have: 5.2.4's
    /// "The player with the most cash must now purchase the item", at the
    /// price they can pay.
    RichestPaysAllCash,
    /// The same player takes the item for nothing.
    RichestTakesFree,
}

/// The engine's way out of [`AuctionStall`] (noted in `ruby_dead_ends` when
/// taken).
pub const AUCTION_STALL: AuctionStall = AuctionStall::RichestPaysAllCash;

/// Every optional-rule name the engine accepts for 1871: `pdf_<x>` and
/// `code_<x>` for each implemented rule.
pub fn accepted_rule_names() -> Vec<String> {
    let mut v = Vec::new();
    for (suffix, _, implemented) in PDF_RULES {
        if *implemented {
            v.push(format!("pdf_{suffix}"));
            v.push(format!("code_{suffix}"));
        }
    }
    v
}

/// The same names as `&'static str` (for `GameTitle::optional_rules`).
pub fn accepted_rule_names_static() -> &'static [&'static str] {
    static NAMES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| accepted_rule_names().into_iter().map(|s| &*Box::leak(s.into_boxed_str())).collect())
}

/// Whether the PDF's reading of `suffix` is in force for a game with these
/// optional rules.
pub fn pdf_rule(optional_rules: &[String], suffix: &str) -> bool {
    if optional_rules.iter().any(|r| r.strip_prefix("pdf_") == Some(suffix)) {
        return true;
    }
    if optional_rules.iter().any(|r| r.strip_prefix("code_") == Some(suffix)) {
        return false;
    }
    PDF_RULES.iter().find(|(s, _, _)| *s == suffix).map_or(false, |(_, on, _)| *on)
}

/// The construction checks of a 1871 game: Ruby's PLAYER_RANGE (3-4), each
/// optional rule a known one that the engine implements, and no rule named
/// both ways.
pub fn check_construction(num_players: usize, optional_rules: &[String]) -> Result<(), String> {
    let (lo, hi) = (crate::title::g1871_data::MIN_PLAYERS, crate::title::g1871_data::MAX_PLAYERS);
    if !(lo as usize..=hi as usize).contains(&num_players) {
        return Err(format!("{}: unsupported player count {num_players}", crate::title::g1871_data::TITLE));
    }
    for r in optional_rules {
        let suffix = r.strip_prefix("pdf_").or_else(|| r.strip_prefix("code_"));
        match suffix.and_then(|s| PDF_RULES.iter().find(|(x, _, _)| *x == s)) {
            None => return Err(format!("1871: unknown optional rule {r:?}")),
            Some((s, _, false)) => return Err(format!("1871: optional rule {s:?} is not implemented yet")),
            Some(_) => {}
        }
        let s = suffix.unwrap_or_default();
        if optional_rules.iter().any(|o| o == &format!("pdf_{s}")) && optional_rules.iter().any(|o| o == &format!("code_{s}")) {
            return Err(format!("1871: pdf_{s} and code_{s} both named"));
        }
    }
    Ok(())
}
