//! The action-descriptor schema: what every policy index of every title
//! means, in title-independent terms (`docs/rl_descriptors.md`).
//!
//! A descriptor is one row of small integers. The global vocabularies here
//! (families, entity kinds, choices, price kinds, flags) are shared by every
//! title and are APPEND-ONLY: a trained model embeds their ids, so an id is
//! never reused or renumbered. Entity, hex and tile fields index the title's
//! own vocabularies (`super::layout::Vocab`), whose orders come from the
//! title data.

/// "No value" in every descriptor field.
pub const NONE: i32 = -1;

/// The descriptor columns, in the order of [`Descriptor::to_row`] (and of
/// the Python array's columns).
pub const FIELDS: [&str; 14] = [
    "family",
    "ent0_kind",
    "ent0",
    "ent1_kind",
    "ent1",
    "via",
    "hex",
    "city",
    "tile",
    "rot",
    "param",
    "choice",
    "price_kind",
    "flags",
];

/// Action families: one per kind of decision, shared by every title.
/// `id` is the stable vocabulary id (append-only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    Pass,
    BidCompany,
    BidCorporation,
    Par,
    BuyShares,
    SellShares,
    RedeemShares,
    IssueShares,
    ExchangeShares,
    PlaceToken,
    RemoveToken,
    LayTile,
    BuyTrainDepot,
    BuyTrainPool,
    BuyTrainExchange,
    BuyTrainCorp,
    DiscardTrain,
    Dividend,
    BuyCompany,
    RunRoutes,
    Bankrupt,
    Merge,
    Convert,
    Choose,
    AcquireCompany,
    ChooseAbility,
    HexToken,
    Assign,
    PayoffPlayerDebt,
    PayoffPlayerDebtPartial,
    /// A bid on a map token the state puts up for auction (1822MX's NdeM
    /// token auction: `bid` names no company). `hex` / `city` = the token's
    /// city; price `bid`. Not a map family: one such index is legal at a time.
    BidToken,
    /// A card taken in a draft (since `1846-v1`: 1846's blind draft of the
    /// privates, the minors' cards and the Pass cards). `ent0` = the card
    /// (company); no price kind: what the card costs is the state's (its
    /// face, or the last card's discounted price), never a decision.
    Draft,
    /// A company put up for auction from the acting player's own pile
    /// (since `1871-v1`: 1871's pile-and-offer auction). `ent0` = the
    /// company; no price kind (the bids that follow are `Bid.company`).
    Offer,
    /// A corporation split into a branch (since `1871-v1`: 1871's `split`).
    /// `ent0` = the corporation split; the branch, its stations, par,
    /// trains, money and the Hunslet are the `Choose` steps that follow
    /// (choices `split:*`).
    Split,
}

/// Every family in id order (the id is the position).
pub const FAMILIES: [Family; 34] = [
    Family::Pass,
    Family::BidCompany,
    Family::BidCorporation,
    Family::Par,
    Family::BuyShares,
    Family::SellShares,
    Family::RedeemShares,
    Family::IssueShares,
    Family::ExchangeShares,
    Family::PlaceToken,
    Family::RemoveToken,
    Family::LayTile,
    Family::BuyTrainDepot,
    Family::BuyTrainPool,
    Family::BuyTrainExchange,
    Family::BuyTrainCorp,
    Family::DiscardTrain,
    Family::Dividend,
    Family::BuyCompany,
    Family::RunRoutes,
    Family::Bankrupt,
    Family::Merge,
    Family::Convert,
    Family::Choose,
    Family::AcquireCompany,
    Family::ChooseAbility,
    Family::HexToken,
    Family::Assign,
    Family::PayoffPlayerDebt,
    Family::PayoffPlayerDebtPartial,
    Family::BidToken,
    Family::Draft,
    Family::Offer,
    Family::Split,
];

impl Family {
    pub fn id(self) -> i32 {
        FAMILIES
            .iter()
            .position(|f| *f == self)
            .expect("every family is listed") as i32
    }

    pub fn name(self) -> &'static str {
        match self {
            Family::Pass => "Pass",
            Family::BidCompany => "Bid.company",
            Family::BidCorporation => "Bid.corporation",
            Family::Par => "Par",
            Family::BuyShares => "BuyShares",
            Family::SellShares => "SellShares",
            Family::RedeemShares => "RedeemShares",
            Family::IssueShares => "IssueShares",
            Family::ExchangeShares => "ExchangeShares",
            Family::PlaceToken => "PlaceToken",
            Family::RemoveToken => "RemoveToken",
            Family::LayTile => "LayTile",
            Family::BuyTrainDepot => "BuyTrain.depot",
            Family::BuyTrainPool => "BuyTrain.pool",
            Family::BuyTrainExchange => "BuyTrain.exchange",
            Family::BuyTrainCorp => "BuyTrain.corp",
            Family::DiscardTrain => "DiscardTrain",
            Family::Dividend => "Dividend",
            Family::BuyCompany => "BuyCompany",
            Family::RunRoutes => "RunRoutes",
            Family::Bankrupt => "Bankrupt",
            Family::Merge => "Merge",
            Family::Convert => "Convert",
            Family::Choose => "Choose",
            Family::AcquireCompany => "AcquireCompany",
            Family::ChooseAbility => "ChooseAbility",
            Family::HexToken => "HexToken",
            Family::Assign => "Assign",
            Family::PayoffPlayerDebt => "PayoffPlayerDebt",
            Family::PayoffPlayerDebtPartial => "PayoffPlayerDebtPartial",
            Family::BidToken => "Bid.token",
            Family::Draft => "Draft",
            Family::Offer => "Offer",
            Family::Split => "Split",
        }
    }

    /// Map families: the policy head factors these over the map
    /// (P(hex) · P(tile | hex) · P(rot | hex, tile) for lays, P(hex) ·
    /// P(city | hex) for tokens) instead of scoring them flat.
    pub fn is_map_family(self) -> bool {
        matches!(
            self,
            Family::LayTile | Family::PlaceToken | Family::RemoveToken | Family::HexToken
        )
    }
}

/// What an entity field (`ent0` / `ent1`) points at: its kind selects the
/// title vocabulary the index is into (`Vocab::players` is the game's
/// seating order, the others are title data).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntKind {
    Player,
    Corporation,
    Company,
    Train,
}

pub const ENT_KINDS: [EntKind; 4] = [EntKind::Player, EntKind::Corporation, EntKind::Company, EntKind::Train];

impl EntKind {
    pub fn id(self) -> i32 {
        ENT_KINDS.iter().position(|k| *k == self).expect("listed") as i32
    }

    pub fn name(self) -> &'static str {
        match self {
            EntKind::Player => "player",
            EntKind::Corporation => "corporation",
            EntKind::Company => "company",
            EntKind::Train => "train",
        }
    }
}

/// How an index's price is expressed. Never a fixed menu of prices: a
/// price-bearing index is ONE index; the legal range `[lo, hi]` (and its
/// step) comes from the state when the index is legal, and a price head
/// conditioned on the descriptor gives a distribution over that range
/// through `price_pmf`'s cells of the kind's `cell_type`. Indices without a
/// price kind cost what the state says (par cost, a depot train's face
/// value, a token's price) or nothing.
///
/// A generator layout's move carries its step (`PriceRange { lo, hi, step
/// }`); its cells are taken in step units: `k = (p - lo) / step` over
/// `PriceCells(cell_type, 0, (hi - lo) / step, 1)`, so a cell only holds
/// legal prices (1867 bids are on a $5 grid).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PriceKind {
    /// An auction bid: `price_pmf` "Bid" cells (a ladder of
    /// `lo + bid_price_step * j` atoms plus one bin).
    Bid,
    /// A train bought from another corporation: "BuyTrain" cells (atoms at
    /// lo, hi and hi - 1, plus range bins).
    TrainTransfer,
    /// A private company bought by a corporation: "BuyCompany" cells
    /// (atoms at lo and hi, plus range bins).
    CompanyPurchase,
    /// An amount paid on a debt (the 1822 family's partial player-debt
    /// payoff, `PayoffPlayerDebtPartial`): "BuyTrain" cells (atoms at lo, hi
    /// -- everything the player can pay: 78% of human payments -- and hi -
    /// 1, plus 20 bins), from the family's human price census
    /// (`docs/rl_descriptors.md` §9).
    Amount,
    /// A bid priced by range-relative cells: "BuyTrain" cells (atoms at lo,
    /// hi and hi - 1, plus 20 bins over the range), in step units. 1867's
    /// minor bids (`1867-v1` Bid.corporation): a quarter go all-in (hi, the
    /// bidder's limit) and a fifth of the opening bids run past a 20-step
    /// ladder, which the "Bid" ladder leaves in one wide bin
    /// (`docs/rl_descriptors.md` §8, price census).
    BidRange,
}

pub const PRICE_KINDS: [PriceKind; 5] = [
    PriceKind::Bid,
    PriceKind::TrainTransfer,
    PriceKind::CompanyPurchase,
    PriceKind::Amount,
    PriceKind::BidRange,
];

impl PriceKind {
    pub fn id(self) -> i32 {
        PRICE_KINDS.iter().position(|k| *k == self).expect("listed") as i32
    }

    pub fn name(self) -> &'static str {
        match self {
            PriceKind::Bid => "bid",
            PriceKind::TrainTransfer => "train_transfer",
            PriceKind::CompanyPurchase => "company_purchase",
            PriceKind::Amount => "amount",
            PriceKind::BidRange => "bid_range",
        }
    }

    /// The `price_pmf` cell layout this kind prices with (`None`: not
    /// fixed yet).
    pub fn cell_type(self) -> Option<&'static str> {
        match self {
            PriceKind::Bid => Some("Bid"),
            PriceKind::TrainTransfer => Some("BuyTrain"),
            PriceKind::CompanyPurchase => Some("BuyCompany"),
            PriceKind::Amount => Some("BuyTrain"),
            PriceKind::BidRange => Some("BuyTrain"),
        }
    }
}

/// Categorical options of a family, one global vocabulary (append-only):
/// share sources, dividend kinds, named choices, a trade-in's train
/// source. A family uses at most one.
pub const CHOICES: [&str; 42] = [
    "source:ipo",
    "source:market",
    "dividend:payout",
    "dividend:withhold",
    "dividend:half",
    "choose:nationalize",
    // 1867-v1: where a trade-in's new train comes from (the same type can
    // be both in the depot and in the discard pool, two distinct moves).
    "train_source:depot",
    "train_source:pool",
    // -- the 1822 family (`1822-v1`, `1822PNW-v1`, `1822MX-v1`, `1822CA-v1`;
    // docs/rl_descriptors.md §9). Named choices of the generator's `choose`
    // / `choose_ability` moves; `via` names the company the choice is about
    // wherever one is.
    // The choices round's double cash (1822 P9, MX / CA P7).
    "choose:double",
    // Company ability choices: EGR (1822 P8) keeps its token or its
    // discount; CHPR / LCDR / PNW P21 use or gain an exchange token
    // ("exchange" / "available"); MX P16 closes.
    "ability:token",
    "ability:discount",
    "ability:exchange",
    "ability:available",
    "ability:close",
    // LUR (1822 P17) / PNW P21: a bank company (ent0) to the top or the
    // bottom of its stack.
    "stack:top",
    "stack:bottom",
    // The Route step: attach the pullman / the grain train (CA) to a train
    // (ent0 = its type, param = its rank among the corporation's trains of
    // that type), or skip the attachment (CA "None").
    "route:pullman",
    "route:grain",
    "route:skip",
    // A minor's acquisition (MinorAcquisition; PNW's Merger round): how the
    // major pays, and what happens to the minor's token.
    "merge_pay:money",
    "merge_pay:one_share",
    "merge_pay:two_shares",
    "merge_token:replace",
    "merge_token:exchange",
    "merge_token:remove",
    // 1822PNW: a conversion's share count (param), a merger's par (param
    // $) and share count (param), P20's associated minor to replace (ent0).
    "convert:shares",
    "merge:par",
    "merge:shares",
    "choose:replace_minor",
    // 1822CA's sawmill (P13), once assigned.
    "sawmill:open",
    "sawmill:closed",
    // A destination token (1822 `hex_token`, 1822CA's city choice).
    "token:destination",
    // -- 1846 (`1846-v1`, docs/rl_descriptors.md §10): a train another
    // corporation holds, or the discard pool, bought as the OTHER variant of
    // its N/M pair (Ruby lets the buyer pick either variant: a 4 bought as a
    // 3/5, a 3/5 as a 4); the train field names the type the buyer gets.
    "train_variant:other",
    // -- 1871 (`1871-v1`, docs/rl_descriptors.md §11): the split's choices
    // (`Choose` after a `Split`): the branch (ent0), a parent's station
    // swapped for the branch's (hex / city), the stations done, the
    // branch's par (param $), a parent's train to the branch (ent0 = its
    // type), the trains done, the money given (price kind `amount`), the
    // Hunslet to the branch or not.
    "split:branch",
    "split:token",
    "split:tokens_done",
    "split:par",
    "split:train",
    "split:trains_done",
    "split:money",
    "split:hunslet_yes",
    "split:hunslet_no",
];

/// The choice id of a vocabulary string (panics on an unknown one: the
/// vocabulary is code, a missing entry is a bug).
pub fn choice_id(name: &str) -> i32 {
    CHOICES
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no choice {name:?} in the descriptor vocabulary")) as i32
}

/// Flag bits.
pub mod flags {
    /// The index is never legal: a slot of a frozen layout that its index
    /// function never produces (1830's price slots of cross-corporation
    /// trains past the first, BuyCompany's "max" slots).
    pub const DEAD: i32 = 1;
    /// The train (type) of this index is decided by the state, not the
    /// index: 1830's single depot slot (the depot's next train) and its D
    /// trade-in (which owned train is traded).
    pub const TRAIN_FROM_STATE: i32 = 2;
    /// The index buys the corporation's president's certificate (since
    /// `1822MX-v1`: the presidentless NdeM's first certificate is a 10%
    /// share the market offers beside its plain ones, two distinct moves).
    pub const PRESIDENT_CERT: i32 = 4;
    /// The train picked is one that has never run (since `1871-v1`: a 4+,
    /// which goes obsolete instead of rusting when the D comes), told apart
    /// from a train of its type that has run where a move picks one train of
    /// a type (a discard, another corporation's train, a split's train).
    pub const UNRAN_TRAIN: i32 = 8;

    pub const ALL: [(&str, i32); 4] = [
        ("dead", DEAD),
        ("train_from_state", TRAIN_FROM_STATE),
        ("president_cert", PRESIDENT_CERT),
        ("unran_train", UNRAN_TRAIN),
    ];
}

/// One index's meaning. Every field is [`NONE`] unless the family uses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Descriptor {
    /// [`Family::id`].
    pub family: i32,
    /// [`EntKind::id`] of `ent0` / `ent1`, and the entity's index in the
    /// title vocabulary of that kind.
    pub ent0_kind: i32,
    pub ent0: i32,
    pub ent1_kind: i32,
    pub ent1: i32,
    /// The company whose ability performs the action (company vocabulary
    /// index); NONE when the acting player or corporation acts itself.
    pub via: i32,
    /// Hex vocabulary index (map order), the city on that hex's tile, tile
    /// vocabulary index, rotation 0-5.
    pub hex: i32,
    pub city: i32,
    pub tile: i32,
    pub rot: i32,
    /// The family's number (Par: the par price in $; Buy/Sell/Redeem
    /// shares: the percent moved).
    pub param: i32,
    /// An entry of [`CHOICES`].
    pub choice: i32,
    /// [`PriceKind::id`], NONE for indices without a price parameter.
    pub price_kind: i32,
    /// [`flags`] bits.
    pub flags: i32,
}

impl Descriptor {
    pub fn new(family: Family) -> Self {
        Descriptor {
            family: family.id(),
            ent0_kind: NONE,
            ent0: NONE,
            ent1_kind: NONE,
            ent1: NONE,
            via: NONE,
            hex: NONE,
            city: NONE,
            tile: NONE,
            rot: NONE,
            param: NONE,
            choice: NONE,
            price_kind: NONE,
            flags: 0,
        }
    }

    pub fn to_row(&self) -> [i32; 14] {
        [
            self.family,
            self.ent0_kind,
            self.ent0,
            self.ent1_kind,
            self.ent1,
            self.via,
            self.hex,
            self.city,
            self.tile,
            self.rot,
            self.param,
            self.choice,
            self.price_kind,
            self.flags,
        ]
    }

    pub fn family_enum(&self) -> Family {
        FAMILIES[self.family as usize]
    }

    pub fn is_dead(&self) -> bool {
        self.flags & flags::DEAD != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The global vocabularies are append-only: a trained model embeds
    /// these ids. Pin the ones every layout so far uses.
    #[test]
    fn global_vocab_ids_are_pinned() {
        let fam: Vec<&str> = FAMILIES.iter().map(|f| f.name()).collect();
        assert_eq!(
            fam,
            vec![
                "Pass",
                "Bid.company",
                "Bid.corporation",
                "Par",
                "BuyShares",
                "SellShares",
                "RedeemShares",
                "IssueShares",
                "ExchangeShares",
                "PlaceToken",
                "RemoveToken",
                "LayTile",
                "BuyTrain.depot",
                "BuyTrain.pool",
                "BuyTrain.exchange",
                "BuyTrain.corp",
                "DiscardTrain",
                "Dividend",
                "BuyCompany",
                "RunRoutes",
                "Bankrupt",
                "Merge",
                "Convert",
                "Choose",
                "AcquireCompany",
                "ChooseAbility",
                "HexToken",
                "Assign",
                "PayoffPlayerDebt",
                "PayoffPlayerDebtPartial",
                "Bid.token",
                // since `1846-v1`
                "Draft",
                // since `1871-v1`
                "Offer",
                "Split",
            ]
        );
        for (i, f) in FAMILIES.iter().enumerate() {
            assert_eq!(f.id(), i as i32);
        }
        let kinds: Vec<&str> = ENT_KINDS.iter().map(|k| k.name()).collect();
        assert_eq!(kinds, vec!["player", "corporation", "company", "train"]);
        let prices: Vec<&str> = PRICE_KINDS.iter().map(|k| k.name()).collect();
        assert_eq!(prices, vec!["bid", "train_transfer", "company_purchase", "amount", "bid_range"]);
        assert_eq!(
            CHOICES[..4],
            ["source:ipo", "source:market", "dividend:payout", "dividend:withhold"]
        );
        assert_eq!(choice_id("dividend:half"), 4);
        assert_eq!(choice_id("choose:nationalize"), 5);
        assert_eq!(choice_id("train_source:depot"), 6);
        assert_eq!(choice_id("train_source:pool"), 7);
        // The 1822 family's choices (ids 8-31).
        assert_eq!(
            CHOICES[8..],
            [
                "choose:double",
                "ability:token",
                "ability:discount",
                "ability:exchange",
                "ability:available",
                "ability:close",
                "stack:top",
                "stack:bottom",
                "route:pullman",
                "route:grain",
                "route:skip",
                "merge_pay:money",
                "merge_pay:one_share",
                "merge_pay:two_shares",
                "merge_token:replace",
                "merge_token:exchange",
                "merge_token:remove",
                "convert:shares",
                "merge:par",
                "merge:shares",
                "choose:replace_minor",
                "sawmill:open",
                "sawmill:closed",
                "token:destination",
                // since `1846-v1`
                "train_variant:other",
                // since `1871-v1`
                "split:branch",
                "split:token",
                "split:tokens_done",
                "split:par",
                "split:train",
                "split:trains_done",
                "split:money",
                "split:hunslet_yes",
                "split:hunslet_no",
            ]
        );
        assert_eq!(choice_id("train_variant:other"), 32);
        assert_eq!(choice_id("split:branch"), 33);
        assert_eq!(choice_id("split:hunslet_no"), 41);
        assert_eq!(Family::Draft.id(), 31);
        assert_eq!(Family::Offer.id(), 32);
        assert_eq!(Family::Split.id(), 33);
        assert_eq!(flags::DEAD, 1);
        assert_eq!(flags::TRAIN_FROM_STATE, 2);
        assert_eq!(flags::PRESIDENT_CERT, 4);
        // since `1871-v1`
        assert_eq!(flags::UNRAN_TRAIN, 8);
        // Every price kind used by a layout prices through price_pmf cells.
        for k in PRICE_KINDS {
            assert!(crate::price_pmf::layout(k.cell_type().unwrap()).is_some(), "{k:?}");
        }
    }
}
