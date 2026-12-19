//! 1822CA routes: the Route step's pullman and grain-train attachments
//! (CA Route#choosing? / #choices / #process_choose, "None" skips), the
//! grain train left out of `route_trains`, and the small mail contracts.

use crate::actions::GameError;
use crate::entities::Train;
use crate::game::BaseGame;

use super::ca::PRIVATE_SMALL_MAIL_CONTRACTS;
use super::err;
use super::operating::ruby_to_i;

/// Route `@choosing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaChoosing {
    Pullman,
    Grain,
}

/// CA Route::CHOICE_SKIP.
pub const CHOICE_SKIP: &str = "None";

impl BaseGame {
    /// `grain_train?(train)`.
    pub(crate) fn g1822_ca_grain_train(t: &Train) -> bool {
        t.name == "G"
    }

    /// A train name without the grain attachment's suffixes:
    /// `attach_grain_train` appends "-G" after a P and "G" otherwise
    /// ("LP" -> "LP-G", "3" -> "3G"), and the name can outlive the
    /// attachment ([`Self::g1822_ca_route_setup`]): "LP-G" -> "LP", "LG" ->
    /// "L", "LP-GG" (a left-over name attached again) -> "LP". The grain
    /// train "G" itself and every other name are returned unchanged.
    pub(crate) fn g1822_ca_ungrained(name: &str) -> &str {
        let mut n = name;
        loop {
            if let Some(b) = n.strip_suffix("-G").filter(|b| b.ends_with('P')) {
                n = b;
            } else if let Some(b) = n.strip_suffix('G').filter(|b| !b.is_empty() && !b.ends_with('-')) {
                n = b;
            } else {
                return n;
            }
        }
    }

    /// A grain name left on a train that is not (any more) the Route step's
    /// grain-attached train ([`Self::g1822_ca_route_setup`]).
    pub(crate) fn g1822_ca_left_grain_name(&self, t: &Train) -> bool {
        Self::g1822_ca_ungrained(&t.name) != t.name && self.rnd().ca.grain_train.as_deref() != Some(t.id.as_str())
    }

    /// The pullman's suffix off a name: CA `attach_pullman` appends
    /// "+<2 × distance>" ("5P" -> "5P+10"); every other name unchanged.
    fn g1822_ca_unpullmanned(name: &str) -> &str {
        match name.rsplit_once('+') {
            Some((base, d)) if !base.is_empty() && !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) => base,
            _ => name,
        }
    }

    /// A train name's card type: the grain's suffixes
    /// ([`Self::g1822_ca_ungrained`]) and the pullman's "+<digits>" off, in
    /// any order and repeated ("5P+10" -> "5P", "5P+10G" -> "5P", "5P-G+10"
    /// -> "5P"). No CA train type has a '+' in its name.
    pub(crate) fn g1822_ca_base_type(name: &str) -> &str {
        let mut n = name;
        loop {
            let m = Self::g1822_ca_unpullmanned(Self::g1822_ca_ungrained(n));
            if m == n {
                return n;
            }
            n = m;
        }
    }

    /// A pullman name left on a train that is not (any more) the Route
    /// step's pullman-attached train: Ruby's CA Route#setup drops
    /// `@pullman_train` without `detach_pullman`, as it drops the grain
    /// train, so the name (and its distance) can outlive the attachment
    /// (gpg1822CA_a4_20261203, 2026-12-03). Like a left-over grain name: its
    /// card has no variant of that name in the pool, it rusts as its type.
    pub(crate) fn g1822_ca_left_pullman_name(&self, t: &Train) -> bool {
        Self::g1822_ca_unpullmanned(Self::g1822_ca_ungrained(&t.name)) != Self::g1822_ca_ungrained(&t.name)
            && self.rnd().pullman_train.as_deref() != Some(t.id.as_str())
    }

    /// CA Route#grain_train_choices: route trains but the E-train and the
    /// pullman-attached one (train ids).
    pub(crate) fn g1822_ca_grain_choices(&self, c: &str) -> Vec<String> {
        let pullman = self.rnd().pullman_train.clone();
        self.g1822_route_trains(c)
            .into_iter()
            .filter(|t| t.name != self.fam().e_train && Some(&t.id) != pullman.as_ref())
            .map(|t| t.id)
            .collect()
    }

    /// CA Route#choosing?.
    pub(crate) fn g1822_ca_choosing(&self, c: &str) -> Option<CaChoosing> {
        let ci = self.ci(c);
        let r = &self.rnd().ca;
        let pullman = !r.skipped_pullman
            && self.rnd().pullman_train.is_none()
            && self.corporations[ci].trains.iter().any(|t| t.name == self.fam().extra_train_pullman)
            && !self.g1822_pullman_choices(c).is_empty();
        if pullman {
            return Some(CaChoosing::Pullman);
        }
        let grain = !r.skipped_grain
            && r.grain_train.is_none()
            && self.corporations[ci].trains.iter().any(Self::g1822_ca_grain_train)
            && !self.g1822_ca_grain_choices(c).is_empty();
        grain.then_some(CaChoosing::Grain)
    }

    /// CA Route#process_choose.
    pub(crate) fn g1822_ca_route_choose(&mut self, c: &str, choice: &str) -> Result<(), GameError> {
        let Some(choosing) = self.g1822_ca_choosing(c) else {
            return err("Unexpected value for @choosing when processing action \"choose\"");
        };
        if choice == CHOICE_SKIP {
            match choosing {
                CaChoosing::Pullman => self.rndm().ca.skipped_pullman = true,
                CaChoosing::Grain => self.rndm().ca.skipped_grain = true,
            }
            return Ok(());
        }
        let choices = match choosing {
            CaChoosing::Pullman => self.g1822_pullman_choices(c),
            CaChoosing::Grain => self.g1822_ca_grain_choices(c),
        };
        // choices[action.choice.to_i] (Ruby String#to_i; nil raises)
        let n = ruby_to_i(choice);
        let idx = if n < 0 { choices.len() as i64 + n } else { n };
        let tid = usize::try_from(idx)
            .ok()
            .and_then(|i| choices.get(i).cloned())
            .ok_or_else(|| GameError::new("bad train choice"))?;
        let ci = self.ci(c);
        let t = self.corporations[ci].trains.iter_mut().find(|t| t.id == tid).unwrap();
        match choosing {
            CaChoosing::Pullman => {
                // CA attach_pullman: "<name>+<2 × distance>"
                let orig = (t.name.clone(), t.distance);
                t.name = format!("{}+{}", t.name, 2 * t.distance);
                self.gm().round.pullman_original = Some(orig);
                self.gm().round.pullman_train = Some(tid);
            }
            CaChoosing::Grain => {
                // attach_grain_train: "<name>G" ("<name>-G" after a P)
                let orig = t.name.clone();
                t.name = if orig.ends_with('P') { format!("{orig}-G") } else { format!("{orig}G") };
                // (the memoized crowded_corps still counts it as `orig`)
                if !self.g().ca.crowd_memo_names.iter().any(|(id, _)| *id == tid) {
                    self.gm().ca.crowd_memo_names.push((tid.clone(), orig.clone()));
                }
                self.gm().round.ca.grain_original = Some(orig);
                self.gm().round.ca.grain_train = Some(tid);
            }
        }
        Ok(())
    }

    /// CA Route#process_run_routes: detach_grain_train.
    pub(crate) fn g1822_ca_detach_grain(&mut self) {
        let (Some(tid), Some(name)) = (self.rnd().ca.grain_train.clone(), self.rnd().ca.grain_original.clone()) else {
            return;
        };
        if let Some(t) = self.corporations.iter_mut().flat_map(|co| co.trains.iter_mut()).find(|t| t.id == tid) {
            t.name = name;
        }
        self.gm().ca.crowd_memo_names.retain(|(id, _)| *id != tid);
        self.rndm().ca.grain_train = None;
        self.rndm().ca.grain_original = None;
    }

    /// Trains moved: Ruby resets the memoized `crowded_corps` (Game#buy_train,
    /// #remove_train of a corporation's train, #transfer(:trains),
    /// #rust_trains!), which from now on counts every train under its name.
    pub(crate) fn g1822_trains_moved(&mut self) {
        if !self.g().ca.crowd_memo_names.is_empty() {
            self.gm().ca.crowd_memo_names.clear();
        }
    }

    /// The name the memoized `crowded_corps` counts a train under: its name
    /// before a grain attachment newer than the memo, else its name.
    pub(crate) fn g1822_crowd_memo_name<'a>(&'a self, t: &'a Train) -> &'a str {
        self.g()
            .ca
            .crowd_memo_names
            .iter()
            .find(|(id, _)| *id == t.id)
            .map_or(t.name.as_str(), |(_, n)| n.as_str())
    }

    /// The printed rules (the user, 2026-12-03): an attachment lasts one run.
    /// Whatever is still attached when an operator's turn ends comes off --
    /// the pullman (as `detach_pullman`) and the grain train (as
    /// `detach_grain_train`). Ruby's Route#setup drops them with the names
    /// left on instead, when the Route step ended without `run_routes`
    /// (`g1822_can_run_route` no longer lets that happen; this is the net).
    pub(crate) fn g1822_ca_detach_stranded(&mut self) {
        if !self.g1822_is_ca() {
            return;
        }
        if let (Some(tid), Some((name, _))) = (self.rnd().pullman_train.clone(), self.rnd().pullman_original.clone()) {
            if let Some(t) = self.corporations.iter_mut().flat_map(|co| co.trains.iter_mut()).find(|t| t.id == tid) {
                t.name = name;
            }
        }
        self.rndm().pullman_train = None;
        self.rndm().pullman_original = None;
        self.g1822_ca_detach_grain();
    }

    /// CA Route#setup (each operator). Ruby drops `@grain_train` here
    /// without `detach_grain_train`: when attaching the grain train took a
    /// corporation's last local train (L / LP -> "LG" / "LP-G";
    /// `can_run_route?` asks for a LOCAL_TRAINS name) and it has no route on
    /// the graph, its Route step has nothing left to offer and is skipped —
    /// no `run_routes`, so no detach — and the train keeps the grain name
    /// (with `no_local`) for the rest of the game. The engine follows the
    /// printed rules instead (2026-12-03): the attached L / LP stays local
    /// (`g1822_can_run_route`), and anything attached at the end of a turn
    /// comes off (`g1822_ca_detach_stranded`), so no name is left over in a
    /// game this engine plays. The left-over handling stays for recorded
    /// positions: the router runs such a train as Ruby does (an L / LP that
    /// is not local, `g1822_train_kind_of`), the RL descriptors name its
    /// base type (`rl::g1822::train_type`), it rusts as its base type, and it
    /// is not discarded.
    pub(crate) fn g1822_ca_route_setup(&mut self) {
        let r = &mut self.rndm().ca;
        r.skipped_pullman = false;
        r.skipped_grain = false;
        r.grain_train = None;
        r.grain_original = None;
    }

    /// `small_mail_subsidy` by phase (the card's $20 green / $30 brown / $40
    /// grey; its $10 yellow never pays: only majors acquire P24 / P25, from
    /// phase 3, Ruby's PRIVATE_COMPANIES_ACQUISITION).
    fn g1822_ca_small_mail_subsidy(&self) -> i32 {
        match self.phase_num() {
            3..=4 => 20,
            5..=6 => 30,
            7 => 40,
            _ => 0,
        }
    }

    /// The table plays 18xx.games' small mail contracts (the optional rule
    /// `small_mail_one_per_train`, `title::g1822ca::SMALL_MAIL_ONE_PER_TRAIN`).
    fn g1822_ca_small_mail_one_per_train(&self) -> bool {
        self.optional_rules.iter().any(|r| r == crate::title::g1822ca::SMALL_MAIL_ONE_PER_TRAIN)
    }

    /// The mail contracts' subsidy of this run (CA `mail_contract_bonus`
    /// summed), from G1822's large contract bonuses (best first, one per
    /// contract and route, no L / LP: [`Self::g1822_large_mail_bonuses`]).
    /// See [`ca_mail_total`] for the two readings of the small contracts.
    pub(crate) fn g1822_ca_mail_subsidy(&self, c: &str, large: Vec<i32>) -> i32 {
        let owner = crate::entities::EntityId::corporation(c);
        let small_contracts =
            PRIVATE_SMALL_MAIL_CONTRACTS.iter().filter(|p| !self.co_closed(p) && self.co_owner(p) == owner).count();
        ca_mail_total(
            &large,
            small_contracts,
            self.g1822_ca_small_mail_subsidy(),
            self.rnd().routes.len(),
            self.g1822_ca_small_mail_one_per_train(),
        )
    }
}

/// The mail contracts' total of a run of `routes` routes: `large` the large
/// contracts' bonuses (best first, already one per contract and per route),
/// `small_contracts` the small contracts (P24 / P25) the company owns, `rate`
/// the phase's small-contract rate (`small_mail_subsidy`).
///
/// * **As printed** (the default; the user's ruling, 2026-12-19): the card
///   says "Pay phase-based rate ... to the treasury of the company. The
///   company must operate a train to claim the mail income." So once the
///   company has run any train (an L / LP too), every small contract pays
///   the rate: no cap by train count, no competition with the large
///   contracts for a train. Total = the large bonuses + small × rate.
/// * **`one_per_train`** (the optional rule `small_mail_one_per_train`:
///   Ruby's CA `mail_contract_bonus`, which games played on 18xx.games were
///   played under): each contract needs a train of its own -- at most one
///   small contract per route, and when the routes are fewer than the
///   contracts each route takes only the bigger of the next large bonus and
///   the small rate.
pub(crate) fn ca_mail_total(
    large: &[i32],
    small_contracts: usize,
    rate: i32,
    routes: usize,
    one_per_train: bool,
) -> i32 {
    if routes == 0 {
        return 0; // G1822 `routes_subsidy`: no route, no subsidy
    }
    if !one_per_train {
        return large.iter().sum::<i32>() + small_contracts as i32 * rate;
    }
    let all = large.len() + small_contracts;
    if all == 0 {
        return 0;
    }
    let small: Vec<i32> = vec![rate; routes.min(small_contracts)];
    if routes >= all || large.is_empty() || small.is_empty() {
        return large.iter().sum::<i32>() + small.iter().sum::<i32>();
    }
    let (mut li, mut si) = (0usize, 0usize);
    let mut total = 0;
    for _ in 0..routes {
        let l = large.get(li).copied();
        let s = small.get(si).copied();
        if s.unwrap_or(0) > l.unwrap_or(0) {
            si += 1;
            total += s.unwrap_or(0);
        } else {
            li += 1;
            total += l.unwrap_or(0);
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::ca_mail_total;
    use crate::entities::EntityId;
    use crate::game::BaseGame;
    use crate::title::g1822ca::SMALL_MAIL_ONE_PER_TRAIN;

    /// The small mail contracts as printed (the default) and as Ruby pays them (`small_mail_one_per_train`):
    /// (large bonuses, small contracts, rate, routes) -> (as printed, Ruby).
    #[test]
    fn small_mail_as_printed_and_one_per_train() {
        for (large, small, rate, routes, printed, ruby) in [
            // the ruling's examples: 2 Small, 1 train, green -> $40 (Ruby $20)
            (&[][..], 2, 20, 1, 40, 20),
            // 1 Large + 1 Small, 1 train: both (Ruby only the bigger)
            (&[50][..], 1, 20, 1, 70, 50),
            (&[10][..], 1, 30, 1, 40, 30),
            // no route: nothing, either way
            (&[][..], 2, 40, 0, 0, 0),
            (&[][..], 1, 20, 0, 0, 0),
            // as many routes as contracts: the same either way
            (&[][..], 2, 30, 2, 60, 60),
            (&[60][..], 1, 30, 2, 90, 90),
            (&[60, 40][..], 2, 40, 4, 180, 180),
            // fewer routes than contracts (Ruby: each route the bigger of the next large bonus and the rate)
            (&[60, 40][..], 2, 30, 3, 160, 130),
            (&[60][..], 2, 40, 2, 140, 100),
            (&[25][..], 2, 30, 2, 85, 60),
            // a large bonus is one per route already: an L-only run has none, the small contracts still pay
            (&[][..], 1, 20, 3, 20, 20),
            // no small contract: the large bonuses alone
            (&[45, 30][..], 0, 40, 2, 75, 75),
            (&[][..], 0, 40, 2, 0, 0),
        ] {
            let args = format!("large {large:?} small {small} rate {rate} routes {routes}");
            assert_eq!(ca_mail_total(large, small, rate, routes, false), printed, "as printed: {args}");
            assert_eq!(ca_mail_total(large, small, rate, routes, true), ruby, "one per train: {args}");
        }
    }

    /// The subsidy of a run in a game: a major holding both small contracts runs one L in green (phase 4), then
    /// in grey (phase 7): every contract pays as printed; with the optional rule one, as Ruby pays.
    #[test]
    fn small_mail_subsidy_in_a_game() {
        for (rules, green, grey) in [(&[][..], 40, 80), (&[SMALL_MAIL_ONE_PER_TRAIN][..], 20, 40)] {
            let mut g = crate::g1822::fuzz::new_game_titled("1822CA", 4, 1, rules);
            let c = g.corporations.iter().find(|c| !g.is_minor(&c.id)).unwrap().id.clone();
            for p in super::PRIVATE_SMALL_MAIL_CONTRACTS {
                let i = g.co_idx(p).unwrap();
                g.companies[i].owner = EntityId::corporation(&c);
            }
            assert_eq!(g.g1822_routes_subsidy(&c), 0, "{rules:?}: no route, no subsidy");
            g.rndm().routes = vec![crate::g1822::RunRoute {
                train_id: "L-0".into(),
                revenue: 20,
                subsidy: 0,
                connections: vec![],
                hexes: vec![],
                nodes: vec![],
            }];
            g.phase.name = "4".into();
            assert_eq!(g.g1822_routes_subsidy(&c), green, "{rules:?}: green");
            g.phase.name = "7".into();
            assert_eq!(g.g1822_routes_subsidy(&c), grey, "{rules:?}: grey");
            // a closed contract pays nothing
            let i = g.co_idx("P25").unwrap();
            g.companies[i].closed = true;
            assert_eq!(g.g1822_routes_subsidy(&c), 40, "{rules:?}: P25 closed");
        }
    }

    /// The rule is the title's (the constructors accept it for 1822CA alone).
    #[test]
    fn small_mail_rule_is_ca_only() {
        use crate::title::resolve;
        assert_eq!(resolve("1822CA").optional_rules(), &[SMALL_MAIL_ONE_PER_TRAIN]);
        for t in ["1822", "1822PNW", "1822MX"] {
            assert!(!resolve(t).optional_rules().contains(&SMALL_MAIL_ONE_PER_TRAIN), "{t}");
        }
    }

    /// `attach_grain_train` appends "-G" after a P and "G" otherwise; a name
    /// left on and attached again gets a second suffix.
    #[test]
    fn grain_suffixes_come_off() {
        for (name, base) in [
            ("LP-G", "LP"),
            ("2P-G", "2P"),
            ("5P-G", "5P"),
            ("LG", "L"),
            ("3G", "3"),
            ("LP-GG", "LP"),
            ("LGG", "L"),
            ("G", "G"),
            ("LP", "LP"),
            ("P", "P"),
            ("3+6", "3+6"),
            ("E", "E"),
        ] {
            assert_eq!(BaseGame::g1822_ca_ungrained(name), base, "{name}");
        }
    }

    /// The card type under both attachments' suffixes, in either order.
    #[test]
    fn base_type_takes_both_suffixes_off() {
        for (name, base) in [
            ("5P+10", "5P"),
            ("3+6", "3"),
            ("7+14", "7"),
            ("5P+10+10", "5P"),
            ("5P+10G", "5P"),
            ("5P-G+10", "5P"),
            ("3G+6", "3"),
            ("LP-G", "LP"),
            ("LG", "L"),
            ("P+", "P+"),
            ("2P+", "2P+"),
            ("5P", "5P"),
            ("G", "G"),
            ("E", "E"),
        ] {
            assert_eq!(BaseGame::g1822_ca_base_type(name), base, "{name}");
        }
    }

    /// A pullman name left on a train (not the Route step's attached one):
    /// discarding it is refused, as for a left-over grain name (Ruby raises
    /// at the pool's next price); the attached train is no left-over.
    #[test]
    fn a_left_over_pullman_name_is_not_discarded() {
        let mut g = crate::g1822::fuzz::new_game_titled("1822CA", 4, 1, &[]);
        let c = g.corporations.iter().find(|c| !g.is_minor(&c.id)).unwrap().id.clone();
        let ci = g.ci(&c);
        let mut t = g.depot.trains.iter().find(|t| t.name == "3").unwrap().clone();
        t.name = "3+6".into();
        let id = t.id.clone();
        g.depot.trains.retain(|d| d.id != id);
        g.corporations[ci].trains.push(t);
        assert!(g.g1822_ca_left_pullman_name(&g.corporations[ci].trains[0]));
        let e = g.g1822_process_discard_train(&c, &id).unwrap_err();
        assert!(e.message.contains("pullman"), "{}", e.message);
        g.rndm().pullman_train = Some(id.clone());
        assert!(!g.g1822_ca_left_pullman_name(&g.corporations[ci].trains[0]));
        assert!(!g.g1822_ca_left_grain_name(&g.corporations[ci].trains[0]));
    }
}
