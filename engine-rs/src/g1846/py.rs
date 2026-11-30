//! PyO3 surface for 1846-family games: inspection for the replay harness,
//! the setup check (tests/test_g1846_setup.py, scripts/g1846_setup_check.py)
//! and the Ruby diff rig (scripts/ruby_diff.py's 1846 arm).
//! `g1846_snapshot` is the JSON the Rust side of those compares, in the
//! shape scripts/g1846_ruby_setup.rb writes for Ruby.
//!
//! The snapshot holds the whole state, the draft's hidden parts included
//! (the deck's order, every player's picks): the engine keeps them all
//! (docs §8.8 R14: the site's views hide what Ruby hides).

#[cfg(not(feature = "python"))]
#[allow(unused_imports)]
use crate::pyerr::{PyErr, PyResult};
#[cfg(not(feature = "python"))]
#[allow(unused_imports)]
use pyo3_noop::{pyclass, pymethods};
#[cfg(feature = "python")]
use pyo3::prelude::*;

use serde_json::{json, Map, Value};

use crate::entities::EntityId;
use crate::game::BaseGame;

use super::Ent;

impl BaseGame {
    /// The location of a placed token: "<hex>-<city index>", or null.
    fn g1846_token_loc(&self, corp: &str, t: &crate::entities::Token) -> Value {
        if !t.used || t.city_hex_id.is_empty() {
            return Value::Null;
        }
        let ci = self.hex_idx.get(t.city_hex_id.as_str()).and_then(|&hi| {
            self.hexes[hi].tile.cities.iter().position(|city| city.tokens.iter().flatten().any(|x| x.corporation_id == corp))
        });
        json!(format!("{}-{}", t.city_hex_id, ci.unwrap_or(0)))
    }

    /// The snapshot as a JSON value (see `g1846_snapshot`).
    pub(crate) fn g1846_snapshot_value(&self) -> Option<Value> {
        let st = self.g1846.as_deref()?;
        let r = &st.round;
        let active = self.g1846_active_step();
        let step = active.map(|i| r.steps[i].ruby_name());
        let ent = active.and_then(|i| self.g1846_step_current_entity(i)).map(|e| match e {
            Ent::Player(p) => format!("player:{p}"),
            Ent::Corp(c) | Ent::Company(c) => c,
        });
        let owner = |o: &EntityId| -> Value {
            if o.is_none() {
                Value::Null
            } else {
                json!(o.0)
            }
        };
        let players: Vec<Value> = self
            .players
            .iter()
            .map(|p| json!({"id": p.id, "cash": p.cash, "bankrupt": p.bankrupt, "passed": self.g1846_player_passed(p.id)}))
            .collect();
        let companies: Vec<Value> = st
            .companies
            .iter()
            .map(|sym| match self.g1846_co_idx(sym) {
                Some(i) => {
                    let c = &self.companies[i];
                    json!({"sym": sym, "value": c.value, "min_bid": self.g1846_min_bid(sym), "owner": owner(&c.owner),
                           "closed": c.closed})
                }
                None => json!({"sym": sym, "missing": true}),
            })
            .collect();
        let fam = self.fam46();
        let mut corps = Map::new();
        for sym in &st.corporations {
            let c = &self.corporations[self.g1846_ci(sym)];
            let cs = st.corps.get(sym).cloned().unwrap_or_default();
            let shares: Vec<Value> = st
                .shares
                .of_corp(sym)
                .into_iter()
                .map(|i| {
                    let s = &st.shares.all[i];
                    json!([s.id(), s.percent, s.owner.0, s.president])
                })
                .collect();
            let abilities: Vec<&str> = fam
                .corporation_abilities_of(sym)
                .iter()
                .enumerate()
                .filter(|(i, _)| !st.removed_abilities.iter().any(|(e, j)| e == sym && j == i))
                .map(|(_, a)| a.kind)
                .collect();
            corps.insert(
                sym.clone(),
                json!({
                    "p": self.g1846_price(sym),
                    "cash": c.cash,
                    "fl": c.floated,
                    "ipoed": cs.ipoed,
                    "closed": c.closed,
                    "owner": owner(&cs.owner),
                    "tokens": c.tokens.iter().map(|t| self.g1846_token_loc(sym, t)).collect::<Vec<_>>(),
                    "token_prices": c.tokens.iter().map(|t| t.price).collect::<Vec<_>>(),
                    "tr": c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
                    "shares": shares,
                    "abilities": abilities,
                    // Ruby `share_holders` (insertion order, zero entries kept)
                    "holders": st.shares.holders.get(sym).map(|h| h.iter().map(|(o, p)| json!([o.0, p])).collect::<Vec<_>>())
                        .unwrap_or_default(),
                    // [price, the place in the cell's stack]
                    "cell": cs.price.map(|at| json!([st.market.cell(at).map_or(0, |c| c.price), st.market.arrival_index(sym, at)])),
                }),
            );
        }
        let mut removed_corps = Map::new();
        for sym in st.removals.iter().filter(|s| self.corp_idx.contains_key(s.as_str())) {
            let c = &self.corporations[self.g1846_ci(sym)];
            let abilities: Vec<&str> = fam
                .corporation_abilities_of(sym)
                .iter()
                .enumerate()
                .filter(|(i, _)| !st.removed_abilities.iter().any(|(e, j)| e == sym && j == i))
                .map(|(_, a)| a.kind)
                .collect();
            removed_corps.insert(
                sym.clone(),
                json!({"tokens": c.tokens.iter().map(|t| self.g1846_token_loc(sym, t)).collect::<Vec<_>>(),
                       "abilities": abilities}),
            );
        }
        let mut minors = Map::new();
        for sym in &st.minors {
            let c = &self.corporations[self.g1846_ci(sym)];
            minors.insert(
                sym.clone(),
                json!({
                    "owner": if c.owner_id.is_none() { Value::Null } else { json!(c.owner_id.0) },
                    "cash": c.cash,
                    "fl": c.floated,
                    "closed": c.closed,
                    "tr": c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
                    "tokens": c.tokens.iter().map(|t| self.g1846_token_loc(sym, t)).collect::<Vec<_>>(),
                }),
            );
        }
        let market: Vec<Value> = st
            .market
            .cells()
            .map(|c| json!([c.price, c.types.iter().map(|t| t.name()).collect::<Vec<_>>(), c.corporations]))
            .collect();
        let par_prices: Vec<i32> =
            st.market.par_prices.iter().filter_map(|&at| st.market.cell(at).map(|c| c.price)).collect();
        // Every city's slots (tokens by corporation, null for an empty slot)
        // and reservations, for the hexes that have any.
        let mut city_tokens = Map::new();
        for h in &self.hexes {
            let cities: Vec<Vec<Value>> = h
                .tile
                .cities
                .iter()
                .map(|c| c.tokens.iter().map(|t| t.as_ref().map_or(Value::Null, |t| json!(t.corporation_id))).collect())
                .collect();
            if cities.iter().flatten().any(|v| !v.is_null()) {
                city_tokens.insert(h.id.clone(), json!(cities));
            }
        }
        let reservations: Map<String, Value> = st
            .city_reservations
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        let tile_reservations: Map<String, Value> = st
            .tile_reservations
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        let icons: Map<String, Value> = st.icons.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        // The map as built: per hex (map.rb order) its tile's colour, cities
        // (slots, revenue), towns, offboards, paths, label, terrain upgrades,
        // neighbours and impassable edges.
        let map: Vec<Value> = self
            .hexes
            .iter()
            .map(|h| {
                let t = &h.tile;
                // a blue hex is held as red (no blue TileColor; see g1846_setup)
                let map_color = self.g1846_hex_map_color(&h.id);
                let color = match (map_color, t.color) {
                    ("blue", crate::tiles::TileColor::Red) => "blue".to_string(),
                    _ => format!("{:?}", t.color).to_lowercase(),
                };
                // revenues in yellow (Ruby `revenue[:yellow]`): a preprinted
                // tile's phased revenue is read from its DSL
                let preprinted = t.name == h.id;
                let rev = |kind: &str, n: usize, shared: i32| -> i32 {
                    if preprinted {
                        self.g1846_dsl_revenue(&h.id, kind, n, "yellow").unwrap_or(shared)
                    } else {
                        shared
                    }
                };
                let cities: Vec<Value> =
                    t.cities.iter().enumerate().map(|(n, c)| json!([c.slots, rev("city", n, c.revenue)])).collect();
                let towns: Vec<i32> = t.towns.iter().enumerate().map(|(n, x)| rev("town", n, x.revenue)).collect();
                let offboards: Vec<i32> =
                    t.offboards.iter().enumerate().map(|(n, o)| rev("offboard", n, o.revenue)).collect();
                let ups: Vec<Value> = t.upgrades.iter().map(|u| json!([u.cost, [u.terrain.clone()]])).collect();
                let mut nb: Vec<(u8, String)> = self
                    .hex_adjacency
                    .get(&h.id)
                    .map(|m| m.iter().map(|(d, n)| (*d, n.clone())).collect())
                    .unwrap_or_default();
                nb.sort();
                let walls = self.walls.get(&h.id).cloned().unwrap_or_default();
                json!([h.id, color, cities, towns, offboards, t.paths.len(), t.label, ups, nb, walls])
            })
            .collect();
        let d = &r.draft;
        Some(json!({
            "map": map,
            "round": r.kind.ruby_name(),
            "round_num": r.round_num,
            "step": step,
            "ent": ent,
            "turn": self.turn,
            "phase": self.phase.name,
            "operating_rounds": st.operating_rounds,
            "round_counter": st.round_counter,
            "players": players,
            "order": self.players.iter().map(|p| p.id).collect::<Vec<_>>(),
            "bank": self.bank.cash,
            "bank_broken": self.bank_broken,
            "cert_limit": self.cert_limit,
            "companies": companies,
            "player_companies": st.player_companies.iter().map(|(p, v)| (p.to_string(), json!(v))).collect::<Map<String, Value>>(),
            "draft": {
                "deck": d.companies,
                "choices": d.choices.iter().map(|(p, v)| json!([p, v])).collect::<Vec<_>>(),
                "draw_size": d.draw_size,
            },
            "removals": st.removals,
            "removal_log": st.removal_log,
            "corporations": st.corporations,
            "corps": Value::Object(corps),
            "removed_corps": Value::Object(removed_corps),
            "minors": Value::Object(minors),
            "shares_order": st.shares.all.iter().map(|s| s.id()).collect::<Vec<_>>(),
            "market": market,
            "par_prices": par_prices,
            "depot": self.depot.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
            // Ruby's `upcoming.first(3)` + the discards ("d:<id>")
            "depot_head": self.depot.trains.iter().take(3).map(|t| t.id.clone())
                .chain(self.depot.discarded.iter().map(|t| format!("d:{}", t.id))).collect::<Vec<_>>(),
            // the laid tiles ("<name>@<rotation>") and the assignments (hexes',
            // and "corp:<sym>" for corporations' and minors')
            "tiles": self.hexes.iter().filter(|h| super::track::tile_laid(&h.tile))
                .map(|h| (h.id.clone(), json!(format!("{}@{}", h.tile.name, h.tile.rotation)))).collect::<Map<String, Value>>(),
            "assigned": st.hex_assign.iter().filter(|(_, v)| !v.is_empty())
                .map(|(k, v)| { let mut v = v.clone(); v.sort(); (k.clone(), json!(v)) })
                .chain(st.corp_assign.iter().filter(|(k, v)| !v.is_empty() && (st.corporations.contains(k) || st.minors.contains(k)))
                    .map(|(k, v)| { let mut v = v.clone(); v.sort(); (format!("corp:{k}"), json!(v)) }))
                .collect::<Map<String, Value>>(),
            "unbuyable_trains": st.unbuyable_trains,
            "city_tokens": Value::Object(city_tokens),
            "reservations": Value::Object(reservations),
            "tile_reservations": Value::Object(tile_reservations),
            "icons": Value::Object(icons),
            "rand": st.rng.state,
            "finished": self.finished,
            "game_end_reason": st.game_end_reason,
        }))
    }
}

#[pymethods]
impl BaseGame {
    /// A JSON snapshot of a 1846-family game: round, step, acting entity,
    /// players (in Ruby's `@players` order), the bank, the cert limit, the
    /// companies (Ruby's `@companies` order) with their prices, the draft's
    /// deck and picks, the removals, every corporation with its
    /// certificates, the minors, the market, the depot, the cities' tokens
    /// and reservations, the icons, Ruby's RNG state, the map.
    pub(crate) fn g1846_snapshot(&self) -> PyResult<String> {
        match self.g1846_snapshot_value() {
            Some(v) => Ok(v.to_string()),
            None => Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1846-family game")),
        }
    }

    /// The legal action types for the acting entity.
    fn g1846_legal_types(&self) -> Vec<String> {
        if self.g1846.is_none() {
            return vec![];
        }
        self.g1846_action_types()
    }

    /// The player who decides the current move (a player entity itself, a
    /// minor's or corporation's owner). None when nobody acts.
    fn g1846_acting_player(&self) -> Option<u32> {
        self.g1846.as_ref()?;
        let bi = self.g1846_active_step()?;
        match self.g1846_step_current_entity(bi)? {
            Ent::Player(p) => Some(p),
            Ent::Corp(c) => {
                let cs = self.g46().corps.get(&c).map(|s| s.owner.clone());
                cs.and_then(|o| o.player_id())
                    .or_else(|| self.corp_idx.get(&c).and_then(|&i| self.corporations[i].owner_id.player_id()))
            }
            // a company's owner, or its corporation's president (a pair of
            // company lays); None for a receivership corporation (any player
            // may post its run; the site posts the router's)
            Ent::Company(c) => self.g1846_co_idx(&c).and_then(|i| {
                let o = &self.companies[i].owner;
                o.player_id().or_else(|| o.corp_sym().and_then(|corp| self.g1846_corp_owner(corp).player_id()))
            }),
        }
    }

    /// The companies the acting player is offered in the draft (the top
    /// `players + 2` cards; empty outside the draft). The site shows these
    /// to the chooser only.
    fn g1846_draft_offer(&self) -> Vec<String> {
        if self.g1846.is_none() || self.r46().kind != super::RoundKind::Draft || self.g1846_draft_finished() {
            return Vec::new();
        }
        self.g1846_draft_available()
    }

    /// The legal moves (`g1846::legal`) as JSON: a list of `{"wire": <the
    /// 18xx.games action dict>, "range": [lo, hi, step] | null}`. `policy`:
    /// None or "title" = the title's cross-player policy (RESTRICTED),
    /// "rules" = Ruby's set, "restricted".
    #[pyo3(signature = (policy=None))]
    pub(crate) fn g1846_legal_moves_json(&mut self, policy: Option<&str>) -> PyResult<String> {
        if self.g1846.is_none() {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1846-family game"));
        }
        let policy = match policy {
            None | Some("title") => self.title_def().generator_cross_player(),
            Some("rules") => crate::title::CrossPlayerPolicy::RULES,
            Some("restricted") => crate::title::CrossPlayerPolicy::RESTRICTED,
            Some(p) => return Err(crate::pyerr::exceptions::PyValueError::new_err(format!("unknown policy {p:?}"))),
        };
        let moves = self.g1846_legal_moves_with(policy);
        let out: Vec<Value> = moves
            .iter()
            .map(|m| json!({"wire": self.g1846_move_wire(m), "range": m.price.map(|r| vec![r.lo, r.hi, r.step])}))
            .collect();
        Ok(Value::Array(out).to_string())
    }

    /// The generator status of (step, action type): "generated",
    /// "replay_only: <why>" or "not_ported".
    #[staticmethod]
    fn g1846_generator_status(step: &str, action_type: &str) -> PyResult<String> {
        let Some(st) = super::Step::ALL.iter().copied().find(|s| s.ruby_name() == step) else {
            return Err(crate::pyerr::exceptions::PyValueError::new_err(format!("unknown step {step:?}")));
        };
        Ok(match super::legal::g1846_generator_status(st, action_type) {
            super::legal::GenStatus::Generated => "generated".to_string(),
            super::legal::GenStatus::ReplayOnly(why) => format!("replay_only: {why}"),
            super::legal::GenStatus::NotPorted => "not_ported".to_string(),
        })
    }

    /// Whether the live round's steps are ported (the draft and the stock
    /// round; the operating round's stage comes later).
    #[pyo3(name = "g1846_round_ported")]
    fn g1846_round_ported_py(&self) -> bool {
        self.g1846_round_ported()
    }

    /// Where the game left Ruby (a dead end the engine went on from by the
    /// printed rules), None while Ruby can follow it: the port log lists the
    /// cases (the stock round: a corporation closing in it can leave Ruby's
    /// round with no active step). The draft's overspend Ruby raises on is
    /// refused (and never generated), so it never gets here.
    fn g1846_ruby_dead_end(&self) -> Option<String> {
        self.g1846.as_ref()?.ruby_dead_end.clone()
    }

    /// The router's best run for `corp` (a corporation or a minor): (its
    /// revenue, the routes as JSON with their revenues, whether it is proven
    /// best).
    fn g1846_router_best(&self, corp: &str) -> PyResult<(i32, String, bool)> {
        if self.g1846.is_none() || !self.corp_idx.contains_key(corp) {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1846 corporation"));
        }
        let run = self.g1846_auto_routes(corp);
        let routes: Vec<Value> = run
            .routes
            .iter()
            .map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes, "revenue": r.revenue}))
            .collect();
        Ok((run.revenue, Value::Array(routes).to_string(), run.exact))
    }

    /// The engine's price of recorded routes (their `revenue` ignored):
    /// Ruby's `Route#revenue` from the `connections`, per route.
    fn g1846_price_routes(&self, corp: &str, routes_json: &str) -> PyResult<Vec<i32>> {
        if self.g1846.is_none() || !self.corp_idx.contains_key(corp) {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1846 corporation"));
        }
        let v: Value = serde_json::from_str(routes_json)
            .map_err(|e| crate::pyerr::exceptions::PyValueError::new_err(format!("bad routes json: {e}")))?;
        let strs = |x: &Value| -> Vec<String> {
            x.as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default()
        };
        let routes: Vec<crate::actions::RouteData> = v
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|r| crate::actions::RouteData {
                        train_name: r["train"].as_str().unwrap_or("").to_string(),
                        hexes: strs(&r["hexes"]),
                        revenue: None,
                        connections: r["connections"].as_array().map(|c| c.iter().map(strs).collect()).unwrap_or_default(),
                        nodes: strs(&r["nodes"]),
                    })
                    .collect()
            })
            .unwrap_or_default();
        super::route::price_recorded(self, corp, &routes).map_err(|e| crate::pyerr::exceptions::PyValueError::new_err(e.message))
    }

    /// Player value (Ruby `Player#value`) by player id.
    fn g1846_player_values(&self) -> Vec<(u32, i32)> {
        if self.g1846.is_none() {
            return vec![];
        }
        self.players.iter().map(|p| (p.id, self.g1846_player_value(p.id))).collect()
    }
}
