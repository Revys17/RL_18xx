//! PyO3 surface for 1817-family games: inspection for the replay harness,
//! the setup check (tests/test_g1817_setup.py) and the Ruby diff rig
//! (scripts/ruby_diff.py's 1817 arm). `g1817_snapshot` is the JSON the
//! Rust side of those compares, in the shape scripts/g1817_ruby_setup.rb
//! writes for Ruby.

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
    /// The snapshot as a JSON value (see `g1817_snapshot`).
    pub(crate) fn g1817_snapshot_value(&self) -> Option<Value> {
        let st = self.g1817.as_deref()?;
        let r = &st.round;
        let active = self.g1817_active_step();
        let step = active.map(|i| r.steps[i].ruby_name());
        let ent = active.and_then(|i| self.g1817_step_current_entity(i)).map(|e| match e {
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
            .map(|p| json!({"id": p.id, "cash": p.cash, "bankrupt": p.bankrupt, "passed": self.g1817_player_passed(p.id)}))
            .collect();
        let companies: Vec<Value> = st
            .companies
            .iter()
            .map(|sym| match self.g1817_co_idx(sym) {
                Some(i) => {
                    let c = &self.companies[i];
                    json!({"sym": sym, "value": c.value, "owner": owner(&c.owner), "closed": c.closed})
                }
                None => json!({"sym": sym, "missing": true}),
            })
            .collect();
        let mut corps = Map::new();
        let mut corp_tokens = Map::new();
        let mut corp_owner = Map::new();
        for c in &self.corporations {
            let cs = st.corps.get(&c.sym).cloned().unwrap_or_default();
            // each token: "<hex>-<city index>" where it stands, or null
            let tokens: Vec<Value> = c
                .tokens
                .iter()
                .map(|t| {
                    if !t.used || t.city_hex_id.is_empty() {
                        return Value::Null;
                    }
                    let ci = self.hex_idx.get(t.city_hex_id.as_str()).and_then(|&hi| {
                        self.hexes[hi]
                            .tile
                            .cities
                            .iter()
                            .position(|city| city.tokens.iter().flatten().any(|x| x.corporation_id == c.sym))
                    });
                    json!(format!("{}-{}", t.city_hex_id, ci.unwrap_or(0)))
                })
                .collect();
            let shares: Vec<Value> = st
                .shares
                .of_corp(&c.sym)
                .into_iter()
                .map(|i| {
                    let s = &st.shares.all[i];
                    json!([s.id(), s.percent, s.owner.0, s.president])
                })
                .collect();
            corp_tokens.insert(c.sym.clone(), json!(tokens));
            corp_owner.insert(c.sym.clone(), owner(&cs.owner));
            corps.insert(
                c.sym.clone(),
                json!({
                    "p": self.g1817_price(&c.sym),
                    "cash": c.cash,
                    "fl": c.floated,
                    "ipoed": cs.ipoed,
                    "closed": c.closed,
                    "total_shares": st.shares.total_shares(&c.sym),
                    "max_own": cs.max_ownership_percent,
                    "tokens": c.tokens.len(),
                    "loans": cs.loans.len(),
                    "tr": c.trains.iter().map(|t| t.name.clone()).collect::<Vec<_>>(),
                    "shares": shares,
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
        let a = &r.auction;
        let auction = json!({
            "companies": a.companies,
            "tiered": a.tiered,
            "seed_money": a.seed_money,
            "auctioning": a.auctioning,
            "bids": a.auctioning.as_ref().and_then(|c| a.bids.get(c)).map(|b| b.iter().map(|x| json!([x.player, x.price])).collect::<Vec<_>>()),
            "active_bidders": a.active_bidders,
            "biddable": a.companies.iter().filter(|c| self.g1817_auction_may_bid(c)).collect::<Vec<_>>(),
        });
        // The map as built: per hex (map.rb order) its tile's colour, cities
        // (slots, revenue), towns, offboards, paths, label, terrain upgrades,
        // neighbours and impassable edges.
        let map: Vec<Value> = self
            .hexes
            .iter()
            .map(|h| {
                let t = &h.tile;
                // a blue hex is held as red (no blue TileColor; see g1817_setup)
                let map_color = self.g1817_hex_map_color(&h.id);
                let color = match (map_color, t.color) {
                    ("blue", crate::tiles::TileColor::Red) => "blue".to_string(),
                    _ => format!("{:?}", t.color).to_lowercase(),
                };
                // revenues in yellow (Ruby `revenue[:yellow]`): a preprinted
                // tile's phased revenue is read from its DSL
                let preprinted = t.name == h.id;
                let rev = |kind: &str, n: usize, shared: i32| -> i32 {
                    if preprinted {
                        self.g1817_dsl_revenue(&h.id, kind, n, "yellow").unwrap_or(shared)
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
        Some(json!({
            "map": map,
            "round": r.kind.ruby_name(),
            "round_num": r.round_num,
            "step": step,
            "ent": ent,
            "turn": self.turn,
            "phase": self.phase.name,
            "operating_rounds": st.operating_rounds,
            "players": players,
            "order": self.players.iter().map(|p| p.id).collect::<Vec<_>>(),
            "corp_tokens": Value::Object(corp_tokens),
            "corp_owner": Value::Object(corp_owner),
            "stock": json!({
                "auctioning": r.stock.auctioning,
                "bids": r.stock.bids.iter().map(|x| json!([x.player, x.price])).collect::<Vec<_>>(),
                "active_bidders": r.stock.active_bidders,
                "winning_bid": r.stock.winning_bid.as_ref().map(|w| json!([w.player, w.corp, w.price])),
                "pending_tokens": r.stock.pending_tokens.iter().map(|p| json!([p.corp, p.hexes])).collect::<Vec<_>>(),
            }),
            "bank": self.bank.cash,
            "cert_limit": self.cert_limit,
            "companies": companies,
            "pittsburgh_private": st.pittsburgh_private,
            "auction": auction,
            "corps": Value::Object(corps),
            "shares_order": st.shares.all.iter().map(|s| s.id()).collect::<Vec<_>>(),
            "market": market,
            "par_prices": par_prices,
            "loans": {
                "available": st.loans.len(),
                "total": st.total_loans,
                "future_rate": self.g1817_future_interest_rate(),
                "rate": self.g1817_interest_rate(),
            },
            "depot": self.depot.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
            // the operating round's fields (scripts/ruby_dump.rb's 1817 arm):
            // the laid tiles, the assignments, the trains by id, the depot's
            // head and discards
            "tiles": self
                .hexes
                .iter()
                .filter(|h| super::track::tile_laid(&h.tile))
                .map(|h| (h.id.clone(), json!(format!("{}@{}", h.tile.name, h.tile.rotation))))
                .collect::<Map<String, Value>>(),
            "assigned": st
                .assignments
                .iter()
                .filter(|(_, v)| !v.is_empty())
                .map(|(h, v)| {
                    let mut v = v.clone();
                    v.sort();
                    (h.clone(), json!(v))
                })
                .collect::<Map<String, Value>>(),
            "train_ids": self
                .corporations
                .iter()
                .map(|c| (c.sym.clone(), json!(c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>())))
                .collect::<Map<String, Value>>(),
            "depot_head": self
                .depot
                .trains
                .iter()
                .take(3)
                .map(|t| t.id.clone())
                .chain(self.depot.discarded.iter().map(|t| format!("d:{}", t.id)))
                .collect::<Vec<_>>(),
            "finished": self.finished,
            "game_end_reason": st.game_end_reason,
        }))
    }
}

#[pymethods]
impl BaseGame {
    /// A JSON snapshot of a 1817-family game: round, step, acting entity,
    /// players (in Ruby's `@players` order), the bank, the companies (Ruby's
    /// `@companies` order), the auction's lots and pyramid, every
    /// corporation with its certificates, `@_shares`' order, the market,
    /// the loans and interest, the depot.
    pub(crate) fn g1817_snapshot(&self) -> PyResult<String> {
        match self.g1817_snapshot_value() {
            Some(v) => Ok(v.to_string()),
            None => Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1817-family game")),
        }
    }

    /// The legal action types for the acting entity.
    fn g1817_legal_types(&self) -> Vec<String> {
        if self.g1817.is_none() {
            return vec![];
        }
        self.g1817_action_types()
    }

    /// The player who decides the current move: a player entity itself, a
    /// corporation's president, a company's owner (or its corporation's
    /// president). None when nobody acts.
    fn g1817_acting_player(&self) -> Option<u32> {
        self.g1817.as_ref()?;
        let bi = self.g1817_active_step()?;
        self.g1817_ent_player(&self.g1817_step_current_entity(bi)?)
    }

    /// The legal moves (`g1817::legal`) as JSON: a list of `{"wire": <the
    /// 18xx.games action dict>, "range": [lo, hi, step] | null}`; a ranged
    /// move's dict holds `lo` in its `price`. `policy`: None = the title's
    /// cross-player policy, "rules" = every move the rules allow,
    /// "restricted" = none across players.
    #[pyo3(signature = (policy=None))]
    pub(crate) fn g1817_legal_moves_json(&mut self, policy: Option<&str>) -> PyResult<String> {
        if self.g1817.is_none() {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1817-family game"));
        }
        let policy = match policy {
            None | Some("title") => self.title_def().generator_cross_player(),
            Some("rules") => crate::title::CrossPlayerPolicy::RULES,
            Some("restricted") => crate::title::CrossPlayerPolicy::RESTRICTED,
            Some(p) => return Err(crate::pyerr::exceptions::PyValueError::new_err(format!("unknown policy {p:?}"))),
        };
        let moves = self.g1817_legal_moves_with(policy);
        let out: Vec<Value> = moves
            .iter()
            .map(|m| json!({"wire": self.g1817_move_wire(m), "range": m.price.map(|r| vec![r.lo, r.hi, r.step])}))
            .collect();
        Ok(Value::Array(out).to_string())
    }

    /// The moves another player than the acting one may make now
    /// (`g1817::legal::g1817_out_of_turn_moves_with`) as JSON: a list of
    /// `{"player": <id>, "wire": ..., "range": ...}` in the shape of
    /// `g1817_legal_moves_json`, under the same `policy` argument.
    #[pyo3(signature = (policy=None))]
    pub(crate) fn g1817_out_of_turn_moves_json(&mut self, policy: Option<&str>) -> PyResult<String> {
        if self.g1817.is_none() {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1817-family game"));
        }
        let policy = match policy {
            None | Some("title") => self.title_def().generator_cross_player(),
            Some("rules") => crate::title::CrossPlayerPolicy::RULES,
            Some("restricted") => crate::title::CrossPlayerPolicy::RESTRICTED,
            Some(p) => return Err(crate::pyerr::exceptions::PyValueError::new_err(format!("unknown policy {p:?}"))),
        };
        let moves = self.g1817_out_of_turn_moves_with(policy);
        let out: Vec<Value> = moves
            .iter()
            .map(|(pid, m)| {
                json!({"player": pid, "wire": self.g1817_move_wire(m), "range": m.price.map(|r| vec![r.lo, r.hi, r.step])})
            })
            .collect();
        Ok(Value::Array(out).to_string())
    }

    /// The generator status of (step, action type): "generated",
    /// "replay_only: <why>" or "not_ported".
    #[staticmethod]
    fn g1817_generator_status(step: &str, action_type: &str) -> PyResult<String> {
        let Some(st) = super::Step::ALL.iter().copied().find(|s| s.ruby_name() == step) else {
            return Err(crate::pyerr::exceptions::PyValueError::new_err(format!("unknown step {step:?}")));
        };
        Ok(match super::legal::g1817_generator_status(st, action_type) {
            super::legal::GenStatus::Generated => "generated".to_string(),
            super::legal::GenStatus::ReplayOnly(why) => format!("replay_only: {why}"),
            super::legal::GenStatus::NotPorted => "not_ported".to_string(),
        })
    }

    /// Whether the live state is one where Ruby cannot go on (a dead end
    /// the engine resolves by the printed rules). None: the engine refuses
    /// the actions that lead Ruby into its dead ends (a new IPO with no open
    /// city, an acquisition bid on another corporation than the one up), so
    /// its games never reach one.
    fn g1817_ruby_dead_end(&self) -> bool {
        false
    }

    /// `home_token_locations(corporation)`: the hexes with a city the
    /// corporation could token for free (a new IPO needs one).
    fn g1817_home_token_hexes(&self, corp: &str) -> Vec<String> {
        if self.g1817.is_none() {
            return Vec::new();
        }
        self.g1817_home_token_locations(corp)
    }

    /// Whether the live round is one whose steps are not ported yet (the
    /// generator's walks stop there).
    fn g1817_round_ported(&self) -> bool {
        self.g1817
            .as_ref()
            .map_or(false, |_| {
                matches!(
                    self.r17().kind,
                    super::RoundKind::Auction | super::RoundKind::Stock | super::RoundKind::Operating | super::RoundKind::Merger | super::RoundKind::Acquisition
                )
            })
    }

    /// The auto-router's best run for `corp`'s unoperated trains:
    /// (total, the routes as 18xx.games route dicts in JSON, exact).
    fn g1817_router_best(&self, corp: &str) -> PyResult<(i32, String, bool)> {
        if self.g1817.is_none() || !self.corp_idx.contains_key(corp) {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1817 corporation"));
        }
        let run = self.g1817_auto_routes(corp);
        let routes: Vec<Value> = run
            .routes
            .iter()
            .map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes, "revenue": r.revenue}))
            .collect();
        Ok((run.revenue, Value::Array(routes).to_string(), run.exact))
    }

    /// The engine's price of recorded routes (their `revenue` ignored):
    /// Ruby's `Route#revenue` from the `connections`, per route.
    fn g1817_price_routes(&self, corp: &str, routes_json: &str) -> PyResult<Vec<i32>> {
        if self.g1817.is_none() || !self.corp_idx.contains_key(corp) {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1817 corporation"));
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
    fn g1817_player_values(&self) -> Vec<(u32, i32)> {
        if self.g1817.is_none() {
            return vec![];
        }
        self.players.iter().map(|p| (p.id, self.g1817_player_value(p.id))).collect()
    }
}

impl BaseGame {
    /// The president of a 1817 corporation: the holder of its president's
    /// certificate, when a player holds it.
    pub(crate) fn g1817_president(&self, corp: &str) -> Option<u32> {
        self.g1817_corp_owner(corp).player_id()
    }
}
