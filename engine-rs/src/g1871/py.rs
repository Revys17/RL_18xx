//! PyO3 surface for 1871 games: inspection for the replay harness, the setup
//! check (tests/test_g1871_setup.py, scripts/g1871_setup_check.py) and the
//! Ruby diff rig (scripts/ruby_diff.py's 1871 arm). `g1871_snapshot` is the
//! JSON the Rust side of those compares, in the shape
//! scripts/g1871_ruby_setup.rb writes for Ruby. Players are keyed by their
//! engine id (the harness seats players 1..N, the recorded order), the Union
//! Bank as -1 ("player:-1").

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
use crate::title::g1871_data as data;

use super::shares::ub_id;
use super::Ent;

fn owner_v(o: &EntityId) -> Value {
    if o.is_none() {
        Value::Null
    } else {
        json!(o.0)
    }
}

impl BaseGame {
    /// The location of a placed token: "<hex>-<city index>", or null.
    fn g1871_token_loc(&self, corp: &str, t: &crate::entities::Token) -> Value {
        if !t.used || t.city_hex_id.is_empty() {
            return Value::Null;
        }
        let ci = self.hex_idx.get(t.city_hex_id.as_str()).and_then(|&hi| {
            self.hexes[hi].tile.cities.iter().position(|city| city.tokens.iter().flatten().any(|x| x.corporation_id == corp))
        });
        json!(format!("{}-{}", t.city_hex_id, ci.unwrap_or(0)))
    }

    /// The map as built, in the shape of the Ruby setup dump: per hex (map
    /// order), [id, colour, cities [slots, yellow revenue], towns' yellow
    /// revenue, offboards' yellow revenue, paths, label, upgrades [cost,
    /// terrains], neighbours [[direction, id]], impassable border edges].
    fn g1871_map_value(&self) -> Value {
        let mut out = Vec::new();
        for (coord, dsl, color) in data::HEX_DSL {
            let Some(&hi) = self.hex_idx.get(*coord) else {
                out.push(json!([coord, "missing"]));
                continue;
            };
            let h = &self.hexes[hi];
            let t = &h.tile;
            let rev = |kind: &str, n: usize| crate::g1846::dsl_revenue(dsl, kind, n, "yellow").unwrap_or(0);
            let cities: Vec<Value> = t.cities.iter().enumerate().map(|(i, c)| json!([c.slots, rev("city", i)])).collect();
            let towns: Vec<Value> = (0..t.towns.len()).map(|i| json!(rev("town", i))).collect();
            let offboards: Vec<Value> = (0..t.offboards.len()).map(|i| json!(rev("offboard", i))).collect();
            let label = t.label.clone().or_else(|| dsl.split(';').find_map(|p| p.trim().strip_prefix("label=")).map(str::to_string));
            let upgrades: Vec<Value> = t.upgrades.iter().map(|u| json!([u.cost, [u.terrain.clone()]])).collect();
            let mut nb: Vec<(u8, String)> = self
                .hex_adjacency
                .get(*coord)
                .map(|m| m.iter().map(|(d, id)| (*d, id.clone())).collect())
                .unwrap_or_default();
            nb.sort();
            out.push(json!([
                coord,
                color,
                cities,
                towns,
                offboards,
                t.paths.len(),
                label,
                upgrades,
                nb.into_iter().map(|(d, id)| json!([d, id])).collect::<Vec<_>>(),
                Vec::<u8>::new(),
            ]));
        }
        Value::Array(out)
    }

    /// The snapshot as a JSON value (see `g1871_snapshot`). `with_map`
    /// includes the map as built.
    pub(crate) fn g1871_snapshot_value(&self, with_map: bool) -> Option<Value> {
        let st = self.g1871.as_deref()?;
        let r = &st.round;
        let active = self.g1871_active_step();
        let step = active.map(|i| r.steps[i].ruby_name());
        let ent = active.and_then(|i| self.g1871_step_current_entity(i)).map(|e| match e {
            Ent::Player(p) => format!("player:{p}"),
            Ent::UnionBank => "player:-1".to_string(),
            Ent::Corp(c) | Ent::Company(c) => c,
        });
        let players: Vec<Value> = self
            .players
            .iter()
            .map(|p| json!({"id": p.id, "cash": p.cash, "passed": self.g1871_player_passed(p.id)}))
            .collect();
        let companies: Vec<Value> = st
            .companies
            .iter()
            .map(|sym| match self.g1871_co_idx(sym) {
                Some(i) => {
                    let c = &self.companies[i];
                    json!({"sym": sym, "value": c.value, "revenue": c.revenue, "owner": owner_v(&c.owner),
                           "closed": c.closed})
                }
                None => json!({"sym": sym, "missing": true}),
            })
            .collect();
        let mut corps = Map::new();
        for sym in &st.corporations {
            let c = &self.corporations[self.g1871_ci(sym)];
            let cs = &st.corps[sym];
            let shares: Vec<Value> = st
                .shares
                .of_corp(sym)
                .into_iter()
                .map(|i| {
                    let s = &st.shares.all[i];
                    json!([s.id(), s.percent, s.owner.0, s.president, s.buyable])
                })
                .collect();
            let cell = |at: Option<(usize, usize)>| -> Value {
                at.and_then(|at| st.market.cell(at)).map_or(Value::Null, |c| json!([c.price, c.row, c.column]))
            };
            let mut owner_order: Map<String, Value> = Map::new();
            {
                let mut owners: Vec<EntityId> = Vec::new();
                for &i in &st.shares.of_corp(sym) {
                    let s = &st.shares.all[i];
                    if !s.deleted && !owners.contains(&s.owner) {
                        owners.push(s.owner.clone());
                    }
                }
                for o in owners {
                    let ids: Vec<String> = st.shares.shares_of(&o, sym).into_iter().map(|i| st.shares.all[i].id()).collect();
                    owner_order.insert(o.0.clone(), json!(ids));
                }
            }
            corps.insert(
                sym.clone(),
                json!({
                    "p": self.g1871_price(sym),
                    "cell": cell(cs.price),
                    "stack": cs.price.and_then(|at| st.market.arrival_index(sym, at)),
                    // Ruby `par_price` (the market price for an always_market_price company; nil when closed)
                    "par": if c.closed { Value::Null } else { cell(self.g1871_par_price_cell(sym)) },
                    "cash": c.cash,
                    "fl": self.g1871_floated_now(sym),
                    "ipoed": cs.ipoed,
                    "closed": c.closed,
                    "owner": owner_v(&cs.owner),
                    "full_name": cs.full_name,
                    "operated": cs.operated,
                    "float_percent": cs.float_percent,
                    "capitalization": cs.capitalization,
                    "tokens": c.tokens.iter().map(|t| self.g1871_token_loc(sym, t)).collect::<Vec<_>>(),
                    "tr": c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
                    "companies": st.corp_companies.get(sym).cloned().unwrap_or_default(),
                    "shares": shares,
                    "holders": st.shares.holders.get(sym).map(|h| h.iter().map(|(o, p)| json!([o.0, p])).collect::<Vec<_>>())
                        .unwrap_or_default(),
                    "owner_order": owner_order,
                }),
            );
        }
        let a = &r.auction;
        let auction = json!({
            "companies": a.companies,
            "auctioning": a.auctioning,
            "auctioneer": a.auctioneer,
            "player1": a.player1,
            "player2": a.player2,
            "receiver": a.receiver,
            "bids": a.auctioning.as_deref().map(|c| a.bids_on(c).iter().map(|(p, b)| json!([p, b])).collect::<Vec<_>>())
                .unwrap_or_default(),
        });
        let mut city_tokens = Map::new();
        let mut reservations = Map::new();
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
        for (k, v) in &st.city_reservations {
            if !v.is_empty() {
                reservations.insert(k.clone(), json!(v));
            }
        }
        let tranches: Vec<Value> = st.tranches.iter().map(|t| json!(t)).collect();
        let par_prices: Vec<Value> = st
            .market
            .par_prices
            .iter()
            .filter_map(|&at| st.market.cell(at))
            .map(|c| json!([c.price, c.row, c.column]))
            .collect();
        let ub = ub_id();
        let mut ub_shares: Vec<String> = st.shares.owned_by(&ub).map(|s| s.id()).collect();
        ub_shares.sort();
        let mut v = json!({
            "round": r.kind.ruby_name(),
            "round_num": r.round_num,
            "step": step,
            "ent": ent,
            "turn": self.turn,
            "round_counter": st.round_counter,
            "phase": self.phase.name,
            "players": players,
            "order": self.players.iter().map(|p| p.id).collect::<Vec<_>>(),
            "pass_order": r.pass_order,
            "ub": {"cash": st.ub_cash, "shares": ub_shares},
            "bank": self.bank.cash,
            "cert_limit": self.g1871_cert_limit(),
            "priority": self.g1871_priority_deal_player(),
            "last_to_act": r.last_to_act,
            "bank_bought": r.bank_bought,
            "current_actions": r.stock.current_actions.iter().map(|a| match a {
                super::stock::TurnAct::Buy { corp } => format!("buy:{corp}"),
                super::stock::TurnAct::Sell { corp, percent } => format!("sell:{corp}:{percent}"),
                super::stock::TurnAct::Par { corp } => format!("par:{corp}"),
                super::stock::TurnAct::Exchange => "exchange".to_string(),
                super::stock::TurnAct::Split { corp } => format!("split:{corp}"),
            }).collect::<Vec<_>>(),
            "players_sold": r.stock.players_sold.iter().filter(|(_, m)| !m.is_empty())
                .map(|(k, m)| (k.clone(), json!(m.iter().map(|(c, w)| (c.clone(), json!(match w {
                    super::stock::Sold::Now => "now",
                    super::stock::Sold::Prev => "prev",
                }))).collect::<Map<String, Value>>()))).collect::<Map<String, Value>>(),
            "companies": companies,
            "player_companies": st.player_companies.iter().filter(|(_, v)| !v.is_empty())
                .map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<String, Value>>(),
            "piles": st.unsold.iter().filter(|(_, v)| !v.is_empty())
                .map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<String, Value>>(),
            "auction": auction,
            "corporations": st.corporations,
            "mainline": self.g1871_mainline(),
            "shortline": self.g1871_shortline(),
            "random_corporation": st.random_corporation,
            "peir_corporation_shares": st.peir_corporation_shares.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<String, Value>>(),
            "peir_company_shares": st.peir_company_shares.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<String, Value>>(),
            "peir_shares": st.peir_shares,
            "corps": Value::Object(corps),
            "tranches": tranches,
            "current_tranch_index": st.current_tranch_index,
            "par_prices": par_prices,
            "city_tokens": Value::Object(city_tokens),
            "reservations": Value::Object(reservations),
            "blockers": st.blockers,
            "depot": self.depot.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
            "rand": st.rng.state,
            "finished": self.finished,
        });
        // (the operating round's stage)
        v["tiles"] = Value::Object(
            self.hexes
                .iter()
                .filter(|h| super::track::tile_laid(&h.tile))
                .map(|h| (h.id.clone(), json!(format!("{}@{}", h.tile.name, h.tile.rotation))))
                .collect(),
        );
        v["train_ids"] = Value::Object(
            st.corporations
                .iter()
                .map(|c| {
                    let ci = self.g1871_ci(c);
                    let ids: Vec<String> = self.corporations[ci]
                        .trains
                        .iter()
                        .map(|t| if self.g1871_train_obsolete(&t.id) { format!("{}*", t.id) } else { t.id.clone() })
                        .collect();
                    (c.clone(), json!(ids))
                })
                .collect(),
        );
        v["bankrupt"] = json!(self.players.iter().filter(|p| p.bankrupt).map(|p| p.id).collect::<Vec<_>>());
        v["split"] = if r.kind == super::RoundKind::Stock {
            json!([r.split, r.split_corporation, r.split_branch])
        } else {
            Value::Null
        };
        v["phase_index"] = json!(st.phase_index);
        v["game_end_reason"] = json!(st.game_end_reason);
        v["leniencies"] = json!(st.leniencies);
        v["ruby_dead_ends"] = json!(st.ruby_dead_ends);
        if with_map {
            v["map"] = self.g1871_map_value();
        }
        Some(v)
    }
}

#[pymethods]
impl BaseGame {
    /// A JSON snapshot of a 1871 game: round, step, acting entity, players
    /// (Ruby's `@players` order without the Union Bank), the Union Bank, the
    /// bank, the companies (Ruby's `@companies` order), the piles and the
    /// auction, every corporation with its certificates, the PEIR's shares,
    /// the tranches, the market's par prices, the cities' tokens and
    /// reservations, the blockers, the depot, Ruby's RNG state; `with_map`
    /// adds the map as built.
    #[pyo3(signature = (with_map=false))]
    pub(crate) fn g1871_snapshot(&self, with_map: bool) -> PyResult<String> {
        match self.g1871_snapshot_value(with_map) {
            Some(v) => Ok(v.to_string()),
            None => Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1871 game")),
        }
    }

    /// The legal action types for the acting entity.
    fn g1871_legal_types(&self) -> Vec<String> {
        if self.g1871.is_none() {
            return vec![];
        }
        self.g1871_action_types()
    }

    /// The player who decides the current move (a player entity itself; for
    /// the Union Bank or a company it presides, the Union Bank company's
    /// owner — Ruby `acting_for_entity`). None when nobody acts.
    fn g1871_acting_player(&self) -> Option<u32> {
        self.g1871.as_ref()?;
        let bi = self.g1871_active_step()?;
        match self.g1871_step_current_entity(bi)? {
            Ent::Player(p) => Some(p),
            Ent::UnionBank => self
                .g1871_co_idx(super::UB_COMPANY)
                .and_then(|i| self.companies[i].owner.player_id()),
            Ent::Corp(c) => {
                let o = self.g71().corps.get(&c).map(|s| s.owner.clone()).unwrap_or_else(EntityId::none);
                if o == ub_id() {
                    self.g1871_co_idx(super::UB_COMPANY).and_then(|i| self.companies[i].owner.player_id())
                } else {
                    o.player_id()
                }
            }
            Ent::Company(c) => self.g1871_co_idx(&c).and_then(|i| self.companies[i].owner.player_id()),
        }
    }

    /// The stock-round check's loader (scripts/g1871_sr_check.py): the state
    /// Ruby dumps as it starts a stock round (scripts/g1871_ruby_sr.rb's
    /// "pre", in `g1871_snapshot`'s shape), then that stock round built and
    /// set up (`load.rs`).
    fn g1871_load_for_stock_round(&mut self, state_json: &str) -> PyResult<()> {
        let v: Value = serde_json::from_str(state_json)
            .map_err(|e| crate::pyerr::exceptions::PyValueError::new_err(format!("bad state JSON: {e}")))?;
        self.g1871_load_for_stock_round_value(&v)
            .map_err(|e| crate::pyerr::exceptions::PyValueError::new_err(e.message))
    }

    /// The legal moves (`g1871::legal`) as JSON: a list of `{"wire": <the
    /// 18xx.games action dict>, "range": [lo, hi, step] | null}`. `policy`:
    /// None or "title" = the title's cross-player policy (RESTRICTED),
    /// "rules" = Ruby's set, "restricted".
    #[pyo3(signature = (policy=None))]
    pub(crate) fn g1871_legal_moves_json(&mut self, policy: Option<&str>) -> PyResult<String> {
        if self.g1871.is_none() {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1871 game"));
        }
        let policy = match policy {
            None | Some("title") => self.title_def().generator_cross_player(),
            Some("rules") => crate::title::CrossPlayerPolicy::RULES,
            Some("restricted") => crate::title::CrossPlayerPolicy::RESTRICTED,
            Some(p) => return Err(crate::pyerr::exceptions::PyValueError::new_err(format!("unknown policy {p:?}"))),
        };
        let moves = self.g1871_legal_moves_with(policy);
        let out: Vec<Value> = moves
            .iter()
            .map(|m| json!({"wire": self.g1871_move_wire(m), "range": m.price.map(|r| vec![r.lo, r.hi, r.step])}))
            .collect();
        Ok(Value::Array(out).to_string())
    }

    /// The generator status of (step, action type): "generated",
    /// "replay_only: <why>" or "not_ported".
    #[staticmethod]
    fn g1871_generator_status(step: &str, action_type: &str) -> PyResult<String> {
        let Some(st) = super::Step::ALL.iter().copied().find(|s| s.ruby_name() == step) else {
            return Err(crate::pyerr::exceptions::PyValueError::new_err(format!("unknown step {step:?}")));
        };
        Ok(match super::legal::g1871_generator_status(st, action_type) {
            super::legal::GenStatus::Generated => "generated".to_string(),
            super::legal::GenStatus::ReplayOnly(why) => format!("replay_only: {why}"),
            super::legal::GenStatus::NotPorted => "not_ported".to_string(),
        })
    }

    /// The Ruby leniencies the replay took (each with its move number).
    fn g1871_leniencies(&self) -> Vec<String> {
        self.g1871.as_ref().map_or_else(Vec::new, |s| s.leniencies.clone())
    }

    /// Whether the live round's steps are ported (the auction and the stock
    /// round; the operating round is a later stage).
    fn g1871_round_ported(&self) -> bool {
        self.g1871.as_ref().map_or(false, |s| {
            matches!(s.round.kind, super::RoundKind::Auction | super::RoundKind::Stock) || !s.park_at_or
        })
    }

    /// The setup check's hook: with `on`, the action that ends a stock round
    /// is taken and the engine stops at the operating round's start (no step,
    /// every action refused) instead of refusing it (the operating round is
    /// a later stage).
    fn g1871_park_at_operating_round(&mut self, on: bool) {
        if let Some(st) = self.g1871.as_deref_mut() {
            st.park_at_or = on;
        }
    }

    /// The router's best run for a corporation's unoperated trains:
    /// (revenue, the routes as JSON, exact).
    fn g1871_router_best(&self, corp: &str) -> PyResult<(i32, String, bool)> {
        if self.g1871.is_none() || !self.corp_idx.contains_key(corp) {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1871 corporation"));
        }
        let run = self.g1871_auto_routes(corp);
        let routes: Vec<Value> = run
            .routes
            .iter()
            .map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes, "revenue": r.revenue}))
            .collect();
        Ok((run.revenue, Value::Array(routes).to_string(), run.exact))
    }

    /// The engine's price of recorded routes (their `revenue` ignored):
    /// Ruby's `Route#revenue` from the `connections`, per route.
    fn g1871_price_routes(&self, corp: &str, routes_json: &str) -> PyResult<Vec<i32>> {
        if self.g1871.is_none() || !self.corp_idx.contains_key(corp) {
            return Err(crate::pyerr::exceptions::PyValueError::new_err("not a 1871 corporation"));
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

    /// Player value (Ruby `Player#value`, the Union Bank's worth with its
    /// company) by player id.
    fn g1871_player_values(&self) -> Vec<(u32, i32)> {
        if self.g1871.is_none() {
            return vec![];
        }
        self.players.iter().map(|p| (p.id, self.g1871_player_value(p.id))).collect()
    }

    /// The optional rules this engine takes for 1871 (`pdf_<x>` / `code_<x>`
    /// for each implemented printed-rules difference) with the PDF reading's
    /// default: (suffix, PDF on by default, implemented).
    #[staticmethod]
    fn g1871_pdf_rules() -> Vec<(String, bool, bool)> {
        super::rules::PDF_RULES.iter().map(|(s, d, i)| (s.to_string(), *d, *i)).collect()
    }
}
