//! Native index → `Action` decode.
//!
//! Mirrors `rl18xx/agent/alphazero/action_mapper.py::map_index_to_action` /
//! `map_index_to_action_with_price`, but builds a Rust [`crate::actions::Action`]
//! directly from the engine state — removing the Python `ActionMapper` from the
//! MCTS / self-play hot loop.
//!
//! Strategy: bridge through the factored enumeration. The Rust
//! `get_factored_choices_impl()` already resolves the concrete entity / hex /
//! train / source for every legal action, and `legal_action_to_index` maps each
//! to its flat policy slot. So to decode an index we enumerate, find the
//! `LegalAction` whose index matches, and translate it into an `Action`. This
//! reuses the forward index function (no second copy of the layout inverse) and
//! all the state-resolution the enumerator already performs.
//!
//! The decoded `Action` need not be field-identical to Python's — Python is no
//! longer in the loop. It must be BEHAVIORALLY identical: feeding it to
//! `process_action_internal` must reproduce the state the old
//! (Python-decode → dict → `from_py_dict`) path produced. Behavioral parity is
//! verified against that old path in `tests/decode_parity_corpus.py`.

#[cfg(not(feature = "python"))]
#[allow(unused_imports)]
use crate::pyerr::{PyErr, PyResult};
#[cfg(not(feature = "python"))]
#[allow(unused_imports)]
use pyo3_noop::{pyclass, pymethods};
use crate::actions::{Action, DividendKind, GameError, RouteData};
use crate::factored::LegalAction;
use crate::game::BaseGame;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use serde_json::json;

/// Read a string field from a JSON map.
fn s(map: &std::collections::HashMap<String, serde_json::Value>, key: &str) -> Option<String> {
    map.get(key).and_then(|v| v.as_str()).map(|s| s.to_string())
}

/// Read an i64 field from a JSON map.
fn i(map: &std::collections::HashMap<String, serde_json::Value>, key: &str) -> Option<i64> {
    map.get(key).and_then(|v| v.as_i64())
}

/// Share ids (`"PRR_3"`) for certificate indices of `corp` — a cert's id is
/// its index in the corporation's share list, president cert 0.
fn share_ids(corp: &str, idxs: &[usize]) -> Vec<String> {
    idxs.iter().map(|i| format!("{}_{}", corp, i)).collect()
}

impl BaseGame {
    /// The actor id string for a non-company action: the current entity as
    /// `Action.entity_id()` expects it (player → numeric id string; corp → sym).
    fn current_actor_id(&self) -> Result<String, GameError> {
        let e = &self.round_state.active_entity_id;
        if let Some(pid) = e.player_id() {
            return Ok(pid.to_string());
        }
        if let Some(sym) = e.corp_sym() {
            return Ok(sym.to_string());
        }
        Err(GameError::new(format!(
            "current entity {:?} is neither player nor corporation",
            e
        )))
    }

    /// The tile instance id the dict path lays for catalog tile `name`:
    /// `name-N` for the lowest copy index N not on the board (the adapter's
    /// `_TileProxy.id`, mirroring Python's `get_available_tile_with_name`). The
    /// lay handler stores the id verbatim as the tile's name, so laying the bare
    /// name would leave two hexes with the same tile indistinguishable to a
    /// `city: "57-0"` PlaceToken ref. A bare `name` already on the board counts
    /// as copy 0.
    fn available_tile_instance_id(&self, name: &str) -> String {
        let prefix = format!("{}-", name);
        let laid: std::collections::HashSet<u32> = self
            .hexes
            .iter()
            .filter_map(|h| {
                let laid_name = h.tile.name.as_str();
                if laid_name == name {
                    Some(0)
                } else {
                    laid_name.strip_prefix(prefix.as_str()).and_then(|n| n.parse().ok())
                }
            })
            .collect();
        let copy = (0..).find(|n| !laid.contains(n)).unwrap_or(0);
        format!("{}{}", prefix, copy)
    }

    /// Find the deduplicated factored [`LegalAction`] whose flat policy index
    /// matches `idx` at the current state, re-running the factored enumeration.
    /// Shared by `decode_index`, `price_range_for_index`, and
    /// `price_head_slot_for_index` (after dedup there is at most one entry per
    /// index, so the first match is the only match). Indexed with the game's
    /// own title layout; a title without one is "not bridge-ready".
    pub(crate) fn legal_action_for_index(&mut self, idx: u32) -> Result<Option<LegalAction>, GameError> {
        let lo = self.factored_layout()?;
        Ok(self
            .get_factored_choices_impl()
            .into_iter()
            .find(|c| crate::action_index::legal_action_to_index_in(lo, c) == Some(idx)))
    }

    /// Decode a flat policy index into a concrete [`Action`] at the current
    /// state. `sampled_price` supplies the price for continuous-price slots
    /// (Bid / BuyCompany / cross-corp BuyTrain); ignored for fixed-price slots.
    pub(crate) fn decode_index(
        &mut self,
        idx: u32,
        sampled_price: Option<i64>,
    ) -> Result<Action, GameError> {
        let lo = self.factored_layout()?;
        let total = lo.total;
        if idx >= total {
            return Err(GameError::new(format!(
                "Action index {} out of bounds (0-{})",
                idx,
                total - 1
            )));
        }

        // Find the factored LegalAction whose flat index matches. (After dedup
        // there is at most one categorical entry per index; price-bearing slots
        // collapse the price dimension to a single entry carrying a range.)
        let la = self.legal_action_for_index(idx)?.ok_or_else(|| {
            GameError::new(format!("index {} is not legal at the current state", idx))
        })?;

        let company_offset = lo.action_offsets["CompanyBuyShares"];
        let is_company = idx >= company_offset;

        self.build_action(&la, idx, is_company, sampled_price)
    }

    /// Process a natively-decoded action AND append a faithful, replayable JSON
    /// dict to the action log, so the driver's `raw_actions` (which
    /// `extract_data` replays) stay intact — but without any Python
    /// `ActionMapper` round-trip. The apply itself uses the
    /// decode-parity-verified `process_action_internal` path directly; the JSON
    /// is for logging only (never re-parsed for this apply).
    ///
    /// The dict is the 18xx.games wire format (what the Python engine's
    /// `to_dict` emits), so the log replays in the Python engine and the
    /// browser as well as here. Facts the decoded action leaves implicit come
    /// from the engine itself: the certificates a buy/sell moves are resolved
    /// before the apply by the same selection the handler's no-named-shares
    /// fallback runs, and the par cell and token slot are read back after it.
    pub(crate) fn process_action_native(&mut self, action: &Action) -> Result<(), GameError> {
        let certs = self.implied_share_certs(action);
        self.process_action_internal(action)?;
        let logged = self.action_to_json(action, certs.as_deref());
        self.action_log.push(logged);
        Ok(())
    }

    /// The certificate indices a BuyShares / SellShares moves, resolved
    /// BEFORE it is processed: the action's named shares, or — for the native
    /// decode, which names none — the certs the handler's fallback will pick
    /// (`implied_buy_cert` / `implied_exchange_cert` / `implied_sell_bundle`,
    /// the very functions the handlers call). A sale lists the president cert
    /// last when it is dumped, as Python's bundles do. `None` for other
    /// actions and for paths with no 18xx.games share list to name (1867
    /// redemptions / mergers).
    fn implied_share_certs(&self, action: &Action) -> Option<Vec<usize>> {
        use crate::rounds::Round;
        match action {
            Action::BuyShares {
                entity_id,
                corporation_sym,
                percent,
                source,
                share_indices,
                ..
            } => {
                if !share_indices.is_empty() {
                    return Some(share_indices.clone());
                }
                let ci = *self.corp_idx.get(corporation_sym.as_str())?;
                if self.is_company_actor(entity_id) {
                    self.implied_exchange_cert(ci, *percent).map(|i| vec![i])
                } else if matches!(self.round, Round::Stock(_)) {
                    self.implied_buy_cert(ci, source).ok().map(|(i, _)| vec![i])
                } else {
                    None
                }
            }
            Action::SellShares {
                entity_id,
                corporation_sym,
                percent,
                share_indices,
                ..
            } => {
                if !share_indices.is_empty() {
                    return Some(share_indices.clone());
                }
                if !matches!(self.round, Round::Stock(_) | Round::Operating(_)) {
                    return None;
                }
                let ci = *self.corp_idx.get(corporation_sym.as_str())?;
                let seller = crate::entities::EntityId::player(entity_id.parse().ok()?);
                let (mut certs, dumps_president) = self.implied_sell_bundle(ci, &seller, *percent);
                if dumps_president {
                    let pres = self.corporations[ci]
                        .shares
                        .iter()
                        .position(|sh| sh.president && sh.owner == seller)?;
                    certs.push(pres);
                }
                Some(certs)
            }
            _ => None,
        }
    }

    /// The Python / 18xx.games id of the tile on `hex_id`: a laid tile's
    /// instance id (`57-0`, which the lay handler stores as the tile's name),
    /// or `<hex>-0` for the hex's preprinted tile (Python names preprinted
    /// tiles after their hex, copy 0).
    fn wire_tile_id(&self, hex_id: &str) -> Option<String> {
        let tile = &self.hexes[*self.hex_idx.get(hex_id)?].tile;
        Some(if tile.id.starts_with("preprinted_") {
            format!("{}-0", tile.name)
        } else {
            tile.name.clone()
        })
    }

    /// (entity JSON value, entity_type) for an action's entity id — player ids
    /// become JSON numbers, corp/company syms strings (matching what the action
    /// dicts recorded by the cleaning pipeline look like, so replay works).
    fn entity_json(&self, eid: &str) -> (serde_json::Value, &'static str) {
        // Classify by consulting the actual game collections, not the id's
        // shape: titles with numeric-string corporation ids (1867/1822
        // minors are "1".."30") would otherwise be misclassified as players
        // by a parses-as-int heuristic.
        if self.corp_idx.contains_key(eid) {
            (json!(eid), "corporation")
        } else if self.company_idx.contains_key(eid) {
            (json!(eid), "company")
        } else if let Ok(pid) = eid.parse::<u32>() {
            (json!(pid), "player")
        } else {
            (json!(eid), "company")
        }
    }

    /// Build a faithful, replayable action dict (as JSON) for a decoded action
    /// that was just processed, in the 18xx.games format the Python engine's
    /// `BaseAction.action_from_dict` reads (and `Action::from_py_dict` parses,
    /// so re-processing the logged dict reproduces the same action/state).
    /// `certs` are the BuyShares / SellShares certificates from
    /// [`Self::implied_share_certs`], resolved before the apply.
    fn action_to_json(&self, action: &Action, certs: Option<&[usize]>) -> serde_json::Value {
        let (entity, entity_type) = self.entity_json(action.entity_id());
        let mut m = serde_json::Map::new();
        m.insert("type".to_string(), json!(action.action_type()));
        m.insert("entity".to_string(), entity);
        m.insert("entity_type".to_string(), json!(entity_type));
        match action {
            Action::Pass { .. } | Action::Bankrupt { .. } => {}
            Action::Bid { company_sym, price, .. } => {
                m.insert("company".to_string(), json!(company_sym));
                m.insert("price".to_string(), json!(price));
            }
            Action::CorporationBid { corporation_sym, price, .. } => {
                m.insert("corporation".to_string(), json!(corporation_sym));
                m.insert("price".to_string(), json!(price));
            }
            Action::Par { corporation_sym, share_price, .. } => {
                m.insert("corporation".to_string(), json!(corporation_sym));
                // The market cell id "price,row,col" (`SharePrice.id`) of the
                // par the handler just set — a bare price can't name the cell.
                let cell = self
                    .corp_idx
                    .get(corporation_sym.as_str())
                    .and_then(|&ci| self.corporations[ci].ipo_price.as_ref())
                    .map(|sp| format!("{},{},{}", sp.price, sp.row, sp.column));
                match cell {
                    Some(id) => m.insert("share_price".to_string(), json!(id)),
                    None => m.insert("share_price".to_string(), json!(share_price)),
                };
            }
            Action::BuyShares { corporation_sym, percent, source, .. } => match certs {
                Some(idxs) if !idxs.is_empty() => {
                    m.insert("shares".to_string(), json!(share_ids(corporation_sym, idxs)));
                    m.insert("percent".to_string(), json!(percent));
                }
                _ => {
                    m.insert("corporation".to_string(), json!(corporation_sym));
                    m.insert("percent".to_string(), json!(percent));
                    m.insert("source".to_string(), json!(source));
                }
            },
            Action::SellShares { corporation_sym, percent, .. } => match certs {
                Some(idxs) if !idxs.is_empty() => {
                    m.insert("shares".to_string(), json!(share_ids(corporation_sym, idxs)));
                    m.insert("percent".to_string(), json!(percent));
                }
                _ => {
                    m.insert("corporation".to_string(), json!(corporation_sym));
                    m.insert("percent".to_string(), json!(percent));
                }
            },
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                m.insert("hex".to_string(), json!(hex_id));
                m.insert("tile".to_string(), json!(tile_id));
                m.insert("rotation".to_string(), json!(rotation));
            }
            Action::PlaceToken { entity_id, hex_id, city_index } => {
                // City id "<tile id>-<city index>", plus the slot the token
                // landed in and the corporation whose token it is (the owning
                // corporation for a private's teleport).
                let tokener = if self.corp_idx.contains_key(entity_id.as_str()) {
                    Some(entity_id.clone())
                } else {
                    self.company_idx
                        .get(entity_id.as_str())
                        .and_then(|&i| self.companies[i].owner.corp_sym())
                        .map(str::to_string)
                };
                match self.wire_tile_id(hex_id) {
                    Some(tile_id) => {
                        m.insert("city".to_string(), json!(format!("{}-{}", tile_id, city_index)));
                        let slot = tokener.as_deref().and_then(|corp| {
                            let hi = *self.hex_idx.get(hex_id.as_str())?;
                            self.hexes[hi]
                                .tile
                                .cities
                                .get(*city_index as usize)?
                                .tokens
                                .iter()
                                .position(|t| t.as_ref().is_some_and(|t| t.corporation_id == corp))
                        });
                        if let Some(slot) = slot {
                            m.insert("slot".to_string(), json!(slot));
                        }
                    }
                    None => {
                        m.insert("hex".to_string(), json!(hex_id));
                        m.insert("city_index".to_string(), json!(city_index));
                    }
                }
                if let Some(corp) = tokener {
                    m.insert("tokener".to_string(), json!(corp));
                }
            }
            Action::RunRoutes { routes, extra_revenue, .. } => {
                let rlist: Vec<serde_json::Value> = routes
                    .iter()
                    .map(|r| {
                        json!({
                            "train": r.train_name,
                            "connections": r.connections,
                            "hexes": r.hexes,
                            "revenue": r.revenue.unwrap_or(0),
                            "revenue_str": r.hexes.join("-"),
                            "nodes": r.nodes,
                        })
                    })
                    .collect();
                m.insert("routes".to_string(), json!(rlist));
                m.insert("extra_revenue".to_string(), json!(extra_revenue));
            }
            Action::Dividend { kind, .. } => {
                m.insert("kind".to_string(), json!(kind.as_str()));
            }
            // No "from": both engines find the seller from the train id.
            Action::BuyTrain { train_name, price, variant, exchange, .. } => {
                m.insert("train".to_string(), json!(train_name));
                m.insert("price".to_string(), json!(price));
                if let Some(v) = variant {
                    m.insert("variant".to_string(), json!(v));
                }
                if let Some(e) = exchange {
                    m.insert("exchange".to_string(), json!(e));
                }
            }
            Action::DiscardTrain { train_name, .. } => {
                m.insert("train".to_string(), json!(train_name));
            }
            Action::BuyCompany { company_sym, price, .. } => {
                m.insert("company".to_string(), json!(company_sym));
                m.insert("price".to_string(), json!(price));
            }
            // 1867 merger-round actions — never produced by the (1830-only)
            // factored decode; logged for completeness.
            Action::Merge { corporation_sym, .. } => {
                m.insert("corporation".to_string(), json!(corporation_sym));
            }
            Action::Convert { .. } => {}
            Action::RemoveToken { hex_id, city_index, slot, .. } => {
                m.insert("hex".to_string(), json!(hex_id));
                m.insert("city_index".to_string(), json!(city_index));
                m.insert("slot".to_string(), json!(slot));
            }
            Action::Choose { choice, .. } | Action::ChooseAbility { choice, .. } => {
                m.insert("choice".to_string(), json!(choice));
            }
            // 1822 action families (no 1822 decode exists yet; serialized
            // for completeness — compile-only addition).
            Action::AcquireCompany { company_sym, .. } => {
                m.insert("company".to_string(), json!(company_sym));
            }
            Action::Assign { target, target_type, .. } => {
                m.insert("target".to_string(), json!(target));
                m.insert("target_type".to_string(), json!(target_type));
            }
            Action::HexToken { hex_id, token_type, .. } => {
                m.insert("hex".to_string(), json!(hex_id));
                if let Some(t) = token_type {
                    m.insert("token_type".to_string(), json!(t));
                }
            }
            Action::PayoffPlayerDebt { .. } => {}
            Action::PayoffPlayerDebtPartial { amount, .. } => {
                m.insert("amount".to_string(), json!(amount));
            }
            // 1817 action families (no 1817 decode exists; serialized for
            // completeness).
            Action::TakeLoan { loan, .. } | Action::PayoffLoan { loan, .. } => {
                m.insert("loan".to_string(), json!(loan));
            }
            Action::Short { corporation_sym, .. } => {
                m.insert("corporation".to_string(), json!(corporation_sym));
            }
            // 1871's initial auction (no 1871 decode exists; serialized for
            // completeness).
            Action::Offer { company_sym, .. } => {
                m.insert("company".to_string(), json!(company_sym));
            }
            // 1871's split and the Hunslet's train purchase (likewise).
            Action::Split { corporation_sym, .. } => {
                m.insert("corporation".to_string(), json!(corporation_sym));
            }
            Action::PurchaseTrain { .. } => {}
        }
        serde_json::Value::Object(m)
    }

    pub(crate) fn build_action(
        &mut self,
        la: &LegalAction,
        idx: u32,
        is_company: bool,
        sampled_price: Option<i64>,
    ) -> Result<Action, GameError> {
        let t = la.action_type.as_str();
        match t {
            "Pass" => {
                // While a DH teleport token is pending, the acting entity is
                // the teleported COMPANY, not the operating corp: Python's
                // active step is SpecialToken whose `active_entities` is
                // `[round.teleported]` (round.py:4076-4078) and whose
                // `actions` only accepts the company (round.py:4041-4048) —
                // a corp-entity Pass is rejected by the dispatch gate in both
                // engines. The company Pass declines the teleport
                // (`teleport_complete()`), clearing the pending flag.
                let entity_id = match &self.round {
                    crate::rounds::Round::Operating(s)
                        if s.teleport_pending
                            && s.step == crate::rounds::OperatingStep::PlaceToken =>
                    {
                        self.teleport_company_pub(s)
                            .ok_or_else(|| GameError::new("teleport pending but no teleport company"))?
                    }
                    _ => self.current_actor_id()?,
                };
                Ok(Action::Pass { entity_id })
            }

            "Bid" => {
                // entity = the bidding player; company = bid target (entity.private).
                let entity_id = self.current_actor_id()?;
                let company_sym = s(&la.entity, "private")
                    .ok_or_else(|| GameError::new("Bid LegalAction missing 'private'"))?;
                let price = sampled_price
                    .or_else(|| la.price_range.map(|(lo, _)| lo))
                    .ok_or_else(|| GameError::new("Bid has no price"))?;
                Ok(Action::Bid {
                    entity_id,
                    company_sym,
                    price: price as i32,
                })
            }

            "Par" => {
                let entity_id = self.current_actor_id()?;
                let corporation_sym = s(&la.entity, "corp")
                    .ok_or_else(|| GameError::new("Par LegalAction missing 'corp'"))?;
                let share_price = i(&la.params, "par_price")
                    .ok_or_else(|| GameError::new("Par LegalAction missing 'par_price'"))?;
                Ok(Action::Par {
                    entity_id,
                    corporation_sym,
                    share_price: share_price as i32,
                })
            }

            "BuyShares" | "CompanyBuyShares" => {
                let corporation_sym = s(&la.entity, "corp")
                    .ok_or_else(|| GameError::new("BuyShares LegalAction missing 'corp'"))?;
                let source = s(&la.params, "source").unwrap_or_else(|| "auto".to_string());
                let percent = i(&la.params, "percent").unwrap_or(10) as u8;
                let entity_id = if is_company {
                    s(&la.entity, "private").ok_or_else(|| {
                        GameError::new("company BuyShares LegalAction missing 'private'")
                    })?
                } else {
                    self.current_actor_id()?
                };
                // Regular BuyShares: leave share_indices empty — the buy handler
                // resolves the lowest-index non-president cert in the pool, which
                // equals Python's `pool[0]`. For the COMPANY exchange (MH→NYC),
                // the handler's empty-indices fallback always tries IPO first and
                // ignores `source`, so a `source="market"` exchange would grab an
                // IPO cert. Resolve the exact cert matching the source here, the
                // way Python's `exchangeable_shares(...)[owner][0]` does.
                let share_indices = if is_company {
                    use crate::entities::EntityId;
                    let target = match source.as_str() {
                        "ipo" => EntityId::ipo(&corporation_sym),
                        "market" => EntityId::market(),
                        _ => EntityId::ipo(&corporation_sym),
                    };
                    let ci = *self.corp_idx.get(corporation_sym.as_str()).ok_or_else(|| {
                        GameError::new(format!("exchange: unknown corp {}", corporation_sym))
                    })?;
                    let found = self.corporations[ci]
                        .shares
                        .iter()
                        .position(|sh| !sh.president && sh.percent == percent && sh.owner == target);
                    match found {
                        Some(idx) => vec![idx],
                        None => Vec::new(),
                    }
                } else {
                    Vec::new()
                };
                Ok(Action::BuyShares {
                    entity_id,
                    corporation_sym,
                    shares: Vec::new(),
                    percent,
                    source,
                    share_indices,
                })
            }

            "SellShares" => {
                // The seller is the active player in a Stock round, but in an
                // Operating round the active entity is the operating
                // corporation and the seller is its PRESIDENT (emergency money
                // — round.py / factored_sell_shares). Mirror the enumerator's
                // seller resolution so the decoded entity is the president's
                // numeric id that `or_emergency_sell` expects; `current_actor_id()`
                // would yield the corp sym here and trip "Invalid player id".
                let entity_id = match self.round_state.active_entity_id.player_id() {
                    Some(pid) => pid.to_string(),
                    None => {
                        let sym = self
                            .round_state
                            .active_entity_id
                            .corp_sym()
                            .ok_or_else(|| {
                                GameError::new(
                                    "SellShares: active entity is neither player nor corporation",
                                )
                            })?;
                        let ci = *self.corp_idx.get(sym).ok_or_else(|| {
                            GameError::new(format!("SellShares: unknown corp {}", sym))
                        })?;
                        self.corporations[ci]
                            .president_id()
                            .ok_or_else(|| {
                                GameError::new(format!(
                                    "SellShares: corp {} has no president",
                                    sym
                                ))
                            })?
                            .to_string()
                    }
                };
                let corporation_sym = s(&la.entity, "corp")
                    .ok_or_else(|| GameError::new("SellShares LegalAction missing 'corp'"))?;
                // Count <-> percent conversion is in the corp's share UNIT
                // (1830: 10%).
                let unit = self
                    .corp_idx
                    .get(corporation_sym.as_str())
                    .map_or(10, |&ci| self.corporations[ci].share_unit());
                // The factored sell slot encodes the share count under "count"
                // (see factored_sell_shares); fall back to percent/unit for
                // any producer that only carries the percent.
                let num = i(&la.params, "count")
                    .or_else(|| i(&la.params, "percent").map(|p| p / unit as i64))
                    .ok_or_else(|| {
                        GameError::new("SellShares LegalAction missing 'count'/'percent'")
                    })?;
                Ok(Action::SellShares {
                    entity_id,
                    corporation_sym,
                    shares: Vec::new(),
                    percent: (num * unit as i64) as u8,
                    share_indices: Vec::new(),
                })
            }

            "PlaceToken" => {
                let entity_id = if is_company {
                    s(&la.entity, "private").ok_or_else(|| {
                        GameError::new("company PlaceToken LegalAction missing 'private'")
                    })?
                } else {
                    self.current_actor_id()?
                };
                let hex_id = s(&la.params, "hex")
                    .ok_or_else(|| GameError::new("PlaceToken LegalAction missing 'hex'"))?;
                let city_index = i(&la.params, "city").unwrap_or(0) as u8;
                Ok(Action::PlaceToken {
                    entity_id,
                    hex_id,
                    city_index,
                })
            }

            "LayTile" => {
                let entity_id = if is_company {
                    s(&la.entity, "private").ok_or_else(|| {
                        GameError::new("company LayTile LegalAction missing 'private'")
                    })?
                } else {
                    self.current_actor_id()?
                };
                let hex_id = s(&la.params, "hex")
                    .ok_or_else(|| GameError::new("LayTile LegalAction missing 'hex'"))?;
                let tile_name = s(&la.params, "tile")
                    .ok_or_else(|| GameError::new("LayTile LegalAction missing 'tile'"))?;
                let tile_id = self.available_tile_instance_id(&tile_name);
                let rotation = i(&la.params, "rotation").unwrap_or(0) as u8;
                Ok(Action::LayTile {
                    entity_id,
                    hex_id,
                    tile_id,
                    rotation,
                })
            }

            "BuyTrain" => {
                let entity_id = self.current_actor_id()?;
                let name = s(&la.entity, "train")
                    .ok_or_else(|| GameError::new("BuyTrain LegalAction missing 'train'"))?;
                let source = s(&la.entity, "source").unwrap_or_else(|| "depot".to_string());
                let exchange_name = s(&la.entity, "exchange"); // donor NAME (trade-in)
                let is_depot = source == "depot" || source == "discard";

                // The buy_train handler validates by EXACT train instance id
                // (it builds the legal set from depot/other-corp train `.id`s).
                // The factored LegalAction only carries the train NAME, so resolve
                // it to the concrete buyable instance, mirroring Python's
                // map_index_to_action (which returns the train object → its id).
                let (train_id, instance_price) = if !is_depot {
                    // Cross-corp: the named train on the selling corporation.
                    let ci = *self.corp_idx.get(source.as_str()).ok_or_else(|| {
                        GameError::new(format!("BuyTrain: unknown seller corp {}", source))
                    })?;
                    let tr = self.corporations[ci]
                        .trains
                        .iter()
                        .find(|t| t.name == name)
                        .ok_or_else(|| {
                            GameError::new(format!("BuyTrain: {} has no train {}", source, name))
                        })?;
                    (tr.id.clone(), tr.price)
                } else if la.depot_discarded {
                    // Discarded (face-value) pool train of this name.
                    let tr = self
                        .depot
                        .discarded
                        .iter()
                        .find(|t| t.name == name)
                        .ok_or_else(|| {
                            GameError::new(format!("BuyTrain: no discarded {} train", name))
                        })?;
                    (tr.id.clone(), tr.price)
                } else {
                    // Fresh depot train: first upcoming instance of this name
                    // (head-of-queue / phase-visible), matching Python's
                    // depot.depot_trains() first non-discarded entry.
                    let tr = self
                        .depot
                        .trains
                        .iter()
                        .find(|t| t.name == name)
                        .ok_or_else(|| {
                            GameError::new(format!("BuyTrain: no depot {} train", name))
                        })?;
                    (tr.id.clone(), tr.price)
                };

                let from = if is_depot { "depot".to_string() } else { source.clone() };

                // Trade-in: several donor variants collapse onto the single
                // trade-in slot, so the matched LegalAction's specific donor
                // is arbitrary. Mirror Python's map_index_to_action, which
                // AUTO-PICKS the lowest-tier owned donor. The donor preference
                // order comes from the bought train's exchange-discount map in
                // data order (["4","5","6"] for 1830's D — all $300, so the
                // price is unchanged). Resolve to that donor's instance id.
                let exchange_id = if exchange_name.is_some() {
                    let ci = *self.corp_idx.get(entity_id.as_str()).ok_or_else(|| {
                        GameError::new(format!("BuyTrain: unknown buyer corp {}", entity_id))
                    })?;
                    let donor_names: Vec<String> = self
                        .depot
                        .trains
                        .iter()
                        .chain(self.depot.discarded.iter())
                        .find(|t| t.id == train_id)
                        .map(|t| t.discount.iter().map(|(n, _)| n.clone()).collect())
                        .unwrap_or_default();
                    let donor_id = donor_names.iter().find_map(|dn| {
                        self.corporations[ci]
                            .trains
                            .iter()
                            .find(|t| &t.name == dn)
                            .map(|t| t.id.clone())
                    });
                    Some(donor_id.ok_or_else(|| {
                        GameError::new(format!(
                            "BuyTrain trade-in: buyer {} owns no discount donor for {}",
                            entity_id, name
                        ))
                    })?)
                } else {
                    None
                };

                // Price: trade-in / cross-corp take the slot's range (or sampled);
                // a plain depot buy uses the instance's fixed price.
                let price = if exchange_id.is_some() {
                    la.price_range
                        .map(|(lo, _)| lo)
                        .unwrap_or(instance_price as i64)
                } else if is_depot {
                    instance_price as i64
                } else {
                    sampled_price
                        .or_else(|| la.price_range.map(|(lo, _)| lo))
                        .ok_or_else(|| GameError::new("cross-corp BuyTrain has no price"))?
                };

                Ok(Action::BuyTrain {
                    entity_id,
                    train_name: train_id,
                    price: price as i32,
                    from,
                    // The train type, as 18xx.games records a purchase (1830
                    // trains have one variant each, named for the type).
                    variant: Some(name),
                    exchange: exchange_id,
                })
            }

            "DiscardTrain" => {
                let entity_id = self.current_actor_id()?;
                // The exact instance (the corp's first train of the slot's
                // type — the one the handler's by-name fallback would take),
                // so the logged id names a real train.
                let train_name = s(&la.params, "train_id")
                    .or_else(|| s(&la.entity, "train"))
                    .or_else(|| s(&la.params, "train"))
                    .ok_or_else(|| GameError::new("DiscardTrain LegalAction missing 'train'"))?;
                Ok(Action::DiscardTrain {
                    entity_id,
                    train_name,
                })
            }

            "Dividend" => {
                let entity_id = self.current_actor_id()?;
                let kind_str = s(&la.params, "kind")
                    .ok_or_else(|| GameError::new("Dividend LegalAction missing 'kind'"))?;
                Ok(Action::Dividend {
                    entity_id,
                    kind: DividendKind::parse(&kind_str)?,
                })
            }

            "BuyCompany" => {
                let entity_id = self.current_actor_id()?;
                let company_sym = s(&la.entity, "private")
                    .ok_or_else(|| GameError::new("BuyCompany LegalAction missing 'private'"))?;
                // Fixed min/max price slots carry their value in the range;
                // a sampled price (continuous) overrides.
                let price = sampled_price
                    .or_else(|| la.price_range.map(|(lo, _)| lo))
                    .ok_or_else(|| GameError::new("BuyCompany has no price"))?;
                Ok(Action::BuyCompany {
                    entity_id,
                    company_sym,
                    price: price as i32,
                })
            }

            "Bankrupt" => Ok(Action::Bankrupt {
                entity_id: self.current_actor_id()?,
            }),

            "RunRoutes" => {
                let corp_sym = self
                    .round_state
                    .active_entity_id
                    .corp_sym()
                    .ok_or_else(|| GameError::new("RunRoutes: current entity is not a corp"))?
                    .to_string();
                // Native optimal routing — replaces Python's
                // ActionHelper.auto_route_action. `or_process_run_routes` only
                // consumes the summed revenue; the per-route train, stops and
                // hex chains are what the logged 18xx.games dict records (and
                // what the Python engine needs to rebuild each route).
                let (candidates, train_ids, _total_revenue) = self.optimal_routes(&corp_sym);
                let routes = candidates
                    .into_iter()
                    .map(|r| {
                        let mut hexes: Vec<String> = Vec::new();
                        for n in &r.nodes {
                            if !hexes.contains(&n.hex_id) {
                                hexes.push(n.hex_id.clone());
                            }
                        }
                        RouteData {
                            train_name: train_ids[r.train_index].clone(),
                            hexes,
                            revenue: Some(r.revenue),
                            nodes: r
                                .nodes
                                .iter()
                                .map(|n| format!("{}-{}", n.hex_id, n.index))
                                .collect(),
                            connections: r.connections,
                        }
                    })
                    .collect();
                Ok(Action::RunRoutes {
                    entity_id: corp_sym,
                    routes,
                    extra_revenue: 0,
                })
            }

            other => Err(GameError::new(format!(
                "decode_index: unhandled LegalAction type {:?} at index {}",
                other, idx
            ))),
        }
    }
}

#[pymethods]
impl BaseGame {
    /// Decode a flat policy index into an action and apply it natively — the
    /// Rust replacement for `apply_action`'s Python `ActionMapper` round-trip.
    /// `price` supplies the sampled price for continuous-price slots.
    fn apply_action_index(&mut self, idx: u32, price: Option<i64>) -> PyResult<()> {
        let action = self.decode_index(idx, price).map_err(crate::pyerr::PyErr::from)?;
        self.process_action_native(&action).map_err(crate::pyerr::PyErr::from)?;
        Ok(())
    }

    /// Decode a flat policy index into an action's `to_map()` representation
    /// WITHOUT applying it. Used by the decode-parity harness to compare the
    /// native decode against Python's `map_index_to_action(...).to_dict()`.
    fn decode_index_to_map(
        &mut self,
        idx: u32,
        price: Option<i64>,
    ) -> PyResult<std::collections::HashMap<String, String>> {
        let action = self.decode_index(idx, price).map_err(crate::pyerr::PyErr::from)?;
        Ok(action.to_map())
    }

    /// The legal `(price_min, price_max)` range for a flat index, or `None` if
    /// the index is illegal or categorical (no price). Native replacement for
    /// reading `ActionMapper.get_legal_actions_factored(...)[1][idx]`.
    fn price_range_for_index(&mut self, idx: u32) -> PyResult<Option<(i64, i64)>> {
        Ok(self.legal_action_for_index(idx)?.and_then(|c| c.price_range))
    }

    /// Resolve the `ContinuousPriceHead` slot for a flat index:
    /// `(slot_index, price_min, price_max)`, or `None` for categorical /
    /// fixed-price slots that don't reach the head. Native replacement for
    /// `ActionMapper.price_head_slot_for_action`. The slot layout matches the
    /// Python head: [Bid×6 companies][BuyTrain×(8 corps·6 train types)]
    /// [BuyCompany×6 companies]. A title without a layout raises "not
    /// bridge-ready" instead of reading 1830's slot lists.
    fn price_head_slot_for_index(&mut self, idx: u32) -> PyResult<Option<(u32, i64, i64)>> {
        let lo = self.factored_layout()?;
        let Some(la) = self.legal_action_for_index(idx)? else { return Ok(None) };
        Ok(Self::legacy_price_head_slot(lo, &la))
    }
}

impl BaseGame {
    /// The legacy price head's slot of a factored action, over the layout's
    /// title lists (company / corporation / train-type order):
    /// `(slot_index, price_min, price_max)`, `None` for categorical /
    /// fixed-price actions.
    fn legacy_price_head_slot(
        lo: &crate::action_index::SlotLayout,
        la: &LegalAction,
    ) -> Option<(u32, i64, i64)> {
        let companies = &lo.company_offsets;
        let corps = &lo.corporation_offsets;
        let trains = &lo.train_type_offsets;
        // Any price-bearing slot maps to the head; a degenerate (min == max)
        // range still yields a slot with price_min == price_max, matching
        // Python's `price_head_slot_for_action`. (The sole caller,
        // `_extract_price_targets`, short-circuits on min == max before reaching
        // here, so this only matters for direct / parity-audit callers.)
        let (min, max) = match la.price_range {
            Some((lo, hi)) => (lo, hi),
            None => return None,
        };
        let slot = match la.action_type.as_str() {
            "Bid" => {
                let c = la.entity.get("private").and_then(|v| v.as_str())?;
                companies.iter().position(|x| *x == c)? as u32
            }
            "BuyCompany" => {
                let c = la.entity.get("private").and_then(|v| v.as_str())?;
                let ci = companies.iter().position(|x| *x == c)?;
                (companies.len() + corps.len() * trains.len() + ci) as u32
            }
            "BuyTrain" => {
                // Only cross-corp buys reach the head; depot/discard are fixed.
                let src = la.entity.get("source").and_then(|v| v.as_str())?;
                if src == "depot" || src == "discard" {
                    return None;
                }
                let ci = corps.iter().position(|x| *x == src)?;
                let train = la.entity.get("train").and_then(|v| v.as_str())?;
                let ti = trains.iter().position(|x| *x == train)?;
                (companies.len() + ci * trains.len() + ti) as u32
            }
            _ => return None,
        };
        Some((slot, min, max))
    }
}
