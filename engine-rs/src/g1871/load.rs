//! The stock-round check's loader (`scripts/g1871_sr_check.py`, a test
//! tool): the engine's state set from Ruby's, as `scripts/g1871_ruby_sr.rb`
//! dumps it when Ruby starts a stock round (`stock_round`, after the round
//! counter, before the round is built), then the stock round built and set
//! up as Ruby does (`Round::Stock.new`, G1871's `setup`). The operating round
//! is a later stage, so this is how the stock rounds after the first are
//! checked action by action against Ruby: every stock round of a recorded
//! game starts from Ruby's state.
//!
//! What a stock round reads is loaded: the players (order, cash), the Union
//! Bank, the bank, the cert limit, the phase, the turn and the round counter,
//! the companies (owner, value, revenue, closed; each holder's list), every
//! corporation (price cell and its place in the cell's stack, par, cash,
//! floated, ipoed, operated, closed, president, name, float percent,
//! capitalization, tokens, trains, companies), every certificate (percent,
//! owner, president, buyable; each holder's order; a PEIR share out of
//! `@peir_shares` is deleted), `share_holders`, the PEIR's shares and their
//! percent, the tranches, the par prices left, the cities' tokens (with
//! Ruby's slot counts) and reservations, the blockers, the depot, Ruby's RNG.
//! Not loaded (no stock-round rule reads them): the laid tiles, the routes'
//! history, the trains' run state.

use serde_json::Value;

use crate::actions::GameError;
use crate::entities::{EntityId, Token, Train};
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::shares::ub_id;
use super::{err, RoundKind, RoundSt, NEUTRAL, PEIR};

fn owner_of(v: &Value) -> EntityId {
    match v.as_str() {
        None => EntityId::none(),
        Some("market") => EntityId::market(),
        Some("bank") => EntityId::bank(),
        Some(s) => EntityId(s.to_string()),
    }
}

fn cell_of(v: &Value) -> Option<(usize, usize)> {
    let a = v.as_array()?;
    Some((a.get(1)?.as_u64()? as usize, a.get(2)?.as_u64()? as usize))
}

fn train_of(id: &str) -> Option<Train> {
    let name = id.rsplit_once('-').map_or(id, |(n, _)| n);
    let td = data::trains().into_iter().find(|t| t.name == name)?;
    let mut t = Train::new(td.name.to_string(), td.distance, td.price);
    t.id = id.to_string();
    Some(t)
}

impl BaseGame {
    /// Load Ruby's state at a stock round's start (see the module docs) and
    /// build that stock round.
    pub(crate) fn g1871_load_for_stock_round_value(&mut self, v: &Value) -> Result<(), GameError> {
        if self.g1871.is_none() {
            return err("not a 1871 game");
        }
        let get = |k: &str| v.get(k).cloned().unwrap_or(Value::Null);

        // the players: Ruby's order, cash, passes
        let order: Vec<u32> = get("order").as_array().map_or_else(Vec::new, |a| a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect());
        let mut players = std::mem::take(&mut self.players);
        let mut out = Vec::new();
        for pid in &order {
            if let Some(k) = players.iter().position(|p| p.id == *pid) {
                out.push(players.remove(k));
            }
        }
        out.extend(players);
        self.players = out;
        self.player_order = self.players.iter().map(|p| p.id).collect();
        self.priority_deal_player = self.players[0].id;
        let mut passed = Vec::new();
        for p in get("players").as_array().cloned().unwrap_or_default() {
            let pid = p["id"].as_u64().unwrap_or(0) as u32;
            let cash = p["cash"].as_i64().unwrap_or(0) as i32;
            if let Some(pl) = self.players.iter_mut().find(|x| x.id == pid) {
                pl.cash = cash;
            }
            if p["passed"].as_bool().unwrap_or(false) {
                passed.push(pid);
            }
        }
        self.turn = get("turn").as_u64().unwrap_or(1) as u32;
        self.bank.cash = get("bank").as_i64().unwrap_or(0) as i32;
        self.finished = get("finished").as_bool().unwrap_or(false);
        // the phase
        let phase = get("phase").as_str().unwrap_or("").to_string();
        if let Some(pd) = data::phases().into_iter().find(|p| p.name == phase) {
            self.phase = crate::core::Phase::new(
                pd.name.to_string(),
                pd.operating_rounds,
                pd.train_limit,
                pd.tiles.iter().map(|s| s.to_string()).collect(),
            );
        }
        // the depot
        self.depot.trains =
            get("depot").as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().and_then(train_of)).collect();

        let default_cert = data::cert_limit(self.players.len() as u8) as i32;
        let cert = get("cert_limit").as_i64().map(|c| c as i32);
        {
            let st = self.g71m();
            st.passed_players = passed;
            st.round_counter = get("round_counter").as_u64().unwrap_or(0) as u32;
            st.ub_cash = get("ub")["cash"].as_i64().unwrap_or(0) as i32;
            st.cert_limit = cert.filter(|&c| c != default_cert);
            st.rng.state = get("rand").as_u64().unwrap_or(st.rng.state);
            st.leniencies.clear();
            st.game_end_reason = None;
            st.pending = None;
            st.player_companies.clear();
            st.unsold.clear();
            st.corp_companies.clear();
        }

        // the companies
        for c in get("companies").as_array().cloned().unwrap_or_default() {
            let sym = c["sym"].as_str().unwrap_or("");
            let Some(i) = self.g1871_co_idx(sym) else { continue };
            self.companies[i].value = c["value"].as_i64().unwrap_or(0) as i32;
            self.companies[i].revenue = c["revenue"].as_i64().unwrap_or(0) as i32;
            self.companies[i].closed = c["closed"].as_bool().unwrap_or(false);
            self.companies[i].owner = owner_of(&c["owner"]);
        }
        if let Some(m) = get("player_companies").as_object() {
            for (k, list) in m {
                let pid: u32 = k.parse().unwrap_or(0);
                let v: Vec<String> = list.as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
                self.g71m().player_companies.insert(pid, v);
            }
        }
        if let Some(m) = get("piles").as_object() {
            for (k, list) in m {
                let pid: u32 = k.parse().unwrap_or(0);
                let v: Vec<String> = list.as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
                self.g71m().unsold.insert(pid, v);
            }
        }

        // the market: par prices left, the cells' stacks
        let initial = super::market::Market::new(data::MARKET);
        let pars: Vec<(usize, usize)> = get("par_prices").as_array().cloned().unwrap_or_default().iter().filter_map(cell_of).collect();
        let mut market = initial.clone();
        for at in initial.par_prices.iter() {
            if !pars.contains(at) {
                market.remove_par(*at);
            }
        }
        market.par_prices = pars;
        let corps_v = get("corps");
        let mut stacks: Vec<((usize, usize), usize, String)> = Vec::new();
        let peir_shares: Vec<String> =
            get("peir_shares").as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
        {
            let st = self.g71m();
            st.market = market;
            st.peir_shares = peir_shares.clone();
            st.tranches = get("tranches")
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|t| t.as_array().cloned().unwrap_or_default().iter().map(|c| c.as_str().map(str::to_string)).collect())
                .collect();
            st.current_tranch_index = get("current_tranch_index").as_u64().unwrap_or(0) as usize;
        }

        // the corporations
        let syms = self.g71().corporations.clone();
        for sym in &syms {
            let Some(cv) = corps_v.get(sym) else { continue };
            let price = cell_of(&cv["cell"]);
            if let (Some(at), Some(k)) = (price, cv["stack"].as_u64()) {
                stacks.push((at, k as usize, sym.clone()));
            }
            {
                let n_peir = peir_shares.len() as i32;
                let st = self.g71m();
                let cs = st.corps.get_mut(sym).unwrap();
                cs.price = price;
                cs.par = cell_of(&cv["par"]);
                cs.ipoed = cv["ipoed"].as_bool().unwrap_or(false);
                cs.operated = cv["operated"].as_bool().unwrap_or(false);
                cs.owner = owner_of(&cv["owner"]);
                cs.full_name = cv["full_name"].as_str().unwrap_or("").to_string();
                cs.float_percent = cv["float_percent"].as_i64().unwrap_or(60) as i32;
                cs.capitalization = cv["capitalization"].as_str().unwrap_or("full").to_string();
                cs.forced_share_percent = if sym == PEIR && n_peir > 0 && n_peir < 5 { Some(100 / n_peir) } else { None };
                let comps: Vec<String> =
                    cv["companies"].as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
                if !comps.is_empty() {
                    st.corp_companies.insert(sym.clone(), comps);
                }
            }
            let ci = self.g1871_ci(sym);
            let c = &mut self.corporations[ci];
            c.cash = cv["cash"].as_i64().unwrap_or(0) as i32;
            c.floated = cv["fl"].as_bool().unwrap_or(false);
            c.closed = cv["closed"].as_bool().unwrap_or(false);
            c.trains = cv["tr"].as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().and_then(train_of)).collect();
            // tokens: Ruby's list (destroyed tokens are out of it)
            let locs: Vec<Option<String>> = cv["tokens"].as_array().cloned().unwrap_or_default().iter().map(|x| x.as_str().map(str::to_string)).collect();
            c.tokens.truncate(locs.len());
            while c.tokens.len() < locs.len() {
                let mut t = Token::new(sym.clone(), if sym == PEIR { 0 } else { 80 });
                t.used = false;
                c.tokens.push(t);
            }
            for (t, loc) in c.tokens.iter_mut().zip(locs.iter()) {
                match loc {
                    Some(l) => {
                        t.used = true;
                        t.city_hex_id = l.rsplit_once('-').map_or(l.as_str(), |(h, _)| h).to_string();
                    }
                    None => {
                        t.used = false;
                        t.city_hex_id.clear();
                    }
                }
            }
        }
        stacks.sort_by_key(|(at, k, _)| (*at, *k));
        for (at, _, sym) in stacks {
            self.g71m().market.arrive(&sym, at);
        }

        // the certificates: percent, owner, president, buyable; each holder's
        // order; share_holders
        let mut seq_order: Vec<(String, String)> = Vec::new(); // (holder, share id) in each holder's order
        for sym in &syms {
            let Some(cv) = corps_v.get(sym) else { continue };
            for s in cv["shares"].as_array().cloned().unwrap_or_default() {
                let id = s[0].as_str().unwrap_or("");
                let Some(i) = self.g1871_share_by_id(id) else { return err(format!("1871 load: no share {id}")) };
                let st = self.g71m();
                let sh = &mut st.shares.all[i];
                sh.percent = s[1].as_i64().unwrap_or(10) as i32;
                sh.owner = owner_of(&s[2]);
                sh.buyable = s[4].as_bool().unwrap_or(true);
                sh.deleted = *sym == PEIR && !peir_shares.iter().any(|p| p == id);
            }
            if let Some(m) = cv["owner_order"].as_object() {
                for (holder, ids) in m {
                    for id in ids.as_array().cloned().unwrap_or_default() {
                        if let Some(id) = id.as_str() {
                            seq_order.push((holder.clone(), id.to_string()));
                        }
                    }
                }
            }
            let holders: Vec<(EntityId, i32)> = cv["holders"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|h| (owner_of(&h[0]), h[1].as_i64().unwrap_or(0) as i32))
                .collect();
            self.g71m().shares.holders.insert(sym.clone(), holders);
        }
        for (_, id) in seq_order {
            if let Some(i) = self.g1871_share_by_id(&id) {
                let st = self.g71m();
                let seq = st.shares.next_seq;
                st.shares.next_seq += 1;
                st.shares.all[i].seq = seq;
            }
        }

        // the cities: tokens (Ruby's slots), reservations, blockers
        for h in self.hexes.iter_mut() {
            for c in h.tile.cities.iter_mut() {
                for t in c.tokens.iter_mut() {
                    *t = None;
                }
            }
        }
        if let Some(m) = get("city_tokens").as_object() {
            for (hex, cities) in m {
                let Some(&hi) = self.hex_idx.get(hex.as_str()) else { continue };
                for (ci, slots) in cities.as_array().cloned().unwrap_or_default().iter().enumerate() {
                    let Some(city) = self.hexes[hi].tile.cities.get_mut(ci) else { continue };
                    let slots = slots.as_array().cloned().unwrap_or_default();
                    city.tokens = slots
                        .iter()
                        .map(|x| {
                            x.as_str().map(|corp| {
                                let mut t = Token::new(corp.to_string(), 0);
                                t.used = true;
                                t.city_hex_id = hex.clone();
                                if corp == NEUTRAL {
                                    t.token_type = "neutral".to_string();
                                }
                                t
                            })
                        })
                        .collect();
                }
            }
        }
        let mut res = std::collections::BTreeMap::new();
        if let Some(m) = get("reservations").as_object() {
            for (k, list) in m {
                let v: Vec<Option<String>> = list.as_array().cloned().unwrap_or_default().iter().map(|x| x.as_str().map(str::to_string)).collect();
                res.insert(k.clone(), v);
            }
        }
        let mut blockers = std::collections::BTreeMap::new();
        if let Some(m) = get("blockers").as_object() {
            for (k, list) in m {
                let v: Vec<String> = list.as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
                blockers.insert(k.clone(), v);
            }
        }
        {
            let st = self.g71m();
            st.city_reservations = res;
            st.blockers = blockers;
            let _ = ub_id();
        }

        // Round::Stock.new (the players; its steps' setup) and its setup
        let ents: Vec<u32> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
        self.g71m().round = RoundSt::new(RoundKind::Stock, 1, ents);
        self.g1871_stock_setup()?;
        if self.g1871_round_finished() {
            self.g1871_transition_loop(None)?;
        }
        self.g1871_sync_round_view();
        Ok(())
    }
}
