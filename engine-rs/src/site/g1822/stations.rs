//! The city of each station of the 1822 family (Ruby's `token.city`), which engine-rs's `Token` doesn't keep (it
//! names only the hex, `city_hex_id`): the shadow key's `corps.<sym>.tokens` ("<hex>-<city index>", Ruby
//! `token_place`). Recorded in the site layer around every engine action (`SiteGame::apply_engine`), as 1867's
//! `TokenCities` are: a station still standing keeps its city (through a tile laid on its hex: the engine's own
//! `Hex#city_map_for`, `g1822_city_map`), a station newly placed takes the city of its hex that newly holds one of the
//! company's tokens. Two stations of one company on one hex -- London's M38 after a London minor's `replace`
//! acquisition (`acquire_entity_minor`: the minor's token becomes the major's last used one) -- keep their own cities
//! in the company's token order, where a guess from the hex alone can't tell them apart (production game 41's SECR,
//! action 1030 on: Ruby [M38-5, ..., M38-4]).

use crate::entities::Token;
use crate::game::BaseGame;
use crate::graph::Tile;
use std::collections::{BTreeMap, HashMap};

/// Per company, each of its tokens' city, aligned with the engine's `corporation.tokens` (None: not in use, or not
/// known yet).
#[derive(Clone, Debug, Default)]
pub struct Stations {
    pub map: BTreeMap<String, Vec<Option<(String, usize)>>>,
}

/// A token as the records compare it: (in use, hex, price, type).
type TokSig = (bool, String, i32, String);

/// What the update needs of the position before an action.
pub struct Before {
    tokens: HashMap<String, Vec<TokSig>>,
    /// Each company's stations on the board: (hex, city) -> how many of its tokens the city holds
    held: HashMap<String, HashMap<(String, usize), usize>>,
    /// The tile a `lay_tile` replaces (its hex index), for the city map
    laid: Option<(usize, Tile)>,
}

fn tok_sig(t: &Token) -> TokSig {
    (t.used, t.city_hex_id.clone(), t.price, t.token_type.clone())
}

/// Every company's stations on the board (a city's slots and its extra tokens, Ruby `City#extra_tokens`: 1822CA's P10
/// Winnipeg token), by company.
fn held(game: &BaseGame) -> HashMap<String, HashMap<(String, usize), usize>> {
    let mut out: HashMap<String, HashMap<(String, usize), usize>> = HashMap::new();
    for h in &game.hexes {
        for (ci, c) in h.tile.cities.iter().enumerate() {
            for t in c.tokens.iter().flatten().chain(c.extra_tokens.iter()) {
                *out.entry(t.corporation_id.clone()).or_default().entry((h.id.clone(), ci)).or_default() += 1;
            }
        }
    }
    out
}

pub fn before(game: &BaseGame, laid_hex: Option<&str>) -> Before {
    let tokens = game.corporations.iter().map(|c| (c.sym.clone(), c.tokens.iter().map(tok_sig).collect())).collect();
    let laid = laid_hex.and_then(|h| game.hex_idx.get(h)).map(|&hi| (hi, game.hexes[hi].tile.clone()));
    Before { tokens, held: held(game), laid }
}

impl Stations {
    /// After an engine action: each company's records follow its tokens (`before` the position before it).
    pub fn update(&mut self, b: &Before, game: &BaseGame) {
        let held_after = held(game);
        // (a tile laid: the old cities' indices on the new tile, as the engine moved the stations)
        let remap = b.laid.as_ref().map(|(hi, old)| (game.hexes[*hi].id.clone(), BaseGame::g1822_city_map(old, &game.hexes[*hi].tile)));
        let moved = |(h, ci): (String, usize)| -> Option<(String, usize)> {
            match &remap {
                Some((rh, map)) if *rh == h => map.get(ci).copied().flatten().map(|c| (h, c)),
                _ => Some((h, ci)),
            }
        };
        let none: HashMap<(String, usize), usize> = HashMap::new();
        for c in &game.corporations {
            let after: Vec<TokSig> = c.tokens.iter().map(tok_sig).collect();
            let before_toks = b.tokens.get(&c.sym).cloned().unwrap_or_default();
            let old = self.map.remove(&c.sym).unwrap_or_default();
            let held_now = held_after.get(&c.sym).unwrap_or(&none);
            if after.iter().all(|t| !t.0) {
                if !after.is_empty() {
                    self.map.insert(c.sym.clone(), vec![None; after.len()]);
                }
                continue;
            }
            let rec_of = |i: usize| old.get(i).cloned().flatten().and_then(|r| moved(r));
            // which token now is which before: the same list (each token's price and type unchanged), index by index;
            // a list rebuilt (G1822#acquire_entity_minor's `replace`: the used tokens in their order, the new one, the
            // unused by price) or grown or shrunk: the tokens in use in their order, hex by hex
            let mut rec: Vec<Option<(String, usize)>> = vec![None; after.len()];
            let same = before_toks.len() == after.len() && before_toks.iter().zip(&after).all(|(x, y)| x.2 == y.2 && x.3 == y.3);
            if same {
                for (i, (x, y)) in before_toks.iter().zip(&after).enumerate() {
                    if x.0 && y.0 && x.1 == y.1 {
                        rec[i] = rec_of(i);
                    }
                }
            } else {
                let used_before: Vec<(usize, &String)> = before_toks.iter().enumerate().filter(|(_, t)| t.0).map(|(i, t)| (i, &t.1)).collect();
                let mut from = 0;
                for (i, y) in after.iter().enumerate().filter(|(_, t)| t.0) {
                    if let Some(k) = (from..used_before.len()).find(|&k| *used_before[k].1 == y.1) {
                        rec[i] = rec_of(used_before[k].0);
                        from = k + 1;
                    }
                }
            }
            // a record stands while its city still holds one of the company's tokens not claimed by another record
            let mut claimed: HashMap<(String, usize), usize> = HashMap::new();
            for (i, r) in rec.iter_mut().enumerate() {
                let Some(place) = r.clone() else { continue };
                let ok = after[i].0 && after[i].1 == place.0 && claimed.get(&place).copied().unwrap_or(0) < held_now.get(&place).copied().unwrap_or(0);
                if ok {
                    *claimed.entry(place).or_default() += 1;
                } else {
                    *r = None;
                }
            }
            // the stations not accounted for take the cities of their hex holding the company's tokens no record claims:
            // a city newly holding one first (the station just placed), then by index
            let mut held_before: HashMap<(String, usize), usize> = HashMap::new();
            for (place, n) in b.held.get(&c.sym).unwrap_or(&none) {
                if let Some(p) = moved(place.clone()) {
                    *held_before.entry(p).or_default() += n;
                }
            }
            for i in 0..after.len() {
                if !after[i].0 || rec[i].is_some() || after[i].1.is_empty() {
                    continue;
                }
                let hex = &after[i].1;
                let mut cands: Vec<(bool, usize)> = held_now
                    .iter()
                    .filter(|(place, n)| place.0 == *hex && claimed.get(*place).copied().unwrap_or(0) < **n)
                    .map(|(place, n)| (held_before.get(place).copied().unwrap_or(0) >= *n, place.1))
                    .collect();
                cands.sort();
                if let Some(&(_, ci)) = cands.first() {
                    let place = (hex.clone(), ci);
                    *claimed.entry(place.clone()).or_default() += 1;
                    rec[i] = Some(place);
                }
            }
            self.map.insert(c.sym.clone(), rec);
        }
    }

    /// The city of a company's token `i` (in use on `hex`), when recorded.
    pub fn city(&self, sym: &str, i: usize, hex: &str) -> Option<usize> {
        match self.map.get(sym).and_then(|l| l.get(i)).cloned().flatten() {
            Some((h, ci)) if h == hex => Some(ci),
            _ => None,
        }
    }
}
