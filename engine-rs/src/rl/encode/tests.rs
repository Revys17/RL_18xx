//! Cargo tests of the token encoder: schema and vocabulary coverage per
//! title, geometry, and invariants over random walks of 1830 (2-6 players),
//! 1867 (3-6), the 1822 family (their player ranges up to 6) and 1846 (3-5:
//! its blind draft's hidden picks, the receivership mover, step 1's index
//! fuzz walks). The
//! throughput comparison with the 1830 encoder is `bench_*` (ignored; run
//! with `--release --ignored --nocapture`).

use std::collections::{HashMap, HashSet};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::schema::*;
use super::spec::*;
use super::*;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

// ---------------------------------------------------------------------------
// games and walks
// ---------------------------------------------------------------------------

fn new_game(title: &str, players: usize, seed: u64) -> BaseGame {
    // 1822-family corporations are named "1".."30": players need ids above.
    let ids: Vec<u32> = (0..players as u32).map(|i| 1001 + i).collect();
    let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {}", i - 1000))).collect();
    BaseGame::build_seeded(title, ids, names, Vec::new(), Some(seed))
}

fn player_range(title: &str) -> std::ops::RangeInclusive<usize> {
    match title {
        "1830" => 2..=6,
        "1867" => 3..=6,
        "1846" => 3..=5,
        crate::title::g1871_data::TITLE => 3..=4,
        t => {
            // every title targets 3-6 players
            let (lo, hi) = crate::title::resolve(t).g1822_family().map_or((3, 6), |f| f.player_range);
            (lo as usize).max(3)..=(hi as usize).min(MAX_SEATS)
        }
    }
}

/// One random legal move applied; false when the game is over or stuck.
fn step(g: &mut BaseGame, rng: &mut StdRng) -> bool {
    if g.finished {
        return false;
    }
    let pick = |n: usize, rng: &mut StdRng| rng.gen_range(0..n);
    match g.title.as_str() {
        "1830" => {
            let choices = g.get_factored_choices_impl();
            let mut applicable: Vec<_> = choices
                .iter()
                .filter(|c| !(c.action_type == "PlaceToken" && c.params.get("slot").map_or(false, |s| s.is_null())))
                .collect();
            // the factored enumeration's order is not the same run to run (a
            // token's city choices come out of a hash map): sort by layout
            // index so a seeded walk is reproducible
            applicable.sort_by_key(|c| crate::action_index::legal_action_to_index(c));
            if applicable.is_empty() {
                return false;
            }
            // non-pass moves favoured so walks reach the late game
            let non_pass: Vec<_> = applicable.iter().filter(|c| c.action_type != "Pass").collect();
            let la = if !non_pass.is_empty() && rng.gen::<f64>() < 0.75 {
                *non_pass[pick(non_pass.len(), rng)]
            } else {
                applicable[pick(applicable.len(), rng)]
            };
            let Some(idx) = crate::action_index::legal_action_to_index(la) else { return false };
            let price = la.price_range.map(|(lo, hi)| rng.gen_range(lo..=hi));
            let company_offset = crate::action_index::layout().action_offsets["CompanyBuyShares"];
            match g.build_action(la, idx, idx >= company_offset, price) {
                Ok(a) => g.process_action_internal(&a).is_ok(),
                Err(_) => false,
            }
        }
        "1867" => {
            let moves = g.g1867_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
            if moves.is_empty() {
                return false;
            }
            let m = crate::g1867::fuzz::pick(&moves, rng);
            g.g1867_apply_move(&m).is_ok()
        }
        "1846" => {
            let moves = g.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
            if moves.is_empty() {
                return false;
            }
            let non_pass: Vec<_> = moves.iter().filter(|m| m.action.action_type() != "pass").collect();
            let m = if !non_pass.is_empty() && rng.gen::<f64>() < 0.75 {
                non_pass[pick(non_pass.len(), rng)].clone()
            } else {
                moves[pick(moves.len(), rng)].clone()
            };
            let m = match &m.price {
                Some(r) if r.hi > r.lo => {
                    let k = (r.hi - r.lo) / r.step.max(1);
                    m.with_price(r.lo + rng.gen_range(0..=k.min(40)) * r.step)
                }
                _ => m,
            };
            g.g1846_apply_move(&m).is_ok()
        }
        _ => {
            let moves = g.g1822_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
            if moves.is_empty() {
                return false;
            }
            let non_pass: Vec<_> = moves.iter().filter(|m| m.action.action_type() != "pass").collect();
            let m = if !non_pass.is_empty() && rng.gen::<f64>() < 0.75 {
                non_pass[pick(non_pass.len(), rng)].clone()
            } else {
                moves[pick(moves.len(), rng)].clone()
            };
            let m = match &m.price {
                Some(r) if r.hi > r.lo => {
                    let k = (r.hi - r.lo) / r.step.max(1);
                    m.with_price(r.lo + rng.gen_range(0..=k.min(40)) * r.step)
                }
                _ => m,
            };
            g.g1822_apply_move(&m).is_ok()
        }
    }
}

// ---------------------------------------------------------------------------
// invariants
// ---------------------------------------------------------------------------

#[derive(Default, Debug)]
struct Stats {
    positions: usize,
    finished_games: usize,
    relations: usize,
    max_relations: usize,
    step_kinds: HashSet<&'static str>,
    round_kinds: HashSet<&'static str>,
    tokens_seen: usize,
    reservations_seen: usize,
    /// 1867: step kind disagreed with every generated move's step.
    step_mismatch: usize,
    step_checked: usize,
    mismatch_kinds: HashMap<String, usize>,
}

fn check(g: &BaseGame, enc: &TokenEncoding, stats: &mut Stats) {
    let spec = rl_spec_for(&g.title);
    let (h, e) = (spec.num_hexes(), spec.num_entities);
    let np = g.players.len();
    let ctx = format!("{} {}p move {}", g.title, np, g.action_log.len());
    assert_eq!(enc.num_hexes, h);
    assert_eq!(enc.num_entities, e);
    assert_eq!(enc.hex_feat.len(), h * F_HEX);
    assert_eq!(enc.hex_ptr.len(), h * S_MAX);
    assert_eq!(enc.hex_res.len(), h * S_MAX);
    assert_eq!(enc.hex_slot_city.len(), h * S_MAX);
    assert_eq!(enc.hex_ids.len(), h * 2);
    assert_eq!(enc.ent_type.len(), e);
    assert_eq!(enc.ent_feat.len(), e * F_ENT);
    assert_eq!(enc.ent_ptr.len(), e * P_ENT);
    assert_eq!(enc.ent_hex.len(), e * P_HEX);
    assert_eq!(enc.rel.len(), enc.rel_val.len() * 3);
    assert_eq!(enc.truncated_slots, 0, "{ctx}: tokens beyond S_MAX");

    for (k, v) in enc.hex_feat.iter().chain(&enc.ent_feat).chain(&enc.rel_val).enumerate() {
        assert!(v.is_finite() && v.abs() <= FEATURE_CLIP, "{ctx}: feature {k} = {v}");
    }

    // entity types: static, seats beyond the player count padded
    let types = spec.entity_types();
    for j in 0..e {
        let expect = if (1..=MAX_SEATS).contains(&j) && j - 1 >= np { ENT_PAD } else { types[j] };
        assert_eq!(enc.ent_type[j], expect, "{ctx}: entity {j} type");
    }
    // padded tokens are all zero / none
    for j in 0..e {
        if enc.ent_type[j] == ENT_PAD {
            assert!(enc.ent_feat[j * F_ENT..(j + 1) * F_ENT].iter().all(|&v| v == 0.0));
            assert!(enc.ent_ptr[j * P_ENT..(j + 1) * P_ENT].iter().all(|&v| v == PTR_NONE));
        }
        // features beyond the type's schema stay zero
        let n = entity_features(enc.ent_type[j]).len();
        assert!(enc.ent_feat[j * F_ENT + n..(j + 1) * F_ENT].iter().all(|&v| v == 0.0), "{ctx}: entity {j} tail");
    }
    let is_corp = |x: i32| x >= 0 && (x as usize) < e && matches!(enc.ent_type[x as usize], ENT_MAJOR | ENT_MINOR | ENT_NATIONAL);
    let is_1846 = g.g1846.is_some();
    // 1871 (v5): the Union Bank -- Ruby's pseudo-player -1, not a seat -- is its company's token: a holder of shares
    // (as 1822's tax haven) and the president of a corporation it presides
    let is_1871 = g.g1871.is_some();
    let is_seat = |x: i32| x >= 1 && (x as usize) <= MAX_SEATS && enc.ent_type[x as usize] == ENT_PLAYER;
    let valid = |x: i32| x >= 0 && (x as usize) < e && enc.ent_type[x as usize] != ENT_PAD;

    // hex pointers
    for i in 0..h {
        let ncity = {
            let gi = g.hex_idx[spec.hex_coords[i]];
            g.hexes[gi].tile.cities.len() as i32
        };
        for s in 0..S_MAX {
            let k = i * S_MAX + s;
            let (p, r, c) = (enc.hex_ptr[k], enc.hex_res[k], enc.hex_slot_city[k]);
            assert!(p == PTR_NONE || p == PTR_NEUTRAL || is_corp(p), "{ctx}: hex {i} slot {s} ptr {p}");
            // (1846: a company may hold a slot, C&WI's in Chicago)
            let is_co = |x: i32| x >= 0 && matches!(enc.ent_type[x as usize], ENT_PRIVATE);
            assert!(r == PTR_NONE || is_corp(r) || (is_1846 && is_co(r)), "{ctx}: hex {i} slot {s} reservation {r}");
            assert!(c >= -1 && c < ncity, "{ctx}: hex {i} slot {s} city {c} of {ncity}");
            if c < 0 {
                assert_eq!(p, PTR_NONE);
                assert_eq!(r, PTR_NONE);
            }
            if p >= 0 || p == PTR_NEUTRAL {
                stats.tokens_seen += 1;
            }
            if r >= 0 {
                stats.reservations_seen += 1;
            }
        }
        let (label, tile) = (enc.hex_ids[i * 2], enc.hex_ids[i * 2 + 1]);
        assert!(label >= 0 && (label as usize) < LABELS.len() + 2);
        assert!(tile >= 0 && (tile as usize) <= spec.num_tiles() + 1);
        assert_ne!(label, 1, "{ctx}: hex {} label not in the vocabulary", spec.hex_coords[i]);
    }
    // every token on the map shows up exactly once
    let placed: usize = g.hexes.iter().flat_map(|hx| hx.tile.cities.iter()).map(|c| c.all_tokens().count()).sum();
    let ptrs = enc.hex_ptr.iter().filter(|&&p| p != PTR_NONE).count();
    assert_eq!(ptrs, placed, "{ctx}: tokens on the map vs pointers");

    // entity pointers
    for j in 0..e {
        for col in 0..P_ENT {
            let p = enc.ent_ptr[j * P_ENT + col];
            assert!(p == PTR_NONE || valid(p), "{ctx}: entity {j} ptr[{col}] = {p}");
        }
        for col in 0..P_HEX {
            let p = enc.ent_hex[j * P_HEX + col];
            assert!(p == PTR_NONE || (p >= 0 && (p as usize) < h), "{ctx}: entity {j} hex[{col}] = {p}");
        }
        let owner = enc.ent_ptr[j * P_ENT];
        match enc.ent_type[j] {
            ENT_MAJOR | ENT_MINOR | ENT_NATIONAL => assert!(
                owner == PTR_NONE || is_seat(owner) || (is_1871 && enc.ent_type[owner as usize] == ENT_PRIVATE),
                "{ctx}: entity {j} owner {owner}"
            ),
            ENT_PRIVATE | ENT_CONCESSION | ENT_MINOR_PROXY => assert!(owner == PTR_NONE || is_seat(owner) || is_corp(owner)),
            ENT_TRAIN => {
                for col in 2..4 {
                    let p = enc.ent_ptr[j * P_ENT + col];
                    assert!(p == PTR_NONE || enc.ent_type[p as usize] == ENT_PHASE);
                }
            }
            ENT_PHASE => {
                let p = enc.ent_ptr[j * P_ENT + 2];
                assert!(p == PTR_NONE || enc.ent_type[p as usize] == ENT_TRAIN);
            }
            _ => {}
        }
    }

    // relations
    let is_family = g.g1822.is_some();
    let n_rel = enc.num_relations();
    stats.relations += n_rel;
    stats.max_relations = stats.max_relations.max(n_rel);
    let mut seen = HashSet::new();
    for r in 0..n_rel {
        let (s, d, k) = (enc.rel[r * 3], enc.rel[r * 3 + 1], enc.rel[r * 3 + 2]);
        assert!(valid(s) && valid(d), "{ctx}: relation {r} ({s}, {d}, {k})");
        assert!(k > REL_PAD && (k as usize) < RELATION_KINDS.len());
        assert!(seen.insert((s, d, k)), "{ctx}: duplicate relation ({s}, {d}, {k})");
        let is_company = |x: i32| matches!(enc.ent_type[x as usize], ENT_PRIVATE | ENT_CONCESSION | ENT_MINOR_PROXY);
        match k {
            // a company holds shares only as the 1822 family's tax haven
            REL_SHARES => assert!(is_corp(d) && (is_seat(s) || is_corp(s) || ((is_family || is_1871) && is_company(s)))),
            REL_PRESIDENT => assert!((is_seat(s) || (is_1871 && is_company(s))) && is_corp(d)),
            REL_OWNS => assert!(is_company(d)),
            // a company holds a train only as an 1822 train private
            REL_TRAINS => assert!((is_corp(s) || (is_family && is_company(s))) && enc.ent_type[d as usize] == ENT_TRAIN),
            REL_BID | REL_SOLD => assert!(is_seat(s)),
            REL_PILE => assert!(is_1871 && is_seat(s) && is_company(d)),
            _ => {}
        }
        let v = enc.rel_val[r];
        // a standing bid may be $0 (1822's starting bid-box entries)
        assert!(v > 0.0 || (k == REL_BID && v == 0.0), "{ctx}: relation {k} ({s} -> {d}) value {v}");
    }
    // shares: each corporation's holdings add up to its certificates (1846: its share pool's)
    for (gi, c) in g.corporations.iter().enumerate() {
        let total: u32 = match (g.g1846.as_deref(), g.g1871.as_deref()) {
            (Some(st), _) => st.shares.all.iter().filter(|s| s.corp == c.sym).map(|s| s.percent as u32).sum(),
            // (1871: the PEIR's deleted certificates are gone)
            (None, Some(st)) => {
                st.shares.all.iter().filter(|s| s.corp == c.sym && !s.deleted).map(|s| s.percent as u32).sum()
            }
            (None, None) => c.shares.iter().map(|s| s.percent as u32).sum(),
        };
        let ent = spec.e_corp0 + spec.corp_index[c.sym.as_str()];
        let f = &enc.ent_feat[ent * F_ENT..(ent + 1) * F_ENT];
        let col = |name: &str| CORPORATION_FEATURES.iter().position(|x| *x == name).unwrap();
        let seats: f32 = (0..MAX_SEATS).map(|s| f[col("pct_seat_0") + s]).sum();
        let other = f[col("other_units")] * f[col("total_units")] * 10.0 * f[col("share_unit_pct")];
        let sum = seats + f[col("pct_market")] + f[col("pct_ipo")] + other;
        assert!((sum * 100.0 - total as f32).abs() < 0.5, "{ctx}: corp {} holdings {sum} vs {total}", c.sym);
        let _ = gi;
    }

    // meta
    let m = enc.meta;
    assert_eq!(m[0], spec.title_id);
    assert_eq!(m[4] as usize, np);
    assert!((m[5] as usize) < np);
    assert_eq!(m[6], g.finished as i32);
    assert!(m[1] >= 0 && (m[1] as usize) < ROUND_KINDS.len());
    assert!(m[2] >= 0 && (m[2] as usize) < STEP_KINDS.len());
    if !g.finished {
        assert!(m[1] > 0, "{ctx}: no round kind");
        assert!(m[2] > 0, "{ctx}: no step kind ({})", g.rl_step_kind());
        assert!(m[3] == PTR_NONE || valid(m[3]), "{ctx}: acting entity {}", m[3]);
        stats.step_kinds.insert(STEP_KINDS[m[2] as usize]);
        stats.round_kinds.insert(ROUND_KINDS[m[1] as usize]);
    }
    // cert counts match the engine's
    let certs_col = PLAYER_FEATURES.iter().position(|x| *x == "certs").unwrap();
    let ids: Vec<u32> = g.players.iter().map(|p| p.id).collect();
    // seating order (BaseGame.players), as the descriptor vocabulary
    for s in 0..np {
        let pid = ids[(s + m[5] as usize) % np];
        // the 1822 family and 1846 count their own way (`g1822_num_certs`, `g1846_num_certs`)
        let n = if is_family {
            g.g1822_num_certs(pid) as f32
        } else if is_1846 {
            g.g1846_num_certs(pid) as f32
        } else if is_1871 {
            g.g1871_num_certs(&EntityId::player(pid)) as f32
        } else {
            g.num_certs_internal(pid) as f32
        };
        let limit = if is_1871 { g.g1871_cert_limit() as f32 } else { g.cert_limit as f32 };
        let want = (n / limit.max(1.0)).clamp(-FEATURE_CLIP, FEATURE_CLIP);
        assert_eq!(enc.ent_feat[(1 + s) * F_ENT + certs_col], want, "{ctx}: seat {s} certs");
    }
    // seat 0 is the mover
    if let Some(mover) = g.rl_mover_id() {
        let ids: Vec<u32> = g.players.iter().map(|p| p.id).collect();
        // seating order (BaseGame.players)
        assert_eq!(ids[m[5] as usize], mover);
        let is_mover = PLAYER_FEATURES.iter().position(|x| *x == "is_mover").unwrap();
        assert_eq!(enc.ent_feat[F_ENT + is_mover], 1.0);
    }
    stats.positions += 1;
}

fn walk_and_check(title: &str, players: usize, seed: u64, max_moves: usize, stats: &mut Stats) {
    let mut g = new_game(title, players, seed);
    let mut rng = StdRng::seed_from_u64(seed * 7919 + players as u64);
    for _ in 0..max_moves {
        let enc = g.encode_tokens();
        check(&g, &enc, stats);
        // determinism: again, and on a clone
        assert_eq!(enc, g.encode_tokens(), "{title} {players}p: encoding not deterministic");
        assert_eq!(enc, g.clone_for_search().encode_tokens(), "{title} {players}p: clone encodes differently");
        if title == "1867" && !g.finished {
            let moves = g.g1867_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
            let kind = g.rl_step_kind();
            stats.step_checked += 1;
            // the in-stock-round minor auction is a mode of BuySellParShares
            let kind = if kind == "BuySellParSharesViaBid" { "BuySellParShares" } else { kind };
            if !moves.is_empty() && !moves.iter().any(|m| format!("{:?}", m.step) == kind) {
                stats.step_mismatch += 1;
                let mut gen: Vec<String> = moves.iter().map(|m| format!("{:?}", m.step)).collect();
                gen.sort();
                gen.dedup();
                *stats.mismatch_kinds.entry(format!("{kind} vs {gen:?}")).or_insert(0) += 1;
            }
        }
        if !step(&mut g, &mut rng) {
            break;
        }
    }
    if g.finished {
        stats.finished_games += 1;
        let enc = g.encode_tokens();
        check(&g, &enc, stats);
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn schema_is_consistent() {
    for list in [
        HEX_FEATURES,
        TILE_FEATURES,
        GLOBAL_FEATURES,
        PLAYER_FEATURES,
        CORPORATION_FEATURES,
        COMPANY_FEATURES,
        TRAIN_FEATURES,
        PHASE_FEATURES,
    ] {
        let set: HashSet<_> = list.iter().collect();
        assert_eq!(set.len(), list.len(), "duplicate feature names");
        assert!(list.len() <= F_ENT || list == HEX_FEATURES || list == TILE_FEATURES);
    }
    // phase status columns follow PHASE_STATUSES
    let first = PHASE_FEATURES.iter().position(|x| x.starts_with("st_")).unwrap();
    for (i, s) in PHASE_STATUSES.iter().enumerate() {
        assert_eq!(PHASE_FEATURES[first + i], format!("st_{s}"));
    }
    assert_eq!(PHASE_FEATURES[first + PHASE_STATUSES.len()], "st_other");
    // terrain and zone columns follow their vocabularies
    let t0 = HEX_FEATURES.iter().position(|x| *x == "terrain_mountain").unwrap();
    for (i, t) in TERRAINS.iter().enumerate() {
        assert_eq!(HEX_FEATURES[t0 + i], format!("terrain_{t}"));
    }
    let z0 = CORPORATION_FEATURES.iter().position(|x| *x == "zone_par").unwrap();
    for (i, z) in MARKET_ZONES.iter().enumerate() {
        assert_eq!(CORPORATION_FEATURES[z0 + i], format!("zone_{z}"));
    }
    assert_eq!(META_COLUMNS.len(), META_LEN);
    assert_eq!(ENT_PTR_COLUMNS.len(), P_ENT);
    assert_eq!(ENT_HEX_COLUMNS.len(), P_HEX);
    assert_eq!(entity_features(ENT_PAD).len(), 0);
    // track block layout
    let tr = HEX_FEATURES.iter().position(|x| *x == "track_0_1").unwrap();
    assert_eq!(HEX_FEATURES[tr + 48], "junction");
    for (n, (i, j)) in (0..6).flat_map(|i| ((i + 1)..6).map(move |j| (i, j))).enumerate() {
        assert_eq!(pair_index(i, j), n);
        assert_eq!(HEX_FEATURES[tr + n], format!("track_{i}_{j}"));
        assert_eq!(HEX_FEATURES[tr + 15 + n], format!("via_{i}_{j}"));
    }
    for name in STEP_KINDS.iter().chain(ROUND_KINDS) {
        assert!(!name.is_empty());
    }
}

/// Every label, terrain, phase status, market zone and title of the
/// registered titles is in the global vocabularies, and no hex can hold
/// more tokens than `S_MAX` slots.
#[test]
fn vocab_covers_every_title() {
    let mut missing: Vec<String> = Vec::new();
    for t in crate::title::all_titles().iter().filter(|t| t.rl_token_encoder_ready()) {
        let name = t.name();
        if name.starts_with("TEST") {
            continue;
        }
        if title_id(name) == 0 {
            missing.push(format!("title {name}"));
        }
        let mut tiles: Vec<crate::tiles::TileDef> = t.tile_catalog().values().cloned().collect();
        for d in t.hex_definitions() {
            if let Some((dsl, color)) = t.preprinted_hex_dsl(d.coord) {
                tiles.push(crate::tiles::parse_preprinted_tile(d.coord, dsl, color_of(color)));
            }
            if let Some(l) = t.hex_label(d.coord) {
                if label_id(Some(l)) == 1 {
                    missing.push(format!("{name} label {l}"));
                }
            }
            if let Some((l, _)) = t.hex_future_label(d.coord) {
                if label_id(Some(l)) == 1 {
                    missing.push(format!("{name} future label {l}"));
                }
            }
        }
        if let Some(f) = t.g1822_family() {
            for (coord, dsl, color) in f.hex_dsl_all {
                tiles.push(crate::tiles::parse_preprinted_tile(coord, dsl, color_of(color)));
            }
        }
        let mut seen: Vec<String> = tiles.iter().filter_map(|t| t.label.clone()).collect();
        let mut terr: Vec<String> = tiles.iter().flat_map(|t| t.upgrades.iter().map(|u| u.terrain.clone())).collect();
        seen.sort();
        seen.dedup();
        terr.sort();
        terr.dedup();
        eprintln!("{name}: labels {seen:?} terrains {terr:?}");
        for tile in &tiles {
            if let Some(l) = &tile.label {
                if label_id(Some(l)) == 1 {
                    missing.push(format!("{name} tile {} label {l}", tile.name));
                }
            }
            for u in &tile.upgrades {
                if !u.terrain.is_empty() && vocab_index(TERRAINS, &u.terrain).is_none() {
                    missing.push(format!("{name} terrain {}", u.terrain));
                }
            }
            let slots: usize = tile.cities.iter().map(|c| c.slots as usize).sum();
            assert!(slots <= S_MAX - 1, "{name} tile {} has {slots} slots", tile.name);
        }
        for p in t.phases() {
            for s in p.status {
                if vocab_index(PHASE_STATUSES, s).is_none() {
                    missing.push(format!("{name} status {s}"));
                }
            }
        }
        for row in t.market_grid() {
            for cell in row.into_iter().flatten() {
                for z in cell.zones {
                    if z != crate::title::MarketZone::Normal && vocab_index(MARKET_ZONES, z.type_str()).is_none() {
                        missing.push(format!("{name} zone {}", z.type_str()));
                    }
                }
            }
        }
    }
    missing.sort();
    missing.dedup();
    assert!(missing.is_empty(), "not in the vocabularies: {missing:#?}");
}

/// Axial coordinates agree with the engine's adjacency, both ways.
#[test]
fn spec_geometry_matches_adjacency() {
    const DIRS: [[i32; 2]; 6] = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]];
    for t in crate::title::all_titles().iter().filter(|t| t.rl_token_encoder_ready()) {
        let spec = rl_spec_for(t.name());
        assert_eq!(spec.hex_coords.len(), t.hex_definitions().len(), "{}", t.name());
        for i in 0..spec.num_hexes() {
            for d in 0..6 {
                let j = spec.hex_neighbors[i][d];
                if j < 0 {
                    continue;
                }
                let j = j as usize;
                let dq = [spec.hex_axial[j][0] - spec.hex_axial[i][0], spec.hex_axial[j][1] - spec.hex_axial[i][1]];
                assert!(DIRS.contains(&dq), "{} {} -> {} not adjacent in axial", t.name(), spec.hex_coords[i], spec.hex_coords[j]);
                assert_eq!(spec.hex_neighbors[j][(d + 3) % 6], i as i32, "{} adjacency not symmetric", t.name());
            }
            assert!((0.0..=1.0).contains(&spec.hex_pos[i][0]) && (0.0..=1.0).contains(&spec.hex_pos[i][1]));
        }
        // entity layout
        assert_eq!(spec.entity_names().len(), spec.num_entities);
        assert_eq!(spec.entity_types().len(), spec.num_entities);
        assert_eq!(spec.tile_feat.len(), spec.num_tiles() * F_TILE);
    }
    let s30 = rl_spec_for("1830");
    assert_eq!(s30.num_entities, 1 + MAX_SEATS + 8 + 6 + 6 + 6);
}

/// Tokens use the descriptor vocabularies' orders (`rl::Vocab`,
/// docs/rl_descriptors.md §4): hexes in `hex_definitions()` order (=
/// `BaseGame.hexes`), tiles in `tile_counts()` order, corporations,
/// companies and train types in title-data order.
#[test]
fn token_orders_are_the_descriptor_vocabularies() {
    for t in crate::title::all_titles().iter().filter(|t| t.rl_token_encoder_ready()) {
        let spec = rl_spec_for(t.name());
        let vocab = crate::rl::Vocab::for_title(*t);
        assert_eq!(spec.hex_coords, vocab.hexes, "{} hexes", t.name());
        assert_eq!(spec.tile_ids, vocab.tiles, "{} tiles", t.name());
        assert_eq!(spec.corps.iter().map(|c| c.sym).collect::<Vec<_>>(), vocab.corporations, "{}", t.name());
        assert_eq!(spec.companies.iter().map(|c| c.sym).collect::<Vec<_>>(), vocab.companies, "{}", t.name());
        assert_eq!(spec.trains.iter().map(|c| c.name).collect::<Vec<_>>(), vocab.trains, "{}", t.name());
        // BaseGame.hexes is that order too
        if !t.name().starts_with("TEST") {
            let g = new_game(t.name(), 4, 1);
            let ids: Vec<&str> = g.hexes.iter().map(|h| h.id.as_str()).collect();
            assert_eq!(ids, spec.hex_coords, "{} BaseGame.hexes", t.name());
        }
    }
}

/// Every descriptor of the frozen 1830 layout addresses the token of the
/// entity / hex / tile its vocabulary names.
#[test]
fn descriptors_index_the_tokens() {
    use crate::rl::descriptor::{EntKind, NONE};
    let layout = crate::rl::rl_layout("1830").expect("1830 layout");
    let spec = rl_spec_for("1830");
    let names = spec.entity_names();
    let types = spec.entity_types();
    let (mut ents, mut hexes, mut tiles) = (0, 0, 0);
    for d in &layout.descriptors {
        for (kind, index) in [(d.ent0_kind, d.ent0), (d.ent1_kind, d.ent1)] {
            if index == NONE {
                continue;
            }
            let tok = spec.descriptor_entity(kind, index, 0, 4);
            assert!(tok >= 0, "{d:?}");
            let tok = tok as usize;
            let want = if kind == EntKind::Corporation.id() {
                format!("corp:{}", layout.vocab.corporations[index as usize])
            } else if kind == EntKind::Company.id() {
                format!("company:{}", layout.vocab.companies[index as usize])
            } else if kind == EntKind::Train.id() {
                format!("train:{}", layout.vocab.trains[index as usize])
            } else {
                assert_eq!(types[tok], ENT_PLAYER);
                continue;
            };
            assert_eq!(names[tok], want);
            ents += 1;
        }
        if d.via != NONE {
            let tok = spec.descriptor_entity(EntKind::Company.id(), d.via, 0, 4) as usize;
            assert_eq!(names[tok], format!("company:{}", layout.vocab.companies[d.via as usize]));
        }
        if d.hex != NONE {
            assert_eq!(spec.hex_coords[d.hex as usize], layout.vocab.hexes[d.hex as usize]);
            hexes += 1;
        }
        if d.tile != NONE {
            assert_eq!(spec.tile_ids[d.tile as usize], layout.vocab.tiles[d.tile as usize]);
            tiles += 1;
        }
    }
    assert!(ents > 0 && hexes > 25_000 && tiles > 25_000, "{ents} {hexes} {tiles}");
    // a player index follows the rotation: seat 0 is the mover
    assert_eq!(spec.descriptor_entity(EntKind::Player.id(), 2, 2, 4), 1);
    assert_eq!(spec.descriptor_entity(EntKind::Player.id(), 1, 2, 4), 4);
    assert_eq!(spec.descriptor_entity(EntKind::Player.id(), 4, 0, 4), PTR_NONE);
}

/// The 1822 family's companies split into privates, concessions and minor
/// proxies, each proxy / concession linked to its corporation.
#[test]
fn g1822_company_kinds() {
    let s = rl_spec_for("1822");
    let kinds = |k: i32| s.companies.iter().filter(|c| c.ent_type == k).count();
    assert_eq!(kinds(ENT_PRIVATE), 21);
    assert_eq!(kinds(ENT_CONCESSION), 10);
    assert_eq!(kinds(ENT_MINOR_PROXY), 30);
    for c in &s.companies {
        if c.ent_type != ENT_PRIVATE {
            let link = c.link.as_deref().unwrap_or_else(|| panic!("{} unlinked", c.sym));
            assert!(s.corp_index.contains_key(link), "{} -> {link}", c.sym);
        }
    }
    // 1830's CS / CA are privates, not concessions
    assert!(rl_spec_for("1830").companies.iter().all(|c| c.ent_type == ENT_PRIVATE));
}

#[test]
fn random_walks_1830() {
    let mut stats = Stats::default();
    for players in player_range("1830") {
        for seed in 1..=2 {
            walk_and_check("1830", players, seed, 1500, &mut stats);
        }
    }
    eprintln!("1830: {stats:?}");
    assert!(stats.positions > 3000);
    assert!(stats.tokens_seen > 0 && stats.reservations_seen > 0);
    for k in ["WaterfallAuction", "BuySellParShares", "Track", "BuyTrain"] {
        assert!(stats.step_kinds.contains(k), "1830 walks never reached {k}");
    }
}

#[test]
fn random_walks_1867() {
    let mut stats = Stats::default();
    for players in player_range("1867") {
        for seed in 1..=2 {
            walk_and_check("1867", players, seed, 1500, &mut stats);
        }
    }
    eprintln!("1867: {stats:?}");
    assert!(stats.positions > 3000);
    assert!(stats.tokens_seen > 0);
    for k in ["SingleItemAuction", "BuySellParShares", "Track", "BuyTrain", "Merge"] {
        assert!(stats.step_kinds.contains(k), "1867 walks never reached {k}");
    }
    assert!(stats.round_kinds.contains("Merger"));
    // the step kind read off the round state is a step the generator offers
    // moves from
    assert_eq!(stats.step_mismatch, 0, "1867 step kind disagreed with the generator {} / {} times", stats.step_mismatch, stats.step_checked);
}

#[test]
fn random_walks_1822_family() {
    for title in ["1822", "1822PNW", "1822MX", "1822CA"] {
        let mut stats = Stats::default();
        let range = player_range(title);
        for players in [*range.start(), *range.end()] {
            walk_and_check(title, players, 3, 600, &mut stats);
        }
        eprintln!("{title}: {stats:?}");
        assert!(stats.positions > 500, "{title}: {} positions", stats.positions);
        assert!(stats.step_kinds.contains("BuySellParShares"));
        assert!(stats.reservations_seen > 0, "{title}: no reservations seen");
    }
}

/// Version 2's 1822-family features on longer walks: which ones the walks
/// reach (printed), their consistency with the engine (bid boxes, scores,
/// the subject pointer, the tax haven's shares, train privates), and the
/// ones every title must show.
#[test]
fn g1822_family_v2_features() {
    let col = |list: &[&str], name: &str| list.iter().position(|x| *x == name).unwrap();
    let v1 = |t: i32| v1_entity_width(t);
    for title in ["1822", "1822PNW", "1822MX", "1822CA"] {
        let spec = rl_spec_for(title);
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut note = |k: String| *seen.entry(k).or_insert(0) += 1;
        let mut positions = 0usize;
        let range = player_range(title);
        for players in [*range.start(), *range.end()] {
            for seed in 1..=2u64 {
                let mut g = new_game(title, players, seed + 20);
                let mut rng = StdRng::seed_from_u64(seed * 31 + players as u64);
                for _ in 0..2500 {
                    let enc = g.encode_tokens();
                    positions += 1;
                    let ctx = format!("{title} {players}p seed {seed} move {}", g.action_log.len());
                    for i in 0..enc.num_hexes {
                        for c in V1_F_HEX..F_HEX {
                            if enc.hex_feat[i * F_HEX + c] != 0.0 {
                                note(format!("hex.{}", HEX_FEATURES[c]));
                            }
                        }
                    }
                    for j in 0..enc.num_entities {
                        let t = enc.ent_type[j];
                        let names = entity_features(t);
                        for c in v1(t)..names.len() {
                            if enc.ent_feat[j * F_ENT + c] != 0.0 {
                                note(format!("{}.{}", ENTITY_TYPES[t as usize], names[c]));
                            }
                        }
                    }
                    for r in 0..enc.num_relations() {
                        let (s, d, k) = (enc.rel[r * 3] as usize, enc.rel[r * 3 + 1] as usize, enc.rel[r * 3 + 2]);
                        let company = |x: usize| matches!(enc.ent_type[x], ENT_PRIVATE | ENT_CONCESSION | ENT_MINOR_PROXY);
                        if k == REL_SHARES && company(s) {
                            note("rel.tax_haven_shares".into());
                            assert_eq!(spec.companies[s - spec.e_company0].sym, g.fam().company_osth, "{ctx}");
                        }
                        if k == REL_TRAINS && company(s) {
                            note("rel.company_train".into());
                        }
                        if k == REL_BID && matches!(enc.ent_type[d], ENT_MAJOR | ENT_MINOR | ENT_NATIONAL) {
                            note("rel.bid_on_corporation".into());
                        }
                    }
                    // the lot pointer names a subject
                    let lot = enc.ent_ptr[3];
                    if lot >= 0 {
                        note("global.lot".into());
                        let t = enc.ent_type[lot as usize];
                        let c = col(entity_features(t), "subject");
                        assert_eq!(enc.ent_feat[lot as usize * F_ENT + c], 1.0, "{ctx}: lot without the subject flag");
                    }
                    // a company is up for auction exactly when it sits in a bid box
                    for k in 0..spec.companies.len() {
                        let j = spec.e_company0 + k;
                        let f = &enc.ent_feat[j * F_ENT..(j + 1) * F_ENT];
                        let up = f[col(COMPANY_FEATURES, "up_for_auction")];
                        let slot = f[col(COMPANY_FEATURES, "bidbox_slot")];
                        assert_eq!(up > 0.0, slot > 0.0, "{ctx}: {} up {up} slot {slot}", spec.companies[k].sym);
                        assert!((0.0..=1.0).contains(&slot));
                    }
                    // the player's net worth is the engine's score
                    let rot = enc.meta[5] as usize;
                    let np = g.players.len();
                    for s in 0..np {
                        let pid = g.players[(s + rot) % np].id;
                        let want = (g.g1822_player_value(pid) as f32 / g.starting_cash as f32 / 4.0).clamp(-FEATURE_CLIP, FEATURE_CLIP);
                        let got = enc.ent_feat[(1 + s) * F_ENT + col(PLAYER_FEATURES, "net_worth")];
                        assert!((got - want).abs() < 1e-5, "{ctx}: seat {s} net worth {got} vs {want}");
                        let left = enc.ent_feat[(1 + s) * F_ENT + col(PLAYER_FEATURES, "bid_tokens_left")];
                        assert!((0.0..=1.0).contains(&left), "{ctx}: bid tokens left {left}");
                    }
                    if !step(&mut g, &mut rng) {
                        break;
                    }
                }
            }
        }
        let mut keys: Vec<_> = seen.iter().collect();
        keys.sort();
        eprintln!("{title}: {positions} positions; v2 features seen (positions): {keys:?}");
        for k in [
            "global.debt_interest",
            "global.bid_tokens",
            "global.sr_idle",
            "player.bid_tokens_left",
            "player.certs_with_bids",
            "minor_proxy.bidbox_slot",
            "minor_proxy.bidbox_first",
            "private.uses_left",
        ] {
            assert!(seen.contains_key(k), "{title}: the walks never showed {k}");
        }
    }
}

/// Version 3's rule flags: 1822's optional rules as global flags (a modifier
/// without 1822+ reads 0, as it does nothing), on every position of walks under
/// each combination; 0 for base 1822 and every other title. A fresh game under
/// the tax-haven option encodes as the base game's apart from its flag (the
/// option changes nothing until the haven buys).
#[test]
fn rule_flags_follow_the_options() {
    let col = |name: &str| GLOBAL_FEATURES.iter().position(|x| *x == name).unwrap();
    let flags = |enc: &TokenEncoding| -> Vec<f32> { RULE_FLAGS.iter().map(|(f, _, _)| enc.ent_feat[col(f)]).collect() };
    let build = |rules: &[&str], seed: u64| {
        let ids: Vec<u32> = (1001..1005).collect();
        let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {}", i - 1000))).collect();
        BaseGame::build_seeded("1822", ids, names, rules.iter().map(|r| r.to_string()).collect(), Some(seed))
    };
    let cases: &[(&[&str], [f32; 4])] = &[
        (&[], [0.0, 0.0, 0.0, 0.0]),
        (&["plus_expansion"], [1.0, 0.0, 0.0, 0.0]),
        (&["plus_expansion", "plus_expansion_no_removals"], [1.0, 1.0, 0.0, 0.0]),
        (&["plus_expansion", "plus_expansion_single_stack", "tax_haven_multiple"], [1.0, 0.0, 1.0, 1.0]),
        (&["plus_expansion", "plus_expansion_no_removals", "plus_expansion_single_stack", "tax_haven_multiple"], [1.0; 4]),
        (&["tax_haven_multiple"], [0.0, 0.0, 0.0, 1.0]),
        (&["plus_expansion_no_removals", "plus_expansion_single_stack"], [0.0, 0.0, 0.0, 0.0]),
    ];
    for (k, (rules, want)) in cases.iter().enumerate() {
        let mut g = build(rules, 40 + k as u64);
        let mut rng = StdRng::seed_from_u64(k as u64);
        for _ in 0..400 {
            assert_eq!(flags(&g.encode_tokens()), want.to_vec(), "{rules:?} at move {}", g.action_log.len());
            if !step(&mut g, &mut rng) {
                break;
            }
        }
    }
    // the option alone: the fresh game's encoding is the base game's but for the flag
    let base = build(&[], 7).encode_tokens();
    let th = build(&["tax_haven_multiple"], 7).encode_tokens();
    let flag = col("rule_tax_haven_multiple");
    assert_eq!(th.ent_feat[flag], 1.0);
    let mut masked = th.ent_feat.clone();
    masked[flag] = 0.0;
    assert_eq!(masked, base.ent_feat);
    assert_eq!((&th.hex_feat, &th.rel, &th.rel_val, &th.meta), (&base.hex_feat, &base.rel, &base.rel_val, &base.meta));
    // every other title: 0 (also covered for 1830 / 1867 by the version-1 digests)
    for title in ["1830", "1867", "1822PNW", "1822MX", "1822CA"] {
        let range = player_range(title);
        let mut g = new_game(title, *range.start(), 5);
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..200 {
            assert!(flags(&g.encode_tokens()).iter().all(|v| *v == 0.0), "{title}");
            if !step(&mut g, &mut rng) {
                break;
            }
        }
    }
}

/// Mixed titles and player counts stack into one padded batch.
#[cfg(feature = "python")]
#[test]
fn batch_stacks_mixed_titles() {
    let games = [new_game("1830", 4, 1), new_game("1867", 5, 1), new_game("1822", 3, 1)];
    let encs: Vec<TokenEncoding> = games.iter().map(|g| g.encode_tokens()).collect();
    let b = py::Batch::stack(&encs, false);
    assert_eq!(b.b, 3);
    assert_eq!(b.h, encs.iter().map(|x| x.num_hexes).max().unwrap());
    assert_eq!(b.e, encs.iter().map(|x| x.num_entities).max().unwrap());
    for (i, x) in encs.iter().enumerate() {
        let n_mask = b.hex_mask[i * b.h..(i + 1) * b.h].iter().filter(|v| **v).count();
        assert_eq!(n_mask, x.num_hexes);
        let n_ent = b.ent_mask[i * b.e..(i + 1) * b.e].iter().filter(|v| **v).count();
        assert_eq!(n_ent, x.ent_type.iter().filter(|t| **t != ENT_PAD).count());
        assert_eq!(&b.meta[i * META_LEN..(i + 1) * META_LEN], &x.meta);
    }
    // de-duplicated maps: positions of one map share a block
    let mut g = new_game("1830", 4, 2);
    let mut rng = StdRng::seed_from_u64(5);
    let mut encs = vec![g.encode_tokens()];
    for _ in 0..5 {
        step(&mut g, &mut rng);
        encs.push(g.encode_tokens());
    }
    let d = py::Batch::stack(&encs, true);
    assert!(d.m < d.b, "stock-round positions share a map");
    let mi = d.map_index.as_ref().unwrap();
    for (i, x) in encs.iter().enumerate() {
        let k = mi[i] as usize;
        assert_eq!(&d.hex_feat[k * d.h * F_HEX..(k * d.h + x.num_hexes) * F_HEX], &x.hex_feat[..]);
        assert_eq!(&d.hex_ptr[k * d.h * S_MAX..(k * d.h + x.num_hexes) * S_MAX], &x.hex_ptr[..]);
    }
}

/// Seats rotate with the mover, corporations do not: the same position seen
/// by another mover keeps the hex block and moves the seat tokens.
#[test]
fn seat_rotation_moves_seats_only() {
    let mut g = new_game("1830", 4, 3);
    let mut rng = StdRng::seed_from_u64(3);
    // reach a stock round with shares held
    for _ in 0..400 {
        if matches!(g.round, crate::rounds::Round::Stock(_)) && g.corporations.iter().any(|c| c.floated) {
            break;
        }
        step(&mut g, &mut rng);
    }
    let enc = g.encode_tokens();
    let rot = enc.meta[5] as usize;
    // per-seat share percents equal the players' holdings, in rotated order
    let ids: Vec<u32> = g.players.iter().map(|p| p.id).collect();
    // seating order (BaseGame.players), as the descriptor vocabulary
    let spec = rl_spec_for("1830");
    let col = CORPORATION_FEATURES.iter().position(|x| *x == "pct_seat_0").unwrap();
    for (ci, c) in g.corporations.iter().enumerate() {
        let ent = spec.e_corp0 + ci;
        for s in 0..4 {
            let pid = ids[(s + rot) % 4];
            let pct = g.player_percent_of(pid, ci) as f32 / 100.0;
            assert_eq!(enc.ent_feat[ent * F_ENT + col + s], pct, "{} seat {s}", c.sym);
        }
    }
    // cash of seat s = player (s + rot)
    for s in 0..4 {
        let pid = ids[(s + rot) % 4];
        let cash = g.players.iter().find(|p| p.id == pid).unwrap().cash as f32 / g.starting_cash as f32;
        assert_eq!(enc.ent_feat[(1 + s) * F_ENT + 2], cash);
    }
}

// ---------------------------------------------------------------------------
// 1846 (version 4)
// ---------------------------------------------------------------------------

/// The global vocabularies are append-only (a trained model embeds their
/// ids): every id before version 4 is pinned, and 1846's appended ones.
#[test]
fn encoder_vocab_ids_are_pinned() {
    assert_eq!(TITLES, &["1830", "1867", "1822", "1822PNW", "1822MX", "1822CA", "1846", "The Old Prince 1871"]);
    assert_eq!(title_id("1846"), 7);
    assert_eq!(title_id("The Old Prince 1871"), 8);
    assert_eq!(ROUND_KINDS, &["none", "Auction", "Stock", "Operating", "Merger", "Choices", "Draft"]);
    let v3_steps = [
        "none", "WaterfallAuction", "SingleItemAuction", "CompanyPendingPar", "BuySellParShares",
        "BuySellParSharesViaBid", "HomeToken", "MajorTrainless", "Bankrupt", "Exchange", "SpecialTrack",
        "SpecialToken", "BuyCompany", "BuyCompanyPreloan", "LoanOperations", "RedeemShares", "Track", "Token",
        "Route", "Dividend", "DiscardTrain", "BuyTrain", "Merge", "PostMergerShares", "ReduceTokens", "Choose",
        "PendingToken", "FirstTurnHousekeeping", "AcquireCompany", "SpecialChoose", "DestinationToken",
        "MinorAcquisition", "IssueShares", "Assign", "CashOutNdem", "AuctionNdemTokens", "AssignSawmill",
        "AcquisitionTrack",
    ];
    assert_eq!(&STEP_KINDS[..v3_steps.len()], &v3_steps[..]);
    assert_eq!(
        &STEP_KINDS[v3_steps.len()..],
        &["DraftDistribution", "TrackAndToken", "Auction", "SplitCorporation", "HunsletPurchaseTrain"]
    );
    let v3_labels =
        ["B", "NY", "OO", "M", "O", "T", "Y", "BM", "C", "EC", "L", "S", "Por", "Sea", "MC", "A", "CP", "Q", "W", "YP"];
    assert_eq!(&LABELS[..v3_labels.len()], &v3_labels[..]);
    assert_eq!(&LABELS[v3_labels.len()..], &["Chi", "E", "Z", "X", "CX"]);
    assert_eq!(RELATION_KINDS, &["pad", "shares", "president", "owns_company", "trains", "bid", "sold", "pile"]);
    // the packed widths do not grow (old checkpoints' input layers fit)
    assert_eq!((F_ENT, F_HEX), (58, 117));
    assert_eq!(
        [GLOBAL_FEATURES.len(), PLAYER_FEATURES.len(), CORPORATION_FEATURES.len(), COMPANY_FEATURES.len(), TRAIN_FEATURES.len()],
        [52, 26, 58, 39, 20]
    );
    assert_eq!(PHASE_FEATURES.len(), 22);
}

/// The 1846 spec: the vocabulary's train types with the N/M variants (a
/// variant: its train's phases, its own price and pay, no cards of its own),
/// phases keyed by the train that starts them, the companies' abilities from
/// the family table, the east-west hexes.
#[test]
fn g1846_spec() {
    let s = rl_spec_for("1846");
    let names: Vec<&str> = s.trains.iter().map(|t| t.name).collect();
    assert_eq!(names, vec!["2", "4", "3/5", "5", "4/6", "6", "7/8"]);
    let t = |n: &str| &s.trains[s.train_index[n]];
    assert_eq!((t("3/5").distance, t("3/5").visit, t("3/5").price, t("3/5").count), (3, 5, 160, 0));
    assert_eq!((t("7/8").distance, t("7/8").visit, t("7/8").price), (7, 8, 900));
    assert_eq!((t("4").distance, t("4").visit), (4, 0));
    // the 2 is obsolete with the first 5 (phase III) and rusts with the first 6 (IV); a 3/5 as its 4
    assert_eq!((t("2").obsolete_on, t("2").rusts_on), (2, 3));
    assert_eq!((t("3/5").obsolete_on, t("4").obsolete_on), (3, 3));
    assert_eq!(s.phases.iter().map(|p| p.on_train).collect::<Vec<_>>(), vec![-1, 1, 3, 5]);
    let co = |n: &str| &s.companies[s.company_index[n]];
    assert!(co("MC").abilities[0] && co("MC").abilities[1], "MC blocks and lays");
    assert!(co("MPC").abilities[6] && co("SC").abilities[6] && co("BT").abilities[6], "assignment bonuses");
    assert!(co("C&WI").abilities[2] && co("MAIL").abilities[7]);
    assert!(co("Pass (1)").abilities.iter().all(|a| !a));
    let mark = |h: &str| s.hex_marks[s.hex_index[h]];
    assert_eq!(mark("I1"), MARK_PORT_WEST, "St. Louis");
    assert_eq!(mark("C5"), MARK_PORT_WEST);
    for h in ["B18", "C17", "C21", "D22", "E23", "I17", "F22", "G21", "H20"] {
        assert_eq!(mark(h), MARK_PORT_EAST, "{h}");
    }
    assert_eq!(s.hex_marks.iter().filter(|m| **m != 0).count(), 11);
}

/// Random walks of 1846 at 3-5 players through the shared invariants, and
/// the rounds and steps they reach.
#[test]
fn random_walks_1846() {
    let mut stats = Stats::default();
    for players in player_range("1846") {
        for seed in 1..=3 {
            walk_and_check("1846", players, seed, 2500, &mut stats);
        }
    }
    eprintln!("1846: {stats:?}");
    assert!(stats.positions > 3000);
    assert!(stats.tokens_seen > 0 && stats.reservations_seen > 0);
    for k in ["Draft", "Stock", "Operating"] {
        assert!(stats.round_kinds.contains(k), "1846 walks never reached a {k} round");
    }
    for k in ["DraftDistribution", "BuySellParShares", "TrackAndToken", "Route", "Dividend", "BuyTrain"] {
        assert!(stats.step_kinds.contains(k), "1846 walks never reached {k}");
    }
}

/// What 1846's encoding must agree with at a position: the mover rule
/// (receivership: the first non-bankrupt player), the blind draft's view,
/// the score and the market. Returns (draft, receivership, receivership
/// discard) positions.
fn g1846_check(g: &BaseGame, enc: &TokenEncoding) -> (usize, usize, usize) {
    use crate::g1846::{Ent, RoundKind, Step};
    let spec = rl_spec_for("1846");
    let cc = |n: &str| COMPANY_FEATURES.iter().position(|x| *x == n).unwrap();
    let ctx = format!("1846 {}p move {}", g.players.len(), g.action_log.len());
    let st = g.g46();
    let np = g.players.len();
    let rot = enc.meta[5] as usize;
    let (mut draft, mut recv, mut recv_discard) = (0, 0, 0);
    // the mover
    if let Some(bi) = (!g.finished).then(|| g.g1846_active_step()).flatten() {
        let owner = match g.g1846_step_current_entity(bi) {
            Some(Ent::Player(p)) => Some(p),
            Some(Ent::Corp(c)) => {
                let o = g.g1846_operator_owner(&c).player_id();
                if o.is_none() {
                    recv += 1;
                    assert!(g.g1846_receivership(&c) || g.g1846_closed(&c), "{ctx}: {c} acts without an owner");
                    if st.round.steps[bi] == Step::DiscardTrain {
                        recv_discard += 1;
                    }
                }
                o
            }
            _ => g.rl_mover_id(),
        };
        let first_live = g.players.iter().find(|p| !p.bankrupt).map(|p| p.id);
        assert_eq!(g.rl_mover_id(), owner.or(first_live), "{ctx}: mover");
        assert_eq!(Some(g.players[rot].id), g.rl_mover_id(), "{ctx}: seat 0");
    }
    // the blind draft: own picks, the offer, the rest hidden
    let in_draft = st.round.kind == RoundKind::Draft && !g.finished;
    let mover = g.rl_mover_id();
    for k in 0..spec.companies.len() {
        let j = spec.e_company0 + k;
        let f = &enc.ent_feat[j * F_ENT..(j + 1) * F_ENT];
        let Some(gi) = g.company_idx.get(spec.companies[k].sym).copied() else {
            assert_eq!(f[cc("closed")], 1.0, "{ctx}: an absent company reads closed");
            continue;
        };
        let co = &g.companies[gi];
        if !in_draft {
            assert_eq!(f[cc("hidden")], 0.0, "{ctx}: {} hidden after the draft", co.sym);
            assert_eq!(f[cc("owner_seat")], co.owner.is_player() as u8 as f32, "{ctx}: {}", co.sym);
            continue;
        }
        let offered = g.g1846_draft_available().contains(&co.sym);
        let mine = mover.map_or(false, |m| co.owner == EntityId::player(m));
        assert_eq!(f[cc("up_for_auction")], offered as u8 as f32, "{ctx}: {}", co.sym);
        assert_eq!(f[cc("owner_seat")], mine as u8 as f32, "{ctx}: {}", co.sym);
        if mine {
            assert_eq!(enc.ent_ptr[j * P_ENT], 1, "{ctx}: the mover's pick points at seat 0");
        }
        assert_eq!(f[cc("hidden")], (!co.closed && !mine && !offered) as u8 as f32, "{ctx}: {}", co.sym);
    }
    if in_draft {
        draft += 1;
        // no other player's pick shows anywhere: no relation names a company from another seat
        for r in 0..enc.num_relations() {
            if enc.rel[r * 3 + 2] == REL_OWNS {
                assert_eq!(enc.rel[r * 3], 1, "{ctx}: a draft pick of another seat shows");
            }
        }
    }
    // the score, the market
    let pc = |n: &str| PLAYER_FEATURES.iter().position(|x| *x == n).unwrap();
    for s in 0..np {
        let pid = g.players[(s + rot) % np].id;
        let want = (g.g1846_player_value(pid) as f32 / g.starting_cash as f32 / 4.0).clamp(-FEATURE_CLIP, FEATURE_CLIP);
        assert!((enc.ent_feat[(1 + s) * F_ENT + pc("net_worth")] - want).abs() < 1e-5, "{ctx}: seat {s} net worth");
    }
    let kc = |n: &str| CORPORATION_FEATURES.iter().position(|x| *x == n).unwrap();
    for (i, cs) in spec.corps.iter().enumerate() {
        let j = spec.e_corp0 + i;
        let f = &enc.ent_feat[j * F_ENT..(j + 1) * F_ENT];
        let want = g.g1846_price(cs.sym).unwrap_or(0) as f32 / spec.max_market_price;
        assert_eq!(f[kc("share_price")], want, "{ctx}: {} price", cs.sym);
        let removed = st.removals.iter().any(|r| r == cs.sym);
        if removed {
            assert_eq!(f[kc("closed")], 1.0, "{ctx}: removed {}", cs.sym);
        }
    }
    (draft, recv, recv_discard)
}

/// Every position of step 1's index fuzz walks (`rl::g1846::tests::walks(1)`:
/// 3-5 players x every rule set x both policies, every game to its end)
/// encodes, passes the shared invariants and 1846's own (`g1846_check`), and
/// encodes the same on a clone.
#[test]
fn g1846_fuzz_walks_encode() {
    use crate::rl::g1846::tests::{index_walk_observed, walks};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let ws = walks(1);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Result<(usize, [usize; 3], HashSet<&'static str>), String>>> = Mutex::new(Vec::new());
    let threads: usize = std::env::var("G1846_INDEX_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(p, seed, rules, pol)) = ws.get(i) else { break };
                let r = std::panic::catch_unwind(|| {
                    let mut stats = Stats::default();
                    let mut counts = [0usize; 3];
                    let res = index_walk_observed(p, seed, rules, 3000, pol, &mut |g| {
                        let enc = g.encode_tokens();
                        check(g, &enc, &mut stats);
                        assert_eq!(enc, g.clone_for_search().encode_tokens(), "clone encodes differently");
                        let (d, r, rd) = g1846_check(g, &enc);
                        counts[0] += d;
                        counts[1] += r;
                        counts[2] += rd;
                    });
                    res.map(|_| (stats.positions, counts, stats.step_kinds))
                });
                let r = r.unwrap_or_else(|e| {
                    let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
                    Err(format!("PANIC {p}p seed {seed} {rules:?} {pol:?}: {}", msg.unwrap_or_default()))
                });
                results.lock().unwrap().push(r);
            });
        }
    });
    let results = results.into_inner().unwrap();
    let failures: Vec<&String> = results.iter().filter_map(|r| r.as_ref().err()).collect();
    assert!(failures.is_empty(), "{} failures:\n{:#?}", failures.len(), failures);
    let (mut positions, mut counts, mut kinds) = (0, [0usize; 3], HashSet::new());
    for (n, c, k) in results.into_iter().flatten() {
        positions += n;
        for i in 0..3 {
            counts[i] += c[i];
        }
        kinds.extend(k);
    }
    eprintln!(
        "1846 fuzz walks: {} walks, {positions} positions encoded; draft {}, receivership {} (discards {}); steps {kinds:?}",
        ws.len(),
        counts[0],
        counts[1],
        counts[2]
    );
    assert!(positions > 10_000, "{positions}");
    assert!(counts[0] > 0 && counts[1] > 0);
}

/// The blind draft's hidden information: two draft positions that differ only
/// in what the mover cannot see -- the deck's order below the offered cards,
/// which of the unseen cards another player holds -- encode identically for
/// the mover; the mover's own pick is theirs (trading it for an unseen card
/// changes the encoding); once the draft is over every owner shows. Checked
/// at every draft position of 3-5 player drafts where the change exists.
#[test]
fn g1846_draft_hides_other_picks() {
    use crate::g1846::RoundKind;
    // `who`'s first pick and the first card below the offer trade places (owner, deck, the picks)
    let swap = |g: &BaseGame, who: u32, card: &str| -> BaseGame {
        let mut b = g.clone_for_search();
        let (k, pick) = {
            let ch = &b.g46().round.draft.choices;
            let (k, (_, v)) = ch.iter().enumerate().find(|(_, (p, v))| *p == who && !v.is_empty()).unwrap();
            (k, v[0].clone())
        };
        b.g46m().round.draft.choices[k].1[0] = card.to_string();
        let pos = b.g46().round.draft.companies.iter().position(|c| c == card).unwrap();
        b.g46m().round.draft.companies[pos] = pick.clone();
        let (ip, ic) = (b.company_idx[&pick], b.company_idx[card]);
        b.companies[ip].owner = EntityId::none();
        b.companies[ic].owner = EntityId::player(who);
        b
    };
    let (mut reordered, mut others, mut own, mut drafts) = (0, 0, 0, 0);
    for players in 3..=5usize {
        for seed in 1..=4u64 {
            let mut g = new_game("1846", players, 700 + seed);
            let mut rng = StdRng::seed_from_u64(seed * 13 + players as u64);
            while g.g46().round.kind == RoundKind::Draft {
                let at = format!("{players}p seed {seed} move {}", g.action_log.len());
                let mover = g.rl_mover_id().expect("a drafter");
                let base = g.encode_tokens();
                let d = g.g46().round.draft.clone();
                let below: Vec<String> = d.companies.iter().skip(d.draw_size).cloned().collect();
                // (a) the deck below the offer in another order
                if below.len() >= 2 {
                    let mut a = g.clone_for_search();
                    a.g46m().round.draft.companies[d.draw_size..].reverse();
                    assert_eq!(a.encode_tokens(), base, "{at}: the deck's order shows");
                    reordered += 1;
                }
                if let Some(card) = below.first() {
                    // (b) another player's pick and an unseen card trade places: nothing changes for the mover
                    for (p, v) in &d.choices {
                        if *p != mover && !v.is_empty() {
                            assert_eq!(swap(&g, *p, card).encode_tokens(), base, "{at}: player {p}'s pick shows");
                            others += 1;
                        }
                    }
                    // the mover's own pick is theirs: the same trade shows
                    if d.choices.iter().any(|(p, v)| *p == mover && !v.is_empty()) {
                        assert_ne!(swap(&g, mover, card).encode_tokens(), base, "{at}: the mover's pick is not encoded");
                        own += 1;
                    }
                }
                if !step(&mut g, &mut rng) {
                    break;
                }
            }
            drafts += 1;
            // the draft's end: every owner public
            let enc = g.encode_tokens();
            g1846_check(&g, &enc);
            let hidden = COMPANY_FEATURES.iter().position(|x| *x == "hidden").unwrap();
            let company = |j: usize| matches!(enc.ent_type[j], ENT_PRIVATE | ENT_CONCESSION | ENT_MINOR_PROXY);
            assert!((0..enc.num_entities).all(|j| !company(j) || enc.ent_feat[j * F_ENT + hidden] == 0.0));
        }
    }
    eprintln!("1846 drafts: {drafts}; deck reordered {reordered}, others' picks swapped {others}, own picks {own}");
    assert!(reordered >= 20 && others >= 20 && own >= 10, "{reordered} {others} {own}");
}

/// A receivership corporation's discard (Ruby and the site take it from any
/// non-bankrupt player): the first non-bankrupt player in the current order
/// decides it -- the encoder's seat 0, `rl_mover_id` (what the search tree and
/// Python's `BaseGame.rl_mover()` read). Built from walk positions in an
/// operator's BuyTrain step while a corporation is in receivership: crowded
/// with depot trains of two types, it discards before the operator buys on.
#[test]
fn g1846_receivership_discard_mover() {
    use crate::g1846::{Ent, Step};
    let mut checked = 0;
    for seed in 1..=12u64 {
        let players = 3 + (seed % 3) as usize;
        let mut g = new_game("1846", players, 900 + seed);
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..3000 {
            if g.finished {
                break;
            }
            let recv: Vec<String> =
                g.g46().corporations.iter().filter(|c| !g.g1846_closed(c) && g.g1846_receivership(c)).cloned().collect();
            // (an operating round past the operator's run: the stock round's DiscardTrain never acts in 1846)
            let late = g.g46().round.kind == crate::g1846::RoundKind::Operating
                && g.g1846_active_step().map_or(false, |bi| g.g46().round.steps[bi] == Step::BuyTrain);
            if let Some(corp) = recv.first().filter(|_| late) {
                let mut c = g.clone_for_search();
                // crowd it: depot trains of two types past the limit
                let ci = c.corp_idx[corp.as_str()];
                let limit = c.g1846_train_limit() as usize;
                let mut kinds: Vec<String> = Vec::new();
                while c.g1846_num_corp_trains(corp) as usize <= limit {
                    let Some(pos) = c.depot.trains.iter().position(|t| !kinds.contains(&t.name) || kinds.len() >= 2) else { break };
                    let mut t = c.depot.trains.remove(pos);
                    if !kinds.contains(&t.name) {
                        kinds.push(t.name.clone());
                    }
                    t.owner = EntityId::corporation(corp);
                    c.corporations[ci].trains.push(t);
                }
                c.g1846_clear_cache();
                c.g1846_sync_round_view();
                let bi = c.g1846_active_step();
                if bi.map_or(true, |bi| c.g46().round.steps[bi] != Step::DiscardTrain) {
                    // (an operating turn's earlier step blocks: on to the next position)
                    if !step(&mut g, &mut rng) {
                        break;
                    }
                    continue;
                }
                let bi = bi.unwrap();
                assert_eq!(c.g1846_step_current_entity(bi), Some(Ent::Corp(c.g1846_crowded_corps()[0].clone())));
                let crowded = c.g1846_crowded_corps()[0].clone();
                assert!(c.g1846_receivership(&crowded));
                let first = c.players.iter().find(|p| !p.bankrupt).unwrap().id;
                assert_eq!(c.rl_mover_id(), Some(first), "seed {seed}");
                let enc = c.encode_tokens();
                assert_eq!(c.players[enc.meta[5] as usize].id, first);
                assert_eq!(enc.meta[2], step_kind_id("DiscardTrain"));
                assert_eq!(enc.meta[3], rl_spec_for("1846").e_corp0 as i32 + rl_spec_for("1846").corp_index[crowded.as_str()] as i32);
                let moves = c.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
                assert!(moves.len() >= 2 && moves.iter().all(|m| m.action.action_type() == "discard_train"), "{:?}", moves);
                // a bankrupt first player passes the decision on
                let mut b = c.clone_for_search();
                let k = b.players.iter().position(|p| p.id == first).unwrap();
                b.players[k].bankrupt = true;
                let next = b.players.iter().find(|p| !p.bankrupt).unwrap().id;
                assert_eq!(b.rl_mover_id(), Some(next));
                checked += 1;
                break;
            }
            if !step(&mut g, &mut rng) {
                break;
            }
        }
    }
    eprintln!("1846 receivership discards built and checked: {checked}");
    assert!(checked >= 3, "{checked}");
}

/// Encoding reads the game without changing what it does next: Ruby's
/// memoized active step and the abilities the 1846 view asks about leave the
/// legal moves (and their prices) as they were. Two copies walked in
/// lockstep, one encoded at every position, offer the same moves throughout.
#[test]
fn g1846_encoding_leaves_the_game_alone() {
    let wires = |g: &mut BaseGame| -> Vec<String> {
        g.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED)
            .iter()
            .map(|m| format!("{} {:?}", g.g1846_move_wire(m), m.price.map(|r| (r.lo, r.hi, r.step))))
            .collect()
    };
    let mut positions = 0;
    for (players, seed) in [(3usize, 31u64), (4, 32), (5, 33)] {
        let mut a = new_game("1846", players, seed);
        let mut b = new_game("1846", players, seed);
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..1500 {
            let _ = a.encode_tokens();
            assert_eq!(wires(&mut a), wires(&mut b), "{players}p seed {seed} move {}", a.action_log.len());
            positions += 1;
            let mut r2 = rng.clone();
            let (ok_a, ok_b) = (step(&mut a, &mut rng), step(&mut b, &mut r2));
            assert_eq!(ok_a, ok_b);
            if !ok_a {
                break;
            }
        }
        assert_eq!(a.action_log, b.action_log);
        assert_eq!(a.finished, b.finished);
    }
    assert!(positions > 600, "{positions}");
}

/// Version 4's rule flags: 1846's optional rules on every position of walks
/// under each rule set; the issue window opens only in an operating turn.
#[test]
fn g1846_rule_flags_follow_the_options() {
    let col = |name: &str| GLOBAL_FEATURES.iter().position(|x| *x == name).unwrap();
    let cases: &[(&[&str], [f32; 3])] = &[
        (&[], [0.0, 0.0, 0.0]),
        (&["first_ed"], [1.0, 0.0, 0.0]),
        (&["second_ed_co"], [0.0, 1.0, 0.0]),
        (&["issue_until_dividends"], [0.0, 0.0, 1.0]),
        (&["second_ed_co", "issue_until_dividends"], [0.0, 1.0, 1.0]),
    ];
    for (k, (rules, want)) in cases.iter().enumerate() {
        let ids: Vec<u32> = (1001..1005).collect();
        let names: HashMap<u32, String> = ids.iter().map(|&i| (i, format!("Player {i}"))).collect();
        let mut g =
            BaseGame::build_seeded("1846", ids, names, rules.iter().map(|r| r.to_string()).collect(), Some(60 + k as u64));
        let mut rng = StdRng::seed_from_u64(k as u64);
        let mut window = 0;
        for _ in 0..600 {
            let enc = g.encode_tokens();
            let flags: Vec<f32> = RULE_FLAGS_1846.iter().map(|(f, _)| enc.ent_feat[col(f)]).collect();
            assert_eq!(flags, want.to_vec(), "{rules:?} at move {}", g.action_log.len());
            if enc.ent_feat[col("issue_window_open")] == 1.0 {
                window += 1;
                assert_eq!(enc.meta[1], round_kind_id("Operating"));
            }
            if !step(&mut g, &mut rng) {
                break;
            }
        }
        assert!(window > 0, "{rules:?}: the issue window never opened");
    }
}

// ---------------------------------------------------------------------------
// version 1's columns of 1830 and 1867 stay bit-identical
// ---------------------------------------------------------------------------

/// Version 1's widths: hex features, entity features per type, entity and hex
/// pointers, meta. Columns appended since are zero (pointers -1) for 1830 and
/// 1867.
const V1_F_HEX: usize = 106;
const V1_P_ENT: usize = 4;
const V1_P_HEX: usize = 2;
const V1_META: usize = 8;
fn v1_entity_width(t: i32) -> usize {
    match t {
        ENT_GLOBAL => 29,
        ENT_PLAYER => 16,
        ENT_MAJOR | ENT_MINOR | ENT_NATIONAL => 53,
        ENT_PRIVATE | ENT_CONCESSION | ENT_MINOR_PROXY => 28,
        ENT_TRAIN => 17,
        ENT_PHASE => 22,
        _ => 0,
    }
}

struct Digest(u64);
impl Digest {
    fn new() -> Self {
        Digest(0xcbf2_9ce4_8422_2325)
    }
    fn u(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn f(&mut self, v: f32) {
        self.u(v.to_bits() as u64)
    }
    fn i(&mut self, v: i32) {
        self.u(v as u32 as u64)
    }
}

/// Digest of version 1's columns of one encoding; asserts the columns
/// appended since are zero / -1 (1830 and 1867 have none of the 1822 family's
/// state).
fn v1_digest(enc: &TokenEncoding, d: &mut Digest) {
    let (h, e) = (enc.num_hexes, enc.num_entities);
    d.i(enc.title_id);
    for i in 0..h {
        let row = &enc.hex_feat[i * F_HEX..(i + 1) * F_HEX];
        row[..V1_F_HEX].iter().for_each(|v| d.f(*v));
        assert!(row[V1_F_HEX..].iter().all(|v| *v == 0.0), "hex {i}: appended columns not zero");
    }
    for v in [&enc.hex_ptr, &enc.hex_res, &enc.hex_slot_city, &enc.hex_ids] {
        v.iter().for_each(|x| d.i(*x));
    }
    for j in 0..e {
        let t = enc.ent_type[j];
        d.i(t);
        let row = &enc.ent_feat[j * F_ENT..(j + 1) * F_ENT];
        let w = v1_entity_width(t);
        row[..w].iter().for_each(|v| d.f(*v));
        assert!(row[w..].iter().all(|v| *v == 0.0), "entity {j}: appended columns not zero");
        let p = &enc.ent_ptr[j * P_ENT..(j + 1) * P_ENT];
        p[..V1_P_ENT].iter().for_each(|x| d.i(*x));
        assert!(p[V1_P_ENT..].iter().all(|x| *x == PTR_NONE));
        let p = &enc.ent_hex[j * P_HEX..(j + 1) * P_HEX];
        p[..V1_P_HEX].iter().for_each(|x| d.i(*x));
        assert!(p[V1_P_HEX..].iter().all(|x| *x == PTR_NONE));
    }
    d.u(enc.num_relations() as u64);
    enc.rel.iter().for_each(|x| d.i(*x));
    enc.rel_val.iter().for_each(|v| d.f(*v));
    enc.meta[..V1_META].iter().for_each(|x| d.i(*x));
    assert!(enc.meta[V1_META..].iter().all(|x| *x == 0));
}

fn walk_digest(title: &str, players: usize, seed: u64, max_moves: usize) -> (u64, usize) {
    let mut g = new_game(title, players, seed);
    let mut rng = StdRng::seed_from_u64(seed * 7919 + players as u64);
    let mut d = Digest::new();
    let mut n = 0;
    for _ in 0..max_moves {
        v1_digest(&g.encode_tokens(), &mut d);
        n += 1;
        if !step(&mut g, &mut rng) {
            break;
        }
    }
    v1_digest(&g.encode_tokens(), &mut d);
    (d.0, n + 1)
}

/// 1830's and 1867's encodings are version 1's, bit for bit, on fixed random
/// walks (the digests were taken from version 1's encoder, 46c879b's
/// `rl/encode` sources with this file, the same on six runs); every column
/// appended since is zero (pointers -1) for them. The 1830 walk sorts the
/// factored choices (their order varies run to run). A rules or generator
/// change that moves these walks changes the digests too: re-take them from
/// the previous encoder then. 1867's were re-taken on 2026-11-27, when seat 0
/// at a stock-round home token became the auction's opener (it was the first
/// player): the walks' other positions digested the same before and after
/// (22 / 17 / 24 home-token positions changed, 1079 / 1038 / 1149 did not).
#[test]
fn v1_columns_of_1830_and_1867_unchanged() {
    let cases: &[(&str, usize, u64, u64)] = &[
        ("1830", 3, 11, 0x4e5ffe06818115bc), // 1201 positions
        ("1830", 4, 12, 0x5286124f68fa3a35), // 1013 positions
        ("1830", 6, 13, 0x819db69a44ebc66d), // 1029 positions
        ("1867", 3, 11, 0x646ba4e8da5fd4de), // 1102 positions
        ("1867", 4, 12, 0xf50aa390795692cd), // 1056 positions
        ("1867", 6, 13, 0x20ea23559a263c91), // 1174 positions
    ];
    let mut got = Vec::new();
    for &(title, players, seed, want) in cases {
        let (digest, n) = walk_digest(title, players, seed, 1200);
        eprintln!("(\"{title}\", {players}, {seed}, 0x{digest:016x}), // {n} positions");
        got.push((title, players, seed, digest, want));
    }
    for (title, players, seed, digest, want) in got {
        assert_eq!(digest, want, "{title} {players}p seed {seed}: version 1's columns changed");
    }
}

// ---------------------------------------------------------------------------
// throughput (ignored): `cargo test --release --no-default-features
// rl::encode::tests::bench -- --ignored --nocapture`
// ---------------------------------------------------------------------------

fn collect_positions(title: &str, players: usize, seeds: u64, per_game: usize) -> Vec<BaseGame> {
    let mut out = Vec::new();
    for seed in 1..=seeds {
        let mut g = new_game(title, players, seed);
        let mut rng = StdRng::seed_from_u64(seed);
        for n in 0..per_game {
            if n % 3 == 0 {
                out.push(g.clone_for_search());
            }
            if !step(&mut g, &mut rng) {
                break;
            }
        }
    }
    out
}

fn g1822_family(title: &str) -> bool {
    crate::title::resolve(title).is_g1822_family()
}

fn time_per_position<F: FnMut(&BaseGame)>(games: &[BaseGame], reps: usize, mut f: F) -> f64 {
    let t = std::time::Instant::now();
    for _ in 0..reps {
        for g in games {
            f(g);
        }
    }
    t.elapsed().as_secs_f64() / (reps * games.len()) as f64
}

#[cfg(feature = "python")]
#[test]
#[ignore]
fn bench_encoders() {
    for (title, players) in [("1830", 4), ("1867", 4), ("1822", 4), ("1822PNW", 4), ("1822MX", 4), ("1822CA", 5), ("1846", 4)] {
        let games = collect_positions(title, players, 3, 1500);
        // the first encoding of a fresh position (the 1822 family's step
        // evaluation fills the game's graph memos), then again (warm: as after
        // the move generator ran on the position, the pipeline's order)
        let cold = time_per_position(&games, 1, |g| {
            std::hint::black_box(g.encode_tokens());
        });
        let tok = time_per_position(&games, 5, |g| {
            std::hint::black_box(g.encode_tokens());
        });
        let mut line = format!(
            "{title} {players}p: {} positions, token encoder {:.1} us ({:.0}/s), first encoding {:.1} us",
            games.len(),
            tok * 1e6,
            1.0 / tok,
            cold * 1e6
        );
        if g1822_family(title) {
            // the part of an encoding that evaluates Ruby's active step (warm)
            let st = time_per_position(&games, 5, |g| {
                std::hint::black_box(g.g1822_active_step());
            });
            line += &format!(" [active step {:.1} us]", st * 1e6);
        }
        if title == "1830" {
            let legacy = time_per_position(&games, 5, |g| {
                std::hint::black_box(g.encode_canonical());
            });
            line += &format!(", 1830 encoder {:.1} us ({:.0}/s)", legacy * 1e6, 1.0 / legacy);
        }
        let stack = {
            let encs: Vec<TokenEncoding> = games.iter().take(256).map(|g| g.encode_tokens()).collect();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                std::hint::black_box(py::Batch::stack(&encs, true));
            }
            t.elapsed().as_secs_f64() / (20 * encs.len()) as f64
        };
        let stack_plain = {
            let encs: Vec<TokenEncoding> = games.iter().take(256).map(|g| g.encode_tokens()).collect();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                std::hint::black_box(py::Batch::stack(&encs, false));
            }
            t.elapsed().as_secs_f64() / (20 * encs.len()) as f64
        };
        line += &format!(", stacking {:.1} us (maps deduped) / {:.1} us (plain)", stack * 1e6, stack_plain * 1e6);
        eprintln!("{line}");
    }
}

// ---------------------------------------------------------------------------
// 1871 (encoder v5)
// ---------------------------------------------------------------------------

const T1871: &str = crate::title::g1871_data::TITLE;

/// The 1871 spec: its trains (the unlimited D, the H and + trains), its
/// companies with the PEIR companies P1-P7 (each linked to its town company),
/// their abilities from 1871's own table, its market's pool limit.
#[test]
fn g1871_spec() {
    let s = rl_spec_for(T1871);
    assert!(s.is_g1871 && !s.is_g1846 && !s.is_g1822_family);
    let names: Vec<&str> = s.trains.iter().map(|t| t.name).collect();
    assert_eq!(names, vec!["2H", "3H", "4H", "5H", "6H", "2+", "3+", "4+", "7", "D"]);
    let t = |n: &str| &s.trains[s.train_index[n]];
    assert_eq!((t("2H").distance, t("2H").hex_distance, t("2H").towns_free, t("2H").count), (2, true, false, 4));
    assert_eq!((t("3+").distance, t("3+").hex_distance, t("3+").towns_free), (3, false, true));
    assert_eq!((t("7").hex_distance, t("7").towns_free), (false, false));
    assert_eq!((t("D").distance, t("D").count), (999, u32::MAX), "the unlimited D");
    let co: Vec<&str> = s.companies.iter().map(|c| c.sym).collect();
    assert_eq!(co.len(), 19);
    assert_eq!(&co[12..], &["P1", "P2", "P3", "P4", "P5", "P6", "P7"]);
    let c = |n: &str| &s.companies[s.company_index[n]];
    assert_eq!(c("P1").link.as_deref(), Some("So"));
    assert_eq!(c("P7").link.as_deref(), Some("C"));
    assert_eq!((c("P3").value, c("P3").revenue, c("P3").auctionable), (80, 0, true));
    assert!(c("VR").abilities[0] && s.hex_coords[c("VR").ability_hex as usize] == "N18", "VR blocks N18");
    for x in ["MC", "VR", "SB", "IB"] {
        assert!(c(x).abilities[3], "{x} exchanges");
    }
    assert!(c("RA").abilities[5] && c("ML").abilities[5] && c("ML").abilities[7] && c("UB").abilities[7]);
    assert!(c("HSE").abilities.iter().all(|a| !a), "the Hunslet's purchase_train has no flag");
    assert!(s.corps.iter().all(|c| c.ent_type == ENT_MAJOR) && s.corps.len() == 14);
    assert_eq!(s.market_pool_limit, 80.0);
    assert_eq!(s.num_entities, 1 + MAX_SEATS + 14 + 19 + 10 + 10);
}

/// 1871's own invariants on one encoded position (v5): seat 0 is the player
/// the step's entity names (the Union Bank's owner for it and for a
/// corporation it presides), the score, the market, the Union Bank as its
/// company's token (cash, holdings, the shares and president relations it
/// sends), the companies the game does not hold read closed, the piles and the
/// lot, the split. Returns (auction lots, split positions, Union Bank
/// presidencies, Union Bank holdings) seen.
fn g1871_check(g: &BaseGame, enc: &TokenEncoding) -> [usize; 4] {
    use crate::g1871::shares::ub_id;
    use crate::g1871::{Ent, RoundKind};
    let spec = rl_spec_for(T1871);
    let ctx = format!("1871 {}p move {}", g.players.len(), g.action_log.len());
    let st = g.g71();
    let np = g.players.len();
    let rot = enc.meta[5] as usize;
    let sc = g.starting_cash as f32;
    let mut seen = [0usize; 4];
    let ub_ent = (spec.e_company0 + spec.company_index[crate::g1871::UB_COMPANY]) as i32;
    // the mover
    if let Some(bi) = (!g.finished).then(|| g.g1871_active_step()).flatten() {
        let first_live = g.players.iter().find(|p| !p.bankrupt).map(|p| p.id);
        let want = match g.g1871_step_current_entity(bi) {
            Some(Ent::Player(p)) => Some(p),
            Some(Ent::UnionBank) => g.g1871_ub_owner(),
            Some(Ent::Corp(c)) => {
                let o = &st.corps[&c].owner;
                if *o == ub_id() {
                    g.g1871_ub_owner()
                } else {
                    o.player_id()
                }
            }
            Some(Ent::Company(co)) => {
                let o = g.companies[g.company_idx[co.as_str()]].owner.clone();
                o.player_id().or_else(|| o.corp_sym().and_then(|c| g.g1871_corp_player(c)))
            }
            None => None,
        };
        assert_eq!(g.rl_mover_id(), want.or(first_live), "{ctx}: mover");
        assert_eq!(Some(g.players[rot].id), g.rl_mover_id(), "{ctx}: seat 0");
    }
    // the score, the Union Bank's worth to its owner
    let pc = |n: &str| PLAYER_FEATURES.iter().position(|x| *x == n).unwrap();
    for s in 0..np {
        let pid = g.players[(s + rot) % np].id;
        let f = &enc.ent_feat[(1 + s) * F_ENT..(2 + s) * F_ENT];
        let want = (g.g1871_player_value(pid) as f32 / sc / 4.0).clamp(-FEATURE_CLIP, FEATURE_CLIP);
        assert!((f[pc("net_worth")] - want).abs() < 1e-5, "{ctx}: seat {s} net worth");
        let ub = if g.g1871_owns_ub(pid) { g.g1871_ub_value() as f32 / sc } else { 0.0 };
        assert!((f[pc("tax_haven_value")] - ub.clamp(-FEATURE_CLIP, FEATURE_CLIP)).abs() < 1e-5, "{ctx}: seat {s} UB");
        let pile = st.unsold.get(&pid).map_or(0, |v| v.len()) as f32 / 5.0;
        assert_eq!(f[pc("pile_left")], pile, "{ctx}: seat {s} pile");
    }
    // the corporations: the market, the Union Bank's presidencies
    let kc = |n: &str| CORPORATION_FEATURES.iter().position(|x| *x == n).unwrap();
    let rels: Vec<(i32, i32, i32, f32)> =
        (0..enc.num_relations()).map(|r| (enc.rel[r * 3], enc.rel[r * 3 + 1], enc.rel[r * 3 + 2], enc.rel_val[r])).collect();
    for (i, cs) in spec.corps.iter().enumerate() {
        let j = spec.e_corp0 + i;
        let f = &enc.ent_feat[j * F_ENT..(j + 1) * F_ENT];
        let want = g.g1871_price(cs.sym).unwrap_or(0) as f32 / spec.max_market_price;
        assert_eq!(f[kc("share_price")], want, "{ctx}: {} price", cs.sym);
        let closed = g.corporations[g.corp_idx[cs.sym]].closed;
        let ub_pres = !closed && st.corps[cs.sym].owner == ub_id();
        if ub_pres {
            seen[2] += 1;
            assert_eq!(enc.ent_ptr[j * P_ENT], ub_ent, "{ctx}: {} presided by the Union Bank", cs.sym);
            assert!(rels.iter().any(|r| (r.0, r.1, r.2) == (ub_ent, j as i32, REL_PRESIDENT)), "{ctx}: {}", cs.sym);
            assert_eq!(f[kc("has_president")], 1.0);
        }
        let ub_pct = st.shares.all.iter().filter(|s| s.corp == cs.sym && !s.deleted && s.owner == ub_id()).map(|s| s.percent).sum::<i32>();
        let rel = rels.iter().find(|r| (r.0, r.1, r.2) == (ub_ent, j as i32, REL_SHARES)).map_or(0.0, |r| r.3);
        assert!((rel - ub_pct as f32 / 100.0).abs() < 1e-6, "{ctx}: the Union Bank's {}", cs.sym);
        if ub_pct > 0 {
            seen[3] += 1;
        }
        if cs.sym == crate::g1871::PEIR && !closed {
            let left = st.peir_shares.len() as f32;
            assert!((f[kc("total_units")] * 10.0 - left).abs() < 1e-5, "{ctx}: the PEIR's {left} shares");
        }
    }
    // the companies: the ones the game does not hold, the Union Bank's cash, the piles, the lot
    let cc = |n: &str| COMPANY_FEATURES.iter().position(|x| *x == n).unwrap();
    let r = &st.round;
    let lot = (r.kind == RoundKind::Auction).then(|| r.auction.auctioning.clone()).flatten();
    for k in 0..spec.companies.len() {
        let j = spec.e_company0 + k;
        let f = &enc.ent_feat[j * F_ENT..(j + 1) * F_ENT];
        let sym = spec.companies[k].sym;
        let Some(&gi) = g.company_idx.get(sym) else {
            assert_eq!(f[cc("closed")], 1.0, "{ctx}: the absent {sym} reads closed");
            continue;
        };
        if sym == crate::g1871::UB_COMPANY {
            assert!((f[cc("cash")] - (st.ub_cash as f32 / sc).clamp(-FEATURE_CLIP, FEATURE_CLIP)).abs() < 1e-5);
        }
        let in_pile = !g.companies[gi].closed && st.unsold.values().any(|v| v.iter().any(|c| c == sym));
        assert_eq!(f[cc("in_pile")], in_pile as u8 as f32, "{ctx}: {sym} pile");
        let piled = rels.iter().filter(|x| x.1 == j as i32 && x.2 == REL_PILE).count();
        assert_eq!(piled, in_pile as usize, "{ctx}: {sym} pile relation");
        assert_eq!(f[cc("up_for_auction")], (lot.as_deref() == Some(sym)) as u8 as f32, "{ctx}: {sym} lot");
    }
    if let Some(co) = &lot {
        seen[0] += 1;
        let want = (spec.e_company0 + spec.company_index[co.as_str()]) as i32;
        assert_eq!(enc.ent_ptr[3], want, "{ctx}: the lot pointer");
    }
    // the split
    let gc = |n: &str| GLOBAL_FEATURES.iter().position(|x| *x == n).unwrap();
    let split = if r.kind == RoundKind::Stock { r.split } else { 0 };
    assert_eq!(enc.ent_feat[gc("split_state")], split as f32 / 6.0, "{ctx}: split state");
    if split > 0 {
        seen[1] += 1;
        let parent = r.split_corporation.as_deref().unwrap();
        assert_eq!(enc.ent_ptr[3], (spec.e_corp0 + spec.corp_index[parent]) as i32, "{ctx}: the split's lot pointer");
    }
    assert_eq!(enc.ent_feat[gc("tranche_open")], g.g1871_tranch_available() as u8 as f32);
    seen
}

/// Every position of step 1's index fuzz walks (`rl::g1871::tests::walks(1,
/// true)`: 3 and 4 players x both policies, the code's rules and every
/// printed-rules option, every game to its end) encodes, passes the shared
/// invariants and 1871's own (`g1871_check`), and encodes the same on a clone.
#[test]
fn g1871_fuzz_walks_encode() {
    use crate::rl::g1871::tests::{index_walk_observed, walks};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let ws = walks(1, true);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Result<(usize, [usize; 4], HashSet<&'static str>), String>>> = Mutex::new(Vec::new());
    let threads: usize = std::env::var("G1871_INDEX_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(p, seed, rules, pol)) = ws.get(i) else { break };
                let r = std::panic::catch_unwind(|| {
                    let mut stats = Stats::default();
                    let mut counts = [0usize; 4];
                    let res = index_walk_observed(p, seed, rules, 4000, pol, &mut |g| {
                        let enc = g.encode_tokens();
                        check(g, &enc, &mut stats);
                        assert_eq!(enc, g.clone_for_search().encode_tokens(), "clone encodes differently");
                        let c = g1871_check(g, &enc);
                        for k in 0..4 {
                            counts[k] += c[k];
                        }
                    });
                    res.map(|_| (stats.positions, counts, stats.step_kinds))
                });
                let r = r.unwrap_or_else(|e| {
                    let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
                    Err(format!("PANIC {p}p seed {seed} {rules:?} {pol:?}: {}", msg.unwrap_or_default()))
                });
                results.lock().unwrap().push(r);
            });
        }
    });
    let results = results.into_inner().unwrap();
    let failures: Vec<&String> = results.iter().filter_map(|r| r.as_ref().err()).collect();
    assert!(failures.is_empty(), "{} failures:\n{:#?}", failures.len(), failures);
    let (mut positions, mut counts, mut kinds) = (0, [0usize; 4], HashSet::new());
    for (n, c, k) in results.into_iter().flatten() {
        positions += n;
        for i in 0..4 {
            counts[i] += c[i];
        }
        kinds.extend(k);
    }
    eprintln!(
        "1871 fuzz walks: {} walks, {positions} positions encoded; auction lots {}, split {}, Union Bank \
         presidencies {}, Union Bank holdings {}; steps {kinds:?}",
        ws.len(),
        counts[0],
        counts[1],
        counts[2],
        counts[3]
    );
    // 5,641 positions on upstream 0721e11's rules, 4,766 on 389f41a's (db22126: auto-floating from the market and the
    // Union Bank's emergency money end these walks sooner); a floor against walks that stop early, not a pin.
    assert!(positions > 4_000, "{positions}");
    assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
    for k in ["Auction", "BuySellParShares", "SplitCorporation", "Track", "BuyTrain"] {
        assert!(kinds.contains(k), "never reached {k}: {kinds:?}");
    }
}

/// Encoding reads the game without changing what it does next (Ruby's memoized
/// active step, the graph caches): two copies walked in lockstep, one encoded at
/// every position, offer the same moves throughout.
#[test]
fn g1871_encoding_leaves_the_game_alone() {
    let wires = |g: &mut BaseGame| -> Vec<String> {
        g.g1871_legal_moves_with(CrossPlayerPolicy::RESTRICTED)
            .iter()
            .map(|m| format!("{} {:?}", g.g1871_move_wire(m), m.price.map(|r| (r.lo, r.hi, r.step))))
            .collect()
    };
    let mut positions = 0;
    for (players, seed) in [(3usize, 41u64), (4, 42), (3, 43), (4, 44)] {
        let mut a = crate::rl::g1871::tests::new_game(players, seed, &[]);
        let mut b = crate::rl::g1871::tests::new_game(players, seed, &[]);
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..3000 {
            if a.finished {
                break;
            }
            let _ = a.encode_tokens();
            let (wa, wb) = (wires(&mut a), wires(&mut b));
            assert_eq!(wa, wb, "{players}p seed {seed} move {}", a.action_log.len());
            positions += 1;
            let moves = a.g1871_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
            assert!(!moves.is_empty());
            let busy: Vec<_> = moves.iter().filter(|m| m.action.action_type() != "pass").collect();
            let m = if !busy.is_empty() && rng.gen::<f64>() < 0.75 {
                busy[rng.gen_range(0..busy.len())].clone()
            } else {
                moves[rng.gen_range(0..moves.len())].clone()
            };
            let m = match m.price {
                Some(r) if r.hi > r.lo => m.with_price(r.lo + r.step.max(1) * rng.gen_range(0..=(r.hi - r.lo) / r.step.max(1))),
                _ => m,
            };
            a.rl_apply_move_of(&m).unwrap();
            b.rl_apply_move_of(&m).unwrap();
        }
        assert_eq!(a.action_log, b.action_log);
        assert!(a.finished && b.finished);
    }
    assert!(positions > 500, "{positions}");
}
