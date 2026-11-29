//! 1817 routes: pricing a recorded route (Ruby `Route#revenue` with G1817's
//! `revenue_for`) and the auto-router (the revenue-maximising legal run of
//! a corporation's unoperated trains) — docs/RUST_PORT_1817_1871_1846.md
//! §1.2 mechanism 7.
//!
//! The rules (route.rb, Game::Base, G1817):
//! * a train of distance n visits at most n stops (cities, towns and
//!   offboards cost 1 each) and every visited stop pays (`compute_stops`
//!   for a numeric distance);
//! * at least two stops, one of them a city the corporation has tokened;
//! * no node twice (`check_cycles!`), no two stops on one hex (G1817's
//!   "Route visits same hex twice": New York's two cities, one route);
//! * a route never passes THROUGH an offboard or a city whose every slot
//!   holds another corporation's token (`check_connected` → `blocks?`);
//! * the run's routes share no track (`check_overlap`: one key per path end
//!   on a hex edge and per node-to-node path);
//! * revenue: the stops in the current phase (the preprinted phased
//!   revenues of the map's DSL: offboards, Cleveland, Toronto), +$10 per stop
//!   on a bridged hex, +$10 per mine and per ranch hex the route's track
//!   touches (`Route#all_hexes`), and with `modern_trains` +$10 / +$20 per
//!   stop that is a city the corporation tokened on a 7 / 8 train.
//!
//! A recorded route that carries its revenue is not priced (Ruby keeps the
//! stored `revenue`); one without (the fixtures) is rebuilt from its
//! `connections` the way `Route#connection_data` does (the node chains whose
//! hexes match each connection, joined pairwise at one shared node).

use std::collections::{HashMap, HashSet};

use crate::actions::{GameError, RouteData};
use crate::game::BaseGame;
use crate::tiles::PathEndpoint;

use super::graph::{Node, NodeKind};

/// Walk-step budget of one router call, shared fairly among the start nodes
/// (a safety net: a call that runs out reports itself inexact, as does one
/// where any of the caps below dropped a route, a chain or a variant).
const STEP_BUDGET: u64 = 20_000_000;
/// Routes kept per train distance for the combination search.
const TOP_K: usize = 20_000;
/// Routes kept per start node and distance besides the TOP_K best of all
/// (each start's own list: a dense core's routes would otherwise crowd out
/// the disjoint partners elsewhere).
const TOP_K_START: usize = 2_000;
/// Nodes the combination search may visit.
const COMBO_BUDGET: u64 = 20_000_000;
/// Track variants walked per pair of nodes (the most bonus, the fewest keys,
/// among those free of the route's own track), of the CHAIN_CACHE kept.
const CHAIN_VARIANTS: usize = 6;
const CHAIN_CACHE: usize = 16;
/// Variants kept per sequence of stops, revenue and train distance.
const ROUTE_VARIANTS: usize = 8;

type PathRef = (usize, usize);

/// One node-to-node chain of track (no node in between).
#[derive(Clone, Debug)]
struct Chain {
    from: Node,
    to: Node,
    paths: Vec<PathRef>,
    /// `chain_id`: the paths' hexes (a junction's second path skipped).
    hex_ids: Vec<usize>,
    /// check_overlap keys.
    keys: Vec<u64>,
}

struct Ctx<'a> {
    g: &'a BaseGame,
    corp: &'a str,
    nbs: &'a HashMap<usize, std::collections::BTreeMap<u8, usize>>,
}

fn endpoint_node(e: &PathEndpoint, hex: usize) -> Option<Node> {
    match e {
        PathEndpoint::City(i) => Some(Node { hex, kind: NodeKind::City, index: *i }),
        PathEndpoint::Town(i) => Some(Node { hex, kind: NodeKind::Town, index: *i }),
        PathEndpoint::Offboard(i) => Some(Node { hex, kind: NodeKind::Offboard, index: *i }),
        _ => None,
    }
}

impl<'a> Ctx<'a> {
    fn tile(&self, h: usize) -> &'a crate::graph::Tile {
        &self.g.hexes[h].tile
    }
    fn pd(&self, p: PathRef) -> &'a crate::tiles::PathDef {
        &self.tile(p.0).paths[p.1]
    }
    fn nodes_of(&self, p: PathRef) -> Vec<Node> {
        let pd = self.pd(p);
        [endpoint_node(&pd.a, p.0), endpoint_node(&pd.b, p.0)].into_iter().flatten().collect()
    }
    fn edges_of(&self, p: PathRef) -> Vec<u8> {
        let pd = self.pd(p);
        [pd.a.edge_num(), pd.b.edge_num()].into_iter().flatten().collect()
    }
    fn junction(&self, p: PathRef) -> bool {
        let pd = self.pd(p);
        pd.a == PathEndpoint::Junction || pd.b == PathEndpoint::Junction
    }
    fn node_paths(&self, n: Node) -> Vec<PathRef> {
        (0..self.tile(n.hex).paths.len()).map(|i| (n.hex, i)).filter(|&p| self.nodes_of(p).contains(&n)).collect()
    }
    /// check_overlap's keys of one path.
    fn keys_of(&self, p: PathRef) -> Vec<u64> {
        let mut k: Vec<u64> = self.edges_of(p).into_iter().map(|e| (p.0 as u64) * 8 + e as u64).collect();
        if self.nodes_of(p).len() > 1 {
            k.push(1_000_000 + (p.0 as u64) * 32 + p.1 as u64);
        }
        k
    }
    /// City#blocks? / Offboard#blocks? for the corporation.
    fn blocks(&self, n: Node) -> bool {
        match n.kind {
            NodeKind::Offboard => true,
            NodeKind::Town => false,
            NodeKind::City => {
                let c = &self.tile(n.hex).cities[n.index];
                !(c.tokened_by(self.corp) || c.tokens.iter().any(|t| t.is_none()) || c.tokens.iter().flatten().any(|t| t.token_type == "neutral"))
            }
        }
    }

    /// Ruby `get_node_chains(start, *)`: every chain `Path#walk` finds from
    /// the start node's paths (a DFS over edges and junctions that never
    /// passes a node), in walk order.
    fn chains_from(&self, start: Node) -> Vec<Chain> {
        let mut out = Vec::new();
        for sp in self.node_paths(start) {
            let mut stack: Vec<PathRef> = Vec::new();
            let mut edge_count: HashMap<(usize, u8), i32> = HashMap::new();
            let mut junction_count: HashMap<usize, i32> = HashMap::new();
            self.walk(sp, None, None, start, &mut stack, &mut edge_count, &mut junction_count, &mut out);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        p: PathRef,
        skip: Option<u8>,
        jskip: Option<usize>,
        start: Node,
        stack: &mut Vec<PathRef>,
        edge_count: &mut HashMap<(usize, u8), i32>,
        junction_count: &mut HashMap<usize, i32>,
        out: &mut Vec<Chain>,
    ) {
        if stack.contains(&p) {
            return;
        }
        let junction = self.junction(p);
        if junction && junction_count.get(&p.0).copied().unwrap_or(0) > 1 {
            return;
        }
        let edges = self.edges_of(p);
        if edges.iter().map(|&e| edge_count.get(&(p.0, e)).copied().unwrap_or(0)).sum::<i32>() > 0 {
            return;
        }
        if junction && self.pd(p).terminal {
            return;
        }
        stack.push(p);
        if junction {
            *junction_count.entry(p.0).or_insert(0) += 1;
        }
        // the yield: a chain ends at every node of this path but the start
        for n in self.nodes_of(p) {
            if n != start {
                out.push(self.make_chain(start, n, stack));
            }
        }
        if junction && jskip != Some(p.0) {
            for j in 0..self.tile(p.0).paths.len() {
                if self.junction((p.0, j)) {
                    self.walk((p.0, j), None, Some(p.0), start, stack, edge_count, junction_count, out);
                }
            }
        }
        for e in edges {
            if Some(e) == skip {
                continue;
            }
            let Some(&nb) = self.nbs.get(&p.0).and_then(|m| m.get(&e)) else { continue };
            *edge_count.entry((p.0, e)).or_insert(0) += 1;
            let inv = (e + 3) % 6;
            for q in 0..self.tile(nb).paths.len() {
                if self.edges_of((nb, q)).contains(&inv) {
                    self.walk((nb, q), Some(inv), None, start, stack, edge_count, junction_count, out);
                }
            }
            *edge_count.entry((p.0, e)).or_insert(0) -= 1;
        }
        stack.pop();
        if junction {
            *junction_count.entry(p.0).or_insert(0) -= 1;
        }
    }

    fn make_chain(&self, from: Node, to: Node, paths: &[PathRef]) -> Chain {
        // chain_id: skip a path whose junction was seen
        let mut seen_j: HashSet<usize> = HashSet::new();
        let mut hex_ids = Vec::new();
        for &p in paths {
            let j = self.junction(p);
            if !(j && seen_j.contains(&p.0)) {
                hex_ids.push(p.0);
            }
            if j {
                seen_j.insert(p.0);
            }
        }
        let keys = paths.iter().flat_map(|&p| self.keys_of(p)).collect();
        Chain { from, to, paths: paths.to_vec(), hex_ids, keys }
    }

    /// `tile.nodes` of a hex (cities, towns, offboards).
    fn hex_nodes(&self, h: usize) -> Vec<Node> {
        let t = self.tile(h);
        (0..t.cities.len())
            .map(|i| Node { hex: h, kind: NodeKind::City, index: i })
            .chain((0..t.towns.len()).map(|i| Node { hex: h, kind: NodeKind::Town, index: i }))
            .chain((0..t.offboards.len()).map(|i| Node { hex: h, kind: NodeKind::Offboard, index: i }))
            .collect()
    }

    fn tokened(&self, n: Node) -> bool {
        n.kind == NodeKind::City && self.tile(n.hex).cities[n.index].tokened_by(self.corp)
    }
}

/// A stop's revenue in the current phase (Ruby `route_base_revenue`: the
/// latest phase colour the center defines).
pub(crate) fn stop_revenue(g: &BaseGame, n: Node) -> i32 {
    let hex = &g.hexes[n.hex];
    let t = &hex.tile;
    let preprinted = !super::track::tile_laid(t);
    let (kind, flat) = match n.kind {
        NodeKind::City => ("city", t.cities.get(n.index).map_or(0, |c| c.revenue)),
        NodeKind::Town => ("town", t.towns.get(n.index).map_or(0, |c| c.revenue)),
        NodeKind::Offboard => ("offboard", t.offboards.get(n.index).map_or(0, |c| c.revenue)),
    };
    if preprinted {
        for color in g.phase.tiles.iter().rev() {
            if let Some(v) = g.g1817_dsl_revenue(&hex.id, kind, n.index, color) {
                return v;
            }
        }
    }
    flat
}

/// G1817#revenue_for of a route's stops and track (the base stops plus the
/// bridges, the mines and ranches the track touches, the modern trains'
/// station bonus).
fn revenue_for(g: &BaseGame, corp: &str, distance: u32, stops: &[Node], all_hexes: &HashSet<usize>) -> i32 {
    let mut rev: i32 = stops.iter().map(|&n| stop_revenue(g, n)).sum();
    rev += 10 * stops.iter().filter(|n| g.g1817_bridged(n.hex)).count() as i32;
    if g.g1817_rule("modern_trains") && (distance == 7 || distance == 8) {
        let per = if distance == 7 { 10 } else { 20 };
        rev += per * stops.iter().filter(|n| g.g1817_node_tokened(n.hex, n.kind, n.index, corp)).count() as i32;
    }
    for &h in all_hexes {
        let id = &g.hexes[h].id;
        if g.g1817_assigned(id, "mine") {
            rev += 10;
        }
        if g.g1817_assigned(id, "ranch") {
            rev += 10;
        }
    }
    rev
}

/// The connection data of one recorded route: its stops in order and its
/// track (None when the connections match no chains, as Ruby's empty
/// `connection_data`).
fn connection_data(ctx: &Ctx, conns: &[Vec<String>], other: &HashSet<u64>) -> Option<(Vec<Node>, Vec<Chain>)> {
    let g = ctx.g;
    let mut possibilities: Vec<Vec<Chain>> = Vec::new();
    for hex_ids in conns {
        let ids: Vec<usize> = hex_ids.iter().filter_map(|h| g.hex_idx.get(h.split(' ').next().unwrap_or(h)).copied()).collect();
        if ids.is_empty() {
            possibilities.push(Vec::new());
            continue;
        }
        let (sh, eh) = (ids[0], *ids.last().unwrap());
        let mut matching = Vec::new();
        for s in ctx.hex_nodes(sh) {
            let chains = ctx.chains_from(s);
            for e in ctx.hex_nodes(eh) {
                if s == e {
                    continue;
                }
                let mut cs: Vec<&Chain> = chains.iter().filter(|c| c.to == e).collect();
                cs.sort_by_key(|c| c.paths.len());
                for c in cs {
                    if c.hex_ids == ids {
                        matching.push(c.clone());
                    }
                }
            }
        }
        possibilities.push(matching);
    }
    let disjoint = |c: &Chain, used: &HashSet<u64>| c.keys.iter().all(|k| !used.contains(k));
    if possibilities.len() == 1 {
        let c = possibilities[0].iter().find(|c| (ctx.tokened(c.from) || ctx.tokened(c.to)) && disjoint(c, other))?;
        return Some((vec![c.from, c.to], vec![c.clone()]));
    }
    let mut used = other.clone();
    let mut stops: Vec<Node> = Vec::new();
    let mut chains: Vec<Chain> = Vec::new();
    for w in 0..possibilities.len().saturating_sub(1) {
        let a_list: Vec<&Chain> = possibilities[w].iter().filter(|c| disjoint(c, &used)).collect();
        let b_list: Vec<&Chain> = possibilities[w + 1].iter().filter(|c| disjoint(c, &used)).collect();
        let mut found = None;
        'outer: for a in &a_list {
            for b in &b_list {
                let an = [a.from, a.to];
                let bn = [b.from, b.to];
                let middle: Vec<Node> = an.iter().filter(|n| bn.contains(n)).copied().collect();
                if middle.len() != 1 {
                    continue;
                }
                if a.keys.iter().any(|k| b.keys.contains(k)) {
                    continue;
                }
                found = Some(((*a).clone(), (*b).clone(), middle[0]));
                break 'outer;
            }
        }
        let (a, b, mid) = found?;
        let left = if a.from == mid { a.to } else { a.from };
        let right = if b.from == mid { b.to } else { b.from };
        if w == 0 {
            stops.push(left);
            stops.push(mid);
            chains.push(a.clone());
        }
        stops.push(right);
        chains.push(b.clone());
        used.extend(a.keys.iter().copied());
    }
    Some((stops, chains))
}

/// The revenues of a `run_routes` whose routes carry none (Ruby prices them).
pub(crate) fn price_recorded(g: &BaseGame, corp: &str, routes: &[RouteData]) -> Result<Vec<i32>, GameError> {
    let ctx = Ctx { g, corp, nbs: g.g1817_neighbors() };
    let ci = g.g1817_ci(corp);
    let mut used: HashSet<u64> = HashSet::new();
    let mut out = Vec::new();
    for r in routes {
        if let Some(v) = r.revenue {
            out.push(v);
            continue;
        }
        let t = g.corporations[ci]
            .trains
            .iter()
            .find(|t| t.id == r.train_name)
            .ok_or_else(|| GameError::new(format!("unknown train {}", r.train_name)))?;
        let Some((stops, chains)) = connection_data(&ctx, &r.connections, &used) else {
            return Err(GameError::new(format!("route of {} matches no track", r.train_name)));
        };
        let mut uniq: Vec<Node> = Vec::new();
        for s in stops {
            if !uniq.contains(&s) {
                uniq.push(s);
            }
        }
        let all_hexes: HashSet<usize> = chains.iter().flat_map(|c| c.paths.iter().map(|p| p.0)).collect();
        for c in &chains {
            used.extend(c.keys.iter().copied());
        }
        out.push(revenue_for(g, corp, t.distance, &uniq, &all_hexes));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The auto-router
// ---------------------------------------------------------------------------

/// A walked route kept for a train distance: its stops and chains.
#[derive(Clone, Debug)]
struct Walked {
    stops: Vec<Node>,
    chains: Vec<usize>,
}

/// The router's answer.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) struct AutoRun {
    pub routes: Vec<RouteData>,
    pub revenue: i32,
    /// Provably the best run: no step or search budget ran out, and no cap
    /// (TOP_K, TOP_K_START, CHAIN_CACHE, CHAIN_VARIANTS, ROUTE_VARIANTS, the
    /// bound on hopeless extensions, which only prunes once the lists are
    /// full) dropped a candidate. False says only that the run may not be
    /// the best, not that it isn't.
    pub exact: bool,
}

/// A chain as the router walks it: the dense ids of its track keys and of
/// the hexes it touches.
struct RChain {
    to: Node,
    keys: Vec<u32>,
    hexes: Vec<u32>,
}

/// A bounded best-first list of (revenue, route) per train distance.
struct TopK {
    k: usize,
    /// (revenue, slab index), kept as a min-heap.
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(i32, usize)>>,
    /// Variants recorded per sequence of stops and revenue.
    seen: HashMap<(u128, i32), usize>,
}

impl TopK {
    fn wants(&self, rev: i32) -> bool {
        self.heap.len() < self.k || self.heap.peek().map_or(true, |m| rev > (m.0).0)
    }
    /// Keeps the route; when the list was full, its worst falls off (its
    /// slab id returned).
    fn push(&mut self, rev: i32, id: usize) -> Option<usize> {
        self.heap.push(std::cmp::Reverse((rev, id)));
        if self.heap.len() > self.k {
            return self.heap.pop().map(|m| (m.0).1);
        }
        None
    }
}

struct RouterWalk<'a> {
    ctx: Ctx<'a>,
    /// Chains from each node, built once (`all` holds the Ruby chains for
    /// the wire, `rc` the walk's dense form).
    out_chains: HashMap<Node, Vec<usize>>,
    all: Vec<Chain>,
    rc: Vec<RChain>,
    key_ids: HashMap<u64, u32>,
    /// The per-stop and per-hex prices (dense hex ids are hex indices).
    max_stops: usize,
    dists: Vec<u32>,
    modern: bool,
    steps: u64,
    limit: u64,
    exhausted: bool,
    /// A cap dropped a chain, a variant or a route (the run is then not
    /// proven best).
    truncated: bool,
    /// How many lists hold each slab route for each distance (`id * nd + di`).
    held: Vec<u8>,
    slab: Vec<Walked>,
    tops: Vec<TopK>,
    /// The live start's first list (`tops[top_base + di]`), and the lists
    /// of all starts' best (`tops[global_base + di]`).
    top_base: usize,
    global_base: usize,
    // walk state
    used: Vec<u64>,
    stop_hex: Vec<bool>,
    hex_count: Vec<u16>,
    bonus_hexes: Vec<bool>,
    stops: Vec<Node>,
    chain_stack: Vec<usize>,
    base: i32,
    bridged: i32,
    tokened: i32,
    hex_bonus: i32,
    /// The most one stop can pay (revenue + bridge), and all the bonus hexes'.
    max_stop: i32,
    bonus_cap: i32,
}

impl<'a> RouterWalk<'a> {
    fn key_id(&mut self, k: u64) -> u32 {
        let n = self.key_ids.len() as u32;
        *self.key_ids.entry(k).or_insert(n)
    }

    fn chains_of(&mut self, n: Node) -> Vec<usize> {
        if let Some(v) = self.out_chains.get(&n) {
            return v.clone();
        }
        // per node reached, the CHAIN_VARIANTS best variants of the track
        // (the most mine / ranch bonus, then the fewest track keys): a dense
        // map joins two nodes in many ways, and the routes' variants multiply
        let mut cs = self.ctx.chains_from(n);
        let g = self.ctx.g;
        let bonus = |c: &Chain| -> i32 {
            let mut hs: Vec<usize> = c.paths.iter().map(|p| p.0).collect();
            hs.sort_unstable();
            hs.dedup();
            hs.into_iter().map(|h| g.g1817_hex_bonus(h)).sum()
        };
        cs.sort_by_key(|c| (c.to, std::cmp::Reverse(bonus(c)), c.keys.len(), c.paths.len()));
        let mut kept: Vec<Chain> = Vec::new();
        for c in cs {
            if kept.iter().any(|k| k.to == c.to && k.keys == c.keys) {
                continue;
            }
            if kept.iter().filter(|k| k.to == c.to).count() < CHAIN_CACHE {
                kept.push(c);
            } else {
                self.truncated = true;
            }
        }
        let mut ids = Vec::new();
        for c in kept {
            let keys: Vec<u32> = c.keys.clone().into_iter().map(|k| self.key_id(k)).collect();
            let mut hexes: Vec<u32> = c.paths.iter().map(|p| p.0 as u32).collect();
            hexes.sort_unstable();
            hexes.dedup();
            self.rc.push(RChain { to: c.to, keys, hexes });
            self.all.push(c);
            ids.push(self.all.len() - 1);
        }
        self.out_chains.insert(n, ids.clone());
        ids
    }

    #[inline]
    fn used_get(&self, k: u32) -> bool {
        self.used.get((k / 64) as usize).map_or(false, |w| w >> (k % 64) & 1 == 1)
    }
    #[inline]
    fn used_set(&mut self, k: u32, v: bool) {
        let w = (k / 64) as usize;
        if self.used.len() <= w {
            self.used.resize(w + 1, 0);
        }
        if v {
            self.used[w] |= 1 << (k % 64);
        } else {
            self.used[w] &= !(1 << (k % 64));
        }
    }

    fn stop_value(&self, n: Node) -> (i32, i32, i32) {
        let g = self.ctx.g;
        (
            stop_revenue(g, n),
            i32::from(g.g1817_bridged(n.hex)),
            i32::from(g.g1817_node_tokened(n.hex, n.kind, n.index, self.ctx.corp)),
        )
    }

    /// The stops on the stack in order, packed (16 bits a node: a route has
    /// at most 8 stops).
    fn stop_seq_key(&self) -> u128 {
        self.stops
            .iter()
            .map(|n| ((n.hex as u16) << 4) | ((n.kind as u16) << 2) | n.index as u16)
            .fold(0u128, |a, x| (a << 16) | x as u128)
    }

    /// Price the route on the stack for each distance it fits, keep it where
    /// it makes a top list.
    fn record(&mut self) {
        if self.tokened == 0 && !self.stops.iter().any(|&n| self.ctx.tokened(n)) {
            return;
        }
        let first = self.stops[0];
        let last = *self.stops.last().unwrap();
        if !(first < last) {
            return;
        }
        let mut slab_id: Option<usize> = None;
        for di in 0..self.dists.len() {
            let d = self.dists[di];
            if self.stops.len() > d as usize {
                continue;
            }
            let mut rev = self.base + 10 * self.bridged + self.hex_bonus;
            if self.modern && (d == 7 || d == 8) {
                rev += if d == 7 { 10 } else { 20 } * self.tokened;
            }
            if rev <= 0 {
                continue;
            }
            // (a route the combination search can't see for this distance —
            // kept by neither list, or later evicted from both — makes the
            // run unproven)
            let mut kept = false;
            for ti in [self.top_base + di, self.global_base + di] {
                if !self.tops[ti].wants(rev) {
                    continue;
                }
                let set = (self.stop_seq_key(), rev);
                if self.tops[ti].seen.get(&set).copied().unwrap_or(0) >= ROUTE_VARIANTS {
                    continue;
                }
                *self.tops[ti].seen.entry(set).or_insert(0) += 1;
                let nd = self.dists.len();
                let id = *slab_id.get_or_insert_with(|| {
                    self.slab.push(Walked { stops: self.stops.clone(), chains: self.chain_stack.clone() });
                    self.held.resize(self.slab.len() * nd, 0);
                    self.slab.len() - 1
                });
                kept = true;
                self.held[id * nd + di] += 1;
                if let Some(gone) = self.tops[ti].push(rev, id) {
                    let h = &mut self.held[gone * nd + di];
                    *h -= 1;
                    if *h == 0 {
                        self.truncated = true;
                    }
                }
            }
            if !kept {
                self.truncated = true;
            }
        }
    }

    fn dfs(&mut self) {
        if self.steps >= self.limit {
            self.exhausted = true;
            return;
        }
        self.steps += 1;
        if self.stops.len() >= 2 {
            self.record();
        }
        if self.stops.len() >= self.max_stops {
            return;
        }
        // no extension can make a top list: the most the remaining stops and
        // the bonus hexes could add, per distance still open
        let len = self.stops.len();
        let now = self.base + 10 * self.bridged + self.hex_bonus;
        let hopeless = self.dists.iter().enumerate().all(|(di, &d)| {
            if d as usize <= len {
                return true;
            }
            let mut bound = now + (d as usize - len) as i32 * self.max_stop + (self.bonus_cap - self.hex_bonus);
            if self.modern && (d == 7 || d == 8) {
                bound += if d == 7 { 10 } else { 20 } * (self.tokened + (d as usize - len) as i32);
            }
            [self.top_base + di, self.global_base + di].iter().all(|&ti| {
                let t = &self.tops[ti];
                t.heap.len() >= t.k && t.heap.peek().map_or(false, |m| bound <= (m.0).0)
            })
        });
        if hopeless {
            self.truncated = true;
            return;
        }
        let last = *self.stops.last().unwrap();
        // a blocking node only ends a route (the first stop may block)
        if self.stops.len() >= 2 && self.ctx.blocks(last) {
            return;
        }
        // per node reached, the first CHAIN_VARIANTS variants that share no
        // track with the route so far
        let mut per_to: Option<(Node, usize)> = None;
        for ci in self.chains_of(last) {
            let to = self.rc[ci].to;
            if self.stop_hex[to.hex] || self.stops.contains(&to) {
                continue;
            }
            if self.rc[ci].keys.iter().any(|&k| self.used_get(k)) {
                continue;
            }
            match &mut per_to {
                Some((n, c)) if *n == to => {
                    if *c >= CHAIN_VARIANTS {
                        self.truncated = true;
                        continue;
                    }
                    *c += 1;
                }
                _ => per_to = Some((to, 1)),
            }
            let keys = self.rc[ci].keys.clone();
            let hexes = self.rc[ci].hexes.clone();
            for &k in &keys {
                self.used_set(k, true);
            }
            let mut added_bonus = 0;
            for &h in &hexes {
                let c = &mut self.hex_count[h as usize];
                *c += 1;
                if *c == 1 && self.bonus_hexes[h as usize] {
                    added_bonus += self.ctx.g.g1817_hex_bonus(h as usize);
                }
            }
            let (rv, br, tk) = self.stop_value(to);
            self.base += rv;
            self.bridged += br;
            self.tokened += tk;
            self.hex_bonus += added_bonus;
            self.stop_hex[to.hex] = true;
            self.stops.push(to);
            self.chain_stack.push(ci);
            self.dfs();
            self.chain_stack.pop();
            self.stops.pop();
            self.stop_hex[to.hex] = false;
            self.base -= rv;
            self.bridged -= br;
            self.tokened -= tk;
            self.hex_bonus -= added_bonus;
            for &h in &hexes {
                self.hex_count[h as usize] -= 1;
            }
            for &k in &keys {
                self.used_set(k, false);
            }
            if self.exhausted {
                return;
            }
        }
    }
}

impl BaseGame {
    /// The mine and ranch bonus of a hex a route's track touches.
    pub(crate) fn g1817_hex_bonus(&self, hi: usize) -> i32 {
        let id = &self.hexes[hi].id;
        10 * (i32::from(self.g1817_assigned(id, "mine")) + i32::from(self.g1817_assigned(id, "ranch")))
    }

    /// The best run for `corp`'s unoperated trains.
    pub(crate) fn g1817_auto_routes(&self, corp: &str) -> AutoRun {
        let none = AutoRun { routes: Vec::new(), revenue: 0, exact: true };
        let trains: Vec<crate::entities::Train> = self.g1817_route_trains(corp);
        if trains.is_empty() {
            return none;
        }
        let graph = self.g1817_graph(corp);
        let max_stops = trains.iter().map(|t| t.distance as usize).max().unwrap_or(0);
        let mut dists: Vec<u32> = trains.iter().map(|t| t.distance).collect();
        dists.sort_unstable();
        dists.dedup();
        let n = self.hexes.len();
        let bonus_hexes: Vec<bool> = (0..n).map(|h| self.g1817_hex_bonus(h) > 0).collect();
        let ctx = Ctx { g: self, corp, nbs: self.g1817_neighbors() };
        let mut w = RouterWalk {
            ctx,
            out_chains: HashMap::new(),
            all: Vec::new(),
            rc: Vec::new(),
            key_ids: HashMap::new(),
            max_stops,
            tops: Vec::new(),
            top_base: 0,
            global_base: 0,
            dists: dists.clone(),
            modern: self.g1817_rule("modern_trains"),
            steps: 0,
            limit: 0,
            exhausted: false,
            truncated: false,
            held: Vec::new(),
            slab: Vec::new(),
            used: Vec::new(),
            stop_hex: vec![false; n],
            hex_count: vec![0; n],
            bonus_hexes,
            stops: Vec::new(),
            chain_stack: Vec::new(),
            base: 0,
            bridged: 0,
            tokened: 0,
            hex_bonus: 0,
            max_stop: 0,
            bonus_cap: 0,
        };
        let mut starts: Vec<Node> = graph.connected_nodes.iter().copied().collect();
        starts.sort();
        w.max_stop = starts.iter().map(|&s| { let (r, b, _) = w.stop_value(s); r + 10 * b }).max().unwrap_or(0);
        w.bonus_cap = (0..n).map(|h| self.g1817_hex_bonus(h)).sum();
        let nd = dists.len();
        w.tops = (0..(starts.len() + 1) * nd)
            .map(|i| TopK {
                k: if i < starts.len() * nd { TOP_K_START } else { TOP_K },
                heap: std::collections::BinaryHeap::new(),
                seen: HashMap::new(),
            })
            .collect();
        w.global_base = starts.len() * nd;
        let mut exhausted = false;
        let mut spent = 0u64;
        for (si, &s) in starts.iter().enumerate() {
            // each start gets a fair share of what the earlier ones left
            let share = STEP_BUDGET.saturating_sub(spent) / (starts.len() - si).max(1) as u64;
            w.steps = 0;
            w.limit = share;
            w.exhausted = false;
            w.top_base = si * nd;
            let (rv, br, tk) = w.stop_value(s);
            w.base = rv;
            w.bridged = br;
            w.tokened = tk;
            w.hex_bonus = 0;
            w.stop_hex[s.hex] = true;
            w.stops = vec![s];
            w.chain_stack.clear();
            w.dfs();
            w.stop_hex[s.hex] = false;
            spent += w.steps;
            exhausted |= w.exhausted;
        }
        // the candidates per distance, best first, with their track bitsets
        let words = w.key_ids.len() / 64 + 1;
        struct Cand {
            rev: i32,
            route: usize,
        }
        let mut bits: HashMap<usize, Vec<u64>> = HashMap::new();
        let mut per: Vec<Vec<Cand>> = Vec::new();
        for di in 0..nd {
            let mut v: Vec<Cand> = Vec::new();
            let mut seen_route = HashSet::new();
            for si in 0..=starts.len() {
                let t = &mut w.tops[si * nd + di];
                for r in std::mem::take(&mut t.heap) {
                    if seen_route.insert((r.0).1) {
                        v.push(Cand { rev: (r.0).0, route: (r.0).1 });
                    }
                }
            }
            v.sort_by(|a, b| b.rev.cmp(&a.rev).then(a.route.cmp(&b.route)));
            for c in &v {
                bits.entry(c.route).or_insert_with(|| {
                    let mut b = vec![0u64; words];
                    for &ch in &w.slab[c.route].chains {
                        for &k in &w.rc[ch].keys {
                            b[(k / 64) as usize] |= 1 << (k % 64);
                        }
                    }
                    b
                });
            }
            per.push(v);
        }
        // combine: one route (or none) per train, no track shared
        let mut order: Vec<usize> = (0..trains.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(trains[i].distance));
        let lists: Vec<&Vec<Cand>> = order
            .iter()
            .map(|&i| &per[dists.iter().position(|&d| d == trains[i].distance).unwrap()])
            .collect();
        let bests: Vec<i32> = lists.iter().map(|l| l.first().map_or(0, |c| c.rev)).collect();
        let mut suffix = vec![0i32; lists.len() + 1];
        for i in (0..lists.len()).rev() {
            suffix[i] = suffix[i + 1] + bests[i];
        }
        struct Search<'b> {
            lists: &'b [&'b Vec<Cand>],
            bits: &'b HashMap<usize, Vec<u64>>,
            suffix: &'b [i32],
            used: Vec<u64>,
            pick: Vec<Option<usize>>,
            best_total: i32,
            best_pick: Vec<Option<usize>>,
            budget: u64,
        }
        impl Search<'_> {
            fn go(&mut self, t: usize, total: i32) {
                if self.budget == 0 {
                    return;
                }
                self.budget -= 1;
                if t == self.lists.len() {
                    if total > self.best_total {
                        self.best_total = total;
                        self.best_pick = self.pick.clone();
                    }
                    return;
                }
                if total + self.suffix[t] <= self.best_total {
                    return;
                }
                for k in 0..self.lists[t].len() {
                    let c = &self.lists[t][k];
                    if total + c.rev + self.suffix[t + 1] <= self.best_total {
                        break;
                    }
                    let b = &self.bits[&c.route];
                    if b.iter().zip(&self.used).any(|(x, y)| x & y != 0) {
                        continue;
                    }
                    let rev = c.rev;
                    let b = b.clone();
                    for (u, x) in self.used.iter_mut().zip(&b) {
                        *u |= x;
                    }
                    self.pick[t] = Some(k);
                    self.go(t + 1, total + rev);
                    self.pick[t] = None;
                    for (u, x) in self.used.iter_mut().zip(&b) {
                        *u &= !x;
                    }
                    if self.budget == 0 {
                        return;
                    }
                }
                // this train runs nothing
                self.go(t + 1, total);
            }
        }
        let mut sr = Search {
            lists: &lists,
            bits: &bits,
            suffix: &suffix,
            used: vec![0u64; words],
            pick: vec![None; lists.len()],
            best_total: -1,
            best_pick: vec![None; lists.len()],
            budget: COMBO_BUDGET,
        };
        sr.go(0, 0);
        let exact = !exhausted && !w.truncated && sr.budget > 0;
        let mut routes = Vec::new();
        let mut total = 0;
        for (slot, p) in sr.best_pick.iter().enumerate() {
            let Some(k) = p else { continue };
            let c = &lists[slot][*k];
            let r = &w.slab[c.route];
            let train = &trains[order[slot]];
            total += c.rev;
            routes.push(self.g1817_route_data(&w.ctx, &w.all, r, &train.id, c.rev));
        }
        AutoRun { routes, revenue: total, exact }
    }

    /// A walked route as the 18xx.games route dict (`connections`: each
    /// chain's hexes; `hexes`: the stops' hexes; `nodes`: the stops'
    /// signatures).
    fn g1817_route_data(&self, ctx: &Ctx, all: &[Chain], r: &Walked, train: &str, revenue: i32) -> RouteData {
        let connections: Vec<Vec<String>> = r
            .chains
            .iter()
            .map(|&ci| all[ci].hex_ids.iter().map(|&h| ctx.g.hexes[h].id.clone()).collect())
            .collect();
        RouteData {
            train_name: train.to_string(),
            hexes: r.stops.iter().map(|n| self.hexes[n.hex].id.clone()).collect(),
            revenue: Some(revenue),
            connections,
            nodes: r.stops.iter().map(|&n| self.g1817_node_signature(n)).collect(),
        }
    }

    /// Ruby `Node#signature` ("<hex>-<index in tile.nodes>").
    pub(crate) fn g1817_node_signature(&self, n: Node) -> String {
        let t = &self.hexes[n.hex].tile;
        let idx = match n.kind {
            NodeKind::City => n.index,
            NodeKind::Town => t.cities.len() + n.index,
            NodeKind::Offboard => t.cities.len() + t.towns.len() + n.index,
        };
        format!("{}-{}", self.hexes[n.hex].id, idx)
    }
}
