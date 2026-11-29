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

/// Walk-step budget of one router call (a safety net: a call that runs out
/// reports itself inexact).
const STEP_BUDGET: u64 = 8_000_000;
/// Routes kept per train distance for the combination search.
const TOP_K: usize = 20_000;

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

/// A walked route: its stops, chains, track keys and touched hexes.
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
    /// No step budget ran out.
    pub exact: bool,
}

struct RouterWalk<'a> {
    ctx: Ctx<'a>,
    /// Chains from each node (index into `all`).
    out_chains: HashMap<Node, Vec<usize>>,
    all: Vec<Chain>,
    max_stops: usize,
    steps: u64,
    exhausted: bool,
    found: Vec<Walked>,
}

impl<'a> RouterWalk<'a> {
    fn chains_of(&mut self, n: Node) -> Vec<usize> {
        if let Some(v) = self.out_chains.get(&n) {
            return v.clone();
        }
        let cs = self.ctx.chains_from(n);
        let mut ids = Vec::new();
        for c in cs {
            self.all.push(c);
            ids.push(self.all.len() - 1);
        }
        self.out_chains.insert(n, ids.clone());
        ids
    }

    fn dfs(&mut self, stack: &mut Walked, used: &mut HashSet<u64>, stop_hexes: &mut HashSet<usize>) {
        if self.steps >= STEP_BUDGET {
            self.exhausted = true;
            return;
        }
        self.steps += 1;
        let last = *stack.stops.last().unwrap();
        if stack.stops.len() >= 2 {
            let first = stack.stops[0];
            if first < last && stack.stops.iter().any(|&n| self.ctx.tokened(n)) {
                self.found.push(stack.clone());
            }
        }
        if stack.stops.len() >= self.max_stops {
            return;
        }
        // a blocking node only ends a route (but the route's first stop may
        // block: an offboard start)
        if stack.stops.len() >= 2 && self.ctx.blocks(last) {
            return;
        }
        for ci in self.chains_of(last) {
            let (to, keys) = {
                let c = &self.all[ci];
                (c.to, c.keys.clone())
            };
            if stack.stops.contains(&to) || stop_hexes.contains(&to.hex) {
                continue;
            }
            if keys.iter().any(|k| used.contains(k)) {
                continue;
            }
            for &k in &keys {
                used.insert(k);
            }
            stop_hexes.insert(to.hex);
            stack.stops.push(to);
            stack.chains.push(ci);
            self.dfs(stack, used, stop_hexes);
            stack.chains.pop();
            stack.stops.pop();
            stop_hexes.remove(&to.hex);
            for k in &keys {
                used.remove(k);
            }
        }
    }
}

impl BaseGame {
    /// The best run for `corp`'s unoperated trains.
    pub(crate) fn g1817_auto_routes(&self, corp: &str) -> AutoRun {
        let none = AutoRun { routes: Vec::new(), revenue: 0, exact: true };
        let trains: Vec<crate::entities::Train> = self.g1817_route_trains(corp);
        if trains.is_empty() {
            return none;
        }
        let graph = self.g1817_graph(corp);
        let max_stops = trains.iter().map(|t| t.distance as usize).max().unwrap_or(0);
        let ctx = Ctx { g: self, corp, nbs: self.g1817_neighbors() };
        let mut w = RouterWalk { ctx, out_chains: HashMap::new(), all: Vec::new(), max_stops, steps: 0, exhausted: false, found: Vec::new() };
        let mut starts: Vec<Node> = graph.connected_nodes.iter().copied().collect();
        starts.sort();
        for s in starts {
            let mut stack = Walked { stops: vec![s], chains: Vec::new() };
            let mut used = HashSet::new();
            let mut sh = HashSet::new();
            sh.insert(s.hex);
            w.dfs(&mut stack, &mut used, &mut sh);
        }
        // price every route per distinct distance
        let mut dists: Vec<u32> = trains.iter().map(|t| t.distance).collect();
        dists.sort_unstable();
        dists.dedup();
        struct Cand {
            rev: i32,
            route: usize,
        }
        let mut per: HashMap<u32, Vec<Cand>> = HashMap::new();
        let mut keysets: Vec<Vec<u64>> = Vec::with_capacity(w.found.len());
        for (ri, r) in w.found.iter().enumerate() {
            let mut keys: Vec<u64> = r.chains.iter().flat_map(|&c| w.all[c].keys.iter().copied()).collect();
            keys.sort_unstable();
            keysets.push(keys);
            let hexes: HashSet<usize> = r.chains.iter().flat_map(|&c| w.all[c].paths.iter().map(|p| p.0)).collect();
            for &d in &dists {
                if r.stops.len() > d as usize {
                    continue;
                }
                let rev = revenue_for(self, corp, d, &r.stops, &hexes);
                if rev > 0 {
                    per.entry(d).or_default().push(Cand { rev, route: ri });
                }
            }
        }
        for v in per.values_mut() {
            v.sort_by(|a, b| b.rev.cmp(&a.rev).then(a.route.cmp(&b.route)));
            v.truncate(TOP_K);
        }
        // combine: one route (or none) per train, no track shared
        let mut order: Vec<usize> = (0..trains.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(trains[i].distance));
        let empty: Vec<Cand> = Vec::new();
        let lists: Vec<&Vec<Cand>> = order.iter().map(|&i| per.get(&trains[i].distance).unwrap_or(&empty)).collect();
        let bests: Vec<i32> = lists.iter().map(|l| l.first().map_or(0, |c| c.rev)).collect();
        let mut suffix = vec![0i32; lists.len() + 1];
        for i in (0..lists.len()).rev() {
            suffix[i] = suffix[i + 1] + bests[i];
        }
        let mut best_total = -1;
        let mut best_pick: Vec<Option<usize>> = vec![None; lists.len()];
        let mut pick: Vec<Option<usize>> = vec![None; lists.len()];
        let mut used: HashSet<u64> = HashSet::new();
        let mut nodes_budget: u64 = 50_000_000;
        #[allow(clippy::too_many_arguments)]
        fn search(
            t: usize,
            total: i32,
            lists: &[&Vec<Cand>],
            keysets: &[Vec<u64>],
            suffix: &[i32],
            used: &mut HashSet<u64>,
            pick: &mut Vec<Option<usize>>,
            best_total: &mut i32,
            best_pick: &mut Vec<Option<usize>>,
            budget: &mut u64,
        ) {
            if *budget == 0 {
                return;
            }
            *budget -= 1;
            if t == lists.len() {
                if total > *best_total {
                    *best_total = total;
                    *best_pick = pick.clone();
                }
                return;
            }
            if total + suffix[t] <= *best_total {
                return;
            }
            for (k, c) in lists[t].iter().enumerate() {
                if total + c.rev + suffix[t + 1] <= *best_total {
                    break;
                }
                let ks = &keysets[c.route];
                if ks.iter().any(|x| used.contains(x)) {
                    continue;
                }
                for &x in ks {
                    used.insert(x);
                }
                pick[t] = Some(k);
                search(t + 1, total + c.rev, lists, keysets, suffix, used, pick, best_total, best_pick, budget);
                pick[t] = None;
                for x in ks {
                    used.remove(x);
                }
            }
            // this train runs nothing
            search(t + 1, total, lists, keysets, suffix, used, pick, best_total, best_pick, budget);
        }
        search(0, 0, &lists, &keysets, &suffix, &mut used, &mut pick, &mut best_total, &mut best_pick, &mut nodes_budget);
        let exact = !w.exhausted && nodes_budget > 0;
        let mut routes = Vec::new();
        let mut total = 0;
        for (slot, p) in best_pick.iter().enumerate() {
            let Some(k) = p else { continue };
            let c = &lists[slot][*k];
            let r = &w.found[c.route];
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
