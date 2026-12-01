//! 1871 routes (mechanisms B): pricing a recorded route (Ruby `Route#revenue`
//! with G1871's distances) and the auto-router (the revenue-maximising legal
//! run of a corporation's unoperated trains) — docs/RUST_PORT_1817_1871_1846.md
//! §13. Adapted from `g1846/route.rs` (copied, not shared), with 1871's own
//! distance rules:
//!
//! * an **H train** (2H .. 6H) runs at most its number of HEX EDGES: its
//!   route's distance is `hex_route_distance`, each node-to-node chain's
//!   `hex_edge_cost` (one for every two consecutive paths on different
//!   hexes), summed; any number of stops, every one paid
//!   (G1871#check_distance / #route_distance);
//! * a **+ train** (2+, 3+, 4+) visits at most its number of cities and
//!   offboards and any number of towns, and pays every stop (`distance`:
//!   `[{nodes: [city, offboard], pay: n, visit: n}, {nodes: [town], pay: 99,
//!   visit: 99}]`, Game::Base#check_distance / #compute_stops);
//! * the **7** and the **D** (999) visit at most that many stops of any
//!   kind, every one paid;
//! * at least two stops, one a city the corporation tokened; no node twice;
//!   never THROUGH an offboard or a city whose every slot holds another
//!   corporation's token (the neutral token in G11 blocks nobody); the run's
//!   routes share no track (`check_overlap`);
//! * a stop pays its revenue in the current phase (the offboards' and G11's
//!   phased revenues; no bonus in 1871).
//!
//! A recorded route that carries its revenue is not priced (Ruby keeps the
//! stored `revenue`); one without is rebuilt from its `connections` the way
//! `Route#connection_data` does and priced with Ruby's checks. (Under MRI,
//! Ruby's own `hex_route_distance` calls `hex_edge_cost(conn, train)` with
//! two arguments against its one-argument definition and raises; the site's
//! Opal ignores the extra argument. scripts/ruby_shims.rb's 1871 entry gives
//! MRI Opal's behaviour, for the checks that strip a route's revenue.)
//!
//! The router is 1846's (a depth-first walk over node-to-node chains, best
//! lists per train kind, a branch and bound over one route per train with no
//! track shared), with the walk bounded per kind by its own measure (hex
//! edges, cities and offboards, stops).

use std::collections::{HashMap, HashSet};

use crate::actions::{GameError, RouteData};
use crate::game::BaseGame;
use crate::tiles::PathEndpoint;
use crate::title::g1871_data as data;

use super::graph::{Node, NodeKind};

/// Walk-step budget of one router call, over both passes.
const STEP_BUDGET: u64 = 6_000_000;
const FIRST_PASS_BUDGET: u64 = 2_000_000;
const TOP_K: usize = 20_000;
const TOP_K_START: usize = 2_000;
const COMBO_BUDGET: u64 = 400_000_000;
const CHAIN_VARIANTS: usize = 6;
const CHAIN_CACHE: usize = 16;
const ROUTE_VARIANTS: usize = 64;

type PathRef = (usize, usize);

/// A train's distance rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Kind {
    /// An H train: at most n hex edges.
    Hex(u32),
    /// A + train: at most n cities and offboards, any towns.
    Plus(u32),
    /// A plain train: at most n stops.
    Stops(u32),
}

/// The distance rule of a train (by its name).
pub(crate) fn train_kind(name: &str, distance: u32) -> Kind {
    if name.contains('H') {
        return Kind::Hex(distance);
    }
    if name.contains('+') {
        let n = data::TRAIN_DISTANCES
            .iter()
            .find(|(t, _)| *t == name)
            .and_then(|(_, rows)| rows.iter().find(|(nodes, _, _)| nodes.contains(&"city")).map(|r| r.2))
            .unwrap_or(distance);
        return Kind::Plus(n);
    }
    Kind::Stops(distance)
}

impl Kind {
    /// Whether a route of these measures fits.
    fn fits(self, hexdist: u32, cityoff: u32, stops: u32) -> bool {
        match self {
            Kind::Hex(n) => hexdist <= n,
            Kind::Plus(n) => cityoff <= n,
            Kind::Stops(n) => stops <= n,
        }
    }
}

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
    /// `hex_edge_cost`: consecutive paths on different hexes.
    hexdist: u32,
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
                !(c.tokened_by(self.corp)
                    || c.tokens.iter().any(|t| t.is_none())
                    || c.tokens.iter().flatten().any(|t| t.token_type == "neutral"))
            }
        }
    }

    /// Ruby `get_node_chains(start, *)`: every chain `Path#walk` finds from
    /// the start node's paths, in walk order.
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
        let hexdist = paths.windows(2).filter(|w| w[0].0 != w[1].0).count() as u32;
        Chain { from, to, paths: paths.to_vec(), hex_ids, keys, hexdist }
    }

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

/// A stop's revenue in the current phase (Ruby `route_revenue`: the latest
/// phase colour the center defines, for the preprinted multi-revenue ones).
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
        if let Some((dsl, _)) = crate::title::g1871::hex_dsl(&hex.id) {
            for color in g.phase.tiles.iter().rev() {
                if let Some(v) = crate::g1846::dsl_revenue(dsl, kind, n.index, color) {
                    return v;
                }
            }
        }
    }
    flat
}

/// The per-stop facts a run reads, fixed for one corporation while it runs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StopFacts {
    pub rev: i32,
    pub tokened: bool,
    /// A city or offboard (what a + train counts).
    pub big: bool,
}

/// The revenue of a route visiting `facts` (every stop pays) for a train of
/// `kind`; None when it can't run it (fewer than two stops, no token, too
/// far).
pub(crate) fn route_revenue(facts: &[&StopFacts], kind: Kind, hexdist: u32) -> Option<i32> {
    if facts.len() < 2 || !facts.iter().any(|f| f.tokened) {
        return None;
    }
    let big = facts.iter().filter(|f| f.big).count() as u32;
    if !kind.fits(hexdist, big, facts.len() as u32) {
        return None;
    }
    Some(facts.iter().map(|f| f.rev).sum())
}

impl BaseGame {
    pub(crate) fn g1871_stop_facts(&self, corp: &str, n: Node) -> StopFacts {
        let tokened = n.kind == NodeKind::City && self.hexes[n.hex].tile.cities[n.index].tokened_by(corp);
        StopFacts { rev: stop_revenue(self, n), tokened, big: n.kind != NodeKind::Town }
    }

    /// A train's distance rule.
    pub(crate) fn g1871_train_kind(&self, t: &crate::entities::Train) -> Kind {
        train_kind(&super::trains::train_sym(&t.id), t.distance)
    }
}

/// The connection data of one recorded route: its stops in order and its
/// chains (None when the connections match no chains, as Ruby's empty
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
                if w > 0 {
                    // the previous segment's right node must be the shared one's
                    // left (Ruby reads the next segment from `previous[:right]`)
                    let prev_right = *stops.last().unwrap();
                    if !an.contains(&prev_right) {
                        continue;
                    }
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

/// The revenues of a `run_routes` whose routes carry none (Ruby prices them
/// with Route#revenue's checks).
pub(crate) fn price_recorded(g: &BaseGame, corp: &str, routes: &[RouteData]) -> Result<Vec<i32>, GameError> {
    let ctx = Ctx { g, corp, nbs: g.g1871_neighbors() };
    let ci = g.g1871_ci(corp);
    let mut used: HashSet<u64> = HashSet::new();
    let mut out = Vec::new();
    for r in routes {
        let t = g.corporations[ci]
            .trains
            .iter()
            .find(|t| t.id == r.train_name)
            .ok_or_else(|| GameError::new(format!("unknown train {}", r.train_name)))?;
        let Some((stops, chains)) = connection_data(&ctx, &r.connections, &used) else {
            return Err(GameError::new(format!("route of {} matches no track", r.train_name)));
        };
        let mut uniq: Vec<Node> = Vec::new();
        for s in &stops {
            if uniq.contains(s) {
                return Err(GameError::new(format!("Cannot use {} twice", g.hexes[s.hex].id)));
            }
            uniq.push(*s);
        }
        if uniq.len() > 2 && uniq[1..uniq.len() - 1].iter().any(|&n| ctx.blocks(n)) {
            return Err(GameError::new("Route is not connected"));
        }
        for c in &chains {
            used.extend(c.keys.iter().copied());
        }
        let facts: Vec<StopFacts> = uniq.iter().map(|&n| g.g1871_stop_facts(corp, n)).collect();
        let refs: Vec<&StopFacts> = facts.iter().collect();
        if refs.len() < 2 {
            return Err(GameError::new("Route must have at least 2 stops"));
        }
        if !refs.iter().any(|f| f.tokened) {
            return Err(GameError::new("Route must contain token"));
        }
        let hexdist: u32 = chains.iter().map(|c| c.hexdist).sum();
        let kind = g.g1871_train_kind(t);
        let rev = match r.revenue {
            Some(v) => v,
            None => route_revenue(&refs, kind, hexdist).ok_or_else(|| match kind {
                Kind::Hex(_) => GameError::new(format!("{hexdist} is too much for {} train", t.name)),
                _ => GameError::new("Route has too many stops"),
            })?,
        };
        out.push(rev);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The auto-router
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(b as u64);
        }
    }
    fn write_u8(&mut self, x: u8) {
        self.add(x as u64);
    }
    fn write_u32(&mut self, x: u32) {
        self.add(x as u64);
    }
    fn write_i32(&mut self, x: i32) {
        self.add(x as u64);
    }
    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
}

type FxMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

fn chain_hash(chains: &[usize]) -> u64 {
    let mut h = Fx(0);
    for &c in chains {
        h.add(c as u64);
    }
    h.0
}

/// The router's answer.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) struct AutoRun {
    pub routes: Vec<RouteData>,
    pub revenue: i32,
    /// Provably the best run (no budget ran out, no cap dropped a candidate).
    pub exact: bool,
}

struct RChain {
    to: Node,
    rev: i32,
    tokened: bool,
    big: bool,
    hexdist: u32,
    keys: (u32, u32),
    group_end: usize,
}

struct Skel {
    rev: i32,
    reals: Vec<usize>,
    in_start: bool,
    in_global: bool,
}

struct TopK {
    k: usize,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(i32, usize)>>,
}

impl TopK {
    fn wants(&self, rev: i32) -> bool {
        self.heap.len() < self.k || self.heap.peek().map_or(true, |m| rev > (m.0).0)
    }
    fn push(&mut self, rev: i32, id: usize) -> Option<usize> {
        self.heap.push(std::cmp::Reverse((rev, id)));
        if self.heap.len() > self.k {
            return self.heap.pop().map(|m| (m.0).1);
        }
        None
    }
    fn full_at_or_above(&self, bound: i32) -> bool {
        self.heap.len() >= self.k && self.heap.peek().map_or(false, |m| bound <= (m.0).0)
    }
}

struct RouterWalk<'a> {
    ctx: Ctx<'a>,
    out_chains: FxMap<Node, (usize, usize)>,
    all: Vec<Chain>,
    rc: Vec<RChain>,
    flat_keys: Vec<u32>,
    key_ids: FxMap<u64, u32>,
    kinds: Vec<Kind>,
    facts: FxMap<Node, StopFacts>,
    steps: u64,
    limit: u64,
    exhausted: bool,
    cv: usize,
    truncated: bool,
    cache_truncated: bool,
    slab: Vec<(u32, u32)>,
    slab_chains: Vec<u32>,
    slab_hash: Vec<u64>,
    skels: Vec<Vec<Skel>>,
    skel_of: Vec<FxMap<(u64, i32), usize>>,
    tops: Vec<TopK>,
    top_base: usize,
    global_base: usize,
    used: Vec<u64>,
    on_route: FxMap<Node, bool>,
    stops: Vec<Node>,
    chain_stack: Vec<usize>,
    base: i32,
    tokened: u32,
    big: u32,
    hexdist: u32,
    max_stop: i32,
}

impl<'a> RouterWalk<'a> {
    fn key_id(&mut self, k: u64) -> u32 {
        let n = self.key_ids.len() as u32;
        *self.key_ids.entry(k).or_insert(n)
    }

    fn facts_of(&mut self, n: Node) -> StopFacts {
        if let Some(f) = self.facts.get(&n) {
            return *f;
        }
        let f = self.ctx.g.g1871_stop_facts(self.ctx.corp, n);
        self.facts.insert(n, f);
        f
    }

    fn chains_of(&mut self, n: Node) -> (usize, usize) {
        if let Some(&r) = self.out_chains.get(&n) {
            return r;
        }
        let mut cs = self.ctx.chains_from(n);
        cs.sort_by_key(|c| (c.to, c.hexdist, c.keys.len(), c.paths.len()));
        let mut kept: Vec<Chain> = Vec::new();
        for c in cs {
            if kept.iter().any(|k| k.to == c.to && k.keys == c.keys) {
                continue;
            }
            if kept.iter().filter(|k| k.to == c.to).count() < CHAIN_CACHE {
                kept.push(c);
            } else {
                self.cache_truncated = true;
            }
        }
        let first = self.rc.len();
        for c in kept {
            let k0 = self.flat_keys.len() as u32;
            for &k in &c.keys {
                let id = self.key_id(k);
                self.flat_keys.push(id);
            }
            let k1 = self.flat_keys.len() as u32;
            let f = self.facts_of(c.to);
            self.rc.push(RChain { to: c.to, rev: f.rev, tokened: f.tokened, big: f.big, hexdist: c.hexdist, keys: (k0, k1), group_end: 0 });
            self.all.push(c);
        }
        let end = self.rc.len();
        for i in (first..end).rev() {
            self.rc[i].group_end = if i + 1 < end && self.rc[i + 1].to == self.rc[i].to { self.rc[i + 1].group_end } else { i + 1 };
        }
        let need = self.key_ids.len() / 64 + 1;
        if self.used.len() < need {
            self.used.resize(need, 0);
        }
        let r = (first, end);
        self.out_chains.insert(n, r);
        r
    }

    #[inline]
    fn used_get(&self, k: u32) -> bool {
        self.used[(k / 64) as usize] >> (k % 64) & 1 == 1
    }
    #[inline]
    fn used_set(&mut self, k: u32, v: bool) {
        let w = (k / 64) as usize;
        if v {
            self.used[w] |= 1 << (k % 64);
        } else {
            self.used[w] &= !(1 << (k % 64));
        }
    }

    fn stop_seq_key(&self) -> u64 {
        let mut h = Fx(0);
        for n in &self.stops {
            h.add(((n.hex as u64) << 4) | ((n.kind as u64) << 2) | n.index as u64);
        }
        h.0
    }

    fn release(&mut self, di: usize, s: usize) {
        let sk = &mut self.skels[di][s];
        if !sk.in_start && !sk.in_global {
            sk.reals = Vec::new();
            self.truncated = true;
        }
    }

    fn record(&mut self) {
        if self.tokened == 0 {
            return;
        }
        let first = self.stops[0];
        let last = *self.stops.last().unwrap();
        if !(first < last) {
            return;
        }
        let n = self.stops.len() as u32;
        let seq = self.stop_seq_key();
        let rev = self.base;
        if rev <= 0 {
            return;
        }
        let mut slab_id: Option<usize> = None;
        let mut hash: Option<u64> = None;
        for di in 0..self.kinds.len() {
            if !self.kinds[di].fits(self.hexdist, self.big, n) {
                continue;
            }
            let (st, gl) = (self.top_base + di, self.global_base + di);
            let held = self.skel_of[di].get(&(seq, rev)).copied().filter(|&s| {
                let sk = &self.skels[di][s];
                sk.in_start || sk.in_global
            });
            let s = match held {
                Some(s) => {
                    let h = *hash.get_or_insert_with(|| chain_hash(&self.chain_stack));
                    let known = self.skels[di][s].reals.iter().any(|&r| {
                        let (a, b) = self.slab[r];
                        self.slab_hash[r] == h
                            && self.slab_chains[a as usize..b as usize].iter().map(|&c| c as usize).eq(self.chain_stack.iter().copied())
                    });
                    if known {
                        continue;
                    }
                    if self.skels[di][s].reals.len() >= ROUTE_VARIANTS {
                        self.truncated = true;
                        continue;
                    }
                    s
                }
                None => {
                    if !self.tops[st].wants(rev) && !self.tops[gl].wants(rev) {
                        self.truncated = true;
                        continue;
                    }
                    let s = self.skels[di].len();
                    self.skels[di].push(Skel { rev, reals: Vec::new(), in_start: false, in_global: false });
                    self.skel_of[di].insert((seq, rev), s);
                    s
                }
            };
            let id = *slab_id.get_or_insert_with(|| {
                let a = self.slab_chains.len() as u32;
                self.slab_chains.extend(self.chain_stack.iter().map(|&c| c as u32));
                self.slab.push((a, self.slab_chains.len() as u32));
                self.slab_hash.push(hash.unwrap_or_else(|| chain_hash(&self.chain_stack)));
                self.slab.len() - 1
            });
            self.skels[di][s].reals.push(id);
            if !self.skels[di][s].in_start && self.tops[st].wants(rev) {
                self.skels[di][s].in_start = true;
                if let Some(gone) = self.tops[st].push(rev, s) {
                    self.skels[di][gone].in_start = false;
                    self.release(di, gone);
                }
            }
            if !self.skels[di][s].in_global && self.tops[gl].wants(rev) {
                self.skels[di][s].in_global = true;
                if let Some(gone) = self.tops[gl].push(rev, s) {
                    self.skels[di][gone].in_global = false;
                    self.release(di, gone);
                }
            }
        }
    }

    /// An upper bound on what extending the route can add for a kind (None:
    /// no bound, e.g. a + train's towns).
    fn extension_bound(&self, k: Kind) -> Option<i32> {
        let n = self.stops.len() as u32;
        match k {
            Kind::Hex(d) => Some((d.saturating_sub(self.hexdist)) as i32 * self.max_stop),
            Kind::Stops(d) => Some((d.saturating_sub(n)) as i32 * self.max_stop),
            Kind::Plus(_) => None,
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
        let n = self.stops.len() as u32;
        // can any kind take one more stop?
        let open: Vec<Kind> = self
            .kinds
            .iter()
            .copied()
            .filter(|k| match *k {
                Kind::Hex(d) => self.hexdist < d,
                Kind::Plus(_) => true,
                Kind::Stops(d) => n < d,
            })
            .collect();
        if open.is_empty() {
            return;
        }
        let hopeless = (0..self.kinds.len()).all(|di| {
            let k = self.kinds[di];
            if !open.contains(&k) {
                return true;
            }
            let Some(b) = self.extension_bound(k) else { return false };
            let bound = self.base + b;
            self.tops[self.top_base + di].full_at_or_above(bound) && self.tops[self.global_base + di].full_at_or_above(bound)
        });
        if hopeless {
            self.truncated = true;
            return;
        }
        let last = *self.stops.last().unwrap();
        if self.stops.len() >= 2 && self.ctx.blocks(last) {
            return;
        }
        let mut per_to: Option<(Node, usize)> = None;
        let (c0, c1) = self.chains_of(last);
        let mut ci = c0;
        while ci < c1 {
            let to = self.rc[ci].to;
            if self.on_route.get(&to).copied().unwrap_or(false) {
                ci = self.rc[ci].group_end;
                continue;
            }
            let this = ci;
            ci += 1;
            let ci = this;
            let (nh, nb, nn) = (self.hexdist + self.rc[ci].hexdist, self.big + self.rc[ci].big as u32, n + 1);
            if !open.iter().any(|k| k.fits(nh, nb, nn)) {
                continue;
            }
            let (k0, k1) = self.rc[ci].keys;
            if (k0..k1).any(|i| self.used_get(self.flat_keys[i as usize])) {
                continue;
            }
            match &mut per_to {
                Some((x, c)) if *x == to => {
                    if *c >= self.cv {
                        self.truncated = true;
                        continue;
                    }
                    *c += 1;
                }
                _ => per_to = Some((to, 1)),
            }
            for i in k0..k1 {
                let k = self.flat_keys[i as usize];
                self.used_set(k, true);
            }
            let (rv, tk, bg, hd) = (self.rc[ci].rev, self.rc[ci].tokened, self.rc[ci].big, self.rc[ci].hexdist);
            self.base += rv;
            self.tokened += tk as u32;
            self.big += bg as u32;
            self.hexdist += hd;
            self.on_route.insert(to, true);
            self.stops.push(to);
            self.chain_stack.push(ci);
            self.dfs();
            self.chain_stack.pop();
            self.stops.pop();
            self.on_route.insert(to, false);
            self.base -= rv;
            self.tokened -= tk as u32;
            self.big -= bg as u32;
            self.hexdist -= hd;
            for i in k0..k1 {
                let k = self.flat_keys[i as usize];
                self.used_set(k, false);
            }
            if self.exhausted {
                return;
            }
        }
    }
}

/// One kind's candidates for the combination (as 1846's).
struct Cands {
    srev: Vec<i32>,
    first: Vec<usize>,
    inter: Vec<u64>,
    union: Vec<u64>,
    route: Vec<usize>,
    bits: Vec<u64>,
}

#[inline]
fn meets(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).any(|(x, y)| x & y != 0)
}

struct Search<'b> {
    lists: Vec<&'b Cands>,
    same: Vec<bool>,
    words: usize,
    suffix: Vec<i32>,
    used: Vec<u64>,
    pick: Vec<Option<(usize, usize)>>,
    best_total: i32,
    best_pick: Vec<Option<(usize, usize)>>,
    budget: u64,
}

impl Search<'_> {
    fn start(&self, t: usize) -> Option<(usize, usize)> {
        if !self.same[t] {
            return Some((0, 0));
        }
        self.pick[t - 1].map(|(s, r)| (s, r + 1))
    }

    fn leaf(&mut self, total: i32) {
        if total > self.best_total {
            self.best_total = total;
            self.best_pick = self.pick.clone();
        }
    }

    fn go(&mut self, t: usize, total: i32) {
        let n = self.lists.len();
        if t == n {
            self.leaf(total);
            return;
        }
        if total + self.suffix[t] <= self.best_total {
            return;
        }
        let Some(from) = self.start(t) else {
            self.go(t + 1, total);
            return;
        };
        let l: &Cands = self.lists[t];
        let w = self.words;
        for s in from.0..l.srev.len() {
            let rev = l.srev[s];
            if total + rev + self.suffix[t + 1] <= self.best_total || self.budget == 0 {
                break;
            }
            self.budget -= 1;
            if meets(&l.inter[s * w..(s + 1) * w], &self.used) {
                continue;
            }
            let a = if s == from.0 { l.first[s].max(from.1) } else { l.first[s] };
            let b = l.first[s + 1];
            for r in a..b {
                if self.budget == 0 {
                    return;
                }
                self.budget -= 1;
                let rb = &l.bits[r * w..(r + 1) * w];
                if meets(rb, &self.used) {
                    continue;
                }
                for (u, x) in self.used.iter_mut().zip(rb) {
                    *u |= x;
                }
                self.pick[t] = Some((s, r));
                self.go(t + 1, total + rev);
                self.pick[t] = None;
                for (u, x) in self.used.iter_mut().zip(rb) {
                    *u &= !x;
                }
                if t + 1 == n {
                    // the last train: its first fitting realization is its best
                    break;
                }
            }
            if t + 1 == n && self.best_total >= total + rev {
                break;
            }
        }
        self.go(t + 1, total);
    }
}

fn build_cands(w: &RouterWalk, di: usize, words: usize) -> Cands {
    let mut order: Vec<usize> = (0..w.skels[di].len()).filter(|&s| w.skels[di][s].in_start || w.skels[di][s].in_global).collect();
    order.sort_by(|&a, &b| w.skels[di][b].rev.cmp(&w.skels[di][a].rev).then(w.skels[di][a].reals[0].cmp(&w.skels[di][b].reals[0])));
    let nr: usize = order.iter().map(|&s| w.skels[di][s].reals.len()).sum();
    let mut c = Cands {
        srev: Vec::with_capacity(order.len()),
        first: Vec::with_capacity(order.len() + 1),
        inter: vec![0u64; order.len() * words],
        union: vec![0u64; order.len() * words],
        route: Vec::with_capacity(nr),
        bits: vec![0u64; nr * words],
    };
    for (si, &s) in order.iter().enumerate() {
        let sk = &w.skels[di][s];
        c.srev.push(sk.rev);
        c.first.push(c.route.len());
        for (j, &route) in sk.reals.iter().enumerate() {
            let r = c.route.len();
            c.route.push(route);
            let (c0, c1) = w.slab[route];
            for &ch in &w.slab_chains[c0 as usize..c1 as usize] {
                let (k0, k1) = w.rc[ch as usize].keys;
                for &k in &w.flat_keys[k0 as usize..k1 as usize] {
                    c.bits[r * words + (k / 64) as usize] |= 1 << (k % 64);
                }
            }
            for x in 0..words {
                let v = c.bits[r * words + x];
                c.union[si * words + x] |= v;
                c.inter[si * words + x] = if j == 0 { v } else { c.inter[si * words + x] & v };
            }
        }
    }
    c.first.push(c.route.len());
    c
}

impl BaseGame {
    /// The best run for `corp`'s unoperated trains.
    pub(crate) fn g1871_auto_routes(&self, corp: &str) -> AutoRun {
        let none = AutoRun { routes: Vec::new(), revenue: 0, exact: true };
        let trains: Vec<crate::entities::Train> = self.g1871_route_trains(corp);
        if trains.is_empty() {
            return none;
        }
        let graph = self.g1871_compute(corp).graph;
        let mut kinds: Vec<Kind> = trains.iter().map(|t| self.g1871_train_kind(t)).collect();
        kinds.sort_unstable();
        kinds.dedup();
        let nd = kinds.len();
        let ctx = Ctx { g: self, corp, nbs: self.g1871_neighbors() };
        let mut w = RouterWalk {
            ctx,
            out_chains: FxMap::default(),
            all: Vec::new(),
            rc: Vec::new(),
            flat_keys: Vec::new(),
            key_ids: FxMap::default(),
            kinds: kinds.clone(),
            facts: FxMap::default(),
            steps: 0,
            limit: 0,
            exhausted: false,
            cv: 1,
            truncated: false,
            cache_truncated: false,
            slab: Vec::new(),
            slab_chains: Vec::new(),
            slab_hash: Vec::new(),
            skels: (0..nd).map(|_| Vec::new()).collect(),
            skel_of: (0..nd).map(|_| FxMap::default()).collect(),
            tops: Vec::new(),
            top_base: 0,
            global_base: 0,
            used: Vec::new(),
            on_route: FxMap::default(),
            stops: Vec::new(),
            chain_stack: Vec::new(),
            base: 0,
            tokened: 0,
            big: 0,
            hexdist: 0,
            max_stop: 0,
        };
        let mut starts: Vec<Node> = graph.connected_nodes.iter().copied().collect();
        starts.sort();
        for &st in &starts {
            let f = w.facts_of(st);
            w.max_stop = w.max_stop.max(f.rev);
        }
        w.tops = (0..(starts.len() + 1) * nd)
            .map(|i| TopK { k: if i < starts.len() * nd { TOP_K_START } else { TOP_K }, heap: std::collections::BinaryHeap::new() })
            .collect();
        w.global_base = starts.len() * nd;
        let mut exhausted = false;
        let mut spent = 0u64;
        for pass in 0..2 {
            let (cv, budget) = if pass == 0 { (1, FIRST_PASS_BUDGET) } else { (CHAIN_VARIANTS, STEP_BUDGET.saturating_sub(spent)) };
            w.cv = cv;
            w.truncated = false;
            exhausted = false;
            let mut pass_spent = 0u64;
            for (si, &st) in starts.iter().enumerate() {
                let share = budget.saturating_sub(pass_spent) / (starts.len() - si).max(1) as u64;
                w.steps = 0;
                w.limit = share;
                w.exhausted = false;
                w.top_base = si * nd;
                let f = w.facts_of(st);
                w.base = f.rev;
                w.tokened = f.tokened as u32;
                w.big = f.big as u32;
                w.hexdist = 0;
                w.on_route.insert(st, true);
                w.stops = vec![st];
                w.chain_stack.clear();
                w.dfs();
                w.on_route.insert(st, false);
                pass_spent += w.steps;
                exhausted |= w.exhausted;
            }
            spent += pass_spent;
        }
        let words = w.key_ids.len() / 64 + 1;
        let per: Vec<Cands> = (0..nd).map(|di| build_cands(&w, di, words)).collect();
        // one route (or none) per train, no track shared; the farthest-reaching
        // trains first
        let mut order: Vec<usize> = (0..trains.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.g1871_train_kind(&trains[i])));
        let slot_di: Vec<usize> =
            order.iter().map(|&i| kinds.iter().position(|&k| k == self.g1871_train_kind(&trains[i])).unwrap()).collect();
        let slots = slot_di.len();
        let lists: Vec<&Cands> = (0..slots).map(|t| &per[slot_di[t]]).collect();
        let same: Vec<bool> = (0..slots).map(|t| t > 0 && slot_di[t] == slot_di[t - 1]).collect();
        let bests: Vec<i32> = lists.iter().map(|l| l.srev.first().copied().unwrap_or(0)).collect();
        let mut suffix = vec![0i32; slots + 1];
        for i in (0..slots).rev() {
            suffix[i] = suffix[i + 1] + bests[i];
        }
        let mut sr = Search {
            lists,
            same,
            words,
            suffix,
            used: vec![0u64; words],
            pick: vec![None; slots],
            best_total: -1,
            best_pick: vec![None; slots],
            budget: COMBO_BUDGET,
        };
        sr.go(0, 0);
        let exact = !exhausted && !w.truncated && !w.cache_truncated && sr.budget > 0;
        let mut routes = Vec::new();
        let mut total = 0;
        for (slot, p) in sr.best_pick.iter().enumerate() {
            let Some((_, r)) = *p else { continue };
            let c = &per[slot_di[slot]];
            let route = c.route[r];
            let train = &trains[order[slot]];
            let (c0, c1) = w.slab[route];
            let chains: Vec<usize> = w.slab_chains[c0 as usize..c1 as usize].iter().map(|&c| c as usize).collect();
            let mut stops = vec![w.all[chains[0]].from];
            stops.extend(chains.iter().map(|&c| w.all[c].to));
            let rev: i32 = stops.iter().map(|&n| self.g1871_stop_facts(corp, n).rev).sum();
            total += rev;
            let connections: Vec<Vec<String>> =
                chains.iter().map(|&ci| w.all[ci].hex_ids.iter().map(|&h| self.hexes[h].id.clone()).collect()).collect();
            routes.push(RouteData {
                train_name: train.id.clone(),
                hexes: stops.iter().map(|n| self.hexes[n.hex].id.clone()).collect(),
                revenue: Some(rev),
                connections,
                nodes: stops.iter().map(|&n| self.g1871_node_signature(n)).collect(),
            });
        }
        AutoRun { routes, revenue: total, exact }
    }

    /// Ruby `Node#signature` ("<hex>-<index in tile.nodes>").
    pub(crate) fn g1871_node_signature(&self, n: Node) -> String {
        let t = &self.hexes[n.hex].tile;
        let idx = match n.kind {
            NodeKind::City => n.index,
            NodeKind::Town => t.cities.len() + n.index,
            NodeKind::Offboard => t.cities.len() + t.towns.len() + n.index,
        };
        format!("{}-{}", self.hexes[n.hex].id, idx)
    }
}

#[cfg(test)]
mod tests {
    use super::{route_revenue, train_kind, Kind, StopFacts};

    fn stop(rev: i32, tokened: bool, big: bool) -> StopFacts {
        StopFacts { rev, tokened, big }
    }

    /// H trains count hex edges, + trains cities and offboards (towns free),
    /// the 7 and the D stops; every stop pays; two stops and a token.
    #[test]
    fn the_distance_rules() {
        assert_eq!(train_kind("2H", 2), Kind::Hex(2));
        assert_eq!(train_kind("3+", 3), Kind::Plus(3));
        assert_eq!(train_kind("D", 999), Kind::Stops(999));
        let (c, t, o) = (stop(30, true, true), stop(10, false, false), stop(40, false, true));
        assert_eq!(route_revenue(&[&c, &t, &o], Kind::Hex(2), 2), Some(80));
        assert_eq!(route_revenue(&[&c, &t, &o], Kind::Hex(2), 3), None);
        assert_eq!(route_revenue(&[&c, &t, &t, &t, &o], Kind::Plus(2), 9), Some(100));
        assert_eq!(route_revenue(&[&c, &o, &o], Kind::Plus(2), 2), None);
        assert_eq!(route_revenue(&[&c, &t, &o], Kind::Stops(2), 1), None);
        assert_eq!(route_revenue(&[&t, &o], Kind::Stops(7), 1), None); // no token
        assert_eq!(route_revenue(&[&c], Kind::Stops(7), 0), None); // one stop
    }
}
