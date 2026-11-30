//! Ruby's `Graph#compute` / `Node#walk` / `Path#walk` (lib/engine/graph.rb,
//! part/node.rb, part/path.rb) for 1846: `g1817/graph.rs` (itself 1867's,
//! the 1822 agent's port) copied rather than shared, with 1846's
//! additions — the corporations' token teleports (PRR's E11, B&O's H12:
//! a `token` ability with a `teleport_price` makes its hex's cities
//! connected nodes), Little Miami's graph (`no_blocking`, `home_as_token`
//! from H12) — and Ruby's caches (`can_token?`'s `@tokens`, `route_info`'s
//! `@routes`, the last full compute), kept until the next `Graph#clear`.
//!
//! Ruby's walk visits each path at most once per token walk (un-visiting
//! only behind converging exits), so a path reachable only by re-crossing
//! a hexside already walked is NOT connected — what `check_track_restrictions!`
//! and the lay frontier read.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::game::BaseGame;
use crate::graph::Tile;
use crate::tiles::PathEndpoint;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NodeKind {
    City,
    Town,
    Offboard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Node {
    pub hex: usize,
    pub kind: NodeKind,
    pub index: usize,
}

pub(crate) type PathRef = (usize, usize);

/// What Ruby's Graph#compute produces for one corporation.
#[derive(Clone, Debug, Default)]
pub struct CorpGraph {
    /// hex index → edges (connected_hexes: where track may be laid).
    pub connected_hexes: BTreeMap<usize, Vec<u8>>,
    /// connected_nodes (where tokens may be placed / routes run).
    pub connected_nodes: HashSet<Node>,
    /// connected_paths ((hex, path index) of every walked path).
    pub connected_paths: HashSet<PathRef>,
    /// `route_info(corporation)[:route_available]`.
    pub route_available: bool,
}

/// One of Ruby's per-corporation Graph answer caches (`can_token?`'s
/// `@tokens`, `route_info`'s `@routes`): kept until the next
/// `Graph#clear`. Interior mutability: it is filled while step actions are
/// asked (`&self`).
#[derive(Debug, Default)]
pub struct Memo46(std::sync::Mutex<Vec<(String, bool)>>);

impl Memo46 {
    pub fn get(&self, k: &str) -> Option<bool> {
        self.0.lock().ok().and_then(|v| v.iter().find(|(x, _)| x == k).map(|(_, b)| *b))
    }
    /// Store `b` (a kept answer is OR-ed with it: Ruby's compute sets the
    /// cached `routes` hash's flags in place, only ever to true).
    pub fn insert(&self, k: &str, b: bool) {
        if let Ok(mut v) = self.0.lock() {
            match v.iter_mut().find(|(x, _)| x == k) {
                Some((_, old)) => *old |= b,
                None => v.push((k.to_string(), b)),
            }
        }
    }
    /// `Graph#clear` (`keep_true`: `@routes.delete_if { !route_train_purchase }`).
    pub fn clear(&self, keep_true: bool) {
        if let Ok(mut v) = self.0.lock() {
            v.retain(|(_, b)| keep_true && *b);
        }
    }
    pub fn snapshot(&self) -> Vec<(String, bool)> {
        self.0.lock().map(|v| v.clone()).unwrap_or_default()
    }
    pub fn restore(&self, s: Vec<(String, bool)>) {
        if let Ok(mut v) = self.0.lock() {
            *v = s;
        }
    }
}

impl Clone for Memo46 {
    fn clone(&self) -> Self {
        Memo46(std::sync::Mutex::new(self.snapshot()))
    }
}

/// Each corporation's last full `Graph#compute` since the last
/// `Graph#clear` (a `can_token?` that finds a city stops its compute early
/// and stores nothing).
#[derive(Debug, Default)]
pub struct GraphMemo(std::sync::Mutex<Vec<(String, std::sync::Arc<CorpGraph>)>>);

impl GraphMemo {
    pub fn get(&self, k: &str) -> Option<std::sync::Arc<CorpGraph>> {
        self.0.lock().ok().and_then(|v| v.iter().find(|(x, _)| x == k).map(|(_, g)| g.clone()))
    }
    pub fn set(&self, k: &str, g: std::sync::Arc<CorpGraph>) {
        if let Ok(mut v) = self.0.lock() {
            match v.iter_mut().find(|(x, _)| x == k) {
                Some((_, old)) => *old = g,
                None => v.push((k.to_string(), g)),
            }
        }
    }
    pub fn clear(&self) {
        if let Ok(mut v) = self.0.lock() {
            v.clear();
        }
    }
    pub fn snapshot(&self) -> Vec<(String, std::sync::Arc<CorpGraph>)> {
        self.0.lock().map(|v| v.clone()).unwrap_or_default()
    }
    pub fn restore(&self, s: Vec<(String, std::sync::Arc<CorpGraph>)>) {
        if let Ok(mut v) = self.0.lock() {
            *v = s;
        }
    }
}

impl Clone for GraphMemo {
    fn clone(&self) -> Self {
        GraphMemo(std::sync::Mutex::new(self.snapshot()))
    }
}

/// Max paths per tile the flat arrays index.
const MAXP: usize = 16;

pub(crate) fn endpoint_node(e: &PathEndpoint, hex: usize) -> Option<Node> {
    match e {
        PathEndpoint::City(i) => Some(Node { hex, kind: NodeKind::City, index: *i }),
        PathEndpoint::Town(i) => Some(Node { hex, kind: NodeKind::Town, index: *i }),
        PathEndpoint::Offboard(i) => Some(Node { hex, kind: NodeKind::Offboard, index: *i }),
        _ => None,
    }
}

struct Ctx<'a> {
    game: &'a BaseGame,
    /// The walking corporation (None: `no_blocking`).
    corp: Option<&'a str>,
    neighbors: &'a HashMap<usize, BTreeMap<u8, usize>>,
}

impl<'a> Ctx<'a> {
    #[inline]
    fn tile(&self, hex: usize) -> &'a Tile {
        &self.game.hexes[hex].tile
    }
    #[inline]
    fn path(&self, p: PathRef) -> &'a crate::tiles::PathDef {
        &self.tile(p.0).paths[p.1]
    }
    #[inline]
    fn path_junction(&self, p: PathRef) -> bool {
        let pd = self.path(p);
        pd.a == PathEndpoint::Junction || pd.b == PathEndpoint::Junction
    }
    #[inline]
    fn path_exits(&self, p: PathRef) -> [Option<u8>; 2] {
        let pd = self.path(p);
        [pd.a.edge_num(), pd.b.edge_num()]
    }
    #[inline]
    fn path_nodes(&self, p: PathRef) -> [Option<Node>; 2] {
        let pd = self.path(p);
        [endpoint_node(&pd.a, p.0), endpoint_node(&pd.b, p.0)]
    }
    #[inline]
    fn path_has_exit(&self, p: PathRef, edge: u8) -> bool {
        self.path_exits(p).iter().any(|e| *e == Some(edge))
    }
    /// Tile#converging_exit?: more than one path exits through the edge.
    fn converging_exit(&self, hex: usize, edge: u8) -> bool {
        let tile = self.tile(hex);
        (0..tile.paths.len())
            .map(|i| self.path_exits((hex, i)).iter().filter(|e| **e == Some(edge)).count())
            .sum::<usize>()
            > 1
    }
    /// `corporation && node.blocks?(corporation)`.
    fn blocks(&self, n: Node) -> bool {
        let Some(corp) = self.corp else { return false };
        match n.kind {
            NodeKind::Offboard => true,
            NodeKind::Town => false,
            NodeKind::City => {
                let city = &self.tile(n.hex).cities[n.index];
                !(city.tokens.iter().flatten().any(|t| t.corporation_id == corp)
                    || city.tokens.iter().any(|t| t.is_none())
                    || city.tokens.iter().flatten().any(|t| t.token_type == "neutral"))
            }
        }
    }
}

struct Walk {
    visited_paths: Vec<bool>,
    counter_edges: Vec<i32>,
    counter_junctions: Vec<i32>,
}

/// The compute block's accumulators.
struct Found {
    seen: Vec<bool>,
    paths: Vec<PathRef>,
    nodes: HashSet<Node>,
    /// The nodes of the paths the current token's walk found first.
    local: HashSet<Node>,
    /// The nodes as the block yields them (for `can_token?`), in order.
    yielded: Vec<Node>,
}

impl Found {
    fn record(&mut self, ctx: &Ctx, p: PathRef) {
        let k = p.0 * MAXP + p.1;
        if self.seen[k] {
            return;
        }
        self.seen[k] = true;
        self.paths.push(p);
        for n in ctx.path_nodes(p).into_iter().flatten() {
            self.nodes.insert(n);
            self.local.insert(n);
            self.yielded.push(n);
        }
    }
}

fn node_walk(ctx: &Ctx, node: Node, visited_nodes: &mut Vec<Node>, w: &mut Walk, converging_path: bool, found: &mut Found) {
    if visited_nodes.contains(&node) {
        return;
    }
    visited_nodes.push(node);
    let n_paths = ctx.tile(node.hex).paths.len();
    for i in 0..n_paths {
        let np = (node.hex, i);
        if ctx.path_nodes(np).contains(&Some(node)) {
            path_walk(ctx, np, None, None, w, converging_path, node, visited_nodes, converging_path, found);
        }
    }
    if converging_path {
        if let Some(pos) = visited_nodes.iter().position(|n| *n == node) {
            visited_nodes.swap_remove(pos);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn path_walk(
    ctx: &Ctx,
    p: PathRef,
    skip: Option<u8>,
    jskip: Option<usize>,
    w: &mut Walk,
    converging: bool,
    origin: Node,
    visited_nodes: &mut Vec<Node>,
    origin_converging_path: bool,
    found: &mut Found,
) {
    let pk = p.0 * MAXP + p.1;
    if w.visited_paths[pk] {
        return;
    }
    let junction = ctx.path_junction(p);
    if junction && w.counter_junctions[p.0] > 1 {
        return;
    }
    let exits = ctx.path_exits(p);
    if exits.iter().flatten().map(|&e| w.counter_edges[p.0 * 6 + e as usize]).sum::<i32>() > 0 {
        return;
    }
    let terminal = ctx.path(p).terminal;
    if junction && terminal {
        return;
    }
    w.visited_paths[pk] = true;
    if junction {
        w.counter_junctions[p.0] += 1;
    }

    // -- the Node#walk block --
    found.record(ctx, p);
    if !terminal {
        for next in ctx.path_nodes(p).into_iter().flatten() {
            if next == origin || ctx.blocks(next) {
                continue;
            }
            node_walk(ctx, next, visited_nodes, w, origin_converging_path || converging, found);
        }
    }

    if junction && jskip != Some(p.0) {
        let n_paths = ctx.tile(p.0).paths.len();
        for j in 0..n_paths {
            if ctx.path_junction((p.0, j)) {
                path_walk(ctx, (p.0, j), None, Some(p.0), w, converging, origin, visited_nodes, origin_converging_path, found);
            }
        }
    }
    for e in exits.into_iter().flatten() {
        if Some(e) == skip {
            continue;
        }
        let Some(&nb) = ctx.neighbors.get(&p.0).and_then(|m| m.get(&e)) else { continue };
        w.counter_edges[p.0 * 6 + e as usize] += 1;
        let np_edge = (e + 3) % 6;
        let conv = converging || ctx.converging_exit(p.0, e);
        let n_paths = ctx.tile(nb).paths.len();
        for q in 0..n_paths {
            if ctx.path_has_exit((nb, q), np_edge) {
                path_walk(ctx, (nb, q), Some(np_edge), None, w, conv, origin, visited_nodes, origin_converging_path, found);
            }
        }
        w.counter_edges[p.0 * 6 + e as usize] -= 1;
    }
    if converging {
        w.visited_paths[pk] = false;
    }
    if junction {
        w.counter_junctions[p.0] -= 1;
    }
}

/// The result of a compute: the graph and the nodes in the order Ruby's
/// block sees them (the teleport nodes first).
pub(crate) struct Computed {
    pub graph: CorpGraph,
    pub yielded: Vec<Node>,
}

impl BaseGame {
    /// Ruby `Graph#clear` (`clear_graph_for_entity`): the answer caches and
    /// the kept computes (route_info entries with a purchase-grade route
    /// survive).
    pub(crate) fn g1846_graph_clear(&self) {
        let st = self.g46();
        st.rb_tokens.clear(false);
        st.rb_routes.clear(true);
        st.rb_graphs.clear();
    }

    /// What a full `Graph#compute(corp)` stores.
    fn g1846_note_compute(&self, corp: &str, g: std::sync::Arc<CorpGraph>) {
        self.g46().rb_routes.insert(corp, g.route_available);
        self.g46().rb_graphs.set(corp, g);
    }

    /// A full `Graph#compute(corp)` now, stored.
    pub(crate) fn g1846_compute_graph(&self, corp: &str) -> std::sync::Arc<CorpGraph> {
        let g = std::sync::Arc::new(self.g1846_compute(corp).graph);
        self.g1846_note_compute(corp, g.clone());
        g
    }

    /// `connected_hexes` / `connected_nodes` / `connected_paths`: the kept
    /// compute, else a new one (stored).
    pub(crate) fn g1846_rb_graph(&self, corp: &str) -> std::sync::Arc<CorpGraph> {
        match self.g46().rb_graphs.get(corp) {
            Some(g) => g,
            None => self.g1846_compute_graph(corp),
        }
    }

    /// `can_run_route?` (`route_info(corp)[:route_available]`, cached).
    pub(crate) fn g1846_route_available(&self, corp: &str) -> bool {
        if let Some(b) = self.g46().rb_routes.get(corp) {
            return b;
        }
        self.g1846_compute_graph(corp).route_available
    }

    /// Graph#can_token?(corp) (cached): a compute whose block meets a city
    /// the corporation could token for free stops there (nothing stored);
    /// one that meets none runs to its end and is stored.
    pub(crate) fn g1846_can_token(&self, corp: &str) -> bool {
        if let Some(b) = self.g46().rb_tokens.get(corp) {
            return b;
        }
        let c = self.g1846_compute(corp);
        let b = c.yielded.iter().any(|n| n.kind == NodeKind::City && self.g1846_city_tokenable(corp, n.hex, n.index, true));
        self.g46().rb_tokens.insert(corp, b);
        if !b {
            self.g1846_note_compute(corp, std::sync::Arc::new(c.graph));
        }
        b
    }

    /// The token cities of `corp` (Ruby `city_tokened_by?`).
    fn g1846_token_nodes(&self, corp: &str) -> Vec<Node> {
        let mut out = Vec::new();
        for (hi, hex) in self.hexes.iter().enumerate() {
            for (ci, city) in hex.tile.cities.iter().enumerate() {
                if city.tokens.iter().flatten().any(|t| t.corporation_id == corp) {
                    out.push(Node { hex: hi, kind: NodeKind::City, index: ci });
                }
            }
        }
        out
    }

    /// The cities a corporation's token abilities teleport to: its own
    /// (not a company's) `token` abilities with a `teleport_price`, still
    /// usable.
    fn g1846_teleport_nodes(&self, corp: &str) -> Vec<Node> {
        let mut out = Vec::new();
        if self.g1846_is_minor(corp) {
            return out;
        }
        for a in self.g1846_abilities(&super::Ent::Corp(corp.to_string()), "token") {
            if a.company || a.def.teleport_price.is_none() {
                continue;
            }
            for h in a.def.hexes {
                if let Some(&hi) = self.hex_idx.get(*h) {
                    for ci in 0..self.hexes[hi].tile.cities.len() {
                        out.push(Node { hex: hi, kind: NodeKind::City, index: ci });
                    }
                }
            }
        }
        out
    }

    /// Ruby Graph#compute(corporation).
    pub(crate) fn g1846_compute(&self, corp: &str) -> Computed {
        let tokens = self.g1846_token_nodes(corp);
        let tele = self.g1846_teleport_nodes(corp);
        self.g1846_compute_from(Some(corp), tokens, Vec::new(), tele)
    }

    /// The walk from `roots`, with `home_hexes` adding their neighbour edges
    /// and `extra` (teleports) connected without being walked.
    fn g1846_compute_from(&self, corp: Option<&str>, roots: Vec<Node>, home_hexes: Vec<usize>, extra: Vec<Node>) -> Computed {
        let neighbors = self.g1846_neighbors();
        let ctx = Ctx { game: self, corp, neighbors };
        let n = self.hexes.len();
        let mut found = Found {
            seen: vec![false; n * MAXP],
            paths: Vec::new(),
            nodes: HashSet::new(),
            local: HashSet::new(),
            yielded: Vec::new(),
        };
        for &t in &roots {
            found.nodes.insert(t);
        }
        for &t in &extra {
            found.nodes.insert(t);
            found.yielded.push(t);
        }
        let mut w = Walk { visited_paths: vec![false; n * MAXP], counter_edges: vec![0; n * 6], counter_junctions: vec![0; n] };
        let mut route_available = false;
        for &t in &roots {
            found.local.clear();
            let mut visited_nodes: Vec<Node> = roots.iter().copied().filter(|x| *x != t).collect();
            w.visited_paths.iter_mut().for_each(|v| *v = false);
            node_walk(&ctx, t, &mut visited_nodes, &mut w, false, &mut found);
            if found.local.len() > 1 {
                route_available = true;
            }
        }
        let mut hexes: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut add = |h: usize, e: u8| {
            let v = hexes.entry(h).or_default();
            if !v.contains(&e) {
                v.push(e);
            }
        };
        for t in roots.iter().map(|t| t.hex).chain(home_hexes.iter().copied()) {
            if let Some(nbs) = neighbors.get(&t) {
                for &e in nbs.keys() {
                    add(t, e);
                }
            }
        }
        for &p in &found.paths {
            for e in ctx.path_exits(p).into_iter().flatten() {
                add(p.0, e);
                if let Some(&nb) = neighbors.get(&p.0).and_then(|m| m.get(&e)) {
                    add(nb, (e + 3) % 6);
                }
            }
        }
        let yielded = std::mem::take(&mut found.yielded);
        Computed {
            graph: CorpGraph {
                connected_hexes: hexes,
                connected_nodes: found.nodes,
                connected_paths: found.paths.into_iter().collect(),
                route_available,
            },
            yielded,
        }
    }

    /// G1846#compute_little_miami_graph: `Graph.new(no_blocking: true,
    /// home_as_token: true)` for a corporation with no tokens whose home is
    /// H12 (its cities the walk's roots).
    pub(crate) fn g1846_little_miami_graph(&self) -> CorpGraph {
        let home = self.fam46().little_miami_hexes.first().copied().unwrap_or("H12");
        let Some(&hi) = self.hex_idx.get(home) else { return CorpGraph::default() };
        let roots: Vec<Node> = (0..self.hexes[hi].tile.cities.len())
            .map(|i| Node { hex: hi, kind: NodeKind::City, index: i })
            .chain((0..self.hexes[hi].tile.towns.len()).map(|i| Node { hex: hi, kind: NodeKind::Town, index: i }))
            .collect();
        self.g1846_compute_from(None, roots, vec![hi], Vec::new()).graph
    }

    /// Both Little Miami hexes are among the LM graph's connected nodes.
    pub(crate) fn g1846_lm_connected(&self) -> bool {
        let g = self.g1846_little_miami_graph();
        self.fam46().little_miami_hexes.iter().all(|h| {
            self.hex_idx.get(*h).map_or(false, |&hi| g.connected_nodes.iter().any(|n| n.hex == hi))
        })
    }

    /// Ruby `hex.neighbors` (connect_hexes): adjacency minus neighbours of an
    /// impassable colour (gray / red / blue) that don't target the hex
    /// (1846 has no impassable borders). Ruby computes it once from the
    /// preprinted tiles; a laid tile never replaces an impassable hex.
    pub(crate) fn g1846_neighbors(&self) -> &'static HashMap<usize, BTreeMap<u8, usize>> {
        type Nb = HashMap<usize, BTreeMap<u8, usize>>;
        static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, &'static Nb>>> = std::sync::OnceLock::new();
        let m = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        let mut m = m.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(nb) = m.get(&self.title) {
            return nb;
        }
        let nb: &'static Nb = Box::leak(Box::new(self.g1846_neighbors_uncached()));
        m.insert(self.title.clone(), nb);
        nb
    }

    fn g1846_neighbors_uncached(&self) -> HashMap<usize, BTreeMap<u8, usize>> {
        let mut out: HashMap<usize, BTreeMap<u8, usize>> = HashMap::new();
        for (hi, hex) in self.hexes.iter().enumerate() {
            let mut m = BTreeMap::new();
            if let Some(adj) = self.hex_adjacency.get(&hex.id) {
                for (&dir, nid) in adj {
                    let Some(&ni) = self.hex_idx.get(nid) else { continue };
                    let ntile = &self.hexes[ni].tile;
                    let impassable = matches!(self.g1846_hex_map_color(&self.hexes[ni].id), "gray" | "red" | "blue");
                    if impassable {
                        let inv = (dir + 3) % 6;
                        let targets =
                            ntile.paths.iter().any(|p| p.a.edge_num() == Some(inv) || p.b.edge_num() == Some(inv));
                        if !targets {
                            continue;
                        }
                    }
                    if self.walls.get(&hex.id).map_or(false, |w| w.contains(&dir)) {
                        continue;
                    }
                    m.insert(dir, ni);
                }
            }
            out.insert(hi, m);
        }
        out
    }

    /// G1846#check_little_miami_graph_after!: the LM graph must reach both
    /// hexes, and some new track on each hex Little Miami laid must be used
    /// to connect them (`little_miami_a_new_path_used_for_connection?`).
    pub(crate) fn g1846_check_little_miami_after(&self) -> Result<(), crate::actions::GameError> {
        let fam = self.fam46();
        let hexes = fam.little_miami_hexes;
        let msg = format!("{} must be connected after using Little Miami", hexes.join(" and "));
        if !self.g1846_lm_connected() {
            return Err(crate::actions::GameError::new(msg));
        }
        let g = self.g1846_little_miami_graph();
        let new_exits = self.g46().lm.new_exits.clone();
        for (hex_id, exits) in &new_exits {
            let Some(&hi) = self.hex_idx.get(hex_id.as_str()) else { continue };
            let new_paths: Vec<PathRef> = exits
                .iter()
                .flat_map(|&e| {
                    let mut v: Vec<PathRef> = g
                        .connected_paths
                        .iter()
                        .copied()
                        .filter(|&(h, p)| h == hi && {
                            let pd = &self.hexes[h].tile.paths[p];
                            pd.a.edge_num() == Some(e) || pd.b.edge_num() == Some(e)
                        })
                        .collect();
                    v.sort();
                    v
                })
                .collect();
            if !self.g1846_lm_new_path_used(hi, &new_paths) {
                return Err(crate::actions::GameError::new(format!(
                    "Some new track on each tile laid by Little Miami must be used to connect {}",
                    hexes.join(" and ")
                )));
            }
        }
        Ok(())
    }

    /// `little_miami_a_new_path_used_for_connection?(hex, new_paths)`: a walk
    /// (Node#walk with its defaults: no blocking, every branch backtracked)
    /// from the hex's first city reaches the other hex's first city having
    /// walked one of the new paths.
    fn g1846_lm_new_path_used(&self, hi: usize, new_paths: &[PathRef]) -> bool {
        let fam = self.fam46();
        let me = self.hexes[hi].id.as_str();
        let Some(other) = fam.little_miami_hexes.iter().find(|h| **h != me) else { return false };
        let Some(&oi) = self.hex_idx.get(*other) else { return false };
        if self.hexes[hi].tile.cities.is_empty() || self.hexes[oi].tile.cities.is_empty() {
            return false;
        }
        let start = Node { hex: hi, kind: NodeKind::City, index: 0 };
        let target = Node { hex: oi, kind: NodeKind::City, index: 0 };
        let neighbors = self.g1846_neighbors();
        let ctx = Ctx { game: self, corp: None, neighbors };
        let mut st = LmWalk {
            visited_nodes: Vec::new(),
            visited_paths: Vec::new(),
            edges: std::collections::HashMap::new(),
            junctions: std::collections::HashMap::new(),
            target,
            new_paths,
            found: false,
            steps: 0,
        };
        lm_node_walk(&ctx, start, &mut st);
        st.found
    }
}

/// The state of Little Miami's check walk (Node#walk / Path#walk with
/// `converging` true: nodes and paths are un-visited on the way back).
struct LmWalk<'a> {
    visited_nodes: Vec<Node>,
    visited_paths: Vec<PathRef>,
    edges: std::collections::HashMap<(usize, u8), i32>,
    junctions: std::collections::HashMap<usize, i32>,
    target: Node,
    new_paths: &'a [PathRef],
    found: bool,
    steps: u64,
}

fn lm_node_walk(ctx: &Ctx, node: Node, st: &mut LmWalk) {
    if st.found || st.visited_nodes.contains(&node) || st.steps > 5_000_000 {
        return;
    }
    st.steps += 1;
    st.visited_nodes.push(node);
    let n_paths = ctx.tile(node.hex).paths.len();
    for i in 0..n_paths {
        let np = (node.hex, i);
        if ctx.path_nodes(np).contains(&Some(node)) {
            lm_path_walk(ctx, np, None, None, node, st);
            if st.found {
                return;
            }
        }
    }
    st.visited_nodes.retain(|n| *n != node);
}

fn lm_path_walk(ctx: &Ctx, p: PathRef, skip: Option<u8>, jskip: Option<usize>, origin: Node, st: &mut LmWalk) {
    if st.found || st.visited_paths.contains(&p) {
        return;
    }
    let junction = ctx.path_junction(p);
    if junction && st.junctions.get(&p.0).copied().unwrap_or(0) > 1 {
        return;
    }
    let exits = ctx.path_exits(p);
    if exits.iter().flatten().map(|&e| st.edges.get(&(p.0, e)).copied().unwrap_or(0)).sum::<i32>() > 0 {
        return;
    }
    let terminal = ctx.path(p).terminal;
    if junction && terminal {
        return;
    }
    st.visited_paths.push(p);
    if junction {
        *st.junctions.entry(p.0).or_insert(0) += 1;
    }
    // the block: `return true if visited_nodes[other_node] && new_paths.any? { visited_paths[p] }`
    if st.visited_nodes.contains(&st.target) && st.new_paths.iter().any(|np| st.visited_paths.contains(np)) {
        st.found = true;
        return;
    }
    if !terminal {
        for next in ctx.path_nodes(p).into_iter().flatten() {
            if next == origin {
                continue;
            }
            lm_node_walk(ctx, next, st);
            if st.found {
                return;
            }
        }
    }
    if junction && jskip != Some(p.0) {
        for j in 0..ctx.tile(p.0).paths.len() {
            if ctx.path_junction((p.0, j)) {
                lm_path_walk(ctx, (p.0, j), None, Some(p.0), origin, st);
            }
        }
    }
    for e in exits.into_iter().flatten() {
        if Some(e) == skip {
            continue;
        }
        let Some(&nb) = ctx.neighbors.get(&p.0).and_then(|m| m.get(&e)) else { continue };
        *st.edges.entry((p.0, e)).or_insert(0) += 1;
        let np_edge = (e + 3) % 6;
        for q in 0..ctx.tile(nb).paths.len() {
            if ctx.path_has_exit((nb, q), np_edge) {
                lm_path_walk(ctx, (nb, q), Some(np_edge), None, origin, st);
                if st.found {
                    return;
                }
            }
        }
        *st.edges.entry((p.0, e)).or_insert(0) -= 1;
    }
    st.visited_paths.retain(|x| *x != p);
    if junction {
        *st.junctions.entry(p.0).or_insert(0) -= 1;
    }
}
