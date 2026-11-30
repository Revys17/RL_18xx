//! 1846 routes: pricing a recorded route (Ruby `Route#revenue` with G1846's
//! `revenue_for`) and the auto-router (the revenue-maximising legal run of
//! a corporation's unoperated trains) — docs/RUST_PORT_1817_1871_1846.md
//! §8.2 mechanism 5. Adapted from `g1817/route.rs` (copied, not shared).
//!
//! The rules (route.rb, Game::Base, G1846):
//! * a plain train of distance n visits at most n stops and every visited
//!   stop pays; an N/M train (3/5, 4/6, 7/8) visits at most M and pays its
//!   best N (`compute_stops`), one of them a city the corporation tokened;
//! * at least two stops, one of them tokened by the corporation; no node
//!   twice; a group at most once (`groups`: E for the east offboards,
//!   Chicago's cities) — so no two stops on one hex;
//! * a route never passes THROUGH an offboard or a city whose every slot
//!   holds another corporation's token;
//! * the run's routes share no track (`check_overlap`);
//! * revenue (G1846#revenue_for, over the paid stops): the stops in the
//!   current phase (the offboards' phased revenues), Boomtown's $20 and the
//!   Meat Packing Company's $30 when the corporation and a paid stop's hex
//!   carry the assignment, the Steamboat's $20 per port icon of its hex, the
//!   E/W bonus (an `E` offboard and a `W` tile both paid: their icons'
//!   numbers), and with the Mail Contract $10 per visited stop on the run's
//!   longest route (most visited stops, then the highest train id).
//!
//! A recorded route that carries its revenue is not priced (Ruby keeps the
//! stored `revenue`); one without (the fixtures) is rebuilt from its
//! `connections` the way `Route#connection_data` does.
//!
//! The router is 1817's (a depth-first walk over node-to-node chains, best
//! lists per train kind, a branch and bound over one route per train with no
//! track shared), priced per train kind (pay, visit) at each walked route;
//! the Mail Contract's longest-route bonus is found by running the
//! combination once per train with that train's routes carrying it (the
//! best of those is the best run: the bonus on any one route is at most the
//! bonus on the longest).

use std::collections::{HashMap, HashSet};

use crate::actions::{GameError, RouteData};
use crate::game::BaseGame;
use crate::tiles::PathEndpoint;

use super::graph::{Node, NodeKind};

/// Walk-step budget of one router call, over both passes, each shared fairly
/// among the start nodes (a safety net: a call that runs out reports itself
/// inexact, as does one where any of the caps below dropped a route, a chain
/// or a variant).
const STEP_BUDGET: u64 = 8_000_000;
/// Of which the first pass (one track variant per pair of nodes) may take
/// at most this much.
const FIRST_PASS_BUDGET: u64 = 3_000_000;
/// Skeletons (sequences of stops at one revenue) kept per train distance
/// for the combination search.
const TOP_K: usize = 20_000;
/// Skeletons kept per start node and distance besides the TOP_K best of all
/// (each start's own list: a dense core's routes would otherwise crowd out
/// the disjoint partners elsewhere).
const TOP_K_START: usize = 2_000;
/// Track-set tests the combination search may make.
const COMBO_BUDGET: u64 = 1_000_000_000;
/// Track variants walked per pair of nodes in the second pass (the most
/// bonus, the fewest keys, among those free of the route's own track), of
/// the CHAIN_CACHE kept.
const CHAIN_VARIANTS: usize = 6;
const CHAIN_CACHE: usize = 16;
/// Realizations (track variants) kept per skeleton: the combination picks
/// among them the one whose track the other trains don't need.
const ROUTE_VARIANTS: usize = 64;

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
            if let Some(v) = g.g1846_dsl_revenue(&hex.id, kind, n.index, color) {
                return v;
            }
        }
    }
    flat
}

/// The per-stop facts G1846#revenue_for reads, fixed for one corporation
/// while it runs.
#[derive(Clone, Debug, Default)]
pub(crate) struct StopFacts {
    /// The stop's revenue now.
    pub rev: i32,
    pub tokened: bool,
    /// An `E` group stop (the east offboards) and its icons' numbers.
    pub east: Option<i32>,
    /// A `W` tile and its icons' numbers.
    pub west: Option<i32>,
    /// The assignment bonus this stop's hex gives the corporation (Boomtown,
    /// Meat Packing, the Steamboat by port icons), and which company.
    pub bonus: Vec<(&'static str, i32)>,
}

impl BaseGame {
    /// The icons' numbers of a hex (`icon.name.to_i` summed).
    fn g1846_icon_sum(&self, hi: usize) -> i32 {
        self.g46().icons.get(&self.hexes[hi].id).map_or(0, |v| v.iter().map(|i| i.parse::<i32>().unwrap_or(0)).sum())
    }

    /// The groups of a node (its DSL's `groups:` — kept by its cities on
    /// every upgrade, Hex#lay).
    pub(crate) fn g1846_node_groups(&self, n: Node) -> Vec<String> {
        let hex = &self.hexes[n.hex].id;
        let Some((_, dsl, _)) = self.fam46().hex_dsl_all.iter().find(|(c, _, _)| c == hex) else { return Vec::new() };
        let kind = match n.kind {
            NodeKind::City => "city=",
            NodeKind::Town => "town=",
            NodeKind::Offboard => "offboard=",
        };
        let Some(part) = dsl.split(';').map(str::trim).filter(|p| p.starts_with(kind)).nth(n.index) else { return Vec::new() };
        part[kind.len()..]
            .split(',')
            .find_map(|kv| kv.strip_prefix("groups:"))
            .map(|g| g.split('|').map(|x| x.trim().to_string()).collect())
            .unwrap_or_default()
    }

    /// The facts of one stop for `corp`'s runs.
    pub(crate) fn g1846_stop_facts(&self, corp: &str, n: Node) -> StopFacts {
        let rev = stop_revenue(self, n);
        let tokened = n.kind == NodeKind::City && self.hexes[n.hex].tile.cities[n.index].tokened_by(corp);
        let groups = self.g1846_node_groups(n);
        let east = groups.iter().any(|g| g == "E").then(|| self.g1846_icon_sum(n.hex));
        let west = (self.hexes[n.hex].tile.label.as_deref() == Some("W")).then(|| self.g1846_icon_sum(n.hex));
        let hex = self.hexes[n.hex].id.clone();
        let mut bonus = Vec::new();
        for (co, amount, icon) in [
            (super::operating::BOOMTOWN, 20, None),
            (super::operating::MPC, 30, None),
            (super::stock::STEAMBOAT, 20, Some("port")),
        ] {
            if self.g1846_co_idx(co).is_none() {
                continue;
            }
            if !self.g1846_corp_assigned(corp, co) || !self.g1846_hex_assigned(&hex, co) {
                continue;
            }
            let mult = match icon {
                Some(i) => self.g46().icons.get(&hex).map_or(0, |v| v.iter().filter(|x| x.as_str() == i).count() as i32),
                None => 1,
            };
            bonus.push((co, amount * mult));
        }
        StopFacts { rev, tokened, east, west, bonus }
    }

    /// Whether the corporation's train owner holds the Mail Contract.
    pub(crate) fn g1846_has_mail(&self, corp: &str) -> bool {
        self.g1846_corp_companies(corp).iter().any(|c| c == super::operating::MAIL)
    }
}

/// G1846#revenue_for of the paid stops (no Mail: the run adds it).
pub(crate) fn revenue_for_stops(facts: &[&StopFacts]) -> i32 {
    let mut rev: i32 = facts.iter().map(|f| f.rev).sum();
    // each company's bonus: the first stop on its hex
    let mut seen: Vec<&str> = Vec::new();
    for f in facts {
        for (co, amount) in &f.bonus {
            if !seen.contains(co) {
                seen.push(co);
                rev += amount;
            }
        }
    }
    let east = facts.iter().find_map(|f| f.east);
    let west = facts.iter().find_map(|f| f.west);
    if let (Some(e), Some(w)) = (east, west) {
        rev += e + w;
    }
    rev
}

/// Game::Base#compute_stops + G1846#revenue_for: the revenue of a route
/// visiting `facts` (in order) for a train paying `pay` of up to `visit`
/// stops (pay == visit: a plain train, every stop pays). None when the
/// route can't be run (too many stops, no token among the paid stops).
pub(crate) fn route_revenue(facts: &[&StopFacts], pay: usize, visit: usize) -> Option<i32> {
    if facts.len() > visit || facts.len() < 2 || !facts.iter().any(|f| f.tokened) {
        return None;
    }
    if pay >= visit || facts.len() <= pay {
        return Some(revenue_for_stops(facts));
    }
    // the best `pay` of them with a token (combination order; the first best)
    let n = facts.len();
    let k = pay;
    let mut best: Option<i32> = None;
    let mut idx: Vec<usize> = (0..k).collect();
    loop {
        if idx.iter().any(|&i| facts[i].tokened) {
            let sel: Vec<&StopFacts> = idx.iter().map(|&i| facts[i]).collect();
            let r = revenue_for_stops(&sel);
            if best.map_or(true, |b| r > b) {
                best = Some(r);
            }
        }
        let mut i = k;
        while i > 0 && idx[i - 1] == n - k + (i - 1) {
            i -= 1;
        }
        if i == 0 {
            return best;
        }
        idx[i - 1] += 1;
        for j in i..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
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

/// The revenues of a `run_routes` whose routes carry none (Ruby prices them:
/// each route's paid stops, and the Mail Contract's bonus on the longest).
pub(crate) fn price_recorded(g: &BaseGame, corp: &str, routes: &[RouteData]) -> Result<Vec<i32>, GameError> {
    let ctx = Ctx { g, corp, nbs: g.g1846_neighbors() };
    let ci = g.g1846_ci(corp);
    let mut used: HashSet<u64> = HashSet::new();
    let mut priced: Vec<(Option<i32>, usize, String)> = Vec::new();
    for r in routes {
        let t = g.corporations[ci]
            .trains
            .iter()
            .find(|t| t.id == r.train_name)
            .ok_or_else(|| GameError::new(format!("unknown train {}", r.train_name)))?;
        let Some((stops, chains)) = connection_data(&ctx, &r.connections, &used) else {
            return Err(GameError::new(format!("route of {} matches no track", r.train_name)));
        };
        // Route#revenue's checks a recorded route can fail: a node twice
        // (`check_cycles!`), passing through a node that blocks
        // (`check_connected`: an offboard, a city full of others' tokens), a
        // group twice (an east offboard; Chicago's cities)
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
        let mut groups: Vec<String> = Vec::new();
        for &n in &uniq {
            for gname in g.g1846_node_groups(n) {
                if groups.contains(&gname) {
                    return Err(GameError::new(format!("Cannot use group {gname} more than once")));
                }
                groups.push(gname);
            }
        }
        for c in &chains {
            used.extend(c.keys.iter().copied());
        }
        let facts: Vec<StopFacts> = uniq.iter().map(|&n| g.g1846_stop_facts(corp, n)).collect();
        let refs: Vec<&StopFacts> = facts.iter().collect();
        let (pay, visit) = g.g1846_train_distance(t);
        let rev = match r.revenue {
            Some(v) => Some(v),
            None => Some(
                route_revenue(&refs, pay as usize, visit as usize)
                    .ok_or_else(|| GameError::new(format!("the {} train cannot run that route", t.name)))?,
            ),
        };
        priced.push((rev, uniq.len(), t.id.clone()));
    }
    // the Mail Contract: $10 per visited stop on the longest route
    // (`max_by { [visited_stops.size, train.id] }`)
    if g.g1846_has_mail(corp) {
        let longest = (0..priced.len()).max_by(|&a, &b| (priced[a].1, &priced[a].2).cmp(&(priced[b].1, &priced[b].2)));
        if let Some(l) = longest {
            if routes[l].revenue.is_none() {
                let bonus = 10 * priced[l].1 as i32;
                if let Some(v) = priced[l].0.as_mut() {
                    *v += bonus;
                }
            }
        }
    }
    Ok(priced.into_iter().map(|p| p.0.unwrap_or(0)).collect())
}

// ---------------------------------------------------------------------------
// The auto-router
// ---------------------------------------------------------------------------

/// A fast hasher for the router's small keys (nodes, track keys, packed
/// stops); the maps are only looked up, never iterated, so the order they
/// would iterate in doesn't matter.
#[derive(Default, Clone, Copy)]
struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }
    fn write_u8(&mut self, x: u8) {
        self.add(u64::from(x));
    }
    fn write_u32(&mut self, x: u32) {
        self.add(u64::from(x));
    }
    fn write_i32(&mut self, x: i32) {
        self.add(x as u32 as u64);
    }
    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
    fn write_isize(&mut self, x: isize) {
        self.add(x as u64);
    }
    fn write_u128(&mut self, x: u128) {
        self.add(x as u64);
        self.add((x >> 64) as u64);
    }
}

type FxMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// A hash of a route's chain ids (the realizations' dedup).
fn chain_hash(chains: &[usize]) -> u64 {
    let mut h = Fx(0);
    for &c in chains {
        h.add(c as u64);
    }
    h.0
}

/// A walked route: its stops and chains (one realization of a skeleton).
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

/// A chain as the router walks it: the node it reaches, that stop's price,
/// and the ranges of its dense track keys and hexes in the walk's flat
/// arrays.
struct RChain {
    to: Node,
    /// (revenue, bridged, tokened) of `to`.
    val: (i32, i32, i32),
    keys: (u32, u32),
    hexes: (u32, u32),
    /// Where the chains to the next node start (the node's chains are
    /// grouped by the node they reach).
    group_end: usize,
}

/// A skeleton: one sequence of stops at one revenue for one train distance,
/// with the realizations (track variants) walked for it. The lists rank
/// skeletons, so a dense core's many variants of one route take one place
/// in them, and the combination can still pick the variant whose track a
/// partner doesn't need.
struct Skel {
    rev: i32,
    /// The route's visited stops (the Mail Contract's count).
    nstops: usize,
    /// Slab ids, in walk order (at most ROUTE_VARIANTS).
    reals: Vec<usize>,
    /// Held by the list of its first stop (the walk's start) / of all starts.
    in_start: bool,
    in_global: bool,
}

/// A bounded best-first list of (revenue, skeleton) for one train distance.
struct TopK {
    k: usize,
    /// (revenue, skeleton id), kept as a min-heap.
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(i32, usize)>>,
}

impl TopK {
    fn wants(&self, rev: i32) -> bool {
        self.heap.len() < self.k || self.heap.peek().map_or(true, |m| rev > (m.0).0)
    }
    /// Keeps the skeleton; when the list was full, its worst falls off (its
    /// id returned).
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
    /// The chains from each node, built once: a range of `all` (the Ruby
    /// chains for the wire) and of `rc` (the walk's dense form).
    out_chains: FxMap<Node, (usize, usize)>,
    all: Vec<Chain>,
    rc: Vec<RChain>,
    flat_keys: Vec<u32>,
    flat_hexes: Vec<u32>,
    key_ids: FxMap<u64, u32>,
    max_stops: usize,
    /// Per train kind: the stops it may visit and the stops it pays.
    dists: Vec<u32>,
    pays: Vec<u32>,
    /// Each node's facts for the corporation (revenue, token, E / W, the
    /// assignment bonuses).
    facts: FxMap<Node, StopFacts>,
    steps: u64,
    limit: u64,
    exhausted: bool,
    /// Track variants walked per pair of nodes in this pass.
    cv: usize,
    /// A cap dropped a variant or a route in this pass, or CHAIN_CACHE a
    /// chain (the run is then not proven best).
    truncated: bool,
    cache_truncated: bool,
    /// The kept realizations: each one's chains, a range of `slab_chains`,
    /// and a hash of them (the second pass walks the first's routes again).
    slab: Vec<(u32, u32)>,
    slab_chains: Vec<u32>,
    slab_hash: Vec<u64>,
    /// Per train distance: the skeletons, and each one's id by (stops,
    /// revenue).
    skels: Vec<Vec<Skel>>,
    skel_of: Vec<FxMap<(u128, i32), usize>>,
    tops: Vec<TopK>,
    /// The live start's first list (`tops[top_base + di]`), and the lists
    /// of all starts' best (`tops[global_base + di]`).
    top_base: usize,
    global_base: usize,
    // walk state
    used: Vec<u64>,
    stop_hex: Vec<bool>,
    hex_count: Vec<u16>,
    /// The mine and ranch bonus of each hex.
    hex_bonus_of: Vec<i32>,
    stops: Vec<Node>,
    chain_stack: Vec<usize>,
    base: i32,
    bridged: i32,
    tokened: i32,
    hex_bonus: i32,
    /// The most one stop can pay, and the most a route's bonuses can add
    /// (E/W and the assignments).
    max_stop: i32,
    bonus_cap: i32,
}

impl<'a> RouterWalk<'a> {
    fn key_id(&mut self, k: u64) -> u32 {
        let n = self.key_ids.len() as u32;
        *self.key_ids.entry(k).or_insert(n)
    }

    /// The chains from `n` (their range in `rc`), built on first use.
    fn chains_of(&mut self, n: Node) -> (usize, usize) {
        if let Some(&r) = self.out_chains.get(&n) {
            return r;
        }
        // per node reached, the CHAIN_CACHE best variants of the track (the
        // most mine / ranch bonus, then the fewest track keys): a dense map
        // joins two nodes in many ways, and the routes' variants multiply
        let mut cs = self.ctx.chains_from(n);
        cs.sort_by_key(|c| (c.to, c.keys.len(), c.paths.len()));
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
            let mut hexes: Vec<u32> = c.paths.iter().map(|p| p.0 as u32).collect();
            hexes.sort_unstable();
            hexes.dedup();
            let h0 = self.flat_hexes.len() as u32;
            self.flat_hexes.extend(hexes);
            let h1 = self.flat_hexes.len() as u32;
            let val = self.stop_value(c.to);
            self.rc.push(RChain { to: c.to, val, keys: (k0, k1), hexes: (h0, h1), group_end: 0 });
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

    /// (`used` covers every key: `chains_of` sizes it.)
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

    fn stop_value(&mut self, n: Node) -> (i32, i32, i32) {
        if !self.facts.contains_key(&n) {
            let f = self.ctx.g.g1846_stop_facts(self.ctx.corp, n);
            self.facts.insert(n, f);
        }
        let f = &self.facts[&n];
        (f.rev, 0, i32::from(f.tokened))
    }

    /// The stops on the stack in order, packed (16 bits a node: a route has
    /// at most 8 stops).
    fn stop_seq_key(&self) -> u128 {
        self.stops
            .iter()
            .map(|n| ((n.hex as u16) << 4) | ((n.kind as u16) << 2) | n.index as u16)
            .fold(0u128, |a, x| (a << 16) | x as u128)
    }

    /// A skeleton no list holds any more loses its realizations.
    fn release(&mut self, di: usize, s: usize) {
        let sk = &mut self.skels[di][s];
        if !sk.in_start && !sk.in_global {
            sk.reals = Vec::new();
            self.truncated = true;
        }
    }

    /// Price the route on the stack for each distance it fits; keep it as a
    /// realization of its skeleton where the skeleton makes a top list.
    fn record(&mut self) {
        if self.tokened == 0 && !self.stops.iter().any(|&n| self.ctx.tokened(n)) {
            return;
        }
        let first = self.stops[0];
        let last = *self.stops.last().unwrap();
        if !(first < last) {
            return;
        }
        // a group at most once: one east offboard
        let refs: Vec<&StopFacts> = self.stops.iter().map(|n| &self.facts[n]).collect();
        if refs.iter().filter(|f| f.east.is_some()).count() > 1 {
            return;
        }
        let revs: Vec<Option<i32>> = (0..self.dists.len())
            .map(|di| route_revenue(&refs, self.pays[di] as usize, self.dists[di] as usize))
            .collect();
        let seq = self.stop_seq_key();
        let mut slab_id: Option<usize> = None;
        let mut hash: Option<u64> = None;
        for di in 0..self.dists.len() {
            let d = self.dists[di];
            if self.stops.len() > d as usize {
                continue;
            }
            let Some(rev) = revs[di] else { continue };
            if rev <= 0 {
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
                    // a skeleton the combination can't see for this
                    // distance makes the run unproven
                    if !self.tops[st].wants(rev) && !self.tops[gl].wants(rev) {
                        self.truncated = true;
                        continue;
                    }
                    let s = self.skels[di].len();
                    let nstops = self.stops.len();
                    self.skels[di].push(Skel { rev, nstops, reals: Vec::new(), in_start: false, in_global: false });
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
        let now = self.base;
        let hopeless = self.dists.iter().enumerate().all(|(di, &d)| {
            if d as usize <= len {
                return true;
            }
            let bound = now + (d as usize - len) as i32 * self.max_stop + self.bonus_cap;
            self.tops[self.top_base + di].full_at_or_above(bound) && self.tops[self.global_base + di].full_at_or_above(bound)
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
        let (c0, c1) = self.chains_of(last);
        let mut ci = c0;
        while ci < c1 {
            let to = self.rc[ci].to;
            // (no two stops on one hex: this covers a node already stopped at)
            if self.stop_hex[to.hex] {
                ci = self.rc[ci].group_end;
                continue;
            }
            let this = ci;
            ci += 1;
            let ci = this;
            let (k0, k1) = self.rc[ci].keys;
            if (k0..k1).any(|i| self.used_get(self.flat_keys[i as usize])) {
                continue;
            }
            match &mut per_to {
                Some((n, c)) if *n == to => {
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
            let (h0, h1) = self.rc[ci].hexes;
            let mut added_bonus = 0;
            for i in h0..h1 {
                let h = self.flat_hexes[i as usize] as usize;
                self.hex_count[h] += 1;
                if self.hex_count[h] == 1 {
                    added_bonus += self.hex_bonus_of[h];
                }
            }
            let (rv, br, tk) = self.rc[ci].val;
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
            for i in h0..h1 {
                self.hex_count[self.flat_hexes[i as usize] as usize] -= 1;
            }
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

/// One train distance's candidates for the combination: the skeletons a list
/// holds, best first (revenue, then walk order), each with its realizations
/// (walk order) and the track all of them use (`inter`) and any of them uses
/// (`union`); every track set a bit set of `words` u64s, contiguous.
struct Cands {
    srev: Vec<i32>,
    /// Skeleton s's realizations are `first[s]..first[s + 1]`.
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

/// The combination: one realization (or none) per train, no track shared,
/// the most revenue. A branch and bound over the trains, longest first, in
/// list order; two trains of one distance take their candidates in list
/// order (the second after the first), since swapping them changes nothing.
/// A skeleton whose common track meets the run so far has no realization
/// that fits; for the last train the first skeleton with a fitting
/// realization is its best; for the one before, a skeleton whose common
/// track leaves no better partner is skipped whole, and one whose best
/// partner fits every variant is settled without trying each.
struct Search<'b> {
    lists: Vec<&'b Cands>,
    /// Slot t has the same distance as slot t - 1.
    same: Vec<bool>,
    words: usize,
    suffix: Vec<i32>,
    used: Vec<u64>,
    /// (skeleton, realization) per slot.
    pick: Vec<Option<(usize, usize)>>,
    best_total: i32,
    best_pick: Vec<Option<(usize, usize)>>,
    /// Track-set tests left.
    budget: u64,
    scratch: Vec<u64>,
}

impl Search<'_> {
    /// Where slot t's candidates start: after the previous slot's pick for a
    /// second train of one distance (None: only "nothing" is left).
    fn start(&self, t: usize) -> Option<(usize, usize)> {
        if !self.same[t] {
            return Some((0, 0));
        }
        self.pick[t - 1].map(|(s, r)| (s, r + 1))
    }

    /// The first (best) skeleton of slot t from `from` with a realization
    /// (from `rmin` for skeleton `from`) free of `used`, while it still beats
    /// `floor`.
    fn first_fit(&mut self, t: usize, used: &[u64], from: (usize, usize), floor: i32) -> Option<(usize, usize)> {
        let l: &Cands = self.lists[t];
        let w = self.words;
        for s in from.0..l.srev.len() {
            if l.srev[s] <= floor || self.budget == 0 {
                return None;
            }
            self.budget -= 1;
            if meets(&l.inter[s * w..(s + 1) * w], used) {
                continue;
            }
            let a = if s == from.0 { l.first[s].max(from.1) } else { l.first[s] };
            let b = l.first[s + 1];
            if a >= b {
                continue;
            }
            if a == l.first[s] && !meets(&l.union[s * w..(s + 1) * w], used) {
                return Some((s, a));
            }
            for r in a..b {
                self.budget = self.budget.saturating_sub(1);
                if !meets(&l.bits[r * w..(r + 1) * w], used) {
                    return Some((s, r));
                }
            }
        }
        None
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
        if t + 1 == n {
            // the last train: its first fitting skeleton is its best
            let used = std::mem::take(&mut self.used);
            let floor = self.best_total - total;
            let found = self.first_fit(t, &used, from, floor);
            self.used = used;
            if let Some(p) = found {
                self.pick[t] = Some(p);
                self.leaf(total + l.srev[p.0]);
                self.pick[t] = None;
            }
            self.leaf(total);
            return;
        }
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
            if a >= b {
                continue;
            }
            if t + 2 == n && b - a > 1 {
                // the next train is the last: its best partner for the track
                // every variant uses bounds the partner of each variant
                let mut u = std::mem::take(&mut self.scratch);
                u.clear();
                u.extend(self.used.iter().zip(&l.inter[s * w..(s + 1) * w]).map(|(x, y)| x | y));
                let nfrom = if self.same[t + 1] { (s, a + 1) } else { (0, 0) };
                let floor = self.best_total - total - rev;
                let found = self.first_fit(t + 1, &u, nfrom, floor);
                self.scratch = u;
                let Some(q) = found else {
                    // no partner beats the best: at most this train alone
                    if let Some(r) = (a..b).find(|&r| !meets(&l.bits[r * w..(r + 1) * w], &self.used)) {
                        self.pick[t] = Some((s, r));
                        self.leaf(total + rev);
                        self.pick[t] = None;
                    }
                    continue;
                };
                let qs = self.lists[t + 1];
                if q.0 != s && !meets(&qs.bits[q.1 * w..(q.1 + 1) * w], &l.union[s * w..(s + 1) * w]) {
                    // that partner fits every variant: the first variant
                    // that fits the run so far settles this skeleton
                    if let Some(r) = (a..b).find(|&r| !meets(&l.bits[r * w..(r + 1) * w], &self.used)) {
                        self.pick[t] = Some((s, r));
                        self.pick[t + 1] = Some(q);
                        self.leaf(total + rev + qs.srev[q.0]);
                        self.pick[t + 1] = None;
                        self.pick[t] = None;
                    }
                    continue;
                }
            }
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
            }
        }
        // this train runs nothing
        self.go(t + 1, total);
    }
}

/// One train kind's candidates (`Cands`) from the walk's skeletons, ranked
/// by revenue (plus the Mail Contract's $10 per visited stop when `mail`).
fn build_cands(w: &RouterWalk, di: usize, words: usize, mail: bool) -> Cands {
    let val = |s: usize| -> i32 {
        let sk = &w.skels[di][s];
        sk.rev + if mail { 10 * sk.nstops as i32 } else { 0 }
    };
    let mut order: Vec<usize> = (0..w.skels[di].len()).filter(|&s| w.skels[di][s].in_start || w.skels[di][s].in_global).collect();
    order.sort_by(|&a, &b| val(b).cmp(&val(a)).then(w.skels[di][a].reals[0].cmp(&w.skels[di][b].reals[0])));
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
        c.srev.push(val(s));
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
    pub(crate) fn g1846_auto_routes(&self, corp: &str) -> AutoRun {
        let none = AutoRun { routes: Vec::new(), revenue: 0, exact: true };
        let trains: Vec<crate::entities::Train> = self.g1846_route_trains(corp);
        if trains.is_empty() {
            return none;
        }
        let graph = self.g1846_compute(corp).graph;
        let kinds_of = |t: &crate::entities::Train| -> (u32, u32) { self.g1846_train_distance(t) };
        let mut kinds: Vec<(u32, u32)> = trains.iter().map(kinds_of).collect();
        kinds.sort_unstable_by_key(|&(p, v)| (v, p));
        kinds.dedup();
        let max_stops = kinds.iter().map(|k| k.1 as usize).max().unwrap_or(0);
        let n = self.hexes.len();
        let ctx = Ctx { g: self, corp, nbs: self.g1846_neighbors() };
        let nd = kinds.len();
        // the most a route's bonuses can add: the dearest E/W pair and every
        // assignment the corporation carries
        let mut bonus_cap = 0;
        let mut w = RouterWalk {
            ctx,
            out_chains: FxMap::default(),
            all: Vec::new(),
            rc: Vec::new(),
            flat_keys: Vec::new(),
            flat_hexes: Vec::new(),
            key_ids: FxMap::default(),
            max_stops,
            tops: Vec::new(),
            top_base: 0,
            global_base: 0,
            dists: kinds.iter().map(|k| k.1).collect(),
            pays: kinds.iter().map(|k| k.0).collect(),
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
            used: Vec::new(),
            stop_hex: vec![false; n],
            hex_count: vec![0; n],
            bonus_cap: 0,
            hex_bonus_of: vec![0; n],
            stops: Vec::new(),
            chain_stack: Vec::new(),
            base: 0,
            bridged: 0,
            tokened: 0,
            hex_bonus: 0,
            max_stop: 0,
        };
        let mut starts: Vec<Node> = graph.connected_nodes.iter().copied().collect();
        starts.sort();
        let mut max_east = 0;
        let mut max_west = 0;
        let mut assign = 0;
        for &st in &starts {
            let (r, _, _) = w.stop_value(st);
            w.max_stop = w.max_stop.max(r);
            let f = &w.facts[&st];
            max_east = max_east.max(f.east.unwrap_or(0));
            max_west = max_west.max(f.west.unwrap_or(0));
            assign += f.bonus.iter().map(|b| b.1).sum::<i32>();
        }
        // (a route reaches only nodes the graph does: their bonuses bound it)
        bonus_cap += max_east + max_west + assign;
        w.bonus_cap = bonus_cap;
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
                let (rv, br, tk) = w.stop_value(st);
                w.base = rv;
                w.bridged = br;
                w.tokened = tk;
                w.hex_bonus = 0;
                w.stop_hex[st.hex] = true;
                w.stops = vec![st];
                w.chain_stack.clear();
                w.dfs();
                w.stop_hex[st.hex] = false;
                pass_spent += w.steps;
                exhausted |= w.exhausted;
            }
            spent += pass_spent;
        }
        let words = w.key_ids.len() / 64 + 1;
        let per: Vec<Cands> = (0..nd).map(|di| build_cands(&w, di, words, false)).collect();
        let mail = self.g1846_has_mail(corp);
        let per_mail: Vec<Cands> = if mail { (0..nd).map(|di| build_cands(&w, di, words, true)).collect() } else { Vec::new() };
        // combine: one route (or none) per train, no track shared
        let mut order: Vec<usize> = (0..trains.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(kinds_of(&trains[i]).1));
        let slot_di: Vec<usize> =
            order.iter().map(|&i| kinds.iter().position(|&k| k == kinds_of(&trains[i])).unwrap()).collect();
        let slots = slot_di.len();
        let designations: Vec<Option<usize>> = if mail { (0..slots).map(Some).collect() } else { vec![None] };
        let mut best: Option<(i32, Vec<Option<(usize, usize)>>, Option<usize>)> = None;
        let mut budget_left = true;
        for d in designations {
            let lists: Vec<&Cands> =
                (0..slots).map(|t| if Some(t) == d { &per_mail[slot_di[t]] } else { &per[slot_di[t]] }).collect();
            let same: Vec<bool> = (0..slots)
                .map(|t| t > 0 && slot_di[t] == slot_di[t - 1] && Some(t) != d && Some(t - 1) != d)
                .collect();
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
                scratch: Vec::with_capacity(words),
            };
            sr.go(0, 0);
            budget_left &= sr.budget > 0;
            if best.as_ref().map_or(true, |b| sr.best_total > b.0) {
                best = Some((sr.best_total, sr.best_pick.clone(), d));
            }
        }
        let exact = !exhausted && !w.truncated && !w.cache_truncated && budget_left;
        let Some((_, pick, d)) = best else { return none };
        // the routes, each with its own revenue; the Mail Contract's bonus
        // on the longest
        let mut chosen: Vec<(Walked, String, i32, usize)> = Vec::new();
        for (slot, p) in pick.iter().enumerate() {
            let Some((sk, r)) = *p else { continue };
            let c = if Some(slot) == d { &per_mail[slot_di[slot]] } else { &per[slot_di[slot]] };
            let route = c.route[r];
            let train = &trains[order[slot]];
            let (c0, c1) = w.slab[route];
            let chains: Vec<usize> = w.slab_chains[c0 as usize..c1 as usize].iter().map(|&c| c as usize).collect();
            let mut stops = vec![w.all[chains[0]].from];
            stops.extend(chains.iter().map(|&c| w.all[c].to));
            let refs: Vec<&StopFacts> = stops.iter().map(|n| &w.facts[n]).collect();
            let (pay, visit) = kinds_of(train);
            let rev = route_revenue(&refs, pay as usize, visit as usize).unwrap_or(0);
            let _ = sk;
            let ns = stops.len();
            chosen.push((Walked { stops, chains }, train.id.clone(), rev, ns));
        }
        if mail {
            if let Some(l) = (0..chosen.len()).max_by(|&a, &b| (chosen[a].3, &chosen[a].1).cmp(&(chosen[b].3, &chosen[b].1))) {
                chosen[l].2 += 10 * chosen[l].3 as i32;
            }
        }
        let mut routes = Vec::new();
        let mut total = 0;
        for (wk, train, rev, _) in &chosen {
            total += rev;
            routes.push(self.g1846_route_data(&w.ctx, &w.all, wk, train, *rev));
        }
        AutoRun { routes, revenue: total, exact }
    }

    /// A walked route as the 18xx.games route dict (`connections`: each
    /// chain's hexes; `hexes`: the stops' hexes; `nodes`: the stops'
    /// signatures).
    fn g1846_route_data(&self, ctx: &Ctx, all: &[Chain], r: &Walked, train: &str, revenue: i32) -> RouteData {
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
            nodes: r.stops.iter().map(|&n| self.g1846_node_signature(n)).collect(),
        }
    }

    /// Ruby `Node#signature` ("<hex>-<index in tile.nodes>").
    pub(crate) fn g1846_node_signature(&self, n: Node) -> String {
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
    use super::{revenue_for_stops, route_revenue, StopFacts};

    fn stop(rev: i32, tokened: bool) -> StopFacts {
        StopFacts { rev, tokened, ..StopFacts::default() }
    }

    /// A plain train pays every stop; a route needs two stops and a token.
    #[test]
    fn plain_trains_pay_every_stop() {
        let (a, b, c) = (stop(30, true), stop(50, false), stop(40, false));
        assert_eq!(route_revenue(&[&a, &b, &c], 4, 4), Some(120));
        assert_eq!(route_revenue(&[&a, &b, &c], 2, 2), None); // too many stops
        assert_eq!(route_revenue(&[&b, &c], 2, 2), None); // no token
        assert_eq!(route_revenue(&[&a], 2, 2), None); // one stop
    }

    /// An N/M train pays its best N stops, one of them tokened.
    #[test]
    fn nm_trains_pay_their_best_n_with_a_token() {
        let (t, x, y, z) = (stop(10, true), stop(50, false), stop(60, false), stop(70, false));
        // 3/5: the token's 10 must be among the three paid
        assert_eq!(route_revenue(&[&t, &x, &y, &z], 3, 5), Some(10 + 60 + 70));
        let big = stop(80, true);
        assert_eq!(route_revenue(&[&big, &x, &y, &z], 3, 5), Some(80 + 60 + 70));
        assert_eq!(route_revenue(&[&t, &x, &y, &z, &x, &y], 3, 5), None); // six visits
    }

    /// E/W counts only when both ends are paid; each assignment once.
    #[test]
    fn east_west_and_assignments() {
        let mut e = stop(30, false);
        e.east = Some(30);
        let mut w = stop(20, true);
        w.west = Some(50);
        let mid = stop(40, false);
        assert_eq!(revenue_for_stops(&[&e, &mid, &w]), 90 + 80);
        // a 2-of-3 train leaving the east stop unpaid loses the bonus: the best pair is then E + W (130) or
        // W + mid (60): E + W
        assert_eq!(route_revenue(&[&e, &mid, &w], 2, 3), Some(30 + 20 + 80));
        let mut b = stop(30, true);
        b.bonus = vec![("BT", 20)];
        let mut b2 = stop(30, false);
        b2.bonus = vec![("BT", 20)];
        assert_eq!(revenue_for_stops(&[&b, &b2]), 60 + 20);
    }
}
