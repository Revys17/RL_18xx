//! The 1846 stock market (adapted from `g1817::market`): a port of Ruby's
//! `StockMarket` with `OneDimensionalMovement` over MARKET's single row,
//! and the cell types 1846 reads (`SharePrice` TYPE_MAP: `p` par, `c`
//! close — the `0c` cell, where a corporation closes).
//!
//! The shared `core::StockMarket` of a 1846 game is never moved: 1846's
//! moves (the dividend rule, the president-only sale drop, the end-of-SR
//! moves) are the step machine's, on this market. Each cell keeps the
//! corporations on it in arrival order (Ruby `share_price.corporations`),
//! which the operating order's tie-breaks read.

use serde::{Deserialize, Serialize};

/// Ruby `SharePrice` types 1846's market uses (TYPE_MAP).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellType {
    /// `p`
    Par,
    /// `c`
    Close,
}

impl CellType {
    pub fn name(self) -> &'static str {
        match self {
            CellType::Par => "par",
            CellType::Close => "close",
        }
    }
}

/// One market cell (Ruby `SharePrice`): coordinates `[row, column]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cell {
    pub row: usize,
    pub column: usize,
    pub price: i32,
    /// `types` (the first is Ruby's `type`).
    pub types: Vec<CellType>,
    /// The corporations on the cell, in arrival order.
    pub corporations: Vec<String>,
}

impl Cell {
    /// Ruby `SharePrice#type`.
    pub fn kind(&self) -> Option<CellType> {
        self.types.first().copied()
    }
    /// The `0c` cell (a corporation reaching it closes).
    pub fn close(&self) -> bool {
        self.kind() == Some(CellType::Close)
    }
    /// Ruby `normal_movement?` (`type != :liquidation`: every 1846 cell).
    pub fn normal_movement(&self) -> bool {
        true
    }
    /// Ruby `can_par?` (PAR_TYPES: `par`).
    pub fn can_par(&self) -> bool {
        self.kind() == Some(CellType::Par)
    }
    /// Ruby `SharePrice#id` ("price,row,column": what `par` actions and the
    /// views name).
    pub fn id(&self) -> String {
        format!("{},{},{}", self.price, self.row, self.column)
    }
}

/// Ruby `StockMarket` for a 1-D market.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Market {
    /// `market[row][column]` (None for an empty code).
    pub rows: Vec<Vec<Option<Cell>>>,
    /// `par_prices`: the par cells as (row, column), sorted as Ruby sorts
    /// them (`sort_by { [price, column, row] }.reverse!`: highest first).
    pub par_prices: Vec<(usize, usize)>,
}

/// Parse one MARKET code (Ruby `SharePrice.from_code`).
fn parse_code(code: &str, row: usize, column: usize) -> Option<Cell> {
    if code.is_empty() {
        return None;
    }
    let digits: String = code.chars().take_while(|c| c.is_ascii_digit()).collect();
    let price: i32 = if digits.is_empty() { 0 } else { digits.parse().expect("market price") };
    let types = code[digits.len()..]
        .chars()
        .map(|ch| match ch {
            'p' => CellType::Par,
            'c' => CellType::Close,
            other => panic!("1846 market: unknown cell type {other:?} in {code:?}"),
        })
        .collect();
    Some(Cell { row, column, price, types, corporations: Vec::new() })
}

impl Market {
    pub fn new(codes: &[&[&str]]) -> Self {
        let rows: Vec<Vec<Option<Cell>>> = codes
            .iter()
            .enumerate()
            .map(|(r, row)| row.iter().enumerate().map(|(c, code)| parse_code(code, r, c)).collect())
            .collect();
        let mut par_prices: Vec<(usize, usize, i32)> = rows
            .iter()
            .flatten()
            .flatten()
            .filter(|cell| cell.can_par())
            .map(|cell| (cell.row, cell.column, cell.price))
            .collect();
        // sort_by! { [price, column, row] }.reverse!
        par_prices.sort_by_key(|&(r, c, p)| (p, c, r));
        par_prices.reverse();
        Market { rows, par_prices: par_prices.into_iter().map(|(r, c, _)| (r, c)).collect() }
    }

    pub fn cell(&self, at: (usize, usize)) -> Option<&Cell> {
        self.rows.get(at.0)?.get(at.1)?.as_ref()
    }

    fn cell_mut(&mut self, at: (usize, usize)) -> Option<&mut Cell> {
        self.rows.get_mut(at.0)?.get_mut(at.1)?.as_mut()
    }

    /// Every cell, row by row.
    pub fn cells(&self) -> impl Iterator<Item = &Cell> {
        self.rows.iter().flatten().flatten()
    }

    /// The first cell whose price is `price` (row order, then column).
    pub fn find_price(&self, price: i32) -> Option<(usize, usize)> {
        self.cells().find(|c| c.price == price).map(|c| (c.row, c.column))
    }

    /// OneDimensionalMovement#left.
    pub fn left(&self, at: (usize, usize)) -> (usize, usize) {
        (at.0, at.1.saturating_sub(1))
    }

    /// OneDimensionalMovement#right.
    pub fn right(&self, at: (usize, usize)) -> (usize, usize) {
        let len = self.rows.get(at.0).map_or(0, |r| r.len());
        if at.1 + 1 < len {
            (at.0, at.1 + 1)
        } else {
            at
        }
    }

    /// Ruby `StockMarket#move`: from `from` (None for a corporation with no
    /// price yet) to `to`. Nothing happens if `to` has no cell or equals
    /// `from`, or — unless `force` — if `to` is not a normal-movement cell
    /// (none in 1846). Returns where the corporation is afterwards.
    pub fn move_corp(
        &mut self,
        corp: &str,
        from: Option<(usize, usize)>,
        to: (usize, usize),
        force: bool,
    ) -> Option<(usize, usize)> {
        let Some(cell) = self.cell(to) else { return from };
        if Some(to) == from {
            return from;
        }
        if !force && !cell.normal_movement() {
            return from;
        }
        if let Some(f) = from {
            if let Some(c) = self.cell_mut(f) {
                c.corporations.retain(|s| s != corp);
            }
        }
        if let Some(c) = self.cell_mut(to) {
            c.corporations.push(corp.to_string());
        }
        Some(to)
    }

    /// Take a corporation off its cell (Ruby `share_price.corporations.delete`,
    /// as `reset_corporation` does).
    pub fn remove_corp(&mut self, corp: &str, at: (usize, usize)) {
        if let Some(c) = self.cell_mut(at) {
            c.corporations.retain(|s| s != corp);
        }
    }

    /// The corporation's place in its cell's arrival order
    /// (`sp.corporations.find_index(self) || 0`).
    pub fn arrival_index(&self, corp: &str, at: (usize, usize)) -> usize {
        self.cell(at).and_then(|c| c.corporations.iter().position(|s| s == corp)).unwrap_or(0)
    }
}
