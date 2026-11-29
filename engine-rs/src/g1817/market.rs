//! The 1817 stock market: a port of Ruby's `StockMarket` with
//! `OneDimensionalMovement` over MARKET's single row, and the cell types
//! 1817 reads (`SharePrice` TYPE_MAP: `p` par, `s` safe_par, `a`
//! acquisition, `l` liquidation).
//!
//! The shared `core::StockMarket` of a 1817 game is never moved: its
//! `MarketZone` has no liquidation / acquisition cells, and 1817's moves
//! (no move on sale, the loan moves, the forced move to the liquidation
//! cell, `normal_movement?`) are Ruby's here. Each cell keeps the
//! corporations on it in arrival order (Ruby `share_price.corporations`),
//! which the operating order's third tie-break reads.

use serde::{Deserialize, Serialize};

/// Ruby `SharePrice` types 1817's market uses (TYPE_MAP).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellType {
    /// `p`
    Par,
    /// `s`
    SafePar,
    /// `a`
    Acquisition,
    /// `l`
    Liquidation,
}

impl CellType {
    pub fn name(self) -> &'static str {
        match self {
            CellType::Par => "par",
            CellType::SafePar => "safe_par",
            CellType::Acquisition => "acquisition",
            CellType::Liquidation => "liquidation",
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
    pub fn liquidation(&self) -> bool {
        self.kind() == Some(CellType::Liquidation)
    }
    pub fn acquisition(&self) -> bool {
        self.kind() == Some(CellType::Acquisition)
    }
    /// Ruby `normal_movement?` (anything but the liquidation cell).
    pub fn normal_movement(&self) -> bool {
        self.kind() != Some(CellType::Liquidation)
    }
    /// Ruby `can_par?` (PAR_TYPES: 1817 has `par` only).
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
            's' => CellType::SafePar,
            'a' => CellType::Acquisition,
            'l' => CellType::Liquidation,
            other => panic!("1817 market: unknown cell type {other:?} in {code:?}"),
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
    /// (the liquidation cell). Returns where the corporation is afterwards.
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
