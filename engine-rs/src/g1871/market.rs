//! The 1871 stock market: a port of Ruby's `StockMarket` with
//! `TwoDimensionalMovement` over market.rb's seven jagged rows, and the cell
//! types 1871's codes use (`SharePrice` TYPE_MAP): `p` par (80, "until 5H"),
//! `x` par_1 (74, "until 3+"), `z` par_2 (65, "until 7"), `w` par_3 (58), `B`
//! pays_bonus (the 400 cell: a company there that would move right pays $40
//! more per share instead).
//!
//! The shared `core::StockMarket` of a 1871 game is never moved: 1871's moves
//! are the step machine's, on this market. Each cell keeps the corporations on
//! it in arrival order (Ruby `share_price.corporations`), which the operating
//! order's tie-breaks read. `@par_prices` keeps Ruby's order (by price, then
//! column, then row, reversed), from which the `remove_smv_*` events delete.
//!
//! The moves themselves (right / left at a row's ends, down by block, up when
//! sold out) come with the stock round and operating round stages; the
//! foundation places ML and SL at their fixed cells (92 and 86).

use serde::{Deserialize, Serialize};

/// Ruby `SharePrice` types 1871's market uses (TYPE_MAP).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellType {
    /// `p`
    Par,
    /// `x`
    Par1,
    /// `z`
    Par2,
    /// `w`
    Par3,
    /// `B`
    PaysBonus,
}

impl CellType {
    pub fn from_char(c: char) -> Option<CellType> {
        match c {
            'p' => Some(CellType::Par),
            'x' => Some(CellType::Par1),
            'z' => Some(CellType::Par2),
            'w' => Some(CellType::Par3),
            'B' => Some(CellType::PaysBonus),
            _ => None,
        }
    }
    /// Ruby's type name (`SharePrice::TYPE_MAP`).
    pub fn name(self) -> &'static str {
        match self {
            CellType::Par => "par",
            CellType::Par1 => "par_1",
            CellType::Par2 => "par_2",
            CellType::Par3 => "par_3",
            CellType::PaysBonus => "pays_bonus",
        }
    }
    /// `SharePrice::PAR_TYPES` (par, par_overlap, par_1, par_2, par_3).
    pub fn is_par(self) -> bool {
        matches!(self, CellType::Par | CellType::Par1 | CellType::Par2 | CellType::Par3)
    }
}

/// One market cell (Ruby `SharePrice`): coordinates `[row, column]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cell {
    pub row: usize,
    pub column: usize,
    pub price: i32,
    /// `types` (the first is Ruby's `type`); `remove_par!` drops the par types.
    pub types: Vec<CellType>,
    /// The corporations on the cell, in arrival order.
    pub corporations: Vec<String>,
}

impl Cell {
    /// Ruby `SharePrice#type`.
    pub fn kind(&self) -> Option<CellType> {
        self.types.first().copied()
    }
    /// Ruby `can_par?` (`PAR_TYPES.include?(@type)`).
    pub fn can_par(&self) -> bool {
        self.kind().map_or(false, CellType::is_par)
    }
    /// Ruby `SharePrice#id`: "price,row,column" (what a split's `choose`
    /// names).
    pub fn id(&self) -> String {
        format!("{},{},{}", self.price, self.row, self.column)
    }
}

/// The market (Ruby `StockMarket`): the grid, and `@par_prices` in Ruby's
/// order.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Market {
    pub rows: Vec<Vec<Option<Cell>>>,
    /// `@par_prices`: (row, column), sorted by `[price, column, row]` and
    /// reversed, as `StockMarket#initialize` sorts them.
    pub par_prices: Vec<(usize, usize)>,
}

impl Market {
    /// `StockMarket.new(MARKET, ...)` (`SharePrice.from_code`).
    pub fn new(codes: &[&[&str]]) -> Market {
        let mut rows = Vec::new();
        let mut par_prices = Vec::new();
        for (r, row) in codes.iter().enumerate() {
            let mut out = Vec::new();
            for (c, code) in row.iter().enumerate() {
                if code.is_empty() {
                    out.push(None);
                    continue;
                }
                let digits: String = code.chars().take_while(|ch| ch.is_ascii_digit()).collect();
                let price: i32 = digits.parse().unwrap_or(0);
                let types: Vec<CellType> = code[digits.len()..].chars().filter_map(CellType::from_char).collect();
                let cell = Cell { row: r, column: c, price, types, corporations: Vec::new() };
                if cell.can_par() {
                    par_prices.push((r, c, price));
                }
                out.push(Some(cell));
            }
            rows.push(out);
        }
        // `@par_prices.sort_by! { [p.price, c, r] }.reverse!`
        par_prices.sort_by_key(|&(r, c, p)| (p, c, r));
        par_prices.reverse();
        Market { rows, par_prices: par_prices.into_iter().map(|(r, c, _)| (r, c)).collect() }
    }

    pub fn cell(&self, at: (usize, usize)) -> Option<&Cell> {
        self.rows.get(at.0)?.get(at.1)?.as_ref()
    }
    pub fn cell_mut(&mut self, at: (usize, usize)) -> Option<&mut Cell> {
        self.rows.get_mut(at.0)?.get_mut(at.1)?.as_mut()
    }

    /// `share_price.corporations << corp`.
    pub fn arrive(&mut self, corp: &str, at: (usize, usize)) {
        if let Some(c) = self.cell_mut(at) {
            c.corporations.push(corp.to_string());
        }
    }

    /// `share_price.corporations.delete(corp)`.
    pub fn leave(&mut self, corp: &str, at: (usize, usize)) {
        if let Some(c) = self.cell_mut(at) {
            c.corporations.retain(|x| x != corp);
        }
    }

    /// The corporation's place in its cell's stack (arrival order).
    pub fn arrival_index(&self, corp: &str, at: (usize, usize)) -> Option<usize> {
        self.cell(at)?.corporations.iter().position(|c| c == corp)
    }

    /// `StockMarket#remove_par!(price)`: out of `@par_prices`, and the cell's
    /// par types dropped (`SharePrice#remove_par!`).
    pub fn remove_par(&mut self, at: (usize, usize)) {
        self.par_prices.retain(|&p| p != at);
        if let Some(c) = self.cell_mut(at) {
            c.types.retain(|t| !t.is_par());
        }
    }

    /// The cell with Ruby id "price,row,column", if any.
    pub fn by_id(&self, id: &str) -> Option<(usize, usize)> {
        let mut it = id.split(',');
        let _price = it.next()?;
        let r: usize = it.next()?.trim().parse().ok()?;
        let c: usize = it.next()?.trim().parse().ok()?;
        self.cell((r, c)).map(|_| (r, c))
    }
}
