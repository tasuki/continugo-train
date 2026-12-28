//! Schema-8 cell-centered geometry and directional border ramps.

use super::{CoarseProfile, FeatureExtractor, history};
use continugo_rules::{Board, COORD_RANGE, Game};

pub const VERSION: u32 = 8;
const EXTENT: usize = COORD_RANGE as usize;

pub(super) fn build<const PROFILE: bool>(
    game: &Game,
    density: usize,
    retain_geometry: bool,
) -> Result<(FeatureExtractor<'_>, CoarseProfile), String> {
    let (mut extractor, mut profile) =
        FeatureExtractor::build_base::<PROFILE>(game, density, VERSION, retain_geometry)?;
    history::insert::<PROFILE>(&mut extractor, &mut profile);
    Ok((extractor, profile))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Grid {
    width: usize,
}

impl Grid {
    /// A width of 4N at density four, with nested 2N and N grids.
    pub fn new(board: Board, density: usize) -> Result<Self, String> {
        let width = (board.size() as usize)
            .checked_mul(density)
            .filter(|w| (2..=2048).contains(w))
            .ok_or("cell-centered width must be in 2..=2048")?;
        Ok(Self::from_width(width))
    }

    pub(crate) fn from_width(width: usize) -> Self {
        assert!((2..=2048).contains(&width));
        Self { width }
    }

    pub fn width(self) -> usize {
        self.width
    }

    /// Uniform control volumes on the physical board, for features and labels.
    pub fn edges(self) -> Vec<f64> {
        (0..=self.width)
            .map(|i| (i * EXTENT) as f64 / self.width as f64)
            .collect()
    }

    /// One axis in cell-center units. Cell centers map to 0, 1, …, W−1.
    pub fn fractional_index(self, coordinate: f64) -> f64 {
        coordinate * self.width as f64 / EXTENT as f64 - 0.5
    }

    /// One axis for grid_sample with align_corners=false.
    pub fn normalized_coordinate(self, coordinate: f64) -> f64 {
        2.0 * coordinate / EXTENT as f64 - 1.0
    }

    /// Assign an integer coordinate to the containing half-open cell. At an
    /// internal boundary the cell on the increasing-coordinate side wins.
    pub fn axis_cell(self, coordinate: usize) -> usize {
        assert!(coordinate < EXTENT);
        coordinate * self.width / EXTENT
    }

    /// Integer coordinates belonging to a cell, inverse of `axis_cell`.
    pub fn axis_coordinates(self, cell: usize) -> std::ops::Range<usize> {
        assert!(cell < self.width);
        let end = |i: usize| (i * EXTENT).div_ceil(self.width);
        end(cell)..end(cell + 1)
    }

    /// Directional coarse ramps in left/right/top/bottom order.
    pub fn coarse_borders(self, x: usize, y: usize) -> [f32; 4] {
        assert!(x < self.width && y < self.width);
        self.borders(x as f64, y as f64)
    }

    /// Same ramps evaluated in fractional cell-center coordinates.
    pub fn exact_borders(self, x: f64, y: f64) -> [f32; 4] {
        self.borders(self.fractional_index(x), self.fractional_index(y))
    }

    fn borders(self, x: f64, y: f64) -> [f32; 4] {
        let last = (self.width - 1) as f64;
        [x, last - x, y, last - y].map(|distance| (distance / 40.0).clamp(0.0, 1.0) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [i32; 6] = [9, 11, 13, 15, 17, 19];

    #[test]
    fn full_half_and_quarter_grids_have_nested_uniform_edges() {
        for size in SIZES {
            let board = Board::new(size).unwrap();
            let full = Grid::new(board, 4).unwrap();
            assert_eq!(full.width(), 4 * size as usize);
            let edges = full.edges();
            assert_eq!(edges[0], 0.0);
            assert_eq!(edges[full.width()], EXTENT as f64);
            for i in 0..full.width() {
                assert!(
                    (edges[i + 1] - edges[i] - EXTENT as f64 / full.width() as f64).abs() < 1e-12
                );
            }
            for density in [1, 2] {
                let other = Grid::new(board, density).unwrap().edges();
                assert_eq!(
                    other,
                    edges
                        .iter()
                        .step_by(4 / density)
                        .copied()
                        .collect::<Vec<_>>()
                );
            }
        }
        let board = Board::new(9).unwrap();
        assert!(Grid::new(board, 0).is_err());
        assert!(Grid::new(board, 2048).is_err());
        assert!(Grid::new(board, usize::MAX).is_err());
    }

    #[test]
    fn policy_coordinates_partition_actions_and_match_sampling() {
        for size in SIZES {
            for density in [1, 2, 4] {
                let grid = Grid::new(Board::new(size).unwrap(), density).unwrap();
                let edges = grid.edges();
                let mut next = 0;
                for i in 0..grid.width() {
                    let coordinates = grid.axis_coordinates(i);
                    assert_eq!(coordinates.start, next);
                    next = coordinates.end;
                    for c in coordinates {
                        assert_eq!(grid.axis_cell(c), i);
                        assert!(edges[i] <= c as f64 && (c as f64) < edges[i + 1]);
                        let coordinate = c as f64;
                        let normalized = grid.normalized_coordinate(coordinate);
                        let sampled_index = (normalized + 1.0) * grid.width() as f64 / 2.0 - 0.5;
                        assert!((sampled_index - grid.fractional_index(coordinate)).abs() < 1e-12);
                    }
                }
                assert_eq!(next, EXTENT);
            }
        }
    }

    #[test]
    fn exact_ramps_match_coarse_ramps_at_cell_centers() {
        for size in SIZES {
            let grid = Grid::new(Board::new(size).unwrap(), 4).unwrap();
            let edges = grid.edges();
            let center = |i: usize| (edges[i] + edges[i + 1]) / 2.0;
            for x in 0..grid.width() {
                let y = grid.width() - 1 - x;
                let exact = grid.exact_borders(center(x), center(y));
                let coarse = grid.coarse_borders(x, y);
                for (a, b) in exact.into_iter().zip(coarse) {
                    assert!((a - b).abs() < 1e-7);
                }
            }
        }
        let grid = Grid::new(Board::new(19).unwrap(), 4).unwrap();
        assert_eq!(grid.coarse_borders(0, 3), [0.0, 1.0, 0.075, 1.0]);
        assert_eq!(grid.coarse_borders(40, 74), [1.0, 0.875, 1.0, 0.025]);
        assert_eq!(grid.exact_borders(0.0, 0.0), [0.0, 1.0, 0.0, 1.0]);
        let x = 1.75 * EXTENT as f64 / grid.width() as f64;
        assert_eq!(grid.exact_borders(x, 0.0)[0], 0.03125);
    }

    #[test]
    fn physical_reflection_swaps_ramps_but_needs_a_boundary_tie_policy() {
        let grid = Grid::new(Board::new(9).unwrap(), 4).unwrap();
        for x in 1..EXTENT {
            let [left, right, top, bottom] = grid.exact_borders(x as f64, 250.0);
            assert_eq!(
                grid.exact_borders((EXTENT - x) as f64, 250.0),
                [right, left, top, bottom]
            );
            if (x * grid.width()) % EXTENT != 0 {
                assert_eq!(
                    grid.axis_cell(EXTENT - x),
                    grid.width() - 1 - grid.axis_cell(x)
                );
            }
        }
        assert_eq!(grid.axis_cell(500), 18); // Self-reflecting coordinate, between cells 17 and 18.
    }
}
