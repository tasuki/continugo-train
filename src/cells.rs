//! Non-overlapping nearest-sample cells on the coarse raster. No game rules.
use continugo_rules::{Action, COORD_RANGE};

#[derive(Clone, Copy)]
pub struct Partition {
    width: usize,
    centered: Option<crate::features::schema8::Grid>,
}

impl Partition {
    pub fn new(width: usize, schema: u32) -> Self {
        Self {
            width,
            centered: (schema == crate::features::schema8::VERSION)
                .then(|| crate::features::schema8::Grid::from_width(width)),
        }
    }

    pub fn axis_cell(self, coordinate: usize) -> usize {
        self.centered.map_or_else(
            || (coordinate * (self.width - 1) + 499) / 999,
            |grid| grid.axis_cell(coordinate),
        )
    }

    pub fn axis_coordinates(self, cell: usize) -> std::ops::Range<usize> {
        if let Some(grid) = self.centered {
            return grid.axis_coordinates(cell);
        }
        let end = |i: usize| {
            (i * 999)
                .saturating_sub(499)
                .div_ceil(self.width - 1)
                .min(1000)
        };
        end(cell)..end(cell + 1)
    }

    pub fn cell(self, action: u32) -> usize {
        let action = action as usize;
        self.axis_cell(action % 1000) + self.width * self.axis_cell(action / 1000)
    }

    pub fn bounds(self) -> Vec<f64> {
        self.centered.map_or_else(
            || crate::targets::raster_bounds(self.width),
            |grid| grid.edges(),
        )
    }

    /// Each selected cell contributes every integer coordinate, exactly once.
    pub fn actions(self, cells: &[usize]) -> Vec<Action> {
        let mut selected = cells.to_vec();
        selected.sort_unstable();
        selected.dedup();
        let mut result = Vec::new();
        for cell in selected {
            assert!(cell < self.width * self.width);
            let xs = self.axis_coordinates(cell % self.width);
            for y in self.axis_coordinates(cell / self.width) {
                for x in xs.clone() {
                    result.push(Action::from_index((x + COORD_RANGE as usize * y) as u32).unwrap());
                }
            }
        }
        result
    }
}

pub fn cell(action: u32, resolution: usize) -> usize {
    Partition::new(resolution, 7).cell(action)
}

/// Each selected cell contributes every integer coordinate, exactly once.
/// Sorting cells also makes target extraction and inference deterministic.
pub fn actions(cells: &[usize], resolution: usize) -> Vec<Action> {
    assert!(resolution >= 2);
    Partition::new(resolution, 7).actions(cells)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partition_covers_every_coordinate_once_including_edges() {
        for resolution in [2, 38, 54, 78] {
            let mut ids: Vec<_> = actions(
                &(0..resolution * resolution).collect::<Vec<_>>(),
                resolution,
            )
            .iter()
            .map(|a| a.index())
            .collect();
            ids.sort_unstable();
            assert_eq!(ids, (0..1_000_000).collect::<Vec<_>>());
            assert_eq!(cell(0, resolution), 0);
            assert_eq!(cell(999_999, resolution), resolution * resolution - 1);
            for c in [0, resolution + 1, resolution * resolution - 1] {
                let selected = actions(&[c, c], resolution);
                assert!(!selected.is_empty());
                assert!(selected.iter().all(|a| cell(a.index(), resolution) == c));
            }
        }
    }
}
