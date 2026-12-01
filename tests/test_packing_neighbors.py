import unittest

import numpy as np

from comprehensive_gen_hopefully_faster import (
    DynamicArray,
    find_first_valid_2d,
    find_first_valid_3d,
)


class PackingNeighborTests(unittest.TestCase):
    def check_grid_matches_full_scan(self, dim, seed):
        rng = np.random.default_rng(seed)
        n_cells = 10
        cell_size = 0.1
        grid = ([[[] for _ in range(n_cells)] for _ in range(n_cells)]
                if dim == 2 else
                [[[[] for _ in range(n_cells)] for _ in range(n_cells)]
                 for _ in range(n_cells)])
        placed = DynamicArray(dim + 1, initial=2)
        for _ in range(30):
            center = rng.uniform(0.0, 1.0, dim)
            radius = rng.uniform(0.02, 0.18)
            index = len(placed)
            placed.append([*center, radius])
            cell = tuple(np.minimum((center / cell_size).astype(int), n_cells - 1))
            if dim == 2:
                grid[cell[0]][cell[1]].append(index)
            else:
                grid[cell[0]][cell[1]][cell[2]].append(index)

        for _ in range(100):
            candidates = rng.uniform(0.0, 1.0, (8, dim))
            radius = rng.uniform(0.01, 0.08)
            if dim == 2:
                args = (candidates[:, 0], candidates[:, 1], radius, placed.arr)
                expected = find_first_valid_2d(*args, factor=0.999)
                actual = find_first_valid_2d(
                    *args, factor=0.999, grid=grid, cell_size=cell_size,
                    n_cells=n_cells, max_existing_radius=placed.max_radius)
            else:
                args = (*[candidates[:, i] for i in range(3)], radius, placed.arr)
                expected = find_first_valid_3d(*args, factor=0.98)
                actual = find_first_valid_3d(
                    *args, factor=0.98, grid=grid, cell_size=cell_size,
                    n_cells=n_cells, max_existing_radius=placed.max_radius)
            self.assertEqual(actual, expected)

    def test_2d_grid_matches_full_scan(self):
        self.check_grid_matches_full_scan(2, 101)

    def test_3d_grid_matches_full_scan(self):
        self.check_grid_matches_full_scan(3, 102)

    def test_large_prior_sphere_in_distant_cell(self):
        for dim in (2, 3):
            with self.subTest(dim=dim):
                n_cells = 10
                grid = ([[[] for _ in range(n_cells)] for _ in range(n_cells)]
                        if dim == 2 else
                        [[[[] for _ in range(n_cells)] for _ in range(n_cells)]
                         for _ in range(n_cells)])
                placed = DynamicArray(dim + 1, initial=1)
                placed.append([0.09] * dim + [0.25])
                if dim == 2:
                    grid[0][0].append(0)
                    self.assertIsNone(find_first_valid_2d(
                        np.array([0.31]), np.array([0.09]), 0.02, placed.arr,
                        grid=grid, cell_size=0.1, n_cells=n_cells,
                        max_existing_radius=placed.max_radius))
                else:
                    grid[0][0][0].append(0)
                    self.assertIsNone(find_first_valid_3d(
                        np.array([0.31]), np.array([0.09]), np.array([0.09]),
                        0.02, placed.arr, grid=grid, cell_size=0.1,
                        n_cells=n_cells, max_existing_radius=placed.max_radius))


if __name__ == "__main__":
    unittest.main()
