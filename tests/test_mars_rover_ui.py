"""Headless verification tests for mars_rover_ui.py on the main branch.

Run from the repository root:
    python tests/test_mars_rover_ui.py
    python -m pytest tests/test_mars_rover_ui.py -v

All data are synthetic. No Tk window, NASA download, or DTM is needed.
Requires the project's normal Python dependencies (NumPy, affine, Tkinter).
"""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace, MethodType
from unittest.mock import Mock

import numpy as np
from affine import Affine

# Allow direct execution from the tests directory as well as pytest.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_rover_ui as ui
from traversability import TraversabilityModel


def make_terrain(rows=5, cols=5):
    """Create a flat 2 m grid, with north-up coordinates and no raster file."""
    return SimpleNamespace(
        elev=np.zeros((rows, cols), dtype=float),
        slope_deg=np.zeros((rows, cols), dtype=float),
        cell_size=2.0,
        transform=Affine(2, 0, 0, 0, -2, 2 * rows),
    )


def selection_state(a, b):
    """Supply only the state needed by the real UI validation method."""
    state = SimpleNamespace(_selected_points=lambda: (a, b))
    state._valid_selection = MethodType(ui.MarsRoverUI._valid_selection, state)
    return state


class TestMarsRoverUI(unittest.TestCase):
    def test_01_selection_distance_limits(self):
        """Accept distinct points within 500 m, with no minimum distance."""
        a = ui.RoverPoint('A', 0, 0)
        for distance, expected in [(0.01, True), (50, True), (500, True), (501, False)]:
            with self.subTest(distance=distance):
                b = ui.RoverPoint('B', distance, 0)
                valid, actual = selection_state(a, b)._valid_selection()
                self.assertEqual(valid, expected)
                self.assertAlmostEqual(actual, distance)
        # Verify the distance is Euclidean, not just the x separation.
        self.assertEqual(selection_state(a, ui.RoverPoint('B', 300, 400))._valid_selection(),
                         (True, 500.0))

    def test_02_incomplete_or_duplicate_selection(self):
        """Reject a missing endpoint or the same named point twice."""
        a = ui.RoverPoint('A', 10, 20)
        for start, end in [(None, None), (a, None), (None, a), (a, a)]:
            with self.subTest(start=start, end=end):
                self.assertFalse(selection_state(start, end)._valid_selection()[0])

    def test_03_button_states(self):
        """Calculate is enabled only with a valid selection and loaded terrain."""
        state = selection_state(ui.RoverPoint('A', 0, 0), ui.RoverPoint('B', 100, 0))
        state.calculate_button = Mock()
        state.energy_button = Mock()
        state.routes = {}
        for terrain, loading, calculating, expected in [
            (object(), False, False, 'normal'),
            (None, False, False, 'disabled'),
            (object(), True, False, 'disabled'),
            (object(), False, True, 'disabled'),
        ]:
            with self.subTest(loading=loading, calculating=calculating, expected=expected):
                state.terrain, state.loading, state.calculating = terrain, loading, calculating
                ui.MarsRoverUI._update_button(state)
                state.calculate_button.configure.assert_called_with(state=expected)
                state.energy_button.configure.assert_called_with(state='disabled')
        # A graph becomes available when a route has valid energy data.
        state.routes = {ui.FASTEST: ui.RouteDisplay(
            ui.FASTEST, ((0, 0), (2, 0)), 2, 10, 3600, 'synthetic',
            energy_profile=(ui.EnergySample(0, 0, 0, 0),
                            ui.EnergySample(2, 3600, 3600, 2)))}
        ui.MarsRoverUI._update_button(state)
        state.energy_button.configure.assert_called_with(state='normal')

    def test_04_track_distance_and_interpolation(self):
        """Measure distance along a bent track and interpolate along its segments."""
        line = [(0, 0), (30, 40), (80, 40)]
        cumulative = ui.cumulative_distances(line)
        self.assertEqual(cumulative, [0.0, 50.0, 100.0])
        self.assertEqual(ui.interpolate_at(line, cumulative, 25), (15.0, 20.0))
        self.assertEqual(ui.interpolate_at(line, cumulative, 75), (55.0, 40.0))

    def test_05_recorded_marker_spacing(self):
        """A 200 m track has five markers at 50 m intervals, including both ends."""
        points = ui.sample_recorded_track([(0, 0), (200, 0)])
        self.assertEqual(len(points), 5)
        self.assertEqual([p.along_m for p in points], [0, 50, 100, 150, 200])
        self.assertEqual([(p.x_m, p.y_m) for p in points],
                         [(0, 0), (50, 0), (100, 0), (150, 0), (200, 0)])

    def test_06_recorded_subpath(self):
        """Extract only the selected section of a track, including reverse order."""
        line = [(0, 0), (100, 0), (100, 100)]
        expected = [(25, 0), (100, 0), (100, 25)]
        self.assertEqual(ui.recorded_subpath(line, 25, 125), expected)
        self.assertEqual(ui.recorded_subpath(line, 125, 25), expected[::-1])
        with self.assertRaises(ValueError):
            ui.recorded_subpath(line, 0, 201)

    def test_07_nasa_track_gaps(self):
        """Join connected GeoJSON lines but do not bridge a gap in recorded data."""
        data = {'type': 'FeatureCollection', 'features': [
            {'geometry': {'type': 'LineString', 'coordinates': [[0, 0], [.001, 0]]}},
            {'geometry': {'type': 'MultiLineString', 'coordinates': [
                [[.001, 0], [.002, 0]], [[.01, 0], [.011, 0]]]}},
        ]}
        parts = ui.parse_nasa_traverse(data)
        self.assertEqual(parts, [[(0, 0), (.001, 0), (.002, 0)],
                                 [(.01, 0), (.011, 0)]])

    def test_08_coordinate_conversion(self):
        """World coordinates convert to pixels and back without changing location."""
        state = SimpleNamespace(center_xy=(100, 200), meters_per_pixel=2,
                                _canvas_size=lambda: (800, 600))
        pixel = ui.MarsRoverUI._world_to_pixel(state, 120, 240)
        self.assertEqual(pixel, (410.0, 280.0))
        self.assertEqual(ui.MarsRoverUI._pixel_to_world(state, *pixel), (120, 240))

    def test_09_zoom_preserves_cursor_location(self):
        """Zooming around the cursor keeps its corresponding world point fixed."""
        state = SimpleNamespace(center_xy=(100, 200), meters_per_pixel=2,
                                _canvas_size=lambda: (800, 600),
                                MIN_METERS_PER_PIXEL=.01, MAX_METERS_PER_PIXEL=100,
                                _schedule_redraw=Mock())
        state._pixel_to_world = MethodType(ui.MarsRoverUI._pixel_to_world, state)
        before = state._pixel_to_world(600, 100)
        ui.MarsRoverUI._zoom_at(state, .5, 600, 100)
        self.assertAlmostEqual(state.meters_per_pixel, 1)
        self.assertEqual(state._pixel_to_world(600, 100), before)
        state._schedule_redraw.assert_called_once()

    def test_10_energy_profile(self):
        """Graph data sums individual movement distances and energies exactly."""
        moves = [SimpleNamespace(distance_m=2, energy_j=3600, passable=True),
                 SimpleNamespace(distance_m=3, energy_j=7200, passable=True)]
        profile = ui.profile_from_moves(moves)
        self.assertEqual([p.distance_m for p in profile], [0, 2, 5])
        self.assertEqual([p.cumulative_energy_j for p in profile], [0, 3600, 10800])
        self.assertEqual([p.move_energy_j for p in profile], [0, 3600, 7200])
        route = ui.RouteDisplay(ui.FASTEST, (), 5, 10, 10800, 'synthetic')
        self.assertAlmostEqual(route.energy_wh, 3)

    def test_11_invalid_energy_profile(self):
        """Invalid or impassable movements must not produce misleading graph data."""
        for d, e, passable in [(0, 10, True), (2, -1, True), (2, float('nan'), True),
                               (2, 10, False)]:
            with self.subTest(distance=d, energy=e, passable=passable):
                self.assertEqual(ui.profile_from_moves([
                    SimpleNamespace(distance_m=d, energy_j=e, passable=passable)]), ())

    def test_12_grid_coordinates_and_snapping(self):
        """Convert cells to map centers and snap a blocked selection to a safe tile."""
        terrain = make_terrain()
        self.assertEqual(ui.cell_xy(terrain, [(2, 1), (2, 2), (2, 3)]),
                         ((3.0, 5.0), (5.0, 5.0), (7.0, 5.0)))
        line = [(3, 5), (7, 5)]
        self.assertEqual(ui.route_cells_near_recorded_line(terrain, line),
                         [(2, 1), (2, 2), (2, 3)])
        terrain.slope_deg[2, 2] = 20
        model = TraversabilityModel(terrain)
        cell, offset = ui.nearest_passable(model, terrain, (5, 5))
        self.assertTrue(model.evaluate_tile(*cell).passable)
        self.assertNotEqual(cell, (2, 2))
        self.assertAlmostEqual(offset, 2)
        with self.assertRaises(ValueError):
            ui.nearest_passable(model, terrain, (5, 5), max_offset_m=1)

    def test_13_route_calculation_integration(self):
        """Real optimizer and traversability results reach all three UI displays."""
        terrain = make_terrain()
        a = ui.RoverPoint('A', 1, 5, along_m=0)
        b = ui.RoverPoint('B', 9, 5, along_m=8)
        routes = ui.calculate_real_routes(terrain, [(1, 5), (9, 5)], a, b)
        self.assertEqual(set(routes), {ui.ACTUAL, ui.FASTEST, ui.LOWEST})
        expected = TraversabilityModel(terrain).evaluate_path([(2, c) for c in range(5)])
        self.assertTrue(expected.passable)
        for name in (ui.ACTUAL, ui.FASTEST, ui.LOWEST):
            with self.subTest(route=name):
                route = routes[name]
                self.assertAlmostEqual(route.distance_m, 8)
                self.assertAlmostEqual(route.time_s, 8 * 3600 / 110)
                self.assertAlmostEqual(route.energy_j, expected.energy_j)
                self.assertEqual(route.coordinates[0], (1, 5))
                self.assertEqual(route.coordinates[-1], (9, 5))
                self.assertAlmostEqual(route.energy_profile[-1].cumulative_energy_j,
                                       route.energy_j)

    def test_14_unavailable_recorded_route(self):
        """Separate NASA segments do not create a fictional recorded connection."""
        terrain = make_terrain()
        a = ui.RoverPoint('A', 1, 5, along_m=0, segment_id=0)
        b = ui.RoverPoint('B', 9, 5, along_m=0, segment_id=1)
        routes = ui.calculate_real_routes(terrain, [(1, 5), (9, 5)], a, b)
        actual = routes[ui.ACTUAL]
        self.assertEqual(actual.coordinates, ())
        self.assertIsNone(actual.time_s)
        self.assertIsNone(actual.energy_j)
        for name in (ui.FASTEST, ui.LOWEST):
            self.assertAlmostEqual(routes[name].distance_m, 8)

    def test_15_blocked_route_handling(self):
        """A full unsafe wall preserves the recorded geometry but returns no estimates."""
        terrain = make_terrain()
        terrain.slope_deg[:, 2] = 20
        a = ui.RoverPoint('A', 1, 5, along_m=0)
        b = ui.RoverPoint('B', 9, 5, along_m=8)
        routes = ui.calculate_real_routes(terrain, [(1, 5), (9, 5)], a, b)
        self.assertEqual(routes[ui.ACTUAL].coordinates, ((1, 5), (9, 5)))
        for name in (ui.ACTUAL, ui.FASTEST, ui.LOWEST):
            with self.subTest(route=name):
                self.assertIsNone(routes[name].time_s)
                self.assertIsNone(routes[name].energy_j)
                self.assertEqual(routes[name].energy_profile, ())
        for name in (ui.FASTEST, ui.LOWEST):
            self.assertEqual(routes[name].coordinates, ())
            self.assertIsNone(routes[name].distance_m)


if __name__ == '__main__':
    unittest.main(verbosity=2)
