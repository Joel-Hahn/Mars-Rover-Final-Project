"""Verification of optimization.py, using small, controlled grids (no DTM).

Place in the project's tests/ folder. Run from repository root:
    python tests/test_optimization.py
    python -m pytest tests/test_optimization.py -v -s

Expected results are hand calculations or an independent reference search.
These tests verify the implemented model, not real Perseverance performance.
Battery tests are skipped on versions without the optional charging API.
"""
from math import isclose, isinf, sqrt
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import SkipTest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from traversability import MaterialProperties, MoveResult, RoverConfig, TraversabilityModel
import optimization
from optimization import PathOptimizer

# Some versions of optimization.py implement only time and energy A*.
BatteryConfig = getattr(optimization, "BatteryConfig", None)
HAS_BATTERY = callable(BatteryConfig) and callable(
    getattr(PathOptimizer, "find_charging_route", None)
)
BATTERY_SKIP_REASON = (
    "This optimization.py version does not expose both BatteryConfig "
    "and PathOptimizer.find_charging_route; battery tests are not verified."
)

def require_battery():
    if not HAS_BATTERY:
        raise SkipTest(BATTERY_SKIP_REASON)

INF = float('inf')
# Independent calculation for flat default terrain, 2 m cardinal move.
FLAT_TIME = 3600 * 2 / 110
FLAT_ENERGY = 100 * FLAT_TIME + 0.10 * 1025 * 3.71 * 2 / 0.60


def model(slopes, elevations=None, **kwargs):
    slopes = np.asarray(slopes, dtype=float)
    terrain = SimpleNamespace(
        elev=np.zeros_like(slopes) if elevations is None else np.asarray(elevations, dtype=float),
        slope_deg=slopes, cell_size=2.0,
    )
    return TraversabilityModel(terrain, **kwargs)


def compare(metric, expected, actual):
    """Print an expected/actual row before asserting (pytest and script mode)."""
    if isinstance(expected, float):
        ok = actual == expected if isinf(expected) else isclose(expected, actual, rel_tol=1e-8, abs_tol=1e-6)
    else:
        ok = expected == actual
    def fmt(x):
        return f'{x:.6g}' if isinstance(x, float) else str(x)
    print(f'  {metric}: expected {fmt(expected)} | actual {fmt(actual)} | {"PASS" if ok else "FAIL"}')
    assert ok, f'{metric}: expected {expected!r}, got {actual!r}'


def check_route(route, cells=None, distance=None, time=None, energy=None):
    compare('Route found', True, route.found)
    if cells is not None:
        compare('Route cells', tuple(cells), tuple(route.cells))
    for name, expected, actual in (
        ('Distance (m)', distance, route.distance_m),
        ('Travel time (s)', time, route.time_s),
        ('Energy (J)', energy, route.energy_j),
    ):
        if expected is not None:
            compare(name, expected, actual)
    compare('All route moves passable', True, all(m.passable for m in route.moves))


def test_flat_straight_route():
    """Four moves on uniform ground; both objectives should agree."""
    opt = PathOptimizer(model([[0]*5]))
    results = opt.optimize((0, 0), (0, 4))
    for route in (results.fastest, results.lowest_energy):
        check_route(route, [(0, c) for c in range(5)], 8.0, 4*FLAT_TIME, 4*FLAT_ENERGY)


def test_diagonal_route():
    """Two diagonal moves should beat four cardinal moves on flat ground."""
    opt = PathOptimizer(model(np.zeros((3, 3))))
    check_route(opt.find_fastest_path((0, 0), (2, 2)),
                [(0, 0), (1, 1), (2, 2)], 4*sqrt(2),
                2*sqrt(2)*FLAT_TIME, 2*sqrt(2)*FLAT_ENERGY)
    cardinal = PathOptimizer(model(np.zeros((3, 3))), allow_diagonal=False)
    check_route(cardinal.find_fastest_path((0, 0), (2, 2)),
                distance=8.0, time=4*FLAT_TIME, energy=4*FLAT_ENERGY)


def test_obstacle_detour():
    """The centre is blocked; the shortest allowed detour is four moves."""
    opt = PathOptimizer(model([[0,0,0], [0,20,0], [0,0,0]]), allow_diagonal=False)
    for route in (opt.find_fastest_path((1,0), (1,2)),
                  opt.find_lowest_energy_path((1,0), (1,2))):
        check_route(route, distance=8.0, time=4*FLAT_TIME, energy=4*FLAT_ENERGY)
        compare('Blocked cell avoided', True, (1,1) not in route.cells)


def test_no_route():
    """A full barrier separates start and goal."""
    opt = PathOptimizer(model([[0,20,0], [0,20,0], [0,20,0]]))
    for route in (opt.find_fastest_path((1,0), (1,2)),
                  opt.find_lowest_energy_path((1,0), (1,2))):
        compare('Route found', False, route.found)
        compare('Returned cells', (), tuple(route.cells))
        compare('Travel time (s)', INF, route.time_s)
        compare('Energy (J)', INF, route.energy_j)


def test_blocked_destination():
    opt = PathOptimizer(model([[0,15]]))
    compare('Route found', False, opt.find_fastest_path((0,0), (0,1)).found)


def test_start_equals_goal():
    opt = PathOptimizer(model([[0]]))
    check_route(opt.find_fastest_path((0,0), (0,0)), [(0,0)], 0.0, 0.0, 0.0)


def test_initially_expensive_route_wins():
    """Isolate the search with prescribed edge costs: 50 vs 19 seconds.

    Only two 10-edge corridors exist. A costs 5 each; B costs 10 then 1.
    The configured maximum speed gives a <= 1 s per cardinal step heuristic,
    so the normal A* heuristic remains admissible for these synthetic costs.
    No real rover is claimed to travel at these test-only speeds.
    """
    start, goal = (1,0), (1,8)
    a = [start] + [(0,c) for c in range(9)] + [goal]
    b = [start] + [(2,c) for c in range(9)] + [goal]
    costs = dict(zip(zip(a, a[1:]), [5]*10))
    costs.update(zip(zip(b, b[1:]), [10]+[1]*9))
    terrain_model = model(np.zeros((3,9)), config=RoverConfig(base_speed_m_per_hour=7200))

    def synthetic_move(src, dst):
        cost = costs.get((src, dst), INF)
        allowed = cost != INF
        return MoveResult(src, dst, allowed, 'Synthetic edge', 2., 2., 0., 0.,
                          7200/cost if allowed else 0., float(cost), float(cost))

    # Override the movement evaluator only on this test instance, before it is cached.
    terrain_model.evaluate_move = synthetic_move
    opt = PathOptimizer(terrain_model, allow_diagonal=False)
    route = opt.find_fastest_path(start, goal)
    compare('Initially cheaper path total', 50, sum(costs[x] for x in zip(a,a[1:])))
    check_route(route, b, 20.0, 19.0, 19.0)


def test_time_and_energy_choose_different_routes():
    """Fast/high-resistance vs slow/low-resistance corridors, six moves each."""
    slopes = [[0]*5, [0,20,20,20,0], [0]*5]
    labels = [['fast']*5, ['end']*5, ['slow']*5]
    materials = {
        'fast': MaterialProperties(speed_multiplier=1.0, rolling_resistance=0.30),
        'slow': MaterialProperties(speed_multiplier=0.5, rolling_resistance=0.02),
        'end': MaterialProperties(speed_multiplier=1.0, rolling_resistance=0.10),
    }
    cfg = RoverConfig(fixed_power_w=10.0)
    opt = PathOptimizer(model(slopes, config=cfg, material_grid=np.array(labels), materials=materials),
                        allow_diagonal=False)
    results = opt.optimize((1,0), (1,4))
    # Four within-corridor steps + two endpoint steps with averaged Crr.
    fast_t = 6*FLAT_TIME
    slow_t = 12*FLAT_TIME
    fast_e = 10*fast_t + (1025*3.71*2/0.60)*(4*0.30 + 2*0.20)
    slow_e = 10*slow_t + (1025*3.71*2/0.60)*(4*0.02 + 2*0.06)
    check_route(results.fastest, [(1,0)]+[(0,c) for c in range(5)]+[(1,4)], 12., fast_t, fast_e)
    check_route(results.lowest_energy, [(1,0)]+[(2,c) for c in range(5)]+[(1,4)], 12., slow_t, slow_e)
    compare('Different routes selected', True, results.fastest.cells != results.lowest_energy.cells)


def reference_cost(terrain_model, start, goal, objective):
    """Independent Dijkstra reference: simple linear scan, no A* heuristic.

    Shares movement costs with traversability.py; independently verifies search.
    """
    rows, cols = terrain_model.elev.shape
    remaining = {(r,c) for r in range(rows) for c in range(cols)}
    distances = {cell: INF for cell in remaining}
    distances[start] = 0.0
    while remaining:
        cell = min(remaining, key=lambda x: (distances[x], x))
        cost = distances[cell]
        remaining.remove(cell)
        if cost == INF or cell == goal:
            return cost
        for dr, dc in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            nxt = (cell[0]+dr, cell[1]+dc)
            if nxt not in remaining:
                continue
            move = terrain_model.evaluate_move(cell, nxt)
            if move.passable:
                edge = move.time_s if objective == 'time' else move.energy_j
                distances[nxt] = min(distances[nxt], cost+edge)
    return INF


def test_astar_matches_independent_reference():
    """Mixed slope/height grids, including blocked cells, both objectives."""
    rng = np.random.default_rng(1030)
    for i in range(5):
        slopes = rng.choice([0., 6., 12., 20.], size=(6,7))
        # Keep outer route open so the reference always has a feasible route.
        slopes[0,:] = slopes[:,-1] = 0.
        heights = rng.uniform(-0.12, 0.12, size=slopes.shape)
        terrain_model = model(slopes, heights)
        opt = PathOptimizer(terrain_model)
        start, goal = (0,0), (5,6)
        results = opt.optimize(start, goal)
        compare(f'Grid {i+1} time (s)', reference_cost(terrain_model,start,goal,'time'), results.fastest.time_s)
        compare(f'Grid {i+1} energy (J)', reference_cost(terrain_model,start,goal,'energy'), results.lowest_energy.energy_j)


def battery_config(initial_soc=0.8):
    # Deliberately small battery makes charging occur in a few test moves.
    return BatteryConfig(capacity_wh=10.0, initial_soc=initial_soc,
                         reserve_soc=0.4, recharge_trigger_soc=0.45,
                         recharge_target_soc=0.8, generator_power_w=50.0,
                         idle_power_w=10.0, charging_efficiency=0.8)


DRAW = (FLAT_ENERGY - 50*FLAT_TIME)/3600
NET_CHARGE_W = (50-10)*0.8


def test_battery_no_recharge_needed():
    require_battery()
    route = PathOptimizer(model([[0,0,0]])).find_charging_route((0,0),(0,2),battery_config())
    check_route(route, [(0,0),(0,1),(0,2)], 4., 2*FLAT_TIME, 2*FLAT_ENERGY)
    compare('Recharge stops', 0, route.number_of_stops)
    compare('Final battery (Wh)', 8-2*DRAW, route.final_battery_wh)


def test_battery_recharge_stop():
    require_battery()
    route = PathOptimizer(model([[0]*5])).find_charging_route((0,0),(0,4),battery_config())
    # Battery drops below 4.5 Wh after three moves, but stays above 4 Wh.
    before = 8-3*DRAW
    charge_s = (8-before)*3600/NET_CHARGE_W
    check_route(route, [(0,c) for c in range(5)], 8., 4*FLAT_TIME+charge_s, 4*FLAT_ENERGY)
    compare('Recharge stops', 1, route.number_of_stops)
    stop = route.charging_stops[0]
    compare('Stop tile', (0,3), stop.cell)
    compare('Battery before stop (Wh)', before, stop.battery_before_wh)
    compare('Battery after stop (Wh)', 8., stop.battery_after_wh)
    compare('Charging time (s)', charge_s, route.charging_time_s)
    compare('Driving time (s)', 4*FLAT_TIME, route.drive_time_s)
    compare('Final battery (Wh)', 8-DRAW, route.final_battery_wh)
    compare('Reserve respected', True, all(s.battery_wh >= 4-1e-7 for s in route.battery_profile))


def test_battery_early_recharge_to_preserve_reserve():
    require_battery()
    # Starts above trigger (5 Wh > 4.5 Wh); next move would leave <4 Wh.
    route = PathOptimizer(model([[0,0]])).find_charging_route((0,0),(0,1),battery_config(0.5))
    charge_s = (8-5)*3600/NET_CHARGE_W
    check_route(route, [(0,0),(0,1)], 2., FLAT_TIME+charge_s, FLAT_ENERGY)
    compare('Recharge stops', 1, route.number_of_stops)
    compare('Stop tile', (0,0), route.charging_stops[0].cell)
    compare('Charging time (s)', charge_s, route.charging_time_s)
    compare('Final battery (Wh)', 8-DRAW, route.final_battery_wh)


def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith('test_') and callable(fn)]
    passed = skipped = 0
    for i, (name, fn) in enumerate(tests, 1):
        print(f'\nTEST {i}: {name.removeprefix("test_").replace("_", " ")}')
        try:
            fn()
        except SkipTest as exc:
            skipped += 1
            print(f'  SKIP: {exc}')
        except Exception as exc:
            print(f'  FAIL: {type(exc).__name__}: {exc}')
        else:
            passed += 1
            print('  Overall: PASS')
    failed = len(tests) - passed - skipped
    print(f'\n{passed} passed, {failed} failed, {skipped} skipped ({len(tests)} total).')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
