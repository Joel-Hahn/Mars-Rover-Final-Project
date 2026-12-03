"""Verification tests for the project's traversability.py.
Place in the repository tests folder. From the repository root, run either:
    python tests/test_traversability.py
    python -m pytest tests/test_traversability.py -v -s
Expected numbers are hand-calculation targets for the default RoverConfig.
These tests verify implementation, not physical accuracy on Mars.
"""
from math import isclose, isinf
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

# Import the real project module when this file is run from tests/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from traversability import TraversabilityModel


def model(elev, slope):
    terrain = SimpleNamespace(
        elev=np.array(elev, dtype=float),
        slope_deg=np.array(slope, dtype=float),
        cell_size=2.0,
    )
    return TraversabilityModel(terrain)


def format_value(value):
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}"
    return str(value)


def matches(expected, actual):
    if isinstance(expected, bool):
        return actual == expected
    if isinstance(expected, float):
        if isinf(expected):
            return actual == expected
        return isclose(expected, actual, rel_tol=0, abs_tol=0.01)
    return expected == actual


INF = float('inf')
# Inputs, expected results (independent calculations), and actual function calls.
# Single-tile values are reference costs for a level 2 m crossing.
CASES = []
for slope, speed, seconds, joules in [
    (0.0, 110.0, 65.45, 7813.04),
    (4.99, 110.0, 65.45, 7813.04),
    (5.0, 82.5, 87.27, 9994.86),
    (9.99, 82.5, 87.27, 9994.86),
    (10.0, 44.0, 163.64, 17631.22),
    (14.99, 44.0, 163.64, 17631.22),
    (15.0, 0.0, INF, INF),
]:
    CASES.append((
        f'Tile slope = {slope:g} deg',
        lambda s=slope: model([[0]], [[s]]).evaluate_tile(0, 0),
        {'passable': slope < 15, 'speed_m_per_hour': speed,
         'time_s': seconds, 'energy_j': joules},
    ))

# Set local slopes to 0 to isolate the transition-grade check. These synthetic
# inputs need not be internally consistent with a DTM-derived slope grid.
for dz, grade, speed, seconds, joules in [
    (0.4, 11.31, 44.0, 166.88, 20490.45),
    (-0.4, 11.31, 44.0, 166.88, 16687.70),
    (0.6, 16.70, 0.0, INF, INF),
]:
    CASES.append((
        f'Cardinal move: elevation change = {dz:+g} m',
        lambda h=dz: model([[0, h]], [[0, 0]]).evaluate_move((0, 0), (0, 1)),
        {'passable': dz != 0.6, 'transition_slope_deg': grade,
         'speed_m_per_hour': speed, 'time_s': seconds, 'energy_j': joules},
    ))

CASES.extend([
    ('Flat diagonal move',
     lambda: model([[0, 0], [0, 0]], [[0, 0], [0, 0]])
         .evaluate_move((0, 0), (1, 1)),
     {'passable': True, 'distance_m': 2.83, 'time_s': 92.57,
      'energy_j': 11049.30}),
    ('Diagonal move past blocked corner',
     lambda: model([[0, 0], [0, 0]], [[0, 20], [0, 0]])
         .evaluate_move((0, 0), (1, 1)),
     {'passable': False, 'time_s': INF, 'energy_j': INF}),
    ('Missing elevation data',
     lambda: model([[np.nan]], [[0]]).evaluate_tile(0, 0),
     {'passable': False, 'speed_m_per_hour': 0.0, 'time_s': INF}),
    ('Two consecutive flat 2 m moves',
     lambda: model([[0, 0, 0]], [[0, 0, 0]])
         .evaluate_path([(0, 0), (0, 1), (0, 2)]),
     {'passable': True, 'distance_m': 4.0, 'time_s': 130.91,
      'energy_j': 15626.08}),
])


def check_case(name, run, expected_values):
    """Print report-ready results and return a list of mismatches."""
    print(f'\n{name}')
    print(f'{"Metric":25} {"Expected":>12} {"Actual":>12}  Result')
    print('-' * 62)
    result = run()
    failures = []
    for metric, expected in expected_values.items():
        actual = getattr(result, metric)
        match = matches(expected, actual)
        print(f'{metric:25} {format_value(expected):>12} '
              f'{format_value(actual):>12}  {"PASS" if match else "FAIL"}')
        if not match:
            failures.append(f'{metric}: expected {expected!r}, got {actual!r}')
    print('Reason:', result.reason)
    print('Overall:', 'FAIL' if failures else 'PASS')
    return failures


# pytest discovers one independent test for each verification case.
# Keep pytest optional when running the script directly for report output.
if __name__ != '__main__':
    import pytest

    @pytest.mark.parametrize(
        'name,run,expected_values', CASES,
        ids=[case[0] for case in CASES],
    )
    def test_traversability(name, run, expected_values):
        failures = check_case(name, run, expected_values)
        assert not failures, '\n'.join(failures)


def main():
    passed = 0
    for i, (name, run, expected_values) in enumerate(CASES, 1):
        try:
            failures = check_case(f'TEST {i}: {name}', run, expected_values)
            passed += int(not failures)
        except Exception as exc:
            print(f'ERROR: {type(exc).__name__}: {exc}')
    print(f'\n{passed}/{len(CASES)} tests passed.')
    return 0 if passed == len(CASES) else 1


if __name__ == '__main__':
    raise SystemExit(main())
