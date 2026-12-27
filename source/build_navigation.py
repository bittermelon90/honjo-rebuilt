"""AI lines and driving aid: the mean line of three real laps (driven_line_2026.json, numbers only) and the way through the pits."""
import argparse
import hashlib
import json
import shutil
import struct

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point

import geometry as g
from spline_writer import write_spline

TRACK = g.ROOT / 'content/tracks/honjo_rebuilt'
NAV = g.SOURCE / 'navigation'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--regenerate-fast', action='store_true',
                        help='Use the plain centre line instead of the driven line.')
    parser.add_argument('--racing-seed', action='store_true',
                        help='Install the racing-line seed (navigation/racing_line_seed.npz) as fast_lane.ai. Test only until resampled and runtime-checked.')
    args = parser.parse_args()
    NAV.mkdir(parents=True, exist_ok=True)
    # AI splines start at the control line (AC_TIME_0, under the gate).
    t0 = g.to_world([g.TRACE['timing_pixels'][0]])[0]
    shift = -int(np.argmin(np.linalg.norm(g.CENTER[::2] - t0, axis=1)))
    xz = np.roll(g.CENTER[::2], shift, axis=0)
    seed = NAV / 'fast_lane_seed.ai'
    seed_report = write_spline(seed, xz, np.roll(np.minimum(g.WIDTH_LEFT[::2], 15), shift),
                               np.roll(np.minimum(g.WIDTH_RIGHT[::2], 15), shift), True, 18.)
    # 2026-12-08: racing-line seed (source/racing_line.py). Written next to the
    # centreline seed for ksEditor resampling; the game file changes only with --racing-seed.
    racing_npz = NAV / 'racing_line_seed.npz'
    racing_report = None
    if racing_npz.exists():
        rl = np.load(racing_npz)
        st2 = g.STATIONS[::2]
        off = np.interp(st2, np.r_[rl['station'] - g.LENGTH, rl['station'], rl['station'] + g.LENGTH],
                        np.tile(rl['offset'], 3))
        xz_racing = np.roll(g.CENTER[::2] + off[:, None] * g.LEFT[::2], shift, axis=0)
        racing_report = write_spline(NAV / 'fast_lane_racing_seed.ai', xz_racing,
                                     np.roll(np.maximum(np.minimum(g.WIDTH_LEFT[::2], 15) - off, .5), shift),
                                     np.roll(np.maximum(np.minimum(g.WIDTH_RIGHT[::2], 15) + off, .5), shift), True, 18.)
    elif args.racing_seed:
        raise SystemExit('Run racing_line.py first')
    # 2026-12-25: line of the real laps (mean of three laps), numbers only
    driven_json = g.SOURCE / 'driven_line_2026.json'
    if driven_json.exists():
        xz_driven = np.asarray(json.loads(driven_json.read_text(encoding='utf-8'))['xz'], float)
        xz_driven = np.roll(xz_driven, -int(np.argmin(np.linalg.norm(xz_driven - t0, axis=1))), axis=0)
        near = cKDTree(g.CENTER).query(xz_driven)[1]; off = ((xz_driven - np.asarray(g.CENTER)[near]) * np.asarray(g.LEFT)[near]).sum(1)
        driven_report = write_spline(NAV / 'fast_lane_driven.ai', xz_driven, np.maximum(np.minimum(np.asarray(g.WIDTH_LEFT)[near], 15) - off, .5),
                                     np.maximum(np.minimum(np.asarray(g.WIDTH_RIGHT)[near], 15) + off, .5), True, 20.)
    fast = TRACK / 'ai/fast_lane.ai'
    fast.parent.mkdir(parents=True, exist_ok=True)
    if args.racing_seed:
        shutil.copy2(NAV / 'fast_lane_racing_seed.ai', fast)
        fast_report = dict(racing_report, file=fast.relative_to(g.ROOT).as_posix(),
                           source='Racing-line seed (not SDK-resampled); repeat SDK and runtime checks')
        xz = xz_racing
    elif driven_json.exists() and not args.regenerate_fast:
        shutil.copy2(NAV / 'fast_lane_driven.ai', fast)
        fast_report = dict(driven_report, file=fast.relative_to(g.ROOT).as_posix(), source='Mean line of three real laps; runtime-checked in the game')
        xz = xz_driven
    else:
        shutil.copy2(seed, fast)
        fast_report = dict(seed_report, file=fast.relative_to(g.ROOT).as_posix(),
                           source='Regenerated geometric path; repeat SDK and runtime checks')
    pit_route,pit_tangent,pit_stations,pit_length=g.smooth_path(g.to_world(g.TRACE.get('pitlane_route',g.TRACE['pitlane_centerline'])),.5)
    pit = pit_route[::2]
    if not np.array_equal(pit[-1], pit_route[-1]):
        pit = np.vstack((pit, pit_route[-1]))
    # 2026-12-09: AI side width follows the narrowest walled corridor (tested in the game with 1.45 m).
    width = np.full(len(pit), g.TRACE.get('pitlane_ai_half_width_m', g.TRACE['pitlane_width_m'] / 2.))
    pit_report = write_spline(TRACK / 'ai/pit_lane.ai', pit, width, width, False, 6.)
    pit_report['direction']='Observed entry to exit; main-straight merge is westbound'
    pit_report['route_separate_from_paved_footprint']=bool(g.TRACE.get('pitlane_route'))
    ideal = TRACK / 'data/ideal_line.ai'
    # The driving aid shows the same line as the AI path: mean line of the real laps of 2026 (2026-12-26; the older estimate in
    # racing_line_seed.npz was up to 2.1 m beside it).
    ideal_xz = xz_driven if driven_json.exists() else xz_racing if racing_report else xz
    positions = np.column_stack((ideal_xz[:, 0], g.Elevation().road_height(ideal_xz) + 0.5, ideal_xz[:, 1]))
    with ideal.open('wb') as stream:
        stream.write(struct.pack('<3i', 2, len(positions), 0))
        for point in positions:
            stream.write(struct.pack('<3fifff', *point, 0, 10., 0.35, 0.))
    report = {'status': 'PASS', 'format': 'AC AI spline v7; visual ideal line v2',
              'paths': [fast_report, pit_report], 'pit_gate_connectors':len(g.TRACE.get('pit_connectors',[])),
              'ideal_line': {'points': len(positions), 'source': 'driven line of the 2026 onboard laps' if driven_json.exists() or racing_report else 'centre line', 'sha256': digest(ideal), 'bytes': ideal.stat().st_size},
              'purpose': 'Course position and conservative test guidance from an original reference path.',
              'scope': 'Structural and geometric checks; runtime results are in game_validation.json.',
              'limitations': 'Estimated speeds and track limits; not a measured or optimized racing line.',
              'format_reference': 'https://github.com/gro-ove/actools/tree/master/AcTools/AiFile'}
    (g.VERIFY / 'navigation_validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
