"""Ground-truth physical states from simulator logs.

A state describes the window the model actually sees:
  objects     visible objects with a speed class at the window start / middle / end
              (static < 0.1 m/s; fast >= 3 m/s on DynSuperCLEVR, >= 1.5 m/s on ComPhy; slow otherwise), a speed trend
              (end > 1.2 x start + 0.05: speeding up; end < 0.8 x start - 0.05: slowing down; both < 0.1: static;
              else steady) and, on ComPhy, property = [heavy|light, charged|neutral]
  collisions  first contact of each object pair inside the window, with its time in seconds
  events      objects entering / leaving the scene inside the window
  future      speed classes and new collisions one second after the window (from the hidden trajectory)
"""
import collections
from collections import defaultdict

import numpy as np

# ----------------------------------------------------------------------------------------------- DynSuperCLEVR
DYN_FPS = 60
DYN_STATIC, DYN_FAST = 0.1, 3.0


def _short_name(asset):
    return asset.split('_', 1)[1] if '_' in asset else asset


def _dyn_speed_class(v):
    return 'static' if v < DYN_STATIC else ('slow' if v < DYN_FAST else 'fast')


def dynsuperclevr_state(metadata, events, lo, hi):
    """State of frames [lo, hi) of a DynSuperCLEVR scene (metadata.json, events.json['collisions'])."""
    m, ev = metadata, events
    objs, names = [], defaultdict(int)
    for j, o in enumerate(m['instances']):
        if np.mean(o['visibility'][lo:hi]) <= 0:
            continue
        v = np.linalg.norm(np.array(o['velocities'])[lo:hi, :2], axis=1)  # planar speed, m/s
        s0, sm, s1 = v[0], v[len(v) // 2], v[-1]
        if max(s0, s1) < DYN_STATIC:
            trend = 'static'
        elif s1 > s0 * 1.2 + 0.05:
            trend = 'speeding up'
        elif s1 < s0 * 0.8 - 0.05:
            trend = 'slowing down'
        else:
            trend = 'steady'
        name = f"{o['color']} {_short_name(o['name'])}"
        names[name] += 1
        objs.append({'idx': j, 'name': name, 'speed': [_dyn_speed_class(s0), _dyn_speed_class(sm), _dyn_speed_class(s1)],
                     'trend': trend})
    for o in objs:  # disambiguate duplicates
        if names[o['name']] > 1:
            o['name'] = f"{o['name']} #{o['idx'] + 1}"
    byidx = {o['idx']: o['name'] for o in objs}
    seen, cols = set(), []
    for e in sorted(ev, key=lambda e: e['frame']):
        a, b = e['instances']
        if -1 in (a, b) or a not in byidx or b not in byidx or not (lo <= e['frame'] < hi):
            continue
        key = tuple(sorted((a, b)))
        if key in seen:  # one entry per pair: first contact
            continue
        seen.add(key)
        cols.append({'pair': [byidx[a], byidx[b]], 't': round((e['frame'] - lo) / DYN_FPS, 2)})
    state = {'objects': objs, 'collisions': cols, 'window': [lo, hi], 'duration_s': round((hi - lo) / DYN_FPS, 3)}
    events_out = []
    for o in objs:
        vis = np.array(m['instances'][o['idx']]['visibility'][lo:hi]) > 0
        if not vis[0] and vis.any():
            events_out.append({'kind': 'enters', 'name': o['name'], 't': round(int(np.argmax(vis)) / DYN_FPS, 2)})
        if vis[0] and not vis[-1]:
            events_out.append({'kind': 'exits', 'name': o['name'],
                               't': round(int(len(vis) - np.argmax(vis[::-1])) / DYN_FPS, 2)})
    state['events'] = sorted(events_out, key=lambda e: e['t'])
    fut = hi + DYN_FPS  # one second after the visible window
    if fut <= len(m['instances'][0]['velocities']):
        fspeed = {}
        for o in objs:
            inst = m['instances'][o['idx']]
            if np.mean(inst['visibility'][hi:fut]) > 0:
                fspeed[o['name']] = _dyn_speed_class(float(np.linalg.norm(np.array(inst['velocities'][fut - 1][:2]))))
        fcols, seen2 = [], set()
        for e in sorted(ev, key=lambda e: e['frame']):
            a, b = e['instances']
            if -1 in (a, b) or a not in byidx or b not in byidx or not (hi <= e['frame'] < fut):
                continue
            key = tuple(sorted((a, b)))
            if key not in seen2:
                seen2.add(key)
                fcols.append({'pair': [byidx[a], byidx[b]], 't': round((e['frame'] - lo) / DYN_FPS, 2)})
        state['future'] = {'dt': 1.0, 'speed': fspeed, 'collisions': fcols}
    return state


# ------------------------------------------------------------------------------------------------------ ComPhy
COMPHY_FPS = 25.0
COMPHY_STATIC, COMPHY_FAST = 0.1, 1.5


def _comphy_speed_class(v):
    return 'static' if v < COMPHY_STATIC else ('slow' if v < COMPHY_FAST else 'fast')


def comphy_state(ann, n_frames):
    """State of the visible part of a ComPhy target video (trajectory steps [0, n_frames), 25 Hz) from its
    target_annotation/*.json; the simulation continues to 7 s, which gives the future slots."""
    objs_p = ann['object_property']
    names = [f"{o['color']} {o['material']} {o['shape']}" for o in objs_p]
    counts = collections.Counter(names)
    seen = collections.Counter()
    full = []
    for nm in names:
        seen[nm] += 1
        full.append(f'{nm} #{seen[nm]}' if counts[nm] > 1 and seen[nm] > 1 else nm)
    steps = ann['motion_trajectory'][:n_frames]
    objs = []
    for j, o in enumerate(objs_p):
        inside = [k for k, st in enumerate(steps) if st['objects'][j]['inside_scene']]
        if not inside:
            continue
        sp = [float(np.hypot(*steps[k]['objects'][j]['velocity'][:2])) for k in (inside[0], inside[len(inside) // 2], inside[-1])]
        s0, s1 = sp[0], sp[2]
        trend = ('static' if max(s0, s1) < COMPHY_STATIC else 'speeding up' if s1 > s0 * 1.2 + 0.05
                 else 'slowing down' if s1 < s0 * 0.8 - 0.05 else 'steady')
        objs.append({'idx': j, 'name': full[j], 'speed': [_comphy_speed_class(x) for x in sp], 'trend': trend,
                     'property': ['heavy' if o['mass'] > 1 else 'light', 'charged' if o['charge'] != 0 else 'neutral']})
    t_end = n_frames / COMPHY_FPS
    cols, done = [], set()
    for c in sorted(ann['collision'], key=lambda c: c['time']):
        a, b = c['object_idxs']
        key = tuple(sorted((a, b)))
        if c['time'] < t_end and key not in done:
            done.add(key)
            cols.append({'pair': [full[a], full[b]], 't': round(float(c['time']), 2)})
    state = {'objects': objs, 'collisions': cols, 'window': [0, n_frames], 'duration_s': round(t_end, 3)}
    events = []
    for o in objs:
        ins = [bool(st['objects'][o['idx']]['inside_scene']) for st in steps]
        if not ins[0] and any(ins):
            events.append({'kind': 'enters', 'name': o['name'], 't': round(ins.index(True) / COMPHY_FPS, 2)})
        if ins[0] and not ins[-1]:
            events.append({'kind': 'exits', 'name': o['name'], 't': round((len(ins) - ins[::-1].index(True)) / COMPHY_FPS, 2)})
    state['events'] = sorted(events, key=lambda e: e['t'])
    fut = n_frames + int(COMPHY_FPS)  # one second after the visible part
    traj = ann['motion_trajectory']
    if fut <= len(traj):
        fspeed = {o['name']: _comphy_speed_class(float(np.hypot(*traj[fut - 1]['objects'][o['idx']]['velocity'][:2])))
                  for o in objs if traj[fut - 1]['objects'][o['idx']]['inside_scene']}
        fcols, done2 = [], set()
        for c in sorted(ann['collision'], key=lambda c: c['time']):
            a, b = c['object_idxs']
            key = tuple(sorted((a, b)))
            if t_end <= c['time'] < fut / COMPHY_FPS and key not in done2 and a < len(full) and b < len(full):
                done2.add(key)
                fcols.append({'pair': [full[a], full[b]], 't': round(float(c['time']), 2)})
        state['future'] = {'dt': 1.0, 'speed': fspeed, 'collisions': fcols}
    return state
