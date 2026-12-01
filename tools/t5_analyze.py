#!/usr/bin/env python3
"""Analyze a local T5 run: GT finish error, collisions >=5N >=0.02s, ArUco coverage, backward driving."""
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(sys.argv[1])
GOAL = (22.7, 0.0, 0.0)
FLOAT3 = re.compile(r'(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e-?\d+)?)')


def parse_gt(path):
    samples = []
    if not path.exists():
        return samples
    wall = None
    pose = None
    for line in path.open(errors='replace'):
        if line.startswith('==='):
            if wall is not None and pose:
                samples.append((wall, pose[0], pose[1]))
            wall = float(line.split()[1])
            pose = None
        else:
            vals = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?', line)]
            if len(vals) >= 6 and pose is None:
                pose = (tuple(vals[:3]), tuple(vals[3:6]))
    if wall is not None and pose:
        samples.append((wall, pose[0], pose[1]))
    return samples


def parse_contacts(path):
    events = []
    if not path.exists():
        return events
    stack = []
    t = {}
    pair = [None, None]
    forces = []
    cur = {}
    for line in path.open(errors='replace'):
        s = line.strip()
        if s.endswith('{'):
            name = s[:-1].strip()
            stack.append(name)
            if name == 'contact':
                pair = [None, None]
                forces = []
            elif name == 'force':
                cur = {}
            elif name == 'time':
                t = {}
        elif s == '}':
            if not stack:
                continue
            name = stack.pop()
            if name == 'force' and len(cur) == 3 and 'body_2_wrench' not in stack:
                forces.append(math.sqrt(sum(v * v for v in cur.values())))
            elif name == 'time':
                if pair[0] and pair[1] and forces:
                    events.append((t.get('sec', 0) + t.get('nsec', 0) * 1e-9,
                                   (pair[0], pair[1]), sum(forces)))
                forces = []
        elif ':' in s and stack:
            key, _, val = s.partition(':')
            key, val = key.strip(), val.strip()
            top = stack[-1]
            if top == 'time' and key in ('sec', 'nsec'):
                t[key] = float(val)
            elif top == 'contact' and key in ('collision1', 'collision2'):
                pair[0 if key == 'collision1' else 1] = val.strip('"')
            elif top == 'force' and key in ('x', 'y', 'z') and 'body_2_wrench' not in stack:
                cur[key] = float(val)
    return events


def allowed(pair):
    a, b = pair
    foot = lambda s: '_foot' in s or '::foot' in s
    floor = lambda s: 'floor' in s or 'ground_plane' in s
    return (foot(a) and floor(b)) or (foot(b) and floor(a))


def collision_events(events):
    active = {}
    collisions = []

    def finish_episode(pair):
        episode = active.pop(pair, None)
        if episode is None:
            return

        start, end, max_force = episode
        duration = round(end - start, 9)
        if duration >= 0.02:
            collisions.append((pair, max_force, duration))

    for t, pair, force in events:
        if allowed(pair):
            continue
        if force < 5.0:
            finish_episode(pair)
            continue

        episode = active.get(pair)
        if episode is not None and t - episode[1] > 0.05:
            finish_episode(pair)
            episode = None
        if episode is None:
            active[pair] = [t, t, force]
        else:
            episode[1] = t
            episode[2] = max(episode[2], force)

    for pair in list(active):
        finish_episode(pair)
    return collisions


def aruco_coverage(ids, world_path):
    models = ET.parse(world_path).findall("./world/model")
    expected = set()
    for model in models:
        match = re.fullmatch(r"aruco_(\d+)", model.get("name", ""))
        if match:
            expected.add(int(match[1]))
    if not expected:
        return {}

    observed = set(ids)
    correct = observed & expected
    return {
        "aruco_course_markers": len(expected),
        "aruco_correct_ids": sorted(correct),
        "aruco_other_ids": sorted(observed - expected),
        "aruco_coverage_pct": round(100 * len(correct) / len(expected), 2),
        "aruco_at_least_80_pct": 5 * len(correct) >= 4 * len(expected),
    }


def main():
    gt = parse_gt(OUT / 'gt_raw.log')
    contacts = parse_contacts(OUT / 'contacts_raw.log')
    drive = json.loads((OUT / 't5_drive.json').read_text())
    summary = {'drive_status': drive['status'], 'aruco_unique': len(drive['aruco_ids']),
               'aruco_ids': drive['aruco_ids'],
               'backward_ratio': (drive['cmd_vel_backward_samples'] / drive['cmd_vel_samples'])
               if drive['cmd_vel_samples'] else None}
    if len(sys.argv) > 2:
        summary.update(aruco_coverage(drive['aruco_ids'], Path(sys.argv[2])))
    if gt:
        wall, pos, rpy = gt[-1]
        yaw = rpy[2]
        err = math.hypot(pos[0] - GOAL[0], pos[1] - GOAL[1])
        yaw_err = abs(math.atan2(math.sin(yaw - GOAL[2]), math.cos(yaw - GOAL[2])))
        summary['gt_final'] = list(pos) + [yaw]
        summary['pos_error_m'] = round(err, 3)
        summary['yaw_error_deg'] = round(math.degrees(yaw_err), 1)
        summary['goal_reached'] = err <= 0.5 and yaw_err <= math.radians(30)
        summary['gt_samples'] = len(gt)
    cols = collision_events(contacts)
    summary['collisions'] = [{'pair': list(p), 'max_force_N': round(f, 1), 'duration_s': round(d, 3)}
                             for p, f, d in cols] if contacts else None
    summary['contact_samples'] = len(contacts)
    print(json.dumps(summary, indent=1))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()