"""Read-only CPU check on development anchors for a future rigid-motion comparison."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from simulation import s3dis_robot_mission as sim
from simulation.robot_testing.e1_missions import motion_track
from simulation.robot_testing.v6_geometry_audit import centreline_walls
from .phantom import export
from .scene_adapter import mission_boxes, check_clearance


def e_overlap(points, segments, furniture):
    """Strict interior test at the original E trace starts. All obstacles overlap E in Z."""
    half = np.asarray(sim.HUMAN[2][:2]) / 2
    f = mission_boxes([], furniture)
    overlap = np.minimum(points[:,None]+half, f[:,1,:2])-np.maximum(points[:,None]-half, f[:,0,:2])
    furn = (overlap > 1e-6).all(axis=2).any(axis=1)
    # Separating axes of a rectangle and line segment are X, Y and the line normal.
    wall = np.zeros(len(points), bool)
    for a,b,_ in segments:
        a,b = np.asarray(a),np.asarray(b)
        span = (b-a)/2
        if (np.abs(points.mean(0)-(a+b)/2) > half+np.abs(span)+np.ptp(points,axis=0)).any():
            continue
        normal = np.array([-span[1],span[0]])
        normal /= np.linalg.norm(normal)
        delta = points-(a+b)/2
        wall |= (np.abs(delta)<half+np.abs(span)-1e-6).all(axis=1) & (
            np.abs(delta @ normal)<half @ np.abs(normal)-1e-6)
    return dict(wall=int(wall.sum()),furniture=int(furn.sum()),either=int((wall|furn).sum()))


def verify_intersections(points, segments, furniture):
    """Independent polygon check with a 1 micrometre inward margin."""
    import shapely as sh
    half = np.asarray(sim.HUMAN[2][:2]) / 2 - 1e-6
    bodies = sh.box(*(points-half).T, *(points+half).T)
    walls = sh.MultiLineString([(p,q) for p,q,_ in segments])
    obstacles = sh.GeometryCollection([sh.box(*(c-s/2),*(c+s/2)) for c,s in furniture])
    sh.prepare(walls)
    sh.prepare(obstacles)
    w, f = sh.intersects(walls,bodies), sh.intersects(obstacles,bodies)
    return dict(wall=int(w.sum()),furniture=int(f.sum()),either=int((w|f).sum()))


def audit(verify=False):
    rooms = json.loads(Path("slam_out/v6/e2_pilots/POSITION_MANIFEST.json").read_text())["rooms"]
    plans = {r["name"]:r for f in ("slam_out/spatial/plan.json","slam_out/v6/e1/plan_proc.json")
             for r in json.loads(Path(f).read_text())["dev"]}
    with TemporaryDirectory() as d:
        specs = {f"{kind}_{yaw}":export(Path(d)/f"{kind}_{yaw}",kind,yaw)
                 for kind in ("screen","compact","segmented") for yaw in (0,90)}
        flags = {key:{} for key in specs}
        original = {}
        count = 0
        for room in rooms:
            r = plans[room["room"]]
            if r["area"] != room["area"]:
                raise ValueError("Unexpected area")
            win = sim.load_window(r["area"],r["window"])
            walls,furniture = sim.scene_boxes(win)
            boxes = mission_boxes(walls,furniture)
            segments = centreline_walls(win)
            starts = np.concatenate([np.arange(*w["packets"],10) for w in room["windows"]])
            n = max(w["packets"][1] for w in room["windows"]) + 20
            for p in room["positions"]:
                track = motion_track(p["motion"],n,p["seed"])
                result = e_overlap(track[starts]+p["world"],segments,furniture)
                if verify and result != verify_intersections(track[starts]+p["world"],segments,furniture):
                    raise AssertionError(p["pid"])
                if result["either"]:
                    original[p["pid"]] = dict(origin=p["origin"],**result)
                count += 1
                for key, spec in specs.items():
                    try:
                        check_clearance(spec,p["world"],track,boxes,segments=segments)
                    except ValueError as exc:
                        if not str(exc).startswith("Possible collision"):
                            raise
                        flags[key][p["pid"]] = str(exc)
        return dict(rooms=len(rooms),positions=count,possible_collisions=flags,
                    E_intersections=original)


if __name__ == "__main__":
    import sys
    print(json.dumps(audit("--verify" in sys.argv),indent=2))
