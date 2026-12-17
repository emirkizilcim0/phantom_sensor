"""E1 cluster folds (v6, 14 Dec 2026), frozen BEFORE rendering. Clusters: the 15 S3DIS room-overlap groups and the 48
procedural buildings (one room each) - including clusters without complete primary pairs. 5 folds, balanced greedily
by (source, primary-pair count) so every fold holds S3DIS and procedural clusters; the large dev_19 group (24 pairs)
shares its fold with other clusters. For test fold k: validation = fold (k+1) mod 5, training = the other three.
Shuffled-CSI and shuffled-pose controls draw only from ANOTHER cluster of the SAME partition (train<->train,
val<->val, test<->test); every partition has >= 2 clusters (asserted).
    python simulation/robot_testing/e1_folds.py -> slam_out/v6/e1/folds.json"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
K = 5


def stage1(s):
    return s["kind"] == "empty" or (s["kind"] == "matched" and s["mode"] == "moving" and s["motion"] in ("B", "L"))


def main():
    S = []
    for src, f in (("s3dis", "manifest.json"), ("procedural", "manifest_proc.json")):
        for s in json.loads((ROOT / "slam_out/v6/e1" / f).read_text())["scenario_list"]:
            S.append(dict(s, source=src))
    acc = {(s["room"], s["tx_key"], s["motion"], s["label"]) for s in S if s["kind"] == "matched" and s["mode"] == "moving" and s["motion"] in ("B", "L")}
    pairs = {}
    for (r, t, m, l) in acc:
        if l == 1 and (r, t, m, 0) in acc:
            pairs[r] = pairs.get(r, 0) + 1
    plan_s3 = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())["dev"]
    plan_pr = json.loads((ROOT / "slam_out/v6/e1/plan_proc.json").read_text())["dev"]
    import sys
    sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
    from complex_csi_study import fold_units
    g_s3 = fold_units([r["name"] for r in plan_s3], "group")
    clusters = {}
    for r in plan_s3:
        clusters.setdefault(("s3dis", g_s3[r["name"]]), []).append(r["name"])
    for r in plan_pr:
        clusters.setdefault(("procedural", r["area"]), []).append(r["name"])
    info = [dict(source=src, cluster=c, rooms=sorted(rooms), primary_pairs=sum(pairs.get(x, 0) for x in rooms),
                 stage1_missions=sum(stage1(s) for s in S if s["room"] in rooms)) for (src, c), rooms in clusters.items()]
    folds = [dict(clusters=[], pairs=0, src={"s3dis": 0, "procedural": 0}) for _ in range(K)]
    for src in ("s3dis", "procedural"):                    # source-stratified, largest clusters first
        for c in sorted([x for x in info if x["source"] == src], key=lambda x: (-x["primary_pairs"], x["cluster"])):
            k = min(range(K), key=lambda i: (folds[i]["pairs"], folds[i]["src"][src], i))
            folds[k]["clusters"].append(c["cluster"])
            folds[k]["pairs"] += c["primary_pairs"]
            folds[k]["src"][src] += 1
            c["fold"] = k
    for k in range(K):
        n_cl = len(folds[k]["clusters"])
        pairs_clusters = sum(1 for c in info if c["fold"] == k and c["primary_pairs"] > 0)
        assert n_cl >= 2 and pairs_clusters >= 2, (k, n_cl, pairs_clusters)
    room_fold = {room: c["fold"] for c in info for room in c["rooms"]}
    out = dict(created="14 Dec 2026, before any E1 rendering", K=K, rule="test fold k; validation fold (k+1) % 5; training = the rest; "
               "shuffled controls draw from another cluster of the same partition", clusters=info,
               folds=[dict(fold=k, clusters=f["clusters"], primary_pairs=f["pairs"], s3dis_clusters=f["src"]["s3dis"],
                           procedural_clusters=f["src"]["procedural"]) for k, f in enumerate(folds)], room_fold=room_fold)
    (ROOT / "slam_out/v6/e1/folds.json").write_text(json.dumps(out, indent=1) + "\n")
    for f in out["folds"]:
        print(f)
    print("clusters", len(info), "with pairs", sum(c["primary_pairs"] > 0 for c in info), "total pairs", sum(c["primary_pairs"] for c in info))


if __name__ == "__main__":
    main()
