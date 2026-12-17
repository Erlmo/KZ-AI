"""快照库：每局评估/回放的完整轨迹存成 viewer/snaps/<id>.json，索引在 viewer/snaps/index.json。
3D 回放页面的下拉框读这个索引，选中后加载对应轨迹。"""
import json
import os
import re
import time

from train_map import LIVE_DIR, write_json

SNAP_DIR = os.path.join(LIVE_DIR, "snaps")
INDEX = os.path.join(SNAP_DIR, "index.json")


def _read_index():
    try:
        return json.load(open(INDEX, encoding="utf-8"))
    except Exception:
        return []


PITCH_COL, PITCH_A = 12, 0.1


def smooth_pitch(traj, a=PITCH_A):
    """（已不在保存时调用：俯视头训练时就带平滑约束，模型输出本身不抖，见 pitch_smooth.py）
    俯仰角（每行第 13 列）再过一道双重指数平滑：模型逐帧给的俯仰角来回抖（每秒约 28 次反向），
    画面上下晃；人手看上下是慢慢移动的。平滑后约滞后 0.2 秒，只影响回放观感，不影响移动。"""
    rows = [r for r in traj if isinstance(r, list) and len(r) > PITCH_COL]
    if not rows:
        return traj
    p1 = p2 = float(rows[0][PITCH_COL])
    for r in rows:
        p1 += a * (float(r[PITCH_COL]) - p1)
        p2 += a * (p1 - p2)
        r[PITCH_COL] = round(p2, 1)
    return traj


def add_snapshot(run, snap, steps_m, res, traj, note="", map_name=None):
    """存一局轨迹并登记到索引。run: 训练目录名（如 focus6b）；snap: 该目录下的快照序号；note: 备注（如"带随机性"）；
    map_name: 地图（回放页面只列出当前地图的快照）。"""
    map_name = map_name or os.environ.get("KZ_MAP", "") or "bkz_goldbhop"
    os.makedirs(SNAP_DIR, exist_ok=True)
    sid = re.sub(r"[^\w.-]", "_", f"{run}_{snap}")
    write_json(os.path.join(SNAP_DIR, sid + ".json"),
               {"snapshot": snap, "steps_m": steps_m, **res, "frames": traj, "run": run, "note": note})
    idx = [e for e in _read_index() if e.get("id") != sid]
    idx.append({"id": sid, "run": run, "snapshot": snap, "steps_m": round(steps_m, 2), "seconds": res["seconds"],
                "reason": res["reason"], "frac": round(res["frac"], 4), "note": note, "map": map_name,
                "time": time.time()})
    idx = _prune(idx)
    idx.sort(key=lambda e: (e["steps_m"], e["run"], str(e["snapshot"])))
    write_json(INDEX, idx)
    return sid


KEEP_LAST, KEEP_BEST = 30, 5


def _prune(idx):
    """每个训练目录只保留最近 KEEP_LAST 个快照 + 最快的 KEEP_BEST 个完赛快照，其余连文件一起删掉（评估每 1.3M 步就存一个）。
    手动补录的（快照名不是数字，如 last-确定性）不删。"""
    keep, drop = [], []
    for run in {e["run"] for e in idx}:
        es = [e for e in idx if e["run"] == run]
        auto = sorted([e for e in es if isinstance(e["snapshot"], int)], key=lambda e: e["steps_m"])
        fin = sorted([e for e in auto if e["reason"] == "到终点"], key=lambda e: e["seconds"])[:KEEP_BEST]
        ids = {e["id"] for e in auto[-KEEP_LAST:]} | {e["id"] for e in fin}
        for e in es:
            (keep if (not isinstance(e["snapshot"], int) or e["id"] in ids) else drop).append(e)
    for e in drop:
        try:
            os.remove(os.path.join(SNAP_DIR, e["id"] + ".json"))
        except OSError:
            pass
    return keep
