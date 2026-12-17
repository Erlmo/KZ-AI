"""独立的评估进程：盯着训练目录里的 last.pt，一有新检查点就在 CPU 上从起点跑一局。

和训练进程分开，训练不用停下来等评估（评估一局最长要跑 12000 步，单步推理，很慢）。
输出：
  viewer/map_eval.json         最新一局的完整轨迹（3D 回放用）
  viewer/snaps/                每一局的轨迹和索引（3D 回放的快照下拉框用）
  <run>/eval_summary.json      学习曲线和最新评估结果（训练进程读它，合并进 viewer/map_live.json）
  <run>/best.pt                从起点跑得最远的检查点
训练进程会自动启动它；也可以单独运行：python eval_worker.py --run runs/ppo1
"""
import argparse
import json
import os
import shutil
import time

import torch

from kzsim import ACT_DIM, MAP_OBS_DIM
from mapenv import MAP_NAME, Course, run_from_start
from snaps import add_snapshot
from train_map import LIVE_DIR, write_json


def load_agent(path, hidden):
    from ppo import Agent  # 延迟导入，避免循环
    for _ in range(20):  # 训练进程可能正在写这个文件
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            break
        except Exception:
            time.sleep(0.2)
    else:
        return None, None
    agent = Agent(MAP_OBS_DIM, ACT_DIM, ck.get("args", {}).get("hidden", hidden))
    agent.load_compat(ck["agent"])
    agent.eval()
    return agent, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ppo1")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--poll", type=float, default=1.0)
    args = ap.parse_args()
    torch.set_num_threads(2)

    course = Course()
    ck_path = os.path.join(args.run, "last.pt")
    sum_path = os.path.join(args.run, "eval_summary.json")
    summary = {"history": [], "last_eval": None, "best": None, "snapshot": 0}
    if os.path.exists(sum_path):  # 续训时接着之前的学习曲线
        try:
            summary.update(json.load(open(sum_path, encoding="utf-8")))
        except Exception:
            pass
    last_mtime = 0.0
    gap = float(os.environ.get("KZ_EVAL_GAP", "0"))   # 两次评估至少隔这么多秒（省 CPU 给训练；网页快照会少一些）
    t_last = -1e9
    print(f"评估进程启动，盯着 {ck_path}", flush=True)
    # 接力评估（可选）：runs/relay.txt 每行 "专项模型.pt 起% 止%"，这些路段用专项模型（如攀岩段、长条板子），和实际使用时一致
    relay_txt = os.path.join("runs", "relay.txt" if MAP_NAME == "bkz_goldbhop" else f"relay_{MAP_NAME}.txt")
    relay_seen = [None]

    def load_relay():
        """每次评估前重读（文件改了或专项模型更新了都能马上用上）。"""
        out, desc = [], []
        try:
            for line in open(relay_txt, encoding="utf-8-sig"):
                parts = line.split()
                if len(parts) < 3:
                    continue
                rp, lo, hi = parts[:3]
                ra, _ = load_agent(rp, args.hidden)
                if ra is not None:
                    out.append((ra.act_deterministic, ra.pitch_from_obs, float(lo) / 100 * course.length, float(hi) / 100 * course.length))
                    desc.append(f"{lo}%–{hi}% 用 {rp}")
        except OSError:
            pass
        if desc != relay_seen[0]:
            relay_seen[0] = desc
            for d_ in desc:
                print(f"接力评估：{d_}", flush=True)
        return out

    while True:
        done = os.path.exists(os.path.join(args.run, "DONE"))
        mt = os.path.getmtime(ck_path) if os.path.exists(ck_path) else 0
        if mt and mt != last_mtime and (done or time.perf_counter() - t_last >= gap):
            last_mtime = mt
            t_last = time.perf_counter()
            agent, ck = load_agent(ck_path, args.hidden)
            relay = load_relay()
            if agent is not None:
                t0 = time.perf_counter()
                res, traj = run_from_start(course, agent.act_deterministic, record=True, pitch_fn=agent.pitch_from_obs,
                                           relay=relay)
                steps_m = ck.get("steps", 0) / 1e6
                summary["snapshot"] += 1
                snap = summary["snapshot"]
                write_json(os.path.join(LIVE_DIR, "map_eval.json"),
                           {"snapshot": snap, "steps_m": steps_m, **res, "frames": traj})
                add_snapshot(os.path.basename(os.path.normpath(args.run)), snap, steps_m, res, traj)
                train = ck.get("train_stats", {})
                summary["last_eval"] = {"snapshot": snap, "steps_m": steps_m, **res}
                summary["history"].append([round(steps_m, 3), round(res["progress"], 1),
                                           round(train.get("avg_progress", 0), 1), round(train.get("fell", 0), 1)])
                if summary["best"] is None or res["progress"] > summary["best"]["progress"]:
                    summary["best"] = {"steps_m": steps_m, **res}
                    shutil.copyfile(ck_path, os.path.join(args.run, "best.pt"))
                write_json(sum_path, summary)
                print(f"快照 #{snap}（{steps_m:.1f}M 步）：{res['reason']}，全程 {res['frac'] * 100:.1f}%，"
                      f"{res['seconds']:.1f}s（评估用时 {time.perf_counter() - t0:.1f}s）", flush=True)
                continue  # 评估期间可能又有新检查点，立刻再看
        if done:
            print("训练已结束，评估进程退出", flush=True)
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
