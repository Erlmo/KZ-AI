"""在真实 KZ 地图上用 PPO 训练：沿高手录像的路线跑，开局随机取录像中的某一帧。

用法：python train_map.py --steps 50e6 --out runs/map1
日志格式和 train.py 兼容（watch.py 可以直接监控）：
  平均距离 = 训练局平均前进距离；评估 = 从起点出发（不加噪声）最远跑到的路线进度
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from kzsim import Params
from mapenv import Course, KZMapVecEnv, run_from_start


LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")


def write_json(path, data):
    """先写临时文件再替换；Windows 上网页服务器正在读时替换会失败，稍等重试。
    临时文件名带进程号：两个训练进程同时写同一个直播文件时，共用一个临时文件会互相冲突把训练撞崩。
    直播文件写不进去只是网页少更新一次，不能让训练因此崩溃。"""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        for _ in range(40):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05)
    except OSError as e:
        print(f"写 {os.path.basename(path)} 失败（忽略）：{e}", flush=True)
    try:
        os.remove(tmp)
    except OSError:
        pass


def write_course_file(course):
    """静态数据（只写一次）：参考路线和高手录像的逐帧位置，给直播页画路线和"幽灵"对照。"""
    D = course.D
    demo = [[round(float(v), 1) for v in D["org"][k]] for k in range(course.k0, course.k1 + 1)]
    route = [[round(float(v), 1) for v in p[:3]] for p in course.route[::4]]
    with open(os.path.join(LIVE_DIR, "map_course.js"), "w", encoding="utf-8") as f:
        f.write("window.COURSE = ")
        json.dump({"length": course.length, "route": route, "demo": demo}, f, separators=(",", ":"))
        f.write(";\n")


class Log(BaseCallback):
    def __init__(self, course, save_dir, total_steps, eval_every=5):
        super().__init__()
        self.course, self.save_dir, self.eval_every = course, save_dir, eval_every
        self.total_m = total_steps / 1e6
        self.eps = []
        self.rollouts = 0
        self.best = -math.inf
        self.t0 = time.perf_counter()
        self.history = []
        self.snapshot = 0
        self.last_eval = None

    def _swarm(self):
        sim = self.model.get_env().venv.sim
        out = []
        for i in range(sim.n):
            st = sim.state(i)
            out.append([round(st["x"]), round(st["y"]), round(st["z"])])
        return out

    def _write_live(self, done=False):
        el = time.perf_counter() - self.t0
        write_json(os.path.join(LIVE_DIR, "map_live.json"), {
            "status": {"steps_m": self.num_timesteps / 1e6, "total_m": self.total_m, "minutes": el / 60,
                       "kfps": self.num_timesteps / el / 1e3},
            "history": self.history, "swarm": self._swarm(), "eval": self.last_eval,
            "length": self.course.length, "done": done})

    def _on_training_end(self):
        self._write_live(done=True)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "ep_reason" in info:
                self.eps.append((info["ep_end"] - info["ep_start"], info["ep_reason"]))
        return True

    def _on_rollout_end(self):
        self.rollouts += 1
        if not self.eps or self.rollouts % self.eval_every:
            self._write_live()
            return
        eps = self.eps[-2000:]
        self.eps = []
        prog = float(np.mean([e[0] for e in eps]))
        fell = np.mean([e[1] == 2 for e in eps]) * 100
        stall = np.mean([e[1] == 3 for e in eps]) * 100
        fin = sum(e[1] == 4 for e in eps)
        policy = lambda o: self.model.predict(o, deterministic=True)[0]
        res, traj = run_from_start(self.course, policy, record=True)
        self.snapshot += 1
        write_json(os.path.join(LIVE_DIR, "map_eval.json"),
                   {"snapshot": self.snapshot, "steps_m": self.num_timesteps / 1e6, **res, "frames": traj})
        self.last_eval = {"snapshot": self.snapshot, "steps_m": self.num_timesteps / 1e6, **res}
        self.history.append([round(self.num_timesteps / 1e6, 3), round(res["progress"], 1), round(prog, 1),
                             round(float(fell), 1)])
        self._write_live()
        el = time.perf_counter() - self.t0
        std = torch.exp(self.model.policy.log_std).mean().item()
        print(f"步数 {self.num_timesteps / 1e6:6.2f}M | 平均距离 {prog:7.1f} | {self.num_timesteps / el / 1e3:5.1f}k 步/秒 "
              f"| {el / 60:4.1f} 分钟 | 评估 {res['progress']:7.1f} | 全程 {res['frac'] * 100:5.1f}% "
              f"（{res['reason']}，{res['seconds']:.1f}s）| 掉坑 {fell:4.1f}% 卡住 {stall:4.1f}% 到终点 {fin} | 噪声 {std:.3f}",
              flush=True)
        if res["progress"] > self.best:
            self.best = res["progress"]
            self.model.save(os.path.join(self.save_dir, "best_model"))
        self.model.save(os.path.join(self.save_dir, "last_model"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=50e6)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--net", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ep-frames", type=int, default=1000, help="每局最多帧数（100 帧 = 1 秒）")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="runs/map1")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    course = Course()
    print(course.summary())
    env = VecNormalize(KZMapVecEnv(course, args.envs, Params(episode_frames=args.ep_frames), seed=1),
                       norm_obs=False, norm_reward=True, gamma=0.995)
    model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=args.batch, n_epochs=5,
                learning_rate=args.lr, gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[args.net, args.net], log_std_init=-0.5),
                device="cpu", seed=1, verbose=0)
    print(f"开始训练：{args.envs} 个并行环境，共 {args.steps / 1e6:.0f}M 步")
    write_course_file(course)
    model.learn(int(args.steps), callback=Log(course, args.out, args.steps))
    model.save(os.path.join(args.out, "final_model"))
    print("训练完成，模型保存在", args.out)


if __name__ == "__main__":
    main()
