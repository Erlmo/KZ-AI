"""通用自动训练（由 cd_auto.py 改来，任意地图）：一轮轮"失败点补练 + 弱段专项"，每轮评估，直到达到前两张图的水平。

每一轮：
  1. 用上一轮评估（噪声 0.5，100 次）的掉坑位置，挑掉得最多的几个 5% 路段做专项（--focus）
  2. train_fail_loop.ps1：3 段 × 50M 步（每段先收集当前模型的失败前状态当开局）
  3. 评估：噪声 0.5 跑 100 次 + 确定性 20 次；记录最好的模型（runs/<prefix>_best.pt）
达标（噪声完赛 ≥ 75% 且确定性 20/20）或达到最多轮数就停。日志：runs/<prefix>_auto_log.txt（UTF-8）

用法：python map_auto.py --map kzbr_underground --prefix ug --from runs/ugA/last.pt --hidden 512 --ground-penalty 0.01
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
ENV = None  # main() 里按 --map 设置
STYLE = ("--smooth-yaw 0.004 --turn-cap 3.0 --turn-penalty 0.1 --strafe-penalty 0.05 --max-strafes 4 --min-sway 30 --sway-penalty 0.05 --gamma 0.995 "
         "--jump-penalty 0.02 --max-jump-presses 4")
if os.environ.get("KZ_RESIDUAL", "0") not in ("", "0"):  # 录像残差模式：AI 输出的是修正量，按键/转角风格约束不适用（底子就是录像手法）
    STYLE = "--smooth-yaw 0.004 --gamma 0.995"
LOG = STATE = None  # main() 里按 --prefix 设置


def say(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def pid_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0); return True
        except OSError:
            return False
    r = subprocess.run(["powershell", "-NoProfile", "-Command", f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ 'y' }}"],
                       capture_output=True, text=True)
    return "y" in r.stdout


def steps_m(ck):
    return int(torch.load(ck, map_location="cpu", weights_only=False).get("steps", 0) / 1e6) + 1


def evaluate(ck, n, noise):
    # KZ_RELAY="专项.pt:起%:止% 专项2.pt:起%:止%"：评估时这些路段换专项模型接力（和插件一样）
    relays = os.environ.get("KZ_RELAY", "").split()
    r = subprocess.run(["python", "-W", "ignore", "eval_relay.py", ck, *relays, "--n", str(n), "--noise", str(noise)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV)
    out = r.stdout + r.stderr
    m = re.search(r"完赛 (\d+) 次", out)
    fin = int(m.group(1)) if m else 0
    t = re.search(r"平均 ([\d.]+)s", out)
    fails, main_fails = {}, {}
    fm = re.search(r"失败位置：(.*)", out)
    if fm:
        for a, why, cnt in re.findall(r"([\d.]+)–[\d.]+% (\S+) (\d+)", fm.group(1)):
            a = int(float(a))
            fails[int(a)] = fails.get(int(a), 0) + int(cnt)
            if "专项" not in why:  # 专项模型负责段内的失败不让主模型去练
                main_fails[int(a)] = main_fails.get(int(a), 0) + int(cnt)
    # 平均走到的进度（跑完算 100%，掉坑按 5% 段中点）
    prog = (fin * 100 + sum((a + 2.5) * c for a, c in fails.items())) / max(1, n)
    return dict(fin=fin, n=n, rate=fin / n, avg_t=float(t.group(1)) if t else None, fails=fails, main_fails=main_fails, prog=prog,
                text=out.strip().splitlines()[-3:])


def pick_focus(fails, k=3):
    """掉坑最多的 k 个 5% 段，前后各放宽 1%（从更早一点开局）。"""
    top = sorted(((int(a), c) for a, c in fails.items()), key=lambda kv: -kv[1])[:k]
    rs = sorted((max(0, a - 1), min(100, a + 5)) for a, _ in top)
    return ",".join(f"{a}-{b}" for a, b in rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--prefix", required=True, help="每轮输出 runs/<prefix>_r<轮>，最好模型 runs/<prefix>_best.pt")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--ground-penalty", type=float, default=0.005)
    ap.add_argument("--ground-free", default="", help="传给 ppo.py：哪些路段不扣落地停留分（auto = 按高手录像的助跑段）")
    ap.add_argument("--ground-force", default="", help="传给 ppo.py：这些录像时间段（秒）不免扣，逼连跳")
    ap.add_argument("--focus-bc", type=float, default=0.3, help="还跑不完时专项路段模仿高手的系数（0 = 不模仿）")
    ap.add_argument("--bc-until", type=float, default=0.0,
                    help="只有专项路段都在这个进度（%%）之前才模仿高手（之后的路段打法和高手不同，比如要求连跳）")
    ap.add_argument("--ppo-extra", default="", help="原样追加给 ppo.py 的参数（如区域蹲跳设置）")
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--wait-pid", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=100000)  # 不设上限（用户要求"别停"）
    ap.add_argument("--seg", type=int, default=50)
    ap.add_argument("--segs", type=int, default=3)
    a = ap.parse_args()
    global ENV, LOG, STATE
    ENV = dict(os.environ, PYTHONIOENCODING="utf-8", KZ_MAP=a.map, KZ_YAW_JERK="2.0", KZ_YAW_LP="0.4", KZ_EVAL_GAP="40")
    LOG = os.path.join("runs", f"{a.prefix}_auto_log.txt")
    STATE = os.path.join("runs", f"{a.prefix}_auto_state.json")
    best_path = os.path.join("runs", f"{a.prefix}_best.pt")
    while a.wait_pid and pid_alive(a.wait_pid):
        time.sleep(60)
    st = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {"round": 0, "ck": a.src, "best": None}
    ck = st["ck"]
    if st["best"] is None:
        e = evaluate(ck, 100, 0.5)
        d = evaluate(ck, 20, 0.0)
        st["best"] = {"ck": ck, "rate": e["rate"], "prog": e["prog"], "det": d["fin"]}
        st["last_fails"] = e["main_fails"]
        say(f"起点 {ck}：噪声完赛 {e['fin']}/100，平均进度 {e['prog']:.1f}%，确定性 {d['fin']}/20；掉坑 {e['fails']}")
        shutil.copy(ck, best_path)
    # 每轮评估在后台跑，下一轮训练同时开始（不用等评估）：下一轮从刚练完的模型接着练；
    # 评估结果出来后再更新最好模型/专项路段；如果发现练坏了，再下一轮退回最好的模型；达标就停掉正在跑的训练。
    pending = None          # {"r", "ck", "thread", "res"}
    revert = False
    reached = False

    def start_eval(r, ck_):
        p = {"r": r, "ck": ck_, "res": None}

        def run():
            p["res"] = (evaluate(ck_, 100, 0.5), evaluate(ck_, 20, 0.0))
        p["thread"] = threading.Thread(target=run, daemon=True)
        p["thread"].start()
        st["eval_pending"] = [r, ck_]                      # 重启时接着评估
        json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return p

    def process(p):
        """处理一个评估结果；返回 (是否练坏要退回, 是否达标)。"""
        e, d = p["res"]
        say(f"第 {p['r']} 轮结果 {p['ck']}：噪声完赛 {e['fin']}/100（平均 {e['avg_t']}s），平均进度 {e['prog']:.1f}%，"
            f"确定性 {d['fin']}/20（平均 {d['avg_t']}s）；掉坑 {e['fails']}")
        better = (e["rate"], e["prog"]) > (st["best"]["rate"], st["best"]["prog"])
        bad = False
        if better:
            st["best"] = {"ck": p["ck"], "rate": e["rate"], "prog": e["prog"], "det": d["fin"]}
            shutil.copy(p["ck"], best_path)
            say(f"  新的最好模型：{p['ck']}")
        elif e["prog"] < st["best"]["prog"] - 10:   # 练坏了（平均进度比最好的低 10 以上）
            bad = True
            say(f"  平均进度 {e['prog']:.1f}% 比最好的 {st['best']['prog']:.1f}% 低太多，之后退回 {st['best']['ck']}")
        st["last_fails"] = e["main_fails"] or st.get("last_fails", {})
        st.pop("eval_pending", None)
        json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        ok = e["rate"] >= 0.75 and d["fin"] >= 20
        if ok:
            say(f"达标：噪声完赛 {e['fin']}%，确定性 20/20（模型 {p['ck']}，已存为 {best_path}）")
            if not better:
                shutil.copy(p["ck"], best_path)
                st["best"] = {"ck": p["ck"], "rate": e["rate"], "prog": e["prog"], "det": d["fin"]}
        return bad, ok

    if st.get("eval_pending"):                             # 上次停下时还有没评估完的模型
        pr, pck = st["eval_pending"]
        if os.path.exists(pck):
            say(f"接着评估第 {pr} 轮的 {pck}（后台）")
            pending = start_eval(pr, pck)
    while st["round"] < a.max_rounds and not reached:
        st["round"] += 1
        r = st["round"]
        out = f"runs/{a.prefix}_r{r}"
        if revert:
            ck = st["best"]["ck"]
            revert = False
        best_rate = st["best"]["rate"]
        focus = pick_focus(st.get("last_fails", {}))
        fbc = a.focus_bc if best_rate < 0.3 else 0.0           # 还跑不完的时候专项区间带一点模仿高手
        if a.bc_until and focus and max(float(x.split("-")[1]) for x in focus.split(",")) > a.bc_until:
            fbc = 0.0                                           # 专项路段超出了"和高手打法一样"的范围：不模仿
        extra = (f"--focus {focus} --focus-frac 0.4 --focus-bc {fbc} --focus-jitter 4,0.05,3 " if focus else "") + \
                (f"--ground-free {a.ground_free} " if a.ground_free else "") + (f"--ground-force {a.ground_force} " if a.ground_force else "") + f"--hidden {a.hidden} --ground-penalty {a.ground_penalty} --time-penalty 0.002 --reset-noise 0.08 {STYLE} {a.ppo_extra}"
        start = steps_m(ck)
        say(f"===== 第 {r} 轮：{ck} -> {out}（{a.segs}×{a.seg}M，专项 {focus or '无'}，模仿 {fbc}）")
        st["ck"] = ck
        json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if os.name == "nt":
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "train_fail_loop.ps1",
                   "-From", ck, "-Out", out, "-Start", str(start), "-Seg", str(a.seg), "-Rounds", str(a.segs), "-Extra", extra]
        else:  # Linux 云机
            cmd = ["bash", "train_fail_loop.sh", ck, out, str(start), str(a.seg), str(a.segs), extra]
        tr = subprocess.Popen(cmd, env=ENV, stdout=open(f"{out}_log.txt", "w", encoding="utf-8", errors="replace"),
                              stderr=subprocess.STDOUT, start_new_session=(os.name != "nt"))
        seg_seen = set(); seg_q = []
        while tr.poll() is None:
            time.sleep(20)
            for k in range(a.segs - 1):                    # 中间段的模型也评估（最后一段就是 last.pt，下面照旧）
                sp = f"{out}/seg{k}.pt"
                if k not in seg_seen and os.path.exists(sp):
                    seg_seen.add(k); seg_q.append((f"{r}.{k + 1}", sp))
            if pending is None and seg_q:
                pending = start_eval(*seg_q.pop(0))
            if pending and pending["res"] is not None:
                bad, ok = process(pending)
                pending = None
                revert = revert or bad
                if ok:
                    reached = True
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(tr.pid), "/T", "/F"], capture_output=True)
                    else:
                        import signal
                        os.killpg(tr.pid, signal.SIGKILL)
                    say("已达标，停掉正在跑的这一轮训练")
                    break
        if reached:
            break
        while pending or seg_q:                            # 训练比评估先结束：等评估（含中间段）
            if pending is None:
                pending = start_eval(*seg_q.pop(0))
            pending["thread"].join()
            bad, ok = process(pending)
            pending = None
            revert = revert or bad
            if ok:
                reached = True
                break
        if reached:
            break
        new = f"{out}/last.pt"
        if not os.path.exists(new):
            say(f"第 {r} 轮没有产出模型，跳过（看 {out}_log.txt）")
            st["noout"] = st.get("noout", 0) + 1
            if st["noout"] >= 3:
                say("连续 3 轮没有产出模型，训练脚本可能坏了，停止")
                break
            continue
        st["noout"] = 0
        ck = new                                          # 继续从最新的练（PPO 会有波动，最好的另存）
        st["ck"] = ck
        json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        pending = start_eval(r, new)
    if pending and not reached:                            # 到了最多轮数：等最后一轮的评估
        pending["thread"].join()
        process(pending)
    subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)
    json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    say(f"===== {a.map} 自动训练结束：最好 {st['best']}")


if __name__ == "__main__":
    main()
