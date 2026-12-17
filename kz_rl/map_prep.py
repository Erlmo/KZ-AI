"""新图开训前的分类一条龙（12-15 规则）：路段分类 → 跳法分类 → 训练计划。剪读档和 route_audit（要用户点头）在这之前做。
用法：KZ_MAP=xxx python map_prep.py        结果在 runs/types/xxx.txt / xxx_jumps.txt / xxx_plan.txt / xxx_plan.json
"""
import os
import subprocess
import sys

m = os.environ.get("KZ_MAP")
if not m:
    raise SystemExit("先设 KZ_MAP=图名")
env = dict(os.environ)
env.setdefault("KZSIM_DLL", "sim/kzsim_live.dll")   # 带每个梯子俯仰的模拟器（老 dll 会报错）
env.setdefault("PYTHONIOENCODING", "utf-8")
os.makedirs("runs/types", exist_ok=True)
steps = [([sys.executable, "route_types.py", "--out", f"runs/types/{m}.npz", "--list"], f"runs/types/{m}.txt"),
         ([sys.executable, "jump_types.py", "--out", f"runs/types/{m}_jumps.npz", "--list"], f"runs/types/{m}_jumps.txt"),
         ([sys.executable, "type_plan.py"], None)]
for cmd, log in steps:
    print("==", " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = r.stdout + r.stderr
    if log:
        open(log, "w", encoding="utf-8").write(out)
        print("\n".join(l for l in out.splitlines() if not l.startswith(("剪掉", "  ")) or "：" in l[:12])[:3000])
    else:
        print("\n".join(out.splitlines()[:6]))
    if r.returncode:
        raise SystemExit(f"{cmd[1]} 失败（返回 {r.returncode}），看 {log or '上面输出'}")
print(f"完成：计划在 runs/types/{m}_plan.txt，按里面的练法和验收标准训练")
