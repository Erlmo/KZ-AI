"""把 CS 的 demo（.dem）转成带声音的 mp4。

画面：CS 引擎自带的 startmovie 逐帧渲染（不是录屏，按固定帧率，不掉帧）。每出一帧就送进 ffmpeg（N 卡 HEVC/H.264）
      然后删掉，硬盘上只留几帧。这个客户端的 startmovie 只出图片、不出声音（反汇编确认过）。
声音：再按正常速度回放一遍 demo，用 kzcap.exe 录系统声音（WASAPI 回环）并同时记录屏幕缩略图，
      两者用同一个高精度时钟；把缩略图和逐帧渲染的画面比对，算出精确的时间差，再把声音对齐合进去。
注意：第二遍回放时电脑上别的声音（通知、音乐）也会被录进去。会关闭正在运行的 CS；不会改游戏的分辨率设置。

用法：python demo2video.py kzai_20261208_152226 [--fps 60] [--cq 20] [--codec hevc|h264] [--nosound] [--out 路径.mp4]
"""
import argparse
import glob
import os
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CS = os.environ.get("KZAI_CS_DIR", r"D:\Games\Counter-Strike 1.6") + r""
GAME = os.path.join(CS, "cstrike")
TMP = "kzaimov"   # startmovie 的临时文件名前缀
TW, TH = 32, 18   # 对齐用缩略图尺寸（和 kzcap.exe 一致）


def demo_seconds(path):
    d = open(path, 'rb').read()
    if d[:8] != b'HLDEMO\x00\x00':
        sys.exit(f"不是 CS demo：{path}")
    dir_off = struct.unpack_from('<i', d, 540)[0]
    n = struct.unpack_from('<i', d, dir_off)[0]
    return sum(struct.unpack_from('<f', d, dir_off + 4 + i * 92 + 76)[0] for i in range(n))


def find_ffmpeg():
    c = sorted(glob.glob(r"D:\JianyingPro\*\ffmpeg.exe"), reverse=True)
    if c:
        return c[0]
    for p in os.environ.get("PATH", "").split(os.pathsep):
        f = os.path.join(p, "ffmpeg.exe")
        if os.path.exists(f):
            return f
    sys.exit("找不到 ffmpeg.exe")


def kill_cs():
    subprocess.run(["taskkill", "/F", "/IM", "cstrike.exe"], capture_output=True)
    time.sleep(2)


def bmp_thumb(data):
    """24 位 BMP → 32x18 灰度缩略图（块平均），和 kzcap 的灰度公式一致。"""
    off = struct.unpack_from('<I', data, 10)[0]
    w, h = struct.unpack_from('<ii', data, 18)
    bpp = struct.unpack_from('<H', data, 28)[0] // 8
    row = (w * bpp + 3) & ~3
    img = np.frombuffer(data, np.uint8, count=row * abs(h), offset=off).reshape(abs(h), row)[:, :w * bpp].reshape(abs(h), w, bpp)
    if h > 0:
        img = img[::-1]
    g = (img[..., 0].astype(np.float32) * 29 + img[..., 1] * 150 + img[..., 2] * 77) / 256
    hh, ww = (g.shape[0] // TH) * TH, (g.shape[1] // TW) * TW
    return g[:hh, :ww].reshape(TH, hh // TH, TW, ww // TW).mean(axis=(1, 3)).astype(np.float32)


def render_video(name, fps, need, ff, vargs, video_tmp):
    """第一遍：startmovie 逐帧渲染 + 编码；返回每帧缩略图。"""
    for f in glob.glob(os.path.join(GAME, TMP + "*")) + glob.glob(os.path.join(CS, TMP + "*")):
        os.remove(f)
    kill_cs()
    game = subprocess.Popen([os.path.join(CS, "cstrike.exe"), "-game", "cstrike", "+playdemo", name,
                             "+startmovie", TMP, str(fps)], cwd=CS)
    enc, thumbs, folder = None, [], None
    frame, t_last, first = 0, time.time(), 0
    try:
        while len(thumbs) < need:
            if folder is None:
                for d in (GAME, CS):
                    for k in (0, 1):
                        if os.path.exists(os.path.join(d, f"{TMP}{k:05d}.bmp")):
                            folder, frame, first = d, k, k
                            break
                    if folder:
                        break
                if folder is None:
                    if time.time() - t_last > 90:
                        sys.exit("90 秒内没有出现画面帧：startmovie 可能被禁用了")
                    time.sleep(0.2)
                    continue
            cur = os.path.join(folder, f"{TMP}{frame:05d}.bmp")
            nxt = os.path.join(folder, f"{TMP}{frame + 1:05d}.bmp")
            if os.path.exists(nxt) or (os.path.exists(cur) and time.time() - t_last > 3):  # 下一帧出现 = 这一帧写完
                data = open(cur, 'rb').read()
                if enc is None:
                    w, h = struct.unpack_from('<ii', data, 18)
                    print(f"画面 {w}x{abs(h)}，开始渲染并编码")
                    enc = subprocess.Popen([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-c:v", "bmp",
                                            "-framerate", str(fps), "-i", "-"] + vargs + ["-pix_fmt", "yuv420p", video_tmp],
                                           stdin=subprocess.PIPE)
                enc.stdin.write(data)
                thumbs.append(bmp_thumb(data))
                os.remove(cur)
                frame += 1
                t_last = time.time()
                if len(thumbs) % (fps * 10) == 0:
                    print(f"  画面 {len(thumbs)}/{need} 帧")
            else:
                if game.poll() is not None and not os.path.exists(cur):
                    break
                if time.time() - t_last > 60:
                    print("60 秒没有新帧，结束")
                    break
                time.sleep(0.003)
    finally:
        kill_cs()
        if enc:
            enc.stdin.close()
            enc.wait()
        for f in glob.glob(os.path.join(folder or GAME, TMP + "*.bmp")):
            os.remove(f)
    if not thumbs:
        sys.exit("没有得到任何画面")
    return np.stack(thumbs)


def capture_audio(name, secs, prefix):
    """第二遍：正常速度回放，kzcap 录声音 + 屏幕缩略图（同一时钟）。"""
    kill_cs()
    cap = subprocess.Popen([os.path.join(HERE, "kzcap.exe"), prefix, str(secs + 35)])
    time.sleep(1)
    subprocess.Popen([os.path.join(CS, "cstrike.exe"), "-game", "cstrike", "+playdemo", name], cwd=CS)
    print(f"正常速度回放并录声音（约 {secs + 35:.0f} 秒）...")
    cap.wait()
    kill_cs()
    t0, rate, ch = open(prefix + "_audio.txt").read().split()
    raw = open(prefix + "_frames.bin", 'rb').read()
    rec = np.frombuffer(raw, dtype=np.dtype([('t', '<i8'), ('px', 'u1', TW * TH)]))
    return int(t0), rec['t'].astype(np.int64), rec['px'].reshape(-1, TH, TW).astype(np.float32)


def align(A, fps, tB, B):
    """找出渲染画面第 0 帧对应的屏幕捕获时刻（QPC，100ns）。"""
    # 把捕获的缩略图按 1/fps 重采样（取当时屏幕上显示的那一帧）
    grid = np.arange(tB[0], tB[-1], 1e7 / fps).astype(np.int64)
    idx = np.clip(np.searchsorted(tB, grid, side='right') - 1, 0, len(tB) - 1)
    Bg = B[idx]
    # 每个像素位置标准化，消除两种缩放方式的细微亮度差
    def z(x):
        f = x.reshape(len(x), -1)
        return (f - f.mean(0)) / (f.std(0) + 1e-3)
    a, b = z(A), z(Bg)
    # 粗搜：每 4 帧取一帧；再在附近逐帧细搜
    def err(k, step):
        n = min(len(a), len(b) - k)
        if n < len(a) * 0.8 or k < 0:
            return np.inf
        return np.abs(a[:n:step] - b[k:k + n:step]).mean()
    kmax = len(b) - int(len(a) * 0.8)
    coarse = [(err(k, 4), k) for k in range(0, max(1, kmax), 2)]
    _, k0 = min(coarse)
    fine = [(err(k, 1), k) for k in range(max(0, k0 - 6), min(kmax, k0 + 7))]
    e, k = min(fine)
    print(f"对齐：渲染第 0 帧 = 回放第 {k} 帧（误差 {e:.3f}，粗搜次优 {sorted(coarse)[1][0]:.3f}）")
    return int(grid[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("demo")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--cq", type=int, default=20, help="画质：越小越清晰、文件越大（16–30）")
    ap.add_argument("--codec", choices=["hevc", "h264"], default="hevc", help="hevc 同画质更小（默认）；h264 兼容性最好")
    ap.add_argument("--nosound", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.demo))[0]
    dem = os.path.join(GAME, name + ".dem")
    if not os.path.exists(dem):
        sys.exit(f"找不到 {dem}")
    secs = demo_seconds(dem)
    need = int(secs * a.fps) + a.fps
    out = a.out or os.path.join(os.environ["USERPROFILE"], "Videos", "KZAI", name + ".mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ff = find_ffmpeg()
    if a.codec == "h264":
        vargs = ["-c:v", "h264_nvenc", "-profile:v", "high"]
    else:
        vargs = ["-c:v", "hevc_nvenc", "-tag:v", "hvc1"]
    vargs += ["-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(a.cq), "-b:v", "0", "-maxrate", "40M", "-bufsize", "80M",
              "-spatial-aq", "1", "-temporal-aq", "1"]
    print(f"demo {name}：{secs:.1f} 秒，{a.fps} 帧，{a.codec} cq {a.cq}")

    video_tmp = out + ".video.mp4"
    A = render_video(name, a.fps, need, ff, vargs, video_tmp)

    if a.nosound:
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", video_tmp, "-c", "copy", "-movflags", "+faststart", out], check=True)
    else:
        prefix = os.path.join(os.environ["TEMP"], "kzai_audio_" + name)
        t_audio, tB, B = capture_audio(name, secs, prefix)
        t_video0 = align(A, a.fps, tB, B)
        off = (t_video0 - t_audio) / 1e7  # 视频第 0 帧在 wav 里的位置（秒）
        print(f"声音偏移 {off:.3f} 秒")
        if off >= 0:
            ain = ["-ss", f"{off:.4f}", "-i", prefix + ".wav"]
            af = []
        else:
            ain = ["-i", prefix + ".wav"]
            af = ["-af", f"adelay={int(-off * 1000)}:all=1"]
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", video_tmp] + ain +
                       ["-map", "0:v", "-map", "1:a", "-c:v", "copy"] + af +
                       ["-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out], check=True)
        for s in (".wav", "_audio.txt", "_frames.bin"):
            if os.path.exists(prefix + s):
                os.remove(prefix + s)
    os.remove(video_tmp)
    print(f"已保存：{out}（{os.path.getsize(out) / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
