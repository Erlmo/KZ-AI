#include <random>
// kzai —— Metamod 插件：让训练好的 KZ AI 在真实 CS 1.6 里接管一个 bot 跑图；
//          另外给所有玩家提供 KZ 计时、速度表、跳跃数据、存点读点（不依赖 AMX Mod X）。
//
// 文件：<cstrike>/addons/kzai/policy.bin、route_<地图>.bin（由 kz_rl/export_kzai.py 导出）
// 服务器命令（控制台输入）：
//   kzai_bot          加一个 bot（CT），并设置单机测试需要的服务器参数
//   kzai_go           让 AI 接管 bot，从路线起点开跑
//   kzai_stop         停止
//   kzai_loop 0/1     （12-15 取消：什么都不自动重开，命令保留但不起作用）
//   kzai_dump 0/1     逐帧导出状态/观测/动作到 addons/kzai/dump.csv（校验用）
// 玩家聊天命令：/cp 存点  /tp 读点  /stats 开关跳跃数据  /reset 清计时
//
// 观测和动作必须与 kz_rl/sim/kzsim.cpp 的 map_obs / apply_action 完全一致（训练时就是这么算的）。

#include <winsock2.h>  // 必须在 windows.h（extdll.h 会引入）之前
#include <extdll.h>
#include <meta_api.h>
#include <usercmd.h>
#include <pm_defs.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------- Metamod 全局
meta_globals_t *gpMetaGlobals;
gamedll_funcs_t *gpGamedllFuncs;
mutil_funcs_t *gpMetaUtilFuncs;
enginefuncs_t g_engfuncs;
globalvars_t *gpGlobals;

plugin_info_t Plugin_info = {
    META_INTERFACE_VERSION, "KZ AI", "0.1", __DATE__, "kz_rl", "local", "KZAI", PT_ANYTIME, PT_ANYTIME,
};

static const float PI_F = 3.14159265358979f;
static const float JUMP_FUSER2 = 1315.789429f;
static const float LOOK[4] = {32, 96, 192, 320};
static const float PROBE_D[5] = {24, 48, 80, 128, 192};
static const float PROBE_L[3] = {-40, 0, 40};
enum { OBS = 64, ACT = 8 };  // 上限：旧模型 48 维观测/5 维动作，underground 模型 51 维/6 维（第 6 维开枪）

static std::string g_dir;  // <gamedir>/addons/kzai/

// 只写文件，不往控制台打印：这个修改版客户端挂钩了控制台输出，频繁打印会让游戏崩溃（hw.dll 控制台打印函数里崩）
static int g_console_log = 0;
static void Log(const char *fmt, ...) {
    char buf[1024];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
    if (g_console_log) SERVER_PRINT(buf);
    FILE *f = fopen((g_dir + "kzai_log.txt").c_str(), "a");
    if (f) { fputs(buf, f); fclose(f); }
}

static float wrap_angle(float a) { while (a > PI_F) a -= 2 * PI_F; while (a < -PI_F) a += 2 * PI_F; return a; }
static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ---------------------------------------------------------------- 策略网络
struct Linear { int rows = 0, cols = 0; std::vector<float> w, b; };
struct Policy {
    bool ok = false;
    int nobs = 0, nact = 0;
    std::vector<float> mean, std_;
    Linear a[3], p[3];
} g_pol;
// 分段专项模型（可选，最多 4 个）：policy2.bin + policy2.txt（"起% 止%"）、policy3.bin + policy3.txt …
// 路线进度落在某个专项模型的区间里时由它接管（如攀岩段、长条板子），其余由主模型 policy.bin 负责
static const int MAX_RELAY = 24;   // 12-17 hfr_unshape 接力 21 段；12-16：rocky 接力 10 个专项（12-13 mojito 7 个时是 8）
static Policy g_relay[MAX_RELAY];
static float g_relay_lo[MAX_RELAY], g_relay_hi[MAX_RELAY];
static int g_nrelay = 0;
static float g_yaw_jerk = 0;  // 手的物理限制（度/帧²），limits.txt 里的 yaw_jerk；0 = 不限制
static float g_yaw_lp = 0;    // 手的惯性（limits 里的 yaw_lp，同模拟器 Params.yaw_lp）；0 = 不用
static float g_press[3] = {0, 0, 0}; static int g_has_press = 0;  // limits 里 press_x/y/z：开跑前先走到这里站着按计时按钮
static int g_timer_pass = 0; // limits 里 timer_pass 1：计时按钮在路线上（synergy），开跑不按 E，路过时转头按
static int g_stall = 150;     // 多少帧没进展算卡住（limits 里的 stall，同模拟器 STALL_FRAMES）
static int g_duck_compat = 0;  // 12-13：limits 的 duck_compat 1，见 kzai_ext.inc ext_pm_move
static float g_act_noise = 0;  // 12-13：动作加高斯噪声的标准差（limits 的 act_noise；训练/评估是 log_std×0.3 采样，纯确定性动作在 mojito 上反而 0% 完赛）
static float g_door_delay = 0;  // AI 踩上 bhop 方块后方块停多少秒再下沉（limits 里的 door_delay，同模拟器 Params.door_delay）；0 = 按地图原样

static bool read_linear(FILE *f, Linear &L) {
    if (fread(&L.rows, 4, 1, f) != 1 || fread(&L.cols, 4, 1, f) != 1) return false;
    L.w.resize((size_t)L.rows * L.cols); L.b.resize(L.rows);
    return fread(L.w.data(), 4, L.w.size(), f) == L.w.size() && fread(L.b.data(), 4, L.b.size(), f) == L.b.size();
}
static bool load_policy_file(const std::string &path, Policy &P) {
    P = Policy();
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4]; int n = 0;
    bool ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "KZP1", 4) && fread(&n, 4, 1, f) == 1 && n >= 16 && n <= OBS;  // 平地跳模型 22 维
    P.nobs = n;
    if (ok) {
        P.mean.resize(n); P.std_.resize(n);
        ok = fread(P.mean.data(), 4, n, f) == (size_t)n && fread(P.std_.data(), 4, n, f) == (size_t)n;
        for (int i = 0; ok && i < 3; ++i) ok = read_linear(f, P.a[i]);
        for (int i = 0; ok && i < 3; ++i) ok = read_linear(f, P.p[i]);
    }
    fclose(f);
    P.nobs = n;
    P.nact = ok ? P.a[2].rows : 0;
    P.ok = ok && P.nact >= 5 && P.nact <= ACT && P.a[0].cols == n;
    return P.ok;
}
// 这张图有专用模型（policy_<地图>.bin）就用它，不用接力；没有就用 policy.bin + 接力（goldbhop）
static bool load_policy(const char *map) {
    std::string own = g_dir + "policy_" + map + ".bin";
    bool per_map = false;
    if (FILE *t = fopen(own.c_str(), "rb")) { fclose(t); per_map = true; }
    bool ok = load_policy_file(per_map ? own : g_dir + "policy.bin", g_pol);
    g_yaw_jerk = 0; g_yaw_lp = 0; g_stall = 150; g_timer_pass = 0; g_has_press = 0; g_door_delay = 0; g_act_noise = 0; g_duck_compat = 0;
    std::string lim = g_dir + "limits_" + map + ".txt";
    FILE *lf = fopen(lim.c_str(), "r");
    if (!lf) lf = fopen((g_dir + "limits.txt").c_str(), "r");
    if (lf) {
        char key[32]; float v;
        while (fscanf(lf, "%31s %f", key, &v) == 2) {
            if (!strcmp(key, "yaw_jerk")) g_yaw_jerk = v;
            else if (!strcmp(key, "yaw_lp")) g_yaw_lp = v;
            else if (!strcmp(key, "stall")) g_stall = (int)v;
            else if (!strcmp(key, "timer_pass")) g_timer_pass = (int)v;
            else if (!strcmp(key, "press_x")) { g_press[0] = v; g_has_press |= 1; }
            else if (!strcmp(key, "press_y")) { g_press[1] = v; g_has_press |= 2; }
            else if (!strcmp(key, "press_z")) { g_press[2] = v; g_has_press |= 4; }
            else if (!strcmp(key, "door_delay")) g_door_delay = v;
            else if (!strcmp(key, "act_noise")) g_act_noise = v;
            else if (!strcmp(key, "duck_compat")) g_duck_compat = (int)v;
        }
        fclose(lf);
    }
    Log("[KZAI] policy %s: obs %d act %d; yaw_jerk %.2f yaw_lp %.2f stall %d door_delay %.3f act_noise %.3f duck_compat %d timer_pass %d\n", per_map ? own.c_str() : "policy.bin",
        g_pol.nobs, g_pol.nact, g_yaw_jerk, g_yaw_lp, g_stall, g_door_delay, g_act_noise, g_duck_compat, g_timer_pass);
    g_nrelay = 0;
    // 接力：专用模型用 policy_<地图>_2.bin + .txt …，通用的用 policy2.bin + policy2.txt …
    for (int k = 2; k < 2 + MAX_RELAY; ++k) {
        std::string base = per_map ? g_dir + "policy_" + map + "_" + std::to_string(k) : g_dir + "policy" + std::to_string(k);
        FILE *t = fopen((base + ".txt").c_str(), "r");
        if (!t) continue;
        float lo = 0, hi = 0;
        if (fscanf(t, "%f %f", &lo, &hi) == 2 && load_policy_file(base + ".bin", g_relay[g_nrelay])) {
            g_relay_lo[g_nrelay] = lo / 100.0f; g_relay_hi[g_nrelay] = hi / 100.0f;
            Log("[KZAI] relay: policy%d.bin takes over at %.2f%%-%.2f%% of the route\n", k, lo, hi);
            ++g_nrelay;
        }
        fclose(t);
    }
    return ok;
}
static void lin_fwd(const Linear &L, const float *x, float *y, bool act_tanh) {
    for (int r = 0; r < L.rows; ++r) {
        const float *w = &L.w[(size_t)r * L.cols];
        double s = L.b[r];
        for (int c = 0; c < L.cols; ++c) s += w[c] * x[c];
        y[r] = act_tanh ? (float)std::tanh(s) : (float)s;
    }
}
// 动作（均值，确定性）+ 俯仰角（度）
// frac：当前路线进度（0–1），用来决定由主模型还是分段专项模型出动作
static void policy_forward(const float *obs, float *act, float *pitch_deg, float frac = -1) {
    const Policy *pp = &g_pol;
    for (int k = 0; k < g_nrelay; ++k)
        if (g_relay[k].ok && frac >= g_relay_lo[k] && frac < g_relay_hi[k]) { pp = &g_relay[k]; break; }
    const Policy &P = *pp;
    float x[OBS], out[1];
    static std::vector<float> h1, h2, q1, q2;
    h1.resize(P.a[0].rows); h2.resize(P.a[1].rows); q1.resize(P.p[0].rows); q2.resize(P.p[1].rows);
    for (int i = 0; i < P.nobs; ++i) x[i] = clampf((obs[i] - P.mean[i]) / P.std_[i], -10, 10);
    for (int i = 0; i < ACT; ++i) act[i] = 0;
    lin_fwd(P.a[0], x, h1.data(), true); lin_fwd(P.a[1], h1.data(), h2.data(), true); lin_fwd(P.a[2], h2.data(), act, false);
    for (int i = 0; i < P.nact; ++i) act[i] = clampf(act[i], -1, 1);
    lin_fwd(P.p[0], x, q1.data(), true); lin_fwd(P.p[1], q1.data(), q2.data(), true); lin_fwd(P.p[2], q2.data(), out, false);
    *pitch_deg = std::tanh(out[0]) * 89.0f;
}

// ---------------------------------------------------------------- 路线
struct Route { bool ok = false; std::vector<float> p; int n = 0; float start[12]; std::vector<int> portals; } g_route;  // portals: 每条 4 个 int [传送序号, 来源点下限, 上限, 落点]（12-13）  // p: n*4 (x y z s)

static bool load_route(const char *map) {
    g_route = Route();
    FILE *f = fopen((g_dir + "route_" + map + ".bin").c_str(), "rb");
    if (!f) return false;
    char magic[4]; int n = 0;
    bool ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "KZR1", 4) && fread(&n, 4, 1, f) == 1 && n > 2;
    if (ok) {
        g_route.p.resize((size_t)n * 4);
        ok = fread(g_route.p.data(), 4, g_route.p.size(), f) == g_route.p.size() && fread(g_route.start, 4, 12, f) == 12;
        g_route.n = n;
        // 可选：传送门（route 文件末尾 "KZT1" + m + m*4 int，export_kzai_map.py 12-13 起写）
        int m = 0;
        if (ok && fread(magic, 1, 4, f) == 4 && !memcmp(magic, "KZT1", 4) && fread(&m, 4, 1, f) == 1 && m > 0 && m < 1000) {
            g_route.portals.resize((size_t)m * 4);
            if (fread(g_route.portals.data(), 4, g_route.portals.size(), f) != g_route.portals.size()) g_route.portals.clear();
            Log("[KZAI] route portals: %d\n", (int)g_route.portals.size() / 4);
        }
    }
    fclose(f);
    g_route.ok = ok;
    return ok;
}
static inline const float *RP(int j) { return &g_route.p[(size_t)j * 4]; }

// 在 idx 附近找最近的路线段，返回进度并更新 idx（同 kzsim.cpp route_project）
static float route_project(const float *org, int &idx, int back, int fwd) {
    int n = g_route.n, lo = idx - back < 0 ? 0 : idx - back, hi = idx + fwd > n - 2 ? n - 2 : idx + fwd;
    float best_d = 1e30f, best_s = RP(idx)[3]; int best_j = idx;
    for (int j = lo; j <= hi; ++j) {
        const float *a = RP(j), *b = RP(j + 1);
        float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ap[3] = {org[0] - a[0], org[1] - a[1], org[2] - a[2]};
        float l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        float t = l2 > 0 ? (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2 : 0;
        t = clampf(t, 0, 1);
        float q[3] = {a[0] + ab[0] * t - org[0], a[1] + ab[1] * t - org[1], a[2] + ab[2] * t - org[2]};
        float d = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
        if (d < best_d) { best_d = d; best_j = j; best_s = a[3] + t * (b[3] - a[3]); }
    }
    idx = best_j;
    return best_s;
}
static void route_point_at(int from_idx, float target_s, float *out) {
    int j = from_idx, n = g_route.n;
    while (j < n - 2 && RP(j + 1)[3] < target_s) ++j;
    float seg = RP(j + 1)[3] - RP(j)[3];
    float t = clampf(seg > 0 ? (target_s - RP(j)[3]) / seg : 0, 0, 1);
    for (int k = 0; k < 3; ++k) out[k] = RP(j)[k] + t * (RP(j + 1)[k] - RP(j)[k]);
}

// ---------------------------------------------------------------- 梯子俯仰（12-13 j2s_4tunnels）
// 训练时模拟器在梯子上用每个梯子固定的俯仰（kzsim.LADDER_PITCH_EACH），不看俯视头。游戏里爬梯子的速度取决于俯仰，
// 所以 AI 在梯子上（MOVETYPE_FLY）时，视角俯仰直接用这个梯子训练时的值。
// ladders_<地图>.bin（export_kzai_map.py 导出，顺序同模拟器）："KZL1" + n + n*(mins3, maxs3, 俯仰度 向下为正)
struct LadderBox { float mins[3], maxs[3], pitch; };
static std::vector<LadderBox> g_ladders;
static void load_ladders(const char *map) {
    g_ladders.clear();
    FILE *f = fopen((g_dir + "ladders_" + map + ".bin").c_str(), "rb");
    if (!f) return;
    char magic[4]; int n = 0;
    if (fread(magic, 1, 4, f) == 4 && !memcmp(magic, "KZL1", 4) && fread(&n, 4, 1, f) == 1 && n > 0 && n < 1024)
        for (int i = 0; i < n; ++i) {
            float v[7];
            if (fread(v, 4, 7, f) != 7) break;
            LadderBox L; for (int k = 0; k < 3; ++k) { L.mins[k] = v[k]; L.maxs[k] = v[3 + k]; } L.pitch = v[6];
            g_ladders.push_back(L);
        }
    fclose(f);
    Log("[KZAI] ladders: %d\n", (int)g_ladders.size());
}
// 同模拟器 ladder_find：玩家包围盒和梯子包围盒重叠的第一个梯子
static const LadderBox *ladder_at(edict_t *e) {
    if (g_ladders.empty() || e->v.movetype != MOVETYPE_FLY) return nullptr;
    for (const LadderBox &L : g_ladders) {
        bool in = true;
        for (int k = 0; k < 3 && in; ++k)
            if (e->v.origin[k] + e->v.maxs[k] <= L.mins[k] || e->v.origin[k] + e->v.mins[k] >= L.maxs[k]) in = false;
        if (in) return &L;
    }
    return nullptr;
}

// ---------------------------------------------------------------- 会沉的方块（func_door），给 51 维观测用（同 kzsim.cpp map_obs 的 o[49] o[50]）
// doors_<地图>.bin（export_kzai_map.py 导出，顺序同模拟器）："KZD1" + n + n*(int 模型号, mins3, maxs3, movedir3, movedist)
struct Door { int model; float mins[3], maxs[3], dir[3], dist; edict_t *e; Vector org0; };
static std::vector<Door> g_doors;
static std::vector<std::vector<int>> g_door_cand;  // 每个路线点的候选门
static void load_doors(const char *map) {
    g_doors.clear(); g_door_cand.clear();
    FILE *f = fopen((g_dir + "doors_" + map + ".bin").c_str(), "rb");
    if (!f) return;
    char magic[4]; int n = 0;
    if (fread(magic, 1, 4, f) == 4 && !memcmp(magic, "KZD1", 4) && fread(&n, 4, 1, f) == 1 && n > 0 && n < 4096) {
        for (int i = 0; i < n; ++i) {
            Door d = {};
            float v[10];
            if (fread(&d.model, 4, 1, f) != 1 || fread(v, 4, 10, f) != 10) break;
            for (int k = 0; k < 3; ++k) { d.mins[k] = v[k]; d.maxs[k] = v[3 + k]; d.dir[k] = v[6 + k]; }
            d.dist = v[9];
            char name[16]; snprintf(name, sizeof(name), "*%d", d.model);
            d.e = FIND_ENTITY_BY_STRING(nullptr, "model", name);
            if (FNullEnt(d.e)) d.e = nullptr;
            if (d.e) d.org0 = d.e->v.origin;  // 地图刚加载时方块都在原位
            g_doors.push_back(d);
        }
    }
    fclose(f);
    // 候选门：路线从这一点往前 464 单位内任一路线点水平 64 以内的门（同 sim_set_route）
    if (g_route.ok) {
        g_door_cand.assign(g_route.n, {});
        for (int j = 0; j < g_route.n; ++j)
            for (int di = 0; di < (int)g_doors.size(); ++di) {
                const Door &d = g_doors[di];
                if (d.dist <= 0) continue;
                for (int q = j; q < g_route.n && RP(q)[3] <= RP(j)[3] + 400 + 64; ++q) {
                    const float *pt = RP(q);
                    float dx = std::max({d.mins[0] - pt[0], 0.0f, pt[0] - d.maxs[0]});
                    float dy = std::max({d.mins[1] - pt[1], 0.0f, pt[1] - d.maxs[1]});
                    if (dx * dx + dy * dy < 64 * 64) { g_door_cand[j].push_back(di); break; }
                }
            }
    }
    int found = 0; for (auto &d : g_doors) found += d.e != nullptr;
    Log("[KZAI] doors: %d in file, %d found in map\n", (int)g_doors.size(), found);
}
static float door_pos(const Door &d) {
    if (!d.e || FNullEnt(d.e)) return 0;
    Vector o = d.e->v.origin - d.org0;
    float p = o.x * d.dir[0] + o.y * d.dir[1] + o.z * d.dir[2];
    return p < 0 ? 0 : p;
}
static void door_obs(const float *org, int route_idx, float prog, float &frac, float &pdist) {
    float best = 1e9f;
    frac = 0; pdist = 160.0f;
    if (route_idx < 0 || route_idx >= (int)g_door_cand.size() || g_door_cand[route_idx].empty()) return;
    const auto &cand = g_door_cand[route_idx];
    for (float ahead = 32; ahead <= 320; ahead += 32) {
        float pt[3];
        route_point_at(route_idx, prog + ahead, pt);
        for (int di : cand) {
            const Door &d = g_doors[di];
            float top = d.maxs[2];
            if (top < org[2] - 140 || top > org[2] + 60) continue;
            float dx = std::max({d.mins[0] - pt[0], 0.0f, pt[0] - d.maxs[0]});
            float dy = std::max({d.mins[1] - pt[1], 0.0f, pt[1] - d.maxs[1]});
            float dd = std::sqrt(dx * dx + dy * dy);
            if (dd < 32 && dd + ahead * 0.01f < best) {
                best = dd + ahead * 0.01f;
                frac = door_pos(d) / d.dist;
                float px = std::max({d.mins[0] - org[0], 0.0f, org[0] - d.maxs[0]});
                float py = std::max({d.mins[1] - org[1], 0.0f, org[1] - d.maxs[1]});
                pdist = std::min(160.0f, std::sqrt(px * px + py * py));
            }
        }
    }
}

// ---------------------------------------------------------------- 观测（同 kzsim.cpp map_obs）
static float hull_frac(edict_t *e, const float *a, const float *b, int hull) {
    TraceResult tr;
    TRACE_HULL(a, b, ignore_monsters, hull, e, &tr);
    if (tr.fAllSolid || tr.fStartSolid) return 0.0f;
    return tr.flFraction;
}
static void compute_obs(edict_t *e, float yaw, int route_idx, float prog, float *o, int nobs = 48, int ground_frames = 0) {
    entvars_t &v = e->v;
    const float *org = v.origin, *vel = v.velocity;
    float sp = std::sqrt(vel[0] * vel[0] + vel[1] * vel[1]);
    float va = std::atan2(vel[1], vel[0]);
    bool moving = sp > 1.0f;
    float cy = std::cos(yaw), sy = std::sin(yaw);
    o[0] = sp / 300.0f;
    o[1] = vel[2] / 300.0f;
    o[2] = moving ? std::cos(va - yaw) : 0.0f;
    o[3] = moving ? std::sin(va - yaw) : 0.0f;
    o[4] = (v.flags & FL_ONGROUND) ? 1.0f : 0.0f;
    o[5] = (v.oldbuttons & IN_JUMP) ? 1.0f : 0.0f;
    o[6] = v.fuser2 / JUMP_FUSER2;
    float l3 = std::sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
    o[7] = clampf((1.2f * 250.0f - l3) / 10.0f, -3, 3);
    o[8] = moving ? wrap_angle(va - yaw) / PI_F : 0.0f;
    o[9] = 0.5f;  // 原"剩余时间"，训练里固定为 0.5
    // 新模型（51 维）：地面上正在下蹲 = 1.0（同 kzsim.cpp）
    if (nobs >= 51 && v.bInDuck && (v.flags & FL_ONGROUND)) o[9] = 1.0f;
    for (int q = 0; q < 4; ++q) {
        float pt[3];
        route_point_at(route_idx, prog + LOOK[q], pt);
        float dx = pt[0] - org[0], dy = pt[1] - org[1], dz = pt[2] - org[2];
        o[10 + q * 3] = (dx * cy + dy * sy) / 320.0f;
        o[11 + q * 3] = (-dx * sy + dy * cy) / 320.0f;
        o[12 + q * 3] = dz / 100.0f;
    }
    int hull = (v.flags & FL_DUCKING) ? head_hull : human_hull;
    for (int r = 0; r < 8; ++r) {
        float a = yaw + r * PI_F / 4;
        float end[3] = {org[0] + std::cos(a) * 256, org[1] + std::sin(a) * 256, org[2]};
        o[22 + r] = hull_frac(e, org, end, hull);
    }
    int q = 30;
    for (int d = 0; d < 5; ++d)
        for (int l = 0; l < 3; ++l) {
            float px = org[0] + cy * PROBE_D[d] + sy * PROBE_L[l];
            float py = org[1] + sy * PROBE_D[d] - cy * PROBE_L[l];
            float a[3] = {px, py, org[2]}, b[3] = {px, py, org[2] - 128};
            o[q++] = hull_frac(e, a, b, hull);
        }
    o[45] = (v.flags & FL_DUCKING) ? 1.0f : 0.0f;
    o[46] = v.bInDuck ? 1.0f : 0.0f;
    o[47] = (v.oldbuttons & IN_DUCK) ? 1.0f : 0.0f;
    if (nobs >= 51) {
        o[48] = std::min(ground_frames, 300) / 100.0f;  // 连续在地上多久（秒，最多 3）
        float frac, pdist;
        door_obs(org, route_idx, prog, frac, pdist);
        o[49] = frac;
        o[50] = 1.0f - pdist / 160.0f;
    }
}

// ---------------------------------------------------------------- HUD 文字
static unsigned short FixedUnsigned16(float v, float s) { int o = (int)(v * s); return (unsigned short)(o < 0 ? 0 : (o > 0xFFFF ? 0xFFFF : o)); }
static short FixedSigned16(float v, float s) { int o = (int)(v * s); return (short)(o < -32768 ? -32768 : (o > 32767 ? 32767 : o)); }
// 显示方式：kzai_hud 1 = HUD 彩色文字（TE_TEXTMESSAGE）；2 = 屏幕中央文字 + 聊天框（更稳，部分修改版客户端处理 HUD 文字会崩）；
//           0 = 关；9 = 压力测试（每帧刷 HUD 文字，用来确认崩溃原因）
static int g_hud = 2;
static void hud_to(edict_t *to, int channel, float x, float y, int r, int g, int b, float hold, const char *text) {
    if (g_hud == 0) return;
    if (g_hud == 2) {
        if (channel == 2) CLIENT_PRINTF(to, print_chat, (std::string(text) + "\n").c_str());  // 跳跃数据进聊天框
        else CLIENT_PRINTF(to, print_center, text);                                          // 速度表、结果在屏幕中央
        return;
    }
    MESSAGE_BEGIN(MSG_ONE_UNRELIABLE, SVC_TEMPENTITY, NULL, to);
    WRITE_BYTE(TE_TEXTMESSAGE);
    WRITE_BYTE(channel & 0xFF);
    WRITE_SHORT(FixedSigned16(x, 1 << 13));
    WRITE_SHORT(FixedSigned16(y, 1 << 13));
    WRITE_BYTE(0);
    WRITE_BYTE(r); WRITE_BYTE(g); WRITE_BYTE(b); WRITE_BYTE(255);
    WRITE_BYTE(255); WRITE_BYTE(255); WRITE_BYTE(255); WRITE_BYTE(255);
    WRITE_SHORT(FixedUnsigned16(0.0f, 1 << 8));
    WRITE_SHORT(FixedUnsigned16(0.1f, 1 << 8));
    WRITE_SHORT(FixedUnsigned16(hold, 1 << 8));
    WRITE_STRING(text);
    MESSAGE_END();
}
static bool is_player(edict_t *p) { return p && !p->free && p->pvPrivateData && (p->v.flags & FL_CLIENT) && !(p->v.flags & FL_FAKECLIENT); }
// 发给这个玩家本人，以及正在观战他的人
static void hud_watchers(edict_t *subject, int channel, float x, float y, int r, int g, int b, float hold, const char *text) {
    int si = ENTINDEX(subject);
    for (int i = 1; i <= gpGlobals->maxClients; ++i) {
        edict_t *p = INDEXENT(i);
        if (!is_player(p)) continue;
        if (p == subject || (p->v.iuser1 && p->v.iuser2 == si)) hud_to(p, channel, x, y, r, g, b, hold, text);
    }
}
static void chat_to(edict_t *to, const char *text) { CLIENT_PRINTF(to, print_chat, text); }

// ---------------------------------------------------------------- 每个玩家的 KZ 数据
struct Strafe { float gain; int frames; };
struct PState {
    bool tracked = false, prev_ground = true, in_jump = false, stats_on = false;  // 跳跃数据默认关（聊天消息会进控制台），/stats 打开
    int ground_frames = 0, frames_since_land = 99;
    Vector takeoff, prev_org; float pre = 0, maxspd = 0, last_speed = 0;
    int air = 0, sync = 0, side = 0, nstrafe = 0; bool bhop = false, ducked_takeoff = false;
    Strafe st[24];
    // 计时 / 存点
    bool timing = false; double t_start = 0; float best = 0;
    bool has_cp = false; Vector cp_org, cp_ang; int cps = 0, tps = 0;
    double next_hud = 0;
} g_ps[33];

static void js_takeoff(PState &s, edict_t *e) {
    s.in_jump = true;
    s.takeoff = e->v.origin; s.prev_org = e->v.origin;
    float sp = std::sqrt(e->v.velocity[0] * e->v.velocity[0] + e->v.velocity[1] * e->v.velocity[1]);
    s.pre = sp; s.maxspd = sp; s.last_speed = sp;
    s.air = 0; s.sync = 0; s.side = 0; s.nstrafe = 0;
    s.bhop = s.frames_since_land <= 2;
    s.ducked_takeoff = (e->v.flags & FL_DUCKING) != 0;
    memset(s.st, 0, sizeof(s.st));
}
static void js_air(PState &s, edict_t *e) {
    float sp = std::sqrt(e->v.velocity[0] * e->v.velocity[0] + e->v.velocity[1] * e->v.velocity[1]);
    // 被传送或者走了很远（读点、传送门）：这次不算
    if ((e->v.origin - s.prev_org).Length() > 64 || e->v.movetype != MOVETYPE_WALK) { s.in_jump = false; return; }
    int btn = e->v.button, side = 0;
    if ((btn & IN_MOVELEFT) && !(btn & IN_MOVERIGHT)) side = -1;
    else if ((btn & IN_MOVERIGHT) && !(btn & IN_MOVELEFT)) side = 1;
    if (side && side != s.side) { s.side = side; if (s.nstrafe < 24) s.nstrafe++; }
    if (sp > s.last_speed) s.sync++;
    if (s.nstrafe > 0 && s.nstrafe <= 24) { s.st[s.nstrafe - 1].gain += sp - s.last_speed; s.st[s.nstrafe - 1].frames++; }
    if (sp > s.maxspd) s.maxspd = sp;
    s.air++; s.last_speed = sp;
    s.prev_org = e->v.origin;
}
static void js_land(PState &s, edict_t *e) {
    s.in_jump = false;
    if (!s.stats_on || s.air < 25) return;
    const Vector &cur = e->v.origin;
    // 落在起跳高度时的水平位置：在上一帧和这一帧之间按高度插值
    float dz_prev = s.prev_org.z - s.takeoff.z, dz_cur = cur.z - s.takeoff.z;
    float fx = cur.x, fy = cur.y;
    if (dz_prev > 0 && dz_cur <= 0 && dz_prev - dz_cur > 1e-3f) {
        float f = dz_prev / (dz_prev - dz_cur);
        fx = s.prev_org.x + f * (cur.x - s.prev_org.x); fy = s.prev_org.y + f * (cur.y - s.prev_org.y);
    }
    float dist = std::sqrt((fx - s.takeoff.x) * (fx - s.takeoff.x) + (fy - s.takeoff.y) * (fy - s.takeoff.y)) + 32.0f;
    float dz = cur.z - s.takeoff.z;
    const char *type = s.bhop ? (s.ducked_takeoff ? "SBJ" : "BJ") : (s.ducked_takeoff ? "DJ" : "LJ");
    char text[512], line[64];
    if (std::fabs(dz) < 1.0f)
        snprintf(text, sizeof(text), "%s: %.2f units\nPre %.1f  Max %.1f\nStrafes %d  Sync %d%%\n", type, dist, s.pre, s.maxspd,
                 s.nstrafe, s.air ? s.sync * 100 / s.air : 0);
    else
        snprintf(text, sizeof(text), "%s (%s %.0f): %.2f\nPre %.1f  Max %.1f\nStrafes %d  Sync %d%%\n", type, dz > 0 ? "up" : "drop",
                 std::fabs(dz), dist, s.pre, s.maxspd, s.nstrafe, s.air ? s.sync * 100 / s.air : 0);
    for (int i = 0; i < s.nstrafe && i < 12; ++i) {
        snprintf(line, sizeof(line), "%d: %+.1f (%d)%s", i + 1, s.st[i].gain, s.st[i].frames, (i % 3 == 2) ? "\n" : "   ");
        strncat(text, line, sizeof(text) - strlen(text) - 1);
    }
    int g = dist >= 250 ? 80 : 255, b = dist >= 250 ? 80 : 255;
    hud_watchers(e, 2, 0.70f, 0.30f, 255, g, b, 3.0f, text);
}
// 插件自带的简易 KZ 功能（存点、计时、速度表、跳跃数据）。默认关：用 KZ-Rush 的。
static bool g_kzfeat = false;
static void kz_postthink(edict_t *e) {
    int i = ENTINDEX(e);
    if (i < 1 || i > 32 || e->v.deadflag != DEAD_NO) return;
    PState &s = g_ps[i];
    bool ground = (e->v.flags & FL_ONGROUND) != 0;
    if (!s.tracked) { s.tracked = true; s.prev_ground = ground; }
    if (s.prev_ground && !ground && e->v.velocity[2] > 100) js_takeoff(s, e);
    else if (!ground && s.in_jump) js_air(s, e);
    else if (ground && !s.prev_ground && s.in_jump) js_land(s, e);
    if (ground && !s.prev_ground) s.frames_since_land = 0;
    else if (ground) s.frames_since_land++;
    s.prev_ground = ground;
    // 速度表 + 计时（每 0.1 秒）
    if (gpGlobals->time >= s.next_hud) {
        s.next_hud = gpGlobals->time + 0.1;
        float sp = std::sqrt(e->v.velocity[0] * e->v.velocity[0] + e->v.velocity[1] * e->v.velocity[1]);
        char t[128];
        if (s.timing) {
            double el = gpGlobals->time - s.t_start;
            snprintf(t, sizeof(t), "%.0f u/s\n%d:%05.2f", sp, (int)(el / 60), el - 60 * (int)(el / 60));
        } else snprintf(t, sizeof(t), "%.0f u/s", sp);
        hud_watchers(e, 1, -1.0f, 0.75f, 255, 220, 120, 0.25f, t);
    }
}

// ---------------------------------------------------------------- AI bot
struct Bot {
    edict_t *e = nullptr;
    bool active = false, want_add = false, want_go = false, in_move = false, loop = false, dump = false, ghosted = false, pending = false;
    int route_idx = 0, frame = 0, stall = 0, runs = 0, fins = 0, last_msec = 10, frame_lim = 60000;
    int ground_frames = 0, att_prev = 0, shots = 0, falls = 0;
    float shot_cd = 0;
    edict_t *brk = nullptr;  // 这一步开枪瞄准的玻璃（下一步执行完后补偿打碎）
    bool shot_now = false;   // 这一步要开枪（视角转向瞄准点、松开移动键）
    int shot_return = 0;     // 开枪后下一步：视角转回 AI 自己的朝向
    float prog = 0, best_prog = 0, yaw = 0, pitch = 0, best_time = 0;
    float prev_turn = 0;  // 上一帧实际转角（度），手的物理限制用
    double t0 = 0, acc = 0;
    Vector last_org;
    FILE *dumpf = nullptr;
} g_bot;

static edict_t *find_bot() {
    for (int i = 1; i <= gpGlobals->maxClients; ++i) {
        edict_t *p = INDEXENT(i);
        if (p && !p->free && p->pvPrivateData && (p->v.flags & FL_FAKECLIENT)) return p;
    }
    return nullptr;
}
#include "kzai_ai.inc"
#include "kzai_ext.inc"
#include "kzai_jump.inc"

// ---------------------------------------------------------------- 命令
static void cmd_bot() {
    SERVER_COMMAND("bot_quota 0;bot_stop 1;bot_join_after_player 0;mp_round_infinite 1;mp_freezetime 0;mp_autoteambalance 0;"
                   "mp_limitteams 0;mp_timelimit 0;allow_spectators 1;sv_airaccelerate 10;sv_maxspeed 320;sv_gravity 800;bot_add_ct\n");
    g_bot.want_add = true;
    g_bot.want_go = CMD_ARGC() > 1 && !strcmp(CMD_ARGV(1), "go");
    Log("[KZAI] adding bot...%s\n", g_bot.want_go ? " (auto go)" : "");
}
// AI 跑图期间真人玩家设为可穿过（CS 玩家之间有碰撞，会挡住 AI）；停下后恢复
static void ghost_humans(bool on) {
    for (int i = 1; i <= gpGlobals->maxClients; ++i) {
        edict_t *p = INDEXENT(i);
        if (!is_player(p) || p->v.deadflag != DEAD_NO || p->v.iuser1) continue;
        p->v.solid = on ? SOLID_NOT : SOLID_SLIDEBOX;
    }
    g_bot.ghosted = on;
}
static void cmd_go() {
    if (!g_pol.ok) { Log("[KZAI] policy.bin not loaded\n"); return; }
    if (!g_route.ok) { Log("[KZAI] no route for this map\n"); return; }
    g_bot.e = find_bot();
    if (!g_bot.e) { Log("[KZAI] no bot, run kzai_bot first\n"); return; }
    if (g_bot.e->v.deadflag != DEAD_NO) { Log("[KZAI] bot is dead (wait for respawn)\n"); return; }
    if (g_bot.dump && !g_bot.dumpf) g_bot.dumpf = fopen((g_dir + "dump.csv").c_str(), "w");
    teleport_start(g_bot);
    g_bot.active = true;
    Log("[KZAI] go: %s\n", STRING(g_bot.e->v.netname));
}
static void cmd_stop() { ctl_stop(g_bot); if (g_me.active) ctl_stop(g_me); Log("[KZAI] stopped\n"); }
static void cmd_me() {
    for (int i = 1; i <= gpGlobals->maxClients; ++i) {
        edict_t *p = INDEXENT(i);
        if (is_player(p)) { if (g_me.active) ctl_stop(g_me); else me_start(p); return; }
    }
}
static void cmd_loop() { g_bot.loop = false; Log("[KZAI] loop ignored: auto restart removed (12-15)\n"); }
static void cmd_dump() {
    g_bot.dump = CMD_ARGC() > 1 && atoi(CMD_ARGV(1));
    if (!g_bot.dump && g_bot.dumpf) { fclose(g_bot.dumpf); g_bot.dumpf = nullptr; }
    Log("[KZAI] dump %d\n", g_bot.dump);
}

// ---------------------------------------------------------------- 游戏接口钩子
// 进服自动出生：autorun.cfg 开了 mp_auto_join_team（选队菜单会让这个客户端出问题），但这样不会弹选角色菜单，
// 人就一直没出生（没有 HUD、没有枪）。进服 2 秒后若还没出生，就替玩家加入 CT 并自动选角色；出生后不再管。
static double g_join_at[33];
static int g_join_tries[33];
static void auto_spawn_poll() {
    for (int i = 1; i <= gpGlobals->maxClients && i <= 32; ++i) {
        if (!g_join_at[i] || gpGlobals->time < g_join_at[i]) continue;
        edict_t *p = INDEXENT(i);
        if (!is_player(p) || (p->v.deadflag == DEAD_NO && !p->v.iuser1 && p->v.health > 0) || g_join_tries[i] >= 3) { g_join_at[i] = 0; continue; }
        CLIENT_COMMAND(p, "jointeam 2\n");
        CLIENT_COMMAND(p, "joinclass 5\n");
        Log("[KZAI] auto spawn %s (try %d)\n", STRING(p->v.netname), ++g_join_tries[i]);
        g_join_at[i] = gpGlobals->time + 3.0;
    }
}
// ---------------------------------------------------------------- 方块延迟下沉（door_delay）
// 训练模拟器里 bhop 方块被踩后要停 door_delay 秒才开始沉；真实地图是一碰就沉。
// AI 跑图时把它踩方块的那次 Touch 拦下来，过 door_delay 秒再替它补一次 Touch，让方块按模拟器的时机下沉。
struct DoorHold { edict_t *door, *who; float due; };
static std::vector<DoorHold> g_dhold;
static bool ai_player(edict_t *p) {
    return (g_ext.active && p == g_ext.e) || (g_me.active && p == g_me.e) || (g_bot.active && p == g_bot.e);
}
static void Touch(edict_t *touched, edict_t *other) {
    if (g_door_delay <= 0 || !touched || !other || g_doors.empty() || !ai_player(other)) RETURN_META(MRES_IGNORED);
    bool is_door = false;
    for (auto &d : g_doors) if (d.e == touched) { is_door = true; break; }
    if (!is_door) RETURN_META(MRES_IGNORED);
    if (touched->v.velocity.Length() > 0) RETURN_META(MRES_IGNORED);  // 已经在动
    for (auto &h : g_dhold) if (h.door == touched) RETURN_META(MRES_SUPERCEDE);  // 已经在等
    g_dhold.push_back({touched, other, gpGlobals->time + g_door_delay});
    RETURN_META(MRES_SUPERCEDE);
}
static void door_hold_poll() {
    for (size_t i = 0; i < g_dhold.size();) {
        DoorHold h = g_dhold[i];
        if (gpGlobals->time + 1e-4f < h.due) { ++i; continue; }
        g_dhold[i] = g_dhold.back(); g_dhold.pop_back();
        if (FNullEnt(h.door) || FNullEnt(h.who) || h.door->free) continue;
        MDLL_Touch(h.door, h.who);  // 直接调游戏 DLL，不会再进上面的钩子
    }
}
static void StartFrame() {
    if (g_wr_pending >= 0) { double t = g_wr_pending; g_wr_pending = -1; wr_show_game(t, g_wr_pending_ai); }
    if (g_wr_test) { g_wr_test = 0; wr_show_game(g_wr_time > 0 ? g_wr_time - 1.5 : 83.82, true); }
    ext_poll();
    door_hold_poll();
    auto_spawn_poll();
    ext_watch_buttons();
    if (g_hud == 9) {  // 压力测试：每帧给所有真人玩家发 HUD 文字
        char t[64]; snprintf(t, sizeof(t), "hud stress %.2f", gpGlobals->time);
        for (int i = 1; i <= gpGlobals->maxClients; ++i) { edict_t *p = INDEXENT(i); if (is_player(p)) hud_to(p, 1, -1.0f, 0.6f, 255, 255, 255, 0.2f, t); }
    }
    if (g_bot.want_add) {
        edict_t *b = find_bot();
        if (b && b->v.deadflag == DEAD_NO && b->v.health > 0) {
            g_bot.want_add = false; g_bot.e = b;
            Log("[KZAI] bot ready: %s%s\n", STRING(b->v.netname), g_bot.want_go ? "" : " (type kzai_go)");
            if (g_bot.want_go) { g_bot.want_go = false; cmd_go(); }
        }
    }
    if (g_bot.active) {
        ghost_humans(true);
        // 按真实经过的时间，每满 10 毫秒走一步（窗口在后台时服务器可能只有 30 多帧/秒）
        g_bot.acc += gpGlobals->frametime;
        int steps = 0;
        while (g_bot.active && g_bot.acc >= 0.01 && steps < 8) { bot_frame(); g_bot.acc -= 0.01; ++steps; }
        if (g_bot.acc > 0.05) g_bot.acc = 0.05;  // 卡顿时不要一次补太多
    } else if (g_bot.ghosted) ghost_humans(false);
    RETURN_META(MRES_IGNORED);
}
static void PlayerPostThink_Post(edict_t *e) { me_postthink(e); ext_postthink(e); if (g_kzfeat) kz_postthink(e); RETURN_META(MRES_IGNORED); }
static void PM_Move(struct playermove_s *pm, int server) { ext_pm_move(pm, server); RETURN_META(MRES_IGNORED); }
static void CmdStart(const edict_t *player, const usercmd_t *cmd, unsigned int) { me_cmdstart(player, cmd); ext_cmdstart(player, cmd); RETURN_META(MRES_IGNORED); }
static void Use(edict_t *used, edict_t *other) {
    if (used && other) ext_on_use(used, other);
    if (used && other && !strcmp(STRING(used->v.classname), "func_button")) {
        int i = ENTINDEX(other);
        if (i >= 1 && i <= 32) {
            PState &s = g_ps[i];
            const char *t = STRING(used->v.target);
            if (!strcmp(t, "counter_start")) {
                s.timing = true; s.t_start = gpGlobals->time; s.cps = s.tps = 0;
                if (is_player(other)) chat_to(other, "[KZ] timer started\n");
            } else if (!strcmp(t, "counter_off") && s.timing) {
                s.timing = false;
                float el = (float)(gpGlobals->time - s.t_start);
                if (!s.best || el < s.best) s.best = el;
                char m[160];
                snprintf(m, sizeof(m), "[KZ] %s finished in %d:%05.2f (cp %d, tp %d), best %d:%05.2f\n", STRING(other->v.netname),
                         (int)(el / 60), el - 60 * (int)(el / 60), s.cps, s.tps, (int)(s.best / 60), s.best - 60 * (int)(s.best / 60));
                for (int k = 1; k <= gpGlobals->maxClients; ++k) { edict_t *p = INDEXENT(k); if (is_player(p)) chat_to(p, m); }
                Log("%s", m);
            }
        }
    }
    RETURN_META(MRES_IGNORED);
}
static void ClientCommand(edict_t *e) {
    const char *c = CMD_ARGV(0);
    const char *a1 = CMD_ARGC() > 1 ? CMD_ARGV(1) : "";
    bool say = !strcmp(c, "say") || !strcmp(c, "say_team");
    int i = ENTINDEX(e);
    if (i < 1 || i > 32) RETURN_META(MRES_IGNORED);
    PState &s = g_ps[i];
    std::string m = say ? a1 : c;
    // 装了 KZ-Rush（AMX Mod X）后存点/计时/跳跃数据都交给它，这里的同名命令不再拦截
    if (!g_kzfeat && (m == "/cp" || m == "kz_cp" || m == "/tp" || m == "kz_tp" || m == "/stats" || m == "/reset")) RETURN_META(MRES_IGNORED);
    if (m == "/cp" || m == "kz_cp") {
        if (!(e->v.flags & FL_ONGROUND)) { chat_to(e, "[KZ] can't save in air\n"); RETURN_META(MRES_SUPERCEDE); }
        s.has_cp = true; s.cp_org = e->v.origin; s.cp_ang = e->v.v_angle; s.cps++;
        chat_to(e, "[KZ] checkpoint saved\n"); RETURN_META(MRES_SUPERCEDE);
    }
    if (m == "/tp" || m == "kz_tp") {
        if (!s.has_cp) { chat_to(e, "[KZ] no checkpoint\n"); RETURN_META(MRES_SUPERCEDE); }
        SET_ORIGIN(e, s.cp_org); e->v.velocity = Vector(0, 0, 0); e->v.angles = s.cp_ang; e->v.v_angle = s.cp_ang; e->v.fixangle = 1;
        s.tps++; s.in_jump = false; RETURN_META(MRES_SUPERCEDE);
    }
    if (m == "/stats") { s.stats_on = !s.stats_on; chat_to(e, s.stats_on ? "[KZ] jumpstats on\n" : "[KZ] jumpstats off\n"); RETURN_META(MRES_SUPERCEDE); }
    if (m == "/ai" || m == "kzai_me") { if (g_me.active && g_me.e == e) ctl_stop(g_me); else me_start(e); RETURN_META(MRES_SUPERCEDE); }
    if (m == "/reset") { s.timing = false; chat_to(e, "[KZ] timer reset\n"); RETURN_META(MRES_SUPERCEDE); }
    // 方便在客户端控制台直接用
    if (!strcmp(c, "kzai_bot")) { cmd_bot(); RETURN_META(MRES_SUPERCEDE); }
    if (!strcmp(c, "kzai_go")) { cmd_go(); RETURN_META(MRES_SUPERCEDE); }
    if (!strcmp(c, "kzai_stop")) { cmd_stop(); RETURN_META(MRES_SUPERCEDE); }
    RETURN_META(MRES_IGNORED);
}
static void ClientPutInServer(edict_t *e) {
    int i = ENTINDEX(e);
    if (!(e->v.flags & FL_FAKECLIENT)) {
        Log("[KZAI] player in server: %s\n", STRING(e->v.netname));
        if (i >= 1 && i <= 32) { g_join_at[i] = gpGlobals->time + 2.0; g_join_tries[i] = 0; }
    }
    if (i >= 1 && i <= 32) { bool st = g_ps[i].stats_on; g_ps[i] = PState(); g_ps[i].stats_on = st; }
    RETURN_META(MRES_IGNORED);
}
static void ServerActivate_Post(edict_t *, int, int) {
    const char *map = STRING(gpGlobals->mapname);
    bool r = load_route(map), p = load_policy(map);
    g_dhold.clear();
    load_doors(map);
    load_ladders(map);
    wr_load(map); g_wr_pending = -1; g_end_reach_t = -1;
    Log("[KZAI] map %s: policy %s, route %s (%d points)\n", map, p ? "ok" : "MISSING", r ? "ok" : "none", g_route.n);
    if (r && p && g_pol.nobs >= 51 && g_doors.empty()) Log("[KZAI] WARNING: 51-dim model but no doors_%s.bin\n", map);
    g_bot = Bot(); g_me = Bot(); g_ext = Bot();
    for (auto &s : g_ps) s = PState();
    ext_find_buttons();
    // 可选：地图加载后自动执行 addons/kzai/autorun.cfg（自动测试用）
    FILE *f = fopen((g_dir + "autorun.cfg").c_str(), "r");
    if (f) { fclose(f); SERVER_COMMAND("exec addons/kzai/autorun.cfg\n"); Log("[KZAI] exec autorun.cfg\n"); }
    RETURN_META(MRES_IGNORED);
}
// zbot 自己的移动指令：AI 接管期间一律拦掉
static void RunPlayerMove(edict_t *fake, const float *, float, float, float, unsigned short, byte, byte) {
    if (g_bot.active && fake == g_bot.e && !g_bot.in_move) RETURN_META(MRES_SUPERCEDE);
    RETURN_META(MRES_IGNORED);
}

static DLL_FUNCTIONS g_dll, g_dll_post;
static enginefuncs_t g_eng;

C_DLLEXPORT int GetEntityAPI2(DLL_FUNCTIONS *t, int *ver) {
    if (!t || *ver != INTERFACE_VERSION) { if (ver) *ver = INTERFACE_VERSION; return FALSE; }
    memset(&g_dll, 0, sizeof(g_dll));
    g_dll.pfnStartFrame = StartFrame;
    g_dll.pfnUse = Use;
    g_dll.pfnTouch = Touch;
    g_dll.pfnClientCommand = ClientCommand;
    g_dll.pfnClientPutInServer = ClientPutInServer;
    g_dll.pfnCmdStart = CmdStart;
    g_dll.pfnPM_Move = PM_Move;
    memcpy(t, &g_dll, sizeof(DLL_FUNCTIONS));
    return TRUE;
}
C_DLLEXPORT int GetEntityAPI2_Post(DLL_FUNCTIONS *t, int *ver) {
    if (!t || *ver != INTERFACE_VERSION) { if (ver) *ver = INTERFACE_VERSION; return FALSE; }
    memset(&g_dll_post, 0, sizeof(g_dll_post));
    g_dll_post.pfnPlayerPostThink = PlayerPostThink_Post;
    g_dll_post.pfnServerActivate = ServerActivate_Post;
    memcpy(t, &g_dll_post, sizeof(DLL_FUNCTIONS));
    return TRUE;
}
// 12-15 截 KZ 计时插件的完成消息（见 kzai_ai.inc wr_msg_end）
static void MessageBegin_h(int, int, const float *, edict_t *) { wr_msg_begin(); RETURN_META(MRES_IGNORED); }
static void WriteString_h(const char *s) { wr_msg_string(s); RETURN_META(MRES_IGNORED); }
static void MessageEnd_h() { wr_msg_end(); RETURN_META(MRES_IGNORED); }
C_DLLEXPORT int GetEngineFunctions(enginefuncs_t *t, int *ver) {
    if (!t) return FALSE;
    memset(&g_eng, 0, sizeof(g_eng));
    g_eng.pfnRunPlayerMove = RunPlayerMove;
    g_eng.pfnMessageBegin = MessageBegin_h;
    g_eng.pfnWriteString = WriteString_h;
    g_eng.pfnMessageEnd = MessageEnd_h;
    memcpy(t, &g_eng, sizeof(enginefuncs_t));
    return TRUE;
}

static META_FUNCTIONS g_meta = {nullptr, nullptr, GetEntityAPI2, GetEntityAPI2_Post, nullptr, nullptr, GetEngineFunctions, nullptr};

C_DLLEXPORT int Meta_Query(char *, plugin_info_t **plinfo, mutil_funcs_t *mutil) {
    *plinfo = &Plugin_info;
    gpMetaUtilFuncs = mutil;
    return TRUE;
}
C_DLLEXPORT int Meta_Attach(PLUG_LOADTIME, META_FUNCTIONS *tbl, meta_globals_t *mg, gamedll_funcs_t *gf) {
    gpMetaGlobals = mg; gpGamedllFuncs = gf;
    char gamedir[260];
    GET_GAME_DIR(gamedir);
    g_dir = std::string(gamedir) + "/addons/kzai/";
    memcpy(tbl, &g_meta, sizeof(META_FUNCTIONS));
    REG_SVR_COMMAND("kzai_bot", cmd_bot);
    REG_SVR_COMMAND("kzai_wrtest", [] { g_wr_test = 1; });
    REG_SVR_COMMAND("kzai_go", cmd_go);
    REG_SVR_COMMAND("kzai_stop", cmd_stop);
    REG_SVR_COMMAND("kzai_loop", cmd_loop);
    REG_SVR_COMMAND("kzai_dump", cmd_dump);
    REG_SVR_COMMAND("kzai_me", cmd_me);
    REG_SVR_COMMAND("kzai_fixmsec", [] { g_fixmsec = 0; Log("[KZAI] fixmsec is always 0 (12-15: game fps_max 99.4)\n"); });
    REG_SVR_COMMAND("kzai_console", [] { if (CMD_ARGC() > 1) g_console_log = atoi(CMD_ARGV(1)); });
    REG_SVR_COMMAND("kzai_hud", [] { if (CMD_ARGC() > 1) g_hud = atoi(CMD_ARGV(1)); Log("[KZAI] hud mode %d\n", g_hud); });
    ext_net_init();
    Log("[KZAI] loaded (dir %s)\n", g_dir.c_str());
    return TRUE;
}
C_DLLEXPORT int Meta_Detach(PLUG_LOADTIME, PL_UNLOAD_REASON) {
    if (g_bot.dumpf) fclose(g_bot.dumpf);
    return TRUE;
}
C_DLLEXPORT void WINAPI GiveFnptrsToDll(enginefuncs_t *pengfuncsFromEngine, globalvars_t *pGlobals) {
    memcpy(&g_engfuncs, pengfuncsFromEngine, sizeof(enginefuncs_t));
    gpGlobals = pGlobals;
}
