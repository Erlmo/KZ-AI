// 12-14 读内存版"大脑"（启动器里用）：不依赖 kzai.dll。
//   读游戏内存（只读）拿玩家和门的状态 → 用 sim/kzsim_live.dll（和训练同一份模拟器代码）算 51 维观测
//   → 跑和插件同样格式的模型（policy_<地图>.bin + 接力）→ 动作。
// 第一阶段"影子模式"：插件照常开车，这里每帧同时算一份动作，只写 memread/shadow.csv，和插件的 dump_exe.csv 逐帧对比。
#pragma once
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace brain {

// ---------------------------------------------------------------- 游戏内存（NextClient hw.dll，IDA 映像基址 0x1D00000）
static const uintptr_t IB = 0x1D00000, A_MAXED = 0x2543D5C, A_EDICTS = 0x2543D60;
static const uintptr_t A_SVNAME = 0x2508130, A_SVTIME = 0x2508110;   // sv.time（double，SV_Physics 末尾加一帧；IDA 里存档用它算"分:秒"）
static const uintptr_t A_SVNAME_ = 0;   // sv.name[64]（server_t；+0xC0 是 sv.modelname "maps/<图>.bsp"）
static const int EDICT_SIZE = 804, EV = 128;
// entvars_t 偏移（HLSDK）
enum { O_BUTTON = 384, O_ORIGIN = 8, O_VELOCITY = 32, O_VANGLE = 116, O_MINS = 220, O_MAXS = 232, O_MOVETYPE = 264, O_HEALTH = 352,
       O_VIEWOFS = 372, O_FLAGS = 420, O_BINDUCK = 544, O_DUCKTIME = 556, O_OLDBUTTONS = 572, O_FUSER2 = 600 };
static const int FL_ONGROUND = 1 << 9, FL_DUCKING = 1 << 14, IN_JUMP = 1 << 1, IN_DUCK = 1 << 2;

struct Game {
    DWORD pid = 0;
    HANDLE h = nullptr;
    uintptr_t hw = 0;
    bool open() {
        close();
        HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (s == INVALID_HANDLE_VALUE) return false;
        PROCESSENTRY32W e = {sizeof(e)};
        for (BOOL ok = Process32FirstW(s, &e); ok; ok = Process32NextW(s, &e))
            if (!_wcsicmp(e.szExeFile, L"cstrike.exe")) { pid = e.th32ProcessID; break; }
        CloseHandle(s);
        if (!pid) return false;
        s = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid);
        if (s == INVALID_HANDLE_VALUE) { pid = 0; return false; }
        MODULEENTRY32W me = {sizeof(me)};
        for (BOOL ok = Module32FirstW(s, &me); ok; ok = Module32NextW(s, &me))
            if (!_wcsicmp(me.szModule, L"hw.dll")) { hw = (uintptr_t)me.modBaseAddr; break; }
        CloseHandle(s);
        if (!hw) { pid = 0; return false; }
        h = OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        return h != nullptr;
    }
    void close() { if (h) CloseHandle(h); h = nullptr; pid = 0; hw = 0; }
    bool read(uintptr_t a, void *out, size_t n) {
        SIZE_T got = 0;
        return h && ReadProcessMemory(h, (LPCVOID)a, out, n, &got) && got == n;
    }
    bool edicts(int &maxe, uint32_t &arr) {
        uint32_t v[2];
        if (!read(hw + A_MAXED - IB, v, 8)) return false;
        maxe = (int)v[0]; arr = v[1];
        return arr != 0 && maxe > 0 && maxe < 8192;
    }
    // 当前地图名（服务器还没开图时返回空串）；用 sv.modelname 交叉核对，防止地址不对
    std::string map_name() {
        char n[65] = {}, m[65] = {};
        if (!read(hw + A_SVNAME - IB, n, 64) || !read(hw + A_SVNAME + 0xC0 - IB, m, 64)) return "";
        std::string a(n), b(m);
        if (a.empty() || b != "maps/" + a + ".bsp") return "";
        return a;
    }
    bool sv_time(double &t) { return read(hw + A_SVTIME - IB, &t, 8) && t >= 0 && t < 1e7; }
    // idx 号实体的 entvars（676 字节）；实体空着返回 false
    bool entvars(uint32_t arr, int idx, unsigned char *ev) {
        unsigned char e[EDICT_SIZE];
        if (!read((uintptr_t)arr + (uintptr_t)EDICT_SIZE * idx, e, EDICT_SIZE)) return false;
        int fr; memcpy(&fr, e, 4);
        if (fr) return false;
        memcpy(ev, e + EV, EDICT_SIZE - EV);
        return true;
    }
};
template <class T> static T at(const unsigned char *ev, int off) { T v; memcpy(&v, ev + off, sizeof(T)); return v; }

// ---------------------------------------------------------------- 模型（同 kzai.cpp：KZP1，actor 3 层 + 俯仰 3 层）
struct Linear { int rows = 0, cols = 0; std::vector<float> w, b; };
struct Policy { bool ok = false; int nobs = 0, nact = 0; std::vector<float> mean, std_; Linear a[3], p[3]; };
static bool read_linear(FILE *f, Linear &L) {
    if (fread(&L.rows, 4, 1, f) != 1 || fread(&L.cols, 4, 1, f) != 1 || L.rows <= 0 || L.cols <= 0 || L.rows > 4096 || L.cols > 4096) return false;
    L.w.resize((size_t)L.rows * L.cols); L.b.resize(L.rows);
    return fread(L.w.data(), 4, L.w.size(), f) == L.w.size() && fread(L.b.data(), 4, L.b.size(), f) == L.b.size();
}
static bool load_policy_file(const std::wstring &path, Policy &P) {
    P = Policy();
    FILE *f = _wfopen(path.c_str(), L"rb");
    if (!f) return false;
    char magic[4]; int n = 0;
    bool ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "KZP1", 4) && fread(&n, 4, 1, f) == 1 && n >= 16 && n <= 64;
    if (ok) {
        P.nobs = n; P.mean.resize(n); P.std_.resize(n);
        ok = fread(P.mean.data(), 4, n, f) == (size_t)n && fread(P.std_.data(), 4, n, f) == (size_t)n;
        for (int i = 0; ok && i < 3; ++i) ok = read_linear(f, P.a[i]);
        for (int i = 0; ok && i < 3; ++i) ok = read_linear(f, P.p[i]);
    }
    fclose(f);
    P.nact = ok ? P.a[2].rows : 0;
    P.ok = ok && P.nact >= 5 && P.nact <= 8 && P.a[0].cols == n;
    return P.ok;
}
static void lin_fwd(const Linear &L, const float *x, float *y, bool act_tanh) {
    for (int r = 0; r < L.rows; ++r) {
        const float *w = &L.w[(size_t)r * L.cols];
        double s = L.b[r];
        for (int c = 0; c < L.cols; ++c) s += w[c] * x[c];
        y[r] = act_tanh ? (float)std::tanh(s) : (float)s;
    }
}
static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static void forward(const Policy &P, const float *obs, float *act, float *pitch_deg) {
    float x[64], out[1];
    std::vector<float> h1(P.a[0].rows), h2(P.a[1].rows), q1(P.p[0].rows), q2(P.p[1].rows);
    for (int i = 0; i < P.nobs; ++i) x[i] = clampf((obs[i] - P.mean[i]) / P.std_[i], -10, 10);
    for (int i = 0; i < 8; ++i) act[i] = 0;
    lin_fwd(P.a[0], x, h1.data(), true); lin_fwd(P.a[1], h1.data(), h2.data(), true); lin_fwd(P.a[2], h2.data(), act, false);
    for (int i = 0; i < P.nact; ++i) act[i] = clampf(act[i], -1, 1);
    lin_fwd(P.p[0], x, q1.data(), true); lin_fwd(P.p[1], q1.data(), q2.data(), true); lin_fwd(P.p[2], q2.data(), out, false);
    *pitch_deg = std::tanh(out[0]) * 89.0f;
}

// ---------------------------------------------------------------- 模拟器（sim/kzsim_live.dll）
struct SimApi {
    HMODULE dll = nullptr;
    int (*n_params)() = nullptr; int (*state_dim)() = nullptr;
    void *(*create)(int, const float *, unsigned) = nullptr; void (*destroy)(void *) = nullptr;
    void (*load_map)(void *, const float *, int, const int *, int, const float *, int, const float *, int, const float *, float) = nullptr;
    void (*set_route)(void *, const float *, int, const float *, int) = nullptr;
    void (*map_reset_one)(void *, int, int, float *) = nullptr;
    void (*reset_doors)(void *, int) = nullptr;
    void (*get_state)(void *, int, float *) = nullptr; void (*set_state)(void *, int, const float *) = nullptr;
    void (*map_observe)(void *, int, int, float *) = nullptr;
    float (*map_progress)(void *, int) = nullptr; int (*route_idx)(void *, int) = nullptr;
    void (*set_door_pos)(void *, int, const float *, int) = nullptr; int (*door_count)(void *) = nullptr;
    void (*set_ladders)(void *, const float *, int) = nullptr; void (*set_ladder_pitch)(float) = nullptr;
    void (*set_ladder_pitches)(void *, const float *, int) = nullptr; void (*set_portals)(void *, const int *, int) = nullptr;
    void (*trace)(void *, int, const float *, const float *, float *) = nullptr;
    void (*set_break_hp)(void *, int, const float *, int) = nullptr; int (*aim_break)(void *, int, float *) = nullptr;
    bool load(const std::wstring &path) {
        dll = LoadLibraryW(path.c_str());
        if (!dll) return false;
        auto g = [&](const char *n) { return (void *)GetProcAddress(dll, n); };
#define BR_GET(f, n) *(void **)&f = g(n)
        BR_GET(n_params, "sim_n_params"); BR_GET(state_dim, "sim_state_dim"); BR_GET(create, "sim_create"); BR_GET(destroy, "sim_destroy");
        BR_GET(load_map, "sim_load_map"); BR_GET(set_route, "sim_set_route"); BR_GET(map_reset_one, "sim_map_reset_one");
        BR_GET(reset_doors, "sim_reset_doors"); BR_GET(get_state, "sim_get_state"); BR_GET(set_state, "sim_set_state");
        BR_GET(map_observe, "sim_map_observe"); BR_GET(map_progress, "sim_map_progress"); BR_GET(route_idx, "sim_route_idx");
        BR_GET(set_door_pos, "sim_set_door_pos"); BR_GET(door_count, "sim_door_count"); BR_GET(set_ladders, "sim_set_ladders");
        BR_GET(set_ladder_pitch, "sim_set_ladder_pitch"); BR_GET(set_ladder_pitches, "sim_set_ladder_pitches"); BR_GET(set_portals, "sim_set_portals"); BR_GET(trace, "sim_trace"); BR_GET(set_break_hp, "sim_set_break_hp"); BR_GET(aim_break, "sim_aim_break");
#undef BR_GET
        return n_params && state_dim && create && load_map && set_route && map_reset_one && reset_doors && get_state && set_state &&
               map_observe && map_progress && route_idx && set_door_pos && door_count;
    }
};

struct Block { char type = 'f'; int rows = 0, cols = 0; std::vector<float> f; std::vector<int> i; };
static bool read_pack(const std::wstring &path, std::vector<std::pair<std::string, Block>> &out) {
    FILE *f = _wfopen(path.c_str(), L"rb");
    if (!f) return false;
    char magic[4]; int nb = 0;
    bool ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "KZB1", 4) && fread(&nb, 4, 1, f) == 1 && nb > 0 && nb < 64;
    for (int k = 0; ok && k < nb; ++k) {
        char name[17] = {}; Block b;
        ok = fread(name, 1, 16, f) == 16 && fread(&b.type, 1, 1, f) == 1 && fread(&b.rows, 4, 1, f) == 1 && fread(&b.cols, 4, 1, f) == 1 &&
             b.rows >= 0 && b.cols >= 0 && (size_t)b.rows * b.cols < 50000000;
        if (!ok) break;
        size_t n = (size_t)b.rows * b.cols;
        if (b.type == 'i') { b.i.resize(n); ok = fread(b.i.data(), 4, n, f) == n; }
        else { b.f.resize(n); ok = fread(b.f.data(), 4, n, f) == n; }
        out.emplace_back(name, std::move(b));
    }
    fclose(f);
    return ok;
}

// ---------------------------------------------------------------- 大脑
struct Door { int slot; float mins[3], maxs[3], movedir[3]; int edict = -1; };
struct Brain {
    SimApi S;
    void *sim = nullptr;
    Policy pol, relay[12];   // 12-16：8→12（rocky 10 个专项）
    float relay_lo[12] = {}, relay_hi[12] = {};
    int nrelay = 0;
    float route_len = 1;
    std::vector<float> route;   // n*4 (x y z s)
    std::vector<int> portals;   // 每条 4 个：[传送序号, 来源点下限, 上限, 落点路线点]（同插件 g_route.portals）
    float yaw_jerk = 0, yaw_lp = 0, act_noise = 0, door_delay = 0; int stall = 150, nladders = 0, nbreaks = 0;
    float last_org[3] = {1e9f, 1e9f, 1e9f};
    float start[12] = {};   // 起跑状态（插件 route_<图>.bin 的 start：x y z vx vy vz yaw … [10] = 路线段号）
    bool has_start = false;
    // 梯子俯仰（同插件 load_ladders / ladder_at）：ladders_<图>.bin "KZL1" + n + n*(mins3 maxs3 俯仰度)
    struct LadBox { float mins[3], maxs[3], pitch; };
    std::vector<LadBox> lad_pitch;
    // 在梯子上（MOVETYPE_FLY）时返回这个梯子训练时的俯仰（度），否则返回 false
    bool ladder_pitch_at(const unsigned char *pv, float &pitch) const {
        if (lad_pitch.empty() || *(const int *)(pv + O_MOVETYPE) != 5) return false;
        const float *o = (const float *)(pv + O_ORIGIN), *mn = (const float *)(pv + O_MINS), *mx = (const float *)(pv + O_MAXS);
        for (const LadBox &L : lad_pitch) {
            bool in = true;
            for (int k = 0; k < 3 && in; ++k)
                if (o[k] + mx[k] <= L.mins[k] || o[k] + mn[k] >= L.maxs[k]) in = false;
            if (in) { pitch = L.pitch; return true; }
        }
        return false;
    }
    float view_off = 0;   // 自驾：为补偿客户端半键方向，实际视角比 AI 自己的朝向多转了多少度（算观测时减掉）
    std::vector<Door> doors;
    std::vector<Door> breaks;   // 可打碎物体（ents 里 kind == 2，顺序同模拟器 breaks）；movedir[0] 存初始血量
    int sdim = 18, route_i = 0, ground_frames = 0;
    std::string err;
    std::vector<std::pair<std::string, Block>> pack;   // 模拟器 load_map/set_ladders 等只存指针（同 kzsim.py 的 self._map），必须一直留着

    bool init(const std::wstring &kz, const std::wstring &addon, const std::string &map) {
        err.clear();
        if (!S.dll && !S.load(kz + L"\\sim\\kzsim_live.dll")) { err = "加载 sim\\kzsim_live.dll 失败"; return false; }
        std::wstring wm(map.begin(), map.end());
        if (sim) { S.destroy(sim); sim = nullptr; }
        pack.clear();
        auto &P = pack;
        if (!read_pack(addon + L"\\brain_" + wm + L".bin", P)) { err = "没有 brain_" + map + ".bin（先运行 export_brain.py " + map + "）"; return false; }
        auto get = [&](const char *n) -> const Block * { for (auto &kv : P) if (kv.first == n) return &kv.second; return nullptr; };
        const Block *pl = get("planes"), *cl = get("clip"), *en = get("ents"), *te = get("tele"), *st = get("start"), *sy = get("start_yaw"),
                    *rt = get("route"), *ss = get("starts"), *pa = get("params");
        if (!pl || !cl || !en || !te || !st || !sy || !rt || !ss || !pa) { err = "brain 文件缺数据"; return false; }
        if (pa->cols != S.n_params()) { err = "brain 文件的参数个数和 kzsim_live.dll 不一致（重新导出）"; return false; }
        sim = S.create(1, pa->f.data(), 0);
        static const float zero_tele[14] = {};
        S.load_map(sim, pl->f.data(), pl->rows, cl->i.data(), cl->rows, en->f.data(), en->rows,
                   te->rows ? te->f.data() : zero_tele, te->rows, st->f.data(), sy->f[0]);
        if (const Block *lp = get("ladder_pitch")) if (S.set_ladder_pitch) S.set_ladder_pitch(lp->f[0]);
        if (const Block *ld = get("ladders")) if (S.set_ladders) {
            S.set_ladders(sim, ld->f.data(), ld->rows);
            if (const Block *lps = get("ladder_pitches")) if (S.set_ladder_pitches) S.set_ladder_pitches(sim, lps->f.data(), lps->cols);
        }
        portals.clear(); nladders = 0; nbreaks = 0;
        if (const Block *po = get("portals")) { portals = po->i; if (S.set_portals) S.set_portals(sim, po->i.data(), po->cols / 4); }
        if (const Block *ld = get("ladders")) nladders = ld->rows;
        for (int r = 0; r < en->rows; ++r) if ((int)en->f[(size_t)r * 22] == 2) ++nbreaks;
        // limits_<图>.txt（同插件 load_policy）
        yaw_jerk = 0; yaw_lp = 0; act_noise = 0; door_delay = 0; stall = 150;
        FILE *lf = _wfopen((addon + L"\\limits_" + wm + L".txt").c_str(), L"r");
        if (lf) {
            char key[32]; float v;
            while (fscanf(lf, "%31s %f", key, &v) == 2) {
                if (!strcmp(key, "yaw_jerk")) yaw_jerk = v; else if (!strcmp(key, "yaw_lp")) yaw_lp = v;
                else if (!strcmp(key, "stall")) stall = (int)v; else if (!strcmp(key, "act_noise")) act_noise = v;
                else if (!strcmp(key, "door_delay")) door_delay = v;
            }
            fclose(lf);
        }
        S.set_route(sim, rt->f.data(), rt->rows, ss->f.data(), ss->rows);
        route_len = rt->f[(size_t)(rt->rows - 1) * 4 + 3];
        route = rt->f;
        last_org[0] = 1e9f;
        float obs[64];
        S.map_reset_one(sim, 0, 0, obs);
        S.reset_doors(sim, 0);
        sdim = S.state_dim();
        // 门：ents 里 kind == 1 的，按出现顺序就是模拟器的门槽号
        doors.clear();
        for (int r = 0; r < en->rows; ++r) {
            const float *e = &en->f[(size_t)r * 22];
            if ((int)e[0] != 1) continue;
            Door d; d.slot = (int)doors.size();
            for (int k = 0; k < 3; ++k) { d.mins[k] = e[5 + k]; d.maxs[k] = e[8 + k]; d.movedir[k] = e[11 + k]; }
            doors.push_back(d);
        }
        breaks.clear();
        for (int r = 0; r < en->rows; ++r) {
            const float *e = &en->f[(size_t)r * 22];
            if ((int)e[0] != 2) continue;
            Door d; d.slot = (int)breaks.size();
            for (int k = 0; k < 3; ++k) { d.mins[k] = e[5 + k]; d.maxs[k] = e[8 + k]; d.movedir[k] = 0; }
            d.movedir[0] = e[14];   // 初始血量（模拟器 load_map 用 movedist 当血量）
            breaks.push_back(d);
        }
        // 模型（同 kzai.cpp load_policy：policy_<地图>.bin + policy_<地图>_2.bin/.txt …）
        if (!load_policy_file(addon + L"\\policy_" + wm + L".bin", pol)) { err = "加载 policy_" + map + ".bin 失败"; return false; }
        nrelay = 0;
        for (int k = 2; k < 14 && nrelay < 12; ++k) {
            std::wstring base = addon + L"\\policy_" + wm + L"_" + std::to_wstring(k);
            FILE *t = _wfopen((base + L".txt").c_str(), L"r");
            if (!t) continue;
            float lo = 0, hi = 0;
            if (fscanf(t, "%f %f", &lo, &hi) == 2 && load_policy_file(base + L".bin", relay[nrelay])) {
                relay_lo[nrelay] = lo / 100.0f; relay_hi[nrelay] = hi / 100.0f; ++nrelay;
            }
            fclose(t);
        }
        route_i = 0; ground_frames = 0;
        // 起跑状态：同插件 load_route（KZR1 + n + n*4 点 + 12 个 start）
        has_start = false;
        if (FILE *rf = _wfopen((addon + L"\\route_" + wm + L".bin").c_str(), L"rb")) {
            char mg[4]; int rn = 0;
            if (fread(mg, 1, 4, rf) == 4 && !memcmp(mg, "KZR1", 4) && fread(&rn, 4, 1, rf) == 1 && rn > 2 && rn < 1000000 &&
                fseek(rf, 8 + rn * 16, SEEK_SET) == 0 && fread(start, 4, 12, rf) == 12) has_start = true;
            fclose(rf);
        }
        if (!has_start) { err = "读不到 route_" + map + ".bin 里的起跑状态"; return false; }
        lad_pitch.clear();
        if (FILE *lf = _wfopen((addon + L"\\ladders_" + wm + L".bin").c_str(), L"rb")) {
            char mg[4]; int ln = 0;
            if (fread(mg, 1, 4, lf) == 4 && !memcmp(mg, "KZL1", 4) && fread(&ln, 4, 1, lf) == 1 && ln > 0 && ln < 1024)
                for (int i = 0; i < ln; ++i) {
                    float v[7];
                    if (fread(v, 4, 7, lf) != 7) break;
                    LadBox L; for (int k = 0; k < 3; ++k) { L.mins[k] = v[k]; L.maxs[k] = v[3 + k]; } L.pitch = v[6];
                    lad_pitch.push_back(L);
                }
            fclose(lf);
        }
        return true;
    }
    // 在游戏实体里找每扇门（按局部包围盒 mins/maxs 一模一样配对）；返回配上的个数
    int match_doors(Game &g, uint32_t arr, int maxe) {
        int n = 0;
        std::vector<char> used(maxe, 0);
        unsigned char ev[EDICT_SIZE - EV];
        std::vector<Door *> all;
        for (auto &d : doors) all.push_back(&d);
        for (auto &d : breaks) all.push_back(&d);
        for (Door *dp : all) {
            Door &d = *dp;
            d.edict = -1;
            for (int idx = 1; idx < maxe; ++idx) {
                if (used[idx] || !g.entvars(arr, idx, ev)) continue;
                // 游戏里砖块实体的包围盒比地图数据（mapdata 去掉了编译器加的 1 单位边距）每边大 1
                bool same = true;
                for (int k = 0; k < 3 && same; ++k) {
                    float mn = at<float>(ev, O_MINS + 4 * k), mx = at<float>(ev, O_MAXS + 4 * k);
                    same = (std::fabs(mn + 1 - d.mins[k]) < 0.01f && std::fabs(mx - 1 - d.maxs[k]) < 0.01f) ||
                           (std::fabs(mn - d.mins[k]) < 0.01f && std::fabs(mx - d.maxs[k]) < 0.01f);
                }
                if (same) { d.edict = idx; used[idx] = 1; ++n; break; }
            }
        }
        return n;
    }
    // 一局开始（F1）：着地计数从 0 起、路线全局重找（同插件 ctl_begin）
    void reset_run() { last_org[0] = last_org[1] = last_org[2] = 1e9f; ground_frames = 0; }
    // 同插件 route_project_global：全路线找最近的线段，但当前段号附近（-60..+120）的只要不比最近的远 48 以上就用附近的；返回进度、dist 出距离
    float project_global(const float *o, int hint, int &idx, float &dist) const {
        int n = (int)route.size() / 4;
        float best_d = 1e30f, best_s = 0, near_d = 1e30f, near_s = 0; int best_j = 0, near_j = hint;
        for (int j = 0; j + 1 < n; ++j) {
            const float *a = &route[j * 4], *b = &route[(j + 1) * 4];
            float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ap[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]};
            float l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            float t = l2 > 0 ? (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2 : 0; t = t < 0 ? 0 : (t > 1 ? 1 : t);
            float q[3] = {a[0] + ab[0] * t - o[0], a[1] + ab[1] * t - o[1], a[2] + ab[2] * t - o[2]};
            float d = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]), sv = a[3] + t * (b[3] - a[3]);
            if (d < best_d) { best_d = d; best_j = j; best_s = sv; }
            if (j >= hint - 60 && j <= hint + 120 && d < near_d) { near_d = d; near_j = j; near_s = sv; }
        }
        if (near_d <= best_d + 48.0f) { idx = near_j; dist = near_d; return near_s; }
        idx = best_j; dist = best_d; return best_s;
    }
    // 开枪瞄准（同模拟器 aim_break：按当前状态和 AI 朝向，视角左右 shot_cone 内、射线先碰到的没碎的那块）：
    // 返回第几块，pt = 瞄准点；没有返回 -1。在 step 之后调用
    int aim(float *pt) { return (S.aim_break && sim && !breaks.empty()) ? S.aim_break(sim, 0, pt) : -1; }
    // 开跑（同插件 ext_begin_run）：路线段号用起跑状态里的，不全局重找
    void begin_at_start(const float *org) { route_i = (int)start[10]; for (int k = 0; k < 3; ++k) last_org[k] = org[k]; ground_frames = -1; view_off = 0; }   // step 里会先 +1：第一帧 0，同插件
    // 碰撞盒扫掠（站立盒）：返回 fraction，startsolid 时返回 -1
    float hull_trace(const float *a, const float *b) {
        float out[9] = {};
        if (!S.trace || !sim) return 1.0f;
        S.trace(sim, 0, a, b, out);
        return out[8] > 0.5f ? -1.0f : out[0];
    }
    // 同 kzai.cpp route_project：在 idx 附近找最近的路线段
    int project(const float *org, int idx, int back, int fwd) {
        int n = (int)route.size() / 4, lo = idx - back < 0 ? 0 : idx - back, hi = idx + fwd > n - 2 ? n - 2 : idx + fwd, bj = idx;
        float best = 1e30f;
        for (int j = lo; j <= hi; ++j) {
            const float *a = &route[j * 4], *b = &route[(j + 1) * 4];
            float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ap[3] = {org[0] - a[0], org[1] - a[1], org[2] - a[2]};
            float l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            float t = l2 > 0 ? (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2 : 0;
            t = t < 0 ? 0 : (t > 1 ? 1 : t);
            float q[3] = {a[0] + ab[0] * t - org[0], a[1] + ab[1] * t - org[1], a[2] + ab[2] * t - org[2]};
            float d = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
            if (d < best) { best = d; bj = j; }
        }
        return bj;
    }
    // 一帧：用玩家 entvars 和门的位置算观测、跑模型。返回 false = 没准备好
    bool step(Game &g, uint32_t arr, const unsigned char *pv, float *obs, float *act, float *pitch, float *prog_out) {
        if (!sim) return false;
        float s[32];
        S.get_state(sim, 0, s);
        int fl = at<int>(pv, O_FLAGS), ob = at<int>(pv, O_OLDBUTTONS);
        for (int k = 0; k < 3; ++k) { s[k] = at<float>(pv, O_ORIGIN + 4 * k); s[3 + k] = at<float>(pv, O_VELOCITY + 4 * k); }
        s[6] = (at<float>(pv, O_VANGLE + 4) - view_off) * 3.14159265f / 180.0f;
        s[7] = (fl & FL_ONGROUND) ? 1.f : 0.f; s[8] = (ob & IN_JUMP) ? 1.f : 0.f; s[9] = at<float>(pv, O_FUSER2);
        s[12] = (fl & FL_DUCKING) ? 1.f : 0.f; s[13] = s[12]; s[14] = at<int>(pv, O_BINDUCK) ? 1.f : 0.f;
        s[15] = at<float>(pv, O_DUCKTIME); s[16] = (ob & IN_DUCK) ? 1.f : 0.f; s[17] = at<float>(pv, O_VIEWOFS + 8);
        S.set_state(sim, 0, s);
        // 路线段号：第一帧或位置一下跳了 100 以上（掉了被传回、回起点）→ 全路线找最近的点；平时由模拟器在 ±4 段里跟
        float jump = std::fabs(s[0] - last_org[0]) + std::fabs(s[1] - last_org[1]) + std::fabs(s[2] - last_org[2]);
        if (jump > 100.0f) {
            float best = 1e30f; int bj = 0, n = (int)route.size() / 4;
            for (int j = 0; j + 1 < n; ++j) {
                float dx = route[j * 4] - s[0], dy = route[j * 4 + 1] - s[1], dz = route[j * 4 + 2] - s[2], d = dx * dx + dy * dy + dz * dz;
                if (d < best) { best = d; bj = j; }
            }
            route_i = bj;
            ground_frames = 0;   // 同插件开局：第一帧不计
        } else {
            ground_frames = s[7] > 0.5f ? ground_frames + 1 : 0;   // 连续着地帧数（同插件 ai_after：走完上一步后的着地状态）
            route_i = project(s, route_i, 6, 12);                  // 同插件 ai_after 的 route_project(…, 6, 12)
        }
        for (int k = 0; k < 3; ++k) last_org[k] = s[k];
        // 门的位移 = 实体 origin 在 movedir 上的投影
        if (!doors.empty()) {
            std::vector<float> pos(doors.size(), 0.0f);
            unsigned char ev[EDICT_SIZE - EV];
            for (auto &d : doors)
                if (d.edict > 0 && g.entvars(arr, d.edict, ev))
                    for (int k = 0; k < 3; ++k) pos[d.slot] += at<float>(ev, O_ORIGIN + 4 * k) * d.movedir[k];
            S.set_door_pos(sim, 0, pos.data(), (int)pos.size());
        }
        // 可打碎物体：游戏里碎了（实体释放 / 不再实心 / 血 <= 0）就告诉模拟器（观测里的探测射线、开枪瞄准都要用）
        if (!breaks.empty() && S.set_break_hp) {
            std::vector<float> hp(breaks.size());
            unsigned char ev[EDICT_SIZE - EV];
            for (auto &d : breaks) {
                float v = d.movedir[0];
                if (d.edict > 0) {
                    if (!g.entvars(arr, d.edict, ev) || at<int>(ev, 268) == 0 || at<float>(ev, O_HEALTH) <= 0) v = 0;
                    else v = at<float>(ev, O_HEALTH);
                }
                hp[d.slot] = v;
            }
            S.set_break_hp(sim, 0, hp.data(), (int)hp.size());
        }
        S.map_observe(sim, 0, route_i, obs);
        route_i = S.route_idx(sim, 0);
        obs[48] = (ground_frames < 300 ? ground_frames : 300) / 100.0f;
        float prog = S.map_progress(sim, 0);
        float frac = route_len > 0 ? prog / route_len : -1;
        const Policy *P = &pol;
        for (int k = 0; k < nrelay; ++k) if (relay[k].ok && frac >= relay_lo[k] && frac < relay_hi[k]) { P = &relay[k]; break; }
        forward(*P, obs, act, pitch);
        *prog_out = frac * 100.0f;
        return true;
    }
};

}  // namespace brain
