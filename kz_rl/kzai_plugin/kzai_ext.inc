// exe 模式：插件只"看"和"想"，不改玩家的指令；AI 的目标视角和按键通过本机 UDP 发给 kzai_input.exe，
// 由 exe 用 SendInput 真的去按键盘、移动鼠标。视角是闭环的：每帧用玩家的实际视角重新算。
//   插件收：127.0.0.1:27998（exe 发来 "start" / "stop" / "loop 0|1"）
//   插件发：127.0.0.1:27999（每条玩家指令一个包，见 ExtPacket）
#pragma comment(lib, "ws2_32.lib")

#pragma pack(push, 1)
struct ExtPacket {
    char magic[4];        // "KZA1"
    unsigned int seq;
    unsigned char active; // 0 = 松开所有键
    unsigned char keys;   // 1 W 2 S 4 A 8 D 16 跳 32 蹲 64 E 128 开枪（鼠标左键）
    unsigned char status; // 0 跑着 1 到终点 2 掉坑 3 卡住 4 超时 5 停止
    unsigned char pad;    // 1 = 这一步视角直接转到位（开枪瞄准/转回来），exe 不做平滑
    float cur_yaw, cur_pitch;   // 玩家当前视角（度，引擎坐标）
    float want_yaw, want_pitch; // AI 想要的视角（度）
    float progress, speed, time;
};
#pragma pack(pop)

static FILE *g_applied = nullptr;  // applied_exe.csv（逐帧记录开时每局一份）
static int g_fixmsec = 0;  // 见 ext_pm_move。12-15：永远关（帧时长交给游戏 fps_max 99.4），"fixmsec 1" 不再起作用
static bool g_framelog = false;  // 逐帧记录 dump_exe.csv / applied_exe.csv：默认关（exe 发 "framelog 1" 开）
static void ext_decide_send(edict_t *e);
static void jump_start(const char *mode);  // kzai_jump.inc：平地 LJ / MCJ
static bool jump_on();
static void jump_step(edict_t *e);
static void jump_cancel();
static SOCKET g_sock = INVALID_SOCKET;
static sockaddr_in g_exe_addr;
static unsigned int g_seq = 0;
static edict_t *g_btn_start = nullptr, *g_btn_end = nullptr;  // 计时按钮（见 ext_find_buttons）
static int g_end_phase = 0;      // >0：到终点后正在按结束按钮（第几帧）
static bool g_end_hit = false;   // Use 钩子看到这名玩家按到了结束按钮
static float g_start_manual_t = -1e9;  // 12-16：玩家自己按了计时按钮（AI 没在跑）的时间
static float g_wp[2] = {0, 0}, g_wp_tx = 1e9f, g_wp_ty = 1e9f; static int g_wp_on = 0;
static float g_rr_t = -100.0f;  // 上次触发 restart_round 的时间
static bool g_start_hit = false;  // 这一趟开始按钮已经触发了
static int g_tp_last = -100;      // timer_pass：上次路过按 E 的帧
static int g_start_tries = 0, g_sb_phase = 0;
static bool g_rr_done = false;  // 这一趟已经让地图复位过计时器
static int g_appr = 0, g_appr_frames = 0;  // >0：开跑前像真人一样走到起点、停稳、转向（不传送）
static void ext_after_teleport();

// ---- 暂停（F5）：AI 松手（exe 松开所有键、不再拦鼠标），你可以随便走、跳、转视角；这一趟不算结束（计时、录像都留着）。
// 再按 F5 或 F1：AI 从你现在所在的位置接着跑——按当前位置重新找路线上最近的点，用当前视角和速度直接开始决定。
// 暂停的时间不计入用时。
static bool g_paused = false;
static double g_pause_t = 0;
static int g_pause_idx = 0;
static unsigned char g_snap = 0;
static void ext_send(unsigned char active, unsigned char keys, unsigned char status, float cy, float cp, float wy, float wp);
// 在整条路线上找离 org 最近的点（路线可能上下重叠、绕圈：离暂停处路线点近的段优先，差 48 单位以内就选它）
static float route_project_global(const float *org, int &idx, int hint) {
    int n = g_route.n;
    if (n < 2) return 0;
    float best_d = 1e30f, best_s = 0, near_d = 1e30f, near_s = 0; int best_j = 0, near_j = hint;
    for (int j = 0; j <= n - 2; ++j) {
        const float *a = RP(j), *b = RP(j + 1);
        float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ap[3] = {org[0] - a[0], org[1] - a[1], org[2] - a[2]};
        float l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        float t = clampf(l2 > 0 ? (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2 : 0, 0, 1);
        float q[3] = {a[0] + ab[0] * t - org[0], a[1] + ab[1] * t - org[1], a[2] + ab[2] * t - org[2]};
        float d = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
        float s = a[3] + t * (b[3] - a[3]);
        if (d < best_d) { best_d = d; best_j = j; best_s = s; }
        if (j >= hint - 60 && j <= hint + 120 && d < near_d) { near_d = d; near_j = j; near_s = s; }
    }
    if (near_d <= best_d + 48.0f) { idx = near_j; return near_s; }
    idx = best_j;
    return best_s;
}
static void ext_pause() {
    if (g_paused) return;
    edict_t *e = g_ext.e;
    if (!g_ext.active || !e || e->free || jump_on()) { Log("[KZAI-exe] pause: AI not running\n"); return; }
    g_paused = true; g_pause_t = gpGlobals->time; g_pause_idx = g_ext.route_idx;
    g_ext.pending = false;
    ext_send(0, 0, 6, 0, 0, 0, 0);  // 6 = 暂停：exe 松开所有键、不再拦你的鼠标（不停录像）
    Log("[KZAI-exe] pause at frame %d, %.1f%%\n", g_ext.frame, g_route.n ? g_ext.prog / RP(g_route.n - 1)[3] * 100.0f : 0);
}
// 12-15：AI 失误（掉坑 / 卡住 / 超时）→ 不重开，暂停（屏幕上不显示任何提示，只写日志）：AI 松手，这一趟不结束（计时、录像都留着）；按 F5（或 F1）从你现在的位置接着跑
static void ext_fail_pause(const char *why, float pct) {
    edict_t *e = g_ext.e;
    const char *zh = !strcmp(why, "fell") ? "fell" : !strcmp(why, "stuck") ? "stuck" : why;
    Log("[KZAI-exe] %s at %.1f%%, frame %d -> paused (F5 = continue from where you are)\n", zh, pct, g_ext.frame);
    if (!g_ext.active || !e || e->free) { ext_send(0, 0, 6, 0, 0, 0, 0); return; }
    g_paused = true; g_pause_t = gpGlobals->time; g_pause_idx = g_ext.route_idx;
    g_ext.pending = false;
    if (!strcmp(why, "timeout")) g_ext.frame_lim = g_ext.frame + 60000;   // 接着跑后再给 600 秒
    ext_send(0, 0, 6, 0, 0, 0, 0);  // 6 = 暂停：exe 松开所有键、不再拦你的鼠标
}
static void ext_resume() {
    g_paused = false;
    edict_t *e = g_ext.e;
    if (!e || e->free || e->v.deadflag != DEAD_NO || !g_ext.active) { Log("[KZAI-exe] resume: no live player\n"); return; }
    double dt = gpGlobals->time - g_pause_t;
    g_ext.t0 += dt;  // 暂停的时间不算
    Bot &c = g_ext;
    if (!g_appr && !g_end_phase) {  // 跑图中：从当前位置接着跑（走向起点/按结束按钮阶段本来就按位置走，不用处理）
        c.prog = route_project_global(e->v.origin, c.route_idx, g_pause_idx);
        c.best_prog = c.prog;
        c.stall = 0;
        c.last_org = e->v.origin;  // 否则会把你手动走的距离当成"掉坑被传送"
        c.prev_turn = 0;
        c.pitch = e->v.v_angle[0];
        c.ground_frames = (e->v.flags & FL_ONGROUND) ? 1 : 0;
        c.att_prev = 0; c.shot_cd = 0; c.shot_now = false; c.shot_return = 0; c.brk = nullptr;
    }
    e->v.takedamage = DAMAGE_NO;
    e->v.maxspeed = 250.0f;
    Log("[KZAI-exe] resume after %.1f s, at (%.1f, %.1f, %.1f) -> route idx %d, %.1f%%\n", dt, e->v.origin.x, e->v.origin.y, e->v.origin.z,
        c.route_idx, g_route.n ? c.prog / RP(g_route.n - 1)[3] * 100.0f : 0);
    c.pending = false;
    if (g_appr) ext_send(1, 0, 0, e->v.v_angle[1], e->v.v_angle[0], e->v.v_angle[1], e->v.v_angle[0]);  // 下一条指令起照常走
    else if (!g_end_phase) ext_decide_send(e);  // 用现在的状态马上决定第一步
}

static edict_t *first_human();
static void demo_start(edict_t *e);
// ---- 12-14：AI 没在跑（跑完停下了、按 F2 停了、或者还没开过）时按 F5：从玩家现在的位置接着跑（不回起点、不走助跑）。
// 按整条路线找离当前位置最近的点作为进度，用当前视角和速度直接开始决定。不按开始按钮（计时器不会开始）。
static void ext_start_here() {
    edict_t *e = first_human();
    if (!e || !g_pol.ok || !g_route.ok) { Log("[KZAI-exe] F5 here: player/policy/route missing\n"); return; }
    if (e->v.deadflag != DEAD_NO || e->v.iuser1 || e->v.health <= 0) { Log("[KZAI-exe] F5 here: player not alive\n"); return; }
    Bot &c = g_ext;
    int idx = 0;
    float s = route_project_global(e->v.origin, idx, -1000000);
    const float *p = RP(idx);
    float dx = e->v.origin.x - p[0], dy = e->v.origin.y - p[1], dz = e->v.origin.z - p[2];
    float d = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (d > 400.0f) {
        chat_to(e, "[KZAI] too far from the route (F4 = back to start, then F1)\n");
        Log("[KZAI-exe] F5 here at (%.1f, %.1f, %.1f): %.0f units from route, not started\n", e->v.origin.x, e->v.origin.y, e->v.origin.z, d);
        return;
    }
    c.e = e;
    demo_start(e);
    if (c.dumpf) { fclose(c.dumpf); c.dumpf = nullptr; }
    c.dump = false;
    c.active = true; c.pending = false;
    g_end_phase = 0; g_appr = 0; g_appr_frames = 0;
    g_start_hit = true; g_start_tries = 0; g_sb_phase = 0; g_rr_done = true;  // 不按开始按钮、不复位计时器
    e->v.takedamage = DAMAGE_NO;  // 摔落伤害（模拟器里没有）
    e->v.maxspeed = 250.0f;
    c.yaw = wrap_angle(e->v.v_angle[1] * PI_F / 180.0f);
    c.pitch = e->v.v_angle[0];
    c.route_idx = idx;
    c.prog = s; c.best_prog = s;
    c.frame = 5;  // 跳过第 1–4 帧按 E（开始按钮）
    c.frame_lim = 60000;
    c.stall = 0;
    c.t0 = gpGlobals->time; g_end_reach_t = -1;
    c.last_org = e->v.origin;
    c.prev_turn = 0;
    c.ground_frames = (e->v.flags & FL_ONGROUND) ? 1 : 0;
    c.att_prev = 0; c.shot_cd = 0; c.shot_now = false; c.shot_return = 0; c.shots = 0; c.brk = nullptr;
    c.falls = 0;
    chat_to(e, "[KZAI] AI runs from here (F2 to stop)\n");
    Log("[KZAI-exe] F5 here at (%.1f, %.1f, %.1f): route idx %d (%.0f units off), %.1f%%\n", e->v.origin.x, e->v.origin.y, e->v.origin.z,
        idx, d, g_route.n ? s / RP(g_route.n - 1)[3] * 100.0f : 0);
    ext_decide_send(e);
}

static void ext_net_init() {
    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w)) return;
    g_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (g_sock == INVALID_SOCKET) return;
    sockaddr_in a = {};
    a.sin_family = AF_INET; a.sin_port = htons(27998); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(g_sock, (sockaddr *)&a, sizeof(a))) { closesocket(g_sock); g_sock = INVALID_SOCKET; return; }
    u_long nb = 1; ioctlsocket(g_sock, FIONBIO, &nb);
    g_exe_addr = {}; g_exe_addr.sin_family = AF_INET; g_exe_addr.sin_port = htons(27999); g_exe_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
}
// ---- CS 内置 demo 录像：按 F1 开跑时让客户端执行 record kzai_日期_时间（存到 cstrike 文件夹），
// 这一局结束后 2.5 秒（按 F2 停止则 1 秒）执行 stop。循环模式一直录到按 F2。
static edict_t *first_human();
static bool g_demo_on = false;
static double g_demo_stop_at = 0;
static int g_demo_enabled = 1;
static char g_demo_name[64];
static void demo_start(edict_t *e) {
    g_demo_stop_at = 0;  // 准备停的时候又开始了一局：接着录
    if (!g_demo_enabled || g_demo_on || !e) return;
    time_t now = time(nullptr);
    strftime(g_demo_name, sizeof(g_demo_name), "kzai_%Y%m%d_%H%M%S", localtime(&now));
    { static int k = 0; size_t L = strlen(g_demo_name); snprintf(g_demo_name + L, sizeof(g_demo_name) - L, "_%d", ++k); }
    char cmd[96];
    snprintf(cmd, sizeof(cmd), "record %s\n", g_demo_name);
    CLIENT_COMMAND(e, cmd);
    g_demo_on = true;
    Log("[KZAI-exe] demo record %s.dem\n", g_demo_name);
}
static void demo_stop_later(double secs) { if (g_demo_on && !g_demo_stop_at) g_demo_stop_at = gpGlobals->time + secs; }
// 12-13：每局单独一个录像。录像停了以后把文件改名，带上这一局的结果（_完赛_170.78s / _掉坑_38.2%），客户端写完关闭后才改得动，所以每帧重试
// g_demo_result 定义在 kzai_ai.inc（先包含）
static std::string g_ren_from, g_ren_to; static double g_ren_until = 0;
static std::string demo_path(const char *name) { std::string d = g_dir; size_t k = d.find("/addons/kzai/"); return (k == std::string::npos ? d : d.substr(0, k)) + "/" + name + ".dem"; }
static void demo_rename_poll() {
    if (g_ren_from.empty()) return;
    if (MoveFileA(g_ren_from.c_str(), g_ren_to.c_str())) { Log("[KZAI-exe] demo saved as %s\n", g_ren_to.c_str()); g_ren_from.clear(); }
    else if (gpGlobals->time > g_ren_until) { Log("[KZAI-exe] demo rename failed (%s)\n", g_ren_from.c_str()); g_ren_from.clear(); }
}
static void demo_stop_now() {
    if (!g_demo_on) return;
    edict_t *e = g_ext.e && !g_ext.e->free ? g_ext.e : first_human();
    if (e) CLIENT_COMMAND(e, "stop\n");
    g_demo_on = false; g_demo_stop_at = 0;
    Log("[KZAI-exe] demo stop (%s.dem)\n", g_demo_name);
    if (g_demo_result[0]) {
        char nn[160]; snprintf(nn, sizeof(nn), "%s_%s", g_demo_name, g_demo_result);
        g_ren_from = demo_path(g_demo_name); g_ren_to = demo_path(nn); g_ren_until = gpGlobals->time + 10.0;
        g_demo_result[0] = 0;
    }
}
// 一局失败、自动重来：马上停掉这一局的录像，下一局另起一个
static void demo_next_run(const char *result) {
    if (!g_demo_on) return;
    snprintf(g_demo_result, sizeof(g_demo_result), "%s", result);
    demo_stop_now();
    edict_t *e = g_ext.e && !g_ext.e->free ? g_ext.e : first_human();
    if (e) { if (!g_ren_from.empty()) { g_ren_until = gpGlobals->time + 10.0; } demo_start(e); }
}
static void demo_poll() {
    demo_rename_poll();
    if (!g_demo_on || !g_demo_stop_at || gpGlobals->time < g_demo_stop_at) return;
    demo_stop_now();
}
static void ext_send(unsigned char active, unsigned char keys, unsigned char status, float cy, float cp, float wy, float wp) {
    if (!active && status != 6) demo_stop_later(status == 5 ? 1.0 : 2.5);  // 这一局结束（不循环）或按了停止（暂停不停录像）
    if (g_sock == INVALID_SOCKET) return;
    ExtPacket p = {};
    memcpy(p.magic, "KZA1", 4);
    p.seq = ++g_seq; p.active = active; p.keys = keys; p.status = status; p.pad = g_snap; g_snap = 0;
    p.cur_yaw = cy; p.cur_pitch = cp; p.want_yaw = wy; p.want_pitch = wp;
    if (g_ext.e) {
        p.progress = g_route.n ? g_ext.best_prog / RP(g_route.n - 1)[3] * 100.0f : 0;
        p.speed = std::sqrt(g_ext.e->v.velocity[0] * g_ext.e->v.velocity[0] + g_ext.e->v.velocity[1] * g_ext.e->v.velocity[1]);
        p.time = (float)(gpGlobals->time - g_ext.t0);
    }
    sendto(g_sock, (const char *)&p, sizeof(p), 0, (sockaddr *)&g_exe_addr, sizeof(g_exe_addr));
}
#pragma pack(push, 1)
// 12-15 帧时长抖动（插件每秒发一次给启动器显示）：这一秒里真人玩家每条指令的时长分布 + 这一局（AI 跑着时）的累计
struct JitPacket {
    char magic[4];               // "KZS1"
    unsigned int n, c9, c10, c11, c12_20, c21, maxms;   // 这一秒：指令数、≤9 / 10 / 11 / 12–20 / ≥21 毫秒的条数、最长
    unsigned int run_n, run_hitch, run_max;              // 这一局（AI 跑图中）：指令数、卡顿（≥12 毫秒）数、最长
    unsigned char ai;            // 1 = AI 正在跑（没暂停）
};
#pragma pack(pop)
static unsigned int g_jw[7] = {};   // n c9 c10 c11 c12_20 c21 maxms
static double g_jit_t = 0;
static void jit_count(const edict_t *player, const usercmd_t *cmd) {
    if (!player || (player->v.flags & FL_FAKECLIENT)) return;
    int ms = cmd->msec;
    ++g_jw[0];
    ++g_jw[ms <= 9 ? 1 : ms == 10 ? 2 : ms == 11 ? 3 : ms <= 20 ? 4 : 5];
    if ((unsigned)ms > g_jw[6]) g_jw[6] = ms;
    double t = gpGlobals->time;
    if (t - g_jit_t < 0.25 && t >= g_jit_t) return;   // 每 0.25 秒发一次（启动器实时显示）
    g_jit_t = t;
    if (g_sock != INVALID_SOCKET) {
        JitPacket p = {};
        memcpy(p.magic, "KZS1", 4);
        p.n = g_jw[0]; p.c9 = g_jw[1]; p.c10 = g_jw[2]; p.c11 = g_jw[3]; p.c12_20 = g_jw[4]; p.c21 = g_jw[5]; p.maxms = g_jw[6];
        p.run_n = g_st_cmds; p.run_hitch = g_st_hitch; p.run_max = g_st_maxms;
        p.ai = (g_ext.active && !g_paused) ? 1 : 0;
        sendto(g_sock, (const char *)&p, sizeof(p), 0, (sockaddr *)&g_exe_addr, sizeof(g_exe_addr));
    }
    memset(g_jw, 0, sizeof(g_jw));
}
#pragma pack(push, 1)
struct FinPacket { char magic[4]; float ours, wr; char name[32], src[24]; };
#pragma pack(pop)
static void ext_send_finish(float ours) {
    if (g_sock == INVALID_SOCKET) return;
    FinPacket p = {};
    memcpy(p.magic, "KZF1", 4);
    p.ours = ours; p.wr = g_wr_time;
    snprintf(p.name, sizeof(p.name), "%s", g_wr_name.c_str());
    snprintf(p.src, sizeof(p.src), "%s", g_wr_src.c_str());
    sendto(g_sock, (const char *)&p, sizeof(p), 0, (sockaddr *)&g_exe_addr, sizeof(g_exe_addr));
}
static edict_t *first_human() {
    for (int i = 1; i <= gpGlobals->maxClients; ++i) { edict_t *p = INDEXENT(i); if (is_player(p)) return p; }
    return nullptr;
}
// 还没出生（选队/选角色界面、观战、死亡）时：让客户端自动加入 CT 并自动选角色，出生后再开跑（最多等 10 秒）
static bool g_ext_want_start = false;
static double g_ext_start_deadline = 0;
static void ext_tp_start(edict_t *e);
static void ext_start() {
    if (g_paused) { ext_resume(); return; }  // 暂停中按 F1：AI 从你现在的位置接着跑
    edict_t *e = first_human();
    if (!e || !g_pol.ok || !g_route.ok) { Log("[KZAI-exe] cannot start (player/policy/route missing)\n"); return; }
    if (e->v.deadflag != DEAD_NO || e->v.iuser1 || e->v.health <= 0) {
        if (!g_ext_want_start) {
            CLIENT_COMMAND(e, "jointeam 2\n");
            CLIENT_COMMAND(e, "joinclass 5\n");  // 5 = 自动选角色
            g_ext_want_start = true;
            g_ext_start_deadline = gpGlobals->time + 10.0;
            Log("[KZAI-exe] player not spawned yet: auto join CT + auto class, waiting...\n");
        }
        return;
    }
    g_ext_want_start = false;
    g_ext.e = e;
    // 走到起点那段只会"朝起点方向直走"，不会绕路：人不在起点附近（或中间隔着墙/高低差）就会对着墙乱走。
    // 这种情况先回到起点（相当于真人用 /start，和按 F4 一样），再走几步助跑开跑
    {
        const float *st = g_route.start;
        float dx = st[0] - e->v.origin.x, dy = st[1] - e->v.origin.y, dz = st[2] - e->v.origin.z;
        float d2 = std::sqrt(dx * dx + dy * dy);
        float a[3] = {e->v.origin.x, e->v.origin.y, e->v.origin.z}, b[3] = {st[0], st[1], st[2] + 1.0f};
        TraceResult tr;
        TRACE_HULL(a, b, ignore_monsters, (e->v.flags & FL_DUCKING) ? head_hull : human_hull, e, &tr);
        bool blocked = tr.fStartSolid || tr.fAllSolid || tr.flFraction < 0.99f;
        bool too_far = d2 > 400.0f || std::fabs(dz) > 40.0f || blocked;
        // 12-16 synergy：人在计时按钮那块台子上（press 点附近）：不传送，从这里按计时（没按过的话）再走下去助跑
        if (g_has_press == 7 && std::hypot(g_press[0] - a[0], g_press[1] - a[1]) < 200.0f && std::fabs(g_press[2] - a[2]) < 60.0f) too_far = false;
        Log("[KZAI-exe] F1 at (%.1f, %.1f, %.1f): %.0f units from start, dz %.0f, path %s -> %s\n", a[0], a[1], a[2], d2, dz,
            blocked ? "blocked" : "clear", too_far ? "teleport to start first" : "walk to start");
        if (too_far) ext_tp_start(e);
    }
    demo_start(e);
    // exe 模式总是导出逐帧数据（排查用；每次开始重新写）
    if (g_ext.dumpf) fclose(g_ext.dumpf);
    // 12-14 用户要求：不再逐帧记录（每帧写文件会拖慢游戏）；kzai_framelog 1 才记录
    g_ext.dump = g_framelog; g_ext.dumpf = nullptr;
    if (g_framelog) {  // 每局一份：旧的依次改名 dump_exe_1..5 / applied_exe_1..5（自动重开时不会把掉下去那局覆盖掉）
        if (g_applied) { fclose(g_applied); g_applied = nullptr; }
        for (const char *nm : {"dump_exe", "applied_exe"}) {
            for (int k = 5; k >= 1; --k) {
                std::string dst = g_dir + nm + "_" + std::to_string(k) + ".csv";
                std::string src = k == 1 ? g_dir + nm + ".csv" : g_dir + nm + "_" + std::to_string(k - 1) + ".csv";
                remove(dst.c_str()); rename(src.c_str(), dst.c_str());
            }
        }
        g_ext.dumpf = fopen((g_dir + "dump_exe.csv").c_str(), "w");
        g_applied = fopen((g_dir + "applied_exe.csv").c_str(), "w");
    }
    // 不传送：从玩家现在的位置走到起点（见 ext_approach_step），停稳、转向后按开始按钮开跑
    g_ext.active = true;
    g_ext.pending = false;
    g_end_phase = 0;
    g_appr = 1; g_appr_frames = 0; g_tp_last = -100; g_start_hit = false; g_start_tries = 0; g_sb_phase = 0; g_rr_done = false;
    g_wp_tx = g_wp_ty = 1e9f; g_wp_on = 0;
    if (gpGlobals->time - g_start_manual_t < 60.0f) { g_start_hit = true; Log("[KZAI-exe] timer already pressed by player, go\n"); }
    // 不发 fps_max / bind：这个客户端的 setting_guard 会拦截服务器发来的这些命令。"]" 蹲的绑定写在 cstrike/userconfig.cfg 里
    chat_to(e, "[KZAI] exe mode: AI is pressing your keys and moving your mouse (F2 to stop)\n");
    Log("[KZAI-exe] start: %s\n", STRING(e->v.netname));
    // 排查用：和模拟器（airaccelerate 10、accelerate 5、friction 4、stopspeed 75、gravity 800、maxspeed 250、edgefriction 2）对照
    Log("[KZAI-exe] cvars: sv_airaccelerate %.2f sv_accelerate %.2f sv_friction %.2f sv_stopspeed %.2f sv_gravity %.2f sv_maxspeed %.2f edgefriction %.2f sv_stepsize %.2f\n",
        CVAR_GET_FLOAT("sv_airaccelerate"), CVAR_GET_FLOAT("sv_accelerate"), CVAR_GET_FLOAT("sv_friction"), CVAR_GET_FLOAT("sv_stopspeed"),
        CVAR_GET_FLOAT("sv_gravity"), CVAR_GET_FLOAT("sv_maxspeed"), CVAR_GET_FLOAT("edgefriction"), CVAR_GET_FLOAT("sv_stepsize"));
    Log("[KZAI-exe] player: maxspeed %.2f gravity %.2f friction %.2f movetype %d weapon %s\n",
        e->v.maxspeed, e->v.gravity, e->v.friction, e->v.movetype, STRING(e->v.viewmodel));
}
static void ext_stop(unsigned char status) {
    g_paused = false;
    jump_cancel();
    if (g_ext.active && g_ext.e && !g_ext.e->free) g_ext.e->v.takedamage = DAMAGE_AIM;
    g_ext.active = false;
    if (g_ext.dumpf) { fclose(g_ext.dumpf); g_ext.dumpf = nullptr; }
    ext_send(0, 0, status, 0, 0, 0, 0);
}
// F4：停下 AI，把玩家传送回起点（站着不动、面朝起跑方向），之后可以按 F1 开跑或自己跑
static void ext_tp_start(edict_t *e) {
    const float *st = g_route.start;
    e->v.flags &= ~FL_DUCKING;
    e->v.bInDuck = 0; e->v.flDuckTime = 0;
    SET_SIZE(e, Vector(-16, -16, -36), Vector(16, 16, 36));
    e->v.view_ofs = Vector(0, 0, 17);
    SET_ORIGIN(e, Vector(st[0], st[1], st[2] + 1.0f));
    e->v.velocity = Vector(0, 0, 0);
    e->v.basevelocity = Vector(0, 0, 0);
    e->v.angles = e->v.v_angle = Vector(0, st[6] * 180 / PI_F, 0);
    e->v.fixangle = 1;
}
static void ext_reset() {
    if (g_ext.active) ext_stop(5);
    g_appr = 0; g_end_phase = 0; g_ext_want_start = false;
    edict_t *e = first_human();
    if (!e || !g_route.ok || e->v.deadflag != DEAD_NO || e->v.iuser1) { Log("[KZAI-exe] reset: no live player or no route\n"); return; }
    ext_tp_start(e);
    Log("[KZAI-exe] reset: back to start\n");
}
static void ext_poll() {
    demo_poll();
    if (g_ext_want_start) {
        if (gpGlobals->time > g_ext_start_deadline) { g_ext_want_start = false; Log("[KZAI-exe] player did not spawn in 10 s, start cancelled\n"); }
        else { edict_t *e = first_human(); if (e && e->v.deadflag == DEAD_NO && !e->v.iuser1 && e->v.health > 0) ext_start(); }
    }
    if (g_sock == INVALID_SOCKET) return;
    char buf[64];
    for (;;) {
        int n = recv(g_sock, buf, sizeof(buf) - 1, 0);
        if (n <= 0) break;
        buf[n] = 0;
        if (!strncmp(buf, "start", 5)) ext_start();
        else if (!strncmp(buf, "stop", 4)) { ext_stop(5); Log("[KZAI-exe] stop\n"); }
        else if (!strncmp(buf, "reset", 5)) ext_reset();
        else if (!strncmp(buf, "pause", 5)) { if (g_paused) ext_resume(); else if (g_ext.active || jump_on()) ext_pause(); else ext_start_here(); }
        else if (!strncmp(buf, "jump ", 5)) jump_start(buf + 5);
        else if (!strncmp(buf, "retry ", 6)) { g_retry_fail = false; Log("[KZAI-exe] retry ignored: mistakes pause instead (12-15)\n"); }
        else if (!strncmp(buf, "framelog ", 9)) { g_framelog = atoi(buf + 9) != 0; Log("[KZAI-exe] frame log %d\n", g_framelog); }
        else if (!strncmp(buf, "cont ", 5)) { g_fall_continue = atoi(buf + 5) != 0; Log("[KZAI-exe] continue after fall %d\n", g_fall_continue); }
        else if (!strncmp(buf, "fixmsec ", 8)) {
            g_fixmsec = 0;
            Log("[KZAI-exe] fixmsec %d\n", g_fixmsec);  // fps_max 由启动器的启动参数给（服务器发给客户端的 fps_max 会被 NextClient 忽略）
        }
        else if (!strncmp(buf, "loop ", 5)) { g_ext.loop = false; Log("[KZAI-exe] loop ignored: auto restart removed (12-15)\n"); }
    }
}
// 时序（和训练一致：走完一步、看到新状态、马上决定下一步）：
//   玩家第 i 条指令执行完（PostThink）→ 用新状态算 AI 动作 → 发给 exe → exe 立刻按键/动鼠标
//   → 客户端下一帧读输入时已经按下 → 第 i+1 条指令就带上这个动作（没有额外延迟）
// 如果在指令执行前（CmdStart）算，动作要到 i+1 才生效，等于每步都晚一拍，连跳会每次在同一处掉下去。
// 采集：每条指令实际生效的按键/视角，和 AI 上一步决定的对比（统计输入是否按时生效）
static unsigned char g_dec_keys = 0;
static float g_dec_yaw = 0, g_prev_cmd_yaw = 0;
// kzai_fixmsec 1（默认）：AI 跑图期间把这名玩家每条指令的时长统一成 10 毫秒（相当于游戏以完全稳定的 100 帧运行）。
// 客户端偶尔卡顿会出现 13–35 毫秒的指令，物理一步走得过长，实测这是 AI 掉坑的主要原因；按键和鼠标仍完全来自 exe。
static void jit_count(const edict_t *player, const usercmd_t *cmd);
static void ext_cmdstart(const edict_t *player, const usercmd_t *cmd) {
    jit_count(player, cmd);   // 12-15 启动器显示抖动：不管 AI 跑没跑都统计真人玩家的帧时长
    if (!(g_ext.active && player == g_ext.e) || g_paused) return;
    g_ext.pending = true; g_ext.last_msec = cmd->msec;
    if (g_ext.frame > 0 && !g_end_phase) {  // 12-14 稳定性统计（不写文件，开销可忽略）
        int b = cmd->buttons;
        unsigned char k = ((b & IN_FORWARD) ? 1 : 0) | ((b & IN_BACK) ? 2 : 0) | ((b & IN_MOVELEFT) ? 4 : 0) | ((b & IN_MOVERIGHT) ? 8 : 0) |
                          ((b & IN_JUMP) ? 16 : 0) | ((b & IN_DUCK) ? 32 : 0);
        float dy = g_dec_yaw - cmd->viewangles[1]; while (dy > 180) dy -= 360; while (dy < -180) dy += 360;
        ++g_st_cmds;
        if (cmd->msec >= 12) ++g_st_hitch;
        if (cmd->msec > g_st_maxms) g_st_maxms = cmd->msec;
        if (k != (g_dec_keys & 63)) ++g_st_keylate;
        if (std::fabs(dy) > 0.5f) ++g_st_yawoff;
    }
    // 注意：在这里改 cmd->msec 没用——引擎在调用 CmdStart 之前已经把指令复制给物理计算了；改在 PM_Move 里（ext_pm_move）
    if (!g_framelog) return;
    if (!g_applied) g_applied = fopen((g_dir + "applied_exe.csv").c_str(), "a");
    if (g_applied) {
        int b = cmd->buttons;
        unsigned char got = ((b & IN_FORWARD) ? 1 : 0) | ((b & IN_BACK) ? 2 : 0) | ((b & IN_MOVELEFT) ? 4 : 0) | ((b & IN_MOVERIGHT) ? 8 : 0) |
                            ((b & IN_JUMP) ? 16 : 0) | ((b & IN_DUCK) ? 32 : 0) | ((b & IN_USE) ? 64 : 0);
        // 帧, 时长, AI 决定的按键, 实际按键, AI 想要的 yaw, 实际 yaw, 上一条指令的 yaw, forwardmove, sidemove
        fprintf(g_applied, "%d,%d,%d,%d,%.4f,%.4f,%.4f,%.1f,%.1f\n", g_ext.frame, cmd->msec, g_dec_keys, got, g_dec_yaw, cmd->viewangles[1],
                g_prev_cmd_yaw, cmd->forwardmove, cmd->sidemove);
        g_prev_cmd_yaw = cmd->viewangles[1];
    }
}
// 物理计算开始前（12-15：不再改物理时长，g_fixmsec 永远 0，帧时长交给游戏 fps_max 99.4）
static void ext_pm_move(struct playermove_s *pm, int server) {
    if (!server || !g_ext.active || !g_ext.e || g_paused) return;
    if (pm->player_index != ENTINDEX(g_ext.e) - 1) return;
    if (g_fixmsec) {  // 12-14 kzai_fixmsec 0 / exe 发 "fixmsec 0"：只停掉固定帧时长（测游戏自己的帧时长），下面的移动量修正照旧
        pm->frametime = 0.01f;
        pm->cmd.msec = 10;
    }
    // 12-13 移动量和模拟器一致：游戏客户端把方向键的移动量整体压到 maxspeed（250，两个键各 176.8），模拟器每个键 400。
    // 站着没区别（物理里再压到 250），蹲着先 ×1/3 就不一样了（游戏 83，模拟器 133–188），蹲着空中加速、地面蹲走都对不上。
    // j2s_4tunnels 44.7%：蹲着按两个键，游戏比模拟器多加了 2.5 速度，过 300 被连跳限速砍到 240，46% 撞墙掉下去
    {
        int b = pm->cmd.buttons;
        pm->cmd.forwardmove = ((b & IN_FORWARD) ? 400.0f : 0.0f) - ((b & IN_BACK) ? 400.0f : 0.0f);
        pm->cmd.sidemove = ((b & IN_MOVERIGHT) ? 400.0f : 0.0f) - ((b & IN_MOVELEFT) ? 400.0f : 0.0f);
    }
    // 12-13 duck_compat：旧模拟器在“下蹲过程中松开蹲键”那一帧不按 1/3 减移动，CS（PM_Duck）会减。
    // 在旧物理下训练的模型靠这一帧满速走下边缘；这里把这一帧的移动量先 ×(1/0.333)，CS 再 ×0.333，结果和旧模拟器一致。
    if (g_duck_compat && !(pm->cmd.buttons & IN_DUCK) && pm->bInDuck && !(pm->flags & FL_DUCKING)) {
        pm->cmd.forwardmove /= 0.333f; pm->cmd.sidemove /= 0.333f; pm->cmd.upmove /= 0.333f;
    }
}
// ---- 计时按钮：AI 像真人一样看向按钮、真按 E（+use，keys 位 64），走游戏正常的"使用"流程
// 起点就在开始按钮正前方、朝向正对它：开跑第 1–4 帧按住 E（第 0 帧松开，保证有一次"按下"）。
// 到终点后：松开移动键，用鼠标看向结束按钮，反复按 E，直到游戏真的触发了按钮（最多 1.5 秒）。
static void ext_find_buttons() {
    g_btn_start = g_btn_end = nullptr; g_rr_t = -100.0f;  // 换图后服务器时间从 0 重新算
    g_end_phase = 0;
    g_paused = false;  // 换图：旧玩家实体已无效
    g_demo_on = false; g_demo_stop_at = 0;  // 换图时 demo 录像会自动结束
    for (edict_t *b = nullptr; !FNullEnt(b = FIND_ENTITY_BY_STRING(b, "classname", "func_button"));) {
        if (!strcmp(STRING(b->v.target), "counter_start")) g_btn_start = b;
        else if (!strcmp(STRING(b->v.target), "counter_off")) g_btn_end = b;
    }
    Log("[KZAI] timer buttons: start %s, end %s\n", g_btn_start ? "found" : "none", g_btn_end ? "found" : "none");
}
// 看向按钮上离眼睛最近的点（和 CS 判断"是否对着可用物体"的方式一致）；pitch 低头为正
static void aim_at_button(edict_t *e, edict_t *b, float &yaw, float &pitch) {
    Vector eye = e->v.origin + e->v.view_ofs, t;
    for (int k = 0; k < 3; ++k) t[k] = clampf(eye[k], b->v.absmin[k] + 1.0f, b->v.absmax[k] - 1.0f);
    Vector d = t - eye;
    if (d.Length() < 1.0f) { yaw = e->v.v_angle[1]; pitch = e->v.v_angle[0]; return; }
    yaw = std::atan2(d.y, d.x) * 180.0f / PI_F;
    pitch = clampf(-std::atan2(d.z, std::sqrt(d.x * d.x + d.y * d.y)) * 180.0f / PI_F, -88.0f, 88.0f);
}
static bool ext_begin_end_press() {
    if (!g_btn_end || FNullEnt(g_btn_end)) return false;
    g_end_phase = 1; g_end_hit = false;
    g_end_reach_t = gpGlobals->time;   // 12-15 用时算到这一刻
    return true;
}
// 按钮被按的检测：玩家按 E 时游戏在内部直接调用按钮，不经过插件的 Use 接口，所以看按钮自己的状态——
// 按钮被成功按下时会切到"按下"贴图（v.frame 0→1），等待时间到了再变回 0。地图开关锁着时按了也不会变。
// 有的图按钮没有"按下"贴图、也不会动（spawnflags 1），frame 不变：再看按钮的 think——按下后游戏把它安排在
// wait 秒后复位（nextthink ≈ ltime + wait），所以 nextthink 比 ltime 大出一截也算"刚被按了"
static bool g_btn_prev[2] = {false, false};
static bool btn_down(edict_t *b) { return b->v.frame > 0.5f || b->v.nextthink - b->v.ltime > 0.5f; }
static void ext_on_use(edict_t *, edict_t *) {}
static void ext_watch_buttons() {
    edict_t *bs[2] = {g_btn_start, g_btn_end};
    for (int k = 0; k < 2; ++k) {
        edict_t *b = bs[k];
        if (!b || FNullEnt(b)) continue;
        bool d = btn_down(b);
        if (d && !g_btn_prev[k]) {
            Log("[KZAI] %s button pressed%s (AI frame %d)\n", k ? "END" : "START", g_ext.active ? "" : " (AI not running)", g_ext.frame);
            if (k == 1 && g_ext.active) g_end_hit = true;
            if (k == 0 && g_ext.active) g_start_hit = true;
            if (k == 0 && !g_ext.active) g_start_manual_t = gpGlobals->time;
        }
        g_btn_prev[k] = d;
    }
}
// 开始按钮离起点太远、开跑后够不着的图（雪地：按钮在起点左后方 72 单位，E 只够 64）：
// 像真人一样，在助跑点停稳后先转头看按钮按 E，看到按钮触发了（或试 5 次）再转回起跑方向助跑
static float btn_dist(edict_t *b, float x, float y, float z) {
    Vector c = (b->v.absmin + b->v.absmax) * 0.5f;
    float dx = c.x - x, dy = c.y - y, dz = c.z - z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}
static void ext_decide_send(edict_t *e) {
    float cur_yaw = e->v.v_angle[1], cur_pitch = e->v.v_angle[0];
    // 闭环：总是从实际视角出发。例外：上一步转过去开枪了，实际视角是瞄准方向，AI 的朝向用开枪前它自己的
    bool back = g_ext.shot_return > 0;
    if (!back) g_ext.yaw = wrap_angle(cur_yaw * PI_F / 180.0f);
    g_ext.shot_return = 0;
    float ang[3], fm, sm; unsigned short btn;
    ai_decide(g_ext, ang, fm, sm, btn);
    if (g_ext.shot_now) { g_ext.shot_return = 1; g_snap = 1; }
    else if (back) g_snap = 1;
    // 插件已经按训练时的"手的惯性"（yaw_lp）平滑过转角了：exe 不要再平滑一次（两次平滑转向会慢半拍，实测 cd_bhop 总在 42% 掉）
    if (g_yaw_lp > 0) g_snap = 1;
    unsigned char keys = (fm > 0 ? 1 : 0) | (fm < 0 ? 2 : 0) | (sm < 0 ? 4 : 0) | (sm > 0 ? 8 : 0) | ((btn & IN_JUMP) ? 16 : 0) | ((btn & IN_DUCK) ? 32 : 0) |
                          ((btn & IN_ATTACK) ? 128 : 0);
    if (g_btn_start && !g_timer_pass && g_ext.frame >= 1 && g_ext.frame <= 4) keys |= 64;  // 按开始按钮（按钮在正前方的图）
    // 计时按钮在路线上（synergy 12-15 用户：从高台跳下去顺手按计时）：够得着（离按钮最近点 ≤ 63，游戏是 64；12-16 synergy AI 路过约 59–61，58 太保守）时这一帧转头看按钮按 E，
    // 下一帧转回 AI 自己的朝向（同开枪），没按上每 3 帧再试，直到按钮真的被按下
    if (g_timer_pass && g_btn_start && !FNullEnt(g_btn_start) && !g_start_hit && !g_ext.shot_now && !back && g_ext.frame - g_tp_last >= 3) {
        float d2 = 0;
        for (int k = 0; k < 3; ++k) { float o = e->v.origin[k], c = clampf(o, g_btn_start->v.absmin[k], g_btn_start->v.absmax[k]); d2 += (o - c) * (o - c); }
        if (d2 <= 63.0f * 63.0f) {
            float ty, tp; aim_at_button(e, g_btn_start, ty, tp);
            ang[1] = ty; ang[0] = tp; keys |= 64; g_ext.shot_return = 1; g_snap = 1; g_tp_last = g_ext.frame;
            Log("[KZAI-exe] timer button in reach (%.0f), pressing E at frame %d\n", std::sqrt(d2), g_ext.frame);
        }
    }
    ext_send(1, keys, 0, cur_yaw, cur_pitch, ang[1], ang[0]);
    g_dec_keys = keys; g_dec_yaw = ang[1];
}
static float angle_diff(float a, float b) { float d = a - b; while (d > 180) d -= 360; while (d < -180) d += 360; return d; }
static void ext_end_press_step(edict_t *e) {
    ++g_end_phase;
    if (g_end_hit || g_end_phase > 300) {
        if (!g_end_hit) Log("[KZAI-exe] end button NOT pressed within 3 s\n");
        g_end_phase = 0;
        ctl_end(g_ext, "finish");  // 用时按到达终点那一帧算（按按钮期间不计帧）
        if (g_ext.active) ext_decide_send(e);
        return;
    }
    float yaw, pitch;
    aim_at_button(e, g_btn_end, yaw, pitch);
    // 先转 3 帧视角，然后按住 E 4 帧、松开 4 帧，循环（按钮有冷却时间，没触发就再按）
    unsigned char keys = (g_end_phase > 3 && ((g_end_phase - 4) % 8) < 4) ? 64 : 0;
    // 12-16 rocky：路线终点离结束按钮中心 67 单位，E 只够 64（引擎按按钮中心算距离）→ 够不着就朝按钮走过去
    Vector bc = (g_btn_end->v.absmin + g_btn_end->v.absmax) * 0.5f, dv = bc - e->v.origin;
    if (dv.Length() > 50.0f && std::fabs(angle_diff(yaw, e->v.v_angle[1])) < 30.0f) keys |= 1;
    ext_send(1, keys, 0, e->v.v_angle[1], e->v.v_angle[0], yaw, pitch);
    g_dec_keys = keys; g_dec_yaw = yaw;
}
// ---- 开跑前：像真人一样走到起点（按 W + 鼠标转向），停稳，转到起跑朝向，然后交给 AI（AI 第 1–4 帧按 E 按开始按钮）
static void ext_begin_run(edict_t *e) {
    Bot &c = g_ext;
    const float *st = g_route.start;
    g_appr = 0;
    e->v.takedamage = DAMAGE_NO;  // 摔落伤害（模拟器里没有）
    e->v.maxspeed = 250.0f;
    c.yaw = wrap_angle(e->v.v_angle[1] * PI_F / 180.0f);
    c.pitch = 0;
    c.route_idx = (int)st[10];
    c.prog = route_project(e->v.origin, c.route_idx, 4, 4);
    c.best_prog = c.prog;
    c.frame = 0; c.stall = 0; c.frame_lim = 60000;
    c.t0 = gpGlobals->time; g_end_reach_t = -1;
    c.last_org = e->v.origin;
    c.prev_turn = 0;
    c.ground_frames = 0; c.att_prev = 0; c.shot_cd = 0; c.shot_now = false; c.shot_return = 0; c.shots = 0; c.falls = 0;
    Log("[KZAI-exe] at start (%.1f, %.1f), speed %.1f, yaw %.1f -> run\n", e->v.origin[0], e->v.origin[1],
        std::sqrt(e->v.velocity[0] * e->v.velocity[0] + e->v.velocity[1] * e->v.velocity[1]), e->v.v_angle[1]);
    ext_decide_send(e);
}
// 自动重开（循环模式）：跑完/掉下去后回起点相当于真人用 /start 回到起点；之后同样停稳、转向、按按钮
static void ext_after_teleport() {
    if (!g_ext.e) return;
    g_ext.e->v.velocity = Vector(0, 0, 0);
    g_appr = 1; g_appr_frames = 0; g_tp_last = -100; g_start_hit = false; g_start_tries = 0; g_sb_phase = 0; g_rr_done = false;
}
// 训练时的起跑状态不是静止的：录像里的高手是面朝开始按钮、按住 D 往右平移、速度约 250 时经过起点按下按钮的。
// 所以和真人一样：先走到起点"后方"助跑点（沿起跑速度方向退回 70 单位），停稳、面朝按钮，
// 然后按住对应的平移键助跑，经过起点的那一刻交给 AI（AI 第 1–4 帧按 E）。
// 12-16 synergy：走向助跑点/按计时点时直线被挡（计时按钮本身挡在中间）：找一个绕路点，两段都通、脚下有地
static bool hull_clear(edict_t *e, float ax, float ay, float bx, float by, float z) {
    float a[3] = {ax, ay, z}, b[3] = {bx, by, z}; TraceResult tr;
    TRACE_HULL(a, b, ignore_monsters, human_hull, e, &tr);
    return !tr.fStartSolid && !tr.fAllSolid && tr.flFraction > 0.999f;
}
static int find_wp(edict_t *e, float tx, float ty, float *wp) {
    float ox = e->v.origin.x, oy = e->v.origin.y, z = e->v.origin.z + 2.0f;
    if (hull_clear(e, ox, oy, tx, ty, z)) return 0;
    float best = 1e30f;
    for (int r = 24; r <= 192; r += 24)
        for (int k = 0; k < 24; ++k) {
            float an = k * (2.0f * PI_F / 24), wx = ox + r * std::cos(an), wy = oy + r * std::sin(an);
            if (!hull_clear(e, ox, oy, wx, wy, z) || !hull_clear(e, wx, wy, tx, ty, z)) continue;
            float a[3] = {wx, wy, z}, b[3] = {wx, wy, z - 80.0f}; TraceResult tr;
            TRACE_HULL(a, b, ignore_monsters, human_hull, e, &tr);
            if (tr.flFraction >= 1.0f) continue;  // 脚下没地
            float c = r + std::hypot(tx - wx, ty - wy);
            if (c < best) { best = c; wp[0] = wx; wp[1] = wy; }
        }
    if (best < 1e29f) { Log("[KZAI-exe] path blocked: detour via (%.0f, %.0f)\n", wp[0], wp[1]); return 1; }
    Log("[KZAI-exe] path blocked, no detour found\n");
    return 0;
}
static void ext_approach_step(edict_t *e) {
    const float *st = g_route.start;
    float ux = st[3], uy = st[4], ul = std::sqrt(ux * ux + uy * uy);
    bool still = ul < 1.0f;  // 起跑状态是站着不动（underground）：直接走到起点本身，停稳、转向后开跑，不助跑
    if (still) { ux = std::cos(st[6]); uy = std::sin(st[6]); ul = 1.0f; }
    ux /= ul; uy /= ul;                                   // 起跑时的移动方向
    // 助跑距离最多 70；起点背后有墙（cd_bhop 起点紧贴开始按钮的墙）就缩短，助跑点留在墙前 4 单位
    float RUNUP = 0.0f;
    if (!still) {
        float a[3] = {st[0], st[1], st[2]}, b[3] = {st[0] - ux * 70.0f, st[1] - uy * 70.0f, st[2]};
        TraceResult tr;
        TRACE_HULL(a, b, ignore_monsters, human_hull, e, &tr);
        RUNUP = (tr.fStartSolid || tr.fAllSolid) ? 0.0f : std::max(0.0f, 70.0f * tr.flFraction - 4.0f);
        if (RUNUP < 8.0f) still = true;  // 没地方助跑：站在起点转好方向直接开跑
    }
    float px = st[0] - ux * RUNUP, py = st[1] - uy * RUNUP;  // 助跑点
    // 12-16 synergy：计时按钮离起点/助跑点都远：先走到 press 点站着按（同高手录像），按到了再去助跑点
    bool go_press = g_has_press == 7 && g_btn_start && !FNullEnt(g_btn_start) && !g_start_hit && g_start_tries < 5 && g_appr == 1 &&
                   std::hypot(g_press[0] - e->v.origin.x, g_press[1] - e->v.origin.y) < 250.0f && std::fabs(g_press[2] - e->v.origin.z) < 60.0f;  // 被传送到下面起点就够不着了，不按
    if (go_press) {  // 已经够得着按钮就原地停下按，不用再走到 press 点
        if (btn_dist(g_btn_start, e->v.origin.x, e->v.origin.y, e->v.origin.z) < 56.0f) { px = e->v.origin.x; py = e->v.origin.y; }
        else { px = g_press[0]; py = g_press[1]; }
    }
    if (g_appr == 1 && g_has_press == 7) {
        if (std::fabs(px - g_wp_tx) > 8.0f || std::fabs(py - g_wp_ty) > 8.0f) { g_wp_tx = px; g_wp_ty = py; g_wp_on = find_wp(e, px, py, g_wp); }
        if (g_wp_on) {
            if (std::hypot(g_wp[0] - e->v.origin.x, g_wp[1] - e->v.origin.y) < 12.0f) g_wp_on = 0;
            else { px = g_wp[0]; py = g_wp[1]; }
        }
    }
    float spd = std::sqrt(e->v.velocity[0] * e->v.velocity[0] + e->v.velocity[1] * e->v.velocity[1]);
    float cy = e->v.v_angle[1], cp = e->v.v_angle[0];
    float start_yaw = st[6] * 180.0f / PI_F;
    float want_y = cy, want_p = 0;
    unsigned char keys = 0;
    bool ground = (e->v.flags & FL_ONGROUND) != 0;
    if (++g_appr_frames > 3000) { Log("[KZAI-exe] could not reach the start in 30 s\n"); g_appr = 0; ext_stop(3); return; }
    if (g_appr == 1) {  // 走到助跑点
        float dx = px - e->v.origin[0], dy = py - e->v.origin[1], dist = std::sqrt(dx * dx + dy * dy);
        if (dist > 4.0f) {
            want_y = std::atan2(dy, dx) * 180.0f / PI_F;
            // 松开 W 后靠摩擦停下大约要滑 速度/4 个单位；离得够远且方向对了才按 W
            if (std::fabs(angle_diff(want_y, cy)) < 25.0f && dist > spd * 0.25f + 2.0f) keys = 1;
        } else if (spd < 3.0f && ground) {
            bool need_btn = g_btn_start && !FNullEnt(g_btn_start) && !g_start_hit && g_start_tries < 5 &&
                            btn_dist(g_btn_start, st[0], st[1], st[2]) > 62.0f && btn_dist(g_btn_start, e->v.origin.x, e->v.origin.y, e->v.origin.z) < 62.0f;
            if (need_btn) {
                // 雪地的计时器：按过开始按钮后，地图把开始按钮锁住，要等"新一局"（地图里叫 restart_round）才解锁。
                // 真人是重开一局/自杀重生；这里直接触发地图自己的 restart_round（复位计时器、解锁开始按钮）
                if (!g_rr_done) {
                    g_rr_done = true;
                    edict_t *rr = FIND_ENTITY_BY_STRING(nullptr, "targetname", "restart_round");
                    if (!FNullEnt(rr)) { MDLL_Use(rr, e); Log("[KZAI-exe] map timer reset (restart_round)\n"); }
                    g_rr_t = gpGlobals->time;
                }
                aim_at_button(e, g_btn_start, want_y, want_p);
                // 12-16：restart_round 0.1 s 后才把结束按钮锁上（invcounter_start_off）、开始按钮解锁；
                // 在这之前按开始按钮，结束按钮的解锁（counter_start→invcounter_start_on）会被它随后的上锁盖掉 → 终点按不了
                if (gpGlobals->time - g_rr_t > 0.4f && std::fabs(angle_diff(want_y, cy)) < 1.0f && std::fabs(cp - want_p) < 1.0f) {
                    ++g_sb_phase;
                    if (g_sb_phase % 20 == 1) Log("[KZAI-exe] pressing start button (try %d)\n", ++g_start_tries);
                    if (g_sb_phase % 20 < 5) keys = 64;  // 按住 E 4 帧，松开等 15 帧看有没有触发
                }
                ext_send(1, keys, 0, cy, cp, want_y, want_p);
                g_dec_keys = keys; g_dec_yaw = want_y;
                return;
            }
            want_y = start_yaw;  // 起跑朝向
            if (std::fabs(angle_diff(want_y, cy)) < 0.5f && std::fabs(cp) < 1.0f) {
                if (still) { Log("[KZAI-exe] at start point, run\n"); ext_begin_run(e); return; }
                g_appr = 2; Log("[KZAI-exe] at run-up point, running in\n");
            }
        }
    } else {  // 助跑：保持起跑朝向，按住让人沿起跑方向移动的键
        want_y = start_yaw;
        float yr = cy * PI_F / 180.0f;
        float fx = std::cos(yr), fy = std::sin(yr), rx = std::sin(yr), ry = -std::cos(yr);  // 前、右
        // 12-13：朝向固定时 8 个方向键凑不出任意方向（j2s_4tunnels 起跑要往背后偏 18° 走，只按 S 偏了 25°，起点就跑偏）。
        // 改成每帧挑一组键：按地面摩擦 + 加速算下一帧速度，取最接近"起跑速度 + 拉回起跑线"的那组（同训练的起跑状态）
        float S = ul, vx = e->v.velocity[0], vy = e->v.velocity[1];
        float ex = st[0] - e->v.origin[0], ey = st[1] - e->v.origin[1], lat = -ex * uy + ey * ux;   // 离起跑线的横向偏差
        float corr = std::max(-60.0f, std::min(60.0f, lat * 6.0f));
        float tx = ux * S - uy * corr, ty = uy * S + ux * corr;
        float sp = std::sqrt(vx * vx + vy * vy);
        if (ground && sp > 0.1f) { float drop = std::max(sp, 100.0f) * 4.0f * 0.01f, ns = std::max(0.0f, sp - drop) / sp; vx *= ns; vy *= ns; }
        float best = 1e30f;
        for (int kk = 0; kk < 16; ++kk) {
            if ((kk & 3) == 3 || (kk & 12) == 12) continue;
            float wf = (kk & 1 ? 1.f : 0.f) - (kk & 2 ? 1.f : 0.f), wr = (kk & 8 ? 1.f : 0.f) - (kk & 4 ? 1.f : 0.f);
            float nx = vx, ny = vy;
            if (wf != 0 || wr != 0) {
                float wx = fx * wf + rx * wr, wy = fy * wf + ry * wr, wl = std::sqrt(wx * wx + wy * wy); wx /= wl; wy /= wl;
                float add = 250.0f - (nx * wx + ny * wy);
                if (add > 0) { float acc = std::min(add, (ground ? 10.0f : 0.0f) * 250.0f * 0.01f); nx += acc * wx; ny += acc * wy; }
            }
            float d = (nx - tx) * (nx - tx) + (ny - ty) * (ny - ty);
            if (d < best) { best = d; keys = (unsigned char)kk; }
        }
        float passed = (e->v.origin[0] - st[0]) * ux + (e->v.origin[1] - st[1]) * uy;  // 过了起点没有
        if (passed >= 0.0f) { ext_begin_run(e); return; }
        if (g_appr_frames > 2500) { Log("[KZAI-exe] run-up blocked\n"); g_appr = 0; ext_stop(3); return; }
    }
    ext_send(1, keys, 0, cy, cp, want_y, want_p);
    g_dec_keys = keys; g_dec_yaw = want_y;
}
static void ext_postthink(edict_t *e) {
    if (!g_ext.active || e != g_ext.e || !g_ext.pending || g_paused) return;
    g_ext.pending = false;
    if (!ctl_alive(g_ext)) { ext_stop(5); return; }
    if (jump_on()) { jump_step(e); return; }
    if (g_appr) { ext_approach_step(e); return; }
    if (g_end_phase) { ext_end_press_step(e); return; }
    ai_after(g_ext);                 // 先判断这一步的结果（掉坑/终点/卡住；自动重开时会传送回起点）
    if (g_ext.active) ext_decide_send(e);
}
