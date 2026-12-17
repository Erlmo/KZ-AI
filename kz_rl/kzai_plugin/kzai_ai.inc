// AI 控制器：bot 模式（g_bot，由插件每 10ms 调用 RunPlayerMove）和接管自己模式（g_me，改写玩家自己的操作指令）共用
Bot g_me, g_ext;
static void ext_send(unsigned char active, unsigned char keys, unsigned char status, float cy, float cp, float wy, float wp);
static void demo_next_run(const char *result);
static char g_demo_result[64];
static bool ext_begin_end_press();
static void ext_after_teleport();

// ---- 12-15 跑完时屏幕中央显示世界记录和我们的用时
// 世界记录从 KZ 记录插件下载的 amxmodx/data/kzrecords/demos_*.txt 里找（Xtreme-Jumps / Cosy-Climbing / KZ-Rush，不含存点榜），取最快的
static float g_wr_time = 0;            // 0 = 没有这张图的记录
static std::string g_wr_name, g_wr_src;
static double g_end_reach_t = -1;      // AI 到终点那一刻（服务器时间；按结束按钮的时间不算）
static double g_wr_pending = -1; static bool g_wr_pending_ai = false;   // 消息里拿到的用时，下一帧再显示（不在别人的消息中间发消息）
static void wr_load(const char *map) {
    g_wr_time = 0; g_wr_name.clear(); g_wr_src.clear();
    static const char *SRC[][2] = {{"demos_xj.txt", "Xtreme-Jumps"}, {"demos_cc.txt", "Cosy-Climbing"}, {"demos_rush.txt", "KZ-Rush"}};
    for (auto &s : SRC) {
        FILE *f = fopen((g_dir + "../amxmodx/data/kzrecords/" + s[0]).c_str(), "rb");
        if (!f) continue;
        char line[512], m[256], who[128];
        float t;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "%255s %f %127s", m, &t, who) != 3 || t <= 0) continue;
            if (_stricmp(m, map)) continue;
            if (!g_wr_time || t < g_wr_time) { g_wr_time = t; g_wr_name = who; g_wr_src = s[1]; }
        }
        fclose(f);
    }
    if (g_wr_time > 0) Log("[KZAI] world record %s: %.2f s by %s (%s)\n", map, g_wr_time, g_wr_name.c_str(), g_wr_src.c_str());
    else Log("[KZAI] world record %s: none found\n", map);
}
static std::string fmt_time(double s) {
    char b[32];
    int m = (int)(s / 60);
    snprintf(b, sizeof(b), "%d:%05.2f", m, s - 60.0 * m);
    return b;
}
// 屏幕中央显示（中央文字过两秒就淡掉，所以 8 秒内每秒重发一次）
static void ext_send_finish(float ours);
// 12-15 跑完（不管是 AI 还是自己跑）：游戏自己显示（DHUD 大字，屏幕正中间）世界记录、这次用时、差多少
// 用时取 KZ 计时插件聊天里 "finished in 01:23.45" 的时间（和 KZ 计时完全一致）；AI 跑的同时发给启动器记日志
static void dhud(edict_t *to, float x, float y, int r, int g, int b, float hold, const char *text) {
    float fin = 0.1f, fout = 0.5f, fx = 0.0f;
    MESSAGE_BEGIN(MSG_ONE, SVC_DIRECTOR, NULL, to);
    WRITE_BYTE((int)strlen(text) + 31);
    WRITE_BYTE(6);   // DRC_CMD_MESSAGE
    WRITE_BYTE(0);   // 效果：淡入淡出
    WRITE_LONG(b + (g << 8) + (r << 16));
    WRITE_LONG(*(int *)&x); WRITE_LONG(*(int *)&y);
    WRITE_LONG(*(int *)&fin); WRITE_LONG(*(int *)&fout); WRITE_LONG(*(int *)&hold); WRITE_LONG(*(int *)&fx);
    WRITE_STRING(text);
    MESSAGE_END();
}
static int g_wr_test = 0;   // kzai_wrtest：下一帧显示一次样例（试字体用）
static void wr_show_game(double ours, bool ai) {
    char l1[160], l2[96], l3[96];
    std::string lab = ai ? "AI 用时" : "用时";
    snprintf(l2, sizeof(l2), "%s  %s", lab.c_str(), fmt_time(ours).c_str());
    bool has = g_wr_time > 0;
    double d = ours - g_wr_time;
    if (has) {
        snprintf(l1, sizeof(l1), "世界记录  %s  %s", fmt_time(g_wr_time).c_str(), g_wr_name.c_str());
        if (std::fabs(d) < 0.005) snprintf(l3, sizeof(l3), "和世界记录一样");
        else snprintf(l3, sizeof(l3), "比世界记录%s %.2f 秒", d < 0 ? "快" : "慢", std::fabs(d));
    }
    for (int i = 1; i <= gpGlobals->maxClients; ++i) {
        edict_t *p = INDEXENT(i);
        if (!(p && !p->free && p->pvPrivateData && (p->v.flags & FL_CLIENT) && !(p->v.flags & FL_FAKECLIENT))) continue;
        if (has) {
            dhud(p, -1.0f, 0.36f, 255, 210, 90, 8.0f, l1);
            dhud(p, -1.0f, 0.44f, 230, 240, 255, 8.0f, l2);
            if (d <= 0) dhud(p, -1.0f, 0.52f, 90, 255, 120, 8.0f, l3); else dhud(p, -1.0f, 0.52f, 255, 100, 90, 8.0f, l3);
        } else {
            dhud(p, -1.0f, 0.42f, 230, 240, 255, 8.0f, l2);
            dhud(p, -1.0f, 0.50f, 170, 170, 180, 8.0f, "（没有这张图的世界记录）");
        }
    }
    Log("[KZAI] finish %s %.2f s, world record %.2f s (%s)\n", ai ? "AI" : "player", ours, g_wr_time, g_wr_name.c_str());
}
static void wr_show(double ours) { ext_send_finish((float)ours); }   // AI 跑完：只发给启动器记日志（屏幕显示由 KZ 计时的完成消息触发）
// 截 KZ 计时插件的聊天消息：含 "finished in"（或汉化后的 "完成，用时"）就取后面的 01:23.45
static bool g_msg_on = false; static std::string g_msg_buf; static double g_wr_last = -10;
static void wr_msg_begin() { g_msg_on = true; g_msg_buf.clear(); }
static void wr_msg_string(const char *s) { if (g_msg_on && s && g_msg_buf.size() < 512) g_msg_buf += s; g_msg_buf += ' '; }
static void wr_msg_end() {
    if (!g_msg_on) return;
    g_msg_on = false;
    const std::string &m = g_msg_buf;
    size_t p = m.find("finished in");
    if (p == std::string::npos) p = m.find("完成，用时");
    if (p == std::string::npos) return;
    int mm = 0, ss = 0, cc = 0; size_t q = p;
    while (q < m.size() && !isdigit((unsigned char)m[q])) ++q;
    if (q >= m.size() || sscanf(m.c_str() + q, "%d:%d.%d", &mm, &ss, &cc) != 3) return;
    double t = mm * 60.0 + ss + cc / 100.0;
    if (gpGlobals->time - g_wr_last < 1.0) return;   // 同一次完成发给多个人
    g_wr_last = gpGlobals->time;
    g_wr_pending = t; g_wr_pending_ai = g_ext.active;
}

static void teleport_start(Bot &c) {
    edict_t *e = c.e;
    const float *st = g_route.start;  // x y z vx vy vz yaw onground fuser2 oldjump route_idx ducked
    Vector org(st[0], st[1], st[2]);
    e->v.flags &= ~(FL_DUCKING | FL_ONGROUND);
    e->v.bInDuck = 0; e->v.flDuckTime = 0;
    SET_SIZE(e, Vector(-16, -16, -36), Vector(16, 16, 36));
    e->v.view_ofs = Vector(0, 0, 17);
    SET_ORIGIN(e, org);
    e->v.velocity = Vector(st[3], st[4], st[5]);
    e->v.basevelocity = Vector(0, 0, 0);
    if (st[7] > 0.5f) e->v.flags |= FL_ONGROUND;
    e->v.fuser2 = st[8];
    e->v.oldbuttons = st[9] > 0.5f ? IN_JUMP : 0;
    e->v.takedamage = DAMAGE_NO;  // 摔落伤害（模拟器里没有）
    e->v.health = 100;
    e->v.maxspeed = 250.0f;
    c.yaw = st[6];
    c.pitch = 0;
    e->v.v_angle = Vector(0, st[6] * 180 / PI_F, 0);
    e->v.angles = e->v.v_angle;
    if (!(e->v.flags & FL_FAKECLIENT)) e->v.fixangle = 1;
    c.route_idx = (int)st[10];
    c.prog = route_project(e->v.origin, c.route_idx, 4, 4);
    c.best_prog = c.prog;
    c.frame = 0; c.stall = 0; c.frame_lim = 60000;
    c.t0 = gpGlobals->time; g_end_reach_t = -1;
    c.last_org = e->v.origin;
    c.prev_turn = 0;
    c.ground_frames = 0; c.att_prev = 0; c.shot_cd = 0; c.shot_now = false; c.shot_return = 0; c.shots = 0; c.brk = nullptr;
    c.falls = 0;
}
static float route_project_global(const float *org, int &idx, int hint);
// 12-13：掉坑后地图把人传回刷新点时，可以从刷新点接着跑（默认关，exe 发 "cont 1" 开；同一局掉超过 50 次才算失败重开）
static bool g_fall_continue = false;  // 12-14 用户要求默认关：掉了回起点重开（exe 发 "cont 1" 可开）
static bool fall_continue(Bot &c) {
    edict_t *e = c.e;
    if (!g_fall_continue || c.falls >= 50) return false;
    int idx = c.route_idx;
    float s = route_project_global(e->v.origin, idx, c.route_idx);
    const float *p = RP(idx);
    float dx = e->v.origin.x - p[0], dy = e->v.origin.y - p[1], dz = e->v.origin.z - p[2];
    if (dx * dx + dy * dy + dz * dz > 400.0f * 400.0f) return false;  // 落点离路线太远（不是正常的刷新点）
    c.falls++;
    c.route_idx = idx;
    c.prog = s; c.best_prog = s; c.stall = 0;
    c.last_org = e->v.origin;
    c.prev_turn = 0;
    c.yaw = wrap_angle(e->v.v_angle[1] * PI_F / 180.0f);  // 刷新点会改朝向：从实际朝向接着跑
    c.pitch = e->v.v_angle[0];
    c.ground_frames = (e->v.flags & FL_ONGROUND) ? 1 : 0;
    c.att_prev = 0; c.shot_cd = 0; c.shot_now = false; c.shot_return = 0; c.brk = nullptr;
    e->v.takedamage = DAMAGE_NO; e->v.health = 100; e->v.maxspeed = 250.0f;
    float pct = g_route.n ? s / RP(g_route.n - 1)[3] * 100.0f : 0;
    Log("[KZAI] fell -> respawn point, continue at route idx %d (%.1f%%), fall #%d, frame %d\n", idx, pct, c.falls, c.frame);
    char hud[64]; snprintf(hud, sizeof(hud), "AI fell #%d - continue", c.falls);
    for (int i = 1; i <= gpGlobals->maxClients; ++i) { edict_t *pl = INDEXENT(i); if (is_player(pl)) hud_to(pl, 3, -1.0f, 0.25f, 255, 200, 80, 1.5f, hud); }
    return true;
}
static void ctl_stop(Bot &c);
// 12-15 用户要求：什么都不自动重开。exe 模式掉坑 / 卡住 / 超时 → 暂停（AI 松手，你按 F5 从你现在的位置接着跑）；
// 到终点 → 停下等下一次 F1。"retry" / "loop" 命令保留但不起作用
static bool g_retry_fail = false;
static void ext_fail_pause(const char *why, float pct);
// 12-14 直播稳定性统计（exe 模式每局一行）：指令数、卡顿（指令时长 >= 12 毫秒）、按键没按时到、视角没按时到（差 > 0.5 度）
static int g_st_cmds = 0, g_st_hitch = 0, g_st_keylate = 0, g_st_yawoff = 0, g_st_maxms = 0;
static void ctl_end(Bot &c, const char *why) {
    float pct = g_route.n ? c.best_prog / RP(g_route.n - 1)[3] * 100.0f : 0;
    if (&c == &g_ext && strcmp(why, "finish")) { ext_fail_pause(why, pct); return; }   // 12-15：失误不结束这一趟，暂停等 F5
    float secs = c.frame * 0.01f;
    double real = gpGlobals->time - c.t0;
    c.runs++;
    bool fin = !strcmp(why, "finish");
    if (fin) { c.fins++; if (!c.best_time || secs < c.best_time) c.best_time = secs; }
    Log("[KZAI%s] run %d: %s at %.1f%%, %d frames = %.2f s (server time %.2f s), falls %d  | finishes %d/%d, best %.2f s\n",
        &c == &g_me ? "-me" : "", c.runs, why, pct, c.frame, secs, real, c.falls, c.fins, c.runs, c.best_time);
    if (&c == &g_ext && g_st_cmds > 0) {
        Log("[KZAI-exe] stability: %d cmds, hitches %d (%.2f%%, max %d ms), late keys %d (%.2f%%), late view %d (%.2f%%)\n",
            g_st_cmds, g_st_hitch, 100.0 * g_st_hitch / g_st_cmds, g_st_maxms, g_st_keylate, 100.0 * g_st_keylate / g_st_cmds,
            g_st_yawoff, 100.0 * g_st_yawoff / g_st_cmds);
        g_st_cmds = g_st_hitch = g_st_keylate = g_st_yawoff = g_st_maxms = 0;
    }
    if (fin && &c == &g_ext) {   // 12-15：屏幕中央显示世界记录、AI 用时、差多少（用时 = 到终点那一刻的游戏时间，暂停不算）
        double ours = (g_end_reach_t > 0 ? g_end_reach_t : gpGlobals->time) - c.t0;
        g_end_reach_t = -1;
        Log("[KZAI-exe] finish time %.2f s, world record %.2f s (%s)\n", ours, g_wr_time, g_wr_name.c_str());
        wr_show(ours);
    } else {
        char hud[128];
        if (fin) snprintf(hud, sizeof(hud), "AI FINISH  %d:%05.2f", (int)(secs / 60), secs - 60 * (int)(secs / 60));
        else snprintf(hud, sizeof(hud), "AI %s at %.1f%%", why, pct);
        for (int i = 1; i <= gpGlobals->maxClients; ++i) { edict_t *p = INDEXENT(i); if (is_player(p)) hud_to(p, 3, -1.0f, 0.25f, 120, 255, 120, 4.0f, hud); }
    }
    bool again = false;   // 12-15：不自动重开
    if (&c == &g_ext) {  // 12-13：录像文件名带上这一局结果；失败重来时下一局单独录
        char res[64];
        if (fin) snprintf(res, sizeof(res), "finish_%.2fs", secs); else snprintf(res, sizeof(res), "%s_%.1fpct", why, pct);
        if (again) demo_next_run(res); else snprintf(g_demo_result, sizeof(g_demo_result), "%s", res);
    }
    if (&c == &g_ext) ext_send(again ? 1 : 0, 0, fin ? 1 : !strcmp(why, "fell") ? 2 : !strcmp(why, "stuck") ? 3 : 4, 0, 0, 0, 0);
    if (again) { if (!fin) Log("[KZAI-exe] %s -> back to start, retry\n", why); teleport_start(c); if (&c == &g_ext) ext_after_teleport(); }
    else ctl_stop(c);
}
// 算观测、跑网络、得到这一步的视角和按键（同 kzsim.cpp apply_action：转角每帧最多 10°，前后左右键阈值 ±0.33，按键速度 400）
// ---- 开枪打可打碎物体（同 kzsim.cpp aim_break，真实开枪模式：先瞄中心，再瞄离眼睛最近的点）
// 视角左右 90° 以内、射线最先碰到的就是它，才开枪；开枪那一步松开移动键、视角转过去瞄准，下一步转回来
static edict_t *aim_breakable(edict_t *e, float yaw, float &aim_yaw, float &aim_pitch) {
    Vector eye = e->v.origin + e->v.view_ofs;
    const float cone = 90.0f * PI_F / 180.0f, pmax = 85.0f * PI_F / 180.0f;
    for (edict_t *b = nullptr; !FNullEnt(b = FIND_ENTITY_BY_STRING(b, "classname", "func_breakable"));) {
        if (b->v.solid == SOLID_NOT || b->v.health <= 0 || b->v.takedamage == DAMAGE_NO) continue;
        Vector mn = b->v.absmin, mx = b->v.absmax, pts[2];
        float d2 = 0;
        for (int k = 0; k < 3; ++k) {
            float lo = mn[k] + 2.0f, hi = mx[k] - 2.0f;
            if (lo > hi) lo = hi = 0.5f * (mn[k] + mx[k]);
            float cc = clampf(eye[k], mn[k], mx[k]);
            d2 += (eye[k] - cc) * (eye[k] - cc);
            pts[1][k] = clampf(eye[k], lo, hi);
            pts[0][k] = 0.5f * (mn[k] + mx[k]);
        }
        if (d2 > 2048.0f * 2048.0f) continue;
        for (int q = 0; q < 2; ++q) {
            Vector d = pts[q] - eye;
            float h = std::sqrt(d.x * d.x + d.y * d.y), L = d.Length();
            if (L < 1.0f || std::fabs(std::atan2(d.z, h)) > pmax) continue;
            if (h > 1.0f && std::fabs(wrap_angle(std::atan2(d.y, d.x) - yaw)) > cone) continue;
            Vector end = eye + d * ((L + 64.0f) / L);
            TraceResult tr;
            TRACE_LINE(eye, end, dont_ignore_monsters, e, &tr);
            if (tr.pHit == b) {
                aim_yaw = std::atan2(d.y, d.x) * 180.0f / PI_F;
                aim_pitch = -std::atan2(d.z, h) * 180.0f / PI_F;
                return b;
            }
        }
    }
    return nullptr;
}
static void ai_decide(Bot &c, float *ang, float &fm, float &sm, unsigned short &btn) {
    edict_t *e = c.e;
    e->v.maxspeed = 250.0f;  // CS 在冻结时间等情况下会把 maxspeed 设得很小，移动键就加不了速；训练时是 250
    float obs[OBS], act[ACT], pdeg = 0;
    compute_obs(e, c.yaw, c.route_idx, c.prog, obs, g_pol.nobs, c.ground_frames);
    policy_forward(obs, act, &pdeg, g_route.n ? c.prog / RP(g_route.n - 1)[3] : -1.0f);
    if (g_act_noise > 0) {  // 同评估：mu + N(0,1)*std，再夹到 [-1,1]
        static std::mt19937 rng((unsigned)time(nullptr));
        static std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int k = 0; k < g_pol.nact && k < ACT; ++k) act[k] = std::max(-1.0f, std::min(1.0f, act[k] + nd(rng) * g_act_noise));
    }
    float yaw_before = c.yaw;
    float turn_deg = act[0] * 10.0f;
    if (g_yaw_jerk > 0 || (g_yaw_lp > 0 && g_yaw_lp < 1)) {  // 同模拟器 apply_action：手的惯性（yaw_lp），再限制变化量（yaw_jerk）
        if (g_yaw_lp > 0 && g_yaw_lp < 1) turn_deg = c.prev_turn + g_yaw_lp * (turn_deg - c.prev_turn);
        if (g_yaw_jerk > 0) turn_deg = std::max(c.prev_turn - g_yaw_jerk, std::min(c.prev_turn + g_yaw_jerk, turn_deg));
        c.prev_turn = turn_deg;
    }
    c.yaw = wrap_angle(c.yaw + turn_deg * PI_F / 180.0f);
    c.pitch += 0.35f * (pdeg - c.pitch);
    if (const LadderBox *L = ladder_at(e)) c.pitch = L->pitch;   // 梯子上用训练时这个梯子的俯仰（同模拟器）
    float kf = act[1] > 0.33f ? 1.f : (act[1] < -0.33f ? -1.f : 0.f), ks = act[2] > 0.33f ? 1.f : (act[2] < -0.33f ? -1.f : 0.f);
    btn = 0;
    if (kf > 0) btn |= IN_FORWARD; if (kf < 0) btn |= IN_BACK;
    if (ks < 0) btn |= IN_MOVELEFT; if (ks > 0) btn |= IN_MOVERIGHT;
    if (act[3] > 0) btn |= IN_JUMP;
    if (act[4] > 0) btn |= IN_DUCK;
    fm = kf * 400.0f; sm = ks * 400.0f;
    ang[0] = c.pitch; ang[1] = c.yaw * 180.0f / PI_F; ang[2] = 0;
    // 开枪（6 维动作的模型）：按下沿、冷却 0.15 秒，且瞄得到没碎的可打碎物体
    c.shot_now = false;
    if (c.shot_cd > 0) c.shot_cd -= 0.01f;
    bool att = g_pol.nact >= 6 && act[5] > 0.0f;
    if (att && c.shot_cd <= 0) {   // 12-16：按住开枪 = 冷却到了再开一枪（同模拟器；每枪只按 1 帧，游戏里仍是一下一下点）
        float ay, ap;
        if (edict_t *bk = aim_breakable(e, c.yaw, ay, ap)) {
            c.brk = bk;
            c.shot_now = true; c.shot_cd = 0.15f; c.shots++;
            ang[0] = ap; ang[1] = ay;
            fm = sm = 0;
            btn &= ~(IN_FORWARD | IN_BACK | IN_MOVELEFT | IN_MOVERIGHT);
            btn |= IN_ATTACK;
            Log("[KZAI] shot %d at frame %d (aim yaw %.1f pitch %.1f)\n", c.shots, c.frame, ay, ap);
        }
    }
    c.att_prev = att ? 1 : 0;
    if (c.dump && c.dumpf) {
        entvars_t &v = e->v;
        fprintf(c.dumpf, "%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%d,%d,%.3f,%d,%d,%d,%d,%.3f,%d,%.3f", c.frame, c.last_msec,
                v.origin[0], v.origin[1], v.origin[2], v.velocity[0], v.velocity[1], v.velocity[2], yaw_before,
                (v.flags & FL_ONGROUND) ? 1 : 0, (v.oldbuttons & IN_JUMP) ? 1 : 0, v.fuser2, (v.flags & FL_DUCKING) ? 1 : 0, v.bInDuck ? 1 : 0,
                v.flDuckTime, (v.oldbuttons & IN_DUCK) ? 1 : 0, v.view_ofs[2], c.route_idx, c.prog);
        for (int i = 0; i < g_pol.nobs; ++i) fprintf(c.dumpf, ",%.5f", obs[i]);
        for (int i = 0; i < g_pol.nact; ++i) fprintf(c.dumpf, ",%.5f", act[i]);
        fprintf(c.dumpf, "\n");
    }
}
// 走完一步之后：传送（掉坑）、终点、卡住
static void ai_after(Bot &c) {
    edict_t *e = c.e;
    // 补偿：开枪那一步执行完后，瞄准的玻璃一定碎（模拟器里开枪必中；游戏里空中开枪散布很大会打偏）
    if (c.brk) {
        edict_t *bk = c.brk; c.brk = nullptr;
        if (!FNullEnt(bk) && bk->v.solid != SOLID_NOT && bk->v.health > 0) {
            MDLL_Use(bk, e);
            if (!FNullEnt(bk) && bk->v.solid != SOLID_NOT && bk->v.health > 0)  // Use 没碎（不该发生）
                Log("[KZAI] glass assist: use did not break it (frame %d)\n", c.frame);
            else Log("[KZAI] glass assist: broke glass at frame %d\n", c.frame);
        }
    }
    c.frame++;
    c.ground_frames = (e->v.flags & FL_ONGROUND) ? c.ground_frames + 1 : 0;
    if ((e->v.origin - c.last_org).Length() > 150) {
        // 12-13：路线上的传送门（换关传送）不算掉坑：落点离某个传送门的落点路线点近，且不是往回传，就把路线位置跳过去
        int hit = -1;
        for (size_t q = 0; q + 3 < g_route.portals.size(); q += 4) {
            int dst = g_route.portals[q + 3];
            if (dst < 0 || dst >= g_route.n || dst < c.route_idx - 60 || dst > c.route_idx + 400) continue;
            const float *d = RP(dst);
            float dx = e->v.origin.x - d[0], dy = e->v.origin.y - d[1], dz = e->v.origin.z - d[2];
            if (dx * dx + dy * dy + dz * dz < 250.0f * 250.0f) { hit = dst; break; }
        }
        if (hit < 0) {
            if (fall_continue(c)) return;
            ctl_end(c, "fell"); return;
        }
        Log("[KZAI] portal: route point %d -> %d (frame %d)\n", c.route_idx, hit, c.frame);
        c.route_idx = hit;
    }
    c.last_org = e->v.origin;
    c.prog = route_project(e->v.origin, c.route_idx, 6, 12);
    if (c.prog > c.best_prog + 1.0f) { c.best_prog = c.prog; c.stall = 0; }
    else if (++c.stall >= g_stall) { ctl_end(c, "stuck"); return; }
    if (c.prog >= RP(g_route.n - 1)[3] - 16.0f) {
        if (&c == &g_ext && ext_begin_end_press()) return;  // exe 模式：先去真按结束按钮，按到了再算完赛
        ctl_end(c, "finish"); return;
    }
    if (c.frame >= c.frame_lim) { ctl_end(c, "timeout"); return; }  // 12-12：120 秒→600 秒（dyd_bhop 一局 150 秒，cd_666 更长）
}
static bool ctl_alive(Bot &c) { return c.e && !c.e->free && c.e->pvPrivateData && c.e->v.deadflag == DEAD_NO; }
static void bot_frame() {
    if (!ctl_alive(g_bot)) { g_bot.active = false; Log("[KZAI] bot lost\n"); return; }
    float ang[3], fm, sm; unsigned short btn;
    ai_decide(g_bot, ang, fm, sm, btn);
    g_bot.in_move = true;
    (*g_engfuncs.pfnRunPlayerMove)(g_bot.e, ang, fm, sm, 0, btn, 0, (byte)10);  // 固定 10 毫秒一步，和训练时一样
    g_bot.in_move = false;
    ai_after(g_bot);
}
static void ctl_stop(Bot &c) {
    c.active = false;
    if (c.dumpf) { fclose(c.dumpf); c.dumpf = nullptr; }
    if (&c == &g_ext) { if (c.e && !c.e->free) c.e->v.takedamage = DAMAGE_AIM; ext_send(0, 0, 5, 0, 0, 0, 0); }
    if (&c == &g_me && c.e && !c.e->free) {
        CLIENT_COMMAND(c.e, "cl_nopred 0\n");
        c.e->v.takedamage = DAMAGE_AIM;
        chat_to(c.e, "[KZAI] control returned to you\n");
    }
}
// 接管自己：玩家每条操作指令都在这里被替换成 AI 的（CmdStart 在引擎执行这条指令的移动之前调用）
static void me_cmdstart(const edict_t *player, const usercmd_t *ccmd) {
    if (!g_me.active || player != g_me.e) return;
    if (!ctl_alive(g_me)) { ctl_stop(g_me); return; }
    usercmd_t *cmd = const_cast<usercmd_t *>(ccmd);
    float ang[3], fm, sm; unsigned short btn;
    ai_decide(g_me, ang, fm, sm, btn);
    cmd->viewangles[0] = ang[0]; cmd->viewangles[1] = ang[1]; cmd->viewangles[2] = 0;
    cmd->forwardmove = fm; cmd->sidemove = sm; cmd->upmove = 0;
    cmd->buttons = btn; cmd->impulse = 0;
    cmd->msec = 10;  // 和训练一致（客户端 100 帧/秒时，每秒正好 100 条指令）
    g_me.e->v.angles = Vector(ang[0] / -3.0f, ang[1], 0);
    g_me.e->v.v_angle = Vector(ang[0], ang[1], 0);
    g_me.e->v.fixangle = 1;  // 把视角同步给客户端，第一人称就跟着 AI 转
    g_me.pending = true;
}
static void me_postthink(edict_t *e) {
    if (g_me.active && e == g_me.e && g_me.pending) { g_me.pending = false; ai_after(g_me); }
}
static void me_start(edict_t *e) {
    if (!g_pol.ok || !g_route.ok) { chat_to(e, "[KZAI] policy or route missing for this map\n"); return; }
    if (e->v.deadflag != DEAD_NO || e->v.iuser1) { chat_to(e, "[KZAI] you must be alive (not spectating)\n"); return; }
    g_me.e = e;
    if (g_bot.dump && !g_me.dumpf) { g_me.dump = true; g_me.dumpf = fopen((g_dir + "dump_me.csv").c_str(), "w"); }
    g_me.loop = false;
    teleport_start(g_me);
    g_me.active = true;
    CLIENT_COMMAND(e, "cl_nopred 1\n");  // 关掉客户端移动预测，画面直接跟服务器（AI）走，不会抖
    chat_to(e, "[KZAI] AI is driving you now. Type /ai again to take back control.\n");
    Log("[KZAI] self mode: %s\n", STRING(e->v.netname));
}

