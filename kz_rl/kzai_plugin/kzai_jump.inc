// ---- 平地跳（exe 模式）：F7 = LJ，F6 = MCJ。站在任意平地上按键，AI 从静止开始助跑、起跳、落地，聊天栏报成绩。
// 模型 jump_lj.bin / jump_mcj.bin（KZP1 格式，22 维观测，见 kz_rl/jumpenv.py），观测和规则必须和 jumpenv.py 一模一样：
//   - 观测都是相对量：开始时的朝向 yaw0、开始位置 org0、起跳点 to_pos
//   - 手的惯性 / 限速：yaw_lp 0.4、yaw_jerk 2.0（训练值）
//   - 空中左右键跟着"想要的转向"走（往左转按 A、往右转按 D），KZ_JUMP_SYNC
//   - MCJ：蹲跳之间、最后落地到起跳，在地上不超过 4 帧（连蹲）
static struct Jump {
    bool on = false;
    int mode = 0;  // 0 LJ 1 MCJ
    float yaw0 = 0, ox = 0, oy = 0, oz = 0, tx = 0, ty = 0, to_speed = 0, prev_turn = 0, prev_vz = 0, prev_sp = 0;
    int t = 0, phase = 0, taps = 0, gnd = 0, air_t = 0, T0 = 300, prev_og = 1, switches = 0, air_side = 0, air_up = 0;
    float max_sp = 0;
    Policy pol[3];   // 0 LJ 1 MCJ 2 过板子 LJ（jump_ljb.bin，28 维，见 kz_rl/ljenv_gpu.py）
    // 过板子：局部坐标原点 = 起跳边上（玩家所在横向位置），+x = 跳的方向，+y = 左
    float ex = 0, ey = 0, dx = 1, dy = 0, h0 = 0, G = 0, D = 0, yl = 0, yr = 0, ll = 0, lr = 0, back = 0, max_x = 0;
} g_jump;
static const float JUMP_LP = 0.4f, JUMP_JERK = 2.0f;
static bool jump_on() { return g_jump.on && g_ext.active; }
static void jump_cancel() { g_jump.on = false; }

static void ljb_local(const float *p, float &x, float &y) {
    float rx = p[0] - g_jump.ex, ry = p[1] - g_jump.ey;
    x = rx * g_jump.dx + ry * g_jump.dy; y = -rx * g_jump.dy + ry * g_jump.dx;
}
static void ljb_obs(edict_t *e, float *o) {  // 同 ljenv_gpu.LJBlockEnv._obs
    entvars_t &v = e->v;
    const Jump &J = g_jump;
    float phi = std::atan2(J.dy, J.dx);
    float sp = std::sqrt(v.velocity[0] * v.velocity[0] + v.velocity[1] * v.velocity[1]);
    float va = std::atan2(v.velocity[1], v.velocity[0]) - phi, yaw = g_ext.yaw - phi;
    float mv = sp > 1 ? 1.f : 0.f;
    float x, y; ljb_local(v.origin, x, y);
    float dk = (v.flags & FL_DUCKING) ? 1.f : 0.f;
    float vals[28] = {sp / 300, v.velocity[2] / 300, mv * std::cos(va - yaw), mv * std::sin(va - yaw), std::cos(yaw), std::sin(yaw),
                      mv * std::cos(va), mv * std::sin(va),
                      (v.flags & FL_ONGROUND) ? 1.f : 0.f, dk, v.bInDuck ? 1.f : 0.f, dk, v.fuser2 / 1315.789429f, (v.oldbuttons & IN_JUMP) ? 1.f : 0.f,
                      (v.origin[2] - J.h0 - 36) / 18, (float)J.phase, (float)J.t / J.T0, -x / 200, (J.G - x) / 300, (J.yl - y) / 200, (y - J.yr) / 200,
                      (x - J.back) / 500, (J.ll - y) / 200, (y - J.lr) / 200, J.D / 100, v.flDuckTime / 1000, J.G / 300, J.prev_turn / 10};
    for (int i = 0; i < 28; ++i) o[i] = vals[i];
}
static void jump_obs(edict_t *e, float *o) {
    if (g_jump.mode == 2) { ljb_obs(e, o); return; }
    entvars_t &v = e->v;
    float sp = std::sqrt(v.velocity[0] * v.velocity[0] + v.velocity[1] * v.velocity[1]);
    float va = std::atan2(v.velocity[1], v.velocity[0]);
    float yaw = g_ext.yaw;
    bool mv = sp > 1;
    float dx = v.origin[0] - g_jump.ox, dy = v.origin[1] - g_jump.oy, c0 = std::cos(g_jump.yaw0), s0 = std::sin(g_jump.yaw0);
    float fwd = dx * c0 + dy * s0, lat = -dx * s0 + dy * c0;
    float air = g_jump.phase == 1 ? std::sqrt((v.origin[0] - g_jump.tx) * (v.origin[0] - g_jump.tx) + (v.origin[1] - g_jump.ty) * (v.origin[1] - g_jump.ty)) : 0;
    float dk = (v.flags & FL_DUCKING) ? 1.f : 0.f;
    float vals[22] = {sp / 300, v.velocity[2] / 300,
                      mv ? std::cos(va - yaw) : 0, mv ? std::sin(va - yaw) : 0,
                      std::cos(yaw - g_jump.yaw0), std::sin(yaw - g_jump.yaw0),
                      mv ? std::cos(va - g_jump.yaw0) : 0, mv ? std::sin(va - g_jump.yaw0) : 0,
                      (v.flags & FL_ONGROUND) ? 1.f : 0.f, dk, v.bInDuck ? 1.f : 0.f, dk,
                      v.fuser2 / 1315.789429f, (v.oldbuttons & IN_JUMP) ? 1.f : 0.f, (v.origin[2] - g_jump.oz) / 18,
                      (float)g_jump.phase, (float)g_jump.t / g_jump.T0, std::min(g_jump.taps, 8) / 4.0f,
                      fwd / 500, lat / 200, air / 300, v.flDuckTime / 1000};
    for (int i = 0; i < 22; ++i) o[i] = vals[i];
}
// 算动作并发给 exe
static void jump_act(edict_t *e) {
    const Policy &P = g_jump.pol[g_jump.mode];
    float obs[OBS] = {}, act[ACT] = {}, x[OBS];
    jump_obs(e, obs);
    static std::vector<float> h1, h2;
    h1.resize(P.a[0].rows); h2.resize(P.a[1].rows);
    for (int i = 0; i < P.nobs; ++i) x[i] = clampf((obs[i] - P.mean[i]) / P.std_[i], -10, 10);
    lin_fwd(P.a[0], x, h1.data(), true); lin_fwd(P.a[1], h1.data(), h2.data(), true); lin_fwd(P.a[2], h2.data(), act, false);
    for (int i = 0; i < P.nact; ++i) act[i] = clampf(act[i], -1, 1);
    float want = act[0] * 10.0f, turn = g_jump.prev_turn + JUMP_LP * (want - g_jump.prev_turn);
    turn = std::max(g_jump.prev_turn - JUMP_JERK, std::min(g_jump.prev_turn + JUMP_JERK, turn));
    g_jump.prev_turn = turn;
    float kf = act[1] > 0.33f ? 1.f : (act[1] < -0.33f ? -1.f : 0.f), ks = act[2] > 0.33f ? 1.f : (act[2] < -0.33f ? -1.f : 0.f);
    if (!(e->v.flags & FL_ONGROUND) && std::fabs(want) > 0.1f) ks = want > 0 ? -1.f : 1.f;  // 空中划步同步：往左转（yaw 增大）按 A
    bool duck = act[4] > 0 && !(g_jump.mode == 2 && (e->v.flags & FL_ONGROUND));  // 过板子：地上不蹲（同 ljenv_gpu）
    unsigned char keys = (kf > 0 ? 1 : 0) | (kf < 0 ? 2 : 0) | (ks < 0 ? 4 : 0) | (ks > 0 ? 8 : 0) | (act[3] > 0 ? 16 : 0) | (duck ? 32 : 0);
    if (g_jump.phase == 1) {  // 空中统计：划几下（换左右键）
        int side = ks < 0 ? -1 : (ks > 0 ? 1 : 0);
        if (side && g_jump.air_side && side != g_jump.air_side) g_jump.switches++;
        if (side) g_jump.air_side = side;
    }
    g_ext.yaw = wrap_angle(g_ext.yaw + turn * PI_F / 180.0f);
    g_snap = 1;  // 已经按手的惯性平滑过：exe 不再平滑
    ext_send(1, keys, 0, e->v.v_angle[1], e->v.v_angle[0], g_ext.yaw * 180.0f / PI_F, e->v.v_angle[0]);
    g_dec_keys = keys; g_dec_yaw = g_ext.yaw * 180.0f / PI_F;
}
static void jump_end(edict_t *e, bool ok, const char *why, float dist) {
    char m[256];
    const char *nm = g_jump.mode == 1 ? "MCJ" : (g_jump.mode == 2 ? "block LJ" : "LJ");
    if (ok)
        snprintf(m, sizeof(m), "[KZAI] %s: %.2f units | pre %.1f | max %.1f | strafes %d | sync %d%% | ducktaps %d\n", nm, dist, g_jump.to_speed,
                 g_jump.max_sp, g_jump.switches + 1, g_jump.air_t ? g_jump.air_up * 100 / g_jump.air_t : 0, g_jump.taps);
    else snprintf(m, sizeof(m), "[KZAI] %s failed (%s), speed %.1f\n", nm, why, g_jump.to_speed);
    if (g_jump.mode == 2) {
        char m2[160];
        snprintf(m2, sizeof(m2), "[KZAI] block: gap %.1f drop %.1f | %s by %.1f\n", g_jump.G, g_jump.D, ok ? "cleared" : "short",
                 ok ? dist - g_jump.G : g_jump.G - 16 - g_jump.max_x);
        size_t L = strlen(m); snprintf(m + L - 1, sizeof(m) - L + 1, " %s", m2 + 7);
    }
    chat_to(e, m);
    Log("%s", m);
    g_jump.on = false;
    ext_stop(ok ? 1 : 2);
}
static bool load_jump_policy(int mode) {
    const char *f = mode == 1 ? "jump_mcj.bin" : (mode == 2 ? "jump_ljb.bin" : "jump_lj.bin");
    if (g_jump.pol[mode].ok) return true;
    bool ok = load_policy_file(g_dir + f, g_jump.pol[mode]) && g_jump.pol[mode].nobs == (mode == 2 ? 28 : 22);
    Log("[KZAI] load %s: %s\n", f, ok ? "ok" : "FAILED");
    return ok;
}

// ---- 过板子 LJ：探测几何（F7 时）。只看世界碰撞（ignore_monsters），竖直往下打线找地面。
// 跳的方向先取视角，在板边两侧各打一条线算出板边的走向，改成垂直于板边；然后量起跳边、对面板边（间距 G、落差 D）、
// 两块板的左右范围、身后能助跑多长。找不到对面的板就返回 false（F7 退回平地 LJ）。
static bool ljb_floor(edict_t *e, float x, float y, float ztop, float &h) {
    TraceResult tr;
    float a[3] = {x, y, ztop}, b[3] = {x, y, ztop - 600};
    TRACE_LINE(a, b, ignore_monsters, e, &tr);
    if (tr.fStartSolid || tr.fAllSolid || tr.flFraction >= 1.0f || tr.vecPlaneNormal[2] < 0.7f) return false;
    h = tr.vecEndPos[2];
    return true;
}
static bool ljb_same(edict_t *e, float x, float y, float h0) { float h; return ljb_floor(e, x, y, h0 + 8, h) && std::fabs(h - h0) < 2.0f; }
// 从 (px,py) 沿 (dx,dy) 走，地面（高度 h0）在多远处没了；max 内都有地面返回 -1
static float ljb_edge(edict_t *e, float px, float py, float dx, float dy, float h0, float maxd) {
    float prev = 0;
    for (float s = 2; s <= maxd; s += 4) {
        if (!ljb_same(e, px + dx * s, py + dy * s, h0)) {
            float lo = prev, hi = s;
            for (int k = 0; k < 8; ++k) { float m = (lo + hi) / 2; if (ljb_same(e, px + dx * m, py + dy * m, h0)) lo = m; else hi = m; }
            return lo;
        }
        prev = s;
    }
    return -1;
}
static bool ljb_detect(edict_t *e, Jump &J, char *why, size_t wn) {
    float px = e->v.origin[0], py = e->v.origin[1], h0 = e->v.origin[2] - 36;
    if (!ljb_same(e, px, py, h0)) { snprintf(why, wn, "no floor under you"); return false; }
    float phi = e->v.v_angle[1] * PI_F / 180.0f, dx = std::cos(phi), dy = std::sin(phi);
    float ed = -1;
    for (int it = 0; it < 3; ++it) {  // 让跳的方向垂直于板边
        ed = ljb_edge(e, px, py, dx, dy, h0, 1500);
        if (ed < 0) { snprintf(why, wn, "no edge in front"); return false; }
        float nx = -dy, ny = dx;
        float e1 = ljb_edge(e, px - nx * 12, py - ny * 12, dx, dy, h0, ed + 64), e2 = ljb_edge(e, px + nx * 12, py + ny * 12, dx, dy, h0, ed + 64);
        if (e1 < 0 || e2 < 0 || std::fabs(e1 - e2) > 20) break;  // 板角上 / 板边不直：就用现在的方向
        float tx = 24 * dx - (e2 - e1) * nx, ty = 24 * dy - (e2 - e1) * ny, l = std::sqrt(tx * tx + ty * ty);
        float ndx = tx / l, ndy = ty / l;
        bool same = std::fabs(ndx - dx) < 1e-3f && std::fabs(ndy - dy) < 1e-3f;
        dx = ndx; dy = ndy;
        if (same) break;
    }
    ed = ljb_edge(e, px, py, dx, dy, h0, 1500);
    if (ed < 0) { snprintf(why, wn, "no edge in front"); return false; }
    J.dx = dx; J.dy = dy; J.h0 = h0;
    J.ex = px + dx * ed; J.ey = py + dy * ed;
    float nx = -dy, ny = dx;
    // 对面的板：沿跳的方向往前找第一块地面（高度 h0-130 … h0+2）
    float G = -1, h1 = 0;
    for (float s = 4; s <= 400; s += 2) {
        float h;
        if (ljb_floor(e, J.ex + dx * s, J.ey + dy * s, h0 + 8, h) && h <= h0 + 2 && h >= h0 - 130) {
            float lo = s - 2, hi = s;
            for (int k = 0; k < 8; ++k) {
                float m = (lo + hi) / 2, hm;
                if (ljb_floor(e, J.ex + dx * m, J.ey + dy * m, h0 + 8, hm) && std::fabs(hm - h) < 2) hi = m; else lo = m;
            }
            G = hi; h1 = h; break;
        }
    }
    if (G < 8) { snprintf(why, wn, "no landing block within 400 units"); return false; }
    J.G = G; J.D = h0 - h1;
    // 左右范围：起跳板在板边后 8 处，落地板在对面板边前 8 处（落地板可能横向错开：从横向 0 往两边找最近的一段）
    auto lat_extent = [&](float bx, float by, float hh, float &lft, float &rgt) -> bool {
        float best = 1e9f, c = 0; bool found = false;
        for (float t = 0; t <= 600 && !found; t += 4)
            for (float sg : {1.f, -1.f}) if (ljb_same(e, bx + nx * t * sg, by + ny * t * sg, hh)) { c = t * sg; found = true; break; }
        if (!found) return false;
        float l = c, r = c;
        while (l < c + 800 && ljb_same(e, bx + nx * (l + 2), by + ny * (l + 2), hh)) l += 2;
        while (r > c - 800 && ljb_same(e, bx + nx * (r - 2), by + ny * (r - 2), hh)) r -= 2;
        lft = l; rgt = r; (void)best; return true;
    };
    if (!lat_extent(J.ex - dx * 8, J.ey - dy * 8, h0, J.yl, J.yr)) { snprintf(why, wn, "takeoff block width?"); return false; }
    if (!lat_extent(J.ex + dx * (G + 8), J.ey + dy * (G + 8), h1, J.ll, J.lr)) { snprintf(why, wn, "landing block width?"); return false; }
    // 身后：地面到哪为止，或者撞墙（站立碰撞盒）
    float bk = ljb_edge(e, px, py, -dx, -dy, h0, 1500);
    if (bk < 0) bk = 1500;
    {
        TraceResult tr;
        float a[3] = {px, py, e->v.origin[2]}, b[3] = {px - dx * bk, py - dy * bk, e->v.origin[2]};
        TRACE_HULL(a, b, ignore_monsters, human_hull, e, &tr);
        if (!tr.fStartSolid && !tr.fAllSolid) bk *= tr.flFraction;
    }
    float x, y; ljb_local(e->v.origin, x, y);
    J.back = x - bk;   // 局部坐标里起跳板（能助跑的）后端
    Log("[KZAI] block LJ: edge %.0f ahead, gap %.1f, drop %.1f, takeoff lat %.0f..%.0f, landing lat %.0f..%.0f, run-up behind %.0f, dir %.1f deg\n",
        ed, G, J.D, J.yr, J.yl, J.lr, J.ll, bk, std::atan2(dy, dx) * 180 / PI_F);
    return true;
}
static void jump_start(const char *mode) {
    int md = !strncmp(mode, "mcj", 3) ? 1 : 0;
    edict_t *e = first_human();
    if (!e || e->v.deadflag != DEAD_NO || e->v.iuser1 || e->v.health <= 0) { Log("[KZAI] jump: no live player\n"); return; }
    if (!load_jump_policy(md)) { chat_to(e, "[KZAI] jump model missing (addons/kzai/jump_lj.bin / jump_mcj.bin)\n"); return; }
    if (g_ext.active) ext_stop(5);
    g_appr = 0; g_end_phase = 0;
    float sp = std::sqrt(e->v.velocity[0] * e->v.velocity[0] + e->v.velocity[1] * e->v.velocity[1]);
    if (!(e->v.flags & FL_ONGROUND) || sp > 5 || (e->v.flags & FL_DUCKING)) { chat_to(e, "[KZAI] stand still on flat ground (not ducked), then press F6/F7\n"); return; }
    Jump &J = g_jump;
    if (md == 0) {  // F7：前面有板子空隙就过板子，没有就平地 LJ
        char why[96] = "";
        if (load_jump_policy(2) && ljb_detect(e, J, why, sizeof(why))) md = 2;
        else if (why[0]) { char m[160]; snprintf(m, sizeof(m), "[KZAI] block LJ: %s -> flat LJ\n", why); chat_to(e, m); Log("%s", m); }
    }
    J.on = true; J.mode = md; J.T0 = md == 1 ? 500 : (md == 2 ? 600 : 300);
    J.max_x = -1e9f;
    J.yaw0 = wrap_angle(e->v.v_angle[1] * PI_F / 180.0f);
    J.ox = e->v.origin[0]; J.oy = e->v.origin[1]; J.oz = e->v.origin[2];
    J.t = 0; J.phase = 0; J.taps = 0; J.gnd = 0; J.air_t = 0; J.prev_og = 1; J.prev_turn = 0; J.prev_vz = 0; J.prev_sp = 0;
    J.switches = 0; J.air_side = 0; J.air_up = 0; J.max_sp = 0; J.to_speed = 0;
    g_ext.e = e; g_ext.active = true; g_ext.pending = false; g_ext.frame = 0; g_ext.t0 = gpGlobals->time;
    g_ext.yaw = J.yaw0;
    e->v.maxspeed = 250.0f;
    demo_start(e);
    Log("[KZAI] jump %s start at (%.1f %.1f %.1f) yaw %.1f\n", md == 1 ? "MCJ" : (md == 2 ? "block LJ" : "LJ"), J.ox, J.oy, J.oz, e->v.v_angle[1]);
    jump_act(e);
}
// 每条玩家指令执行完：同 jumpenv.step 的判定，然后算下一步
static void jump_step(edict_t *e) {
    Jump &J = g_jump;
    entvars_t &v = e->v;
    v.maxspeed = 250.0f;
    g_ext.frame++;
    g_ext.yaw = wrap_angle(v.v_angle[1] * PI_F / 180.0f);  // 闭环：从实际视角出发
    if (J.mode == 2) {  // 过板子（同 ljenv_gpu.step 的判定）
        int og = (v.flags & FL_ONGROUND) ? 1 : 0;
        float vz = v.velocity[2], sp = std::sqrt(v.velocity[0] * v.velocity[0] + v.velocity[1] * v.velocity[1]);
        float x, y; ljb_local(v.origin, x, y);
        J.t++;
        if (J.phase == 0 && J.prev_og && !og) {
            J.to_speed = sp;
            if (vz <= 200) { jump_end(e, false, x > 0 ? "walked off the edge" : "left the ground without jumping", 0); return; }
            if (v.flags & FL_DUCKING) { jump_end(e, false, "ducked takeoff", 0); return; }
            J.phase = 1; J.tx = v.origin[0]; J.ty = v.origin[1]; J.air_t = 0;
        } else if (J.phase == 1) {
            J.air_t++;
            if (sp > J.prev_sp + 1e-3f) J.air_up++;
            J.max_sp = std::max(J.max_sp, sp);
            J.max_x = std::max(J.max_x, x);
            if (J.air_t > 2 && (og || vz - J.prev_vz > 100)) {
                float dist = std::sqrt((v.origin[0] - J.tx) * (v.origin[0] - J.tx) + (v.origin[1] - J.ty) * (v.origin[1] - J.ty)) + 32;
                if (x >= J.G - 17) jump_end(e, true, "", dist);
                else jump_end(e, false, "landed back on the takeoff block", dist);
                return;
            }
            if (v.origin[2] < J.h0 + 36 - J.D - 60) { jump_end(e, false, "short", 0); return; }
        }
        if (J.phase == 0 && J.t >= J.T0) { J.to_speed = sp; jump_end(e, false, "no jump in time", 0); return; }
        if (J.air_t > 300) { jump_end(e, false, "too long in air", 0); return; }
        J.prev_og = og; J.prev_vz = vz; J.prev_sp = sp;
        jump_act(e);
        return;
    }
    int og = (v.flags & FL_ONGROUND) ? 1 : 0;
    float vz = v.velocity[2], sp = std::sqrt(v.velocity[0] * v.velocity[0] + v.velocity[1] * v.velocity[1]);
    J.t++;
    const int CHAIN = 4;
    if (J.phase == 0 && J.prev_og && !og) {
        if (vz > 200) {  // 起跳
            bool ducked = (v.flags & FL_DUCKING) != 0;
            bool ok = !ducked && (J.mode == 0 ? J.taps == 0 : (J.taps >= 2 && J.gnd <= CHAIN));
            J.to_speed = sp;
            if (!ok) { jump_end(e, false, ducked ? "ducked takeoff" : (J.mode ? "duck-tap chain broken" : "duck-tap"), 0); return; }
            J.phase = 1; J.tx = v.origin[0]; J.ty = v.origin[1]; J.air_t = 0;
        } else {  // 蹲跳弹起
            if (J.mode == 0) { J.to_speed = sp; jump_end(e, false, "duck-tap", 0); return; }
            if (J.taps > 0 && J.gnd > CHAIN) J.taps = 0;
            J.taps++;
        }
    }
    if (J.phase == 1) {
        J.air_t++;
        if (sp > J.prev_sp + 1e-3f) J.air_up++;
        J.max_sp = std::max(J.max_sp, sp);
        if (J.air_t > 2 && (og || vz - J.prev_vz > 100)) {
            float dist = std::sqrt((v.origin[0] - J.tx) * (v.origin[0] - J.tx) + (v.origin[1] - J.ty) * (v.origin[1] - J.ty)) + 32;
            float dz = v.origin[2] - J.oz;
            if (dz > 2 || dz < -22) Log("[KZAI] jump landed at different height (dz %.1f)\n", dz);
            jump_end(e, true, "", dist);
            return;
        }
    }
    float dx = v.origin[0] - J.ox, dy = v.origin[1] - J.oy, c0 = std::cos(J.yaw0), s0 = std::sin(J.yaw0);
    float fwd = dx * c0 + dy * s0, lat = -dx * s0 + dy * c0;
    if (std::fabs(lat) > 300 || fwd < -100) { J.to_speed = sp; jump_end(e, false, "ran off the area", 0); return; }
    if (J.phase == 0 && J.t >= J.T0) { J.to_speed = sp; jump_end(e, false, "no jump in time", 0); return; }
    if (J.air_t > 300) { jump_end(e, false, "too long in air", 0); return; }
    J.gnd = og ? J.gnd + 1 : 0;
    J.prev_og = og; J.prev_vz = vz; J.prev_sp = sp;
    jump_act(e);
}
