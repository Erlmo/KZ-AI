#include <array>
// kzsim.cpp — CS 1.6 (GoldSrc) 玩家移动模拟器，带 BSP 碰撞。
//
// 移动逻辑移植自 HL SDK / ReGameDLL 的 pm_shared（PM_PlayerMove 的 MOVETYPE_WALK 分支），
// 碰撞移植自 GoldSrc 的 PM_PlayerTrace / PM_RecursiveHullCheck（参考 Quake world.c 与 Xash3D pm_trace.c）。
// 全部使用 float，与 GoldSrc 一致。
//
// 坐标约定：玩家 origin 是碰撞盒中心（站立时脚底 = origin.z - 36），与游戏一致。
// 没有加载地图时，使用一块 z=0 的无限平地（由一个 clipnode 构成）。
//
// 尚未实现：蹲（hull 3 已加载，但 PM_Duck 未移植）、水（func_water）、斜坡滑行(surf)的特殊情况、PM_CheckStuck、
// 移动物体推动玩家（func_door 回升时）。梯子（func_ladder）见 PM_Ladder 移植部分。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

static const float PI_F = 3.14159265358979f;
static const float JUMP_FUSER2 = 1315.789429f;
static const float BUNNYJUMP_MAX_SPEED_FACTOR = 1.2f;
static const float MAX_VELOCITY = 2000.0f;
static const float STOP_EPSILON = 0.1f;
static const float DIST_EPSILON = 0.03125f;
static const int MAX_CLIP_PLANES = 5;
static const float MAX_JUMP_LOCK = 80.0f;
static const float MAX_CLIMB_SPEED = 200.0f;  // 梯子（PM_LadderMove）
// 梯子上玩家俯仰为 0（训练里一直平视）时改用这个俯仰（弧度，向下为正）。高手爬梯子都抬头约 45°（爬得最快），
// 平视爬太慢，有的梯子（j2s_4tunnels 40.6%）上不去。0 = 和以前一样。sim_set_ladder_pitch 设置（kzsim.LADDER_PITCH）
static float g_ladder_pitch = 0.0f;
enum { CONTENTS_EMPTY = -1, CONTENTS_SOLID = -2 };
enum { OBS_DIM = 16, STATE_DIM = 18, ACT_DIM = 6 };  // 动作：转角 前后 左右 跳 蹲 开枪

// usehull：0 = 站立（BSP hull 1），1 = 蹲（BSP hull 3）
static const int BSP_HULL[2] = {1, 3};
static const float PLAYER_MINS[2][3] = {{-16, -16, -36}, {-16, -16, -18}};
static const float PLAYER_MAXS[2][3] = {{16, 16, 36}, {16, 16, 18}};

struct Params {
    float gravity = 800.0f;
    float accelerate = 5.0f;
    float airaccelerate = 10.0f;   // KZ 标准（录像中读到的服务器值）
    float friction = 4.0f;
    float stopspeed = 75.0f;
    float maxspeed = 250.0f;       // 刀/USP
    float fps = 100.0f;
    float bhop_cap = 1.0f;
    float episode_frames = 400.0f;
    float max_yaw_deg = 10.0f;
    float key_speed = 400.0f;
    float rand_start_yaw_deg = 0.0f;
    float auto_reset = 1.0f;
    float rand_start_frac = 0.0f;
    float jump_lock_frac = 0.0f;
    float edgefriction = 2.0f;
    float stepsize = 18.0f;
    float bounce = 1.0f;
    // 真实游戏扰动（从 kzai 插件在真实 CS 里采集的数据得到；0 = 关）
    float msec_short_prob = 0.0f;  // 这一步只有 9 毫秒的概率
    float msec_long_prob = 0.0f;   // 这一步 11–20 毫秒（卡顿）的概率
    float yaw_quant_deg = 0.0f;    // 转角按鼠标格子取整（度/格），余数留到下一步
    float jump_delay_prob = 0.0f;  // 跳键状态变化时晚一帧生效的概率
    // 手的物理限制：每帧转角（度/帧）相对上一帧最多改变这么多（度/帧²），0 = 不限制。
    // 人转鼠标时转速不能瞬间反向，必须先减速再加速（paslalala 腾空时 99.9% 在 2.0 以内），来回小抖动就做不出来
    float yaw_jerk = 0.0f;
    // 手的惯性：实际转速每帧只向 AI 想要的转速靠近这个比例（一阶低通，0 或 1 = 不用）。
    // 0.4 时一帧一翻的来回小抖动只剩约 1/4，十几帧一下的正常左右摆几乎不受影响（约 1.5 帧延迟）
    float yaw_lp = 0.0f;
    // bhop 方块被踩后先停这么多秒再开始下沉（KZ 服务器的 bhop 方块处理：给 0.1 秒左右起跳时间）。
    // 0 = 一踩就动（老三张图的方块很慢 100–150，一直是 0；kzbr_underground 的方块 400–1000 必须有延迟才跳得起来）
    float door_delay = 0.0f;
    // 开枪打可打碎物体（func_breakable）：开枪键按下的那一帧（松开后再按才算下一枪）沿视角水平方向打一发，
    // 点碰撞（hull 0）先碰到的是可打碎物体就扣血，血 <= 0 就碎掉（不再挡路）。USP 一枪 34，射速间隔 0.15 秒
    float shot_damage = 34.0f;
    float shot_range = 2048.0f;
    float shot_cooldown = 0.15f;
    float shot_penalty = 0.0f;   // 每开一枪扣的奖励（防止乱开枪）
    float shot_cone = 60.0f;     // 开枪自动瞄的水平范围（视角左右各多少度）
    // 全图训练：多少帧没刷新最远进度算卡住。有的地方必须原地等（kzbr_underground 59.5%：等踩沉的方块升回来约 2 秒）
    float stall_frames = 150.0f;
    // 落到会沉的方块（门）上时，按离方块中心多近加分：正中 +land_center，压着边 0（让 AI 留余量，带噪声也落得上）
    float land_center = 0.0f;
    // 真实游戏输入（给纯键鼠 exe 生成输入序列）：mouse_sens > 0 时转角按鼠标整数格子（sensitivity × m_yaw），
    // 客户端视角按游戏的 float 累加，发给服务器的角度按 16 位截断（和游戏的 usercmd 编码一致）
    float mouse_sens = 0.0f;
    float mouse_myaw = 0.022f;
    // 1 = 开枪必须真的打中（exe 会转过去瞄准再开枪）：没打中不算开枪；打中的那一帧松开移动键（转视角不影响移动）
    float real_shot = 0.0f;
    // 1 = 站在移动的门/方块上的玩家跟着一起移动（GoldSrc SV_PushMove：groundentity 是这扇门的玩家被带着走）。
    // 游戏里实测（kzbr_underground）：方块一踩就以 400 单位/秒下沉，玩家跟着下沉、仍算站在上面，下一帧照样能起跳
    float door_carry = 0.0f;
    // 1 = CS 原版跳后减速（fuser2：落地走路每帧按比例减水平速度、连跳起跳高度变低）；0 = 关（部分服务器插件去掉了，如 simen 的 MPBHOP 录像）
    float slowdown = 1.0f;
    // 12-15：这个比例的环境里 bhop 方块不沉（见 env_nosink）；0 = 全部按 door_delay
    float door_nosink = 0.0f;
    // 12-15：长帧（msec_long_prob）的时长 = 11 + [0, span) 毫秒；span 1 = 只有 11 毫秒（fps_max 99.x 实测长帧几乎全是 11）
    float msec_long_span = 10.0f;
    // 12-15：卡顿长尾，这一步 12–40 毫秒的概率（游戏里偶尔有 22–36 毫秒的帧）
    float msec_tail_prob = 0.0f;
};
static const int N_PARAMS = 40;
static_assert(sizeof(Params) == sizeof(float) * N_PARAMS, "Params 必须是 N_PARAMS 个 float");

// ---------------------------------------------------------------- 地图

struct Plane { float n[3]; float d; int type; };
struct ClipNode { int plane; int child[2]; };
enum { ENT_STATIC = 0, ENT_DOOR = 1, ENT_BREAK = 2 };  // ENT_BREAK：movedist = 血量
struct EntModel {
    int kind;
    int head[4];        // 各 BSP hull 的根 clipnode
    float mins[3], maxs[3];
    float movedir[3];   // 门：移动方向（单位向量）
    float movedist, speed, wait;
};
struct Teleport { float mins[3], maxs[3]; float dest[3]; float dest_yaw; int head[4]; };
// func_ladder：包围盒 + 各 hull 的碰撞树根节点（head[1..3] < 0 表示只用包围盒判断）
struct Ladder { float mins[3], maxs[3]; int head[4]; float pitch; };   // pitch：这个梯子上平视时用的俯仰（弧度，0 = 用 g_ladder_pitch）

struct Map {
    std::vector<Plane> planes;
    std::vector<ClipNode> clip;
    std::vector<EntModel> ents;   // ents[0] = 世界
    std::vector<Teleport> tele;
    std::vector<Ladder> ladders;  // 没有梯子的地图为空（物理和以前完全一样）
    std::vector<int> door_slot;   // ent 下标 → 门状态下标（非门为 -1）；可打碎物体的状态排在所有门后面（timer = 剩余血量）
    int n_doors = 0;
    std::vector<int> breaks;      // 可打碎物体的 ent 下标
    bool flat = true;
};

static std::shared_ptr<Map> make_flat_map() {
    auto m = std::make_shared<Map>();
    // 平地 z=0：hull 1 里玩家中心必须 >= 36，hull 3 里 >= 18
    m->planes.push_back({{0, 0, 1}, 36.0f, 2});
    m->planes.push_back({{0, 0, 1}, 18.0f, 2});
    m->clip.push_back({0, {CONTENTS_EMPTY, CONTENTS_SOLID}});
    m->clip.push_back({1, {CONTENTS_EMPTY, CONTENTS_SOLID}});
    EntModel w{};
    w.kind = ENT_STATIC;
    w.head[0] = 0; w.head[1] = 0; w.head[2] = 0; w.head[3] = 1;
    for (int k = 0; k < 3; ++k) { w.mins[k] = -1e9f; w.maxs[k] = 1e9f; }
    m->ents.push_back(w);
    m->door_slot.push_back(-1);
    m->flat = true;
    return m;
}

// ---------------------------------------------------------------- 玩家与门的状态

struct DoorState { float pos; int state; float timer; };  // state: 0 底部 1 移动中 2 到位等待 3 回程
enum { DOOR_BOTTOM = 0, DOOR_GOING = 1, DOOR_TOP = 2, DOOR_RETURN = 3, DOOR_WAIT = 4 };

struct Player {
    float org[3];
    float vel[3];
    float yaw;
    int groundent;  // -1 = 空中
    int oldjump;
    float fuser2;
    int frame;
    int keys;
    int practice;
    int jump_lock;
    int usehull;    // 0 站立 1 蹲（碰撞盒）
    int ducking;    // FL_DUCKING：已经完全蹲下
    int induck;     // bInDuck：地面下蹲过程中（0.4 秒）
    float ducktime; // flDuckTime（毫秒，从 1000 往下减）
    int oldduck;    // 上一帧是否按着蹲
    float view_ofs; // 眼睛相对碰撞盒中心的高度（站 17，蹲 12，下蹲过程中逐渐变化）
    float yaw_resid; // 转角取整后的余数（度）
    float prev_turn; // 上一帧实际转角（度/帧），给 yaw_jerk 限制用
    int jb_prev;     // 上一步实际生效的跳键
    int teleported; // 本帧是否触发了传送
    int att_prev;   // 上一帧是否按着开枪
    float shot_cd;  // 开枪冷却（秒）
    int shots;      // 本帧开了几枪（算奖励用）
    int ground_frames; // 连续在地上多少帧（观测用：要原地等的地方靠它掐时间）
    // 真实输入模式
    float cyaw;      // 客户端视角 yaw（度，float 累加，不取模）
    float cyaw_prev; // 本帧鼠标移动之前的客户端 yaw
    int cyaw_set;
    int pending;     // 上一帧转过去瞄准，这一帧要转回来的格数（合进这一帧的鼠标移动）
    int mcount;      // 本帧鼠标横向移动格数（往右为正）
    int shot_hit;    // 本帧开枪打中的可打碎物体（-1 没有）
    float aim_pt[3]; // 打中时瞄的点
    // 梯子
    float pitch;     // 俯仰（弧度，向下为正）；只影响梯子上的移动。训练里一直是 0（平视），录像验证时用 sim_set_pitch 设置
    int onladder;    // 本帧在梯子上（MOVETYPE_FLY）
    float ladder_n[3]; // 梯子朝外的法线（本帧）
    // 地图环境用
    int route_idx;  // 当前所在路线段
    float prog;     // 沿路线的进度（单位：游戏单位）
    float start_prog, best_prog;
    int stall;      // 多少帧没有刷新最远进度
    int demo_k;     // 录像残差（按时间）：当前对齐到录像第几帧
    int low;        // 连续多少帧低于路线（掉到下层）
};

struct RoutePt { float p[3]; float s; };

struct Sim {
    Params p;
    std::shared_ptr<Map> map;
    std::vector<Player> pl;
    std::vector<std::vector<DoorState>> doors;   // 每个玩家一份
    std::vector<std::vector<int>> active_doors;  // 正在运动的门（加速更新）
    std::vector<std::mt19937> rng;
    float start[3] = {0, 0, 36};
    float start_yaw = 0;
    // 地图环境：参考路线（录像轨迹）和开局状态（录像中的帧）
    std::vector<RoutePt> route;
    std::vector<std::vector<int>> door_cand;   // 每个路线点：前方路线附近可能有的门（候选，ent 下标）；观测只在候选里精确算（结果和全扫一样）
    std::vector<std::vector<float>> starts;  // x y z vx vy vz yaw onground fuser2 oldjump route_idx
    std::vector<int> forced_start;           // 每个环境下次重置时用的开局（-1 = 随机）
    // 单段特训：到达目标（进度 + 高度）就判成功结束；段内按高手速度给一点参考奖励
    struct Segment {
        int on = 0;
        float goal_s = 0, goal_z = 0, bonus = 0;
        float lo_s = 0, hi_s = 0, speed_coef = 0;  // 速度参考奖励的生效区间和权重
        int stall_frames = 150, max_frames = 0;    // max_frames > 0：每局最多跑这么多帧（按超时结束）
        std::vector<float> ref_speed;              // 每个路线点上高手的水平速度
        float z_coef = 0;                          // 段内高度跟随：和高手在同一路线点的高度差超过 8，每帧最多扣 z_coef
    } seg;
    // 偏离路线：连续 frames 帧比路线附近最低点低 margin 以上，按掉坑处理（下层不一定有传送）
    struct OffRoute {
        int frames = 0;            // 0 = 关闭
        float margin = 40;
        std::vector<float> min_z;  // 每个路线点附近（前后一段）的录像最低高度
    } off;
    // 传送门：录像走过的传送（换关）不算掉坑。每条 [传送序号, 来源路线点下限, 上限, 落点路线点]
    std::vector<std::array<int, 4>> portals;
    // 录像残差：每个路线点一份录像动作（6 维），AI 的动作加在它上面（空 = 关）
    std::vector<float> resid;
    // 录像残差（按时间跟录像）：每帧 [朝向(度), 前后, 左右, 跳, 蹲]；路线点 → 录像帧；开局 → 录像帧
    std::vector<float> rframes;
    std::vector<int> rroute, rstart;
};

// ---------------------------------------------------------------- 碰撞

struct Trace {
    bool allsolid, startsolid, inopen, inwater;
    float fraction;
    float endpos[3];
    float normal[3];
    float dist;
    int ent;
};

static inline float dot3(const float* a, const float* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
static inline float len3(const float* v) { return std::sqrt(dot3(v, v)); }

static inline float plane_dist(const Plane& pl, const float* p) {
    return pl.type < 3 ? p[pl.type] - pl.d : dot3(pl.n, p) - pl.d;
}

static int hull_point_contents(const Map& m, int num, const float* p) {
    while (num >= 0) {
        const ClipNode& node = m.clip[num];
        num = plane_dist(m.planes[node.plane], p) < 0 ? node.child[1] : node.child[0];
    }
    return num;
}

static bool recursive_hull_check(const Map& m, int head, int num, float p1f, float p2f,
                                 const float* p1, const float* p2, Trace& tr) {
    if (num < 0) {
        if (num != CONTENTS_SOLID) {
            tr.allsolid = false;
            if (num == CONTENTS_EMPTY) tr.inopen = true; else tr.inwater = true;
        } else {
            tr.startsolid = true;
        }
        return true;
    }
    const ClipNode& node = m.clip[num];
    const Plane& pl = m.planes[node.plane];
    float t1 = plane_dist(pl, p1), t2 = plane_dist(pl, p2);
    if (t1 >= 0 && t2 >= 0) return recursive_hull_check(m, head, node.child[0], p1f, p2f, p1, p2, tr);
    if (t1 < 0 && t2 < 0) return recursive_hull_check(m, head, node.child[1], p1f, p2f, p1, p2, tr);

    float frac = t1 < 0 ? (t1 + DIST_EPSILON) / (t1 - t2) : (t1 - DIST_EPSILON) / (t1 - t2);
    if (frac < 0) frac = 0;
    if (frac > 1) frac = 1;
    float midf = p1f + (p2f - p1f) * frac;
    float mid[3];
    for (int i = 0; i < 3; ++i) mid[i] = p1[i] + frac * (p2[i] - p1[i]);
    int side = t1 < 0 ? 1 : 0;

    if (!recursive_hull_check(m, head, node.child[side], p1f, midf, p1, mid, tr)) return false;
    if (hull_point_contents(m, node.child[side ^ 1], mid) != CONTENTS_SOLID)
        return recursive_hull_check(m, head, node.child[side ^ 1], midf, p2f, mid, p2, tr);
    if (tr.allsolid) return false;

    if (!side) { for (int i = 0; i < 3; ++i) tr.normal[i] = pl.n[i]; tr.dist = pl.d; }
    else { for (int i = 0; i < 3; ++i) tr.normal[i] = -pl.n[i]; tr.dist = -pl.d; }

    while (hull_point_contents(m, head, mid) == CONTENTS_SOLID) {
        frac -= 0.1f;
        if (frac < 0) {
            tr.fraction = midf;
            for (int i = 0; i < 3; ++i) tr.endpos[i] = mid[i];
            return false;
        }
        midf = p1f + (p2f - p1f) * frac;
        for (int i = 0; i < 3; ++i) mid[i] = p1[i] + frac * (p2[i] - p1[i]);
    }
    tr.fraction = midf;
    for (int i = 0; i < 3; ++i) tr.endpos[i] = mid[i];
    return false;
}

struct PM {
    const Params& p;
    const Map& m;
    Player& s;
    std::vector<DoorState>& doors;
    float dt, msec;
    int touched[8];
    int ntouched;
};

static void ent_offset(const PM& pm, int e, float* off) {
    const EntModel& em = pm.m.ents[e];
    if (em.kind == ENT_DOOR) {
        float pos = pm.doors[pm.m.door_slot[e]].pos;
        for (int k = 0; k < 3; ++k) off[k] = em.movedir[k] * pos;
    } else {
        off[0] = off[1] = off[2] = 0;
    }
}

// PM_PlayerTrace：对世界和所有实体做碰撞盒扫掠，取最近的命中
static Trace player_trace(const PM& pm, const float* start, const float* end) {
    Trace total{};
    total.fraction = 1;
    total.ent = -1;
    for (int k = 0; k < 3; ++k) total.endpos[k] = end[k];
    const int uh = pm.s.usehull, bh = BSP_HULL[uh];
    const Map& m = pm.m;
    for (int e = 0; e < (int)m.ents.size(); ++e) {
        const EntModel& em = m.ents[e];
        if (em.kind == ENT_BREAK && pm.doors[m.door_slot[e]].timer <= 0) continue;  // 已经打碎
        float off[3];
        ent_offset(pm, e, off);
        if (e > 0) {  // 粗筛：扫掠包围盒和实体包围盒不相交就跳过
            bool hit = true;
            for (int k = 0; k < 3 && hit; ++k) {
                float lo = std::min(start[k], end[k]) + PLAYER_MINS[uh][k] - 1;
                float hi = std::max(start[k], end[k]) + PLAYER_MAXS[uh][k] + 1;
                if (hi < em.mins[k] + off[k] || lo > em.maxs[k] + off[k]) hit = false;
            }
            if (!hit) continue;
        }
        float s_l[3], e_l[3];
        for (int k = 0; k < 3; ++k) { s_l[k] = start[k] - off[k]; e_l[k] = end[k] - off[k]; }
        Trace tr{};
        tr.fraction = 1;
        tr.allsolid = true;
        for (int k = 0; k < 3; ++k) tr.endpos[k] = e_l[k];
        recursive_hull_check(m, em.head[bh], em.head[bh], 0, 1, s_l, e_l, tr);
        if (tr.allsolid) tr.startsolid = true;
        if (tr.startsolid) tr.fraction = 0;
        if (tr.fraction < total.fraction) {
            for (int k = 0; k < 3; ++k) tr.endpos[k] += off[k];
            total = tr;
            total.ent = e;
        }
    }
    return total;
}

static void add_touched(PM& pm, int ent) {
    if (ent <= 0) return;
    for (int i = 0; i < pm.ntouched; ++i) if (pm.touched[i] == ent) return;
    if (pm.ntouched < 8) pm.touched[pm.ntouched++] = ent;
}

// ---------------------------------------------------------------- pm_shared 移植

static void check_velocity(Player& s) {
    for (int i = 0; i < 3; ++i) {
        if (s.vel[i] > MAX_VELOCITY) s.vel[i] = MAX_VELOCITY;
        else if (s.vel[i] < -MAX_VELOCITY) s.vel[i] = -MAX_VELOCITY;
    }
}

static void categorize_position(PM& pm) {
    Player& s = pm.s;
    float point[3] = {s.org[0], s.org[1], s.org[2] - 2};
    if (s.vel[2] > 180.0f) {
        s.groundent = -1;
        return;
    }
    Trace tr = player_trace(pm, s.org, point);
    s.groundent = tr.normal[2] < 0.7f ? -1 : tr.ent;
    if (s.groundent != -1 && !tr.startsolid && !tr.allsolid)
        for (int k = 0; k < 3; ++k) s.org[k] = tr.endpos[k];
    if (tr.ent > 0) add_touched(pm, tr.ent);
}

static int clip_velocity(const float* in, const float* n, float* out, float overbounce) {
    int blocked = 0;
    if (n[2] > 0) blocked |= 1;
    if (n[2] == 0) blocked |= 2;
    float backoff = dot3(in, n) * overbounce;
    for (int i = 0; i < 3; ++i) {
        out[i] = in[i] - n[i] * backoff;
        if (out[i] > -STOP_EPSILON && out[i] < STOP_EPSILON) out[i] = 0;
    }
    return blocked;
}

static int fly_move(PM& pm) {
    Player& s = pm.s;
    float planes[MAX_CLIP_PLANES][3];
    float primal[3], original[3], newv[3];
    for (int k = 0; k < 3; ++k) primal[k] = original[k] = s.vel[k];
    int numplanes = 0, blocked = 0;
    float time_left = pm.dt, all_fraction = 0;

    for (int bump = 0; bump < 4; ++bump) {
        if (s.vel[0] == 0 && s.vel[1] == 0 && s.vel[2] == 0) break;
        float end[3];
        for (int k = 0; k < 3; ++k) end[k] = s.org[k] + time_left * s.vel[k];
        Trace tr = player_trace(pm, s.org, end);
        all_fraction += tr.fraction;
        if (tr.allsolid) { s.vel[0] = s.vel[1] = s.vel[2] = 0; return 4; }
        if (tr.fraction > 0) {
            for (int k = 0; k < 3; ++k) { s.org[k] = tr.endpos[k]; original[k] = s.vel[k]; }
            numplanes = 0;
        }
        if (tr.fraction == 1) break;
        add_touched(pm, tr.ent);
        if (tr.normal[2] > 0.7f) blocked |= 1;
        if (tr.normal[2] == 0) blocked |= 2;
        time_left -= time_left * tr.fraction;
        if (numplanes >= MAX_CLIP_PLANES) { s.vel[0] = s.vel[1] = s.vel[2] = 0; break; }
        for (int k = 0; k < 3; ++k) planes[numplanes][k] = tr.normal[k];
        numplanes++;

        if (numplanes == 1 && s.groundent == -1 && !s.onladder) {  // 梯子上是 MOVETYPE_FLY：走下面的通用分支
            // 空中撞到一个面（movetype WALK 且不在地面）
            for (int i = 0; i < numplanes; ++i) {
                if (planes[i][2] > 0.7f) {
                    clip_velocity(original, planes[i], newv, 1);
                    for (int k = 0; k < 3; ++k) original[k] = newv[k];
                } else {
                    clip_velocity(original, planes[i], newv, 1.0f + pm.p.bounce * (1 - 1.0f));
                }
            }
            for (int k = 0; k < 3; ++k) s.vel[k] = original[k] = newv[k];
        } else {
            int i, j;
            for (i = 0; i < numplanes; ++i) {
                clip_velocity(original, planes[i], s.vel, 1);
                for (j = 0; j < numplanes; ++j)
                    if (j != i && dot3(s.vel, planes[j]) < 0) break;
                if (j == numplanes) break;
            }
            if (i == numplanes) {
                if (numplanes != 2) { s.vel[0] = s.vel[1] = s.vel[2] = 0; break; }
                float dir[3] = {planes[0][1]*planes[1][2] - planes[0][2]*planes[1][1],
                                planes[0][2]*planes[1][0] - planes[0][0]*planes[1][2],
                                planes[0][0]*planes[1][1] - planes[0][1]*planes[1][0]};
                float d = dot3(dir, s.vel);
                for (int k = 0; k < 3; ++k) s.vel[k] = dir[k] * d;
            }
            if (dot3(s.vel, primal) <= 0) { s.vel[0] = s.vel[1] = s.vel[2] = 0; break; }
        }
    }
    if (all_fraction == 0) s.vel[0] = s.vel[1] = s.vel[2] = 0;
    return blocked;
}

static void friction(PM& pm) {
    Player& s = pm.s;
    float speed = len3(s.vel);
    if (speed < 0.1f) return;
    float drop = 0;
    if (s.groundent != -1) {
        // 边缘摩擦：前方 16 单位、脚底高度往下 34 单位都是空的，摩擦 ×edgefriction
        float start[3], stop[3];
        start[0] = stop[0] = s.org[0] + s.vel[0] / speed * 16;
        start[1] = stop[1] = s.org[1] + s.vel[1] / speed * 16;
        start[2] = s.org[2] + PLAYER_MINS[s.usehull][2];
        stop[2] = start[2] - 34;
        Trace tr = player_trace(pm, start, stop);
        float fric = tr.fraction == 1.0f ? pm.p.friction * pm.p.edgefriction : pm.p.friction;
        float control = speed < pm.p.stopspeed ? pm.p.stopspeed : speed;
        drop += control * fric * pm.dt;
    }
    float newspeed = speed - drop;
    if (newspeed < 0) newspeed = 0;
    newspeed /= speed;
    for (int k = 0; k < 3; ++k) s.vel[k] *= newspeed;
}

static void accelerate(Player& s, const float* wishdir, float wishspeed, float accel, float dt) {
    float add = wishspeed - dot3(s.vel, wishdir);
    if (add <= 0) return;
    float acc = accel * dt * wishspeed;
    if (acc > add) acc = add;
    for (int i = 0; i < 3; ++i) s.vel[i] += acc * wishdir[i];
}

static void air_accelerate(Player& s, const float* wishdir, float wishspeed, float accel, float dt) {
    if (wishspeed == 0) return;
    float wishspd = wishspeed > 30.0f ? 30.0f : wishspeed;
    float add = wishspd - dot3(s.vel, wishdir);
    if (add <= 0) return;
    float acc = accel * wishspeed * dt;
    if (acc > add) acc = add;
    for (int i = 0; i < 3; ++i) s.vel[i] += acc * wishdir[i];
}

static void wish(const Params& p, const Player& s, float fm, float sm, float* wishdir, float& wishspeed) {
    float cy = std::cos(s.yaw), sy = std::sin(s.yaw);
    float wv[3] = {cy * fm + sy * sm, sy * fm - cy * sm, 0};
    wishspeed = std::sqrt(wv[0] * wv[0] + wv[1] * wv[1]);
    if (wishspeed > 0) { wishdir[0] = wv[0] / wishspeed; wishdir[1] = wv[1] / wishspeed; }
    else { wishdir[0] = wishdir[1] = 0; }
    wishdir[2] = 0;
    if (wishspeed > p.maxspeed) wishspeed = p.maxspeed;
}

static void walk_move(PM& pm, float fm, float sm) {
    Player& s = pm.s;
    if (s.fuser2 > 0 && pm.p.slowdown > 0.5f) {
        float r = (100.0f - s.fuser2 * 0.001f * 19.0f) * 0.01f;
        s.vel[0] *= r; s.vel[1] *= r;
    }
    float wishdir[3], wishspeed;
    wish(pm.p, s, fm, sm, wishdir, wishspeed);
    s.vel[2] = 0;
    accelerate(s, wishdir, wishspeed, pm.p.accelerate, pm.dt);
    s.vel[2] = 0;
    if (len3(s.vel) < 1.0f) { s.vel[0] = s.vel[1] = s.vel[2] = 0; return; }

    int oldground = s.groundent;
    float dest[3] = {s.org[0] + s.vel[0] * pm.dt, s.org[1] + s.vel[1] * pm.dt, s.org[2]};
    Trace tr = player_trace(pm, s.org, dest);
    if (tr.fraction == 1) { for (int k = 0; k < 3; ++k) s.org[k] = tr.endpos[k]; return; }
    if (oldground == -1) return;

    // 上台阶：分别试"直接滑"和"抬高 stepsize 再滑再落下"，取水平走得更远的
    float original[3], originalvel[3], down[3], downvel[3];
    for (int k = 0; k < 3; ++k) { original[k] = s.org[k]; originalvel[k] = s.vel[k]; }
    fly_move(pm);
    for (int k = 0; k < 3; ++k) { down[k] = s.org[k]; downvel[k] = s.vel[k]; }
    for (int k = 0; k < 3; ++k) { s.org[k] = original[k]; s.vel[k] = originalvel[k]; }

    for (int k = 0; k < 3; ++k) dest[k] = s.org[k];
    dest[2] += pm.p.stepsize;
    tr = player_trace(pm, s.org, dest);
    if (!tr.startsolid && !tr.allsolid) for (int k = 0; k < 3; ++k) s.org[k] = tr.endpos[k];
    fly_move(pm);
    for (int k = 0; k < 3; ++k) dest[k] = s.org[k];
    dest[2] -= pm.p.stepsize;
    tr = player_trace(pm, s.org, dest);
    bool usedown = tr.normal[2] < 0.7f;
    if (!usedown) {
        if (!tr.startsolid && !tr.allsolid) for (int k = 0; k < 3; ++k) s.org[k] = tr.endpos[k];
        float dd = (down[0]-original[0])*(down[0]-original[0]) + (down[1]-original[1])*(down[1]-original[1]);
        float ud = (s.org[0]-original[0])*(s.org[0]-original[0]) + (s.org[1]-original[1])*(s.org[1]-original[1]);
        usedown = dd > ud;
    }
    if (usedown) { for (int k = 0; k < 3; ++k) { s.org[k] = down[k]; s.vel[k] = downvel[k]; } }
    else s.vel[2] = downvel[2];
}

static void air_move(PM& pm, float fm, float sm) {
    float wishdir[3], wishspeed;
    wish(pm.p, pm.s, fm, sm, wishdir, wishspeed);
    air_accelerate(pm.s, wishdir, wishspeed, pm.p.airaccelerate, pm.dt);
    fly_move(pm);
}

static void prevent_mega_bunny_jumping(const Params& p, Player& s) {
    float maxscaled = BUNNYJUMP_MAX_SPEED_FACTOR * p.maxspeed;
    if (maxscaled <= 0) return;
    float spd = len3(s.vel);
    if (spd <= maxscaled) return;
    float frac = (maxscaled / spd) * 0.8f;
    for (int k = 0; k < 3; ++k) s.vel[k] *= frac;
}

static void jump(PM& pm) {
    Player& s = pm.s;
    if (s.groundent == -1) { s.oldjump = 1; return; }
    if (s.oldjump) return;
    s.groundent = -1;
    if (pm.p.bhop_cap > 0.5f) prevent_mega_bunny_jumping(pm.p, s);
    s.vel[2] = std::sqrt(2.0f * 800.0f * 45.0f);
    if (s.fuser2 > 0 && pm.p.slowdown > 0.5f) s.vel[2] *= (100.0f - s.fuser2 * 0.001f * 19.0f) * 0.01f;
    s.fuser2 = JUMP_FUSER2;
    s.vel[2] -= pm.p.gravity * 0.5f * pm.dt;
    s.oldjump = 1;
}

// ---------------------------------------------------------------- 蹲（PM_Duck / PM_UnDuck）

static const float VEC_VIEW = 17.0f, VEC_DUCK_VIEW = 12.0f, TIME_TO_DUCK = 0.4f;
static const float PLAYER_DUCKING_MULTIPLIER = 0.333f;

static bool test_position_stuck(const PM& pm, const float* org) {
    return player_trace(pm, org, org).startsolid;
}

// PM_FixPlayerCrouchStuck：卡住了就往 direction 方向一次挪 1 单位，最多 36 次
static void fix_crouch_stuck(PM& pm, int direction) {
    Player& s = pm.s;
    if (!test_position_stuck(pm, s.org)) return;
    float z0 = s.org[2];
    for (int i = 0; i < 36; ++i) {
        s.org[2] += (float)direction;
        if (!test_position_stuck(pm, s.org)) return;
    }
    s.org[2] = z0;
}

static void unduck(PM& pm) {
    Player& s = pm.s;
    float neworg[3] = {s.org[0], s.org[1], s.org[2]};
    if (s.groundent != -1) neworg[2] += PLAYER_MINS[1][2] - PLAYER_MINS[0][2];  // 地面上起身：中心抬高 18
    if (test_position_stuck(pm, neworg)) return;        // 用当前碰撞盒检查
    s.usehull = 0;
    if (test_position_stuck(pm, neworg)) { s.usehull = 1; return; }  // 站立碰撞盒放不下：继续蹲着
    s.ducking = 0;
    s.induck = 0;
    s.view_ofs = VEC_VIEW;
    s.ducktime = 0;
    for (int k = 0; k < 3; ++k) s.org[k] = neworg[k];
    categorize_position(pm);
}

static float spline_fraction(float value, float scale) {
    value = scale * value;
    float v2 = value * value;
    return 3 * v2 - 2 * v2 * value;
}

static void duck(PM& pm, bool duck_btn, float& fm, float& sm) {
    Player& s = pm.s;
    bool pressed = duck_btn && !s.oldduck;
    s.oldduck = duck_btn ? 1 : 0;
    if (!(duck_btn || s.induck || s.ducking)) return;
    if (!duck_btn) {
        if (s.ducking) { fm *= PLAYER_DUCKING_MULTIPLIER; sm *= PLAYER_DUCKING_MULTIPLIER; }
        unduck(pm);
        return;
    }

    if (pressed && !s.ducking) { s.ducktime = 1000; s.induck = 1; }
    // 录像显示：按下蹲的那一帧起（下蹲过程中）移动就按 1/3 计算，不是等完全蹲下
    if (s.ducking || s.induck) { fm *= PLAYER_DUCKING_MULTIPLIER; sm *= PLAYER_DUCKING_MULTIPLIER; }
    float time = std::max(0.0f, 1.0f - s.ducktime / 1000.0f);
    if (!s.induck) return;
    if (s.ducktime / 1000.0f <= 1.0f - TIME_TO_DUCK || s.groundent == -1) {
        // 下蹲完成（空中立刻完成）：换成蹲的碰撞盒；地面上中心下移 18，脚保持在地上
        s.usehull = 1;
        s.view_ofs = VEC_DUCK_VIEW;
        s.ducking = 1;
        s.induck = 0;
        if (s.groundent != -1) {
            s.org[2] -= PLAYER_MINS[1][2] - PLAYER_MINS[0][2];
            fix_crouch_stuck(pm, 1);
            categorize_position(pm);
        }
    } else {
        float more = PLAYER_MINS[1][2] - PLAYER_MINS[0][2];  // 18
        float frac = spline_fraction(time, 1.0f / TIME_TO_DUCK);
        s.view_ofs = (VEC_DUCK_VIEW - more) * frac + VEC_VIEW * (1 - frac);
    }
}

// ---------------------------------------------------------------- 梯子（CS 1.6 PM_Ladder / PM_LadderMove）

// PM_Ladder：玩家原点在梯子模型（按当前碰撞盒扩大后的 hull）里面就算在梯子上；返回那个梯子（没有 nullptr）
static const Ladder* ladder_find(const PM& pm) {
    const Player& s = pm.s;
    const Map& m = pm.m;
    for (const Ladder& L : m.ladders) {
        bool in = true;
        for (int k = 0; k < 3 && in; ++k)
            if (s.org[k] + PLAYER_MAXS[s.usehull][k] <= L.mins[k] || s.org[k] + PLAYER_MINS[s.usehull][k] >= L.maxs[k]) in = false;
        if (!in) continue;
        int head = L.head[BSP_HULL[s.usehull]];
        if (head >= 0 && hull_point_contents(m, head, s.org) == CONTENTS_EMPTY) continue;
        return &L;
    }
    return nullptr;
}

// PM_LadderMove 开头：法线
static void ladder_normal(Player& s, const Ladder& L) {
    {
        // PM_TraceModel（点碰撞）从玩家原点射向梯子中心，取碰到的面的法线。梯子是方块：用射线和包围盒求交代替
        float c[3], d[3];
        for (int k = 0; k < 3; ++k) { c[k] = 0.5f * (L.mins[k] + L.maxs[k]); d[k] = c[k] - s.org[k]; }
        float tbest = -1; int ax = -1;
        for (int k = 0; k < 3; ++k) {
            if (s.org[k] >= L.mins[k] && s.org[k] <= L.maxs[k]) continue;   // 这个轴上已经在里面
            if (d[k] == 0) continue;
            float face = d[k] > 0 ? L.mins[k] : L.maxs[k];
            float t = (face - s.org[k]) / d[k];
            if (t > tbest) { tbest = t; ax = k; }
        }
        s.ladder_n[0] = s.ladder_n[1] = s.ladder_n[2] = 0;
        if (ax >= 0) s.ladder_n[ax] = d[ax] > 0 ? -1.0f : 1.0f;
    }
}

// PM_LadderMove：跳 = 沿法线弹开（之后按普通移动处理）；否则按前后左右键给固定速度，不受重力
static void ladder_move(PM& pm, const Ladder& L, float fm, float sm, bool jb) {   // L.pitch 见 sim_set_ladder_pitches
    Player& s = pm.s;
    ladder_normal(s, L);
    const float* n = s.ladder_n;
    if (n[0] == 0 && n[1] == 0 && n[2] == 0) return;   // 原点在梯子刷子里（射线没碰到面）：游戏里速度不变
    float floor_pt[3] = {s.org[0], s.org[1], s.org[2] + PLAYER_MINS[s.usehull][2] - 1};
    bool onfloor = hull_point_contents(pm.m, pm.m.ents[0].head[0], floor_pt) == CONTENTS_SOLID;   // PM_PointContents（世界 hull 0）
    if (jb) {
        for (int k = 0; k < 3; ++k) s.vel[k] = n[k] * 270.0f;
        s.onladder = 0;   // movetype 变回 WALK
        return;
    }
    float spd = std::min(MAX_CLIMB_SPEED, pm.p.maxspeed);
    if (s.ducking) spd *= PLAYER_DUCKING_MULTIPLIER;
    float forward = 0, right = 0;
    if (fm < 0) forward -= spd;
    if (fm > 0) forward += spd;
    if (sm < 0) right -= spd;
    if (sm > 0) right += spd;
    if (forward == 0 && right == 0) { s.vel[0] = s.vel[1] = s.vel[2] = 0; return; }
    float pit = s.pitch != 0.0f ? s.pitch : (L.pitch != 0.0f ? L.pitch : g_ladder_pitch);
    float cp = std::cos(pit), sp = std::sin(pit), cy = std::cos(s.yaw), sy = std::sin(s.yaw);
    float vpn[3] = {cp * cy, cp * sy, -sp}, vr[3] = {sy, -cy, 0};   // AngleVectors（roll 0）
    float velocity[3];
    for (int k = 0; k < 3; ++k) velocity[k] = vpn[k] * forward + vr[k] * right;
    float perp[3] = {-n[1], n[0], 0};   // (0,0,1) × n
    float pl = len3(perp);
    if (pl > 0) for (int k = 0; k < 3; ++k) perp[k] /= pl;
    float normal = dot3(velocity, n);
    float lateral[3];
    for (int k = 0; k < 3; ++k) lateral[k] = velocity[k] - n[k] * normal;
    float tmp[3] = {n[1]*perp[2] - n[2]*perp[1], n[2]*perp[0] - n[0]*perp[2], n[0]*perp[1] - n[1]*perp[0]};   // n × perp
    for (int k = 0; k < 3; ++k) s.vel[k] = lateral[k] - tmp[k] * normal;
    if (onfloor && normal > 0) for (int k = 0; k < 3; ++k) s.vel[k] += MAX_CLIMB_SPEED * n[k];
}

// 一帧 PM_PlayerMove（MOVETYPE_WALK，不在水里）。msec 允许每帧不同（录像里偶有 11ms 帧）
static void player_move(PM& pm, float fm, float sm, bool jump_btn, bool duck_btn) {
    Player& s = pm.s;
    float spd = std::sqrt(fm * fm + sm * sm);
    if (spd != 0 && spd > pm.p.maxspeed) { float r = pm.p.maxspeed / spd; fm *= r; sm *= r; }
    if (s.fuser2 > 0) { s.fuser2 -= pm.msec; if (s.fuser2 < 0) s.fuser2 = 0; }
    if (s.ducktime > 0) { s.ducktime -= pm.msec; if (s.ducktime < 0) s.ducktime = 0; }

    categorize_position(pm);
    const Ladder* lad = pm.m.ladders.empty() ? nullptr : ladder_find(pm);   // 游戏里 PM_Ladder 在 PM_Duck 之前
    bool ladder = lad != nullptr;
    duck(pm, duck_btn, fm, sm);
    s.onladder = 0;
    if (ladder) {
        s.onladder = 1;
        ladder_move(pm, *lad, fm, sm, jump_btn);
        if (s.onladder) {   // MOVETYPE_FLY：不受重力、没有摩擦，直接按速度移动
            if (!jump_btn) s.oldjump = 0;
            check_velocity(s);
            fly_move(pm);
            return;
        }
        s.oldjump = 1;      // 刚跳离梯子：这一帧按普通移动（不再触发起跳）
    }
    s.vel[2] -= pm.p.gravity * 0.5f * pm.dt;
    if (jump_btn && !ladder) jump(pm); else if (!jump_btn) s.oldjump = 0;
    if (s.groundent != -1) { s.vel[2] = 0; friction(pm); }
    check_velocity(s);
    if (s.groundent != -1) walk_move(pm, fm, sm); else air_move(pm, fm, sm);
    categorize_position(pm);
    check_velocity(s);
    s.vel[2] -= pm.p.gravity * 0.5f * pm.dt;
    if (s.groundent != -1) s.vel[2] = 0;
}

// ---------------------------------------------------------------- 门与传送

static void update_doors(Sim& sim, int i, float dt) {
    auto& doors = sim.doors[i];
    auto& act = sim.active_doors[i];
    const Map& m = *sim.map;
    for (size_t a = 0; a < act.size();) {
        int e = act[a];
        const EntModel& em = m.ents[e];
        DoorState& d = doors[m.door_slot[e]];
        float pos0 = d.pos;
        if (d.state == DOOR_WAIT) {
            d.timer -= dt;
            if (d.timer <= 0) d.state = DOOR_GOING;
        } else if (d.state == DOOR_GOING) {
            d.pos += em.speed * dt;
            if (d.pos >= em.movedist) { d.pos = em.movedist; d.state = DOOR_TOP; d.timer = em.wait; }
        } else if (d.state == DOOR_TOP) {
            if (em.wait >= 0) { d.timer -= dt; if (d.timer <= 0) d.state = DOOR_RETURN; }
        } else if (d.state == DOOR_RETURN) {
            d.pos -= em.speed * dt;
            if (d.pos <= 0) { d.pos = 0; d.state = DOOR_BOTTOM; }
        }
        if (sim.p.door_carry > 0 && d.pos != pos0 && (sim.p.door_carry < 1.5f || d.pos < pos0)) {  // door_carry 2 = 只往上托（方块升起推人；下沉时人自己按重力掉）
            Player& pl = sim.pl[i];
            if (pl.groundent == e) for (int k = 0; k < 3; ++k) pl.org[k] += em.movedir[k] * (d.pos - pos0);
        }
        if (d.state == DOOR_BOTTOM) { act[a] = act.back(); act.pop_back(); }
        else ++a;
    }
}

// 12-15 两种方块规则混练：door_nosink = 这么大比例的环境里 bhop 方块踩了也不沉（MpBhop 规则），其余环境按 door_delay/door_carry。
// 按环境序号的整数哈希分组（CPU/GPU 完全一样，不用浮点）
static inline bool env_nosink(const Params& p, int i) {
    if (p.door_nosink <= 0.0f) return false;
    unsigned int h = (unsigned int)i * 2654435761u;
    return (float)(h >> 8) * (1.0f / 16777216.0f) < p.door_nosink;
}

static void touch_entities(Sim& sim, int i, const PM& pm) {
    const Map& m = *sim.map;
    const bool nosink = env_nosink(sim.p, i);
    for (int t = 0; t < pm.ntouched; ++t) {
        int e = pm.touched[t];
        if (m.ents[e].kind != ENT_DOOR || nosink) continue;
        DoorState& d = sim.doors[i][m.door_slot[e]];
        if (d.state == DOOR_BOTTOM) {
            if (sim.p.door_delay > 0) { d.state = DOOR_WAIT; d.timer = sim.p.door_delay; }
            else d.state = DOOR_GOING;
            sim.active_doors[i].push_back(e);
        }
    }
}

static int check_teleport(Sim& sim, Player& s) {
    const Map& m = *sim.map;
    for (size_t t = 0; t < m.tele.size(); ++t) {
        const Teleport& tp = m.tele[t];
        bool in = true;
        for (int k = 0; k < 3 && in; ++k)
            if (s.org[k] + PLAYER_MAXS[s.usehull][k] <= tp.mins[k] || s.org[k] + PLAYER_MINS[s.usehull][k] >= tp.maxs[k]) in = false;
        if (!in) continue;
        // SV_TouchLinks：包围盒相交后，再用触发器自己的碰撞树判断玩家中心是否真的在刷子里
        if (tp.head[0] >= 0 && hull_point_contents(m, tp.head[BSP_HULL[s.usehull]], s.org) != CONTENTS_SOLID) continue;
        // CBaseTrigger::TeleportTouch：落到目的地（脚底贴地 +1），速度清零，视角朝向目的地方向
        s.org[0] = tp.dest[0]; s.org[1] = tp.dest[1]; s.org[2] = tp.dest[2] - PLAYER_MINS[s.usehull][2] + 1;
        s.vel[0] = s.vel[1] = s.vel[2] = 0;
        s.yaw = tp.dest_yaw;
        s.groundent = -1;
        return (int)t + 1;
    }
    return 0;
}

// 一帧完整的游戏逻辑：门运动 → 玩家移动 → 触碰实体 → 传送
static void game_frame(Sim& sim, int i, float fm, float sm, bool jb, bool db, float msec) {
    Player& s = sim.pl[i];
    float dt = msec * 0.001f;
    update_doors(sim, i, dt);
    PM pm{sim.p, *sim.map, s, sim.doors[i], dt, msec, {}, 0};
    player_move(pm, fm, sm, jb, db);
    s.ground_frames = s.groundent != -1 ? s.ground_frames + 1 : 0;
    touch_entities(sim, i, pm);
    s.teleported = check_teleport(sim, s);
}

// ---------------------------------------------------------------- 环境层（第 1 阶段：平地，沿 +x 跑）

static float angle16(float deg);
static float wrap_angle(float a) {
    while (a > PI_F) a -= 2 * PI_F;
    while (a < -PI_F) a += 2 * PI_F;
    return a;
}

static void reset_doors(Sim& sim, int i) {
    for (auto& d : sim.doors[i]) d = {0, DOOR_BOTTOM, 0};
    for (int e : sim.map->breaks) sim.doors[i][sim.map->door_slot[e]].timer = sim.map->ents[e].movedist;
    sim.active_doors[i].clear();
}

static int shot_ray(Sim& sim, int i, const float* eye, const float* end, float* frac = nullptr);
// 开一枪：从眼睛沿视角水平方向打点射线（hull 0），最先碰到的实体是没碎的可打碎物体就扣血
// 现在开枪会打中哪个没碎的可打碎物体（距离 <= maxdist），没有返回 -1
static int aim_break(Sim& sim, int i, float maxdist) {
    Player& s = sim.pl[i];
    const Map& m = *sim.map;
    if (m.breaks.empty()) return -1;
    // 视角不在 PPO 动作里精确控制（连跳时转角左右摆，俯仰只由俯视头模仿录像），所以开枪自动瞄：
    // 对 maxdist 以内每块没碎的可打碎物体，朝它离眼睛最近的点（往里收 2 单位）和中心各打一条射线；
    // 方向在视角左右 ±shot_cone 度、俯仰 ±85° 以内，且最先碰到的就是它，就算打中。
    // 真实游戏里由 exe 用鼠标转过去对准再开枪
    const float eye[3] = {s.org[0], s.org[1], s.org[2] + s.view_ofs};
    const float cone = sim.p.shot_cone * PI_F / 180.0f, pmax = 85.0f * PI_F / 180.0f;
    for (int e : m.breaks) {
        if (sim.doors[i][m.door_slot[e]].timer <= 0) continue;
        const EntModel& em = m.ents[e];
        float pts[2][3];
        float d2 = 0;
        for (int k = 0; k < 3; ++k) {
            float lo = em.mins[k] + 2.0f, hi = em.maxs[k] - 2.0f;
            if (lo > hi) lo = hi = 0.5f * (em.mins[k] + em.maxs[k]);
            float c = std::max(em.mins[k], std::min(em.maxs[k], eye[k]));
            d2 += (eye[k] - c) * (eye[k] - c);
            pts[0][k] = std::max(lo, std::min(hi, eye[k]));
            pts[1][k] = 0.5f * (em.mins[k] + em.maxs[k]);
        }
        if (d2 > maxdist * maxdist) continue;
        for (int qq = 0; qq < 2; ++qq) {
            int q = sim.p.real_shot > 0 ? 1 - qq : qq;  // 真实开枪先瞄中心（离边最远，子弹散布也打得中）
            float dx = pts[q][0] - eye[0], dy = pts[q][1] - eye[1], dz = pts[q][2] - eye[2];
            float h = std::sqrt(dx * dx + dy * dy), L = std::sqrt(h * h + dz * dz);
            if (L < 1.0f) continue;
            if (std::fabs(std::atan2(dz, h)) > pmax) continue;
            if (h > 1.0f && std::fabs(wrap_angle(std::atan2(dy, dx) - s.yaw)) > cone) continue;
            float far = std::min(maxdist, L + 64.0f) / L;
            float end[3] = {eye[0] + dx * far, eye[1] + dy * far, eye[2] + dz * far};
            if (shot_ray(sim, i, eye, end) == e) { for (int k = 0; k < 3; ++k) s.aim_pt[k] = pts[q][k]; return e; }
        }
    }
    return -1;
}

static void fire_shot(Sim& sim, int i) {
    int hit = aim_break(sim, i, sim.p.shot_range);  // 射程内都能打
    sim.pl[i].shot_hit = hit;
    if (hit >= 0) sim.doors[i][sim.map->door_slot[hit]].timer -= sim.p.shot_damage;
}

static int shot_ray(Sim& sim, int i, const float* eye, const float* end, float* frac) {
    const Map& m = *sim.map;
    float best = 1.0f; int hit = -1;
    for (int e = 0; e < (int)m.ents.size(); ++e) {
        const EntModel& em = m.ents[e];
        if (em.head[0] < 0) continue;
        if (em.kind == ENT_BREAK && sim.doors[i][m.door_slot[e]].timer <= 0) continue;
        float off[3] = {0, 0, 0};
        if (em.kind == ENT_DOOR) { float pos = sim.doors[i][m.door_slot[e]].pos; for (int k = 0; k < 3; ++k) off[k] = em.movedir[k] * pos; }
        if (e > 0) {  // 射线包围盒粗筛
            bool ok = true;
            for (int k = 0; k < 3 && ok; ++k)
                if (std::max(eye[k], end[k]) < em.mins[k] + off[k] || std::min(eye[k], end[k]) > em.maxs[k] + off[k]) ok = false;
            if (!ok) continue;
        }
        float a[3], b[3];
        for (int k = 0; k < 3; ++k) { a[k] = eye[k] - off[k]; b[k] = end[k] - off[k]; }
        Trace tr{}; tr.fraction = 1; tr.allsolid = true;
        recursive_hull_check(m, em.head[0], em.head[0], 0, 1, a, b, tr);
        if (tr.startsolid) continue;   // 眼睛在实体里面（比如眼睛贴着玻璃）：不算
        if (tr.fraction < best) { best = tr.fraction; hit = e; }
    }
    if (frac) *frac = best;
    return hit;
}

// 开枪键：按下沿（松开后再按）且冷却结束才开枪
static void handle_attack(Sim& sim, int i, bool att, float dt) {
    Player& s = sim.pl[i];
    s.shots = 0;
    if (s.shot_cd > 0) s.shot_cd -= dt;
    s.shot_hit = -1;
    if (att && s.shot_cd <= 0) {   // 12-16：按住开枪 = 冷却到了就再开一枪（同云端、插件）
        fire_shot(sim, i);
        if (sim.p.real_shot > 0 && s.shot_hit < 0) { s.att_prev = att ? 1 : 0; return; }  // 真实模式：瞄不到就不开枪
        if (sim.p.real_shot > 0 && sim.p.mouse_sens > 0) {
            // exe 这一帧把鼠标多转 ad 格对准瞄准点开枪，下一帧转回来。服务器用的 yaw（s.yaw）不变：这一帧松开了移动键，yaw 不影响移动
            const float q = sim.p.mouse_sens * sim.p.mouse_myaw;
            float tgt = std::atan2(s.aim_pt[1] - s.org[1], s.aim_pt[0] - s.org[0]) * 180.0f / PI_F;
            float d = tgt - angle16(s.cyaw);
            while (d > 180.0f) d -= 360.0f;
            while (d < -180.0f) d += 360.0f;
            int ad = -(int)std::lround(d / q);
            s.mcount += ad;
            s.cyaw = s.cyaw_prev - sim.p.mouse_myaw * ((float)s.mcount * sim.p.mouse_sens);
            s.pending = -ad;
        }
        s.shot_cd = sim.p.shot_cooldown; s.shots = 1;
    }
    s.att_prev = att ? 1 : 0;
}

static void reset_player(Sim& sim, int i) {
    Player& s = sim.pl[i];
    std::mt19937& rng = sim.rng[i];
    std::memset(&s, 0, sizeof(s));
    for (int k = 0; k < 3; ++k) s.org[k] = sim.start[k];
    s.yaw = sim.start_yaw;
    s.groundent = 0;
    s.view_ofs = 17.0f;
    reset_doors(sim, i);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    if (sim.p.rand_start_yaw_deg > 0)
        s.yaw = wrap_angle(s.yaw + (u(rng) * 2 - 1) * sim.p.rand_start_yaw_deg * PI_F / 180.0f);
    float roll = u(rng);
    if (roll >= sim.p.rand_start_frac && roll < sim.p.rand_start_frac + sim.p.jump_lock_frac) {
        s.practice = 1;
        s.jump_lock = 1 + (int)(u(rng) * MAX_JUMP_LOCK);
    }
    if (roll < sim.p.rand_start_frac) {
        s.practice = 1;
        float cap = BUNNYJUMP_MAX_SPEED_FACTOR * sim.p.maxspeed;
        float sp = 50.0f + u(rng) * (cap + 20.0f - 50.0f);
        float head = (u(rng) * 2 - 1) * 40.0f * PI_F / 180.0f;
        s.vel[0] = sp * std::cos(head);
        s.vel[1] = sp * std::sin(head);
        s.yaw = wrap_angle(head + (u(rng) * 2 - 1) * 100.0f * PI_F / 180.0f);
        s.fuser2 = u(rng) * JUMP_FUSER2;
        if (u(rng) < 0.5f) {
            s.groundent = -1;
            s.oldjump = 1;
            s.org[2] += u(rng) * 40.0f;
            s.vel[2] = (u(rng) * 2 - 1) * 200.0f;
        }
    }
}

static void write_obs(const Sim& sim, const Player& s, float* o) {
    float sp = std::sqrt(s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1]);
    float va = std::atan2(s.vel[1], s.vel[0]);
    bool moving = sp > 1.0f;
    o[0] = sp / 300.0f;
    o[1] = s.vel[2] / 300.0f;
    o[2] = moving ? std::cos(va - s.yaw) : 0.0f;
    o[3] = moving ? std::sin(va - s.yaw) : 0.0f;
    o[4] = moving ? std::cos(va) : 0.0f;
    o[5] = moving ? std::sin(va) : 0.0f;
    o[6] = std::cos(s.yaw);
    o[7] = std::sin(s.yaw);
    o[8] = s.groundent != -1 ? 1.0f : 0.0f;
    o[9] = (float)s.oldjump;
    o[10] = s.fuser2 / JUMP_FUSER2;
    o[11] = (s.org[2] - sim.start[2]) / 45.0f;
    o[12] = 1.0f - (float)s.frame / sim.p.episode_frames;
    float cap = BUNNYJUMP_MAX_SPEED_FACTOR * sim.p.maxspeed;
    float m = (cap - len3(s.vel)) / 10.0f;
    o[13] = m > 3 ? 3 : (m < -3 ? -3 : m);
    o[14] = moving ? wrap_angle(va - s.yaw) / PI_F : 0.0f;
    o[15] = (float)s.jump_lock / MAX_JUMP_LOCK;
}

static inline float key(float a) { return a > 0.33f ? 1.0f : (a < -0.33f ? -1.0f : 0.0f); }

static void alloc_players(Sim& sim) {
    int n = (int)sim.pl.size();
    sim.doors.assign(n, std::vector<DoorState>(sim.map->n_doors + sim.map->breaks.size(), DoorState{0, DOOR_BOTTOM, 0}));
    sim.active_doors.assign(n, {});
    sim.forced_start.assign(n, -1);
}

EXPORT int sim_obs_dim() { return OBS_DIM; }
EXPORT int sim_state_dim() { return STATE_DIM; }
EXPORT int sim_n_params() { return N_PARAMS; }

EXPORT void* sim_create(int n, const float* params, unsigned seed) {
    Sim* sim = new Sim();
    if (params) std::memcpy((void*)&sim->p, params, sizeof(float) * N_PARAMS);
    sim->map = make_flat_map();
    sim->pl.resize(n);
    sim->rng.resize(n);
    for (int i = 0; i < n; ++i) sim->rng[i].seed(seed * 1000003u + (unsigned)i);
    alloc_players(*sim);
    for (int i = 0; i < n; ++i) reset_player(*sim, i);
    return sim;
}

EXPORT void sim_destroy(void* h) { delete (Sim*)h; }

// 加载地图。planes: n*5（nx ny nz dist type）；clip: n*3（plane child0 child1）；
// ents: n*22（kind head0..3 mins3 maxs3 movedir3 movedist speed wait + 3 保留）；
// tele: n*14（mins3 maxs3 dest3 yaw head0..3，head0 < 0 表示只用包围盒判断）
EXPORT void sim_load_map(void* h, const float* planes, int nplanes, const int* clip, int nclip,
                         const float* ents, int nents, const float* tele, int ntele,
                         const float* start, float start_yaw) {
    Sim& sim = *(Sim*)h;
    auto m = std::make_shared<Map>();
    m->flat = false;
    m->planes.resize(nplanes);
    for (int i = 0; i < nplanes; ++i) {
        const float* q = planes + i * 5;
        m->planes[i] = {{q[0], q[1], q[2]}, q[3], (int)q[4]};
    }
    m->clip.resize(nclip);
    for (int i = 0; i < nclip; ++i) m->clip[i] = {clip[i * 3], {clip[i * 3 + 1], clip[i * 3 + 2]}};
    for (int i = 0; i < nents; ++i) {
        const float* q = ents + i * 22;
        EntModel em{};
        em.kind = (int)q[0];
        for (int k = 0; k < 4; ++k) em.head[k] = (int)q[1 + k];
        for (int k = 0; k < 3; ++k) { em.mins[k] = q[5 + k]; em.maxs[k] = q[8 + k]; em.movedir[k] = q[11 + k]; }
        em.movedist = q[14]; em.speed = q[15]; em.wait = q[16];
        m->door_slot.push_back(em.kind == ENT_DOOR ? m->n_doors++ : -1);
        if (em.kind == ENT_BREAK) m->breaks.push_back(i);
        m->ents.push_back(em);
    }
    for (size_t j = 0; j < m->breaks.size(); ++j) m->door_slot[m->breaks[j]] = m->n_doors + (int)j;
    for (int i = 0; i < ntele; ++i) {
        const float* q = tele + i * 14;
        Teleport t{};
        for (int k = 0; k < 3; ++k) { t.mins[k] = q[k]; t.maxs[k] = q[3 + k]; t.dest[k] = q[6 + k]; }
        t.dest_yaw = q[9];
        for (int k = 0; k < 4; ++k) t.head[k] = (int)q[10 + k];
        m->tele.push_back(t);
    }
    sim.map = m;
    for (int k = 0; k < 3; ++k) sim.start[k] = start[k];
    sim.start_yaw = start_yaw;
    alloc_players(sim);
    for (int i = 0; i < (int)sim.pl.size(); ++i) reset_player(sim, i);
}

EXPORT void sim_reset_all(void* h, float* obs) {
    Sim& sim = *(Sim*)h;
    for (int i = 0; i < (int)sim.pl.size(); ++i) {
        reset_player(sim, i);
        if (obs) write_obs(sim, sim.pl[i], obs + i * OBS_DIM);
    }
}

// 把一个环境的动作 [转角, 前后键, 左右键, 跳, 蹲]（范围 [-1,1]）应用到玩家，返回按键
// usercmd 里的角度按 16 位编码（MSG_WriteBitAngle：d = (int)(angle * 65536) / 360，再 & 0xFFFF）
static float angle16(float deg) {
    if (deg >= 360.0f) deg -= 360.0f * (int)(deg / 360.0f);
    int d = ((int)(deg * 65536.0f)) / 360;
    d &= 0xFFFF;
    return d * (360.0f / 65536.0f);
}
static void apply_action(const Params& p, Player& s, const float* a, float& fm, float& sm, bool& jb, bool& db) {
    const float max_yaw = p.max_yaw_deg * PI_F / 180.0f;
    float turn = a[0] < -1 ? -1 : (a[0] > 1 ? 1 : a[0]);
    if (p.yaw_jerk > 0 || (p.yaw_lp > 0 && p.yaw_lp < 1)) {
        float deg = turn * p.max_yaw_deg;
        if (p.yaw_lp > 0 && p.yaw_lp < 1) deg = s.prev_turn + p.yaw_lp * (deg - s.prev_turn);  // 手的惯性
        if (p.yaw_jerk > 0)  // 手的物理限制：这一帧的转角只能在上一帧附近 ±yaw_jerk 度内变化
            deg = std::max(s.prev_turn - p.yaw_jerk, std::min(s.prev_turn + p.yaw_jerk, deg));
        s.prev_turn = deg;
        turn = deg / p.max_yaw_deg;
    }
    if (p.mouse_sens > 0) {
        if (!s.cyaw_set) { s.cyaw = s.yaw * 180.0f / PI_F; s.cyaw_set = 1; }
        const float q = p.mouse_sens * p.mouse_myaw;
        float want = turn * p.max_yaw_deg + s.yaw_resid;
        int counts = (int)std::lround(want / q);
        s.yaw_resid = want - counts * q;
        s.mcount = -counts + s.pending;             // 鼠标往右 = yaw 减小；上一帧开枪瞄准的转回来
        s.pending = 0;
        float mx = (float)s.mcount * p.mouse_sens;  // 游戏：viewangles[YAW] -= m_yaw * (mouse_x * sensitivity)
        s.cyaw_prev = s.cyaw;
        s.cyaw -= p.mouse_myaw * mx;
        s.yaw = wrap_angle(angle16(s.cyaw) * PI_F / 180.0f);
    } else if (p.yaw_quant_deg > 0) {
        float want = turn * p.max_yaw_deg + s.yaw_resid;
        float applied = std::round(want / p.yaw_quant_deg) * p.yaw_quant_deg;
        s.yaw_resid = want - applied;
        s.yaw = wrap_angle(s.yaw + applied * PI_F / 180.0f);
    } else {
        s.yaw = wrap_angle(s.yaw + turn * max_yaw);
    }
    float kf = key(a[1]), ks = key(a[2]);
    jb = a[3] > 0.0f;
    db = a[4] > 0.0f;
    if (s.jump_lock > 0) { jb = false; s.jump_lock--; }
    bool att = a[5] > 0.0f;
    const int prev_keys = s.keys;
    s.keys = (kf > 0 ? 1 : 0) | (kf < 0 ? 2 : 0) | (ks < 0 ? 4 : 0) | (ks > 0 ? 8 : 0) | (jb ? 16 : 0) | (db ? 32 : 0) | (att ? 64 : 0);
    s.keys |= prev_keys & 0xF00;   // 12-14 客户端按键预按模式：实际按着的物理键（见下）
    fm = kf * p.key_speed;
    sm = ks * p.key_speed;
    // 12-14 key_speed < 0：模拟游戏客户端（KeyState）——方向键刚按下那一帧只给一半，按住才给全量（|key_speed|），之后照常压到 maxspeed。
    // 只用来评估"不用插件、真按键"时模型受多大影响；训练从来不用负值
    if (p.key_speed < 0 && -p.key_speed > 400.5f) {
        // 预按模式（-401）：空闲时前后（左右）两个键一起按住互相抵消，要往一边走就松开另一边，第一帧就是全量。
        // 物理键状态存在 keys 的 0x100 前 0x200 后 0x400 右 0x800 左。每轴在 4 种（正键按/松 × 负键按/松）里挑最接近想要值的，
        // 一样接近时挑"两个都按着"的（下一帧还能直接起步）
        auto axis = [&](float d, int pb, int nb) {
            bool pd = (prev_keys & pb) != 0, nd = (prev_keys & nb) != 0;
            float bestv = 0, beste = 1e9f; int bestm = 0;
            for (int m = 0; m < 4; ++m) {
                bool P = m & 1, N = m & 2;
                float v = (P ? (pd ? 1.0f : 0.5f) : 0.0f) - (N ? (nd ? 1.0f : 0.5f) : 0.0f);
                float e = std::fabs(v - d) * 10.0f - ((P && N) ? 0.01f : 0.0f);
                if (e < beste) { beste = e; bestv = v; bestm = m; }
            }
            s.keys = (s.keys & ~(pb | nb)) | ((bestm & 1) ? pb : 0) | ((bestm & 2) ? nb : 0);
            return bestv;
        };
        fm = axis(kf, 0x100, 0x200) * 400.0f;
        sm = axis(ks, 0x400, 0x800) * 400.0f;
    } else if (p.key_speed < 0) {
        const float ks0 = -p.key_speed;
        auto held = [&](int bit) { return (prev_keys & bit) != 0; };
        fm = (kf > 0 ? (held(1) ? 1.0f : 0.5f) : 0.0f) - (kf < 0 ? (held(2) ? 1.0f : 0.5f) : 0.0f);
        sm = (ks > 0 ? (held(8) ? 1.0f : 0.5f) : 0.0f) - (ks < 0 ? (held(4) ? 1.0f : 0.5f) : 0.0f);
        fm *= ks0; sm *= ks0;
    }
}

// act: n*ACT_DIM
EXPORT void sim_step(void* h, const float* act, float* obs, float* rew, uint8_t* done,
                     float* term_obs, float* ep_x) {
    Sim& sim = *(Sim*)h;
    const Params& p = sim.p;
    const int n = (int)sim.pl.size();
    #pragma omp parallel for schedule(static) if (n >= 64)
    for (int i = 0; i < n; ++i) {
        Player& s = sim.pl[i];
        float fm, sm; bool jb, db;
        apply_action(p, s, act + i * ACT_DIM, fm, sm, jb, db);
        float x0 = s.org[0];
        game_frame(sim, i, fm, sm, jb, db, 1000.0f / p.fps);
        s.frame++;

        rew[i] = (s.org[0] - x0) * 0.01f;
        bool d = s.frame >= (int)p.episode_frames;
        done[i] = d ? 1 : 0;
        if (d) {
            if (term_obs) write_obs(sim, s, term_obs + i * OBS_DIM);
            if (ep_x) ep_x[i] = s.practice ? NAN : s.org[0];
            if (p.auto_reset > 0.5f) reset_player(sim, i);
        } else if (ep_x) {
            ep_x[i] = NAN;
        }
        write_obs(sim, s, obs + i * OBS_DIM);
    }
}

// 用原始指令推进一帧（用于录像回放验证）：cmd = [yaw(度), fmove, smove, buttons, msec]
EXPORT void sim_cmd(void* h, int i, const float* cmd) {
    Sim& sim = *(Sim*)h;
    Player& s = sim.pl[i];
    s.yaw = cmd[0] * PI_F / 180.0f;
    int buttons = (int)cmd[3];
    handle_attack(sim, i, (buttons & 1) != 0, cmd[4] * 0.001f);
    game_frame(sim, i, cmd[1], cmd[2], (buttons & 2) != 0, (buttons & 4) != 0, cmd[4]);
    s.frame++;
}

// ================================================================ 地图环境（沿参考路线跑）
//
// 奖励：沿路线前进的距离 / 100；掉进传送区 -1 并结束；跑到终点 +5 并结束；
//       150 帧没刷新最远进度（卡住）或超时也结束。
// 开局：随机选录像中的一帧（位置、速度、视角都用高手当时的值），门全部复位。

enum { MAP_OBS_DIM = 51, EP_INFO = 3, START_DIM = 44 };  // 开局行：12 + 8 扇门 ×（槽号 位移 状态 计时）
enum { END_TIMEOUT = 1, END_FELL = 2, END_STALL = 3, END_FINISH = 4, END_GOAL = 5 };
static const int STALL_FRAMES = 150;
static const float LOOK[4] = {32, 96, 192, 320};
static const float PROBE_D[5] = {24, 48, 80, 128, 192};
static const float PROBE_L[3] = {-40, 0, 40};

// 在 route_idx 附近找最近的路线段，返回进度 s，并更新 route_idx
static float route_project(const Sim& sim, Player& s, int back, int fwd) {
    const auto& R = sim.route;
    int n = (int)R.size();
    int lo = std::max(0, s.route_idx - back), hi = std::min(n - 2, s.route_idx + fwd);
    float best_d = 1e30f, best_s = R[s.route_idx].s;
    int best_j = s.route_idx;
    for (int j = lo; j <= hi; ++j) {
        const float* a = R[j].p;
        const float* b = R[j + 1].p;
        float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        float ap[3] = {s.org[0] - a[0], s.org[1] - a[1], s.org[2] - a[2]};
        float l2 = dot3(ab, ab);
        float t = l2 > 0 ? dot3(ap, ab) / l2 : 0;
        t = t < 0 ? 0 : (t > 1 ? 1 : t);
        float q[3] = {a[0] + ab[0] * t - s.org[0], a[1] + ab[1] * t - s.org[1], a[2] + ab[2] * t - s.org[2]};
        float d = dot3(q, q);
        if (d < best_d) { best_d = d; best_j = j; best_s = R[j].s + t * (R[j + 1].s - R[j].s); }
    }
    s.route_idx = best_j;
    return best_s;
}

static void route_point_at(const Sim& sim, int from_idx, float target_s, float* out) {
    const auto& R = sim.route;
    int j = from_idx, n = (int)R.size();
    while (j < n - 2 && R[j + 1].s < target_s) ++j;
    float seg = R[j + 1].s - R[j].s;
    float t = seg > 0 ? (target_s - R[j].s) / seg : 0;
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    for (int k = 0; k < 3; ++k) out[k] = R[j].p[k] + t * (R[j + 1].p[k] - R[j].p[k]);
}

static void map_reset_player(Sim& sim, int i) {
    Player& s = sim.pl[i];
    std::mt19937& rng = sim.rng[i];
    std::memset(&s, 0, sizeof(s));
    reset_doors(sim, i);
    int k = sim.forced_start[i];
    if (k < 0 || k >= (int)sim.starts.size())
        k = std::uniform_int_distribution<int>(0, (int)sim.starts.size() - 1)(rng);
    const auto& st = sim.starts[k];
    if (k < (int)sim.rstart.size()) s.demo_k = sim.rstart[k];
    for (int c = 0; c < 3; ++c) { s.org[c] = st[c]; s.vel[c] = st[3 + c]; }
    s.yaw = st[6];
    s.groundent = st[7] > 0.5f ? 0 : -1;
    s.fuser2 = st[8];
    s.oldjump = (int)st[9];
    s.route_idx = (int)st[10];
    s.view_ofs = 17.0f;
    if (st[11] > 0.5f) {  // 完全蹲下的开局
        s.usehull = 1; s.ducking = 1; s.oldduck = 1; s.view_ofs = 12.0f;
    }
    // 开局带门状态（踩过、正在沉/等/回的方块）：不然从方块环中间开局时门全是升起的，和真跑过来不一样
    for (int j = 0; j < 8; ++j) {
        int slot = (int)st[12 + 4 * j];
        if (slot < 0 || slot >= sim.map->n_doors) continue;
        DoorState& d = sim.doors[i][slot];
        d.pos = st[13 + 4 * j]; d.state = (int)st[14 + 4 * j]; d.timer = st[15 + 4 * j];
        if (d.state != DOOR_BOTTOM)
            for (int e = 0; e < (int)sim.map->ents.size(); ++e)
                if (sim.map->ents[e].kind == ENT_DOOR && sim.map->door_slot[e] == slot) { sim.active_doors[i].push_back(e); break; }
    }
    s.prog = route_project(sim, s, 4, 4);
    s.start_prog = s.best_prog = s.prog;
}

static void map_obs(Sim& sim, int i, float* o) {
    Player& s = sim.pl[i];
    float sp = std::sqrt(s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1]);
    float va = std::atan2(s.vel[1], s.vel[0]);
    bool moving = sp > 1.0f;
    float cy = std::cos(s.yaw), sy = std::sin(s.yaw);
    o[0] = sp / 300.0f;
    o[1] = s.vel[2] / 300.0f;
    o[2] = moving ? std::cos(va - s.yaw) : 0.0f;
    o[3] = moving ? std::sin(va - s.yaw) : 0.0f;
    o[4] = s.groundent != -1 ? 1.0f : 0.0f;
    o[5] = (float)s.oldjump;
    o[6] = s.fuser2 / JUMP_FUSER2;
    float cap = BUNNYJUMP_MAX_SPEED_FACTOR * sim.p.maxspeed;
    float m = (cap - len3(s.vel)) / 10.0f;
    o[7] = m > 3 ? 3 : (m < -3 ? -3 : m);
    o[8] = moving ? wrap_angle(va - s.yaw) / PI_F : 0.0f;
    // 原来是"本局剩余时间"（1 - 帧数/上限）。开局在路线上随机取，这个值和地图位置无关，AI 却会依赖它：
    // 评估时（上限 12000 帧）它和训练时（上限 1000 帧）的分布完全不同，同一处的动作就变了
    // （实测把它固定成 1.0 / 0.0 / 0.5，从起点完赛率 6% / 11% / 46%）。固定为训练中的平均值 0.5，维度保留以兼容旧模型
    // 地面上正在下蹲（点蹲按下后、还没松开）= 1.0，其余 0.5（旧模型里这一维恒为 0.5）：让 AI 知道"已经按下了，该松开弹起"
    // 地面上正在下蹲（点蹲按下后、还没松开）= 1.0，其余 0.5（旧模型里这一维恒为 0.5）：让 AI 知道"已经按下了，该松开弹起"
    o[9] = (s.induck && s.groundent != -1) ? 1.0f : 0.5f;
    // 前方路线点（视角坐标系：x 向前，y 向左）
    for (int q = 0; q < 4; ++q) {
        float pt[3];
        route_point_at(sim, s.route_idx, s.prog + LOOK[q], pt);
        float dx = pt[0] - s.org[0], dy = pt[1] - s.org[1], dz = pt[2] - s.org[2];
        o[10 + q * 3] = (dx * cy + dy * sy) / 320.0f;
        o[11 + q * 3] = (-dx * sy + dy * cy) / 320.0f;
        o[12 + q * 3] = dz / 100.0f;
    }
    PM pm{sim.p, *sim.map, s, sim.doors[i], 0, 0, {}, 0};
    // 8 条水平射线（碰撞盒扫掠，最远 256）：看墙
    for (int r = 0; r < 8; ++r) {
        float a = s.yaw + r * PI_F / 4;
        float end[3] = {s.org[0] + std::cos(a) * 256, s.org[1] + std::sin(a) * 256, s.org[2]};
        o[22 + r] = player_trace(pm, s.org, end).fraction;
    }
    // 15 个地面探测：前方不同距离、左中右，往下最多 128，看坑和方块（0 = 同一高度有地，1 = 下面全空）
    int q = 30;
    for (int d = 0; d < 5; ++d) {
        for (int l = 0; l < 3; ++l) {
            float px = s.org[0] + cy * PROBE_D[d] + sy * PROBE_L[l];
            float py = s.org[1] + sy * PROBE_D[d] - cy * PROBE_L[l];
            float a[3] = {px, py, s.org[2]}, b[3] = {px, py, s.org[2] - 128};
            o[q++] = player_trace(pm, a, b).fraction;
        }
    }
    // 蹲的状态
    o[45] = (float)s.ducking;
    o[46] = (float)s.induck;
    o[47] = (float)s.oldduck;
    // 连续在地上站了多久（秒，最多 3）：kzbr_underground 60% 的柱子上要等刚踩沉的方块升回来，方块在 AI 视线外，只能掐时间
    o[48] = std::min(s.ground_frames, 300) / 100.0f;
    // 最近的一块会动的方块（门，水平距离 160 以内、顶面和脚差不多高）现在沉下去多少（0 = 在原位，1 = 沉到底）
    // 和它离得多近（1 = 就在脚下，0 = 160 外/没有）。探测射线常常扫不到窄方块（underground 60% 的 40 号门只有 32 宽），
    // 等方块升回来再跳只能靠这个。纯键鼠 exe 也能算：exe 自己知道什么时候踩过哪块、门的速度和等待时间来自地图。
    {
        const Map& m = *sim.map;
        float best = 1e9f, frac = 0.0f, pdist = 160.0f;
        static const std::vector<int> none;
        const std::vector<int>& cand = (s.route_idx >= 0 && s.route_idx < (int)sim.door_cand.size()) ? sim.door_cand[s.route_idx] : none;
        if (!cand.empty())
        for (float ahead = 32; ahead <= 320; ahead += 32) {
            float pt[3];
            route_point_at(sim, s.route_idx, s.prog + ahead, pt);
            for (int e : cand) {
                const EntModel& em = m.ents[e];
                float top = em.maxs[2];
                if (top < s.org[2] - 140 || top > s.org[2] + 60) continue;
                float dx = std::max({em.mins[0] - pt[0], 0.0f, pt[0] - em.maxs[0]});
                float dy = std::max({em.mins[1] - pt[1], 0.0f, pt[1] - em.maxs[1]});
                float d = std::sqrt(dx * dx + dy * dy);
                if (d < 32 && d + ahead * 0.01f < best) {
                    best = d + ahead * 0.01f;
                    frac = sim.doors[i][m.door_slot[e]].pos / em.movedist;
                    float px = std::max({em.mins[0] - s.org[0], 0.0f, s.org[0] - em.maxs[0]});
                    float py = std::max({em.mins[1] - s.org[1], 0.0f, s.org[1] - em.maxs[1]});
                    pdist = std::min(160.0f, std::sqrt(px * px + py * py));
                }
            }
        }
        o[49] = frac;
        o[50] = 1.0f - pdist / 160.0f;
    }
}

EXPORT int sim_map_obs_dim() { return MAP_OBS_DIM; }

// route: n*4（x y z s），starts: m*12（x y z vx vy vz yaw onground fuser2 oldjump route_idx ducked）
EXPORT void sim_set_route(void* h, const float* route, int nroute, const float* starts, int nstarts) {
    Sim& sim = *(Sim*)h;
    sim.route.resize(nroute);
    for (int i = 0; i < nroute; ++i) sim.route[i] = {{route[i * 4], route[i * 4 + 1], route[i * 4 + 2]}, route[i * 4 + 3]};
    sim.starts.assign(nstarts, std::vector<float>(START_DIM));
    for (int i = 0; i < nstarts; ++i)
        for (int c = 0; c < START_DIM; ++c) sim.starts[i][c] = starts[i * START_DIM + c];
    sim.forced_start.assign(sim.pl.size(), -1);
    // 每个路线点的候选门：路线从这一点往前 400 单位（s.prog 可能比这一点超前一段）内任一路线点水平 64 以内的门（不看高度）
    const Map& m = *sim.map;
    sim.door_cand.assign(nroute, {});
    std::vector<int> doors;
    for (size_t e = 1; e < m.ents.size(); ++e)
        if (m.ents[e].kind == ENT_DOOR && m.ents[e].movedist > 0) doors.push_back((int)e);
    for (int j = 0; j < nroute; ++j) {
        for (int e : doors) {
            const EntModel& em = m.ents[e];
            for (int q = j; q < nroute && sim.route[q].s <= sim.route[j].s + 400 + 64; ++q) {
                const float* pt = sim.route[q].p;
                float dx = std::max({em.mins[0] - pt[0], 0.0f, pt[0] - em.maxs[0]});
                float dy = std::max({em.mins[1] - pt[1], 0.0f, pt[1] - em.maxs[1]});
                if (dx * dx + dy * dy < 64 * 64) { sim.door_cand[j].push_back(e); break; }
            }
        }
    }
}

// 指定第 i 个环境下次重置用哪个开局（-1 = 随机），并立刻重置
EXPORT void sim_map_reset_one(void* h, int i, int start_index, float* obs) {
    Sim& sim = *(Sim*)h;
    sim.forced_start[i] = start_index;
    map_reset_player(sim, i);
    if (obs) map_obs(sim, i, obs);
}

EXPORT void sim_map_reset_all(void* h, float* obs) {
    Sim& sim = *(Sim*)h;
    for (int i = 0; i < (int)sim.pl.size(); ++i) {
        map_reset_player(sim, i);
        if (obs) map_obs(sim, i, obs + i * MAP_OBS_DIM);
    }
}

// 和 sim_step 相同的动作格式。ep_info: n*3 = [开局进度, 结束进度, 结束原因]，未结束为 NaN
EXPORT void sim_map_step(void* h, const float* act, float* obs, float* rew, uint8_t* done,
                         float* term_obs, float* ep_info) {
    Sim& sim = *(Sim*)h;
    const Params& p = sim.p;
    const float route_end = sim.route.back().s;
    const int n = (int)sim.pl.size();
    #pragma omp parallel for schedule(dynamic, 16) if (n >= 64)
    for (int i = 0; i < n; ++i) {
        Player& s = sim.pl[i];
        float fm, sm; bool jb, db;
        const float* ai = act + i * ACT_DIM;
        float rbuf[ACT_DIM];
        if (!sim.rframes.empty()) {
            int nf = (int)sim.rframes.size() / 5;
            int kr = sim.rroute[std::max(0, std::min((int)sim.rroute.size() - 1, s.route_idx))];
            if (s.demo_k <= 0 || std::abs(kr - s.demo_k) > 40) s.demo_k = kr;  // 偏太多：按路线进度重新对齐
            int k = std::min(nf - 1, s.demo_k + 1);
            const float* F = &sim.rframes[k * 5];
            float want = F[0] - s.yaw * 180.0f / PI_F;
            while (want > 180.0f) want -= 360.0f;
            while (want < -180.0f) want += 360.0f;
            float cmd = (p.yaw_lp > 0 && p.yaw_lp < 1) ? s.prev_turn + (want - s.prev_turn) / p.yaw_lp : want;
            float base[6] = {std::max(-1.0f, std::min(1.0f, cmd / p.max_yaw_deg)), F[1] * 0.66f, F[2] * 0.66f, F[3], F[4], 0.0f};
            for (int c = 0; c < ACT_DIM; ++c) rbuf[c] = ai[c] + (c < 6 ? base[c] : 0.0f);
            ai = rbuf;
            s.demo_k = k;
        } else if (!sim.resid.empty()) {
            int nr = (int)sim.resid.size() / 6;
            int j = std::max(0, std::min(nr - 1, s.route_idx));
            for (int c = 0; c < ACT_DIM; ++c) rbuf[c] = ai[c] + (c < 6 ? sim.resid[j * 6 + c] : 0.0f);
            ai = rbuf;
        }
        apply_action(p, s, ai, fm, sm, jb, db);
        float ms = 1000.0f / p.fps;
        if (p.jump_delay_prob > 0 || p.msec_short_prob > 0 || p.msec_long_prob > 0 || p.msec_tail_prob > 0) {
            std::uniform_real_distribution<float> U(0.0f, 1.0f);
            if (jb != (s.jb_prev != 0) && U(sim.rng[i]) < p.jump_delay_prob) {
                jb = s.jb_prev != 0;  // 跳键这一步还没生效（真实游戏里输入偶尔晚一帧）
                s.keys = (s.keys & ~16) | (jb ? 16 : 0);
            }
            float u = U(sim.rng[i]);
            if (u < p.msec_short_prob) ms = 9.0f;
            else if (u < p.msec_short_prob + p.msec_long_prob) {
                // 长帧 11 + [0, span) 毫秒（span 是参数 msec_long_span，kzsim.py 里环境变量 KZ_MSEC_LONG_SPAN 也能给）
                ms = 11.0f + std::floor(U(sim.rng[i]) * std::max(1.0f, p.msec_long_span));
            }
            else if (u < p.msec_short_prob + p.msec_long_prob + p.msec_tail_prob) {
                ms = 12.0f + std::floor(U(sim.rng[i]) * 29.0f);   // 12-15 卡顿长尾 12–40 毫秒（游戏里实测见过 36）
            }
        }
        s.jb_prev = jb ? 1 : 0;
        handle_attack(sim, i, (s.keys & 64) != 0, ms * 0.001f);
        if (p.real_shot > 0 && s.shot_hit >= 0) fm = sm = 0.0f;  // exe 这一帧转过去瞄准开枪：松开移动键
        game_frame(sim, i, fm, sm, jb, db, ms);
        s.frame++;

        int reason = 0;
        float r;
        bool portal = false;
        if (s.teleported) {
            for (const auto& pt : sim.portals)
                if (pt[0] == s.teleported - 1 && s.route_idx >= pt[1] && s.route_idx <= pt[2]) {
                    s.route_idx = std::max(0, std::min((int)sim.route.size() - 2, pt[3]));
                    s.prog = route_project(sim, s, 2, 8);  // 落点处的进度：这一帧不因传送拿进度奖励
                    if (s.prog > s.best_prog) s.best_prog = s.prog;
                    s.stall = 0;
                    portal = true;
                    break;
                }
        }
        if (s.teleported && !portal) {
            r = -1.0f;
            reason = END_FELL;
        } else {
            const auto& sg = sim.seg;
            const auto& off = sim.off;
            float np = route_project(sim, s, 6, 12);
            r = (np - s.prog) * 0.01f - p.shot_penalty * s.shots;
            if (p.land_center > 0 && s.ground_frames == 1 && s.groundent > 0) {
                const EntModel& em = sim.map->ents[s.groundent];
                if (em.kind == ENT_DOOR && em.movedist > 0) {
                    float hx = (em.maxs[0] - em.mins[0]) * 0.5f + 16.0f, hy = (em.maxs[1] - em.mins[1]) * 0.5f + 16.0f;
                    float ox = std::fabs(s.org[0] - (em.maxs[0] + em.mins[0]) * 0.5f) / hx;
                    float oy = std::fabs(s.org[1] - (em.maxs[1] + em.mins[1]) * 0.5f) / hy;
                    r += p.land_center * std::max(0.0f, 1.0f - std::max(ox, oy));
                }
            }
            s.prog = np;
            if (off.frames > 0 && !off.min_z.empty()) {
                float mz = off.min_z[std::min((int)off.min_z.size() - 1, s.route_idx)];
                s.low = s.org[2] < mz - off.margin ? s.low + 1 : 0;
            }
            if (np > s.best_prog + 1.0f) { s.best_prog = np; s.stall = 0; }
            else if (++s.stall >= (sg.on ? sg.stall_frames : (int)p.stall_frames)) reason = END_STALL;
            if (sg.on && sg.speed_coef > 0 && np >= sg.lo_s && np <= sg.hi_s && !sg.ref_speed.empty()) {
                // 和高手在同一位置的水平速度差，每差 100 单位/秒扣 speed_coef（最多扣 speed_coef）
                float ref = sg.ref_speed[std::min((int)sg.ref_speed.size() - 1, s.route_idx)];
                float sp = std::sqrt(s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1]);
                r -= sg.speed_coef * std::min(1.0f, std::fabs(sp - ref) / 100.0f);
            }
            if (sg.on && sg.z_coef > 0 && np >= sg.lo_s && np <= sg.hi_s) {
                // 高度跟随（如上楼梯要一级一级踩台阶，不要蹦过去）：高度差 8 以内不扣，8–40 线性扣到 z_coef
                float rz = sim.route[std::min((int)sim.route.size() - 1, s.route_idx)].p[2];
                r -= sg.z_coef * std::min(1.0f, std::max(0.0f, std::fabs(s.org[2] - rz) - 8.0f) / 32.0f);
            }
            if (off.frames > 0 && s.low >= off.frames) { r = -1.0f; reason = END_FELL; }
            else if (np >= route_end - 16.0f) { r += 5.0f; reason = END_FINISH; }
            else if (sg.on && np >= sg.goal_s && s.org[2] >= sg.goal_z) { r += sg.bonus; reason = END_GOAL; }
            else if (s.frame >= (int)p.episode_frames || (sg.on && sg.max_frames > 0 && s.frame >= sg.max_frames))
                reason = END_TIMEOUT;
        }
        rew[i] = r;
        done[i] = reason ? 1 : 0;
        float* info = ep_info + i * EP_INFO;
        if (reason) {
            info[0] = s.start_prog;
            info[1] = std::max(s.prog, s.best_prog);
            info[2] = (float)reason;
            if (term_obs) map_obs(sim, i, term_obs + i * MAP_OBS_DIM);
            if (p.auto_reset > 0.5f) map_reset_player(sim, i);
        } else {
            info[0] = info[1] = info[2] = NAN;
        }
        map_obs(sim, i, obs + i * MAP_OBS_DIM);
    }
}

EXPORT float sim_map_progress(void* h, int i) { return ((Sim*)h)->pl[i].prog; }
// 所有玩家的路线进度（训练时按路段调整奖励用）
EXPORT void sim_map_progress_all(void* h, float* out) {
    Sim& sim = *(Sim*)h;
    for (int i = 0; i < (int)sim.pl.size(); ++i) out[i] = sim.pl[i].prog;
}

// 录像残差（按时间）：frames nf×5，route_frame 每个路线点的录像帧，start_frame 每个开局的录像帧
EXPORT void sim_set_residual_frames(void* h, const float* frames, int nf, const int* route_frame, int nr, const int* start_frame, int ns) {
    Sim& sim = *(Sim*)h;
    sim.rframes.assign(frames, frames + nf * 5);
    sim.rroute.assign(route_frame, route_frame + nr);
    sim.rstart.assign(start_frame, start_frame + ns);
}

// 录像残差表：n 个路线点 × 6（n = 0 关闭）
EXPORT void sim_set_residual(void* h, const float* data, int n) {
    auto& R = ((Sim*)h)->resid;
    R.assign(data, data + (data ? n * 6 : 0));
}

// 传送门：data 是 n 条 [传送序号, 来源路线点下限, 上限, 落点路线点]
// 接力搜索用：把 src 模拟器第 si[k] 个玩家的完整状态（含门）复制到 dst 模拟器第 di[k] 个玩家（两边地图/路线相同）
EXPORT void sim_copy_players(void* dst, const int* di, void* src, const int* si, int n) {
    Sim& D = *(Sim*)dst;
    Sim& S = *(Sim*)src;
    std::vector<Player> pl(n);
    std::vector<std::vector<DoorState>> dr(n);
    std::vector<std::vector<int>> ad(n);
    for (int k = 0; k < n; ++k) { pl[k] = S.pl[si[k]]; dr[k] = S.doors[si[k]]; ad[k] = S.active_doors[si[k]]; }
    for (int k = 0; k < n; ++k) { D.pl[di[k]] = pl[k]; D.doors[di[k]] = dr[k]; D.active_doors[di[k]] = ad[k]; }
}

EXPORT void sim_set_portals(void* h, const int* data, int n) {
    auto& P = ((Sim*)h)->portals;
    P.clear();
    for (int i = 0; i < n; ++i) P.push_back({data[4 * i], data[4 * i + 1], data[4 * i + 2], data[4 * i + 3]});
}

// 偏离路线判定：frames = 0 关闭；min_z 每个路线点一个
EXPORT void sim_set_offroute(void* h, int frames, float margin, const float* min_z, int n) {
    auto& off = ((Sim*)h)->off;
    off.frames = frames;
    off.margin = margin;
    off.min_z.assign(min_z, min_z + (min_z ? n : 0));
}

// 单段特训设置。cfg: [on, goal_s, goal_z, bonus, lo_s, hi_s, speed_coef, stall_frames, max_frames]
// ref_speed: 每个路线点上高手的水平速度（nref 个，可为空）
EXPORT void sim_set_segment(void* h, const float* cfg, const float* ref_speed, int nref) {
    auto& sg = ((Sim*)h)->seg;
    sg.on = cfg[0] > 0.5f;
    sg.goal_s = cfg[1]; sg.goal_z = cfg[2]; sg.bonus = cfg[3];
    sg.lo_s = cfg[4]; sg.hi_s = cfg[5]; sg.speed_coef = cfg[6];
    sg.stall_frames = cfg[7] > 0 ? (int)cfg[7] : STALL_FRAMES;
    sg.max_frames = (int)cfg[8];
    sg.ref_speed.assign(ref_speed, ref_speed + (ref_speed ? nref : 0));
}

EXPORT void sim_set_segment_z(void* h, float coef) { ((Sim*)h)->seg.z_coef = coef; }

// 在玩家当前状态下计算地图观测（模仿学习用：先 set_state 成录像里的状态，再取观测）
EXPORT void sim_map_observe(void* h, int i, int route_idx, float* out) {
    Sim& sim = *(Sim*)h;
    Player& s = sim.pl[i];
    s.route_idx = std::max(0, std::min((int)sim.route.size() - 2, route_idx));
    s.prog = route_project(sim, s, 4, 4);
    map_obs(sim, i, out);
}

// 状态：x y z vx vy vz yaw onground oldjump fuser2 frame keys（z 为碰撞盒中心）
// 所有玩家的位置和蹲状态 (x, y, z, usehull)，训练时按区域调整奖励用
EXPORT void sim_pos_all(void* h, float* out) {
    Sim& sim = *(Sim*)h;
    for (int i = 0; i < (int)sim.pl.size(); ++i) {
        const Player& s = sim.pl[i];
        out[i * 6] = s.org[0]; out[i * 6 + 1] = s.org[1]; out[i * 6 + 2] = s.org[2]; out[i * 6 + 3] = (float)s.usehull;
        out[i * 6 + 4] = (float)s.induck; out[i * 6 + 5] = s.groundent != -1 ? 1.0f : 0.0f;
    }
}
EXPORT void sim_get_state(void* h, int i, float* out) {
    const Player& s = ((Sim*)h)->pl[i];
    float v[STATE_DIM] = {s.org[0], s.org[1], s.org[2], s.vel[0], s.vel[1], s.vel[2], s.yaw,
                          s.groundent != -1 ? 1.0f : 0.0f, (float)s.oldjump, s.fuser2, (float)s.frame, (float)s.keys,
                          (float)s.usehull, (float)s.ducking, (float)s.induck, s.ducktime, (float)s.oldduck, s.view_ofs};
    std::memcpy(out, v, sizeof(v));
}

EXPORT void sim_reset_doors(void* h, int i) { reset_doors(*(Sim*)h, i); }
// 门的完整状态（存开局用）：out[n_doors*3] = 位移 状态 计时
EXPORT void sim_door_state(void* h, int i, float* out) {
    Sim& sim = *(Sim*)h;
    for (int d = 0; d < sim.map->n_doors; ++d) { out[d * 3] = sim.doors[i][d].pos; out[d * 3 + 1] = (float)sim.doors[i][d].state; out[d * 3 + 2] = sim.doors[i][d].timer; }
}

// 真实输入模式：[鼠标格数, 开枪, 打中的物体, 瞄准点 xyz, 眼睛 z, 客户端 yaw(度), 服务器 yaw(度)]
EXPORT void sim_get_rin(void* h, int i, float* out) {
    const Player& s = ((Sim*)h)->pl[i];
    float v[9] = {(float)s.mcount, (float)s.shots, (float)s.shot_hit, s.aim_pt[0], s.aim_pt[1], s.aim_pt[2],
                  s.org[2] + s.view_ofs, s.cyaw, s.yaw * 180.0f / PI_F};
    std::memcpy(out, v, sizeof(v));
}
EXPORT void sim_set_cyaw(void* h, int i, float deg) {
    Player& s = ((Sim*)h)->pl[i];
    s.cyaw = deg; s.cyaw_set = 1; s.pending = 0; s.yaw = wrap_angle(angle16(deg) * PI_F / 180.0f);
}

// 梯子（func_ladder）：n*10（mins3 maxs3 head0..3，head < 0 表示只用包围盒）。在 sim_load_map 之后调用（load_map 会清空）
EXPORT void sim_set_ladders(void* h, const float* lad, int n) {
    Sim& sim = *(Sim*)h;
    sim.map->ladders.clear();
    for (int i = 0; i < n; ++i) {
        const float* q = lad + i * 10;
        Ladder L{};
        for (int k = 0; k < 3; ++k) { L.mins[k] = q[k]; L.maxs[k] = q[3 + k]; }
        for (int k = 0; k < 4; ++k) L.head[k] = (int)q[6 + k];
        sim.map->ladders.push_back(L);
    }
}
EXPORT int sim_ladder_count(void* h) { return (int)((Sim*)h)->map->ladders.size(); }
// 俯仰（度，向下为正）：只影响梯子上的移动（录像验证用）
EXPORT void sim_set_pitch(void* h, int i, float deg) { ((Sim*)h)->pl[i].pitch = deg * PI_F / 180.0f; }
EXPORT void sim_set_ladder_pitch(float deg) { g_ladder_pitch = deg * PI_F / 180.0f; }
// 每个梯子自己的俯仰（度，顺序同 sim_set_ladders；0 = 用 g_ladder_pitch）。在 sim_set_ladders 之后调用
EXPORT void sim_set_ladder_pitches(void* h, const float* deg, int n) {
    Sim& sim = *(Sim*)h;
    for (int i = 0; i < n && i < (int)sim.map->ladders.size(); ++i) sim.map->ladders[i].pitch = deg[i] * PI_F / 180.0f;
}
EXPORT int sim_on_ladder(void* h, int i) { return ((Sim*)h)->pl[i].onladder; }

EXPORT void sim_set_state(void* h, int i, const float* in) {
    Player& s = ((Sim*)h)->pl[i];
    s.org[0] = in[0]; s.org[1] = in[1]; s.org[2] = in[2];
    s.vel[0] = in[3]; s.vel[1] = in[4]; s.vel[2] = in[5];
    s.yaw = in[6]; s.groundent = in[7] > 0.5f ? 0 : -1; s.oldjump = (int)in[8]; s.fuser2 = in[9];
    s.frame = (int)in[10]; s.keys = (int)in[11];
    s.usehull = (int)in[12]; s.ducking = (int)in[13]; s.induck = (int)in[14]; s.ducktime = in[15];
    s.oldduck = (int)in[16]; s.view_ofs = in[17];
    s.prev_turn = 0.0f;  // 手的惯性从静止开始
}

// 单次碰撞盒扫掠（调试/观测用）：返回 [fraction, endpos3, normal3, ent, startsolid]
EXPORT void sim_trace(void* h, int i, const float* start, const float* end, float* out) {
    Sim& sim = *(Sim*)h;
    PM pm{sim.p, *sim.map, sim.pl[i], sim.doors[i], 0, 0, {}, 0};
    Trace tr = player_trace(pm, start, end);
    out[0] = tr.fraction;
    for (int k = 0; k < 3; ++k) { out[1 + k] = tr.endpos[k]; out[4 + k] = tr.normal[k]; }
    out[7] = (float)tr.ent;
    out[8] = tr.startsolid ? 1.0f : 0.0f;
}

EXPORT int sim_teleported(void* h, int i) { return ((Sim*)h)->pl[i].teleported; }

// 门状态（调试/回放用）：out[n_doors] = 每扇门当前下沉距离
// 每个环境：现在开枪能不能打中 maxdist 以内没碎的可打碎物体（1/0），训练时教 AI "瞄得到就开枪"
EXPORT void sim_aim_all(void* h, float maxdist, float* out) {
    Sim& sim = *(Sim*)h;
    const int n = (int)sim.pl.size();
    #pragma omp parallel for schedule(static) if (n >= 64)
    for (int i = 0; i < n; ++i) out[i] = aim_break(sim, i, maxdist) >= 0 ? 1.0f : 0.0f;
}

// 可打碎物体剩余血量（调试/回放用）：out[n_breaks]
EXPORT int sim_break_count(void* h) { return (int)((Sim*)h)->map->breaks.size(); }
EXPORT void sim_break_hp(void* h, int i, float* out) {
    Sim& sim = *(Sim*)h;
    for (size_t j = 0; j < sim.map->breaks.size(); ++j) out[j] = sim.doors[i][sim.map->door_slot[sim.map->breaks[j]]].timer;
}

// 所有环境里第 d 扇门的下沉距离（训练时"等方块升回来"用）
EXPORT void sim_door_pos_all(void* h, int d, float* out) {
    Sim& sim = *(Sim*)h;
    for (int i = 0; i < (int)sim.pl.size(); ++i) out[i] = sim.doors[i][d].pos;
}

EXPORT int sim_door_count(void* h) { return ((Sim*)h)->map->n_doors; }
EXPORT void sim_door_pos(void* h, int i, float* out) {
    Sim& sim = *(Sim*)h;
    for (int d = 0; d < sim.map->n_doors; ++d) out[d] = sim.doors[i][d].pos;
}

// ---------------------------------------------------------------- 12-14 读内存版启动器用（kzai_launcher 加载 kzsim_live.dll 算观测）
// 当前路线段号（map_observe 投影后更新）
EXPORT int sim_route_idx(void* h, int i) { return ((Sim*)h)->pl[i].route_idx; }
// 直接设每扇门的位移（游戏内存里门实体 origin 在 movedir 上的投影），状态记成"移动中"
EXPORT void sim_set_door_pos(void* h, int i, const float* pos, int n) {
    Sim& sim = *(Sim*)h;
    int m = std::min(n, sim.map->n_doors);
    for (int d = 0; d < m; ++d) { sim.doors[i][d].pos = pos[d]; sim.doors[i][d].state = pos[d] > 0.01f ? DOOR_GOING : DOOR_BOTTOM; }
}
// 12-14 启动器自驾（不用插件）开枪：游戏里可打碎物体的血量同步进来（顺序同 ents 里 kind=2 的顺序；<=0 = 已碎）
EXPORT void sim_set_break_hp(void* h, int i, const float* hp, int n) {
    Sim& sim = *(Sim*)h;
    for (int j = 0; j < n && j < (int)sim.map->breaks.size(); ++j) sim.doors[i][sim.map->door_slot[sim.map->breaks[j]]].timer = hp[j];
}
// 现在（按当前状态和朝向）开枪会打中哪块：返回第几块（breaks 里的顺序），out = 瞄准点 xyz；没有返回 -1
EXPORT int sim_aim_break(void* h, int i, float* out) {
    Sim& sim = *(Sim*)h;
    int e = aim_break(sim, i, sim.p.shot_range);
    if (e < 0) return -1;
    for (int k = 0; k < 3; ++k) out[k] = sim.pl[i].aim_pt[k];
    for (size_t j = 0; j < sim.map->breaks.size(); ++j) if (sim.map->breaks[j] == e) return (int)j;
    return -1;
}
