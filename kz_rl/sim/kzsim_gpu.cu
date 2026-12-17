// kzsim_gpu.cu — kzsim.cpp 的 CUDA 批量版本：一个 GPU 线程跑一个玩家（地图环境 sim_map_step / map_reset / map_obs）。
//
// 由 kzsim_gpu.py 用 NVRTC 在运行时编译（不需要 nvcc），编译选项 --fmad=false：
// 加减乘除和 sqrt 都按 IEEE 单精度舍入，和 CPU（g++ -O2，x86-64 SSE，不融合乘加）逐位一致。
// 三角函数（cos/sin/atan2）用双精度算再舍入成 float（基本等于正确舍入）；CPU 的 glibc/mingw cosf 等偶尔差 1 ULP，
// 这是唯一已知的非逐位一致来源（见 gpu_parity.py 的对拍结果）。
//
// 和 kzsim.cpp 的对应：每个函数名字相同、逻辑逐行照搬；改动只有
//   1. recursive_hull_check 改成显式栈迭代（KZ_STACK 由 kzsim_gpu.py 按地图 BSP 深度设置）；
//   2. player_trace 的实体粗筛先用"门移动范围的包围盒"（与玩家无关，全部线程读同一地址），通过后再读本玩家的门位置做原来的精确判断（结果不变）；
//   3. 随机数用每个玩家一个 splitmix64（CPU 是 mt19937，序列不同：随机开局/随机扰动和 CPU 不逐位一致，对拍用指定开局）；
//   4. 活动门列表是每个玩家一段定长数组（容量 = 门数），交换删除的顺序和 std::vector 版一样。
// 只移植了地图环境（训练用）这部分；平地环境 sim_step、录像回放 sim_cmd 没有移植。

#ifndef KZ_STACK
#define KZ_STACK 64
#endif

typedef unsigned int u32;
typedef unsigned long long u64;

#define PI_F 3.14159265358979f
#define JUMP_FUSER2 1315.789429f
#define BUNNYJUMP_MAX_SPEED_FACTOR 1.2f
#define MAX_VELOCITY 2000.0f
#define STOP_EPSILON 0.1f
#define DIST_EPSILON 0.03125f
#define MAX_CLIP_PLANES 5
#define MAX_JUMP_LOCK 80.0f
#define MAX_CLIMB_SPEED 200.0f
#define CONTENTS_EMPTY (-1)
#define CONTENTS_SOLID (-2)
#define ACT_DIM 6
#define MAP_OBS_DIM 51
#define EP_INFO 3
#define START_DIM 44   // 12 + 8 扇门 ×（槽号 位移 状态 计时），同 kzsim.cpp
#define END_TIMEOUT 1
#define END_FELL 2
#define END_STALL 3
#define END_FINISH 4
#define END_GOAL 5
#define STALL_FRAMES 150
#define ENT_STATIC 0
#define ENT_DOOR 1
#define ENT_BREAK 2
#define DOOR_BOTTOM 0
#define DOOR_GOING 1
#define DOOR_TOP 2
#define DOOR_RETURN 3
#define DOOR_WAIT 4

__device__ __constant__ int BSP_HULL[2] = {1, 3};
__device__ __constant__ float PLAYER_MINS[2][3] = {{-16, -16, -36}, {-16, -16, -18}};
__device__ __constant__ float PLAYER_MAXS[2][3] = {{16, 16, 36}, {16, 16, 18}};
__device__ __constant__ float LOOK[4] = {32, 96, 192, 320};
__device__ __constant__ float PROBE_D[5] = {24, 48, 80, 128, 192};
__device__ __constant__ float PROBE_L[3] = {-40, 0, 40};

// std::max / std::min 的语义（a < b ? b : a），保证和 CPU 对 -0.0 等的取法一致
__device__ __forceinline__ float mxf(float a, float b) { return (a < b) ? b : a; }
__device__ __forceinline__ float mnf(float a, float b) { return (b < a) ? b : a; }
__device__ __forceinline__ int mxi(int a, int b) { return (a < b) ? b : a; }
__device__ __forceinline__ int mni(int a, int b) { return (b < a) ? b : a; }
__device__ __forceinline__ float knan() { return __int_as_float(0x7fc00000); }

// ---------------------------------------------------------------- 三角函数
// CPU 版用 std::cos/sin/atan2(float)，结果取决于 C 库：
//   KZ_TRIG=1：照搬 glibc 2.35（云机 Ubuntu 22.04）的 sinf/cosf（sysdeps/ieee754/flt-32/s_sinf.c、s_cosf.c、sincosf.h，
//              x86_64 上选的是 -mfma 编译的版本：a + b*c 都是融合乘加）和 atan2f/atanf（fdlibm 单精度版，纯 float 运算）；
//              对拍：和云机 libm 逐位一致（gpu_parity.py --trig-test）。
//   KZ_TRIG=0：双精度算再舍入成 float（≈ 正确舍入）。本机 mingw 的 cosf 用 x87 指令，没法逐位复现，0.1% 的值差 1 ULP。
#ifndef KZ_TRIG
#define KZ_TRIG 1
#endif

struct SinCosT { double sign[4]; double hpi_inv, hpi, c0, c1, c2, c3, c4, s1, s2, s3; };
__device__ __constant__ SinCosT SINCOSF_TABLE[2] = {
    {{1.0, -1.0, -1.0, 1.0}, 0x1.45F306DC9C883p+23, 0x1.921FB54442D18p0,
     0x1p0, -0x1.ffffffd0c621cp-2, 0x1.55553e1068f19p-5, -0x1.6c087e89a359dp-10, 0x1.99343027bf8c3p-16,
     -0x1.555545995a603p-3, 0x1.1107605230bc4p-7, -0x1.994eb3774cf24p-13},
    {{1.0, -1.0, -1.0, 1.0}, 0x1.45F306DC9C883p+23, 0x1.921FB54442D18p0,
     -0x1p0, 0x1.ffffffd0c621cp-2, -0x1.55553e1068f19p-5, 0x1.6c087e89a359dp-10, -0x1.99343027bf8c3p-16,
     -0x1.555545995a603p-3, 0x1.1107605230bc4p-7, -0x1.994eb3774cf24p-13}};

__device__ __forceinline__ unsigned abstop12(float x) { return (__float_as_uint(x) >> 20) & 0x7ff; }
// a*b + c：FMA 版本一次舍入
template <bool FMA> __device__ __forceinline__ double gmad(double a, double b, double c) {
    return FMA ? __fma_rn(a, b, c) : __dadd_rn(__dmul_rn(a, b), c);
}
template <bool FMA> __device__ __forceinline__ float g_sinf_poly(double x, double x2, const SinCosT& p, int n) {
    if ((n & 1) == 0) {
        double x3 = __dmul_rn(x, x2);
        double s1 = gmad<FMA>(x2, p.s3, p.s2);
        double x5 = __dmul_rn(x3, x2);
        double s = gmad<FMA>(x3, p.s1, x);
        return (float)gmad<FMA>(x5, s1, s);
    } else {
        double x4 = __dmul_rn(x2, x2);
        double c2 = gmad<FMA>(x2, p.c4, p.c3);
        double c1 = gmad<FMA>(x2, p.c1, p.c0);
        double x6 = __dmul_rn(x4, x2);
        double c = gmad<FMA>(x4, p.c2, c1);
        return (float)gmad<FMA>(x6, c2, c);
    }
}
template <bool FMA> __device__ __forceinline__ double g_reduce_fast(double x, const SinCosT& p, int* np) {
    double r = __dmul_rn(x, p.hpi_inv);
    int n = ((int)r + 0x800000) >> 24;
    *np = n;
    return FMA ? __fma_rn(-(double)n, p.hpi, x) : __dsub_rn(x, __dmul_rn((double)n, p.hpi));
}
template <bool FMA> __device__ float glibc_sinf(float y) {
    double x = y;
    int n;
    if (abstop12(y) < 0x3f4u) {           // |y| < pi/4
        double s = __dmul_rn(x, x);
        if (abstop12(y) < 0x398u) return y;  // |y| < 2^-12
        return g_sinf_poly<FMA>(x, s, SINCOSF_TABLE[0], 0);
    } else if (abstop12(y) < 0x42fu) {    // |y| < 120
        x = g_reduce_fast<FMA>(x, SINCOSF_TABLE[0], &n);
        double s = SINCOSF_TABLE[0].sign[n & 3];
        const SinCosT& p = (n & 2) ? SINCOSF_TABLE[1] : SINCOSF_TABLE[0];
        return g_sinf_poly<FMA>(__dmul_rn(x, s), __dmul_rn(x, x), p, n);
    }
    return (float)sin((double)y);  // 大角度（模拟器里不会出现）
}
template <bool FMA> __device__ float glibc_cosf(float y) {
    double x = y;
    int n;
    if (abstop12(y) < 0x3f4u) {
        double x2 = __dmul_rn(x, x);
        if (abstop12(y) < 0x398u) return 1.0f;
        return g_sinf_poly<FMA>(x, x2, SINCOSF_TABLE[0], 1);
    } else if (abstop12(y) < 0x42fu) {
        x = g_reduce_fast<FMA>(x, SINCOSF_TABLE[0], &n);
        double s = SINCOSF_TABLE[0].sign[n & 3];
        const SinCosT& p = (n & 2) ? SINCOSF_TABLE[1] : SINCOSF_TABLE[0];
        return g_sinf_poly<FMA>(__dmul_rn(x, s), __dmul_rn(x, x), p, n ^ 1);
    }
    return (float)cos((double)y);
}

// fdlibm 单精度 atanf / atan2f（glibc sysdeps/ieee754/flt-32/s_atanf.c、e_atan2f.c）
__device__ __constant__ unsigned ATANHI_U[4] = {0x3eed6338u, 0x3f490fdau, 0x3f7b985eu, 0x3fc90fdau};
__device__ __constant__ unsigned ATANLO_U[4] = {0x31ac3769u, 0x33222168u, 0x33140fb4u, 0x33a22168u};
__device__ __constant__ unsigned AT_U[11] = {0x3eaaaaabu, 0xbe4ccccdu, 0x3e124925u, 0xbde38e38u, 0x3dba2e6eu, 0xbd9d8795u,
                                             0x3d886b35u, 0xbd6ef16bu, 0x3d4bda59u, 0xbd15a221u, 0x3c8569d7u};
// FMA=true：glibc 的 x86_64 构建里这几个式子被编译器融合成乘加（对拍云机 libm 得出）
template <bool FMA> __device__ __forceinline__ float fmadf(float a, float b, float c) {   // a*b + c
    return FMA ? __fmaf_rn(a, b, c) : __fadd_rn(__fmul_rn(a, b), c);
}
template <bool FMA> __device__ float fd_atanf(float x) {
    #define AT(i) __uint_as_float(AT_U[i])
    int hx = __float_as_int(x);
    int ix = hx & 0x7fffffff;
    int id;
    if (ix >= 0x4c000000) {
        if (ix > 0x7f800000) return x + x;
        float hi = __uint_as_float(ATANHI_U[3]), lo = __uint_as_float(ATANLO_U[3]);
        return hx > 0 ? __fadd_rn(hi, lo) : __fsub_rn(-hi, lo);
    }
    if (ix < 0x3ee00000) {
        if (ix < 0x31000000) return x;
        id = -1;
    } else {
        x = fabsf(x);
        if (ix < 0x3f980000) {
            if (ix < 0x3f300000) { id = 0; x = __fdiv_rn(fmadf<FMA>(2.0f, x, -1.0f), __fadd_rn(2.0f, x)); }
            else { id = 1; x = __fdiv_rn(__fsub_rn(x, 1.0f), __fadd_rn(x, 1.0f)); }
        } else {
            if (ix < 0x401c0000) { id = 2; x = __fdiv_rn(__fsub_rn(x, 1.5f), fmadf<FMA>(1.5f, x, 1.0f)); }
            else { id = 3; x = __fdiv_rn(-1.0f, x); }
        }
    }
    float z = __fmul_rn(x, x);
    float w = __fmul_rn(z, z);
    float s1 = __fmul_rn(z, fmadf<FMA>(w, fmadf<FMA>(w, fmadf<FMA>(w, fmadf<FMA>(w, fmadf<FMA>(w, AT(10), AT(8)), AT(6)), AT(4)), AT(2)), AT(0)));
    float s2 = __fmul_rn(w, fmadf<FMA>(w, fmadf<FMA>(w, fmadf<FMA>(w, fmadf<FMA>(w, AT(9), AT(7)), AT(5)), AT(3)), AT(1)));
    float ss = __fadd_rn(s1, s2);
    if (id < 0) return fmadf<FMA>(-x, ss, x);
    z = __fsub_rn(__uint_as_float(ATANHI_U[id]), __fsub_rn(fmadf<FMA>(x, ss, -__uint_as_float(ATANLO_U[id])), x));
    return hx < 0 ? -z : z;
    #undef AT
}
template <bool FMA> __device__ float fd_atan2f(float y, float x) {
    const float tiny = 1.0e-30f;
    const float pi_o_2 = __uint_as_float(0x3fc90fdbu), pi = __uint_as_float(0x40490fdbu), pi_lo = __uint_as_float(0xb3bbbd2eu);
    const float pi_o_4 = __uint_as_float(0x3f490fdbu);
    int hx = __float_as_int(x), ix = hx & 0x7fffffff;
    int hy = __float_as_int(y), iy = hy & 0x7fffffff;
    if (ix > 0x7f800000 || iy > 0x7f800000) return x + y;
    if (hx == 0x3f800000) return fd_atanf<FMA>(y);
    int m = ((hy >> 31) & 1) | ((hx >> 30) & 2);
    if (iy == 0) {
        switch (m) {
            case 0: case 1: return y;
            case 2: return __fadd_rn(pi, tiny);
            default: return __fsub_rn(-pi, tiny);
        }
    }
    if (ix == 0) return hy < 0 ? __fsub_rn(-pi_o_2, tiny) : __fadd_rn(pi_o_2, tiny);
    if (ix == 0x7f800000) {
        if (iy == 0x7f800000) {
            switch (m) {
                case 0: return __fadd_rn(pi_o_4, tiny);
                case 1: return __fsub_rn(-pi_o_4, tiny);
                case 2: return __fadd_rn(__fmul_rn(3.0f, pi_o_4), tiny);
                default: return __fsub_rn(__fmul_rn(-3.0f, pi_o_4), tiny);
            }
        } else {
            switch (m) {
                case 0: return 0.0f;
                case 1: return -0.0f;
                case 2: return __fadd_rn(pi, tiny);
                default: return __fsub_rn(-pi, tiny);
            }
        }
    }
    if (iy == 0x7f800000) return hy < 0 ? __fsub_rn(-pi_o_2, tiny) : __fadd_rn(pi_o_2, tiny);
    int k = (iy - ix) >> 23;
    float z;
    if (k > 60) z = __fadd_rn(pi_o_2, __fmul_rn(0.5f, pi_lo));
    else if (hx < 0 && k < -60) z = 0.0f;
    else z = fd_atanf<FMA>(fabsf(__fdiv_rn(y, x)));
    switch (m) {
        case 0: return z;
        case 1: return __uint_as_float(__float_as_uint(z) ^ 0x80000000u);
        case 2: return __fsub_rn(pi, __fsub_rn(z, pi_lo));
        default: return __fsub_rn(__fsub_rn(z, pi_lo), pi);
    }
}

#if KZ_TRIG == 1
__device__ __forceinline__ float kcos(float x) { return glibc_cosf<true>(x); }
__device__ __forceinline__ float ksin(float x) { return glibc_sinf<true>(x); }
__device__ __forceinline__ float katan2(float y, float x) { return fd_atan2f<false>(y, x); }
#else
__device__ __forceinline__ float kcos(float x) { return (float)cos((double)x); }
__device__ __forceinline__ float ksin(float x) { return (float)sin((double)x); }
__device__ __forceinline__ float katan2(float y, float x) { return (float)atan2((double)y, (double)x); }
#endif

// 三角函数自检：out = n×[cos, sin, atan2(y, x2)] × 3 种实现（glibc FMA 版、glibc 非 FMA 版、双精度舍入）
extern "C" __global__ void k_trig_test(const float* x, const float* y, const float* x2, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (size_t)i * 9;
    o[0] = glibc_cosf<true>(x[i]); o[1] = glibc_sinf<true>(x[i]); o[2] = fd_atan2f<true>(y[i], x2[i]);
    o[3] = glibc_cosf<false>(x[i]); o[4] = glibc_sinf<false>(x[i]); o[5] = fd_atan2f<false>(y[i], x2[i]);
    o[6] = (float)cos((double)x[i]); o[7] = (float)sin((double)x[i]); o[8] = (float)atan2((double)y[i], (double)x2[i]);
}

struct Params {
    float gravity, accelerate, airaccelerate, friction, stopspeed, maxspeed, fps, bhop_cap, episode_frames, max_yaw_deg,
          key_speed, rand_start_yaw_deg, auto_reset, rand_start_frac, jump_lock_frac, edgefriction, stepsize, bounce,
          msec_short_prob, msec_long_prob, yaw_quant_deg, jump_delay_prob, yaw_jerk, yaw_lp, door_delay,
          shot_damage, shot_range, shot_cooldown, shot_penalty, shot_cone, stall_frames, land_center,
          mouse_sens, mouse_myaw, real_shot, door_carry, slowdown, door_nosink, msec_long_span, msec_tail_prob;
};

// 12-15 两种方块规则混练（同 kzsim.cpp 的 env_nosink）
__device__ __forceinline__ bool env_nosink(const Params& p, int i) {
    if (p.door_nosink <= 0.0f) return false;
    unsigned int h = (unsigned int)i * 2654435761u;
    return (float)(h >> 8) * (1.0f / 16777216.0f) < p.door_nosink;
}

struct Plane { float n[3]; float d; int type; };
struct ClipNode { int plane; int child[2]; };
// 每个实体 28 个 4 字节字段（kzsim_gpu.py 打包）
struct EntModel {
    int kind; int head[4];
    float mins[3], maxs[3], movedir[3];
    float movedist, speed, wait;
    float smins[3], smaxs[3];  // 门移动范围内包围盒的并集（粗筛用，所有玩家相同）
    int slot;                  // door_slot（非门非可打碎为 -1）
    int pad[4];
};
struct Teleport { float mins[3], maxs[3]; float dest[3]; float dest_yaw; int head[4]; };
struct Ladder { float mins[3], maxs[3]; int head[4]; float pitch; };   // pitch 同 CPU 版（弧度，0 = KZ_LADDER_PITCH）
struct DoorState { float pos; int state; float timer; };

// 玩家：全部 4 字节字段（Python 端把整个数组当 (n, PLAYER_WORDS) 的 int32/float32 张量读写，字段顺序见 kzsim_gpu.py）
struct Player {
    float org[3];
    float vel[3];
    float yaw;
    int groundent;
    int oldjump;
    float fuser2;
    int frame;
    int keys;
    int practice;
    int jump_lock;
    int usehull;
    int ducking;
    int induck;
    float ducktime;
    int oldduck;
    float view_ofs;
    float yaw_resid;
    float prev_turn;
    int jb_prev;
    int teleported;
    int att_prev;
    float shot_cd;
    int shots;
    int ground_frames;
    float cyaw;
    float cyaw_prev;
    int cyaw_set;
    int pending;
    int mcount;
    int shot_hit;
    float aim_pt[3];
    float pitch;
    int onladder;
    float ladder_n[3];
    int route_idx;
    float prog;
    float start_prog, best_prog;
    int stall;
    int demo_k;
    int low;
    // GPU 专用
    int nact;        // 活动门个数
    u32 rng_lo, rng_hi;
    int pad[2];
};  // 54 个字段

struct Ctx {
    Params p;
    // 地图
    const Plane* planes;
    const ClipNode* clip;
    const EntModel* ents; int nents;
    const Teleport* tele; int ntele;
    const Ladder* ladders; int nladders;
    const int* breaks; int nbreaks;
    int n_doors; int nslot;      // nslot = 门数 + 可打碎物体数
    float start[3];
    // 路线
    const float* route; int nroute;   // n*4 (x y z s)
    const float* starts; int nstarts; // n*12
    const int* cand_off; const int* cand;   // 每个路线点的候选门（CSR）
    const int* portals; int nportals;       // n*4
    const float* resid; int nresid;         // n*6
    const float* rframes; int nrframes;     // n*5
    const int* rroute; int nrroute;
    const int* rstart; int nrstart;
    // 单段特训
    int seg_on; float seg_goal_s, seg_goal_z, seg_bonus, seg_lo_s, seg_hi_s, seg_speed_coef; int seg_stall_frames, seg_max_frames;
    float seg_z_coef; const float* seg_ref_speed; int seg_nref; float seg_window; const float* seg_stops; int seg_nstops; float seg_stop_speed; int seg_chain;  // 窗口模式：目标 = 开局进度 + seg_window，高度要求 = 目标处路线高度 - seg_goal_z
    // 偏离路线
    int off_frames; float off_margin; const float* off_min_z; int off_nmin;
    // 每个玩家的状态
    Player* pl; DoorState* doors; int* act_doors; int* forced_start;
    int n;
};

// ---------------------------------------------------------------- 随机数（splitmix64）
__device__ __forceinline__ u64 rng_next(Player& s) {
    u64 z = ((u64)s.rng_hi << 32 | s.rng_lo) + 0x9E3779B97F4A7C15ull;
    s.rng_lo = (u32)z; s.rng_hi = (u32)(z >> 32);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float rng_u(Player& s) { return (float)(rng_next(s) >> 40) * (1.0f / 16777216.0f); }
__device__ __forceinline__ int rng_int(Player& s, int n) { return (int)(((rng_next(s) >> 32) * (u64)n) >> 32); }

// ---------------------------------------------------------------- 碰撞
struct Trace {
    bool allsolid, startsolid, inopen, inwater;
    float fraction;
    float endpos[3];
    float normal[3];
    float dist;
    int ent;
};

__device__ __forceinline__ void trace_zero(Trace& t) {
    t.allsolid = t.startsolid = t.inopen = t.inwater = false;
    t.fraction = 0; t.dist = 0; t.ent = 0;
    for (int k = 0; k < 3; ++k) { t.endpos[k] = 0; t.normal[k] = 0; }
}

__device__ __forceinline__ float dot3(const float* a, const float* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
__device__ __forceinline__ float len3(const float* v) { return sqrtf(dot3(v, v)); }

__device__ __forceinline__ float plane_dist(const Plane& pl, const float* p) {
    return pl.type < 3 ? p[pl.type] - pl.d : dot3(pl.n, p) - pl.d;
}

__device__ int hull_point_contents(const Ctx& c, int num, const float* p) {
    while (num >= 0) {
        const ClipNode node = c.clip[num];
        num = plane_dist(c.planes[node.plane], p) < 0 ? node.child[1] : node.child[0];
    }
    return num;
}

struct HFrame { int num, side; float frac, p1f, p2f; float p1[3], p2[3]; };

// recursive_hull_check 的迭代版：结构和递归版一一对应（见文件头说明）
__device__ bool recursive_hull_check(const Ctx& c, int head, int num0, float p1f0, float p2f0,
                                     const float* p1in, const float* p2in, Trace& tr) {
    HFrame st[KZ_STACK];
    int sp = 0;
    int num = num0;
    float p1f = p1f0, p2f = p2f0;
    float p1[3] = {p1in[0], p1in[1], p1in[2]}, p2[3] = {p2in[0], p2in[1], p2in[2]};
    while (true) {
        // ---- 往下走到叶子（遇到分割面：先压栈，再进入 side 那一边）
        while (true) {
            if (num < 0) {
                if (num != CONTENTS_SOLID) {
                    tr.allsolid = false;
                    if (num == CONTENTS_EMPTY) tr.inopen = true; else tr.inwater = true;
                } else {
                    tr.startsolid = true;
                }
                break;  // 返回 true
            }
            const ClipNode node = c.clip[num];
            const Plane& pl = c.planes[node.plane];
            float t1 = plane_dist(pl, p1), t2 = plane_dist(pl, p2);
            if (t1 >= 0 && t2 >= 0) { num = node.child[0]; continue; }
            if (t1 < 0 && t2 < 0) { num = node.child[1]; continue; }
            float frac = t1 < 0 ? (t1 + DIST_EPSILON) / (t1 - t2) : (t1 - DIST_EPSILON) / (t1 - t2);
            if (frac < 0) frac = 0;
            if (frac > 1) frac = 1;
            float midf = p1f + (p2f - p1f) * frac;
            float mid[3];
            for (int i = 0; i < 3; ++i) mid[i] = p1[i] + frac * (p2[i] - p1[i]);
            int side = t1 < 0 ? 1 : 0;
            if (sp >= KZ_STACK) { tr.allsolid = true; tr.startsolid = true; return false; }  // 不会发生（栈按地图深度分配）
            HFrame& f = st[sp++];
            f.num = num; f.side = side; f.frac = frac; f.p1f = p1f; f.p2f = p2f;
            for (int i = 0; i < 3; ++i) { f.p1[i] = p1[i]; f.p2[i] = p2[i]; }
            num = node.child[side];
            p2f = midf;
            for (int i = 0; i < 3; ++i) p2[i] = mid[i];
        }
        // ---- 子调用返回 true：回到上一层继续
        bool tail = false;
        while (sp > 0) {
            HFrame& f = st[--sp];
            const ClipNode node = c.clip[f.num];
            const Plane& pl = c.planes[node.plane];
            float frac = f.frac;
            float midf = f.p1f + (f.p2f - f.p1f) * frac;
            float mid[3];
            for (int i = 0; i < 3; ++i) mid[i] = f.p1[i] + frac * (f.p2[i] - f.p1[i]);
            if (hull_point_contents(c, node.child[f.side ^ 1], mid) != CONTENTS_SOLID) {
                // return recursive_hull_check(child[side^1], midf, p2f, mid, p2)：尾调用，结果就是这一层的结果
                num = node.child[f.side ^ 1];
                p1f = midf; p2f = f.p2f;
                for (int i = 0; i < 3; ++i) { p1[i] = mid[i]; p2[i] = f.p2[i]; }
                tail = true;
                break;
            }
            if (tr.allsolid) return false;
            if (!f.side) { for (int i = 0; i < 3; ++i) tr.normal[i] = pl.n[i]; tr.dist = pl.d; }
            else { for (int i = 0; i < 3; ++i) tr.normal[i] = -pl.n[i]; tr.dist = -pl.d; }
            while (hull_point_contents(c, head, mid) == CONTENTS_SOLID) {
                frac -= 0.1f;
                if (frac < 0) {
                    tr.fraction = midf;
                    for (int i = 0; i < 3; ++i) tr.endpos[i] = mid[i];
                    return false;
                }
                midf = f.p1f + (f.p2f - f.p1f) * frac;
                for (int i = 0; i < 3; ++i) mid[i] = f.p1[i] + frac * (f.p2[i] - f.p1[i]);
            }
            tr.fraction = midf;
            for (int i = 0; i < 3; ++i) tr.endpos[i] = mid[i];
            return false;
        }
        if (!tail) return true;
    }
}

struct PM {
    const Ctx* c;
    Player* s;
    DoorState* doors;
    float dt, msec;
    int touched[8];
    int ntouched;
};

__device__ __forceinline__ void ent_offset(const PM& pm, const EntModel& em, float* off) {
    if (em.kind == ENT_DOOR) {
        float pos = pm.doors[em.slot].pos;
        for (int k = 0; k < 3; ++k) off[k] = em.movedir[k] * pos;
    } else {
        off[0] = off[1] = off[2] = 0;
    }
}

// PM_PlayerTrace
__device__ Trace player_trace(const PM& pm, const float* start, const float* end) {
    Trace total;
    trace_zero(total);
    total.fraction = 1;
    total.ent = -1;
    for (int k = 0; k < 3; ++k) total.endpos[k] = end[k];
    const int uh = pm.s->usehull, bh = BSP_HULL[uh];
    const Ctx& c = *pm.c;
    float lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = mnf(start[k], end[k]) + PLAYER_MINS[uh][k] - 1;
        hi[k] = mxf(start[k], end[k]) + PLAYER_MAXS[uh][k] + 1;
    }
    for (int e = 0; e < c.nents; ++e) {
        const EntModel& em = c.ents[e];
        if (e > 0) {
            // 粗筛 1：门移动范围的包围盒（所有线程同一地址）
            if (hi[0] < em.smins[0] || lo[0] > em.smaxs[0] || hi[1] < em.smins[1] || lo[1] > em.smaxs[1] ||
                hi[2] < em.smins[2] || lo[2] > em.smaxs[2]) continue;
        }
        if (em.kind == ENT_BREAK && pm.doors[em.slot].timer <= 0) continue;  // 已经打碎
        float off[3];
        ent_offset(pm, em, off);
        if (e > 0) {  // 原来的粗筛（用本玩家的门位置）
            bool hit = true;
            for (int k = 0; k < 3 && hit; ++k)
                if (hi[k] < em.mins[k] + off[k] || lo[k] > em.maxs[k] + off[k]) hit = false;
            if (!hit) continue;
        }
        float s_l[3], e_l[3];
        for (int k = 0; k < 3; ++k) { s_l[k] = start[k] - off[k]; e_l[k] = end[k] - off[k]; }
        Trace tr;
        trace_zero(tr);
        tr.fraction = 1;
        tr.allsolid = true;
        for (int k = 0; k < 3; ++k) tr.endpos[k] = e_l[k];
        recursive_hull_check(c, em.head[bh], em.head[bh], 0, 1, s_l, e_l, tr);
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

__device__ void add_touched(PM& pm, int ent) {
    if (ent <= 0) return;
    for (int i = 0; i < pm.ntouched; ++i) if (pm.touched[i] == ent) return;
    if (pm.ntouched < 8) pm.touched[pm.ntouched++] = ent;
}

// ---------------------------------------------------------------- pm_shared 移植

__device__ void check_velocity(Player& s) {
    for (int i = 0; i < 3; ++i) {
        if (s.vel[i] > MAX_VELOCITY) s.vel[i] = MAX_VELOCITY;
        else if (s.vel[i] < -MAX_VELOCITY) s.vel[i] = -MAX_VELOCITY;
    }
}

__device__ void categorize_position(PM& pm) {
    Player& s = *pm.s;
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

__device__ int clip_velocity(const float* in, const float* n, float* out, float overbounce) {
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

__device__ int fly_move(PM& pm) {
    Player& s = *pm.s;
    float planes[MAX_CLIP_PLANES][3];
    float primal[3], original[3], newv[3] = {0, 0, 0};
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

        if (numplanes == 1 && s.groundent == -1 && !s.onladder) {
            for (int i = 0; i < numplanes; ++i) {
                if (planes[i][2] > 0.7f) {
                    clip_velocity(original, planes[i], newv, 1);
                    for (int k = 0; k < 3; ++k) original[k] = newv[k];
                } else {
                    clip_velocity(original, planes[i], newv, 1.0f + pm.c->p.bounce * (1 - 1.0f));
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

__device__ void friction(PM& pm) {
    Player& s = *pm.s;
    float speed = len3(s.vel);
    if (speed < 0.1f) return;
    float drop = 0;
    if (s.groundent != -1) {
        float start[3], stop[3];
        start[0] = stop[0] = s.org[0] + s.vel[0] / speed * 16;
        start[1] = stop[1] = s.org[1] + s.vel[1] / speed * 16;
        start[2] = s.org[2] + PLAYER_MINS[s.usehull][2];
        stop[2] = start[2] - 34;
        Trace tr = player_trace(pm, start, stop);
        float fric = tr.fraction == 1.0f ? pm.c->p.friction * pm.c->p.edgefriction : pm.c->p.friction;
        float control = speed < pm.c->p.stopspeed ? pm.c->p.stopspeed : speed;
        drop += control * fric * pm.dt;
    }
    float newspeed = speed - drop;
    if (newspeed < 0) newspeed = 0;
    newspeed /= speed;
    for (int k = 0; k < 3; ++k) s.vel[k] *= newspeed;
}

__device__ void accelerate(Player& s, const float* wishdir, float wishspeed, float accel, float dt) {
    float add = wishspeed - dot3(s.vel, wishdir);
    if (add <= 0) return;
    float acc = accel * dt * wishspeed;
    if (acc > add) acc = add;
    for (int i = 0; i < 3; ++i) s.vel[i] += acc * wishdir[i];
}

__device__ void air_accelerate(Player& s, const float* wishdir, float wishspeed, float accel, float dt) {
    if (wishspeed == 0) return;
    float wishspd = wishspeed > 30.0f ? 30.0f : wishspeed;
    float add = wishspd - dot3(s.vel, wishdir);
    if (add <= 0) return;
    float acc = accel * wishspeed * dt;
    if (acc > add) acc = add;
    for (int i = 0; i < 3; ++i) s.vel[i] += acc * wishdir[i];
}

__device__ void wish(const Params& p, const Player& s, float fm, float sm, float* wishdir, float& wishspeed) {
    float cy = kcos(s.yaw), sy = ksin(s.yaw);
    float wv[3] = {cy * fm + sy * sm, sy * fm - cy * sm, 0};
    wishspeed = sqrtf(wv[0] * wv[0] + wv[1] * wv[1]);
    if (wishspeed > 0) { wishdir[0] = wv[0] / wishspeed; wishdir[1] = wv[1] / wishspeed; }
    else { wishdir[0] = wishdir[1] = 0; }
    wishdir[2] = 0;
    if (wishspeed > p.maxspeed) wishspeed = p.maxspeed;
}

__device__ void walk_move(PM& pm, float fm, float sm) {
    Player& s = *pm.s;
    const Params& P = pm.c->p;
    if (s.fuser2 > 0 && P.slowdown > 0.5f) {
        float r = (100.0f - s.fuser2 * 0.001f * 19.0f) * 0.01f;
        s.vel[0] *= r; s.vel[1] *= r;
    }
    float wishdir[3], wishspeed;
    wish(P, s, fm, sm, wishdir, wishspeed);
    s.vel[2] = 0;
    accelerate(s, wishdir, wishspeed, P.accelerate, pm.dt);
    s.vel[2] = 0;
    if (len3(s.vel) < 1.0f) { s.vel[0] = s.vel[1] = s.vel[2] = 0; return; }

    int oldground = s.groundent;
    float dest[3] = {s.org[0] + s.vel[0] * pm.dt, s.org[1] + s.vel[1] * pm.dt, s.org[2]};
    Trace tr = player_trace(pm, s.org, dest);
    if (tr.fraction == 1) { for (int k = 0; k < 3; ++k) s.org[k] = tr.endpos[k]; return; }
    if (oldground == -1) return;

    float original[3], originalvel[3], down[3], downvel[3];
    for (int k = 0; k < 3; ++k) { original[k] = s.org[k]; originalvel[k] = s.vel[k]; }
    fly_move(pm);
    for (int k = 0; k < 3; ++k) { down[k] = s.org[k]; downvel[k] = s.vel[k]; }
    for (int k = 0; k < 3; ++k) { s.org[k] = original[k]; s.vel[k] = originalvel[k]; }

    for (int k = 0; k < 3; ++k) dest[k] = s.org[k];
    dest[2] += P.stepsize;
    tr = player_trace(pm, s.org, dest);
    if (!tr.startsolid && !tr.allsolid) for (int k = 0; k < 3; ++k) s.org[k] = tr.endpos[k];
    fly_move(pm);
    for (int k = 0; k < 3; ++k) dest[k] = s.org[k];
    dest[2] -= P.stepsize;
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

__device__ void air_move(PM& pm, float fm, float sm) {
    float wishdir[3], wishspeed;
    wish(pm.c->p, *pm.s, fm, sm, wishdir, wishspeed);
    air_accelerate(*pm.s, wishdir, wishspeed, pm.c->p.airaccelerate, pm.dt);
    fly_move(pm);
}

__device__ void prevent_mega_bunny_jumping(const Params& p, Player& s) {
    float maxscaled = BUNNYJUMP_MAX_SPEED_FACTOR * p.maxspeed;
    if (maxscaled <= 0) return;
    float spd = len3(s.vel);
    if (spd <= maxscaled) return;
    float frac = (maxscaled / spd) * 0.8f;
    for (int k = 0; k < 3; ++k) s.vel[k] *= frac;
}

__device__ void jump(PM& pm) {
    Player& s = *pm.s;
    const Params& P = pm.c->p;
    if (s.groundent == -1) { s.oldjump = 1; return; }
    if (s.oldjump) return;
    s.groundent = -1;
    if (P.bhop_cap > 0.5f) prevent_mega_bunny_jumping(P, s);
    s.vel[2] = sqrtf(2.0f * 800.0f * 45.0f);
    if (s.fuser2 > 0 && P.slowdown > 0.5f) s.vel[2] *= (100.0f - s.fuser2 * 0.001f * 19.0f) * 0.01f;
    s.fuser2 = JUMP_FUSER2;
    s.vel[2] -= P.gravity * 0.5f * pm.dt;
    s.oldjump = 1;
}

// ---------------------------------------------------------------- 蹲
#define VEC_VIEW 17.0f
#define VEC_DUCK_VIEW 12.0f
#define TIME_TO_DUCK 0.4f
#define PLAYER_DUCKING_MULTIPLIER 0.333f

__device__ bool test_position_stuck(const PM& pm, const float* org) {
    return player_trace(pm, org, org).startsolid;
}

__device__ void fix_crouch_stuck(PM& pm, int direction) {
    Player& s = *pm.s;
    if (!test_position_stuck(pm, s.org)) return;
    float z0 = s.org[2];
    for (int i = 0; i < 36; ++i) {
        s.org[2] += (float)direction;
        if (!test_position_stuck(pm, s.org)) return;
    }
    s.org[2] = z0;
}

__device__ void unduck(PM& pm) {
    Player& s = *pm.s;
    float neworg[3] = {s.org[0], s.org[1], s.org[2]};
    if (s.groundent != -1) neworg[2] += PLAYER_MINS[1][2] - PLAYER_MINS[0][2];
    if (test_position_stuck(pm, neworg)) return;
    s.usehull = 0;
    if (test_position_stuck(pm, neworg)) { s.usehull = 1; return; }
    s.ducking = 0;
    s.induck = 0;
    s.view_ofs = VEC_VIEW;
    s.ducktime = 0;
    for (int k = 0; k < 3; ++k) s.org[k] = neworg[k];
    categorize_position(pm);
}

__device__ float spline_fraction(float value, float scale) {
    value = scale * value;
    float v2 = value * value;
    return 3 * v2 - 2 * v2 * value;
}

__device__ void duck(PM& pm, bool duck_btn, float& fm, float& sm) {
    Player& s = *pm.s;
    bool pressed = duck_btn && !s.oldduck;
    s.oldduck = duck_btn ? 1 : 0;
    if (!(duck_btn || s.induck || s.ducking)) return;
    if (!duck_btn) {
        if (s.ducking) { fm *= PLAYER_DUCKING_MULTIPLIER; sm *= PLAYER_DUCKING_MULTIPLIER; }
        unduck(pm);
        return;
    }
    if (pressed && !s.ducking) { s.ducktime = 1000; s.induck = 1; }
    if (s.ducking || s.induck) { fm *= PLAYER_DUCKING_MULTIPLIER; sm *= PLAYER_DUCKING_MULTIPLIER; }
    float tm = mxf(0.0f, 1.0f - s.ducktime / 1000.0f);
    if (!s.induck) return;
    if (s.ducktime / 1000.0f <= 1.0f - TIME_TO_DUCK || s.groundent == -1) {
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
        float more = PLAYER_MINS[1][2] - PLAYER_MINS[0][2];
        float frac = spline_fraction(tm, 1.0f / TIME_TO_DUCK);
        s.view_ofs = (VEC_DUCK_VIEW - more) * frac + VEC_VIEW * (1 - frac);
    }
}

// ---------------------------------------------------------------- 梯子
__device__ int ladder_find(const PM& pm) {
    const Player& s = *pm.s;
    const Ctx& c = *pm.c;
    for (int li = 0; li < c.nladders; ++li) {
        const Ladder& L = c.ladders[li];
        bool in = true;
        for (int k = 0; k < 3 && in; ++k)
            if (s.org[k] + PLAYER_MAXS[s.usehull][k] <= L.mins[k] || s.org[k] + PLAYER_MINS[s.usehull][k] >= L.maxs[k]) in = false;
        if (!in) continue;
        int head = L.head[BSP_HULL[s.usehull]];
        if (head >= 0 && hull_point_contents(c, head, s.org) == CONTENTS_EMPTY) continue;
        return li;
    }
    return -1;
}

__device__ void ladder_normal(Player& s, const Ladder& L) {
    float cc[3], d[3];
    for (int k = 0; k < 3; ++k) { cc[k] = 0.5f * (L.mins[k] + L.maxs[k]); d[k] = cc[k] - s.org[k]; }
    float tbest = -1; int ax = -1;
    for (int k = 0; k < 3; ++k) {
        if (s.org[k] >= L.mins[k] && s.org[k] <= L.maxs[k]) continue;
        if (d[k] == 0) continue;
        float face = d[k] > 0 ? L.mins[k] : L.maxs[k];
        float t = (face - s.org[k]) / d[k];
        if (t > tbest) { tbest = t; ax = k; }
    }
    s.ladder_n[0] = s.ladder_n[1] = s.ladder_n[2] = 0;
    if (ax >= 0) s.ladder_n[ax] = d[ax] > 0 ? -1.0f : 1.0f;
}

__device__ void ladder_move(PM& pm, const Ladder& L, float fm, float sm, bool jb) {
    Player& s = *pm.s;
    const Ctx& c = *pm.c;
    ladder_normal(s, L);
    const float* n = s.ladder_n;
    if (n[0] == 0 && n[1] == 0 && n[2] == 0) return;
    float floor_pt[3] = {s.org[0], s.org[1], s.org[2] + PLAYER_MINS[s.usehull][2] - 1};
    bool onfloor = hull_point_contents(c, c.ents[0].head[0], floor_pt) == CONTENTS_SOLID;
    if (jb) {
        for (int k = 0; k < 3; ++k) s.vel[k] = n[k] * 270.0f;
        s.onladder = 0;
        return;
    }
    float spd = mnf(MAX_CLIMB_SPEED, c.p.maxspeed);
    if (s.ducking) spd *= PLAYER_DUCKING_MULTIPLIER;
    float forward = 0, right = 0;
    if (fm < 0) forward -= spd;
    if (fm > 0) forward += spd;
    if (sm < 0) right -= spd;
    if (sm > 0) right += spd;
    if (forward == 0 && right == 0) { s.vel[0] = s.vel[1] = s.vel[2] = 0; return; }
#ifndef KZ_LADDER_PITCH
#define KZ_LADDER_PITCH 0.0f
#endif
    float pit = s.pitch != 0.0f ? s.pitch : (L.pitch != 0.0f ? L.pitch : (float)(KZ_LADDER_PITCH));   // 同 CPU 版 g_ladder_pitch（弧度）
    float cp = kcos(pit), sp = ksin(pit), cy = kcos(s.yaw), sy = ksin(s.yaw);
    float vpn[3] = {cp * cy, cp * sy, -sp}, vr[3] = {sy, -cy, 0};
    float velocity[3];
    for (int k = 0; k < 3; ++k) velocity[k] = vpn[k] * forward + vr[k] * right;
    float perp[3] = {-n[1], n[0], 0};
    float pl = len3(perp);
    if (pl > 0) for (int k = 0; k < 3; ++k) perp[k] /= pl;
    float normal = dot3(velocity, n);
    float lateral[3];
    for (int k = 0; k < 3; ++k) lateral[k] = velocity[k] - n[k] * normal;
    float tmp[3] = {n[1]*perp[2] - n[2]*perp[1], n[2]*perp[0] - n[0]*perp[2], n[0]*perp[1] - n[1]*perp[0]};
    for (int k = 0; k < 3; ++k) s.vel[k] = lateral[k] - tmp[k] * normal;
    if (onfloor && normal > 0) for (int k = 0; k < 3; ++k) s.vel[k] += MAX_CLIMB_SPEED * n[k];
}

__device__ void player_move(PM& pm, float fm, float sm, bool jump_btn, bool duck_btn) {
    Player& s = *pm.s;
    const Params& P = pm.c->p;
    float spd = sqrtf(fm * fm + sm * sm);
    if (spd != 0 && spd > P.maxspeed) { float r = P.maxspeed / spd; fm *= r; sm *= r; }
    if (s.fuser2 > 0) { s.fuser2 -= pm.msec; if (s.fuser2 < 0) s.fuser2 = 0; }
    if (s.ducktime > 0) { s.ducktime -= pm.msec; if (s.ducktime < 0) s.ducktime = 0; }

    categorize_position(pm);
    int lad = pm.c->nladders == 0 ? -1 : ladder_find(pm);
    bool ladder = lad >= 0;
    duck(pm, duck_btn, fm, sm);
    s.onladder = 0;
    if (ladder) {
        s.onladder = 1;
        ladder_move(pm, pm.c->ladders[lad], fm, sm, jump_btn);
        if (s.onladder) {
            if (!jump_btn) s.oldjump = 0;
            check_velocity(s);
            fly_move(pm);
            return;
        }
        s.oldjump = 1;
    }
    s.vel[2] -= P.gravity * 0.5f * pm.dt;
    if (jump_btn && !ladder) jump(pm); else if (!jump_btn) s.oldjump = 0;
    if (s.groundent != -1) { s.vel[2] = 0; friction(pm); }
    check_velocity(s);
    if (s.groundent != -1) walk_move(pm, fm, sm); else air_move(pm, fm, sm);
    categorize_position(pm);
    check_velocity(s);
    s.vel[2] -= P.gravity * 0.5f * pm.dt;
    if (s.groundent != -1) s.vel[2] = 0;
}

// ---------------------------------------------------------------- 门与传送

__device__ void update_doors(const Ctx& c, Player& s, DoorState* doors, int* act, float dt) {
    for (int a = 0; a < s.nact;) {
        int e = act[a];
        const EntModel& em = c.ents[e];
        DoorState& d = doors[em.slot];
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
        if (c.p.door_carry > 0 && d.pos != pos0 && (c.p.door_carry < 1.5f || d.pos < pos0)) {  // door_carry 2 = 只往上托（方块升起推人；下沉时人自己按重力掉）
            if (s.groundent == e) for (int k = 0; k < 3; ++k) s.org[k] += em.movedir[k] * (d.pos - pos0);
        }
        if (d.state == DOOR_BOTTOM) { act[a] = act[s.nact - 1]; s.nact--; }
        else ++a;
    }
}

__device__ void touch_entities(const Ctx& c, Player& s, DoorState* doors, int* act, const PM& pm, bool nosink) {
    for (int t = 0; t < pm.ntouched; ++t) {
        int e = pm.touched[t];
        const EntModel& em = c.ents[e];
        if (em.kind != ENT_DOOR || nosink) continue;
        DoorState& d = doors[em.slot];
        if (d.state == DOOR_BOTTOM) {
            if (c.p.door_delay > 0) { d.state = DOOR_WAIT; d.timer = c.p.door_delay; }
            else d.state = DOOR_GOING;
            if (s.nact < c.n_doors) act[s.nact++] = e;
        }
    }
}

__device__ int check_teleport(const Ctx& c, Player& s) {
    for (int t = 0; t < c.ntele; ++t) {
        const Teleport& tp = c.tele[t];
        bool in = true;
        for (int k = 0; k < 3 && in; ++k)
            if (s.org[k] + PLAYER_MAXS[s.usehull][k] <= tp.mins[k] || s.org[k] + PLAYER_MINS[s.usehull][k] >= tp.maxs[k]) in = false;
        if (!in) continue;
        if (tp.head[0] >= 0 && hull_point_contents(c, tp.head[BSP_HULL[s.usehull]], s.org) != CONTENTS_SOLID) continue;
        s.org[0] = tp.dest[0]; s.org[1] = tp.dest[1]; s.org[2] = tp.dest[2] - PLAYER_MINS[s.usehull][2] + 1;
        s.vel[0] = s.vel[1] = s.vel[2] = 0;
        s.yaw = tp.dest_yaw;
        s.groundent = -1;
        return t + 1;
    }
    return 0;
}

__device__ void game_frame(const Ctx& c, Player& s, DoorState* doors, int* act, float fm, float sm, bool jb, bool db, float msec, int env) {
    float dt = msec * 0.001f;
    update_doors(c, s, doors, act, dt);
    PM pm;
    pm.c = &c; pm.s = &s; pm.doors = doors; pm.dt = dt; pm.msec = msec; pm.ntouched = 0;
    player_move(pm, fm, sm, jb, db);
    s.ground_frames = s.groundent != -1 ? s.ground_frames + 1 : 0;
    touch_entities(c, s, doors, act, pm, env_nosink(c.p, env));
    s.teleported = check_teleport(c, s);
}

__device__ float wrap_angle(float a) {
    while (a > PI_F) a -= 2 * PI_F;
    while (a < -PI_F) a += 2 * PI_F;
    return a;
}

__device__ float angle16(float deg) {
    if (deg >= 360.0f) deg -= 360.0f * (int)(deg / 360.0f);
    int d = ((int)(deg * 65536.0f)) / 360;
    d &= 0xFFFF;
    return d * (360.0f / 65536.0f);
}

__device__ void reset_doors(const Ctx& c, Player& s, DoorState* doors) {
    for (int k = 0; k < c.nslot; ++k) { doors[k].pos = 0; doors[k].state = DOOR_BOTTOM; doors[k].timer = 0; }
    for (int j = 0; j < c.nbreaks; ++j) { int e = c.breaks[j]; doors[c.ents[e].slot].timer = c.ents[e].movedist; }
    s.nact = 0;
}

// ---------------------------------------------------------------- 开枪
__device__ int shot_ray(const Ctx& c, const DoorState* doors, const float* eye, const float* end) {
    float best = 1.0f; int hit = -1;
    for (int e = 0; e < c.nents; ++e) {
        const EntModel& em = c.ents[e];
        if (em.head[0] < 0) continue;
        if (em.kind == ENT_BREAK && doors[em.slot].timer <= 0) continue;
        float off[3] = {0, 0, 0};
        if (em.kind == ENT_DOOR) { float pos = doors[em.slot].pos; for (int k = 0; k < 3; ++k) off[k] = em.movedir[k] * pos; }
        if (e > 0) {
            bool ok = true;
            for (int k = 0; k < 3 && ok; ++k)
                if (mxf(eye[k], end[k]) < em.mins[k] + off[k] || mnf(eye[k], end[k]) > em.maxs[k] + off[k]) ok = false;
            if (!ok) continue;
        }
        float a[3], b[3];
        for (int k = 0; k < 3; ++k) { a[k] = eye[k] - off[k]; b[k] = end[k] - off[k]; }
        Trace tr; trace_zero(tr); tr.fraction = 1; tr.allsolid = true;
        recursive_hull_check(c, em.head[0], em.head[0], 0, 1, a, b, tr);
        if (tr.startsolid) continue;
        if (tr.fraction < best) { best = tr.fraction; hit = e; }
    }
    return hit;
}

__device__ int aim_break(const Ctx& c, Player& s, const DoorState* doors, float maxdist) {
    if (c.nbreaks == 0) return -1;
    const float eye[3] = {s.org[0], s.org[1], s.org[2] + s.view_ofs};
    const float cone = c.p.shot_cone * PI_F / 180.0f, pmax = 85.0f * PI_F / 180.0f;
    for (int j = 0; j < c.nbreaks; ++j) {
        int e = c.breaks[j];
        const EntModel& em = c.ents[e];
        if (doors[em.slot].timer <= 0) continue;
        float pts[2][3];
        float d2 = 0;
        for (int k = 0; k < 3; ++k) {
            float lo = em.mins[k] + 2.0f, hi = em.maxs[k] - 2.0f;
            if (lo > hi) lo = hi = 0.5f * (em.mins[k] + em.maxs[k]);
            float cc = mxf(em.mins[k], mnf(em.maxs[k], eye[k]));
            d2 += (eye[k] - cc) * (eye[k] - cc);
            pts[0][k] = mxf(lo, mnf(hi, eye[k]));
            pts[1][k] = 0.5f * (em.mins[k] + em.maxs[k]);
        }
        if (d2 > maxdist * maxdist) continue;
        for (int qq = 0; qq < 2; ++qq) {
            int q = c.p.real_shot > 0 ? 1 - qq : qq;
            float dx = pts[q][0] - eye[0], dy = pts[q][1] - eye[1], dz = pts[q][2] - eye[2];
            float h = sqrtf(dx * dx + dy * dy), L = sqrtf(h * h + dz * dz);
            if (L < 1.0f) continue;
            if (fabsf(katan2(dz, h)) > pmax) continue;
            if (h > 1.0f && fabsf(wrap_angle(katan2(dy, dx) - s.yaw)) > cone) continue;
            float far = mnf(maxdist, L + 64.0f) / L;
            float end[3] = {eye[0] + dx * far, eye[1] + dy * far, eye[2] + dz * far};
            if (shot_ray(c, doors, eye, end) == e) { for (int k = 0; k < 3; ++k) s.aim_pt[k] = pts[q][k]; return e; }
        }
    }
    return -1;
}

__device__ void handle_attack(const Ctx& c, Player& s, DoorState* doors, bool att, float dt) {
    const Params& P = c.p;
    s.shots = 0;
    if (s.shot_cd > 0) s.shot_cd -= dt;
    s.shot_hit = -1;
    if (att && s.shot_cd <= 0) {   // 12-16：按住开枪 = 冷却到了就再开一枪（同云端、插件）
        int hit = aim_break(c, s, doors, P.shot_range);
        s.shot_hit = hit;
        if (hit >= 0) doors[c.ents[hit].slot].timer -= P.shot_damage;
        if (P.real_shot > 0 && s.shot_hit < 0) { s.att_prev = att ? 1 : 0; return; }
        if (P.real_shot > 0 && P.mouse_sens > 0) {
            const float q = P.mouse_sens * P.mouse_myaw;
            float tgt = katan2(s.aim_pt[1] - s.org[1], s.aim_pt[0] - s.org[0]) * 180.0f / PI_F;
            float d = tgt - angle16(s.cyaw);
            while (d > 180.0f) d -= 360.0f;
            while (d < -180.0f) d += 360.0f;
            int ad = -(int)lroundf(d / q);
            s.mcount += ad;
            s.cyaw = s.cyaw_prev - P.mouse_myaw * ((float)s.mcount * P.mouse_sens);
            s.pending = -ad;
        }
        s.shot_cd = P.shot_cooldown; s.shots = 1;
    }
    s.att_prev = att ? 1 : 0;
}

__device__ __forceinline__ float keyf(float a) { return a > 0.33f ? 1.0f : (a < -0.33f ? -1.0f : 0.0f); }

__device__ void apply_action(const Params& p, Player& s, const float* a, float& fm, float& sm, bool& jb, bool& db) {
    const float max_yaw = p.max_yaw_deg * PI_F / 180.0f;
    float turn = a[0] < -1 ? -1 : (a[0] > 1 ? 1 : a[0]);
    if (p.yaw_jerk > 0 || (p.yaw_lp > 0 && p.yaw_lp < 1)) {
        float deg = turn * p.max_yaw_deg;
        if (p.yaw_lp > 0 && p.yaw_lp < 1) deg = s.prev_turn + p.yaw_lp * (deg - s.prev_turn);
        if (p.yaw_jerk > 0)
            deg = mxf(s.prev_turn - p.yaw_jerk, mnf(s.prev_turn + p.yaw_jerk, deg));
        s.prev_turn = deg;
        turn = deg / p.max_yaw_deg;
    }
    if (p.mouse_sens > 0) {
        if (!s.cyaw_set) { s.cyaw = s.yaw * 180.0f / PI_F; s.cyaw_set = 1; }
        const float q = p.mouse_sens * p.mouse_myaw;
        float want = turn * p.max_yaw_deg + s.yaw_resid;
        int counts = (int)lroundf(want / q);
        s.yaw_resid = want - counts * q;
        s.mcount = -counts + s.pending;
        s.pending = 0;
        float mx = (float)s.mcount * p.mouse_sens;
        s.cyaw_prev = s.cyaw;
        s.cyaw -= p.mouse_myaw * mx;
        s.yaw = wrap_angle(angle16(s.cyaw) * PI_F / 180.0f);
    } else if (p.yaw_quant_deg > 0) {
        float want = turn * p.max_yaw_deg + s.yaw_resid;
        float applied = roundf(want / p.yaw_quant_deg) * p.yaw_quant_deg;
        s.yaw_resid = want - applied;
        s.yaw = wrap_angle(s.yaw + applied * PI_F / 180.0f);
    } else {
        s.yaw = wrap_angle(s.yaw + turn * max_yaw);
    }
    float kf = keyf(a[1]), ks = keyf(a[2]);
    jb = a[3] > 0.0f;
    db = a[4] > 0.0f;
    if (s.jump_lock > 0) { jb = false; s.jump_lock--; }
    bool att = a[5] > 0.0f;
    s.keys = (kf > 0 ? 1 : 0) | (kf < 0 ? 2 : 0) | (ks < 0 ? 4 : 0) | (ks > 0 ? 8 : 0) | (jb ? 16 : 0) | (db ? 32 : 0) | (att ? 64 : 0);
    fm = kf * p.key_speed;
    sm = ks * p.key_speed;
}

// ================================================================ 地图环境

__device__ __forceinline__ const float* RP(const Ctx& c, int j) { return c.route + 4 * j; }

__device__ float route_project(const Ctx& c, Player& s, int back, int fwd) {
    int n = c.nroute;
    int lo = mxi(0, s.route_idx - back), hi = mni(n - 2, s.route_idx + fwd);
    float best_d = 1e30f, best_s = RP(c, s.route_idx)[3];
    int best_j = s.route_idx;
    for (int j = lo; j <= hi; ++j) {
        const float* a = RP(c, j);
        const float* b = RP(c, j + 1);
        float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        float ap[3] = {s.org[0] - a[0], s.org[1] - a[1], s.org[2] - a[2]};
        float l2 = dot3(ab, ab);
        float t = l2 > 0 ? dot3(ap, ab) / l2 : 0;
        t = t < 0 ? 0 : (t > 1 ? 1 : t);
        float q[3] = {a[0] + ab[0] * t - s.org[0], a[1] + ab[1] * t - s.org[1], a[2] + ab[2] * t - s.org[2]};
        float d = dot3(q, q);
        if (d < best_d) { best_d = d; best_j = j; best_s = a[3] + t * (b[3] - a[3]); }
    }
    s.route_idx = best_j;
    return best_s;
}

__device__ void route_point_at(const Ctx& c, int from_idx, float target_s, float* out) {
    int j = from_idx, n = c.nroute;
    while (j < n - 2 && RP(c, j + 1)[3] < target_s) ++j;
    float seg = RP(c, j + 1)[3] - RP(c, j)[3];
    float t = seg > 0 ? (target_s - RP(c, j)[3]) / seg : 0;
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    for (int k = 0; k < 3; ++k) out[k] = RP(c, j)[k] + t * (RP(c, j + 1)[k] - RP(c, j)[k]);
}

__device__ void map_reset_player(const Ctx& c, int i, Player& s, DoorState* doors) {
    u32 rl = s.rng_lo, rh = s.rng_hi;   // 随机数状态不随玩家清零（CPU 的 rng 也是单独存的）
    {
        int* w = (int*)&s;
        for (int k = 0; k < (int)(sizeof(Player) / 4); ++k) w[k] = 0;
    }
    s.rng_lo = rl; s.rng_hi = rh;
    reset_doors(c, s, doors);
    int k = c.forced_start[i];
    if (k < 0 || k >= c.nstarts) k = rng_int(s, c.nstarts);
    const float* st = c.starts + (size_t)k * START_DIM;
    if (k < c.nrstart) s.demo_k = c.rstart[k];
    for (int q = 0; q < 3; ++q) { s.org[q] = st[q]; s.vel[q] = st[3 + q]; }
    s.yaw = st[6];
    s.groundent = st[7] > 0.5f ? 0 : -1;
    s.fuser2 = st[8];
    s.oldjump = (int)st[9];
    s.route_idx = (int)st[10];
    s.view_ofs = 17.0f;
    if (st[11] > 0.5f) {
        s.usehull = 1; s.ducking = 1; s.oldduck = 1; s.view_ofs = 12.0f;
    }
    {   // 开局带门状态（同 kzsim.cpp map_reset_player）
        int* act = c.act_doors + (size_t)i * c.n_doors;
        for (int j = 0; j < 8; ++j) {
            int slot = (int)st[12 + 4 * j];
            if (slot < 0 || slot >= c.n_doors) continue;
            DoorState& d = doors[slot];
            d.pos = st[13 + 4 * j]; d.state = (int)st[14 + 4 * j]; d.timer = st[15 + 4 * j];
            if (d.state != DOOR_BOTTOM)
                for (int e = 0; e < c.nents; ++e)
                    if (c.ents[e].kind == ENT_DOOR && c.ents[e].slot == slot) { if (s.nact < c.n_doors) act[s.nact++] = e; break; }
        }
    }
    s.prog = route_project(c, s, 4, 4);
    s.start_prog = s.best_prog = s.prog;
}

__device__ void map_obs(const Ctx& c, Player& s, DoorState* doors, float* o) {
    float sp = sqrtf(s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1]);
    float va = katan2(s.vel[1], s.vel[0]);
    bool moving = sp > 1.0f;
    float cy = kcos(s.yaw), sy = ksin(s.yaw);
    o[0] = sp / 300.0f;
    o[1] = s.vel[2] / 300.0f;
    o[2] = moving ? kcos(va - s.yaw) : 0.0f;
    o[3] = moving ? ksin(va - s.yaw) : 0.0f;
    o[4] = s.groundent != -1 ? 1.0f : 0.0f;
    o[5] = (float)s.oldjump;
    o[6] = s.fuser2 / JUMP_FUSER2;
    float cap = BUNNYJUMP_MAX_SPEED_FACTOR * c.p.maxspeed;
    float m = (cap - len3(s.vel)) / 10.0f;
    o[7] = m > 3 ? 3 : (m < -3 ? -3 : m);
    o[8] = moving ? wrap_angle(va - s.yaw) / PI_F : 0.0f;
    o[9] = (s.induck && s.groundent != -1) ? 1.0f : 0.5f;
    for (int q = 0; q < 4; ++q) {
        float pt[3];
        route_point_at(c, s.route_idx, s.prog + LOOK[q], pt);
        float dx = pt[0] - s.org[0], dy = pt[1] - s.org[1], dz = pt[2] - s.org[2];
        o[10 + q * 3] = (dx * cy + dy * sy) / 320.0f;
        o[11 + q * 3] = (-dx * sy + dy * cy) / 320.0f;
        o[12 + q * 3] = dz / 100.0f;
    }
    PM pm;
    pm.c = &c; pm.s = &s; pm.doors = doors; pm.dt = 0; pm.msec = 0; pm.ntouched = 0;
    for (int r = 0; r < 8; ++r) {
        float a = s.yaw + r * PI_F / 4;
        float end[3] = {s.org[0] + kcos(a) * 256, s.org[1] + ksin(a) * 256, s.org[2]};
        o[22 + r] = player_trace(pm, s.org, end).fraction;
    }
    int q = 30;
    for (int d = 0; d < 5; ++d) {
        for (int l = 0; l < 3; ++l) {
            float px = s.org[0] + cy * PROBE_D[d] + sy * PROBE_L[l];
            float py = s.org[1] + sy * PROBE_D[d] - cy * PROBE_L[l];
            float a[3] = {px, py, s.org[2]}, b[3] = {px, py, s.org[2] - 128};
            o[q++] = player_trace(pm, a, b).fraction;
        }
    }
    o[45] = (float)s.ducking;
    o[46] = (float)s.induck;
    o[47] = (float)s.oldduck;
    o[48] = mni(s.ground_frames, 300) / 100.0f;
    {
        float best = 1e9f, frac = 0.0f, pdist = 160.0f;
        int c0 = 0, c1 = 0;
        if (s.route_idx >= 0 && s.route_idx < c.nroute) { c0 = c.cand_off[s.route_idx]; c1 = c.cand_off[s.route_idx + 1]; }
        if (c1 > c0)
        for (float ahead = 32; ahead <= 320; ahead += 32) {
            float pt[3];
            route_point_at(c, s.route_idx, s.prog + ahead, pt);
            for (int ci = c0; ci < c1; ++ci) {
                int e = c.cand[ci];
                const EntModel& em = c.ents[e];
                float top = em.maxs[2];
                if (top < s.org[2] - 140 || top > s.org[2] + 60) continue;
                float dx = mxf(mxf(em.mins[0] - pt[0], 0.0f), pt[0] - em.maxs[0]);
                float dy = mxf(mxf(em.mins[1] - pt[1], 0.0f), pt[1] - em.maxs[1]);
                float d = sqrtf(dx * dx + dy * dy);
                if (d < 32 && d + ahead * 0.01f < best) {
                    best = d + ahead * 0.01f;
                    frac = doors[em.slot].pos / em.movedist;
                    float px = mxf(mxf(em.mins[0] - s.org[0], 0.0f), s.org[0] - em.maxs[0]);
                    float py = mxf(mxf(em.mins[1] - s.org[1], 0.0f), s.org[1] - em.maxs[1]);
                    pdist = mnf(160.0f, sqrtf(px * px + py * py));
                }
            }
        }
        o[49] = frac;
        o[50] = 1.0f - pdist / 160.0f;
    }
}

// ---------------------------------------------------------------- 内核

// 和 sim_map_step 相同。obs/term_obs: n*51，rew: n，done: n（uint8），ep_info: n*3（未结束 NaN）
extern "C" __global__ void k_map_step(const Ctx c, const float* __restrict__ act, float* obs, float* rew,
                                      unsigned char* done, float* term_obs, float* ep_info) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    const Params& p = c.p;
    Player s = c.pl[i];
    DoorState* doors = c.doors + (size_t)i * c.nslot;
    int* adoors = c.act_doors + (size_t)i * (c.n_doors > 0 ? c.n_doors : 1);
    const float route_end = RP(c, c.nroute - 1)[3];

    float fm, sm; bool jb, db;
    float ai[ACT_DIM];
    for (int k = 0; k < ACT_DIM; ++k) ai[k] = act[(size_t)i * ACT_DIM + k];
    if (c.nrframes > 0) {
        int nf = c.nrframes;
        int kr = c.rroute[mxi(0, mni(c.nrroute - 1, s.route_idx))];
        if (s.demo_k <= 0 || abs(kr - s.demo_k) > 40) s.demo_k = kr;
        int k = mni(nf - 1, s.demo_k + 1);
        const float* F = c.rframes + (size_t)k * 5;
        float want = F[0] - s.yaw * 180.0f / PI_F;
        while (want > 180.0f) want -= 360.0f;
        while (want < -180.0f) want += 360.0f;
        float cmd = (p.yaw_lp > 0 && p.yaw_lp < 1) ? s.prev_turn + (want - s.prev_turn) / p.yaw_lp : want;
        float base[6] = {mxf(-1.0f, mnf(1.0f, cmd / p.max_yaw_deg)), F[1] * 0.66f, F[2] * 0.66f, F[3], F[4], 0.0f};
        for (int q = 0; q < ACT_DIM; ++q) ai[q] = ai[q] + base[q];
        s.demo_k = k;
    } else if (c.nresid > 0) {
        int j = mxi(0, mni(c.nresid - 1, s.route_idx));
        for (int q = 0; q < ACT_DIM; ++q) ai[q] = ai[q] + c.resid[(size_t)j * 6 + q];
    }
    apply_action(p, s, ai, fm, sm, jb, db);
    float ms = 1000.0f / p.fps;
    if (p.jump_delay_prob > 0 || p.msec_short_prob > 0 || p.msec_long_prob > 0 || p.msec_tail_prob > 0) {
        if (jb != (s.jb_prev != 0) && rng_u(s) < p.jump_delay_prob) {
            jb = s.jb_prev != 0;
            s.keys = (s.keys & ~16) | (jb ? 16 : 0);
        }
        float u = rng_u(s);
        if (u < p.msec_short_prob) ms = 9.0f;
        else if (u < p.msec_short_prob + p.msec_long_prob) ms = 11.0f + floorf(rng_u(s) * fmaxf(1.0f, p.msec_long_span));
        else if (u < p.msec_short_prob + p.msec_long_prob + p.msec_tail_prob) ms = 12.0f + floorf(rng_u(s) * 29.0f);   // 12-15 卡顿长尾 12–40 毫秒
    }
    s.jb_prev = jb ? 1 : 0;
    handle_attack(c, s, doors, (s.keys & 64) != 0, ms * 0.001f);
    if (p.real_shot > 0 && s.shot_hit >= 0) fm = sm = 0.0f;
    game_frame(c, s, doors, adoors, fm, sm, jb, db, ms, i);
    s.frame++;

    int reason = 0;
    float r;
    bool portal = false;
    if (s.teleported) {
        for (int pi = 0; pi < c.nportals; ++pi) {
            const int* pt = c.portals + 4 * pi;
            if (pt[0] == s.teleported - 1 && s.route_idx >= pt[1] && s.route_idx <= pt[2]) {
                s.route_idx = mxi(0, mni(c.nroute - 2, pt[3]));
                s.prog = route_project(c, s, 2, 8);
                if (s.prog > s.best_prog) s.best_prog = s.prog;
                s.stall = 0;
                portal = true;
                break;
            }
        }
    }
    if (s.teleported && !portal) {
        r = -1.0f;
        reason = END_FELL;
    } else {
        float np = route_project(c, s, 6, 12);
        r = (np - s.prog) * 0.01f - p.shot_penalty * s.shots;
        if (p.land_center > 0 && s.ground_frames == 1 && s.groundent > 0) {
            const EntModel& em = c.ents[s.groundent];
            if (em.kind == ENT_DOOR && em.movedist > 0) {
                float hx = (em.maxs[0] - em.mins[0]) * 0.5f + 16.0f, hy = (em.maxs[1] - em.mins[1]) * 0.5f + 16.0f;
                float ox = fabsf(s.org[0] - (em.maxs[0] + em.mins[0]) * 0.5f) / hx;
                float oy = fabsf(s.org[1] - (em.maxs[1] + em.mins[1]) * 0.5f) / hy;
                r += p.land_center * mxf(0.0f, 1.0f - mxf(ox, oy));
            }
        }
        s.prog = np;
        if (c.off_frames > 0 && c.off_nmin > 0) {
            float mz = c.off_min_z[mni(c.off_nmin - 1, s.route_idx)];
            s.low = s.org[2] < mz - c.off_margin ? s.low + 1 : 0;
        }
        if (np > s.best_prog + 1.0f) { s.best_prog = np; s.stall = 0; }
        else if (++s.stall >= (c.seg_on ? c.seg_stall_frames : (int)p.stall_frames)) reason = END_STALL;
        if (c.seg_on && c.seg_speed_coef > 0 && np >= c.seg_lo_s && np <= c.seg_hi_s && c.seg_nref > 0) {
            float ref = c.seg_ref_speed[mni(c.seg_nref - 1, s.route_idx)];
            float sp = sqrtf(s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1]);
            r -= c.seg_speed_coef * mnf(1.0f, fabsf(sp - ref) / 100.0f);
        }
        if (c.seg_on && c.seg_z_coef > 0 && np >= c.seg_lo_s && np <= c.seg_hi_s) {
            float rz = RP(c, mni(c.nroute - 1, s.route_idx))[2];
            r -= c.seg_z_coef * mnf(1.0f, mxf(0.0f, fabsf(s.org[2] - rz) - 8.0f) / 32.0f);
        }
        float seg_gs = c.seg_goal_s, seg_gz = c.seg_goal_z; int seg_need_stop = 0;
        if (c.seg_on && c.seg_window > 0.0f) {
            seg_gs = s.start_prog + c.seg_window;
            if (c.seg_nstops > 0) {  // 停顿点模式：目标 = 开局之后的下一个高手站住点，到了还要站稳（水平速 < seg_stop_speed）
                int a_ = 0, b_ = c.seg_nstops;
                while (a_ < b_) { int m_ = (a_ + b_) >> 1; if (c.seg_stops[m_] <= s.start_prog + 16.0f) a_ = m_ + 1; else b_ = m_; }
                seg_gs = a_ < c.seg_nstops ? c.seg_stops[a_] : 1e30f;
                seg_need_stop = 1;
            }
            int lo_ = 0, hi_ = c.nroute - 1;
            while (lo_ < hi_) { int m_ = (lo_ + hi_) >> 1; if (RP(c, m_)[3] < seg_gs) lo_ = m_ + 1; else hi_ = m_; }
            seg_gz = RP(c, lo_)[2] - c.seg_goal_z;
        }
        if (c.off_frames > 0 && s.low >= c.off_frames) { r = -1.0f; reason = END_FELL; }
        else if (np >= route_end - 16.0f) { r += 5.0f; reason = END_FINISH; }
        else if (c.seg_on && np >= seg_gs && s.org[2] >= seg_gz && (!seg_need_stop || s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1] < c.seg_stop_speed * c.seg_stop_speed)) {
            r += c.seg_bonus;
            if (c.seg_chain && seg_need_stop && seg_gs < 1e29f) { s.start_prog = seg_gs; s.stall = 0; }  // 连跑：到站给奖励，接着练到再下一站（练从自己停下的状态出发）
            else reason = END_GOAL;
        }
        else if (s.frame >= (int)p.episode_frames || (c.seg_on && c.seg_max_frames > 0 && s.frame >= c.seg_max_frames))
            reason = END_TIMEOUT;
    }
    rew[i] = r;
    done[i] = reason ? 1 : 0;
    float* info = ep_info + (size_t)i * EP_INFO;
    if (reason) {
        info[0] = s.start_prog;
        info[1] = mxf(s.prog, s.best_prog);
        info[2] = (float)reason;
        if (term_obs) map_obs(c, s, doors, term_obs + (size_t)i * MAP_OBS_DIM);
        if (p.auto_reset > 0.5f) map_reset_player(c, i, s, doors);
    } else {
        info[0] = info[1] = info[2] = knan();
    }
    map_obs(c, s, doors, obs + (size_t)i * MAP_OBS_DIM);
    c.pl[i] = s;
}

// 重置：idx 为空时全部；否则重置 idx[0..m)（它们的开局用 forced_start）。obs 按玩家号写 n*51
extern "C" __global__ void k_map_reset(const Ctx c, const int* idx, int m, float* obs) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int lim = idx ? m : c.n;
    if (t >= lim) return;
    int i = idx ? idx[t] : t;
    Player s = c.pl[i];
    DoorState* doors = c.doors + (size_t)i * c.nslot;
    map_reset_player(c, i, s, doors);
    if (obs) map_obs(c, s, doors, obs + (size_t)i * MAP_OBS_DIM);
    c.pl[i] = s;
}

// sim_map_observe：设 route_idx（夹到 [0, nroute-2]）、重新投影进度，再算观测
extern "C" __global__ void k_map_observe(const Ctx c, const int* idx, const int* ridx, int m, float* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    int i = idx[t];
    Player s = c.pl[i];
    DoorState* doors = c.doors + (size_t)i * c.nslot;
    s.route_idx = mxi(0, mni(c.nroute - 2, ridx[t]));
    s.prog = route_project(c, s, 4, 4);
    map_obs(c, s, doors, out + (size_t)t * MAP_OBS_DIM);
    c.pl[i] = s;
}

// sim_aim_all
extern "C" __global__ void k_aim_all(const Ctx c, float maxdist, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    Player s = c.pl[i];
    out[i] = aim_break(c, s, c.doors + (size_t)i * c.nslot, maxdist) >= 0 ? 1.0f : 0.0f;
    c.pl[i] = s;   // aim_break 会写 aim_pt（和 CPU 一样）
}

// sim_trace（调试）：out = [fraction, endpos3, normal3, ent, startsolid]
extern "C" __global__ void k_trace(const Ctx c, int i, const float* se, float* out) {
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    Player s = c.pl[i];
    PM pm;
    pm.c = &c; pm.s = &s; pm.doors = c.doors + (size_t)i * c.nslot; pm.dt = 0; pm.msec = 0; pm.ntouched = 0;
    Trace tr = player_trace(pm, se, se + 3);
    out[0] = tr.fraction;
    for (int k = 0; k < 3; ++k) { out[1 + k] = tr.endpos[k]; out[4 + k] = tr.normal[k]; }
    out[7] = (float)tr.ent;
    out[8] = tr.startsolid ? 1.0f : 0.0f;
}

// 每个玩家的随机数种子（CPU：seed * 1000003 + i）
extern "C" __global__ void k_seed(const Ctx c, u32 seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    u64 z = (u64)seed * 1000003ull + (u64)i;
    z = z * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
    c.pl[i].rng_lo = (u32)z; c.pl[i].rng_hi = (u32)(z >> 32);
}

// 结构体大小自检
extern "C" __global__ void k_sizes(int* out) {
    out[0] = sizeof(Player); out[1] = sizeof(EntModel); out[2] = sizeof(Ctx); out[3] = sizeof(Params);
    out[4] = sizeof(Teleport); out[5] = sizeof(Ladder); out[6] = sizeof(DoorState); out[7] = sizeof(Plane); out[8] = sizeof(ClipNode);
}
