// 鼠标过滤器（CS 的 m_filter 1）补偿：kzai_input.exe 用，单独成文件方便离线测试（mfilter_test.cpp）。
//
// m_filter 1 时，游戏每帧实际用的鼠标移动 = (这一帧的 + 上一帧的) / 2，AI 想转的角度会被拖慢、抹平。
// 补偿：记下"已经发出去、游戏还没用上的量" carry（= 累计发出 − 实际转过，闭环实测），
// 下一帧游戏会把 carry 用掉、再用上新发的一半，所以新发 s = 2 × (想转的 − carry)，转完正好到位。
// 某一帧没对齐（卡顿、两次移动落进同一帧）也不会累积：carry 每帧按实际视角重新算。
//
// 自动识别：比较两种假设对"实际转角"的预测误差——没开：这一帧转 = 上一包发的；开了：= 上两包发的平均。
// 误差明显小的那个就是游戏现在的设置（在游戏控制台里临时开关也能跟上，约 1 秒）。
#pragma once
#include <cmath>

struct MFAxis {
    bool valid = false;
    double s1 = 0, s2 = 0;    // 最近两包实际发出的转角（度，已按鼠标计数取整）
    double carry = 0;         // 已发出、游戏还没用上的量（度）
    double target = 0;        // 补偿时：上一步想转到的角度（看这一步还差多少）
    float prev_cur = 0;       // 上一包时游戏里的实际角度
    double eNF = 0, eF = 0;   // 两种假设的预测误差（指数衰减累计）
    double mot = 0;           // 运动量（判断有没有足够的数据）
    void reset() { valid = false; s1 = s2 = 0; carry = 0; target = 0; }
};

static inline double mf_wrap(double d) { while (d > 180) d -= 360; while (d < -180) d += 360; return d; }

struct MFComp {
    MFAxis ax[2];             // 0 = yaw（左右），1 = pitch（上下）
    bool on = false;          // 当前按"过滤器开着"补偿
    bool forced = false;      // --mfilter 0/1 指定了：不自动识别
    int switched = 0;         // 自动识别切换了：1 = 识别为开，-1 = 识别为关（给调用方打印，用完清零）
    // 精确抵消（damp 0）时，发出的量会有一个不衰减的正负交替分量（2,0,2,0…；大角度瞄准后是 ±180 来回），
    // 视角本身没事，但只要有一帧没对齐就会变成大误差。damp > 0：每步少抵消一点让它衰减，少转的部分下一步补回（back）
    // 用真实跑图的 AI 转角离线测试（mfilter_test.cpp）选的：开了过滤器时每帧误差 RMS 0.206° → 0.048°（没开过滤器是 0.027°）
    double damp = 0.1, back = 1.0;

    void reset() { ax[0].reset(); ax[1].reset(); }

    // 每个 AI 包调用一次。cur = 游戏里的实际角度（上一条指令执行完后），want_turn = 这一步想转的角度。
    // 返回这一步该让鼠标转的角度（调用方换算成鼠标计数、取整后，用 sent() 报回实际发出的量）
    double step(int a, float cur, double want_turn) {
        MFAxis &x = ax[a];
        if (x.valid) {
            double applied = (a == 0) ? mf_wrap(cur - x.prev_cur) : (double)(cur - x.prev_cur);
            // 自动识别（只用左右方向的数据，上下转得少）
            if (a == 0) {
                double eNF = applied - x.s1, eF = applied - 0.5 * (x.s1 + x.s2);
                const double k = 0.99;
                x.eNF = k * x.eNF + eNF * eNF; x.eF = k * x.eF + eF * eF;
                x.mot = k * x.mot + x.s1 * x.s1 + x.s2 * x.s2;
                if (!forced && x.mot > 20.0) {  // 有足够的转动（约 1 秒内累计几十度²）
                    int sw = 0;
                    if (!on && x.eF < 0.25 * x.eNF && x.eNF > 0.5) sw = 1;
                    if (on && x.eNF < 0.25 * x.eF && x.eF > 0.5) sw = -1;
                    if (sw) {
                        on = sw > 0; switched = sw;
                        x.eNF = x.eF = x.mot = 0;  // 换了补偿方式，旧的误差统计作废（最近发出的量保留：算"还没用上的量"要用）
                        ax[0].target = ax[1].target = 0; ax[0].valid = ax[1].valid = false;
                        return step(a, cur, want_turn);
                    }
                }
            }
        } else {
            x.target = cur;
        }
        x.prev_cur = cur;
        x.valid = true;
        // 游戏还没用上的量 = 上一帧发出的一半（过滤器的定义）。不用"累计发出 − 实际转过"去积分：
        // 积分在切换/重置的那一刻会带上一个测不出来的固定偏差，之后永远纠正不回来（实测会一直转圈）
        x.carry = on ? 0.5 * x.s1 : 0.0;
        if (!on) return want_turn;
        // 上一步没转够的部分（阻尼造成的）补上；差太多说明视角被游戏改过，不补
        double lag = (a == 0) ? mf_wrap(x.target - cur) : x.target - cur;
        if (std::fabs(lag) > 20.0 || (a == 1 && std::fabs(cur) > 85.0f)) lag = 0;  // 视角被游戏改过 / 俯仰到顶
        double d = want_turn + back * lag;
        x.target = cur + d;
        if (a == 0) x.target = mf_wrap(x.target);
        double s = 2.0 * (d - x.carry) / (1.0 + damp);
        // 限幅：防止异常时发出巨大的移动（开枪瞄准最多转 180°）
        if (s > 360) s = 360; if (s < -360) s = -360;
        return s;
    }
    void sent(int a, double deg) { MFAxis &x = ax[a]; x.s2 = x.s1; x.s1 = deg; }
};
