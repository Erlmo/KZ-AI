// 12-15 游戏画面叠加层：启动器在游戏窗口上盖一层透明、点不到的窗口，用 GDI+ 画字（游戏自带的中央文字不支持中文、也不在正中间）
//   * 完赛成绩卡（正中间，8 秒）：世界记录 用时 + 谁的记录；AI 用时；比世界记录快/慢多少
//   * 实时帧时长抖动（左上角）：最近 10 秒每 0.25 秒一根柱子（这段时间里最长的一帧），10ms 占比、卡顿次数、最长
// 只在游戏窗口在前台、没最小化时显示。直播软件要用“显示器采集”才拍得到（“游戏采集 / 窗口采集”只拍游戏本身）
#pragma once
#include <objidl.h>
#include <gdiplus.h>
#pragma comment(lib, "gdiplus.lib")

struct FinInfo { float ours = 0, wr = 0; wchar_t name[40] = {}, src[32] = {}; DWORD tick = 0; };
static FinInfo g_fin;               // 输入线程写（g_jit_cs 保护），叠加层线程读
static volatile LONG g_ov_jit = 1;  // 1 = 游戏画面上显示抖动

namespace ov {
using namespace Gdiplus;

static HWND g_ow = nullptr;
static Gdiplus::FontFamily *g_cn = nullptr, *g_num = nullptr;

static void round_rect(GraphicsPath &p, float x, float y, float w, float h, float r) {
    p.AddArc(x, y, 2 * r, 2 * r, 180, 90);
    p.AddArc(x + w - 2 * r, y, 2 * r, 2 * r, 270, 90);
    p.AddArc(x + w - 2 * r, y + h - 2 * r, 2 * r, 2 * r, 0, 90);
    p.AddArc(x, y + h - 2 * r, 2 * r, 2 * r, 90, 90);
    p.CloseFigure();
}
// 带描边和阴影的字；align 0 左 1 中 2 右；返回字宽
static float text_w(Graphics &g, const wchar_t *s, FontFamily *ff, float px, int style) {
    GraphicsPath p;
    StringFormat sf(StringFormat::GenericTypographic());
    p.AddString(s, -1, ff, style, px, PointF(0, 0), &sf);
    RectF b; p.GetBounds(&b);
    return b.X + b.Width;
}
static float draw_text(Graphics &g, const wchar_t *s, FontFamily *ff, float px, int style, float x, float y, Color fill, int align = 0,
                       float outline = 0, Color fill2 = Color(0, 0, 0, 0)) {
    StringFormat sf(StringFormat::GenericTypographic());
    float w = text_w(g, s, ff, px, style);
    if (align == 1) x -= w / 2; else if (align == 2) x -= w;
    GraphicsPath p;
    p.AddString(s, -1, ff, style, px, PointF(x, y), &sf);
    {   // 阴影
        GraphicsPath sh;
        sh.AddString(s, -1, ff, style, px, PointF(x + px * 0.04f, y + px * 0.06f), &sf);
        SolidBrush sb(Color(110, 0, 0, 0));
        g.FillPath(&sb, &sh);
    }
    if (outline > 0) { Pen pen(Color(200, 10, 12, 18), outline); pen.SetLineJoin(LineJoinRound); g.DrawPath(&pen, &p); }
    if (fill2.GetA()) {   // 上下渐变
        LinearGradientBrush lb(PointF(0, y), PointF(0, y + px * 1.1f), fill, fill2);
        g.FillPath(&lb, &p);
    } else { SolidBrush b(fill); g.FillPath(&b, &p); }
    return w;
}
static std::wstring fmt_t(float s) {
    wchar_t b[32]; int m = (int)(s / 60);
    swprintf(b, 32, L"%d:%05.2f", m, s - 60.0f * m);
    return b;
}

// 完赛成绩卡：左边世界记录，右边 AI 用时，下面快/慢多少
static void draw_finish(Graphics &g, float W, float H, const FinInfo &f, float alpha) {
    float k = H / 720.0f;
    bool has = f.wr > 0;
    float cw = (has ? 660 : 380) * k, ch = (has ? 290 : 200) * k, x = (W - cw) / 2, y = (H - ch) / 2;
    int A = (int)(alpha * 255);
    auto C = [&](int r, int gg, int b, float a = 1.0f) { return Color((BYTE)(A * a), (BYTE)r, (BYTE)gg, (BYTE)b); };
    GraphicsPath card; round_rect(card, x, y, cw, ch, 20 * k);
    LinearGradientBrush bg(PointF(0, y), PointF(0, y + ch), C(18, 22, 34, 0.88f), C(8, 10, 16, 0.88f));
    g.FillPath(&bg, &card);
    Pen edge(C(214, 170, 74, 0.95f), 2.0f * k); g.DrawPath(&edge, &card);
    float cx = W / 2;
    SolidBrush gl(C(230, 186, 84, 0.9f));
    g.FillRectangle(&gl, cx - 90 * k, y + 16 * k, 180 * k, 2.5f * k);
    draw_text(g, L"完  成", g_cn, 24 * k, FontStyleBold, cx, y + 26 * k, C(240, 210, 130), 1, 3 * k);
    float ty = y + 78 * k;
    if (has) {
        float lx = cx - cw / 4, rx = cx + cw / 4;
        Pen div(C(214, 170, 74, 0.35f), 1.5f * k); g.DrawLine(&div, cx, ty + 4 * k, cx, ty + 120 * k);
        draw_text(g, L"世界记录", g_cn, 20 * k, FontStyleBold, lx, ty, C(206, 180, 120), 1, 3 * k);
        draw_text(g, fmt_t(f.wr).c_str(), g_num, 56 * k, FontStyleBold, lx, ty + 28 * k, C(255, 226, 140), 1, 4 * k, C(220, 150, 40));
        draw_text(g, f.name, g_num, 22 * k, FontStyleBold, lx, ty + 94 * k, C(245, 245, 250), 1, 3 * k);
        if (f.src[0]) draw_text(g, f.src, g_num, 14 * k, FontStyleRegular, lx, ty + 122 * k, C(150, 158, 175), 1, 2 * k);
        draw_text(g, L"AI 用时", g_cn, 20 * k, FontStyleBold, rx, ty, C(150, 204, 240), 1, 3 * k);
        draw_text(g, fmt_t(f.ours).c_str(), g_num, 56 * k, FontStyleBold, rx, ty + 28 * k, C(245, 250, 255), 1, 4 * k, C(150, 200, 240));
        float d = f.ours - f.wr;
        wchar_t b[64];
        if (std::fabs(d) < 0.005f) swprintf(b, 64, L"和世界记录一样");
        else swprintf(b, 64, L"比世界记录%ls %.2f 秒", d < 0 ? L"快" : L"慢", std::fabs(d));
        Color c1 = d <= 0 ? C(130, 255, 160) : C(255, 130, 120), c2 = d <= 0 ? C(40, 200, 90) : C(220, 60, 60);
        draw_text(g, b, g_cn, 34 * k, FontStyleBold, cx, y + ch - 62 * k, c1, 1, 4 * k, c2);
    } else {
        draw_text(g, L"AI 用时", g_cn, 20 * k, FontStyleBold, cx, ty, C(150, 204, 240), 1, 3 * k);
        draw_text(g, fmt_t(f.ours).c_str(), g_num, 56 * k, FontStyleBold, cx, ty + 28 * k, C(245, 250, 255), 1, 4 * k, C(150, 200, 240));
        draw_text(g, L"（没有这张图的世界记录）", g_cn, 15 * k, FontStyleRegular, cx, y + ch - 34 * k, C(150, 158, 175), 1, 2 * k);
    }
}

// 顶部正中实时抖动（左上角是雷达）
static void draw_jit(Graphics &g, float W, float H, const JitPacket *ring, int pos, int nring) {
    // 12-15 只显示实时帧时长（最近 0.25 秒里最长的一帧）
    float k = (std::max)(0.75f, H / 720.0f);
    const JitPacket &last = ring[(pos + nring - 1) % nring];
    unsigned cur = last.maxms;
    Color c = cur <= 11 ? Color(255, 120, 230, 140) : cur <= 20 ? Color(255, 255, 200, 80) : Color(255, 255, 90, 80);
    wchar_t b[32]; swprintf(b, 32, L"%u ms", cur);
    float pw = 150 * k, ph = 38 * k, x = (W - pw) / 2, y = 8 * k;
    GraphicsPath box; round_rect(box, x, y, pw, ph, 9 * k);
    SolidBrush bg(Color(140, 10, 12, 18)); g.FillPath(&bg, &box);
    draw_text(g, L"帧时长", g_cn, 15 * k, FontStyleBold, x + 14 * k, y + 10 * k, Color(255, 200, 206, 220), 0, 2 * k);
    draw_text(g, b, g_num, 22 * k, FontStyleBold, x + pw - 14 * k, y + 5 * k, c, 2, 3 * k);
}

static HWND game_wnd() { return FindWindowA(nullptr, "Counter-Strike"); }

static void render() {
    HWND gw = game_wnd();
    bool show = gw && IsWindowVisible(gw) && !IsIconic(gw);
    if (show) { HWND fg = GetForegroundWindow(); show = fg == gw || fg == g_ow; }
    EnterCriticalSection(&g_jit_cs);
    FinInfo f = g_fin;
    JitPacket ring[40]; memcpy(ring, g_jit_ring, sizeof(ring)); int pos = g_jit_pos;
    DWORD jage = g_jit_tick ? GetTickCount() - g_jit_tick : 0xFFFFFFFF;
    LeaveCriticalSection(&g_jit_cs);
    DWORD fage = f.tick ? GetTickCount() - f.tick : 0xFFFFFFFF;
    bool want_fin = false && fage < 9000, want_jit = g_ov_jit && jage < 2000;   // 12-15 成绩改由游戏自己显示（插件 DHUD），启动器不画
    static DWORD last_jt = 0; static RECT last_r = {}; static bool last_fin = false;
    if (!show || (!want_fin && !want_jit)) { if (IsWindowVisible(g_ow)) ShowWindow(g_ow, SW_HIDE); last_jt = 0; return; }
    RECT cr; GetClientRect(gw, &cr);
    POINT tl = {0, 0}; ClientToScreen(gw, &tl);
    int W = cr.right, H = cr.bottom;
    if (W < 100 || H < 100) return;
    // 只在内容变了才重画（抖动每 0.25 秒一包；成绩卡淡入淡出时每帧画），省 CPU，不跟游戏抢
    RECT nr = {tl.x, tl.y, tl.x + W, tl.y + H};
    bool anim = want_fin && (fage < 300 || fage > 7950);
    if (IsWindowVisible(g_ow) && !anim && want_fin == last_fin && memcmp(&nr, &last_r, sizeof(nr)) == 0 && g_jit_tick == last_jt) return;
    last_jt = g_jit_tick; last_r = nr; last_fin = want_fin;
    BITMAPINFO bi = {}; bi.bmiHeader.biSize = sizeof(bi.bmiHeader); bi.bmiHeader.biWidth = W; bi.bmiHeader.biHeight = -H;
    bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32;
    void *bits = nullptr;
    HDC sdc = GetDC(nullptr), mdc = CreateCompatibleDC(sdc);
    HBITMAP bmp = CreateDIBSection(sdc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    HGDIOBJ old = SelectObject(mdc, bmp);
    {
        Bitmap canvas(W, H, W * 4, PixelFormat32bppPARGB, (BYTE *)bits);
        Graphics g(&canvas);
        g.SetSmoothingMode(SmoothingModeAntiAlias);
        g.SetCompositingQuality(CompositingQualityHighQuality);
        g.SetPixelOffsetMode(PixelOffsetModeHalf);
        g.Clear(Color(0, 0, 0, 0));
        if (want_jit) draw_jit(g, (float)W, (float)H, ring, pos, 40);
        if (want_fin) {
            float a = fage < 250 ? fage / 250.0f : fage > 8000 ? (std::max)(0.0f, 1.0f - (fage - 8000) / 1000.0f) : 1.0f;
            draw_finish(g, (float)W, (float)H, f, a);
        }
    }
    POINT src = {0, 0}; SIZE sz = {W, H};
    BLENDFUNCTION bf = {AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
    UpdateLayeredWindow(g_ow, sdc, &tl, &sz, mdc, &src, 0, &bf, ULW_ALPHA);
    SelectObject(mdc, old); DeleteObject(bmp); DeleteDC(mdc); ReleaseDC(nullptr, sdc);
    if (!IsWindowVisible(g_ow)) ShowWindow(g_ow, SW_SHOWNOACTIVATE);
    SetWindowPos(g_ow, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
}

static LRESULT CALLBACK ov_proc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCHITTEST) return HTTRANSPARENT;
    return DefWindowProcW(h, m, w, l);
}
static DWORD WINAPI ov_thread(LPVOID) {
    ULONG_PTR tok; GdiplusStartupInput si; GdiplusStartup(&tok, &si, nullptr);
    g_cn = new FontFamily(L"Microsoft YaHei UI");
    if (!g_cn->IsAvailable()) { delete g_cn; g_cn = new FontFamily(L"Microsoft YaHei"); }
    g_num = new FontFamily(L"Bahnschrift");
    if (!g_num->IsAvailable()) { delete g_num; g_num = new FontFamily(L"Microsoft YaHei UI"); }
    WNDCLASSW wc = {}; wc.lpfnWndProc = ov_proc; wc.hInstance = GetModuleHandleW(nullptr); wc.lpszClassName = L"KZAIOverlay";
    RegisterClassW(&wc);
    g_ow = CreateWindowExW(WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, L"KZAIOverlay", L"",
                           WS_POPUP, 0, 0, 10, 10, nullptr, nullptr, wc.hInstance, nullptr);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);   // 画图让着游戏
    while (!g_quit) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
        render();
        Sleep(50);   // 20 次/秒刷新（位置跟着游戏窗口、柱子实时动）
    }
    DestroyWindow(g_ow);
    delete g_cn; delete g_num;
    GdiplusShutdown(tok);
    return 0;
}
}  // namespace ov
