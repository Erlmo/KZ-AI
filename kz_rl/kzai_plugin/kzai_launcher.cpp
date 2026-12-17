// KZ AI 启动器（C++ 窗口版，12-14）：原来的 kzai_launcher.pyw（选图、启动/关闭游戏）+ kzai_input.exe（AI 按键鼠标）合成一个程序。
// 只在本机单机里用，别开着上网络服务器。
//
// 窗口线程：界面（选图、窗口大小、启动/关闭游戏、日志）。
// 输入线程（高优先级）：收插件每帧的 UDP 包（127.0.0.1:27999），用 SendInput 按键（按 config.cfg 的绑定）、移动鼠标（按灵敏度换算）；
//   低级键盘钩子抓 F1–F7 热键发给插件（127.0.0.1:27998）；AI 跑图时拦掉真人鼠标移动；游戏窗口输入法切英文。
//   逻辑和 kzai_input.cpp 一致（去掉了 ffmpeg 录屏：现在用 CS 内置 demo 录像）。

#define WIN32_LEAN_AND_MEAN
#define UNICODE
#define _UNICODE
#include <winsock2.h>
#include <windows.h>
#include <commctrl.h>
#include <imm.h>
#include <mmsystem.h>
#include <shellapi.h>
#include <tlhelp32.h>
#ifndef IMC_GETOPENSTATUS
#define IMC_GETOPENSTATUS 0x0005
#define IMC_SETOPENSTATUS 0x0006
#endif
#pragma comment(lib, "imm32.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "winmm.lib")
#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "comctl32.lib")
#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "mfilter_comp.h"
#include <random>
#include "kzai_brain.h"
static volatile LONG g_shadow_on = 0, g_drive_mode = 0, g_drive_cmd = 0;   // 读内存大脑（见下面 shadow_thread）
#pragma comment(lib, "psapi.lib")

// ================================================================ 路径和地图
// 游戏目录：优先读启动器同目录的 kzai_launcher.ini（一行：cs_dir=D:\Games\Counter-Strike 1.6），
// 其次环境变量 KZAI_CS_DIR，都没有就用默认 D:\Games\Counter-Strike 1.6
static std::wstring default_cs_dir() {
    wchar_t exe[MAX_PATH] = {0};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring ini(exe);
    size_t sl = ini.find_last_of(L"\\/");
    ini = (sl == std::wstring::npos ? L"" : ini.substr(0, sl + 1)) + L"kzai_launcher.ini";
    std::ifstream f(ini);
    std::string line;
    while (f && std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("cs_dir=", 0) == 0 && line.size() > 7) {
            std::string v = line.substr(7);
            int n = MultiByteToWideChar(CP_UTF8, 0, v.data(), (int)v.size(), nullptr, 0);
            std::wstring w(n, 0);
            MultiByteToWideChar(CP_UTF8, 0, v.data(), (int)v.size(), &w[0], n);
            while (!w.empty() && (w.back() == L'\\' || w.back() == L'/' || w.back() == L' ')) w.pop_back();
            if (!w.empty()) return w;
        }
    }
    wchar_t env[MAX_PATH] = {0};
    if (GetEnvironmentVariableW(L"KZAI_CS_DIR", env, MAX_PATH) > 0) return env;
    return L"D:\\Games\\Counter-Strike 1.6";
}
static const std::wstring CS = default_cs_dir();
static const std::wstring CS_EXE = L"cstrike.exe";
static std::wstring ADDON = CS + L"\\cstrike\\addons\\kzai";
static std::wstring KZ;      // 本程序所在目录（kz_rl）
static std::wstring BUILD;   // kz_rl\kzai_plugin\build

static std::wstring u8w(const std::string &s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}
static std::string w2u8(const std::wstring &w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}
static bool exists(const std::wstring &p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

static const std::map<std::wstring, std::wstring> NAMES = {
    {L"hb_promax", L"hb_promax（攀岩入门，短图）"}, {L"j2s_4tunnels", L"j2s_4tunnels（四隧道，梯子）"},
    {L"cg_arizonabhop", L"cg_arizonabhop（亚利桑那连跳）"}, {L"bkz_goldbhop", L"bkz_goldbhop（金色连跳）"},
    {L"cg_coldbhop_v2", L"cg_coldbhop_v2（雪地）"}, {L"cd_bhop", L"cd_bhop（结尾要蹲跳）"},
    {L"kzbr_underground", L"kzbr_underground（地下，要打玻璃）"}, {L"bkz_volcanobhop", L"bkz_volcanobhop（火山）"},
    {L"cg_beginner", L"cg_beginner（攀岩）"}, {L"dyd_bhop", L"dyd_bhop（升降台）"},
    {L"mojito_xiaoheifenbhop", L"mojito_xiaoheifenbhop（莫吉托，7 段接力）"},
    {L"kzray_rocky-bhop", L"kzray_rocky-bhop（岩石，10 段接力，方块要沉）"}};
static const wchar_t *SIZES[] = {L"1280x720", L"1600x900", L"1920x1080", L"1024x768"};

static std::vector<std::wstring> list_dir(const std::wstring &dir, const std::wstring &pat) {
    std::vector<std::wstring> out;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\" + pat).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do { if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) out.push_back(fd.cFileName); } while (FindNextFileW(h, &fd));
    FindClose(h);
    return out;
}
static std::wstring lower(std::wstring s) { for (auto &c : s) c = towlower(c); return s; }
static std::set<std::wstring> all_maps() {
    std::set<std::wstring> m;
    for (auto d : {CS + L"\\cstrike\\maps", CS + L"\\cstrike_downloads\\maps"})
        for (auto &f : list_dir(d, L"*.bsp"))
            if (f.size() > 4 && lower(f.substr(f.size() - 4)) == L".bsp") m.insert(f.substr(0, f.size() - 4));
    return m;
}
static std::vector<std::wstring> ai_maps() {
    auto have = all_maps();
    std::vector<std::wstring> out;
    for (auto &f : list_dir(ADDON, L"route_*.bin")) {
        std::wstring m = f.substr(6, f.size() - 10);
        if (have.count(m)) out.push_back(m);
    }
    std::sort(out.begin(), out.end());
    return out;
}
static std::wstring first_line(const std::wstring &p) {
    std::ifstream f(p, std::ios::binary);
    std::string s;
    std::getline(f, s);
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) s = s.substr(3);
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return u8w(s);
}
static std::wstring model_info(const std::wstring &m) {
    if (exists(ADDON + L"\\policy_" + m + L".bin")) {
        std::wstring p = ADDON + L"\\model_" + m + L".txt";
        return exists(p) ? L"模型：" + first_line(p) : L"专用模型 policy_" + m + L".bin";
    }
    std::wstring p = ADDON + L"\\model.txt";
    return exists(p) ? L"模型：" + first_line(p) : L"模型：policy.bin";
}
static bool proc_running(const wchar_t *exe) {
    HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (s == INVALID_HANDLE_VALUE) return false;
    PROCESSENTRY32W e = {sizeof(e)};
    bool found = false;
    for (BOOL ok = Process32FirstW(s, &e); ok; ok = Process32NextW(s, &e))
        if (!_wcsicmp(e.szExeFile, exe)) { found = true; break; }
    CloseHandle(s);
    return found;
}
static int kill_proc(const wchar_t *exe) {
    HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (s == INVALID_HANDLE_VALUE) return 0;
    PROCESSENTRY32W e = {sizeof(e)};
    int n = 0;
    for (BOOL ok = Process32FirstW(s, &e); ok; ok = Process32NextW(s, &e))
        if (!_wcsicmp(e.szExeFile, exe)) {
            HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, e.th32ProcessID);
            if (h) { if (TerminateProcess(h, 1)) ++n; CloseHandle(h); }
        }
    CloseHandle(s);
    return n;
}
// 12-14 读游戏内存里客户端的 fps_max（只读，确认启动参数生效）。NextClient hw.dll：cvar_t fps_max 在模块基址 + 0x149CE8
// （IDA 里 0x1E49CE8，映像基址 0x1D00000）：{char *name; char *string; int flags; float value; next}。名字不是 fps_max 就当读不到（游戏更新了）
static bool read_fps_max(float &val) {
    DWORD pid = 0;
    HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (s == INVALID_HANDLE_VALUE) return false;
    PROCESSENTRY32W e = {sizeof(e)};
    for (BOOL ok = Process32FirstW(s, &e); ok; ok = Process32NextW(s, &e))
        if (!_wcsicmp(e.szExeFile, L"cstrike.exe")) { pid = e.th32ProcessID; break; }
    CloseHandle(s);
    if (!pid) return false;
    uintptr_t base = 0;
    s = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid);
    if (s == INVALID_HANDLE_VALUE) return false;
    MODULEENTRY32W me = {sizeof(me)};
    for (BOOL ok = Module32FirstW(s, &me); ok; ok = Module32NextW(s, &me))
        if (!_wcsicmp(me.szModule, L"hw.dll")) { base = (uintptr_t)me.modBaseAddr; break; }
    CloseHandle(s);
    if (!base) return false;
    HANDLE h = OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return false;
    unsigned int cv[5] = {}; char name[16] = {}; SIZE_T n = 0;
    bool ok = ReadProcessMemory(h, (LPCVOID)(base + 0x149CE8), cv, sizeof(cv), &n) && n == sizeof(cv) &&
              ReadProcessMemory(h, (LPCVOID)(uintptr_t)cv[0], name, sizeof(name) - 1, &n) && !strcmp(name, "fps_max");
    CloseHandle(h);
    if (ok) memcpy(&val, &cv[3], 4);
    return ok;
}
static bool game_running() { return proc_running(L"cstrike.exe") || proc_running(L"hl.exe"); }

// ================================================================ 日志（输入线程 → 窗口）
static HWND g_wnd = nullptr;
#define WM_APP_LOG (WM_APP + 1)
#define WM_APP_AI (WM_APP + 2)
static void logf(const char *fmt, ...) {
    char buf[1024];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
    SYSTEMTIME t; GetLocalTime(&t);
    char line[1100];
    snprintf(line, sizeof(line), "[%02d:%02d:%02d] %s", t.wHour, t.wMinute, t.wSecond, buf);
    // 12-14：日志同时追加写到 启动器目录\memread\launcher_log.txt（重开启动器不丢；带日期）
    {
        static CRITICAL_SECTION cs; static bool init = false;
        if (!init) { InitializeCriticalSection(&cs); init = true; }
        EnterCriticalSection(&cs);
        wchar_t exe[MAX_PATH]; DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
        std::wstring dir(exe, n); dir = dir.substr(0, dir.find_last_of(L"\\/"));
        CreateDirectoryW((dir + L"\\memread").c_str(), nullptr);
        if (FILE *lf = _wfopen((dir + L"\\memread\\launcher_log.txt").c_str(), L"ab")) {
            fprintf(lf, "%04d-%02d-%02d %s\r\n", t.wYear, t.wMonth, t.wDay, line);
            fclose(lf);
        }
        LeaveCriticalSection(&cs);
    }
    auto *w = new std::wstring(u8w(line));
    if (!g_wnd || !PostMessageW(g_wnd, WM_APP_LOG, 0, (LPARAM)w)) delete w;
}

// ================================================================ 输入部分（同 kzai_input.cpp）
#pragma pack(push, 1)
struct ExtPacket {
    char magic[4];
    unsigned int seq;
    unsigned char active, keys, status, pad;
    float cur_yaw, cur_pitch, want_yaw, want_pitch, progress, speed, time;
};
#pragma pack(pop)
#pragma pack(push, 1)
struct JitPacket {   // 12-15 插件每秒发一次的帧时长抖动（同 kzai_ext.inc）
    char magic[4];
    unsigned int n, c9, c10, c11, c12_20, c21, maxms;
    unsigned int run_n, run_hitch, run_max;
    unsigned char ai;
};
#pragma pack(pop)
#pragma pack(push, 1)
struct FinPacket {   // 12-15 AI 跑完：用时 + 世界记录（插件发，启动器在游戏画面正中间显示）
    char magic[4];   // "KZF1"
    float ours, wr;  // 秒；wr 0 = 没有记录
    char name[32], src[24];
};
#pragma pack(pop)
// 最近 10 秒（40 个包，每 0.25 秒一个）+ 这次开游戏以来的累计；输入线程写，界面线程每秒读一次
static CRITICAL_SECTION g_jit_cs;
static JitPacket g_jit_ring[40] = {};
static int g_jit_pos = 0;
static unsigned long long g_jit_tot_n = 0, g_jit_tot_hitch = 0;
static unsigned int g_jit_tot_max = 0;
static DWORD g_jit_tick = 0;
static JitPacket g_jit_last = {};

static volatile bool g_quit = false;
#include "kzai_overlay.h"

static MFComp g_mf;
static int g_mfilter_cfg = -1;
static float g_sens = 2.5f, g_myaw = 0.022f, g_mpitch = 0.022f;
#define NKEY 7
static WORD g_sc[NKEY];
static const char *ACT_NAME[NKEY] = {"+forward", "+back", "+moveleft", "+moveright", "+jump", "+duck", "+use"};
static const char *DEF_KEY[NKEY] = {"w", "s", "a", "d", "space", "ctrl", "e"};
static bool g_held[NKEY];
static volatile bool g_framelog = false;   // 窗口上的"逐帧记录"勾选（按 F1 时告诉插件）
static volatile bool g_fallcont = true;    // "掉下去从刷新点接着跑"勾选（按 F1 和切换时告诉插件 cont 1/0；插件默认关）
static volatile LONG g_cont_dirty = 1;     // 勾选变了：输入线程发一次
// 12-15 用户定：帧时长固定交给游戏，fps_max 99.4 直接写在游戏配置（cstrike\userconfig.cfg）里；
// 不再有"帧时长"选项，插件不再改每条指令的时长，启动器也不再用启动参数 / lservercfgfile 塞 fps_max
static const char *GAME_FPS = "99.4";
static float g_smooth = 0.5f;               // 鼠标平滑系数（1 = 不平滑）
static volatile LONG g_input_ok = 0;        // 输入线程是否在工作（端口绑定成功）

static WORD key_scancode(std::string k) {
    for (auto &c : k) c = (char)tolower((unsigned char)c);
    static const std::map<std::string, WORD> named = {
        {"space", 0x39}, {"ctrl", 0x1D}, {"shift", 0x2A}, {"alt", 0x38}, {"tab", 0x0F}, {"capslock", 0x3A},
        {"enter", 0x1C}, {"backspace", 0x0E}, {"semicolon", 0x27}, {"'", 0x28}, {",", 0x33}, {".", 0x34}, {"/", 0x35}};
    auto it = named.find(k);
    if (it != named.end()) return it->second;
    if (k.size() == 1) {
        SHORT vk = VkKeyScanA(k[0]);
        if (vk != -1) return (WORD)MapVirtualKeyA(vk & 0xFF, MAPVK_VK_TO_VSC);
    }
    return 0;
}
static std::string unquote(std::string s) {
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') return s.substr(1, s.size() - 2);
    return s;
}
static void read_config(const std::wstring &dir) {
    std::string keys[NKEY];
    for (const wchar_t *fn : {L"config.cfg", L"userconfig.cfg"}) {
        std::ifstream f(dir + L"\\" + fn);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::string a, b, c;
            ss >> a >> b >> c;
            a = unquote(a); b = unquote(b); c = unquote(c);
            if (a == "sensitivity" && !b.empty()) g_sens = (float)atof(b.c_str());
            else if (a == "m_yaw" && !b.empty()) g_myaw = (float)atof(b.c_str());
            else if (a == "m_pitch" && !b.empty()) g_mpitch = (float)atof(b.c_str());
            else if (a == "m_filter" && !b.empty()) g_mfilter_cfg = atof(b.c_str()) != 0 ? 1 : 0;
            else if (a == "bind")
                for (int i = 0; i < NKEY; ++i)
                    if (c == ACT_NAME[i] && key_scancode(b) && keys[i].empty()) keys[i] = b;
        }
    }
    std::string desc;
    for (int i = 0; i < NKEY; ++i) {
        g_sc[i] = keys[i].empty() ? 0 : key_scancode(keys[i]);
        if (!g_sc[i]) g_sc[i] = key_scancode(DEF_KEY[i]);
        // 蹲绑在 Ctrl/Shift/Alt 上时和空格一起按会变组合键（Ctrl+空格还会切输入法），改用 "]"（插件开跑时会 bind "]" "+duck"）
        if (i == 5 && (g_sc[i] == 0x1D || g_sc[i] == 0x2A || g_sc[i] == 0x38)) g_sc[i] = 0x1B;
        desc += std::string(i ? "  " : "") + (ACT_NAME[i] + 1) + "=" + ((i == 5 && g_sc[i] == 0x1B) ? "]" : (keys[i].empty() ? DEF_KEY[i] : keys[i]));
    }
    logf("按键绑定：%s", desc.c_str());
    logf("灵敏度 %.3f  m_yaw %.4f  m_pitch %.4f；鼠标过滤器 m_filter：%s（跑图时按实际转角自动识别）",
         g_sens, g_myaw, g_mpitch, g_mfilter_cfg < 0 ? "没写" : (g_mfilter_cfg ? "开" : "关"));
}
static void send_key(int i, bool down) {
    INPUT in = {};
    in.type = INPUT_KEYBOARD;
    in.ki.wScan = g_sc[i];
    in.ki.dwFlags = KEYEVENTF_SCANCODE | (down ? 0 : KEYEVENTF_KEYUP);
    SendInput(1, &in, sizeof(in));
    g_held[i] = down;
}
static bool g_mouse1 = false;
static void send_mouse1(bool down) {
    INPUT in = {};
    in.type = INPUT_MOUSE;
    in.mi.dwFlags = down ? MOUSEEVENTF_LEFTDOWN : MOUSEEVENTF_LEFTUP;
    SendInput(1, &in, sizeof(in));
    g_mouse1 = down;
}
static void release_all() {
    for (int i = 0; i < NKEY; ++i) if (g_held[i]) send_key(i, false);
    if (g_mouse1) send_mouse1(false);
}
static void move_mouse(int dx, int dy) {
    if (!dx && !dy) return;
    INPUT in = {};
    in.type = INPUT_MOUSE;
    in.mi.dx = dx; in.mi.dy = dy;
    in.mi.dwFlags = MOUSEEVENTF_MOVE;
    SendInput(1, &in, sizeof(in));
}
// 中文输入法会拦截发给游戏的按键（和崩溃有关）：游戏窗口在前台时把它的输入法切到英文模式
static DWORD g_ime_check = 0;
static bool g_us_cleaned = false;
static void ime_off(HWND h) {
    DWORD tid = GetWindowThreadProcessId(h, nullptr);
    HKL cur = GetKeyboardLayout(tid);
    if (!g_us_cleaned) {
        g_us_cleaned = true;
        HKL list[32]; int n = GetKeyboardLayoutList(32, list);
        HKL us = nullptr, zh = nullptr;
        for (int i = 0; i < n; ++i) {
            if (LOWORD((UINT_PTR)list[i]) == 0x0409) us = list[i];
            if (LOWORD((UINT_PTR)list[i]) == 0x0804) zh = list[i];
        }
        if (us && zh) {
            HKEY k; bool user_has_us = false;
            if (RegOpenKeyExA(HKEY_CURRENT_USER, "Keyboard Layout\\Preload", 0, KEY_READ, &k) == ERROR_SUCCESS) {
                char v[32]; DWORD sz;
                for (DWORD i = 0;; ++i) {
                    char nm[16]; DWORD nl = sizeof(nm); sz = sizeof(v);
                    if (RegEnumValueA(k, i, nm, &nl, nullptr, nullptr, (BYTE *)v, &sz) != ERROR_SUCCESS) break;
                    if (strstr(v, "0409")) user_has_us = true;
                }
                RegCloseKey(k);
            }
            if (!user_has_us) {
                if (cur == us) { PostMessageA(h, WM_INPUTLANGCHANGEREQUEST, 0, (LPARAM)zh); Sleep(100); }
                UnloadKeyboardLayout(us);
                logf("已移除英文键盘（ENG），游戏窗口改用中文输入法的英文模式");
            }
        }
    }
    if (GetTickCount() - g_ime_check < 500) return;
    g_ime_check = GetTickCount();
    HWND ime = ImmGetDefaultIMEWnd(h);
    if (!ime) return;
    DWORD_PTR open = 0;
    if (SendMessageTimeoutA(ime, WM_IME_CONTROL, IMC_GETOPENSTATUS, 0, SMTO_ABORTIFHUNG, 50, &open) && open) {
        SendMessageTimeoutA(ime, WM_IME_CONTROL, IMC_SETOPENSTATUS, 0, SMTO_ABORTIFHUNG, 50, nullptr);
        logf("已把游戏窗口的输入法切到英文模式（避开中文输入法）");
    }
}
static bool cs_in_front() {
    char title[256] = {};
    GetWindowTextA(GetForegroundWindow(), title, sizeof(title));
    return strstr(title, "Counter-Strike") != nullptr;
}
static bool game_foreground() {
    HWND h = GetForegroundWindow();
    char title[256] = {};
    GetWindowTextA(h, title, sizeof(title));
    bool cs = strstr(title, "Counter-Strike") != nullptr;
    if (cs) ime_off(h);
    return cs;
}
// 热键：全屏时客户端会拦截键盘，改用低级键盘钩子（每次出现新游戏窗口都重装，排在游戏前面）
static HHOOK g_hook = nullptr, g_mhook = nullptr;
#define NHOT 7
static volatile LONG g_hot[NHOT];  // F1 F2 （空） F4 F6 F7 F3
// 12-15：暂停 / 继续改成 F3（第 7 个）；第 3 个位置空着（0 = 没有键），F5 不再是热键、还给游戏
static const DWORD HOTKEY[NHOT] = {VK_F1, VK_F2, 0, VK_F4, VK_F6, VK_F7, VK_F3};
static LRESULT CALLBACK ll_kb(int code, WPARAM wp, LPARAM lp) {
    if (code == HC_ACTION) {
        auto *k = (KBDLLHOOKSTRUCT *)lp;
        for (int i = 0; i < NHOT; ++i) {
            if (k->vkCode != HOTKEY[i]) continue;
            if (wp == WM_KEYDOWN || wp == WM_SYSKEYDOWN) InterlockedIncrement(&g_hot[i]);
            if (cs_in_front()) return 1;  // 游戏里 F1/F2 绑了 autobuy/rebuy：游戏在前台时吞掉
        }
    }
    return CallNextHookEx(g_hook, code, wp, lp);
}
// AI 跑图期间拦掉真人鼠标移动（左右键、滚轮照常）；SendInput 发的带"注入"标记，不拦
static volatile LONG g_ai_running = 0;
static volatile DWORD g_ai_last = 0;
static LRESULT CALLBACK ll_mouse(int code, WPARAM wp, LPARAM lp) {
    if (code == HC_ACTION && wp == WM_MOUSEMOVE && g_ai_running && GetTickCount() - g_ai_last < 500) {
        auto *m = (MSLLHOOKSTRUCT *)lp;
        if (!(m->flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED)) && cs_in_front()) return 1;
    }
    return CallNextHookEx(g_mhook, code, wp, lp);
}
static void install_hook() {
    if (g_hook) UnhookWindowsHookEx(g_hook);
    g_hook = SetWindowsHookExW(WH_KEYBOARD_LL, ll_kb, GetModuleHandleW(nullptr), 0);
    if (g_mhook) UnhookWindowsHookEx(g_mhook);
    g_mhook = SetWindowsHookExW(WH_MOUSE_LL, ll_mouse, GetModuleHandleW(nullptr), 0);
}

static DWORD WINAPI input_thread(LPVOID) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    read_config(CS + L"\\cstrike");
    g_mf.on = g_mfilter_cfg == 1;
    WSADATA w; WSAStartup(MAKEWORD(2, 2), &w);
    SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    sockaddr_in me = {}; me.sin_family = AF_INET; me.sin_port = htons(27999); me.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int tries = 0; bind(s, (sockaddr *)&me, sizeof(me)); ++tries) {
        if (tries == 0 && kill_proc(L"kzai_input.exe")) { logf("关掉了还开着的旧版 kzai_input.exe"); Sleep(500); continue; }
        logf("端口 27999 被占用（是不是已经开了一个启动器？），AI 按键不可用");
        closesocket(s);
        return 1;
    }
    InterlockedExchange(&g_input_ok, 1);
    sockaddr_in plug = {}; plug.sin_family = AF_INET; plug.sin_port = htons(27998); plug.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    auto tell = [&](const char *m) { sendto(s, m, (int)strlen(m), 0, (sockaddr *)&plug, sizeof(plug)); };
    logf("AI 按键鼠标已就绪：进游戏、活着（不要观战），切回游戏窗口按 F1。AI 跑图时手动移动鼠标会被拦掉，左右键照常能用");

    float sm_yaw = 0, sm_pitch = 0;
    unsigned int last_seq_smooth = 0, last_seq = 0, mf_seq = 0;
    bool loop = false, prev[NHOT] = {};
    double frac_x = 0, frac_y = 0;
    unsigned char prev_status = 0;
    DWORD last_fire[NHOT] = {};
    bool prev_active = false;
    install_hook();
    HWND hook_for = nullptr;
    while (!g_quit) {
        MSG msg;  // 钩子回调要靠这个线程的消息循环
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
        HWND cs = FindWindowA(nullptr, "Counter-Strike");
        if (cs && cs != hook_for) {
            hook_for = cs; install_hook();
            DWORD pid = 0; GetWindowThreadProcessId(cs, &pid);  // 游戏进程也设成高优先级（直播时不被挤占）
            HANDLE ph = pid ? OpenProcess(PROCESS_SET_INFORMATION, FALSE, pid) : nullptr;
            if (ph) { SetPriorityClass(ph, HIGH_PRIORITY_CLASS); CloseHandle(ph); }
        }
        for (int i = 0; i < NHOT; ++i) {
            bool d = (GetAsyncKeyState(HOTKEY[i]) & 0x8000) != 0;
            bool hooked = InterlockedExchange(&g_hot[i], 0) > 0;
            bool fire = (hooked || (d && !prev[i])) && GetTickCount() - last_fire[i] > 300;
            if (fire) {
                last_fire[i] = GetTickCount();
                if (i == 0 && g_drive_mode) { InterlockedExchange(&g_drive_cmd, 1); logf("F1 开始（自驾，不用插件）"); }
                else if (i == 0) { tell(g_framelog ? "framelog 1" : "framelog 0"); tell("fixmsec 0"); tell(g_fallcont ? "cont 1" : "cont 0"); tell("start"); InterlockedExchange(&g_drive_cmd, 1); logf("F1 开始"); }
                if (i == 1) { g_ai_running = 0; tell("stop"); InterlockedExchange(&g_drive_cmd, 2); release_all(); logf("F2 停止"); }
                if (i == 3) { g_ai_running = 0; tell("reset"); release_all(); logf("F4 回到起点"); }
                if (i == 4) { tell("jump mcj"); logf("F6 平地 MCJ"); }
                if (i == 5) { tell("jump lj"); logf("F7 平地 LJ"); }
                if (i == 6 && g_drive_mode) { InterlockedExchange(&g_drive_cmd, 3); logf("F3 暂停 / 继续（自驾）"); }
                else if (i == 6) { tell("pause"); logf("F3 暂停 / 继续"); }
                (void)loop;
            }
            prev[i] = d;
        }
        if (InterlockedExchange(&g_cont_dirty, 0)) tell(g_fallcont ? "cont 1" : "cont 0");
        fd_set fs; FD_ZERO(&fs); FD_SET(s, &fs);
        timeval tv = {0, 2000};
        if (select(0, &fs, nullptr, nullptr, &tv) > 0) {
            char rb[128];
            int n = recv(s, rb, sizeof(rb), 0);
            if (n == (int)sizeof(JitPacket) && !memcmp(rb, "KZS1", 4)) {   // 12-15 抖动统计
                JitPacket j; memcpy(&j, rb, sizeof(j));
                EnterCriticalSection(&g_jit_cs);
                g_jit_ring[g_jit_pos] = j; g_jit_pos = (g_jit_pos + 1) % 40;
                g_jit_tot_n += j.n; g_jit_tot_hitch += j.c12_20 + j.c21;
                if (j.maxms > g_jit_tot_max) g_jit_tot_max = j.maxms;
                g_jit_last = j; g_jit_tick = GetTickCount();
                LeaveCriticalSection(&g_jit_cs);
                continue;
            }
            if (n == (int)sizeof(FinPacket) && !memcmp(rb, "KZF1", 4)) {   // 12-15 跑完：游戏画面正中间显示成绩
                FinPacket fp; memcpy(&fp, rb, sizeof(fp));
                fp.name[31] = fp.src[23] = 0;
                EnterCriticalSection(&g_jit_cs);
                g_fin.ours = fp.ours; g_fin.wr = fp.wr;
                MultiByteToWideChar(CP_UTF8, 0, fp.name, -1, g_fin.name, 40);
                MultiByteToWideChar(CP_UTF8, 0, fp.src, -1, g_fin.src, 32);
                g_fin.tick = GetTickCount();
                LeaveCriticalSection(&g_jit_cs);
                if (fp.wr > 0) logf("跑完：AI %.2f 秒，世界记录 %.2f 秒（%s），%s %.2f 秒", fp.ours, fp.wr, fp.name, fp.ours <= fp.wr ? "快" : "慢", std::fabs(fp.ours - fp.wr));
                else logf("跑完：AI %.2f 秒（没有这张图的世界记录）", fp.ours);
                continue;
            }
            ExtPacket p = {};
            if (n == (int)sizeof(p)) memcpy(&p, rb, sizeof(p));
            if (n == sizeof(p) && !memcmp(p.magic, "KZA1", 4) && p.seq != last_seq) {
                last_seq = p.seq;
                {   // 纯视觉采数据：每个 AI 包原样转发到 127.0.0.1:28000（没人收也没关系）
                    static sockaddr_in fwd = {}; if (!fwd.sin_family) { fwd.sin_family = AF_INET; fwd.sin_port = htons(28000); fwd.sin_addr.s_addr = htonl(INADDR_LOOPBACK); }
                    sendto(s, (const char *)&p, sizeof(p), 0, (sockaddr *)&fwd, sizeof(fwd));
                }
                if (p.active) { g_ai_running = 1; g_ai_last = GetTickCount(); } else g_ai_running = 0;
                if ((bool)p.active != prev_active) { prev_active = p.active; PostMessageW(g_wnd, WM_APP_AI, p.active, 0); }
                if (!p.active || !game_foreground()) {
                    release_all();
                    bool new_pause = p.status == 6 && prev_status != 6;
                    prev_status = p.active ? 0 : p.status;
                    if (!p.active && new_pause) logf("已暂停：现在你自己操作（再按 F3 或 F1，AI 从你当前位置接着跑）");
                } else {
                    for (int i = 0; i < NKEY; ++i) {
                        bool want = (p.keys >> i) & 1;
                        if (want != g_held[i]) send_key(i, want);
                    }
                    float dyaw = p.want_yaw - p.cur_yaw;
                    while (dyaw > 180) dyaw -= 360;
                    while (dyaw < -180) dyaw += 360;
                    float dpitch = p.want_pitch - p.cur_pitch;
                    bool snap = (p.pad & 1) != 0;  // 开枪瞄准 / 转回来：直接转到位
                    if (snap) { sm_yaw = 0; sm_pitch = 0; last_seq_smooth = p.seq; }
                    else if (g_smooth < 1.0f) {
                        if (p.seq != last_seq_smooth + 1) { sm_yaw = dyaw; sm_pitch = dpitch; }
                        else { sm_yaw = g_smooth * dyaw + (1 - g_smooth) * sm_yaw; sm_pitch = g_smooth * dpitch + (1 - g_smooth) * sm_pitch; }
                        last_seq_smooth = p.seq;
                        dyaw = sm_yaw; dpitch = sm_pitch;
                    }
                    if (p.seq != mf_seq + 1) g_mf.reset();
                    mf_seq = p.seq;
                    double ty = g_mf.step(0, p.cur_yaw, dyaw), tp = g_mf.step(1, p.cur_pitch, dpitch);
                    if (g_mf.switched) {
                        logf("检测到游戏的鼠标过滤器%s：补偿%s", g_mf.switched > 0 ? "开着" : "关着", g_mf.switched > 0 ? "开" : "关");
                        g_mf.switched = 0;
                    }
                    const double ky = g_sens * g_myaw, kp = g_sens * g_mpitch;
                    frac_x += -ty / ky;
                    frac_y += tp / kp;
                    int dx = (int)std::lround(frac_x), dy = (int)std::lround(frac_y);
                    frac_x -= dx; frac_y -= dy;
                    g_mf.sent(0, -dx * ky); g_mf.sent(1, dy * kp);
                    move_mouse(dx, dy);
                    bool att = (p.keys & 128) != 0;
                    if (att != g_mouse1) send_mouse1(att);
                }
            }
        }
        if (!game_foreground()) release_all();
    }
    release_all();
    tell("stop");
    if (g_hook) UnhookWindowsHookEx(g_hook);
    if (g_mhook) UnhookWindowsHookEx(g_mhook);
    closesocket(s);
    return 0;
}

// ================================================================ 窗口
enum { ID_OVJIT = 90, ID_MAP = 101, ID_ALL, ID_INFO, ID_SIZE, ID_FLOG, ID_CONT, ID_GMSEC, ID_SHADOW, ID_GO, ID_CLOSE, ID_DEMOS, ID_STATUS, ID_LOG, ID_HELP };
static HWND h_map, h_all, h_info, h_size, h_flog, h_cont, h_gmsec, h_shadow, h_go, h_status, h_log, h_jit, h_ovjit;
static HFONT g_font;
static std::vector<std::wstring> g_vals, g_keys;   // 下拉框显示文字 / 对应地图名
static std::wstring g_status_extra;
static DWORD g_launch_tick = 0;
static float g_want_fps = 0;     // 启动时给的 fps_max；游戏起来后读内存核对一次（0 = 不用查）
static DWORD g_fps_tick = 0;     // 启动的时刻（核对用）
static bool g_ai_active = false;

static void append_log(const std::wstring &line) {
    int len = GetWindowTextLengthW(h_log);
    if (len > 60000) { SendMessageW(h_log, EM_SETSEL, 0, 20000); SendMessageW(h_log, EM_REPLACESEL, FALSE, (LPARAM)L""); len = GetWindowTextLengthW(h_log); }
    SendMessageW(h_log, EM_SETSEL, len, len);
    std::wstring s = (len ? L"\r\n" : L"") + line;
    SendMessageW(h_log, EM_REPLACESEL, FALSE, (LPARAM)s.c_str());
    SendMessageW(h_log, EM_SCROLLCARET, 0, 0);
}
static std::wstring selected();
// ================================================================ 12-14 读内存大脑：读内存 + 模拟器观测 + 模型 → 动作
//   影子模式：只算、只写 memread/shadow.csv（插件照常开车，用来对比）
//   自驾模式：启动器自己开车（插件只是装着，不开车）。动作 → 按键/视角的规则、手的惯性、开局按 E 都同插件 ai_decide / ext_decide_send；
//             算好后按插件同样的包（KZA1）发给本机 27999，由上面的输入线程照常按键、动鼠标
static HANDLE g_shadow_th = nullptr;
static std::string g_shadow_map;
static float wrapd(float a) { while (a > 180) a -= 360; while (a < -180) a += 360; return a; }
static DWORD WINAPI shadow_thread(LPVOID) {
    using namespace brain;
    static Brain B;
    Game g;
    std::string map;   // 跟着游戏里当前的地图走（读内存 sv.name），不看列表里选的
    CreateDirectoryW((KZ + L"\\memread").c_str(), nullptr);
    // 12-14：保留前 3 份（shadow_1..3.csv），重开启动器不覆盖上一次的记录
    for (int k = 3; k >= 1; --k) {
        std::wstring dst = KZ + L"\\memread\\shadow_" + std::to_wstring(k) + L".csv";
        std::wstring src = k == 1 ? KZ + L"\\memread\\shadow.csv" : KZ + L"\\memread\\shadow_" + std::to_wstring(k - 1) + L".csv";
        DeleteFileW(dst.c_str()); MoveFileW(src.c_str(), dst.c_str());
    }
    FILE *f = _wfopen((KZ + L"\\memread\\shadow.csv").c_str(), L"w");
    if (!f) { logf("大脑：写不了 memread\\shadow.csv"); InterlockedExchange(&g_shadow_on, 0); return 0; }
    SOCKET us = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    sockaddr_in to = {}; to.sin_family = AF_INET; to.sin_port = htons(27999); to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    unsigned int seq = 0x40000000;
    auto send_pkt = [&](unsigned char active, unsigned char keys, unsigned char status, unsigned char snap, float cy, float cp, float wy, float wp, float prog, float speed, float tm) {
        ExtPacket p = {};
        memcpy(p.magic, "KZA1", 4);
        p.seq = ++seq; p.active = active; p.keys = keys; p.status = status; p.pad = snap;
        p.cur_yaw = cy; p.cur_pitch = cp; p.want_yaw = wy; p.want_pitch = wp; p.progress = prog; p.speed = speed; p.time = tm;
        sendto(us, (const char *)&p, sizeof(p), 0, (sockaddr *)&to, sizeof(to));
    };
    unsigned char pv[EDICT_SIZE - EV];
    float last[6] = {1e9f};
    double last_t = -1;
    uint32_t last_arr = 0;
    int frames = 0, maxe = 0, door_n = 0;
    DWORD door_tick = 0;
    uint32_t arr = 0;
    LARGE_INTEGER fq, t0, t1, tc; QueryPerformanceFrequency(&fq); QueryPerformanceCounter(&t0);
    double cost_sum = 0;
    bool time_ok = false;
    int sent_keys = -1; float sent_yaw = 0;   // 上一帧发给输入线程的按键、目标视角（-1 = 没发）
    // 自驾这一局的状态（同插件 Bot）
    struct Run { bool on = false, shot_back = false, paused = false; double pause_t = 0; int shots = 0, att_prev = 0; float shot_cd = 0; int phys = 0, falls = 0, appr = 0, appr_frames = 0, frame = 0, stall = 0, end_phase = 0, pkf = 0, pks = 0; float prev_turn = 0, pitch = 0, best = 0; double t0 = 0, t_fin = 0; float org[3] = {}; } R;
    std::mt19937 rng((unsigned)GetTickCount());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto stop_run = [&](const char *why, float prog) {
        if (!R.on) return;
        R.on = false; R.paused = false; B.view_off = 0;
        send_pkt(0, 0, 5, 0, 0, 0, 0, 0, prog, 0, 0);
        logf("自驾：%s", why);
    };
    // 12-15：失误（掉下去 / 卡住）不结束这一趟：暂停，松开所有键，你按 F3（或 F1）从你现在的位置接着跑。什么都不自动重开
    auto pause_run = [&](const char *why, double t) {
        if (!R.on || R.paused) return;
        R.paused = true; R.pause_t = t; B.view_off = 0;
        send_pkt(0, 0, 6, 0, 0, 0, 0, 0, R.best / (B.route_len > 0 ? B.route_len : 1) * 100, 0, 0);
        logf("自驾：%s → 暂停，现在你自己操作；按 F3 从你现在的位置接着跑，F2 停止", why);
    };
    auto resume_run = [&](const float *cur, float cp, double t) {
        int bj = B.route_i; float bd = 0;
        float sv = B.project_global(cur, B.route_i, bj, bd);
        R.paused = false; R.t0 += t - R.pause_t;   // 暂停的时间不算
        R.best = sv; R.stall = 0; R.prev_turn = 0; R.pitch = cp; B.view_off = 0;
        B.route_i = bj; B.ground_frames = 0; for (int k = 0; k < 3; ++k) { B.last_org[k] = cur[k]; R.org[k] = cur[k]; }
        logf("自驾：接着跑（%.1f%%，离路线 %.0f 单位）", B.route_len > 0 ? sv / B.route_len * 100 : 0, bd);
    };
    while (g_shadow_on) {
        if (!g.h && !g.open()) { Sleep(500); continue; }
        if (!g.edicts(maxe, arr)) { stop_run("游戏关了", 0); g.close(); Sleep(500); continue; }
        std::string cur_map = g.map_name();
        if (cur_map.empty()) { Sleep(200); continue; }
        if (cur_map != map) {
            stop_run("换图了，停止", 0);
            map = cur_map; last_arr = 0;
            if (!B.init(KZ, ADDON, map)) { logf("大脑：游戏地图 %s：%s", map.c_str(), B.err.c_str()); if (B.sim) { B.S.destroy(B.sim); B.sim = nullptr; } }
            else {
                logf("大脑：游戏地图 %s，模型、模拟器已加载（门 %d 扇，接力 %d 段）", map.c_str(), (int)B.doors.size(), B.nrelay);
                if (B.door_delay > 0) logf("注意：这张图的模型训练时方块推迟 %.2f 秒下沉（插件改的），自驾时方块按地图原样下沉，可能跑不过", B.door_delay);
                if (B.nladders) if (B.lad_pitch.empty()) logf("注意：这张图有梯子，但没有梯子俯仰文件（插件也一样，平视爬）");
                if (B.nbreaks && B.pol.nact >= 6) logf("这张图有 %d 块能打碎的东西：AI 会转过去开枪（手里要拿枪，不是刀；插件的\"开枪必碎\"辅助自驾没有）", B.nbreaks);
            }
        }
        if (!B.sim) { Sleep(500); continue; }
        // 换图 / 第一次：重新配门；没配全（刚进图实体还没生成完）就每 2 秒再配一次
        if (arr != last_arr || (door_n < (int)(B.doors.size() + B.breaks.size()) && GetTickCount() - door_tick > 2000)) {
            int n = B.match_doors(g, arr, maxe);
            if (arr != last_arr || n != door_n) logf("大脑：游戏实体 %d 个，门和可打碎物体配上 %d/%d", maxe, n, (int)(B.doors.size() + B.breaks.size()));
            last_arr = arr; door_n = n; door_tick = GetTickCount();
        }
        if (!g.entvars(arr, 1, pv)) { Sleep(1); continue; }
        float cur[6];
        for (int k = 0; k < 3; ++k) { cur[k] = at<float>(pv, O_ORIGIN + 4 * k); cur[3 + k] = at<float>(pv, O_VELOCITY + 4 * k); }
        double svt = 0;
        bool have_t = g.sv_time(svt);
        // 新的一帧：服务器时间变了（站着不动也算）；读不到时间就退回"位置/速度变了"
        bool fresh;
        if (have_t) { fresh = svt != last_t; if (fresh && last_t >= 0 && svt - last_t > 0.0005 && svt - last_t < 0.1) time_ok = true; }
        else fresh = memcmp(cur, last, sizeof(cur)) != 0;
        int cmd = InterlockedExchange(&g_drive_cmd, 0);
        if (cmd == 2) stop_run("F2 停止", 0);
        if ((cmd == 1 || cmd == 3) && g_drive_mode && R.on && R.paused) { resume_run(cur, at<float>(pv, O_VANGLE), svt); cmd = 0; }
        if (cmd == 3) {   // F3（自驾）：跑图中 = 暂停；没在跑 = 提示
            if (R.on && !R.appr && !R.end_phase) pause_run("F3 暂停", svt);
            else if (!R.on) logf("自驾：没在跑（F1 开始）");
            cmd = 0;
        }
        if (cmd == 1) {
            if (!g_drive_mode) B.reset_run();   // 影子模式：同插件开局
            else if (R.on) logf("自驾：已经在跑了");
            else {
                // 同插件 ext_start：离起点太远（或隔着墙/高低差）走不过去 → 先回起点
                const float *st = B.start;
                float dx = st[0] - cur[0], dy = st[1] - cur[1], dz = st[2] - cur[2], d2 = std::sqrt(dx * dx + dy * dy);
                float a[3] = {cur[0], cur[1], cur[2]}, b[3] = {st[0], st[1], st[2] + 1.0f};
                float fr = B.hull_trace(a, b);
                if (d2 > 400.0f || std::fabs(dz) > 40.0f || fr < 0.99f) {
                    logf("自驾：离起点 %.0f 单位（高差 %.0f%s），走不过去：先按 F4 回起点再按 F1", d2, dz, fr < 0.99f ? "，中间有挡" : "");
                } else {
                    B.reset_run(); B.view_off = 0;
                    R = Run(); R.on = true; R.appr = 1; R.t0 = svt;
                    for (int k = 0; k < 3; ++k) R.org[k] = cur[k];
                    logf("自驾：%s，先走到起点助跑（离起点 %.0f 单位）", map.c_str(), d2);
                }
            }
        }
        if (!fresh) { if (R.on) Sleep(0); else Sleep(1); continue; }
        last_t = svt;
        memcpy(last, cur, sizeof(cur));
        QueryPerformanceCounter(&t1);
        float cy = at<float>(pv, O_VANGLE + 4), cp = at<float>(pv, O_VANGLE);
        float speed = std::sqrt(cur[3] * cur[3] + cur[4] * cur[4]);
        // ---- 自驾：走完上一步之后（同插件 ai_after）：掉坑/传送门、终点、卡住
        if (R.on && !R.paused && !R.appr && R.frame > 0 && !R.end_phase) {
            float jx = cur[0] - R.org[0], jy = cur[1] - R.org[1], jz = cur[2] - R.org[2];
            if (std::sqrt(jx * jx + jy * jy + jz * jz) > 150) {
                int hit = -1;
                for (size_t q = 0; q + 3 < B.portals.size(); q += 4) {
                    int dst = B.portals[q + 3];
                    if (dst < 0 || dst >= (int)B.route.size() / 4 - 1 || dst < B.route_i - 60 || dst > B.route_i + 400) continue;
                    const float *p = &B.route[dst * 4];
                    float ex = cur[0] - p[0], ey = cur[1] - p[1], ez = cur[2] - p[2];
                    if (ex * ex + ey * ey + ez * ez < 250.0f * 250.0f) { hit = dst; break; }   // 同插件 250
                }
                // 掉点继续（同插件 fall_continue）：地图把人传回刷新点，刷新点离路线 400 以内就从那里接着跑（一局最多 50 次）
                bool cont = false;
                if (hit < 0 && g_fallcont && R.falls < 50) {
                    int bj = B.route_i; float bd = 0;
                    float sv = B.project_global(cur, B.route_i, bj, bd);
                    if (bd < 400.0f) {
                        cont = true; R.falls++;
                        R.best = sv; R.stall = 0; R.prev_turn = 0; R.pitch = cp; B.view_off = 0;
                        B.route_i = bj; B.ground_frames = 0; for (int k = 0; k < 3; ++k) B.last_org[k] = cur[k];   // 大脑不再全局重找
                        logf("自驾：掉下去了，从刷新点接着跑（第 %d 次，%.1f%%）", R.falls, B.route_len > 0 ? R.best / B.route_len * 100 : 0);
                    }
                }
                if (cont) {
                    // 段号已按插件 route_project_global 设好
                } else if (hit < 0) {
                    float pr = B.route_len > 0 ? R.best / B.route_len * 100 : 0;
                    char m[96]; snprintf(m, sizeof(m), "掉下去了（最远 %.1f%%，%.2f 秒）", pr, svt - R.t0);
                    pause_run(m, svt);
                } else {
                    logf("自驾：传送门 路线点 %d → %d", B.route_i, hit);
                    B.route_i = hit; for (int k = 0; k < 3; ++k) B.last_org[k] = cur[k];   // 不让大脑当成掉坑去全局重找
                }
            }
        }
        for (int k = 0; k < 3; ++k) R.org[k] = cur[k];
        float obs[64], act[8], pdeg = 0, prog = 0;
        int log_keys = sent_keys; float log_yaw = sent_yaw; sent_keys = -1;
        if (!B.step(g, arr, pv, obs, act, &pdeg, &prog)) { Sleep(1); continue; }
        QueryPerformanceCounter(&tc);
        cost_sum += double(tc.QuadPart - t1.QuadPart) / fq.QuadPart;
        float prog_u = prog / 100.0f * B.route_len;
        fprintf(f, "%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f", double(t1.QuadPart - t0.QuadPart) / fq.QuadPart, cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], prog);
        for (int i = 0; i < 51; ++i) fprintf(f, ",%.5f", obs[i]);
        for (int i = 0; i < B.pol.nact; ++i) fprintf(f, ",%.5f", act[i]);
        fprintf(f, ",%.3f,%d,%.4f,%.4f,%d,%.4f\n", pdeg, at<int>(pv, O_BUTTON), cy, cp, log_keys, log_yaw);
        if (++frames % 1000 == 0 && !g_drive_mode) logf("影子模式：已算 %d 帧，平均每帧 %.0f 微秒%s", frames, cost_sum / frames * 1e6, time_ok ? "" : "（没读到服务器时间，按位置变化算帧）");
        if (!R.on || R.paused) continue;
        // ---- 自驾：开跑前走到起点、助跑（同插件 ext_approach_step；不按开始按钮以外的地图机关）
        if (R.on && R.appr) {
            const float *st = B.start;
            float ux = st[3], uy = st[4], ul = std::sqrt(ux * ux + uy * uy);
            bool still = ul < 1.0f;
            if (still) { ux = std::cos(st[6]); uy = std::sin(st[6]); ul = 1.0f; }
            ux /= ul; uy /= ul;
            float RUNUP = 0.0f;
            if (!still) {
                float a[3] = {st[0], st[1], st[2]}, b[3] = {st[0] - ux * 70.0f, st[1] - uy * 70.0f, st[2]};
                float fr = B.hull_trace(a, b);
                RUNUP = fr < 0 ? 0.0f : (std::max)(0.0f, 70.0f * fr - 4.0f);
                if (RUNUP < 8.0f) still = true;
            }
            float px = st[0] - ux * RUNUP, py = st[1] - uy * RUNUP;
            float spd = std::sqrt(cur[3] * cur[3] + cur[4] * cur[4]);
            float start_yaw = st[6] * 180.0f / 3.14159265f, want_y = cy, want_p = 0;
            unsigned char keys = 0;
            bool ground = (at<int>(pv, O_FLAGS) & FL_ONGROUND) != 0, go = false;
            if (++R.appr_frames > 3000) { stop_run("30 秒内没走到起点", 0); continue; }
            if (R.appr == 1) {   // 走到助跑点
                float ddx = px - cur[0], ddy = py - cur[1], dist = std::sqrt(ddx * ddx + ddy * ddy);
                if (dist > 4.0f) {
                    want_y = std::atan2(ddy, ddx) * 180.0f / 3.14159265f;
                    if (std::fabs(wrapd(want_y - cy)) < 25.0f && dist > spd * 0.25f + 2.0f) keys = 1;
                } else if (spd < 3.0f && ground) {
                    want_y = start_yaw;
                    if (std::fabs(wrapd(want_y - cy)) < 0.5f && std::fabs(cp) < 1.0f) {
                        if (still) go = true;
                        else { R.appr = 2; logf("自驾：到助跑点，开始助跑"); }
                    }
                }
            } else {   // 助跑：保持起跑朝向，每帧挑一组方向键，让速度接近起跑速度、拉回起跑线
                want_y = start_yaw;
                float yr = cy * 3.14159265f / 180.0f;
                float fx = std::cos(yr), fy = std::sin(yr), rx = std::sin(yr), ry = -std::cos(yr);
                float vx = cur[3], vy = cur[4];
                float ex = st[0] - cur[0], ey = st[1] - cur[1], lat = -ex * uy + ey * ux;
                float corr = (std::max)(-60.0f, (std::min)(60.0f, lat * 6.0f));
                float tx = ux * ul - uy * corr, ty = uy * ul + ux * corr;
                float sp = std::sqrt(vx * vx + vy * vy);
                if (ground && sp > 0.1f) { float drop = (std::max)(sp, 100.0f) * 4.0f * 0.01f, ns = (std::max)(0.0f, sp - drop) / sp; vx *= ns; vy *= ns; }
                float best = 1e30f;
                for (int kk = 0; kk < 16; ++kk) {
                    if ((kk & 3) == 3 || (kk & 12) == 12) continue;
                    float wf = (kk & 1 ? 1.f : 0.f) - (kk & 2 ? 1.f : 0.f), wr = (kk & 8 ? 1.f : 0.f) - (kk & 4 ? 1.f : 0.f);
                    float nx = vx, ny = vy;
                    if (wf != 0 || wr != 0) {
                        float wx = fx * wf + rx * wr, wy2 = fy * wf + ry * wr, wl = std::sqrt(wx * wx + wy2 * wy2); wx /= wl; wy2 /= wl;
                        float add = 250.0f - (nx * wx + ny * wy2);
                        if (add > 0) { float acc = (std::min)(add, (ground ? 10.0f : 0.0f) * 250.0f * 0.01f); nx += acc * wx; ny += acc * wy2; }
                    }
                    float d = (nx - tx) * (nx - tx) + (ny - ty) * (ny - ty);
                    if (d < best) { best = d; keys = (unsigned char)kk; }
                }
                float passed = (cur[0] - st[0]) * ux + (cur[1] - st[1]) * uy;
                if (passed >= 0.0f) go = true;
                if (R.appr_frames > 2500) { stop_run("助跑被挡住了", 0); continue; }
            }
            if (!go) {
                // 助跑时客户端也有半键（刚按下的键只给一半），助跑每帧重选键会拉回来
                send_pkt(1, keys, 0, 1, cy, cp, want_y, want_p, 0, spd, 0);
                R.pkf = (keys & 1) ? 1 : ((keys & 2) ? -1 : 0); R.pks = (keys & 8) ? 1 : ((keys & 4) ? -1 : 0); R.phys = keys & 15;
                sent_keys = keys; sent_yaw = want_y;
                continue;
            }
            // 开跑（同插件 ext_begin_run）
            R.appr = 0; R.frame = 0; R.stall = 0; R.prev_turn = 0; R.pitch = 0; R.t0 = svt; R.end_phase = 0;
            B.begin_at_start(cur);
            if (!B.step(g, arr, pv, obs, act, &pdeg, &prog)) { Sleep(1); continue; }
            R.best = prog / 100.0f * B.route_len;
            logf("自驾开跑：经过起点 (%.0f, %.0f)，速度 %.0f，朝向 %.1f°", cur[0], cur[1], spd, cy);
        }
        // ---- 到终点：像插件一样按 E 按结束按钮（这里只原地按住 E 1 秒，不转向找按钮）
        if (!R.end_phase && prog_u >= B.route_len - 16.0f) { R.end_phase = 1; R.t_fin = svt; }
        if (R.end_phase) {
            send_pkt(1, 64, 0, 1, cy, cp, cy, cp, 100, speed, (float)(R.t_fin - R.t0));
            if (++R.end_phase > 100) {
                char m[96]; snprintf(m, sizeof(m), R.falls ? "完赛 %.2f 秒（%d 帧，掉了 %d 次）" : "完赛 %.2f 秒（%d 帧）", R.t_fin - R.t0, R.frame, R.falls);
                stop_run(m, 100);
            }
            continue;
        }
        if (prog_u > R.best + 1.0f) { R.best = prog_u; R.stall = 0; }
        else if (++R.stall >= B.stall) {
            char m[96]; snprintf(m, sizeof(m), "卡住了（%d 帧没进展，%.1f%%）", B.stall, R.best / B.route_len * 100);
            pause_run(m, svt); continue;
        }
        // ---- 决定（同插件 ai_decide；视角闭环：从实际视角出发）
        if (B.act_noise > 0) for (int k = 0; k < B.pol.nact; ++k) act[k] = (std::max)(-1.0f, (std::min)(1.0f, act[k] + nd(rng) * B.act_noise));
        float turn = act[0] * 10.0f;
        if (B.yaw_jerk > 0 || (B.yaw_lp > 0 && B.yaw_lp < 1)) {
            if (B.yaw_lp > 0 && B.yaw_lp < 1) turn = R.prev_turn + B.yaw_lp * (turn - R.prev_turn);
            if (B.yaw_jerk > 0) turn = (std::max)(R.prev_turn - B.yaw_jerk, (std::min)(R.prev_turn + B.yaw_jerk, turn));
            R.prev_turn = turn;
        }
        float ai_yaw = cy - B.view_off;   // AI 自己的朝向（实际视角减去上一帧为补偿多转的角度）
        R.shot_back = B.view_off != 0;   // 上一帧开枪转过去了：这一帧转回来（不平滑）
        float wy = wrapd(ai_yaw + turn);
        R.pitch += 0.35f * (pdeg - R.pitch);
        { float lp; if (B.ladder_pitch_at(pv, lp)) R.pitch = lp; }   // 梯子上用训练时这个梯子的俯仰（同插件）
        float kf = act[1] > 0.33f ? 1.f : (act[1] < -0.33f ? -1.f : 0.f), ks = act[2] > 0.33f ? 1.f : (act[2] < -0.33f ? -1.f : 0.f);
        unsigned char keys = (kf > 0 ? 1 : 0) | (kf < 0 ? 2 : 0) | (ks < 0 ? 4 : 0) | (ks > 0 ? 8 : 0) | (act[3] > 0 ? 16 : 0) | (act[4] > 0 ? 32 : 0);
        if (R.frame >= 1 && R.frame <= 4) keys |= 64;
        // 12-14 预按：客户端刚按下的方向键第一帧只给一半（200，按住 400，再压到 250），训练时每键都是全量。
        // 空闲时把前后（左右）两个键一起按住，互相抵消人不动；要往一边走就松开另一边——这边早就按着了，第一帧就是全量。
        // 每轴在 4 种（正键按/松 × 负键按/松）里挑最接近模型想要的值，一样接近时挑"两个都按着"的。
        // 模拟器里（mojito 40 局，同 sim/kzsim.cpp key_speed -401）：直接按 40% 完赛，预按 90%，训练规则 85%。视角不动
        {
            auto axis = [&](float d, int pb, int nb) {
                bool pd = (R.phys & pb) != 0, nd = (R.phys & nb) != 0;
                float beste = 1e9f; int bestm = 0;
                for (int m = 0; m < 4; ++m) {
                    bool P = m & 1, N = m & 2;
                    float v = (P ? (pd ? 1.0f : 0.5f) : 0.0f) - (N ? (nd ? 1.0f : 0.5f) : 0.0f);
                    float e = std::fabs(v - d) * 10.0f - ((P && N) ? 0.01f : 0.0f);
                    if (e < beste) { beste = e; bestm = m; }
                }
                return ((bestm & 1) ? pb : 0) | ((bestm & 2) ? nb : 0);
            };
            int ph = axis(kf, 1, 2) | axis(ks, 8, 4);   // 1 前 2 后 4 左 8 右（同 keys）
            keys = (unsigned char)((keys & ~15) | ph);
            R.phys = ph;
        }
        R.pkf = (int)kf; R.pks = (int)ks;
        B.view_off = 0;
        float wp = R.pitch;
        // 开枪（6 维动作的模型，同插件 ai_decide）：按下沿、冷却 0.15 秒，且瞄得到没碎的可打碎物体才开。
        // 开枪那一帧视角转过去对准、前后左右都归零（预按：两个都按着或都松开），下一帧转回 AI 自己的朝向（view_off）
        if (R.shot_cd > 0) R.shot_cd -= 0.01f;
        {
            bool att = B.pol.nact >= 6 && act[5] > 0.0f;
            float pt[3];
            if (att && !R.att_prev && R.shot_cd <= 0) {
                int bi = B.aim(pt);
                if (bi >= 0) {
                    float ex = pt[0] - cur[0], ey = pt[1] - cur[1], ez = pt[2] - (cur[2] + at<float>(pv, O_VIEWOFS + 8));
                    float h = std::sqrt(ex * ex + ey * ey);
                    float ay = std::atan2(ey, ex) * 180.0f / 3.14159265f, ap = -std::atan2(ez, h) * 180.0f / 3.14159265f;
                    auto axis0 = [&](int pb, int nb) {   // 这一帧前后（左右）合起来为 0
                        bool pd = (R.phys & pb) != 0, nd = (R.phys & nb) != 0;
                        return (pd && nd) ? (pb | nb) : 0;
                    };
                    int ph = axis0(1, 2) | axis0(8, 4);
                    keys = (unsigned char)((keys & ~15) | ph | 128);
                    R.phys = ph;
                    B.view_off = wrapd(ay - wy);   // 下一帧算 AI 朝向时减掉
                    wy = ay; wp = ap;
                    R.shot_cd = 0.15f; ++R.shots;
                    logf("自驾：开枪 #%d 打第 %d 块（瞄 %.1f° / %.1f°）", R.shots, bi, ay, ap);
                }
            }
            R.att_prev = att ? 1 : 0;
        }
        send_pkt(1, keys, 0, (B.yaw_lp > 0 || (keys & 128) || R.shot_back) ? 1 : 0, cy, cp, wy, wp, R.best / B.route_len * 100, speed, (float)(svt - R.t0));
        sent_keys = keys; sent_yaw = wy;
        ++R.frame;
    }
    stop_run("大脑停止", 0);
    fclose(f);
    closesocket(us);
    g.close();
    logf("大脑停止：共 %d 帧 → memread\\shadow.csv", frames);
    return 0;
}
static void shadow_start(const std::string &map) {
    if (g_shadow_on) return;
    if (g_shadow_th) { WaitForSingleObject(g_shadow_th, 3000); CloseHandle(g_shadow_th); g_shadow_th = nullptr; }
    g_shadow_map = map;
    InterlockedExchange(&g_shadow_on, 1);
    g_shadow_th = CreateThread(nullptr, 0, shadow_thread, nullptr, 0, nullptr);
}
static void shadow_stop() { InterlockedExchange(&g_shadow_on, 0); }
static std::wstring selected() {
    int i = (int)SendMessageW(h_map, CB_GETCURSEL, 0, 0);
    return i >= 0 && i < (int)g_keys.size() ? g_keys[i] : L"";
}
static void show_info() {
    std::wstring m = selected();
    auto ai = ai_maps();
    bool has = std::find(ai.begin(), ai.end(), m) != ai.end();
    SetWindowTextW(h_info, m.empty() ? L"" : (has ? model_info(m) : L"这张图没有 AI，只能自己玩").c_str());
}
static void fill() {
    std::wstring cur = selected();
    auto ai = ai_maps();
    g_vals.clear(); g_keys.clear();
    bool all = SendMessageW(h_all, BM_GETCHECK, 0, 0) == BST_CHECKED;
    for (auto &m : ai) { auto it = NAMES.find(m); g_vals.push_back((it != NAMES.end() ? it->second : m) + (all ? L"  [AI]" : L"")); g_keys.push_back(m); }
    if (all) for (auto &m : all_maps()) if (std::find(ai.begin(), ai.end(), m) == ai.end()) { g_vals.push_back(m); g_keys.push_back(m); }
    SendMessageW(h_map, CB_RESETCONTENT, 0, 0);
    for (auto &v : g_vals) SendMessageW(h_map, CB_ADDSTRING, 0, (LPARAM)v.c_str());
    int pick = -1;
    for (size_t i = 0; i < g_keys.size(); ++i) if (g_keys[i] == cur) pick = (int)i;
    if (pick < 0) for (size_t i = 0; i < g_keys.size(); ++i) if (g_keys[i] == L"kzbr_underground") pick = (int)i;
    if (pick < 0 && !g_keys.empty()) pick = 0;
    SendMessageW(h_map, CB_SETCURSEL, pick, 0);
    show_info();
}
static std::wstring install() {  // 把 kzai_plugin\build 里更新过的插件装进游戏
    std::wstring src = BUILD + L"\\kzai.dll", dst = ADDON + L"\\kzai.dll";
    WIN32_FILE_ATTRIBUTE_DATA a, b;
    if (!GetFileAttributesExW(src.c_str(), GetFileExInfoStandard, &a)) return L"";
    if (GetFileAttributesExW(dst.c_str(), GetFileExInfoStandard, &b) && CompareFileTime(&a.ftLastWriteTime, &b.ftLastWriteTime) <= 0) return L"";
    return CopyFileW(src.c_str(), dst.c_str(), FALSE) ? L"已更新 kzai.dll" : L"kzai.dll 更新失败（游戏是不是还开着？）";
}
static void update_status() {
    bool cs = game_running();
    if (g_launch_tick && !cs && GetTickCount() - g_launch_tick < 30000) return;  // 正在启动
    g_launch_tick = 0;
    std::wstring s = std::wstring(L"游戏：") + (cs ? L"运行中" : L"未运行") + L"    AI 按键：" +
                     (g_input_ok ? (g_ai_active ? L"AI 在跑" : L"就绪") : L"不可用");
    if (!g_status_extra.empty()) s += L"    " + g_status_extra;
    SetWindowTextW(h_status, s.c_str());
}
// 12-15 抖动显示：最近 10 秒每种帧时长占比、卡顿（≥12 毫秒）次数和最长；这一局和这次开游戏以来的卡顿
static void update_jit() {
    if (!h_jit) return;
    EnterCriticalSection(&g_jit_cs);
    DWORD age = g_jit_tick ? GetTickCount() - g_jit_tick : 0xFFFFFFFF;
    unsigned long long n = 0, c9 = 0, c10 = 0, c11 = 0, c12 = 0, c21 = 0; unsigned int mx = 0;
    for (auto &j : g_jit_ring) { n += j.n; c9 += j.c9; c10 += j.c10; c11 += j.c11; c12 += j.c12_20; c21 += j.c21; if (j.maxms > mx) mx = j.maxms; }
    JitPacket last = g_jit_last;
    unsigned long long tn = g_jit_tot_n, th = g_jit_tot_hitch; unsigned int tmx = g_jit_tot_max;
    LeaveCriticalSection(&g_jit_cs);
    wchar_t b[400];
    if (age > 3000) swprintf(b, 400, L"帧时长抖动：%ls", g_jit_tick ? L"没收到游戏数据（游戏没开 / 没进图）" : L"等游戏数据…（进图后实时更新）");
    else {
        auto pc = [&](unsigned long long c) { return n ? 100.0 * c / n : 0.0; };
        int l = swprintf(b, 400, L"帧时长抖动（最近 10 秒 %llu 帧）：10ms %.1f%%   11ms %.1f%%   ≤9ms %.1f%%   卡顿≥12ms %llu 次（12–20ms %llu，≥21ms %llu）   最长 %u ms\r\n",
                         n, pc(c10), pc(c11), pc(c9), c12 + c21, c12, c21, mx);
        if (last.ai || last.run_n) l += swprintf(b + l, 400 - l, L"这一局：卡顿 %u 次（%.2f%%），最长 %u ms   ", last.run_hitch, last.run_n ? 100.0 * last.run_hitch / last.run_n : 0.0, last.run_max);
        swprintf(b + l, 400 - l, L"开游戏以来：卡顿 %llu 次（%.3f%%），最长 %u ms", th, tn ? 100.0 * th / tn : 0.0, tmx);
    }
    SetWindowTextW(h_jit, b);
}
static void launch(HWND hw) {
    std::wstring m = selected();
    if (m.empty()) return;
    if (game_running()) { MessageBoxW(hw, L"游戏已经开着。先点\"关闭游戏\"（或自己退出游戏），再启动。", L"KZ AI", MB_ICONINFORMATION); return; }
    g_status_extra = install();
    wchar_t sz[32]; GetWindowTextW(h_size, sz, 32);
    std::wstring s = sz, w = s.substr(0, s.find(L'x')), h = s.substr(s.find(L'x') + 1);
    // 12-15：fps_max 只看游戏配置（userconfig.cfg 里 fps_max 99.4），启动参数不再带 fps_max、不再生成 kzai_launch.cfg
    const char *fps = GAME_FPS;
    std::wstring cmd = L"\"" + CS + L"\\" + CS_EXE + L"\" -game cstrike -windowed -w " + w + L" -h " + h +
                       L" -noforcemaccel -noforcemparms -noforcemspd +maxplayers 2 +sv_lan 1 +mp_freezetime 0";
    cmd += L" +map " + m;
    STARTUPINFOW si = {sizeof(si)}; PROCESS_INFORMATION pi = {};
    std::vector<wchar_t> cl(cmd.begin(), cmd.end()); cl.push_back(0);
    if (!CreateProcessW(nullptr, cl.data(), nullptr, nullptr, FALSE, 0, nullptr, CS.c_str(), &si, &pi)) {
        MessageBoxW(hw, (L"启动失败：" + CS + L"\\" + CS_EXE).c_str(), L"KZ AI", MB_ICONERROR);
        return;
    }
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    g_launch_tick = g_fps_tick = GetTickCount();
    g_want_fps = (float)atof(fps);
    SetWindowTextW(h_status, (L"正在启动 " + m + L" …" + (g_status_extra.empty() ? L"" : L"  " + g_status_extra)).c_str());
    logf("启动游戏：%s（%s）", w2u8(m).c_str(), w2u8(s).c_str());
}
static void close_game(HWND hw) {
    if (!game_running()) return;
    if (MessageBoxW(hw, L"关闭游戏？", L"KZ AI", MB_YESNO | MB_ICONQUESTION) != IDYES) return;
    kill_proc(L"cstrike.exe"); kill_proc(L"hl.exe");
    logf("已关闭游戏");
    update_status();
}
static HWND mk(HWND p, const wchar_t *cls, const wchar_t *txt, DWORD st, int x, int y, int w, int h, int id, DWORD ex = 0) {
    HWND c = CreateWindowExW(ex, cls, txt, WS_CHILD | WS_VISIBLE | st, x, y, w, h, p, (HMENU)(INT_PTR)id, GetModuleHandleW(nullptr), nullptr);
    SendMessageW(c, WM_SETFONT, (WPARAM)g_font, TRUE);
    return c;
}
static int g_dpi = 96;
static int S(int v) { return MulDiv(v, g_dpi, 96); }

static LRESULT CALLBACK wndproc(HWND hw, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        int y = S(12), L = S(12), W = S(560);
        mk(hw, L"STATIC", L"地图", 0, L, y + S(4), S(70), S(22), 0);
        h_map = mk(hw, L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, L + S(80), y, W - S(80), S(400), ID_MAP);
        y += S(32);
        h_all = mk(hw, L"BUTTON", L"显示所有地图（其他图没有 AI，只能自己玩）", BS_AUTOCHECKBOX | WS_TABSTOP, L + S(80), y, W - S(80), S(22), ID_ALL);
        y += S(26);
        h_info = mk(hw, L"STATIC", L"", 0, L + S(80), y, W - S(80), S(22), ID_INFO);
        y += S(32);
        mk(hw, L"STATIC", L"窗口大小", 0, L, y + S(4), S(70), S(22), 0);
        h_size = mk(hw, L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, L + S(80), y, S(140), S(200), ID_SIZE);
        for (auto s : SIZES) SendMessageW(h_size, CB_ADDSTRING, 0, (LPARAM)s);
        SendMessageW(h_size, CB_SETCURSEL, 0, 0);
        h_flog = mk(hw, L"BUTTON", L"逐帧记录（排查问题用，平时别勾）", BS_AUTOCHECKBOX | WS_TABSTOP, L + S(240), y + S(2), W - S(240), S(22), ID_FLOG);
        y += S(30);
        h_cont = mk(hw, L"BUTTON", L"掉下去从刷新点自动接着跑（不勾：掉了就暂停，按 F3 接着跑）", BS_AUTOCHECKBOX | WS_TABSTOP, L + S(80), y, W - S(80), S(22), ID_CONT);
        SendMessageW(h_cont, BM_SETCHECK, g_fallcont ? BST_CHECKED : BST_UNCHECKED, 0);
        y += S(26);
        mk(hw, L"STATIC", L"开车", 0, L, y + S(3), S(80), S(20), 0);
        h_shadow = mk(hw, L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP | WS_VSCROLL, L + S(80), y, W - S(80), S(200), ID_SHADOW);
        SendMessageW(h_shadow, CB_ADDSTRING, 0, (LPARAM)L"插件开车（平时用这个）");
        SendMessageW(h_shadow, CB_ADDSTRING, 0, (LPARAM)L"插件开车 + 影子对比（测试：启动器读内存同时算一份，只记录）");
        SendMessageW(h_shadow, CB_ADDSTRING, 0, (LPARAM)L"启动器自驾（测试：读内存自己开车，不用插件）");
        SendMessageW(h_shadow, CB_SETCURSEL, 0, 0);
        y += S(32);
        int bw = (W - S(16)) / 3;
        h_go = mk(hw, L"BUTTON", L"启动游戏", BS_DEFPUSHBUTTON | WS_TABSTOP, L, y, bw, S(34), ID_GO);
        mk(hw, L"BUTTON", L"关闭游戏", WS_TABSTOP, L + bw + S(8), y, bw, S(34), ID_CLOSE);
        mk(hw, L"BUTTON", L"打开录像文件夹", WS_TABSTOP, L + 2 * (bw + S(8)), y, bw, S(34), ID_DEMOS);
        y += S(46);
        mk(hw, L"STATIC", L"进图后在游戏里按：F1 开始   F3 暂停/继续（暂停时你自己操作；AI 失误也会自动暂停）   F2 停止   F4 回到起点   F6 平地 MCJ   F7 平地 LJ",
           0, L, y, W, S(40), ID_HELP);
        y += S(44);
        h_status = mk(hw, L"STATIC", L"", 0, L, y, W, S(22), ID_STATUS);
        y += S(24);
        h_jit = mk(hw, L"STATIC", L"帧时长抖动：等游戏数据…", 0, L, y, W - S(130), S(40), 0);   // 12-15
        h_ovjit = mk(hw, L"BUTTON", L"游戏画面上显示", BS_AUTOCHECKBOX | WS_TABSTOP, L + W - S(124), y, S(124), S(22), ID_OVJIT);
        SendMessageW(h_ovjit, BM_SETCHECK, BST_CHECKED, 0);
        y += S(44);
        h_log = mk(hw, L"EDIT", L"", ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL, L, y, W, S(126), ID_LOG, WS_EX_CLIENTEDGE);
        fill();
        SetTimer(hw, 1, 5000, nullptr);   // 5 秒查一次游戏是否在运行（同旧启动器）
        SetTimer(hw, 2, 300, nullptr);    // 启动后第一次刷新状态
        SetTimer(hw, 3, 1000, nullptr);   // 12-15 每秒刷新抖动显示
        return 0;
    }
    case WM_CTLCOLORSTATIC:
        if ((HWND)lp == GetDlgItem(hw, ID_HELP)) { SetTextColor((HDC)wp, RGB(0, 0x80, 0x40)); SetBkMode((HDC)wp, TRANSPARENT); return (LRESULT)GetSysColorBrush(COLOR_BTNFACE); }
        if ((HWND)lp == h_info) { SetTextColor((HDC)wp, RGB(0x55, 0x55, 0x55)); SetBkMode((HDC)wp, TRANSPARENT); return (LRESULT)GetSysColorBrush(COLOR_BTNFACE); }
        break;
    case WM_COMMAND:
        switch (LOWORD(wp)) {
        case ID_MAP: if (HIWORD(wp) == CBN_SELCHANGE) show_info(); break;
        case ID_ALL: fill(); break;
        case ID_FLOG: g_framelog = SendMessageW(h_flog, BM_GETCHECK, 0, 0) == BST_CHECKED; break;
        case ID_CONT:
            g_fallcont = SendMessageW(h_cont, BM_GETCHECK, 0, 0) == BST_CHECKED;
            InterlockedExchange(&g_cont_dirty, 1);
            logf("掉下去：%s", g_fallcont ? "从刷新点自动接着跑" : "暂停，按 F3 接着跑");
            break;
        case ID_OVJIT:
            InterlockedExchange(&g_ov_jit, SendMessageW(h_ovjit, BM_GETCHECK, 0, 0) == BST_CHECKED ? 1 : 0);
            return 0;
        case ID_SHADOW:
            if (HIWORD(wp) == CBN_SELCHANGE) {
                int k = (int)SendMessageW(h_shadow, CB_GETCURSEL, 0, 0);
                InterlockedExchange(&g_drive_mode, k == 2 ? 1 : 0);
                if (k > 0) shadow_start(w2u8(selected())); else shadow_stop();
                if (k == 2) logf("开车：启动器自驾（插件不开车）。进图站到起点（F4 回起点），按 F1 开跑，F2 停");
                else if (k == 1) logf("开车：插件开车 + 影子对比");
                else logf("开车：插件开车");
            }
            break;
        case ID_GO: launch(hw); break;
        case ID_CLOSE: close_game(hw); break;
        case ID_DEMOS: ShellExecuteW(hw, L"open", (CS + L"\\cstrike").c_str(), nullptr, nullptr, SW_SHOWNORMAL); break;
        }
        return 0;
    case WM_TIMER:
        if (wp == 3) { update_jit(); return 0; }
        if (wp == 2) KillTimer(hw, 2);
        if (g_want_fps > 0 && GetTickCount() - g_fps_tick > 8000) {  // 游戏起来以后核对 fps_max（5 秒一次，最多等 45 秒）
            float v = 0;
            bool got = read_fps_max(v);
            bool late = GetTickCount() - g_fps_tick > 45000;
            if (got && std::fabs(v - g_want_fps) < 0.01f) { logf("游戏 fps_max = %.1f（已生效）", v); g_want_fps = 0; }
            else if (late) { if (got) logf("注意：游戏 fps_max = %.1f，不是 %.1f（检查 cstrike\\userconfig.cfg 里的 fps_max）", v, g_want_fps); else logf("读不到游戏的 fps_max（游戏版本可能变了）"); g_want_fps = 0; }
        }
        update_status();
        return 0;
    case WM_APP_LOG: {
        auto *w = (std::wstring *)lp;
        append_log(*w);
        delete w;
        return 0;
    }
    case WM_APP_AI:
        g_ai_active = wp != 0;
        update_status();
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hw, msg, wp, lp);
}

int WINAPI wWinMain(HINSTANCE hi, HINSTANCE, PWSTR, int show) {
    InitializeCriticalSection(&g_jit_cs);
    // 只开一个：已经开着就把那个窗口切到前面
    HANDLE mtx = CreateMutexW(nullptr, TRUE, L"KZAI_Launcher_Single");
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        HWND o = FindWindowW(L"KZAILauncher", nullptr);
        if (o) { ShowWindow(o, SW_RESTORE); SetForegroundWindow(o); }
        return 0;
    }
    SetProcessDPIAware();
    HDC dc = GetDC(nullptr); g_dpi = GetDeviceCaps(dc, LOGPIXELSY); ReleaseDC(nullptr, dc);
    wchar_t self[MAX_PATH]; GetModuleFileNameW(nullptr, self, MAX_PATH);
    KZ = self; KZ = KZ.substr(0, KZ.find_last_of(L'\\'));
    BUILD = KZ + L"\\kzai_plugin\\build";
    if (!exists(BUILD)) {  // 直接从 build 目录运行时
        std::wstring up = KZ.substr(0, KZ.find_last_of(L'\\'));
        if (KZ.size() > 6 && lower(KZ.substr(KZ.size() - 6)) == L"\\build") BUILD = KZ;
        (void)up;
    }
    // 本程序高优先级 + 1 毫秒计时精度（直播时按键鼠标不被挤到下一帧）
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    timeBeginPeriod(1);
    INITCOMMONCONTROLSEX icc = {sizeof(icc), ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&icc);
    g_font = CreateFontW(-MulDiv(10, g_dpi, 72), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Microsoft YaHei UI");

    WNDCLASSW wc = {};
    wc.lpfnWndProc = wndproc; wc.hInstance = hi; wc.lpszClassName = L"KZAILauncher";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW); wc.hbrBackground = GetSysColorBrush(COLOR_BTNFACE);
    wc.hIcon = ExtractIconW(hi, (CS + L"\\" + CS_EXE).c_str(), 0);
    RegisterClassW(&wc);
    RECT r = {0, 0, S(584), S(554)};
    DWORD st = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    AdjustWindowRect(&r, st, FALSE);
    g_wnd = CreateWindowW(L"KZAILauncher", L"KZ AI 启动器", st, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top,
                          nullptr, nullptr, hi, nullptr);
    ShowWindow(g_wnd, show);
    UpdateWindow(g_wnd);
    HANDLE th = CreateThread(nullptr, 0, input_thread, nullptr, 0, nullptr);
    HANDLE oth = CreateThread(nullptr, 0, ov::ov_thread, nullptr, 0, nullptr);   // 12-15 游戏画面叠加层

    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageW(g_wnd, &m)) { TranslateMessage(&m); DispatchMessageW(&m); }
    }
    g_quit = true;   // 关窗口：输入线程松开所有键、告诉插件停止
    if (th) { WaitForSingleObject(th, 2000); CloseHandle(th); }
    if (oth) { WaitForSingleObject(oth, 1000); CloseHandle(oth); }
    timeEndPeriod(1);
    if (mtx) CloseHandle(mtx);
    return 0;
}
