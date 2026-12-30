// 《仙剑奇侠传三》的转接件，放在游戏文件夹里代替系统的 dinput8.dll，装法见 README.md。它管三件事：
// 1. 输入：游戏用 DirectInput 直接读键盘鼠标硬件，窗口不在最前面时就什么也听不见。这里把发给游戏窗口的普通键盘、鼠标消息翻译成
//    DirectInput 的样子。你在游戏窗口里自己按键、点鼠标照样有效；窗口在后台时，路过它上面的真鼠标不算数。
// 2. 时钟：玩家思考时整个游戏停住，这段时间不算给游戏，不然它一放开就全补上，怪物会瞬间走到面前。时钟从游戏打开时数起：
//    电脑连开几天以后，游戏按开机时间算会算不准，雪见、紫萱的武器拖影就一直留在画面上。
//    画面每秒最多 60 张：游戏是按 60 做的，主屏刷新率高时它会跟着跑，超过 120 龙葵的攻击会卡住。
// 3. 文字：Windows 不是中文时，游戏的中文照样显示。
// 它不读也不改游戏的数据。它把自己做了什么记在旁边的 input.log 里。
#define DIRECTINPUT_VERSION 0x0800
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <windowsx.h>
#include <dinput.h>
#include <stdio.h>
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "dxguid.lib")

static CRITICAL_SECTION cs;
struct Lock { Lock() { EnterCriticalSection(&cs); } ~Lock() { LeaveCriticalSection(&cs); } };
static FILE* logfile;
static void say(const char* f, ...) { if (!logfile) return; va_list a; va_start(a, f); fprintf(logfile, "%lu ", GetTickCount()); vfprintf(logfile, f, a); fputc('\n', logfile); fflush(logfile); va_end(a); }

#include <intrin.h>
// who calls what, how often (only for finding out how the game works)
struct Count { const char* what; void* from; int n; } counts[64];
static void count(const char* what, void* from) {
    static DWORD last; int i = 0;
    for (; i < 63 && counts[i].what && !(counts[i].what == what && counts[i].from == from); i++) {}
    counts[i].what = what; counts[i].from = from; counts[i].n++;
    if (GetTickCount() - last > 4000) { last = GetTickCount(); for (Count& c : counts) if (c.what && c.n) { HMODULE m = NULL; char f[MAX_PATH] = "?"; GetModuleHandleExA(6, (LPCSTR)c.from, &m); if (m) GetModuleFileNameA(m, f, MAX_PATH); char* b = strrchr(f, '\\'); say("  %5d x %s from %s+%x", c.n, c.what, b ? b + 1 : f, (BYTE*)c.from - (BYTE*)m); c.n = 0; } }
}
#define COUNT(w) count(w, _ReturnAddress())
static HWND window;
static HHOOK hook;
static BYTE keys[256], tapped[256];       // held now; pressed since the last look, so that a short tap is never missed
static BYTE buttons[8], clicked[8];
static LONG px = 400, py = 300, dx, dy, dz;  // cursor in the window, and how far it went since the last look
static DWORD seq = 1;
struct Queue { DIDEVICEOBJECTDATA e[256]; int n; } kq, mq;
static void put(Queue& q, DWORD ofs, DWORD data) { if (q.n < 256) { DIDEVICEOBJECTDATA& d = q.e[q.n++]; ZeroMemory(&d, sizeof d); d.dwOfs = ofs; d.dwData = data; d.dwTimeStamp = GetTickCount(); d.dwSequence = seq++; } }

static void key(int k, bool down) { if ((keys[k] != 0) == down) return; keys[k] = down ? 0x80 : 0; if (down) tapped[k] = 0x80; put(kq, k, down ? 0x80 : 0); }
static void move(int x, int y) { if (x != px) { put(mq, DIMOFS_X, x - px); dx += x - px; px = x; } if (y != py) { put(mq, DIMOFS_Y, y - py); dy += y - py; py = y; } }
static void button(int b, bool down) { buttons[b] = down ? 0x80 : 0; if (down) clicked[b] = 0x80; put(mq, DIMOFS_BUTTON0 + b, down ? 0x80 : 0); }

static LRESULT CALLBACK seen(int code, WPARAM removed, LPARAM l) {
    MSG* m = (MSG*)l;
    if (code == HC_ACTION && removed == PM_REMOVE && m->hwnd && (m->hwnd == window || IsChild(window, m->hwnd))) {
        bool mouse = m->message >= WM_MOUSEFIRST && m->message <= WM_MOUSELAST;
        INPUT_MESSAGE_SOURCE src;
        bool passing = mouse && GetForegroundWindow() != window && GetCurrentInputMessageSource(&src) && src.originId != IMO_UNAVAILABLE;
        if (!passing) {
            static int heard; if (heard < 12 && (m->message >= WM_KEYFIRST && m->message <= WM_KEYLAST || mouse)) { heard++; say("heard %x %x %x", m->message, m->wParam, m->lParam); }
            Lock _;
            int x = GET_X_LPARAM(m->lParam), y = GET_Y_LPARAM(m->lParam), k = (m->lParam >> 16 & 0x7F) | (m->lParam >> 24 & 1 ? 0x80 : 0);
            switch (m->message) {
            case WM_KEYDOWN: case WM_SYSKEYDOWN: key(k, true); break;
            case WM_KEYUP: case WM_SYSKEYUP: key(k, false); break;
            case WM_MOUSEMOVE: move(x, y); break;
            case WM_LBUTTONDOWN: case WM_LBUTTONDBLCLK: move(x, y); button(0, true); break;
            case WM_LBUTTONUP: move(x, y); button(0, false); break;
            case WM_RBUTTONDOWN: case WM_RBUTTONDBLCLK: move(x, y); button(1, true); break;
            case WM_RBUTTONUP: move(x, y); button(1, false); break;
            case WM_MBUTTONDOWN: move(x, y); button(2, true); break;
            case WM_MBUTTONUP: move(x, y); button(2, false); break;
            case WM_MOUSEWHEEL: { int d = GET_WHEEL_DELTA_WPARAM(m->wParam); dz += d; put(mq, DIMOFS_Z, d); break; }
            }
        }
    }
    return CallNextHookEx(hook, code, removed, l);
}

// --- what the game asks Windows itself -------------------------------------------------------------------------
// Replaced at their very beginning, so that everybody in the game's process gets our answer (DxWnd counts from there too).
static int asked[5];
// With DxWnd it takes itself for a full screen: counted from its own corner. PAL3patch knows that it is a window: counted from the screen's.
static POINT corner() { POINT p = {0, 0}; static bool patched = GetModuleHandleA("PAL3patch.dll") != NULL; if (patched && window) ClientToScreen(window, &p); return p; }
static BOOL WINAPI my_GetCursorPos(LPPOINT p) { COUNT("GetCursorPos"); POINT c = corner(); Lock _; p->x = c.x + px; p->y = c.y + py; return TRUE; }
static BOOL WINAPI my_SetCursorPos(int x, int y) { COUNT("SetCursorPos"); if (!asked[1]++) say("asked: SetCursorPos %d %d", x, y); POINT c = corner(); Lock _; px = x - c.x; py = y - c.y; return TRUE; }
static BOOL WINAPI my_ClipCursor(const RECT*) { if (!asked[2]++) say("asked: ClipCursor"); return TRUE; }  // the cursor belongs to the user
// The game stands still while another window is in front: it is not told. DxWnd keeps that from it, too.
static WNDPROC its_own;
static LRESULT CALLBACK always_in_front(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_ACTIVATE && LOWORD(w) == WA_INACTIVE || m == WM_ACTIVATEAPP && !w || m == WM_KILLFOCUS) return DefWindowProcA(h, m, w, l);
    return CallWindowProcA(its_own, h, m, w, l);
}
static SHORT state(int vk) {
    Lock _;
    int b = vk == VK_LBUTTON ? 0 : vk == VK_RBUTTON ? 1 : vk == VK_MBUTTON ? 2 : -1;
    if (b >= 0) return buttons[b] ? (SHORT)0x8000 : 0;
    int k = MapVirtualKeyA(vk, MAPVK_VK_TO_VSC_EX); k = (k & 0x7F) | (k & 0xFF00 ? 0x80 : 0);
    return keys[k] ? (SHORT)0x8000 : 0;
}
static SHORT WINAPI my_GetAsyncKeyState(int vk) { COUNT("GetAsyncKeyState"); return state(vk); }
static SHORT WINAPI my_GetKeyState(int vk) { COUNT("GetKeyState"); return state(vk); }
static void replace(const char* name, void* with, const char* dll = "user32.dll") {
    BYTE* f = (BYTE*)GetProcAddress(GetModuleHandleA(dll), name); DWORD old;
    if (!f || !VirtualProtect(f, 5, PAGE_EXECUTE_READWRITE, &old)) { say("not replaced: %s", name); return; }
    say("%s began with %02x %02x %02x %02x %02x", name, f[0], f[1], f[2], f[3], f[4]);
    f[0] = 0xE9; *(LONG*)(f + 1) = (BYTE*)with - (f + 5); VirtualProtect(f, 5, old, &old); FlushInstructionCache(GetCurrentProcess(), f, 5);
}

// --- the clock ------------------------------------------------------------------------------------------------
// While the player thinks the whole process is held still, but Windows' clock goes on, and the game would make up for all of that time
// at once: monsters stand in front of him in an instant. Several threads ask for the time many times a second, so if nobody has asked
// for a while, we were held still (or a disk was slow), and that time does not count.
// And it begins at 10 seconds with the game. Windows counts from when the computer was switched on, and the game keeps that in numbers
// which are too coarse after some days: the trail of 雪见's and 紫萱's weapons then stayed in the picture for minutes. The cause was
// found by zhangboyang, see relativetimer in https://github.com/zhangboyang/PAL3patch.
static LONGLONG ticks, last_tick, skipped; static CRITICAL_SECTION clock_cs;
static LONG (NTAPI *real_clock)(LARGE_INTEGER*, LARGE_INTEGER*);
static LONGLONG own_time() {
    LARGE_INTEGER c, f; EnterCriticalSection(&clock_cs); real_clock(&c, &f); if (!last_tick) skipped = c.QuadPart - 10 * ticks;
    LONGLONG gap = last_tick ? c.QuadPart - last_tick : 0; static int n; last_tick = c.QuadPart;  // first of all: say() asks for the time, too
    if (gap > ticks * 15 / 100) { skipped += gap - ticks * 16 / 1000; if (n++ < 400) say("held still for %lld ms", gap * 1000 / ticks); }
    LONGLONG t = c.QuadPart - skipped; LeaveCriticalSection(&clock_cs); return t;
}
static DWORD WINAPI my_timeGetTime() { return (DWORD)(own_time() * 1000 / ticks); }
static BOOL WINAPI my_QueryPerformanceCounter(LARGE_INTEGER* c) { c->QuadPart = own_time(); return TRUE; }
static DWORD WINAPI my_GetTickCount() { return (DWORD)(own_time() * 1000 / ticks); }
// The game was made for 60 pictures a second, but draws as many as the main screen shows. Above 120 the attack of 龙葵 hangs. It looks
// at the keyboard once for each picture: there it waits until the next one is due. This kind of timer is exact in the background, too.
static void pace() {
    static HANDLE timer = CreateWaitableTimerExW(NULL, NULL, 2 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS); static LONGLONG next;
    LARGE_INTEGER c, f; real_clock(&c, &f); LONGLONG one = ticks / 60, left = next - c.QuadPart;
    if (left < -one || left > one) { next = c.QuadPart + one; return; }
    if (left > 0) { LARGE_INTEGER d; d.QuadPart = -left * 10000000 / ticks; if (timer && SetWaitableTimer(timer, &d, 0, NULL, NULL, FALSE)) WaitForSingleObject(timer, 50); else Sleep((DWORD)(left * 1000 / ticks)); }
    next += one;
}

// --- Chinese text on a Windows of another language ------------------------------------------------------------
// The game names no character set for its fonts, so its GBK text comes out as Western letters. Its fonts are made as Chinese ones.
static HFONT chinese(LOGFONTW f, const char* face) {
    bool plain = true; for (const char* c = face; *c; c++) plain &= !(*c & 0x80);
    MultiByteToWideChar(936, 0, face, -1, f.lfFaceName, LF_FACESIZE);
    BYTE was = f.lfCharSet; if (was == ANSI_CHARSET || was == DEFAULT_CHARSET) f.lfCharSet = GB2312_CHARSET;
    static int n; if (n++ < 12) say("font %ld x %ld weight %ld set %u quality %u %s", f.lfHeight, f.lfWidth, f.lfWeight, was, f.lfQuality, plain ? face : "(Chinese name)");
    return CreateFontIndirectW(&f);
}
static HFONT WINAPI my_CreateFontIndirectA(const LOGFONTA* a) { LOGFONTW f; memcpy(&f, a, offsetof(LOGFONTA, lfFaceName)); return chinese(f, a->lfFaceName); }
static HFONT WINAPI my_CreateFontA(int h, int w, int e, int o, int weight, DWORD i, DWORD u, DWORD s, DWORD set, DWORD out, DWORD clip, DWORD q, DWORD pitch, LPCSTR face) {
    LOGFONTW f = {h, w, e, o, weight, (BYTE)i, (BYTE)u, (BYTE)s, (BYTE)set, (BYTE)out, (BYTE)clip, (BYTE)q, (BYTE)pitch}; return chinese(f, face ? face : "");
}
static BOOL WINAPI my_IsDBCSLeadByte(BYTE c) { COUNT("IsDBCSLeadByte"); return IsDBCSLeadByteEx(936, c); }
struct Wide { wchar_t w[1024]; int n; Wide(const char* s, int len) { n = MultiByteToWideChar(936, 0, s, len, w, 1024); if (len < 0 && n) n--; } };
static BOOL WINAPI my_TextOutA(HDC d, int x, int y, LPCSTR s, int n) { COUNT("TextOutA"); Wide w(s, n); return TextOutW(d, x, y, w.w, w.n); }
static BOOL WINAPI my_ExtTextOutA(HDC d, int x, int y, UINT o, const RECT* r, LPCSTR s, UINT n, const INT*) { COUNT("ExtTextOutA"); Wide w(s ? s : "", s ? (int)n : 0); return ExtTextOutW(d, x, y, o, r, w.w, w.n, NULL); }
static int WINAPI my_DrawTextA(HDC d, LPCSTR s, int n, LPRECT r, UINT f) { COUNT("DrawTextA"); Wide w(s, n); return DrawTextW(d, w.w, w.n, r, f); }
static BOOL WINAPI my_GetTextExtentPoint32A(HDC d, LPCSTR s, int n, LPSIZE z) { COUNT("GetTextExtentPoint32A"); Wide w(s, n); return GetTextExtentPoint32W(d, w.w, w.n, z); }
static DWORD WINAPI my_GetGlyphOutlineA(HDC d, UINT c, UINT f, LPGLYPHMETRICS g, DWORD n, LPVOID b, const MAT2* m) {
    COUNT("GetGlyphOutlineA"); char s[3] = {(char)(c >> 8), (char)c, 0}; Wide w(c > 0xFF ? s : s + 1, c > 0xFF ? 2 : 1); return GetGlyphOutlineW(d, f & GGO_GLYPH_INDEX ? c : w.w[0], f, g, n, b, m);
}
static int (WINAPI *real_MultiByteToWideChar)(UINT, DWORD, LPCCH, int, LPWSTR, int);
static int WINAPI my_MultiByteToWideChar(UINT cp, DWORD f, LPCCH s, int n, LPWSTR w, int k) { if (cp == CP_ACP) COUNT("MultiByteToWideChar"); return real_MultiByteToWideChar(cp == CP_ACP ? 936 : cp, f, s, n, w, k); }

// --- the two devices -----------------------------------------------------------------------------------------
struct Device : IDirectInputDevice8A {
    bool mouse; LONG refs = 1; int looked = 0, read = 0;
    Device(bool m) : mouse(m) {}
    STDMETHOD(QueryInterface)(REFIID, void** p) { *p = this; AddRef(); return S_OK; }
    STDMETHOD_(ULONG, AddRef)() { return ++refs; }
    STDMETHOD_(ULONG, Release)() { return refs > 1 ? --refs : 1; }  // the two live as long as the game
    STDMETHOD(GetCapabilities)(LPDIDEVCAPS c) { DWORD s = c->dwSize; ZeroMemory(c, s); c->dwSize = s; c->dwFlags = DIDC_ATTACHED | DIDC_EMULATED; c->dwDevType = mouse ? DI8DEVTYPE_MOUSE : DI8DEVTYPE_KEYBOARD; c->dwAxes = mouse ? 3 : 0; c->dwButtons = mouse ? 3 : 256; return DI_OK; }
    STDMETHOD(EnumObjects)(LPDIENUMDEVICEOBJECTSCALLBACKA, LPVOID, DWORD) { return DI_OK; }
    STDMETHOD(GetProperty)(REFGUID, LPDIPROPHEADER) { return DI_OK; }
    STDMETHOD(SetProperty)(REFGUID g, LPCDIPROPHEADER h) { say("%s SetProperty %lu = %lu", mouse ? "mouse" : "keyboard", (DWORD)(ULONG_PTR)&g, ((LPCDIPROPDWORD)h)->dwData); return DI_OK; }
    STDMETHOD(Acquire)() { static int n; if (n++ < 3) say("Acquire"); return DI_OK; }
    STDMETHOD(Unacquire)() { return DI_OK; }
    STDMETHOD(GetDeviceState)(DWORD size, LPVOID out) {
        COUNT(mouse ? "mouse state" : "key state"); if (!looked++) say("%s GetDeviceState %lu", mouse ? "mouse" : "keyboard", size);
        if (!mouse) pace();
        Lock _; ZeroMemory(out, size);
        if (!mouse) { for (DWORD i = 0; i < size && i < 256; i++) ((BYTE*)out)[i] = keys[i] | tapped[i]; ZeroMemory(tapped, sizeof tapped); return DI_OK; }
        auto s = (DIMOUSESTATE*)out; s->lX = dx; s->lY = dy; s->lZ = dz; dx = dy = dz = 0;
        for (int i = 0; i < 4; i++) s->rgbButtons[i] = buttons[i] | clicked[i];
        ZeroMemory(clicked, sizeof clicked); return DI_OK;
    }
    STDMETHOD(GetDeviceData)(DWORD size, LPDIDEVICEOBJECTDATA out, LPDWORD n, DWORD flags) {
        COUNT(mouse ? "mouse data" : "key data"); if (!read++) say("%s GetDeviceData size %lu n %lu", mouse ? "mouse" : "keyboard", size, *n);
        Lock _; Queue& q = mouse ? mq : kq; DWORD k = min(*n, (DWORD)q.n);
        if (out) for (DWORD i = 0; i < k; i++) memcpy((BYTE*)out + i * size, &q.e[i], min(size, (DWORD)sizeof(DIDEVICEOBJECTDATA)));
        if (!(flags & DIGDD_PEEK)) { memmove(q.e, q.e + k, (q.n - k) * sizeof q.e[0]); q.n -= k; }
        *n = k; return DI_OK;
    }
    STDMETHOD(SetDataFormat)(LPCDIDATAFORMAT f) { say("%s SetDataFormat %lu bytes", mouse ? "mouse" : "keyboard", f->dwDataSize); return DI_OK; }
    STDMETHOD(SetEventNotification)(HANDLE) { say("SetEventNotification"); return DI_OK; }
    STDMETHOD(SetCooperativeLevel)(HWND h, DWORD f) {
        say("%s SetCooperativeLevel %p %lx", mouse ? "mouse" : "keyboard", h, f);
        if (h && !hook) { window = GetAncestor(h, GA_ROOT); hook = SetWindowsHookExA(WH_GETMESSAGE, seen, NULL, GetWindowThreadProcessId(window, NULL)); say("listening to %p: %p", window, hook);
            replace("GetCursorPos", my_GetCursorPos); replace("SetCursorPos", my_SetCursorPos); replace("ClipCursor", my_ClipCursor); replace("GetAsyncKeyState", my_GetAsyncKeyState); replace("GetKeyState", my_GetKeyState);
            its_own = (WNDPROC)SetWindowLongPtrA(window, GWLP_WNDPROC, (LONG_PTR)always_in_front); PostMessageA(window, WM_ACTIVATE, WA_ACTIVE, 0); }
        return DI_OK;
    }
    STDMETHOD(GetObjectInfo)(LPDIDEVICEOBJECTINSTANCEA, DWORD, DWORD) { return DIERR_OBJECTNOTFOUND; }
    STDMETHOD(GetDeviceInfo)(LPDIDEVICEINSTANCEA i) { i->guidInstance = mouse ? GUID_SysMouse : GUID_SysKeyboard; i->dwDevType = mouse ? DI8DEVTYPE_MOUSE : DI8DEVTYPE_KEYBOARD; return DI_OK; }
    STDMETHOD(RunControlPanel)(HWND, DWORD) { return DI_OK; }
    STDMETHOD(Initialize)(HINSTANCE, DWORD, REFGUID) { return DI_OK; }
    STDMETHOD(CreateEffect)(REFGUID, LPCDIEFFECT, LPDIRECTINPUTEFFECT*, LPUNKNOWN) { return DIERR_UNSUPPORTED; }
    STDMETHOD(EnumEffects)(LPDIENUMEFFECTSCALLBACKA, LPVOID, DWORD) { return DI_OK; }
    STDMETHOD(GetEffectInfo)(LPDIEFFECTINFOA, REFGUID) { return DIERR_UNSUPPORTED; }
    STDMETHOD(GetForceFeedbackState)(LPDWORD) { return DIERR_UNSUPPORTED; }
    STDMETHOD(SendForceFeedbackCommand)(DWORD) { return DIERR_UNSUPPORTED; }
    STDMETHOD(EnumCreatedEffectObjects)(LPDIENUMCREATEDEFFECTOBJECTSCALLBACK, LPVOID, DWORD) { return DI_OK; }
    STDMETHOD(Escape)(LPDIEFFESCAPE) { return DIERR_UNSUPPORTED; }
    STDMETHOD(Poll)() { return DI_OK; }
    STDMETHOD(SendDeviceData)(DWORD, LPCDIDEVICEOBJECTDATA, LPDWORD, DWORD) { return DI_OK; }
    STDMETHOD(EnumEffectsInFile)(LPCSTR, LPDIENUMEFFECTSINFILECALLBACK, LPVOID, DWORD) { return DI_OK; }
    STDMETHOD(WriteEffectToFile)(LPCSTR, DWORD, LPDIFILEEFFECT, DWORD) { return DIERR_UNSUPPORTED; }
    STDMETHOD(BuildActionMap)(LPDIACTIONFORMATA, LPCSTR, DWORD) { return DIERR_UNSUPPORTED; }
    STDMETHOD(SetActionMap)(LPDIACTIONFORMATA, LPCSTR, DWORD) { return DIERR_UNSUPPORTED; }
    STDMETHOD(GetImageInfo)(LPDIDEVICEIMAGEINFOHEADERA) { return DIERR_UNSUPPORTED; }
};

struct Input : IDirectInput8A {
    LONG refs = 1;
    STDMETHOD(QueryInterface)(REFIID, void** p) { *p = this; AddRef(); return S_OK; }
    STDMETHOD_(ULONG, AddRef)() { return ++refs; }
    STDMETHOD_(ULONG, Release)() { return refs > 1 ? --refs : 1; }
    STDMETHOD(CreateDevice)(REFGUID g, LPDIRECTINPUTDEVICE8A* out, LPUNKNOWN) {
        bool m = IsEqualGUID(g, GUID_SysMouse), k = IsEqualGUID(g, GUID_SysKeyboard); say("CreateDevice %s", m ? "mouse" : k ? "keyboard" : "other");
        if (!m && !k) { *out = NULL; return DIERR_DEVICENOTREG; }
        *out = new Device(m); return DI_OK;
    }
    STDMETHOD(EnumDevices)(DWORD, LPDIENUMDEVICESCALLBACKA, LPVOID, DWORD) { return DI_OK; }
    STDMETHOD(GetDeviceStatus)(REFGUID) { return DI_OK; }
    STDMETHOD(RunControlPanel)(HWND, DWORD) { return DI_OK; }
    STDMETHOD(Initialize)(HINSTANCE, DWORD) { return DI_OK; }
    STDMETHOD(FindDevice)(REFGUID, LPCSTR, LPGUID) { return DIERR_DEVICENOTREG; }
    STDMETHOD(EnumDevicesBySemantics)(LPCSTR, LPDIACTIONFORMATA, LPDIENUMDEVICESBYSEMANTICSCBA, LPVOID, DWORD) { return DI_OK; }
    STDMETHOD(ConfigureDevices)(LPDICONFIGUREDEVICESCALLBACK, LPDICONFIGUREDEVICESPARAMSA, DWORD, LPVOID) { return DI_OK; }
};

extern "C" HRESULT WINAPI Create(HINSTANCE, DWORD version, REFIID, LPVOID* out, LPUNKNOWN) {
#pragma comment(linker, "/EXPORT:DirectInput8Create=_Create@20")
    say("DirectInput8Create %lx", version); *out = new Input;
    return DI_OK;
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD why, LPVOID) {
    if (why == DLL_PROCESS_ATTACH) { InitializeCriticalSection(&cs); char p[MAX_PATH]; GetModuleFileNameA(h, p, MAX_PATH); if (char* s = strrchr(p, '\\')) strcpy(s + 1, "input.log"); logfile = fopen(p, "w"); say("loaded");
        replace("CreateFontA", my_CreateFontA, "gdi32.dll"); replace("CreateFontIndirectA", my_CreateFontIndirectA, "gdi32.dll"); replace("IsDBCSLeadByte", my_IsDBCSLeadByte, "kernel32.dll");
        replace("TextOutA", my_TextOutA, "gdi32.dll"); replace("ExtTextOutA", my_ExtTextOutA, "gdi32.dll"); replace("DrawTextA", my_DrawTextA); replace("GetTextExtentPoint32A", my_GetTextExtentPoint32A, "gdi32.dll"); replace("GetGlyphOutlineA", my_GetGlyphOutlineA, "gdi32.dll");
        *(FARPROC*)&real_MultiByteToWideChar = GetProcAddress(GetModuleHandleA("kernelbase.dll"), "MultiByteToWideChar"); replace("MultiByteToWideChar", my_MultiByteToWideChar, "kernel32.dll");
        LARGE_INTEGER f; QueryPerformanceFrequency(&f); ticks = f.QuadPart; InitializeCriticalSection(&clock_cs); LoadLibraryA("winmm.dll");
        *(FARPROC*)&real_clock = GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtQueryPerformanceCounter");
        replace("timeGetTime", my_timeGetTime, "winmm.dll"); replace("QueryPerformanceCounter", my_QueryPerformanceCounter, "kernel32.dll"); replace("GetTickCount", my_GetTickCount, "kernel32.dll"); }
    return TRUE;
}
