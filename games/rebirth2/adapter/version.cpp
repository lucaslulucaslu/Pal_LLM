// 《重生2》分身的鼠标转接件。游戏问 Windows 鼠标在哪里，所以在后台时点不中。这个 version.dll 放在分身的文件夹里，代替系统的那个：
// 窗口不在最前面时，告诉游戏鼠标在程序发来的位置，不动用户的真鼠标。窗口在最前面时一切照旧。只管鼠标位置，不读也不改游戏的数据。
#define _CRT_SECURE_NO_WARNINGS
#define VER_H
#include <windows.h>
#include <windowsx.h>
#include <stdio.h>
#pragma comment(lib, "user32.lib")
#define PASS(n) __pragma(comment(linker, "/export:" #n "=C:\\Windows\\System32\\version." #n))
PASS(GetFileVersionInfoA) PASS(GetFileVersionInfoByHandle) PASS(GetFileVersionInfoExA) PASS(GetFileVersionInfoExW) PASS(GetFileVersionInfoSizeA)
PASS(GetFileVersionInfoSizeExA) PASS(GetFileVersionInfoSizeExW) PASS(GetFileVersionInfoSizeW) PASS(GetFileVersionInfoW) PASS(VerFindFileA) PASS(VerFindFileW)
PASS(VerInstallFileA) PASS(VerInstallFileW) PASS(VerLanguageNameA) PASS(VerLanguageNameW) PASS(VerQueryValueA) PASS(VerQueryValueW)

static FILE* logfile; static HWND window; static HHOOK hook; static volatile LONG px = -1, py = -1;  // in the window
static void say(const char* f, ...) { if (!logfile) return; va_list a; va_start(a, f); vfprintf(logfile, f, a); fputc('\n', logfile); fflush(logfile); va_end(a); }
static bool away() { return window && GetForegroundWindow() != window; }

static LRESULT CALLBACK seen(int code, WPARAM removed, LPARAM l) {
    MSG* m = (MSG*)l;
    if (code == HC_ACTION && m->hwnd == window && away()) {
        if (m->message >= WM_MOUSEFIRST && m->message <= WM_MOUSELAST) {
            INPUT_MESSAGE_SOURCE src;
            if (GetCurrentInputMessageSource(&src) && src.originId != IMO_UNAVAILABLE) m->message = WM_NULL;  // the user's mouse passing over the window
            else if (m->message != WM_MOUSEWHEEL) { px = GET_X_LPARAM(m->lParam); py = GET_Y_LPARAM(m->lParam); }
        } else if (m->message == WM_MOUSELEAVE) m->message = WM_NULL;
    }
    return CallNextHookEx(hook, code, removed, l);
}
static BOOL WINAPI my_GetCursorPos(LPPOINT p) {
    if (!window) {  // asked for the first time: the window is there
        HWND h = FindWindowExW(NULL, NULL, L"UnityWndClass", NULL); DWORD pid = 0;
        while (h && (GetWindowThreadProcessId(h, &pid), pid != GetCurrentProcessId())) h = FindWindowExW(NULL, h, L"UnityWndClass", NULL);
        if (h) { window = h; hook = SetWindowsHookExW(WH_GETMESSAGE, seen, NULL, GetWindowThreadProcessId(h, NULL)); say("window %p hook %p", h, hook); }
    }
    if (!away()) return GetCursorPos(p);
    p->x = px; p->y = py; return ClientToScreen(window, p);
}
static BOOL WINAPI my_SetCursorPos(int x, int y) { return away() ? TRUE : SetCursorPos(x, y); }
static BOOL WINAPI my_ClipCursor(const RECT* r) { return away() ? TRUE : ClipCursor(r); }

static void replace(HMODULE m, const char* dll, const char* name, void* with) {
    BYTE* b = (BYTE*)m; auto nt = (IMAGE_NT_HEADERS*)(b + ((IMAGE_DOS_HEADER*)b)->e_lfanew);
    auto i = (IMAGE_IMPORT_DESCRIPTOR*)(b + nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress);
    for (; i->Name; i++) if (!_stricmp((char*)b + i->Name, dll)) {
        auto n = (IMAGE_THUNK_DATA*)(b + i->OriginalFirstThunk), f = (IMAGE_THUNK_DATA*)(b + i->FirstThunk);
        for (; n->u1.AddressOfData; n++, f++) if (!IMAGE_SNAP_BY_ORDINAL(n->u1.Ordinal) && !strcmp(((IMAGE_IMPORT_BY_NAME*)(b + n->u1.AddressOfData))->Name, name)) {
            DWORD old; VirtualProtect(&f->u1.Function, 8, PAGE_READWRITE, &old); f->u1.Function = (ULONGLONG)with; VirtualProtect(&f->u1.Function, 8, old, &old); say("replaced %s", name); return;
        }
    }
    say("not found: %s", name);
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD why, LPVOID) {
    if (why != DLL_PROCESS_ATTACH) return TRUE;
    wchar_t exe[MAX_PATH]; GetModuleFileNameW(NULL, exe, MAX_PATH);
    HMODULE u = GetModuleHandleW(L"UnityPlayer.dll");
    if (!u || !wcsstr(exe, L"rebirth2")) return TRUE;  // a helper program, or not our copy
    logfile = _wfopen(L"version_adapter.log", L"w");
    replace(u, "USER32.dll", "GetCursorPos", my_GetCursorPos); replace(u, "USER32.dll", "SetCursorPos", my_SetCursorPos); replace(u, "USER32.dll", "ClipCursor", my_ClipCursor);
    return TRUE;
}
