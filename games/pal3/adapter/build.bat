@echo off
rem Builds dinput8.dll from dinput8.cpp. Needs the C++ build tools of Visual Studio (32-bit, as the game is).
setlocal
cd /d "%~dp0"
set "FIND=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%FIND%" (echo Visual Studio Build Tools not found & exit /b 1)
for /f "usebackq tokens=*" %%i in (`"%FIND%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS (echo The C++ build tools are not installed & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvarsall.bat" x86 >nul || exit /b 1
cl /nologo /O2 /MT /W3 /EHsc /LD /utf-8 dinput8.cpp /Fe:dinput8.dll || exit /b 1
del dinput8.obj dinput8.exp dinput8.lib
