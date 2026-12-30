# 《仙剑奇侠传三》的转接件

游戏直接读键盘鼠标的硬件，窗口不在最前面就什么也听不见，玩家的按键和点击送不进去。`dinput8.cpp` 编译出一个 `dinput8.dll`，放在 `PAL3.exe` 旁边，游戏会先用它，不用系统的那个。它管四件事：

- **输入**：把发给游戏窗口的键盘、鼠标消息转给游戏，窗口在后台也收得到。你的鼠标和正在用的窗口不受影响。
- **后台**：窗口一不在最前面，游戏就停住不画了。转接件不让它知道自己被盖住，它就一直玩下去。
- **时钟**：玩家思考时整个游戏停住，这段时间不算给游戏。没有它，游戏一放开就把停住的时间全补上，怪物会瞬间走到面前。时钟从游戏打开时数起：电脑连开几天以后，游戏按开机时间算会算不准，雪见、紫萱的武器拖影就一直留在画面上（原因是 [PAL3patch](https://github.com/zhangboyang/PAL3patch) 的作者查出来的）。画面限在每秒 60 张，游戏是按这个做的：不限的话它跟着主屏的刷新率跑，超过 120 时龙葵的攻击会卡住。
- **文字**：Windows 不是中文时，游戏里的中文照样显示。

它不读也不改游戏的数据，做了什么记在旁边的 `input.log` 里。

## 装法

用的是 [Steam 版](https://store.steampowered.com/app/1536070)，加上 zhangboyang 做的分辨率补丁 [PAL3patch v5.1](https://github.com/zhangboyang/PAL3patch/releases)。有了补丁，窗口是 1600x1200，正好是原来 800x600 的两倍：录像用大画面（`film.mkv`），玩家和工具看的是缩回 800x600 的（`game.mkv`）。仓库里不含游戏和补丁，也不含编译好的 dll。

1. 从 Steam 启动一次游戏再关掉，让它写好自己的注册表项。
2. 把整个游戏文件夹复制一份，下面都改这份副本，原来的安装不动。
3. 副本的 `config.ini` 里改成 `fullscreen=0`。
4. 装补丁：先把副本里的 `PAL3.dll` 改名为 `PAL3unpack.dll`，再从补丁的压缩包里复制 `PAL3.dll`、`PAL3patch.dll`、`PAL3patch.conf` 和 `simsun.ttc` 过来。
5. `PAL3patch.conf` 里改这几项，其余不动：

   ```ini
   showabout=0
   game_resolution=1600x1200
   game_windowed=1
   game_fpslimit=60,60
   clipcursor=0
   softcursor=1
   uiscalefactor=large
   softcursor_scalefactor=large
   fixcombatui_scalefactor=large
   fixcombatui_scaletype=full
   fixsceneui_uiscalefactor=large
   fixsceneui_textscalefactor=large
   fixsceneui_iconscalefactor=large
   regredirect=2
   reginstalldir=0
   loadplugins=0
   topmost=0
   setlocale=1
   ```

6. 装好 Visual Studio 的 C++ 生成工具，运行 `build.bat`，把得到的 `dinput8.dll` 复制到副本里，放在 `PAL3.exe` 旁边。
7. 开着 Steam，在副本的文件夹里用 PowerShell 启动：

   ```powershell
   $env:SteamAppId = "1536070"; $env:SteamGameId = "1536070"
   Start-Process ".\PAL3.exe"
   ```

8. 停在标题画面，回到本仓库运行 `uv run pal-llm --game pal3 check`。

窗口可以被盖住，不要最小化。玩的时候别改屏幕的分辨率和刷新率。

不装补丁也能玩，画面是 800x600：跳过第 4、5 步，把 `DxWnd v2_05_64_build\dxwnd.ini` 里的 `sizx0`、`sizy0` 改成 800 和 600，再从那个文件夹运行 `dxwnd.exe /R:1 /Q`，由它启动游戏。这时直接打开 `PAL3.exe` 会把主屏幕的分辨率切掉。

这些步骤是照我们自己装的过程写的，还没有在别的电脑上试过。
