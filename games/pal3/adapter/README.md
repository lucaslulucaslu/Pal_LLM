# 《仙剑奇侠传三》的转接件

游戏直接读键盘鼠标的硬件，窗口不在最前面就什么也听不见，玩家的按键和点击送不进去。`dinput8.cpp` 编译出一个 `dinput8.dll`，放在 `PAL3.exe` 旁边，游戏会先用它，不用系统的那个。它管三件事：

- **输入**：把发给游戏窗口的键盘、鼠标消息转给游戏，窗口在后台也收得到。你的鼠标和正在用的窗口不受影响。
- **时钟**：玩家思考时整个游戏停住，这段时间不算给游戏。没有它，游戏一放开就把停住的时间全补上，怪物会瞬间走到面前。
- **文字**：Windows 不是中文时，游戏里的中文照样显示。

它不读也不改游戏的数据，做了什么记在旁边的 `input.log` 里。

## 装法

用的是 [Steam 版](https://store.steampowered.com/app/1536070)。仓库里不含游戏，也不含编译好的 dll。

1. 从 Steam 启动一次游戏再关掉，让它写好自己的注册表项。
2. 把整个游戏文件夹复制一份，下面都改这份副本，原来的安装不动。
3. 改副本里的两个设置文件：
   - `config.ini`：`fullscreen=0`
   - `DxWnd v2_05_64_build\dxwnd.ini`：`sizx0=800`、`sizy0=600`；`posx0`、`posy0` 是窗口左上角在屏幕上的位置，随意。工具包只认 800x600 的画面。
4. 装好 Visual Studio 的 C++ 生成工具，运行 `build.bat`，把得到的 `dinput8.dll` 复制到副本里，放在 `PAL3.exe` 旁边。
5. 开着 Steam，在副本的文件夹里用 PowerShell 启动：

   ```powershell
   $env:SteamAppId = "1536070"; $env:SteamGameId = "1536070"
   Start-Process ".\DxWnd v2_05_64_build\dxwnd.exe" -ArgumentList "/R:1", "/Q" -WorkingDirectory ".\DxWnd v2_05_64_build"
   ```

   要经过游戏自带的 DxWnd 启动。直接打开 `PAL3.exe` 会把主屏幕的分辨率切掉。
6. 停在标题画面，回到本仓库运行 `uv run pal-llm --game pal3 check`。

这些步骤是照我们自己装的过程写的，还没有在别的电脑上试过。
