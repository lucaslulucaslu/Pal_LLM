# 让《重生2我独自逆袭》在后台玩

游戏要点哪里，是去问 Windows 鼠标在哪里，不看发给窗口的点击。窗口不在最前面时，玩家的点击就落在你的真鼠标那边。`version.cpp` 编译出一个 `version.dll`，放在游戏的程序旁边，游戏会先用它，不用系统的那个。窗口在后台时，它告诉游戏鼠标就在玩家点的地方；窗口在最前面时一切照旧。它不读也不改游戏的数据，做了什么记在旁边的 `version_adapter.log` 里。

`start.py` 不动你装的游戏，在它旁边做一份分身再打开：

- 分身的文件是硬链接，几十个 GB 的片子不会再占一份地方。
- 分身改了一个字的名字（重生2我独自逆甲），所以存档和设置都是它自己的，碰不到你的存档。
- 窗口是 1920x1080，声音滑块关小，录像照样录得到声音。

## 用法

用的是 [Steam 版](https://store.steampowered.com/app/3816120)。录像用显卡压缩，要有 NVIDIA 显卡。

1. 装好 Visual Studio 的 C++ 生成工具，运行这个文件夹里的 `build.bat`，得到 `version.dll`。仓库里不含编译好的。
2. 开着 Steam，在本仓库里运行：

   ```powershell
   uv run python games/rebirth2/adapter/start.py "D:\SteamLibrary\steamapps\common\重生2我独自逆袭"
   ```

3. 第一次打开时，分身的设置是全新的：在游戏的设置里把“语言选择”和“字幕语言”都选成中文，看一眼“显示模式”是不是窗口，然后回到主菜单。画面大小不用管，脚本已经定好。
4. 开始玩：

   ```powershell
   uv run --with windows-capture python -m games.rebirth2.play --minutes 30
   ```

`play` 后面的选项和 `pal-llm run` 一样。不要用 `pal-llm run`：那样用的是普通的录像办法，一秒只取 20 张 1280x720 的画面，不会在选项和小游戏冒出来时自动停住游戏。

窗口可以被盖住，不要最小化。

- **成就算在你的账号上**：分身也用你的 Steam 账号登录，玩出来的成就会解锁在你名下。
- **游戏更新以后**：关掉分身，把游戏旁边的 `rebirth2` 文件夹删掉，再运行一次 `start.py`。删的只是链接，原来的游戏还在；存档在别处，也还在。
- **拿掉分身**：删掉 `rebirth2` 文件夹。存档在 `%USERPROFILE%\AppData\LocalLow\ProudmateEntertainment\重生2我独自逆甲`。

这些步骤还没有在别的电脑上试过。
