# Pal LLM

让 Claude **只看屏幕**玩《仙剑奇侠传》（Win95 版），并把整个过程录成视频。不读内存、不读游戏文件、不查攻略。

*An agent that plays a 1995 Chinese RPG from screen pixels alone: no memory reading, no game files, no walkthrough. A second agent, the "engineer", repairs and extends the player's tools from the recordings. Windows 11 only; the documentation is in Chinese.*

- **玩家**：Claude 看画面、拿主意、下指令；程序负责看清屏幕、走路、翻对话、画地图、下战斗指令。
- **工程师**：玩家觉得工具不对劲时留一句话，另一个 Claude 从录像里查原因、改程序、写测试，过了关才换上。
- **录像**：游戏画面、游戏声音、对话、小地图、笔记本全部录下，随时可以排成 1920x1080 的视频。

## 需要什么

| | |
|---|---|
| 系统 | Windows 11（要用它停住和放开游戏进程的功能） |
| 游戏 | Steam 版《仙剑奇侠传》（[商店页](https://store.steampowered.com/app/1546570)），用里面的 Win95 版。本仓库不含游戏 |
| Claude | 装好并登录 [Claude Code](https://code.claude.com)，用自己的订阅；或者一个 API key |
| 工具 | [uv](https://docs.astral.sh/uv/)（会自动装好 Python 3.12 和依赖） |
| 磁盘 | 录像每小时约 0.6 GB |

## 安装

```powershell
git clone https://github.com/lucaslulucaslu/Pal_LLM.git
cd Pal_LLM
uv sync
```

1. **Claude**：在终端运行 `claude`，用 `/login` 登录。想改用 API，就把 `.env.example` 复制成 `.env` 填上 key，之后每条命令加 `--auth api`。
2. **游戏**：从 Steam 启动，选 Win95 版，停在标题画面，或者读好想接着玩的存档。用窗口模式，不要全屏。
3. **检查**：`uv run pal-llm check` 会逐项查一遍，哪里不对就告诉你怎么改。

游戏的设置在 `steamapps\common\PAL\PAL98\sdlpal.cfg`，本项目用的是：`FullScreen=0`、`WindowWidth=1024`、`WindowHeight=768`、`KeepAspectRatio=1`、`EnableGLSL=0`、`EnableHDR=0`。

## 开始玩

```powershell
uv run pal-llm run                  # 一直玩，任一订阅额度用到 80% 就停
uv run pal-llm run --minutes 180    # 玩三小时
uv run pal-llm run --actions 50     # 只做 50 个动作
uv run pal-llm run --usage-stop 0.5 # 额度用到 50% 就停
uv run pal-llm stop                 # 从另一个终端叫停：做完手上的动作、写好交接和笔记本再停
```

第一次运行会从标题画面开新游戏。之后每次都从笔记本、地图和当前画面接着玩。想从头再来，把 `state/` 改名或删掉，让游戏回到标题画面。

- **第一场战斗**：程序会先把四个战斗指令各按几下（约五秒），记住图标的样子，存进 `looks/`，以后不再重复。仓库里不带任何游戏图片。
- **照常用电脑**：游戏窗口可以被别的窗口盖住，不用在最前面。不要最小化，不要锁屏，不要让电脑睡眠。
- **关显示器**：双击 `关显示器.bat`（或 `uv run pal-llm dark`）。游戏和录制照常，按任意键或明显移动鼠标就亮回来。它让显示器自己关屏，显示器要支持 DDC/CI。如果是 Windows 关的屏，录到的画面会停住。
- **存档**：程序轮流使用进度二到五，**进度一永远不动**。自己的存档请放在进度一，或者先备份游戏的 `SAVE` 文件夹。
- **游戏显示“未响应”**：模型思考时整个游戏是停住的，这很正常，不要选“关闭程序”。万一本程序崩溃，Windows 会自动放开游戏。
- **花费**：Claude Opus 5.6、medium 时，每小时约 420 个动作，按 API 价折合约 17 美元。用订阅时算在套餐额度里。
- **订阅登录只供本人使用**，不要把带登录的程序给别人用。

## 工程师

玩家发现工具做的和说的不一样，或者想要一个新工具，会用 `tell_engineer` 留话，然后自己先想办法绕过去。留话存在 `state/problems.jsonl`。

```powershell
uv run pal-llm season --hours 8                  # 玩八小时，工程师同时在旁边修
uv run pal-llm season --hours 8 --minutes 90 --usage-stop 0.5   # 每段一个半小时；额度用到 50% 就停
uv run pal-llm engineer                          # 不玩，只处理玩家留下的话
uv run pal-llm engineer --note "……" --at 1520    # 你自己也可以留话：最近一次录像的第 1520 秒有问题
```

`season` 把时间分成一段一段。玩家玩的时候，工程师在一份副本上干活，互不打扰；做好的改动在两段之间换上。

工程师的活有三个来源：

- 玩家的留话。
- 工程师查一个毛病时顺带发现的别的毛病。
- 例行检查：玩家常常绕过毛病而不说，所以一段里没有留话、但有 5 个以上动作没办成时，会把这些动作列给工程师看。

每件活的原因和结果都会记下来，以后的工程师看得到。时间不够没做完的，改了一半的程序和查到的东西会交给下一次接着做。同一件事试三次都没成，就告诉玩家继续绕过去。

工程师在 `workshop/<时间>/` 里改一份副本，不直接碰正在用的程序。改动要过这几关才换上：

1. 原有的测试全部通过。
2. 每处改动都有新测试，而且旧程序过不了、新程序能过。
3. 用新旧两份程序看以前录像里的几百张画面，看法变了的不能超过 3%，变了的拼成一张图让它亲眼核对。
4. 不能变慢，不能碰评判它的那些文件，不能用上网、开新程序之类的功能。

换上以后，下一段要是明显变差或者程序坏了，`season` 会自动退回原来的程序，并把这件事告诉工程师。

它的脚本在受限的环境里跑：只能读写工作间、读录像，不能上网，不能开别的程序或子进程，每次最多跑三分钟。这是防出错的护栏，不是防恶意代码的沙箱。

和玩家一样，工程师只能依据画面，而且只管工具，不许替玩家想剧情、找路、定打法。

## 做成视频

每次运行都会自动录下素材（不想录就加 `--no-record`）。之后随时可以生成视频，换版式也不用重玩：

```powershell
uv run pal-llm video                              # 最近一次运行
uv run pal-llm video runs/A runs/B --out 全集.mp4   # 把几次运行接成一个视频
uv run pal-llm video runs/A --steps 10-30         # 只要第 10 到 30 步
```

左上是游戏，右边是小地图和对话，下面一排是笔记本的四个部分。模型思考的时间全部剪掉；思考时游戏和声音一起停住，所以剪完音乐仍是连着的。

声音只录游戏自己的，录的时候听不到：程序把游戏在“音量合成器”里的音量压到 0.1%，录下后再放大还原，结束时恢复原来的设置。途中想听，把滑块拉上去就行，录音不受影响。

## 框架

```mermaid
flowchart LR
    game["游戏窗口"] -- 画面 --> see["看清屏幕<br/>vision · battle · world"]
    see --> act["动作<br/>game"]
    act -- 按键 --> game
    act <--> tools["工具<br/>tools · shortcuts"]
    tools <--> player(["玩家 Claude<br/>agent · prompts"])
    player <--> notes[("笔记本 · 地图 · 快捷动作<br/>state/")]
    act --> rec[("录像<br/>runs/")]
    rec --> video["视频<br/>video"]
    player -- 留话 --> eng(["工程师 Claude<br/>engineer/"])
    rec --> eng
    eng -- 过关的改动 --> tools
```

**一步是怎么走的**：模型选一个工具，比如“走到画面上这个位置”。程序放开游戏，按住方向键，靠背景滚动数格子，撞墙就记下来绕路，遇到对话就一页页翻完，然后停住游戏，把新画面、文字和结果交给模型。

| 模型的工具 | 程序做的事 |
|---|---|
| `walk_to` / `walk_steps` / `walk_on_map` / `travel_to` | 走路、绕路、穿过认识的区域；走出地图时记录出口通向哪里 |
| `walk_legs` | 一口气连走几段，先关掉战斗后的提示就走，不等画面停稳；甩开追兵时用（工程师按玩家的要求做的） |
| `talk_to` / `interact` | 走到人或物旁边，转身、按空格，把对话翻完拼成一张图 |
| `battle_orders` / `battle_round` | 给每个人下指令，每按一键都对照屏幕；报告打出的数字和剩下的体力、真气 |
| `press_keys` / `wait` / `look` | 菜单按键、等待、只看画面 |
| `save_game` / `load_game` | 看着光标操作存读档菜单 |
| `view_map` / `mark_place` / `name_area` | 把看过的画面拼成地图，标记地点；看得见、像是能走、却还没走过的地面涂成蓝色，还没看完的边缘标橙点，拿不准的用紫色（只按颜色猜）；树洞、楼梯这类通回同一张地图的出口，用线连到出来的地方 |
| `make_shortcut` / `run_shortcut` / `drop_shortcut` | 模型把常做的一串动作存成自己的新工具 |
| `tell_engineer` | 给工程师留话 |
| `edit_journal` / `write_journal` | 笔记本（任务、地点、剧情、经验）：只改几句 / 整块重写一个部分 |

几条设计上的决定：

- **只看像素**。位移靠比较前后画面，对话框靠文字颜色和 ▼ 箭头识别，战斗数字靠字形。模型没有文件、终端和网络，只有上面这些工具。
- **思考时游戏停住**。程序让 Windows 停住整个游戏进程，路人不会走开，怪物不会趁机撞上来，音乐从停下的那个音接着放。程序也趁这时比对旧地图，看是不是从另一头绕回了去过的地方：先按画面里的细小图案挑出最像的 20 张，再逐格细比，地图多了也不会变慢。
- **对话定期换新，换的时候不停下来等**。每 60 个动作换一次，避免上下文越来越长；笔记本、地图和一份交接会带过去。旧对话先写交接，新对话马上接着玩，旧对话再在后台更新笔记本，这时它已经碰不到游戏。改了哪几行会告诉新对话；两边同时改也不会互相盖掉。
- **打法自己想**。程序只给事实（每回合的数字）和停下来想的时机（输了一仗、很久没有进展），不给答案。

## 文件

| 路径 | 内容 |
|---|---|
| `pal_llm/agent.py` | 主循环：登录方式、对话轮换和交接、用量和时间上限 |
| `pal_llm/tools.py` · `prompts.py` | 模型能用的工具 · 提示词 |
| `pal_llm/shortcuts.py` · `problems.py` · `journal.py` | 模型自己做的快捷动作 · 给工程师的留话 · 笔记本 |
| `pal_llm/game.py` · `battle.py` | 动作：走路、对话、存读档 · 战斗 |
| `pal_llm/world.py` | 地图：拼图、定位、寻路、区域之间的连接 |
| `pal_llm/vision.py` · `probes.py` | 识别屏幕，生成给模型看的图 · 对照新旧程序时比较什么 |
| `pal_llm/screen.py` · `controls.py` | 截取、停住和放开游戏窗口 · 把按键直接发给它 |
| `pal_llm/recorder.py` · `sound.py` · `video.py` | 录画面和事件 · 录声音 · 排成视频 |
| `pal_llm/check.py` · `monitors.py` · `config.py` · `cli.py` | 环境检查 · 显示器 · 设置 · 命令行 |
| `engineer/` | 工程师：对话 `agent.py`、工作间和关卡 `job.py`、受限环境 `cage.py`、看录像 `lab.py` · `replay.py`、边玩边修 `season.py` |
| `exam/` | 给工程师出的考题（见下） |
| `tests/` | 自动测试，用假的游戏窗口，不需要装游戏 |
| `state/` | 笔记本、地图、存档记录、快捷动作、留话（不进 git） |
| `looks/` | 程序从你自己的游戏里学到的图标（不进 git） |
| `runs/<时间>/` | 每次运行的事件 `steps.jsonl`、无损画面 `game.mkv`、声音 `sound.mka`、地图、模型看到的每张图（不进 git） |

设置都有默认值，可以在 `.env` 里改：`PAL_MODEL`、`PAL_EFFORT`（玩家）、`PAL_ENGINEER_EFFORT`、`PAL_AUTH`、`PAL_WINDOW_TITLE`。

## 开发

```powershell
uv run pytest                                 # 自动测试，约一分钟
uv run python exam/sit.py red brown still     # 考工程师，要有当时的录像，会用掉订阅额度
```

**考试**：把以前真正修过的毛病放回一份副本，拿掉相关的测试，只给工程师当时的录像和玩家的一句话。改完后用它没见过的原版测试判分。

改了玩家或工程师，请同时更新这份 README。

## 换一个游戏

目标是换游戏时不用重写，但现在只在《仙剑》上试过。

**第一次适配要人来做**，工程师还不会：它的关卡要求原有测试全部通过、旧录像的看法基本不变，而这些都是《仙剑》的。适配好、换上新游戏的测试以后，小毛病和新工具照常由工程师处理。

- **不用改**：`agent`、`shortcuts`、`problems`、`journal`、`recorder`、`sound`、`video` 的大部分、`screen`、`engineer/`。
- **要改**：`vision` 和 `battle`（对话框、菜单、战斗画面长什么样）、`game` 里的存读档菜单、`prompts`（游戏介绍和操作说明）。
- **看情况**：`world` 适合镜头跟着主角、按格子走的 2D 游戏，换一种视角要改 `add`、`to_px`、`tile_at` 这几个函数。

## 已知的限制

- 只支持 Windows 11 和上面那个版本的游戏。
- 游戏窗口最小化、锁屏、Windows 关屏时录不了。
- 每走一步都要等模型想好，实际时间比人玩长得多。

## 许可证

代码用 [MIT 许可证](LICENSE)。游戏的画面、音乐和名称属于各自的权利人，不在许可范围内；公开自己录的视频前，请自行确认可以使用。
