# Pal LLM

让多模态大模型**只看屏幕**玩《仙剑奇侠传》（Win95 版）。不读内存、不给地图数据，用来测试 LLM 在纯视觉条件下的极限。

## 给模型的"人类同等"辅助（全部来自屏幕像素）

- 截取游戏窗口客户区，像素风无损放大
- 坐标网格（A1 = 左上）+ 斜视角方向罗盘（UP ↗ RIGHT ↘ DOWN ↙ LEFT ↖）
- 上一帧画面 + 帧差百分比：告诉模型"刚才的操作有没有效果"，连续无效会提示卡住
- 笔记本 / 当前目标 / 对话记录：保存在 `state/memory.json`，跨次运行延续
- 方向键改为"按住 N 毫秒"（短按往往不移动）

## 使用

```powershell
uv sync
uv run pal-llm snap                          # 检查窗口截取和叠加效果（存到 runs/snaps）
uv run pal-llm try --provider all            # 三家各决策一次，不按键，用于对比
uv run pal-llm try --image runs/snaps/x.png  # 对保存的截图做决策
uv run pal-llm run --provider claude --budget 2      # 开始玩，花到 $2 停止
uv run pal-llm run --provider gemini --dry-run       # 只思考不按键
uv run pal-llm run --provider openai --fresh         # 清空笔记重新开始
```

常用参数：`--model`、`--effort low|medium|high`、`--max-steps`、`--window "标题前缀"`、`--image-width`、`--no-overlay`。

每次运行的日志在 `runs/<时间>/`：`steps.jsonl`（每步决策、token、费用）和 `frames/`（发给模型的原图）。

## 结构

| 文件 | 作用 |
|---|---|
| `pal_llm/agent.py` | 主循环：截图 → 询问模型 → 按键 → 帧差 |
| `pal_llm/providers/` | Claude / OpenAI / Gemini 统一接口（结构化输出） |
| `pal_llm/prompts.py` | 系统提示（静态，可缓存）和每步上下文 |
| `pal_llm/vision.py` | 放大、网格罗盘叠加、帧差 |
| `pal_llm/screen.py` / `controls.py` | 窗口截取（DPI 感知）/ DirectInput 按键 |
| `pal_llm/schemas.py` | 模型输出格式 |
| `legacy_v1/` | 旧版代码，确认不需要后可删除 |
