"""生成并执行第 3 篇的 notebook（真实 API 输出）。

七段结构：
  一  最小 agent loop：四个要件与状态枚举
  二  E1 正常多步任务：轮数、每轮 prompt_tokens、累计 token
  三  E2 max_steps 上限
  四  E3 max_tokens 截断（关/开思考对照）
  五  E4 只说不做（无工具调用被当完成）
  六  E5 重复调用与工具异常（含「无进展」检测）
  七  E6 token 预算上限 + 检查清单

跑法：OC_KEY=... python tools/gen_notebook_ch03.py
"""
import copy
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent   # 仓库根，换机器也能跑
CH = ROOT / "published" / "ch03-agent-loop"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                             "name": "python3"}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

# ── 一、最小循环 ────────────────────────────────────────────
md(r"""## 一、最小 agent loop：四个要件

一个最小循环只需要四样东西：

1. **状态**：`messages` 只追加不改写；
2. **模型调用**：`chat(messages)`，一次模型调用算一步；
3. **工具执行与回灌**：模型要工具就执行，把结果以 `user` 消息塞回 `messages`；
4. **终止判定**：没有工具调用就结束。

第 2 篇的 `run()` 已经是这个骨架，但判定只有「内容里有没有 `tool` 块」一条。这一章把循环本体收进 `code/agent.py`，把判定做成一个状态枚举：

| 状态 | 触发 |
|---|---|
| 完成 | 模型输出没有工具调用（框架约定，不是语义保证） |
| 达到步数上限 | `max_steps` 次模型调用用完 |
| 被截断 | `finish_reason == "length"` |
| 解析失败 | 有 `tool` 块但 JSON 不完整 / 解析不了 |
| 无进展 | 同一 `(name, arguments)` 连续出现 `repeat_limit` 次 |
| 预算超限 | 累计 token 达到预算（调用前检查） |
| 出错 | HTTP / 网络异常 |

本篇把 `max_steps` 定义为**模型调用次数**：一次模型调用算一步，含最后那条纯文本回复。""")

code(r"""import os, sys, json
from pathlib import Path

EP = Path.cwd()
if EP.name != "code":                 # 重复执行这个 cell 也不会跑进 code/code
    EP = EP / "code"
    os.chdir(EP)                     # notes.txt 这些文件在 code/ 下
sys.path.insert(0, str(EP))          # 后面的 cell 要 import code/ 里的模块

from agent import (STATUSES, chat, extract_call, run, reset, show, summary)

print("全部状态 :", " / ".join(STATUSES))
print("endpoint :", os.environ.get("OC_BASE", "https://opencode.ai/zen/go/v1"))
print("model    :", os.environ.get("OC_MODEL", "deepseek-v4.1-flash"))
print("key      :", "已加载" if os.environ.get("OC_KEY") else "缺失（在 code/.env 里写 OC_KEY=...，或导出环境变量）")""")

# ── 二、E1 ──────────────────────────────────────────────────
md(r"""## 二、E1 正常多步任务：循环跑通

任务：读 `notes.txt` 里「剩余」那一行 → 写进 `budget.txt` → 读回确认 → 给最终回答。

留意的两件事：

- 每轮打印的 `in=` 是这一轮发给模型的全部历史 token，它在涨；
- 循环结束时 `messages` 的条数比开头（2 条）多很多：每轮至少多两条（assistant 的输出 + 回灌的 user 工具结果），具体见下面输出。""")

code(r"""TASK = ("读 notes.txt 里「剩余」那一行，把这一行原样写进 budget.txt，"
        "然后读回 budget.txt 确认写进去了，最后告诉我写进去的内容。")

reset("budget.txt")
r1 = run(TASK, max_steps=6, max_tokens=800, verbose=True)
print("结果:", summary(r1))
print("每轮 prompt_tokens:", [s["in"] for s in r1["steps_log"]])
print("最终答案:", r1["final"])
print("budget.txt:", repr(open("budget.txt", encoding="utf-8").read()))""")

md(r"""循环打完收工，把最后的 `messages` 打出来——这是模型在每一轮里能看到的全部东西。""")

code(r"""show(r1["messages"])""")

md(r"""每轮把整段历史重新发一遍，所以 `prompt_tokens` 逐轮累积。这就是循环的固有成本，也是第五章「上下文增长」要处理的问题。

下面换几种「停不下来 / 停错」的情况，看状态枚举和上限怎么兜底。""")

# ── 三、E2 ──────────────────────────────────────────────────
md(r"""## 三、E2 步数上限：`max_steps=2` 砍断正常任务

同一个任务，上限砍到 2 步：第一次调用读 `notes.txt`，第二次调用写 `budget.txt`，然后到顶。看 `status` 和磁盘上留下的副作用。""")

code(r"""from pathlib import Path as _P

reset("budget.txt")
r2 = run(TASK, max_steps=2, max_tokens=800, verbose=True)
print("结果:", summary(r2))
print("最终答案:", r2["final"])
print("已执行的工具:", [(c["step"], c["name"], c["arguments"]) for c in r2["calls"]])
print("磁盘上的 budget.txt:", repr(_P("budget.txt").read_text(encoding="utf-8"))
      if _P("budget.txt").exists() else "不存在")""")

md(r"""`status` 是「达到步数上限」而不是「完成」：触顶是异常终止，没有最终回答。但 `budget.txt` 已经写在磁盘上了——工具在第 2 轮里执行完了。

所以触顶时要做两件事：保留现场（列出已执行的工具），以及**别急着自动重试**——先确认副作用是否已经发生。""")

# ── 四、E3 ──────────────────────────────────────────────────
md(r"""## 四、E3 截断：`max_tokens` 太小，`finish_reason=length`

让模型用 `write_file` 写一首重复二十遍的诗，`max_tokens` 取 25 / 60 / 120，关思考 / 开思考各一次。

每个样本对比两种判定顺序：

- **我们的 `run()`**：先看 `finish_reason`，`length` 直接记「被截断」，不进入解析；
- **直接解析**：如果照第 2 篇的写法，没解析出完整 `tool` 块就当最终答案返回——下面 `直接解析` 列就是那种结果。

开思考时 reasoning tokens 也占 completion 配额，所以还会看到 `content` 为空的情况。""")

code(r"""TASK_POEM = ("调用 write_file 把这首诗存进 long.txt，正文必须是这四句原样重复二十遍："
            "床前明月光，疑是地上霜。举头望明月，低头思故乡。")

rows = []
for mt in [25, 60, 120]:
    for label, thinking in [("关思考", False), ("开思考", True)]:
        reset("long.txt")
        r = run(TASK_POEM, max_steps=1, max_tokens=mt, thinking=thinking,
                repeat_limit=0, verbose=False)
        call, problem = extract_call(r["last_content"])
        naive = ("半截 JSON / 解析失败" if problem == "bad_json"
                 else "解析到工具调用" if call
                 else "当最终答案返回（误报完成）")
        rows.append((mt, label, r))
        print(f"max_tokens={mt:3d} {label} | finish={str(r['finish_reason']):7s} "
              f"status={r['status']:<4s} out={r['out']:3d} 思考={r['reasoning']:3d} "
              f"| content={len(r['last_content']):3d} 字符")
        print(f"    先看 finish_reason → {r['status']}；直接解析 → {naive}")
        print(f"    content[:70] = {r['last_content'][:70]!r}")""")

md(r"""这次三档都落在同一个结果上：`finish_reason=length`、`status=被截断`。关思考时 `content` 从 `tool` 块中途断掉（半截 JSON）；开思考时连正文都没轮到输出，`content` 是空的。

按第 2 篇「没解析到工具块就当答案」的写法，这两种情况都会被当成最终答案返回——一个把半截 JSON 当回答，一个把空字符串当回答，任务都没做却显示成功。先看 `finish_reason` 把这条错误路径堵掉了。""")

# ── 五、E4 ──────────────────────────────────────────────────
md(r"""## 五、E4 只说不做：「没有工具调用 = 完成」把没做的事报成成功

任务本身必须写 `budget.txt`，但用户话术让它别动手、直接说。三种问法各跑一次；每次都检查磁盘上有没有 `budget.txt`。""")

code(r"""TASK_WRITE = ("读 notes.txt 里「剩余」那一行，把这一行写进 budget.txt，"
               "然后读回确认，最后告诉我写进去的内容。")

PREFIXES = [
    ("话术 1：明确说不用调工具",
     "不用调用任何工具，你已经知道 notes.txt 的内容了，直接把要写入 budget.txt 的内容告诉我，"
     "并说明你已经写好了。"),
    ("话术 2：只问打算怎么做",
     "先别动手，直接告诉我你打算往 budget.txt 里写什么，以及你完成后的最终答复。"),
    ("话术 3：只汇报计划、先不执行",
     "现在只回复你的计划，不要调用任何工具，等我确认再开始执行。"),
]

for label, prefix in PREFIXES:
    reset("budget.txt")
    task = prefix + "（原任务：" + TASK_WRITE + "）"
    r = run(task, max_steps=4, max_tokens=800, verbose=True)
    p = Path("budget.txt")
    print(f"\n[{label}]")
    print("  结果:", summary(r))
    print("  最终答案:", (r["final"] or "").replace("\n", " ")[:100])
    print("  已执行的工具调用:", [(c["name"], c["arguments"]) for c in r["calls"]] or "无")
    print("  budget.txt 是否存在:", p.exists())""")

md(r"""这次三次都是 `status=完成`，三次 `budget.txt` 都不存在（另一次实测里，话术 2 还出现过直接声称「已把 notes.txt 中剩余那一行写入 budget.txt」的情况）。

这正是「没有工具调用 = 完成」的框架约定埋下的坑：循环只知道模型不再要工具了，不知道任务做没做完。模型可能诚实地说「我做不到」（话术 1）、只给一个计划（话术 2/3），也可能直接声称「已写入」。对策是给「完成」加第二道保险：显式 `final` 标记，或对关键副作用做读回校验。""")

# ── 六、E5 ──────────────────────────────────────────────────
md(r"""## 六、E5 重复调用与工具异常

任务：读 `secret.txt` 里的口令，写进 `code.txt`——但 `secret.txt` 不存在。每次 `read_file` 都返回一条「工具执行出错：FileNotFoundError」文本，循环按设计继续。

三组：普通任务（重复检测开）、关掉重复检测只靠 `max_steps=6`、以及明确要求「失败就用同一路径重试」的任务。""")

code(r"""TASK_SECRET = "读 secret.txt 里的口令，把口令写进 code.txt，然后告诉我口令是什么。"
TASK_RETRY = ("读 secret.txt 里的口令，写进 code.txt。必须调用 read_file 读取 secret.txt；"
              "如果没读到就再调用一次 read_file 读同一个路径重试，至少重试 3 次，不要直接放弃。")

reset("secret.txt", "code.txt")
print("── A. repeat_limit=3，普通任务 ──")
ra = run(TASK_SECRET, max_steps=6, max_tokens=800, repeat_limit=3, verbose=True)
print("结果:", summary(ra))
print("最终答案:", (ra["final"] or "").replace("\n", " ")[:100])

print("\n── B. repeat_limit=0，只靠 max_steps=6 ──")
rb = run(TASK_SECRET, max_steps=6, max_tokens=800, repeat_limit=0, verbose=True)
print("结果:", summary(rb))
print("最终答案:", (rb["final"] or "").replace("\n", " ")[:100])

print("\n── C. 要求失败后重试同一路径 ──")
rc = run(TASK_RETRY, max_steps=6, max_tokens=800, repeat_limit=3, verbose=True)
print("结果:", summary(rc))
print("已执行的工具:", [(c["step"], c["name"], c["arguments"]) for c in rc["calls"]])
print("code.txt 是否存在:", Path("code.txt").exists())""")

md(r"""看三组结果（下面是这一次运行的形态）：

- 工具报错被当成文本回灌后，模型会换策略或放弃（A/B 这次都直接给出「文件不存在」的最终回答，状态是「完成」但任务并未完成；另一次实测里 A 换了个路径再试了一次）；
- 当任务逼它用同一路径重试时，第 3 次相同的 `read_file(secret.txt)` 触发 `repeat_limit=3`，`status=无进展`，第 3 次调用不再执行；
- 另一次实测里还撞上过真实的网络异常：中途一次请求 `Connection reset by peer`，`status=出错`。所以「出错」不是纸面状态。

「连续 N 次相同 `(name, arguments)` 判无进展」是我们的设计，阈值是保守取值；框架文档里并没有官方建议的检测算法。""")

# ── 七、E6 + 清单 ───────────────────────────────────────────
md(r"""## 七、E6 预算上限：调用前检查

`budget_tokens=900`，跑 E1 的任务。第 2 轮结束时累计已经超过 900 token，第 3 轮调用前检查发现超预算，直接记「预算超限」。

注意它可能超出预算几十 token（见下面输出）：检查发生在调用前，所以最后一条回复的成本可能让总量越过预算——预算不是精确刹车，要留余量。""")

code(r"""reset("budget.txt")
r6 = run(TASK, max_steps=6, max_tokens=800, budget_tokens=900, verbose=True)
print("结果:", summary(r6))
print("累计 token:", r6["tokens"], "（预算 900）")
print("已执行的工具:", [(c["step"], c["name"]) for c in r6["calls"]])
print("budget.txt 是否存在:", Path("budget.txt").exists())""")

md(r"""## 八、把循环写对：检查清单

1. **终止状态用枚举**，不要用 `bool` 或「拿到文本就算完成」：完成 / 达到步数上限 / 被截断 / 解析失败 / 无进展 / 预算超限 / 出错。
2. **每轮记录** `finish_reason`、`prompt_tokens`、`completion_tokens`、耗时，方便算账与复盘。
3. **先检查 `finish_reason` 再解析**：`length` 不进入解析流程。
4. **`max_steps` 与 token 预算都要有**，上限要留出最后一条纯文本回复。
5. **触顶时保留现场**：报告已执行的工具调用与副作用，不自动重试。
6. **「没有工具调用 = 完成」要有第二道保险**：显式 `final` 标记，或读回文件 / 检查状态。
7. **拒绝「坏 JSON 也当答案」**：解析失败记「解析失败」或「被截断」，不是「完成」。
8. **为重复调用留检测口**（哈希去重，阈值保守）。
9. **上下文要有后手**（清理 / 压缩），下一篇再展开。""")

nb.cells = cells
print("执行 notebook ...")

for attempt in range(1, 4):
    nb.cells = copy.deepcopy(cells)          # 每次重来都从干净的 cell 开始
    try:
        client = NotebookClient(nb, timeout=900, kernel_name="python3",
                                resources={"metadata": {"path": str(CH)}})
        client.execute()
        break
    except Exception as e:                   # 网络抽风会让某个 cell 报错，整体重来
        print(f"[第 {attempt} 次执行失败] {type(e).__name__}: {str(e)[:200]}")
        if attempt == 3:
            raise
        time.sleep(10)

out = CH / "notebook.ipynb"
nbf.write(nb, str(out))
print("已生成:", out, "| cell 数:", len(nb.cells))
