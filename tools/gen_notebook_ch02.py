"""生成并执行第 2 篇的 notebook（真实 API 输出）。

四段结构：
  一  为什么让模型调用工具
  二  最小的一次工具调用（自包含，一个 cell 看全）
  三  声明别手写：从签名生成 + 一个通用工具类
  四  两个工具协作：读 A → 翻成英文 → 写 B

跑法：OC_KEY=... python tools/gen_notebook_ch02.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent   # 仓库根，换机器也能跑
CH = ROOT / "published" / "ch02-local-toolcall"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                             "name": "python3"}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ── 标题 ──
md("""
# 从零实现 Agent（二）：让模型用上工具

模型只会输出文本。工具是你在本地跑的，模型看不见——整章就在补这一段。

第二部分是自包含的：一个 cell 里能看到完整的一条链路。第三、四部分才把代码拆进 `./code/`。

配套文章：`./article.md`
""")

# ── 环境 ──
md("## 环境")
code("""
import os, sys, json, re
from pathlib import Path
import httpx

EP = Path.cwd() / "code"
os.chdir(EP)                         # notes.txt 这些文件在 code/ 下
sys.path.insert(0, str(EP))          # 后面的 cell 要 import code/ 里的模块

BASE = os.environ.get("OC_BASE", "https://opencode.ai/zen/go/v1")
MODEL = os.environ.get("OC_MODEL", "deepseek-v4.1-flash")
KEY = os.environ.get("OC_KEY", "")
print("endpoint :", BASE)
print("model    :", MODEL)
print("key      :", "已加载" if KEY else "缺失（在 code/.env 里写 OC_KEY=...，或导出环境变量）")


def trace(messages, maxlen=300):
    '''把 messages 按 [i] role content 打出来。system 这种大块只留长度。'''
    for i, m in enumerate(messages):
        c = (m["content"] or "").strip()
        if len(c) > maxlen:
            c = f"{c.splitlines()[0][:40]} …（共 {len(c)} 字符，已折叠）"
        print(f"[{i}] {m['role']:<9} {c}".replace("\\n", "\\n" + " " * 14))
""")

# ── 一 ──
md("""
## 一、为什么让模型调用工具

模型手里只有文本。问它"notes.txt 第一行写了什么"，它有三个选择：猜、说"我看不到"、或者让你把文件内容贴进 prompt。

前两个是错的，第三个不可扩展：文件有十万行怎么办？每次问都要重贴一遍？更别说"现在几点""查一下库存"这种它根本不知道的事实。

真正想要的是：**模型说"我要读这个文件"，你在本地读完，把结果还给它。** 模型不需要拥有数据，只需要表达意图——表达意图正好是它擅长的事。

麻烦在于原生 `tools` 参数只做掉一半：模型不会自动知道有哪些工具，也不会自动生成工具调用。这套格式是训练时教的、由厂商在采样阶段约束的，你不传 `tools`，模型眼里就只是一段普通对话。剩下的活全在客户端：告诉它有哪些工具、约定输出长什么样、把格式解析出来、执行、把结果送回去。

下面用最少的代码把这条链路走一遍。
""")

# ── 二 ──
md("""
## 二、最小的一次工具调用

一个系统提示、一个工具、两轮对话。没有循环，没有容错，没有解析器——先看清楚链路本身。

跑完把 `messages` 打出来。这是模型眼里的全部世界。
""")

code("""
def chat(messages, max_tokens=800):
    r = httpx.post(f"{BASE}/chat/completions", timeout=180,
                   headers={"Authorization": f"Bearer {KEY}",
                            "Content-Type": "application/json",
                            "x-opencode-session": "ch02-demo"},
                   json={"model": MODEL, "messages": messages,
                         "max_tokens": max_tokens, "temperature": 0.2})
    r.raise_for_status()
    return r.json()["choices"][0]["message"].get("content") or ""


SYSTEM = '''你有下面这一个工具。要调用它时，只输出一个 tool 代码块，不要输出别的文字：

```tool
{"name": "read_file", "arguments": {"path": "文件路径"}}
```

工具：read_file(path) —— 读取文本文件的全部内容。
工具结果会以「工具结果：...」的形式回给你。任务完成时直接回答，不要再输出代码块。'''


def read_file(path, limit=2000):
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


messages = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "notes.txt 第一行写了什么？"}]

content = chat(messages)                                   # 第 1 轮
messages.append({"role": "assistant", "content": content})

call = json.loads(re.search(r"```tool\\s*(.*?)\\s*```", content, re.S).group(1))
result = read_file(**call["arguments"])
messages.append({"role": "user", "content": f"工具结果：{result}"})   # 回灌

answer = chat(messages)                                    # 第 2 轮
messages.append({"role": "assistant", "content": answer})

trace(messages)
""")

md("""
看 `[2]` 和 `[3]`：模型第二轮看到的，就是它自己上一轮的输出加一条新消息。没有 `tool` 这个角色——工具结果在格式上就是一条 `user` 消息，和人在打字完全一样。

这一段有三处硬编码，随便哪个都会在真实任务里断掉：

- 只认 `read_file` 一个工具，加第二个就要改代码
- 正则只认完美的 `tool` 代码块。模型多写一句话、围栏写成 `json`、JSON 被 `max_tokens` 截断，全都会炸
- 只有两轮。模型想再读一次（写完文件回头核对，这很常见），这里给不了

第三段先解决第一个：工具声明不该一个个手写。
""")

# ── 三 ──
md("""
## 三、声明不该手写

刚才 `SYSTEM` 里的工具说明是我手打的。换成模型真正吃的形态（JSON Schema），长这样：

```json
{"type": "function", "function": {"name": "read_file", "description": "...",
 "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
 "required": ["path"], "additionalProperties": false}}}
```

函数签名里已经写着 `path: str`、`limit: int = 2000`，再手抄一遍就是在复制信息，抄错也没人管。先给两个函数补上类型注解——注解不是给人看的，是给 `inspect` 读的。
""")

code("""
def read_file(path: str, limit: int = 2000) -> str:
    \"\"\"读取文本文件的全部内容，最多返回 limit 个字符。\"\"\"
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


def write_file(path: str, content: str) -> str:
    \"\"\"把文本写入文件，文件已存在会覆盖。\"\"\"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {len(content)} 个字符到 {path}"


from tool import Tool, ToolBox

box = ToolBox(
    Tool(read_file, params={"path": "文件路径", "limit": "最多返回多少个字符"}),
    Tool(write_file, params={"path": "目标文件路径", "content": "要写入的完整内容"}),
)
print(box.describe())
""")

md("""
名字、参数、类型、哪些必填，全是从签名推出来的。人只写了两样东西：函数第一行 docstring 当描述，`params` 里那几个字说清参数语义。

分界很清楚——**签名给得出结构，给不出语义。** `limit: int` 能自动变成 `"type": "integer"`，但"传 0 表示不限"这种话推不出来，只能人写。而这句话恰恰是模型最容易搞错的地方：参数说明没写清，任务又说"返回全部命中"，模型会自己拍一个 `limit: 1000`。

`Tool` 和 `ToolBox` 一共六十行，在 `code/tool.py`，两个职责：`describe()` 生成声明文本，`call()` 按名字分发、把异常变成文本返回。找不到工具、函数内部报错，都不该往上抛——报错也是要回灌给模型的结果。
""")

# ── 四 ──
md("""
## 四、两个工具一起用

换一个必须用两个工具的任务：**读 `notes.txt`，把内容翻译成英文，写进 `notes_en.txt`。**

翻译是模型自己的活，工具只负责读写。这条链路必然是多轮的：读 → 模型翻译 → 写 → 收尾。第二部分那个"只跑两轮"的写法在这里走不通，加个循环。

复用第二部分定义的 `chat()`，只把工具声明换成 `box.describe()`。
""")

code("""
SYSTEM4 = '''你要用工具完成任务。可用工具：

''' + box.describe() + '''

调用格式：只输出一个 tool 代码块，不要输出别的文字
```tool
{"name": "工具名", "arguments": {"参数": "值"}}
```
工具结果会以「工具结果：...」的形式回给你。任务完成时直接回答。'''


def run(task, max_steps=6):
    messages = [{"role": "system", "content": SYSTEM4},
                {"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        content = chat(messages)
        messages.append({"role": "assistant", "content": content})
        m = re.search(r"```tool\\s*(.*?)\\s*```", content, re.S)
        if not m:
            return content.strip(), messages               # 没有工具块 = 结束
        try:
            call = json.loads(m.group(1))
        except json.JSONDecodeError:
            return content.strip(), messages               # 坏 JSON 也当答案
        result = box.call(call.get("name"), call.get("arguments") or {})
        messages.append({"role": "user", "content": f"工具结果：{result}"})
    return "达到步数上限", messages


_, msgs = run("读 notes.txt，把内容翻译成英文，写进 notes_en.txt")
trace(msgs)                      # 最后那条 assistant 就是答案
""")

code("""
print("─── 原始 notes.txt ───")
print(open("notes.txt", encoding="utf-8").read())
print("─── 写出 notes_en.txt ───")
print(open("notes_en.txt", encoding="utf-8").read())
""")

md("""
`[0]` 那行是折叠的：工具声明两千多字符，铺开会把屏幕占满。值得看的是后面——每一轮长两条，模型看到的永远是"自己上一轮说了什么 + 工具结果是什么"，工具真正跑起来的细节它一概不知道。

还有一个顺序值得注意：`[4]` 那条里，模型已经把整段英文原文写进了 `write_file` 的参数。翻译发生在它生成这条消息的时候，工具只负责把字节落盘——工具不是"替模型干活"，是给模型的手脚。

四段到这里闭环：

1. 模型只会输出文本，工具得我们在本地执行
2. 最小链路就是一个提示、一次调用、一次回灌
3. 声明从签名生成，语义只能人写
4. 多工具、多轮，就需要循环

第 4 段那个 `run()` 就是下一篇的全部内容。它现在只能跑顺路的任务——什么时候算结束、`max_steps` 给多少、`finish_reason` 是 `length` 时那一轮能不能用、模型编造工具结果怎么办、上下文每轮都在变长，这些都没处理。
""")

md("""
---

## 接下来

- 第 1 篇（LLM 调用本身）：`../ch01-llm-api/article.md`
- 本篇正文（解析、三种格式、守格式、工具变多）：`./article.md`
- 下一篇（循环与终止）：`../ch03-agent-loop/`
""")

nb.cells = cells
print("执行 notebook ...")
import copy
import time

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
