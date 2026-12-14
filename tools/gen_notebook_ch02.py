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

模型只会输出文本。工具在你这台机器上跑，它看不见。整章就补这一段。

第二段是自包含的，一个 cell 里能看到完整链路。第三、四段再把代码拆进 `./code/`，各配一张图。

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

模型手里只有文本。问它「notes.txt 第一行写了什么」，它有三条路：猜、说「我看不到」、或者等你把文件内容贴进 prompt。

前两条是错的。第三条在真实场景里走不通：文件十万行怎么办，每次问都要重贴一遍吗，更别说「现在几点」「库存还剩多少」这种它根本不知道的事实。

想要的效果是：模型说「我要读这个文件」，你在本地读完，把结果还给它。模型不需要拥有数据，只需要表达意图。

原生 `tools` 参数只做掉一半。工具清单要你自己给，模型也不会凭空生成工具调用。这套格式是训练时教的，由厂商在采样阶段用特殊 token 约束住，你不传 `tools`，模型眼里就只是一段普通对话。剩下的活全在客户端：说清有哪些工具、约定输出长什么样、把格式解析出来、执行、把结果送回去。

下面用最少的代码把这条链路走一遍。
""")

# ── 二 ──
md("""
## 二、最小的一次工具调用

![一次工具调用，模型被调用两次](images/fig1-one-call.gif)

图里那个框就是下面这段代码要干的事。一个系统提示、一个工具、两轮对话，没有循环也没有容错。

跑完把 `messages` 打出来，这是模型眼里的全部世界。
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
看 `[2]` 和 `[3]`。模型第二轮看到的，就是它上一轮自己写的东西，外加一条新消息。没有 `tool` 这个角色，工具结果在格式上就是一条 `user` 消息，和人在打字完全一样。

这段代码有三处硬编码，任意一处都会在真实任务里断掉：

- 只认 `read_file`。加第二个工具就得改代码。
- 正则只认完美的 `tool` 代码块。模型多写一句话、围栏写成 `json`、JSON 被 `max_tokens` 截断，全都会炸。
- 只有两轮。模型想再读一次（写完文件回头核对很常见），这里给不了。

先解决第一个。
""")

# ── 三 ──
md("""
## 三、手写的说明书会失效

第二段 `SYSTEM` 里那段工具说明是我手打的：

```text
工具：read_file(path) —— 读取文本文件的全部内容。
```

一个工具、一个参数，手抄没问题。工具多起来就有三个毛病，每个都很具体：

- 漏参数。`read_file` 还有个 `limit`，我忘了写，模型就永远不会去用它。
- 抄错了没人管。函数签名改成 `limit=3000`，prompt 里还写着 2000，跑起来不报错，行为对不上，而你要花一个小时才发现。
- 加一个工具要改三处。函数、prompt、解析分支，漏一处就是半死。

模型真正吃的格式很死：一组 JSON Schema，字段名、类型、哪些必填都得写明。这些信息本来就在函数签名里，抄一遍纯属重复劳动。
""")

md("""
### Tool：把函数折成 schema

`Tool` 收三样东西，正好对上上面三个毛病：

- 函数本身，给出名字、参数名、参数类型、哪些有默认值
- docstring 第一行，当工具描述
- `params`，给每个参数一句话的说明

前两样机器读得出来，第三样只能人写。这是 `inspect` 的边界：它看得见 `limit: int`，看不见「传 0 表示不限」。所以这个类不追求零配置，它追求的是机器能干的别让人干，该人写的别让机器猜。

`read_file` 折出来是这样：

```json
{"type": "function", "function": {
  "name": "read_file",
  "description": "读取文本文件的全部内容，最多返回 limit 个字符。",
  "parameters": {"type": "object",
    "properties": {"path":  {"type": "string",  "description": "文件路径"},
                   "limit": {"type": "integer", "description": "最多返回多少个字符"}},
    "required": ["path"], "additionalProperties": false}}}
```

两处细节单独说。`limit` 没进 `required`，因为它有默认值，靠 `p.default is inspect._empty` 那条判断分出来。`additionalProperties: false` 是给模型的硬约束：参数就这几个，别自己编。真编了，`call()` 那边直接 `TypeError`，比它悄悄塞一个 `"encoding": "gbk"` 进来让你调半天强。

类型只认四种基础类型：`str/int/float/bool` 折成 `string/integer/number/boolean`，其余注解一律退化成 `string`。列表、字典、嵌套对象推不出来，那得手写 JSON Schema。这一版的取舍是先够用。
""")

md("""
### ToolBox：夹在工具和模型中间的那一层

schema 有了，还得有人把它送出去、把调用接回来。模型那一侧只认文本：进去一段声明文本，出来一段 `{"name": ..., "arguments": ...}` 文本。

`ToolBox` 就这两个动作，一头一个：

- `describe()` 把 N 个 `Tool.schema` 拼成一段文本，塞进 `system`
- `call(name, arguments)` 拿模型给的字符串查表、执行、把结果变回字符串

夹在中间意味着两边接口都是字符串，于是它有个不显眼但很关键的性质：`call()` 永远返回文本，不抛异常。找不到工具、函数内部报错，都变成一句话交回给模型。异常往上抛，循环就断了；而错误信息本身就是模型下一步最需要的输入。

第四段那个循环能写下去，靠的就是这条性质。
""")

md("""
### 例子：两个工具

还是第二段那个 `read_file`，只多了注解和 docstring，再补一个 `write_file`。两个都不到五行。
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
声明不是我写的，是长出来的。逐条对一下：

| 声明里的字段 | 从哪来 |
|---|---|
| `name` | 函数名 |
| `description` | docstring 第一行 |
| `properties.<参数>.type` | 注解 |
| `properties.<参数>.description` | `params` 里人写的那句 |
| `required` | 没有默认值的参数 |

这张表可以直接验证，不用信我。
""")

code("""
import inspect

t = box.tools["read_file"]
for p in t.signature.parameters.values():
    kind = "必填" if p.default is inspect._empty else f"默认 {p.default}"
    print(f"{p.name:10} {p.annotation.__name__:8} {kind}")
""")

md("""
分发那一步有三条路：正常、文件不存在、工具名写错。
""")

code("""
print(box.call("read_file", {"path": "notes.txt"}))
print(box.call("read_file", {"path": "不存在的文件.txt"}))
print(box.call("read_lines", {"path": "notes.txt"}))
""")

md("""
三条路返回的都是字符串，没有一条往上抛：

- 正常，函数返回什么给什么，超过 2000 字符截断。不截的话，一个 5 MB 的文件会把上下文一口气撑爆。
- 文件不存在，函数抛 `FileNotFoundError`，被 `call()` 兜住，变成「工具执行出错：FileNotFoundError: …」。
- 工具名写错，返回「没有这个工具：read_lines（可用：read_file, write_file）」，顺手把可用清单给它。

模型拿到「没有这个工具」会自己改用 `read_file`，拿到 `FileNotFoundError` 会换个路径再试。不用教它怎么应对，把事实告诉它就行。

声明有了，但第二段留下的另一个限制还在：只有两轮。
""")

# ── 四 ──
md("""
## 四、两个工具一起用

![两个工具，三个来回](images/fig2-two-tools.gif)

任务：读 `notes.txt`，把内容翻译成英文，写进 `notes_en.txt`。翻译是模型自己的活，工具只管读写。读、翻、写、收尾，必然来回几次，只跑两轮的写法在这里走不通。

复用第二段定义的 `chat()`，把工具声明换成 `box.describe()`。schema 只说清有哪些工具，没说怎么调用——调用格式仍然得在 prompt 里写死，只是这次写明「别用 XML、DSML 这类标记」。
""")

code("""
SYSTEM4 = '''你要用工具完成任务。

要调用工具时，只输出一个 tool 代码块，别的什么都不要写：

```tool
{"name": "工具名", "arguments": {"参数名": "参数值"}}
```

例如读文件：

```tool
{"name": "read_file", "arguments": {"path": "notes.txt"}}
```

不要输出 XML、DSML、<|...|> 这类标记。工具结果会以「工具结果：...」的形式回给你；任务完成时直接回答，不再输出代码块。

可用工具：
''' + box.describe()


def run(task, max_steps=6):
    messages = [{"role": "system", "content": SYSTEM4},
                {"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        content = chat(messages)
        messages.append({"role": "assistant", "content": content})
        m = re.search(r"```tool\\s*(.*?)\\s*```", content, re.S)
        if not m:
            if re.search(r"DSML|<\\|", content):        # 模型切回了它训练时的原生格式
                messages.append({"role": "user",
                                 "content": "格式不对。只输出 ```tool 代码块，不要用其它标记。"})
                continue
            return content.strip(), messages             # 没有工具块 = 结束
        try:
            call = json.loads(m.group(1))
        except json.JSONDecodeError:
            return content.strip(), messages             # 坏 JSON 也当答案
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
`[0]` 那行折叠了，工具声明一千多字符，铺开会占满屏幕。值得看的是后面：每一轮长两条，模型看到的永远是「自己上一轮说了什么 + 工具结果是什么」。工具真正怎么跑的，它一概不知道。

还有一处顺序值得注意。`[4]` 那条里，模型已经把整段英文写进了 `write_file` 的参数。翻译发生在它生成这条消息的时候，工具只负责把字节落盘。

`run()` 里那个 `DSML` 判断不是防患于未然：模型见过太多 tools 声明，偶尔会切回它训练时用的原生格式（`<|DSML| calls>`），正则一格都匹配不上。这时如果直接把内容当答案返回，你拿到手的是一段没人能读的标记，循环还「成功」结束了。所以解析失败也回灌一句「格式不对」，让它重发。这一轮它守规矩，没触发。

四段串起来：

1. 模型只会输出文本，工具得我们在本地执行
2. 最小链路就是一个提示、一次调用、一次回灌
3. 声明从签名生成，语义只能人写
4. 多工具、多轮，就需要循环

第四段那个 `run()` 就是下一篇的全部内容。它现在只能跑顺路的任务：什么时候算结束、`max_steps` 给多少、`finish_reason` 是 `length` 时那一轮能不能用、模型编造工具结果怎么办、上下文每轮都在变长，这些都没处理。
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
