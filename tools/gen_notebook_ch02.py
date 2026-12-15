"""生成并执行第 2 篇的 notebook（真实 API 输出）。

四段结构：
  一  为什么让模型调用工具
  二  最小的一次工具调用（自包含，一个 cell 看全）
  三  工具的封装：inspect 拿签名 → Tool 生成 schema → ToolBox 收发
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
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

# cell 0 · markdown
md(r"""## 一、为什么让模型调用工具

模型每次回答，能看到的只有 `messages` 里的文本。让它「将 我在上海工作 翻译成英文」，它答得上来，因为这句话就在消息里；让它「将 ./info.txt 中的内容翻译成英文」，它答不上来：这个文件的内容从来没进过 messages。

要让它处理文件，就得有人把文件内容读出来、放进对话；要让它改文件，就得有人把它的指令落到磁盘上。这些跟环境打交道的函数就是工具：读文件一个，写文件一个。模型知道有哪些工具、什么时候用、参数怎么传，就能感知环境、影响环境，从一问一答变成能完成具体的任务。

先把词对齐：能被模型调用的那段普通函数，下文叫「工具」（tool）；描述它的那段 JSON（名字、参数、每个参数的含义）叫 schema；让模型按约定说出「调哪个工具、传什么参数」这件事，英文叫 function calling，下文叫工具调用。""")

# cell 1 · markdown
md(r"""## 二、最小的一次工具调用

![一次工具调用，模型被调用两次](images/fig1-one-call.gif)

图里那个框就是下面这段代码要干的事。一个系统提示、一个工具、两轮对话，没有循环也没有容错。

跑完把 `messages` 打出来，这是模型眼里的全部世界。""")

# cell 2 · code
code(r"""import os, sys, json, re
from pathlib import Path
import httpx

EP = Path.cwd()
if EP.name != "code":                 # 重复执行这个 cell 也不会跑进 code/code
    EP = EP / "code"
    os.chdir(EP)                     # notes.txt 这些文件在 code/ 下
sys.path.insert(0, str(EP))          # 后面的 cell 要 import code/ 里的模块

BASE = os.environ.get("OC_BASE", "https://opencode.ai/zen/go/v1")
MODEL = os.environ.get("OC_MODEL", "deepseek-v4.1-flash")
KEY = os.environ.get("OC_KEY", "")
print("endpoint :", BASE)
print("model    :", MODEL)
print("key      :", "已加载" if KEY else "缺失（在 code/.env 里写 OC_KEY=...，或导出环境变量）")""")

# cell 3 · code
code(r"""def trace(messages, maxlen=300):
    '''把 messages 按 [i] role content 打出来。system 这种大块只留长度。'''
    for i, m in enumerate(messages):
        c = (m["content"] or "").strip()
        if len(c) > maxlen:
            c = f"{c.splitlines()[0][:40]} … {c.splitlines()[-1][-40:]} （共 {len(c)} 字符，已折叠）"
        print(f"[{i}] {m['role']:<9} {c}".replace("\n", "\n" + " " * 14))""")

# cell 4 · code
code(r"""
# LLM 调用
def chat(messages, max_tokens=800, thinking=False):
    body = {"model": MODEL, "messages": messages,
            "max_tokens": max_tokens, "temperature": 0.2}
    if not thinking:
        body["reasoning_effort"] = "none"        # 本端点实测能确定性关掉思考
    r = httpx.post(f"{BASE}/chat/completions", timeout=180,
                   headers={"Authorization": f"Bearer {KEY}",
                            "Content-Type": "application/json",
                            "x-opencode-session": "ch02-demo"},
                   json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["message"].get("content") or ""


SYSTEM = '''你有以下工具可以使用 
{"name": "read_file", "arguments": {"path": "文件路径"}},

在需要调用工具时，只输出一个 tool 代码块，格式如下：

```tool
{"name": 工具名, "arguments": 工具所需的arguments}
```
任务完成时直接回答，不要再输出代码块。'''


def read_file(path, limit=2000):
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


messages = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "notes.txt 第一行写了什么？"}]

content = chat(messages)                                   # 第 1 轮
messages.append({"role": "assistant", "content": content})

call = json.loads(re.search(r"```tool\s*(.*?)\s*```", content, re.S).group(1))
if call['name'] == 'read_file':
    result = read_file(**call["arguments"])
messages.append({"role": "user", "content": f"工具结果：{result}"})   # 回灌

answer = chat(messages)                                    # 第 2 轮
messages.append({"role": "assistant", "content": answer})

trace(messages)""")

# cell 5 · markdown
md(r"""看 `[2]` 和 `[3]`。模型第二轮看到的，是上一轮自己写的东西，外加一条新消息。
这里没有用单独的`tool` 角色，而是直接使用`user`， 这样在形式上， 对话仍旧是assistant和user交替。

这段代码基本是硬编码，无法作为一个通用、可扩展的设计：

- 只认 `read_file`。每次增加新的工具就得改代码。
- 正则只认完美的 `tool` 代码块。模型多写一句话、围栏写成 `json`、JSON 被 `max_tokens` 截断等都会导致解析失败。
- 写死了两轮调用。大部分任务在两轮内并不能完成，需要有多轮调用。

本章先解决第一个问题。""")

# cell 6 · markdown
md(r"""## 三、工具的封装

第二段 `SYSTEM` 里那条工具声明是手打的：

```text
{"name": "read_file", "arguments": {"path": "文件路径"}}
```

如果工具多起来就有以下问题：

- 漏参数。`read_file` 还有个 `limit`， 在system_prompt中并没有说明，模型就永远不会去用它。
- 写错。 函数名、参数名等都可能写错，那么模型返回的调用就不能跟本地的工具正确匹配。
- 加一个工具要改三处。函数、prompt、解析分支都得修改。""")

# cell 7 · markdown
md(r"""### Tool：把函数折成 schema

以Python为例，一个函数的实现如下
```
def function_name(param1,param2):
'''
function description
param1: 描述param1
param2: 描述param2
return: 描述返回结果
'''
    code here
    return

```

需要在system_prompt中说明的内容，就是 function_name、param和注释中的内容，而具体的实现并不需要写进system_prompt。

结合inspect，我们可以通过代码获取一个函数的完整信息
""")

# cell 8 · code
code(r"""# 演示如何获取一个function的必要信息

import inspect
from pprint import pprint

def read_file(path: str, limit=2000):
    '''
    读取文件，返回文件的内容
    path：str，文件的路径
    limit：int，内容的长度限制
    '''
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]

def get_func_info(func):
    func_name = func.__name__
    func_desc = func.__doc__
    signature = inspect.signature(func)
    params_info = []
    for param in signature.parameters.values():
        #print('参数名',param.name)
        #print('参数类型', param.annotation.__name__)
        params_info.append({'name':param.name, 'type':param.annotation.__name__})
    #print(params_info)
    func_info = {
        "name": func_name,
        "description": func_desc.replace('\n',' ').replace('\t', ' '),
        "parameters": params_info
    }
    return func_info
func_info = get_func_info(read_file)
pprint(func_info)""")

# cell 9 · markdown
md(r"""这个例子展示了用get_func_info去获取一个函数的基本信息，看输出还存在以下问题：

- `description` 把工具说明和参数说明粘成了一坨。docstring 是自由文本，机器分不出哪句是哪个参数的。
- `parameters` 只有名字和类型，少了对应的含义是什么。
- `type` 还是 Python 的写法：`str` 要写成 `string`，`int` 写成 `integer`；没写注解的那行是 `_empty`。

规范好的声明长这样：

```json
{"type": "function", "function": {
  "name": "read_file",
  "description": "读取文本文件的全部内容，最多返回 limit 个字符。",
  "parameters": {"type": "object",
    "properties": {"path":  {"type": "string",  "description": "文件路径"},
                   "limit": {"type": "integer", "description": "最多返回多少个字符"}},
    "required": ["path"], "additionalProperties": false}}}
```

我们用 `Tool` 这个类来实现：
- 名字、参数名、类型、哪些有默认值从函数签名里读
- 工具描述取 docstring 第一行
- 参数说明单独手写：写在docstring里还要做单独的解析
""")

# cell 10 · code
code(r'''from tool import Tool, ToolBox

def read_file(path: str, limit=2000):
    """读取文本文件的全部内容，最多返回 limit 个字符。"""
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]

read_tool = Tool(read_file, params={"path": "文件路径", "limit": "最多返回多少个字符"})
pprint(read_tool.schema)
''')

# cell 11 · markdown
md(r"""### ToolBox：工具和模型的中间层

有了单个工具的schema后，我们还需要将多个工具组织在一起形成工具集，system_prompt接收的是工具集整体而不是单独的某一个工具，这样的好处是，工具的增删都不要去改动system_prompt。

`ToolBox` 做两个动作：

- `describe()` 把 N 个 `Tool.schema` 拼成一段文本，塞进 `system`
- `call(name, arguments)` 拿模型给的字符串查表，执行对应的工具并把结果变回字符串""")

# 图：四样东西的关系
md(r"""![函数、Tool、ToolBox、LLM 的关系](images/fig3-tool-layers.png)

回到四样东西的关系：普通函数被 `Tool` 包一层，签名变成参数声明，docstring 变成工具描述；`ToolBox` 把 N 个工具的 schema 拼成一段文本交给 `describe()`，把模型输出的名字和参数交给 `call()`；模型那头从头到尾只收发字符串。""")

# cell 12 · markdown
md(r"""### 例子：两个工具""")

# cell 13 · code
code(r'''def write_file(path: str, content: str) -> str:
    """把文本写入文件，文件已存在会覆盖。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {len(content)} 个字符到 {path}"


from tool import Tool, ToolBox

box = ToolBox(
    Tool(read_file, params={"path": "文件路径", "limit": "最多返回多少个字符"}),
    Tool(write_file, params={"path": "目标文件路径", "content": "要写入的完整内容"}),
)
print(box.describe())''')

# cell 14 · code
code(r"""print('---调用工具，正常，正确的内容返回给模型---')
print(box.call("read_file", {"path": "notes.txt"}))
print('---调用工具，param不对，抛出异常信息给到模型---')
print(box.call("read_file", {"path": "不存在的文件.txt"}))
print('---调用工具，tool name不对，抛出异常信息给到模型---')
print(box.call("read_lines", {"path": "notes.txt"}))""")

# cell 15 · markdown
md(r"""## 四、两个工具一起用

任务：读 `notes.txt`，把内容翻译成英文，写进 `notes_en.txt`。

翻译是模型自己的能力，工具负责读写。读、翻、写、收尾，前面只跑两轮的写法在这里不够用， 需要增加对应的轮次。


![两个工具，三个来回](images/fig2-two-tools.gif)
""")

# cell 16 · code
code(r"""SYSTEM4 = '''你要用工具完成任务。

要调用工具时，只输出一个 tool 代码块，别的什么都不要写：

```tool
{"name": "工具名", "arguments": {"参数名": "参数值"}}
```
例如读文件：
```tool
{"name": "read_file", "arguments": {"path": "example.txt"}}
```
任务完成时直接回答，不再输出代码块。

可用工具：
''' + box.describe()


def run(task, max_steps=6):
    messages = [{"role": "system", "content": SYSTEM4},
                {"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        content = chat(messages)
        messages.append({"role": "assistant", "content": content})
        m = re.search(r"```tool\s*(.*?)\s*```", content, re.S)
        if not m:
            if re.search(r"DSML|<\|", content):        # 模型切回了它训练时的原生格式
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
trace(msgs)                      # 最后那条 assistant 就是答案""")

# cell 17 · code
code(r"""print("─── 原始 notes.txt ───")
print(open("notes.txt", encoding="utf-8").read())
print("─── 写出 notes_en.txt ───")
print(open("notes_en.txt", encoding="utf-8").read())""")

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
