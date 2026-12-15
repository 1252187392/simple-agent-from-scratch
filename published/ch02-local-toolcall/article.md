# 从零实现 Agent（二）：工具调用

第 1 篇把 LLM 调通了。这一篇让它读文件、写文件。

模型那边只输出一段文本；解析它要调哪个函数、在本地执行、把结果递回去，都是你的代码在干。

这一篇从手写一段 prompt 约定开始，一步步把工具声明和多个工具的分发收进 `Tool` 和 `ToolBox`。

## 一、为什么让模型调用工具

模型每次回答，能看到的只有 `messages` 里的文本。让它「将 我在上海工作 翻译成英文」，它答得上来，因为这句话就在消息里；让它「将 ./info.txt 中的内容翻译成英文」，它答不上来：这个文件的内容从来没进过 messages。

要让它处理文件，就得有人把文件内容读出来、放进对话；要让它改文件，就得有人把它的指令落到磁盘上。这些跟环境打交道的函数就是工具：读文件一个，写文件一个。模型知道有哪些工具、什么时候用、参数怎么传，就能感知环境、影响环境，从一问一答变成能完成具体的任务。

先把词对齐：能被模型调用的那段普通函数，下文叫「工具」（tool）；描述它的那段 JSON（名字、参数、每个参数的含义）叫 schema；让模型按约定说出「调哪个工具、传什么参数」这件事，英文叫 function calling，下文叫工具调用。

## 二、最小的一次工具调用

![一次工具调用，模型被调用两次](images/fig1-one-call.gif)

````python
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

trace(messages)
````

跑完把 `messages` 打出来：

````text
[0] system    你有以下工具可以使用 
              {"name": "read_file", "arguments": {"path": "文件路径"}},
              
              在需要调用工具时，只输出一个 tool 代码块，格式如下：
              
              ```tool
              {"name": 工具名, "arguments": 工具所需的arguments}
              ```
              任务完成时直接回答，不要再输出代码块。
[1] user      notes.txt 第一行写了什么？
[2] assistant ```tool
              {"name": "read_file", "arguments": {"path": "notes.txt"}}
              ```
[3] user      工具结果：项目：agent-from-scratch
              预算：128 元
              已用：96 元
              剩余：32 元
[4] assistant notes.txt 的第一行是：**项目：agent-from-scratch**
````

`trace()` 只是把每条消息按 `[i] role content` 缩进打印出来，定义见 notebook。

看 `[2]` 和 `[3]`。模型第二轮看到的，是上一轮自己写的东西，外加一条新消息。这里没有用单独的 `tool` 角色，而是直接使用 `user`，形式上对话仍旧是 assistant 和 user 交替。

这段代码基本是硬编码，无法作为一个通用、可扩展的设计：

- 只认 `read_file`。每次增加新的工具都得写新的if分支。
- 正则只认完美的 `tool` 代码块。模型多写一句话、围栏写成 `json`、JSON 被 `max_tokens` 截断，都会导致解析失败。
- 写死了两轮调用。大部分任务在两轮内完不成，需要多轮调用。

这一章先解决第一个问题。

## 三、工具的封装

第二段 `SYSTEM` 里那条工具声明是手打的：

```text
{"name": "read_file", "arguments": {"path": "文件路径"}}
```

工具多起来就有这几个问题：

- 漏参数。`read_file` 还有个 `limit`，system_prompt 里没有说明，模型就永远不会去用它。
- 写错。函数名、参数名都可能写错，模型返回的调用就跟本地的函数对不上。
- 漏内容，比如这里的read_file其实漏了说明（告诉模型这个工具的作用是什么，模型只是通过函数名猜到了作用）。
- 加一个工具要改三处。函数、prompt、解析分支等都得做对应修改。

### Tool：把函数折成 schema

以 Python 为例，一个函数的实现如下：

```text
def function_name(param1, param2):
    '''
    function description
    param1: 描述 param1
    param2: 描述 param2
    return: 描述返回结果
    '''
    code here
    return
```

需要写进 system_prompt 的，是 `function_name`、参数和注释里的内容；具体实现不用放进去。用 `inspect` 可以通过代码拿到这些信息：

```python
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
        params_info.append({'name': param.name, 'type': param.annotation.__name__})
    func_info = {
        "name": func_name,
        "description": func_desc.replace('\n', ' ').replace('\t', ' '),
        "parameters": params_info
    }
    return func_info


func_info = get_func_info(read_file)
pprint(func_info)
```

输出：

```text
{'description': '     读取文件，返回文件的内容     path：str，文件的路径     '
                'limit：int，内容的长度限制     ',
 'name': 'read_file',
 'parameters': [{'name': 'path', 'type': 'str'},
                {'name': 'limit', 'type': '_empty'}]}
```

看输出，还存在以下问题：

- `description` 把工具说明和参数说明粘成了一坨。docstring 是自由文本，机器分不出哪句是哪个参数的。
- `parameters` 只有名字和类型，少了每个参数的含义。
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

用 `Tool` 这个类来实现：

- 名字、参数名、类型、哪些有默认值，从函数签名里读
- 工具描述取 docstring 第一行
- 参数说明单独手写：写在 docstring 里还要做单独的解析

`Tool` 的实现（`code/tool.py`）：

```python
TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


class Tool:
    """一个工具 = 一个普通函数 + 一小段人写的语义。"""

    def __init__(self, fn, *, name=None, description=None, params=None):
        self.fn = fn
        self.name = name or fn.__name__
        self.description = description or self._first_line(fn.__doc__)
        self.params = params or {}
        self.schema = {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        p.name: {
                            "type": (TYPES.get(p.annotation)
                                     or TYPES.get(type(p.default))
                                     or "string"),
                            "description": self.params.get(p.name, ""),
                        }
                        for p in self.signature.parameters.values()
                    },
                    "required": [p.name for p in self.signature.parameters.values()
                                 if p.default is inspect._empty],
                    "additionalProperties": False,
                },
            },
        }
```

拿 `read_file` 试一下：

```python
from tool import Tool

def read_file(path: str, limit=2000):
    """读取文本文件的全部内容，最多返回 limit 个字符。"""
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


read_tool = Tool(read_file, params={"path": "文件路径", "limit": "最多返回多少个字符"})
pprint(read_tool.schema)
```

输出：

```text
{'function': {'description': '读取文本文件的全部内容，最多返回 limit 个字符。',
              'name': 'read_file',
              'parameters': {'additionalProperties': False,
                             'properties': {'limit': {'description': '最多返回多少个字符',
                                                      'type': 'integer'},
                                            'path': {'description': '文件路径',
                                                     'type': 'string'}},
                             'required': ['path'],
                             'type': 'object'}},
 'type': 'function'}
```

### ToolBox：工具和模型的中间层

有了单个工具的 schema，还需要把多个工具组织在一起形成工具集。system_prompt 接收的是工具集整体，而不是单独的某一个工具，这样增删工具都不用去改动 system_prompt。

`ToolBox` 做两个动作：

- `describe()` 把 N 个 `Tool.schema` 拼成一段文本，塞进 `system`
- `call(name, arguments)` 拿模型给的字符串查表，执行对应的工具，并把结果变回字符串

```python
class ToolBox:
    """一组工具：统一生成声明文本，统一分发调用。"""

    def __init__(self, *tools):
        self.tools = {t.name: t for t in tools}

    def schema(self):
        return [t.schema for t in self.tools.values()]

    def describe(self):
        return json.dumps(self.schema(), ensure_ascii=False, indent=2)

    def call(self, name, arguments):
        tool = self.tools.get(name)
        if tool is None:
            return f"没有这个工具：{name}（可用：{', '.join(self.tools)}）"
        try:
            return str(tool(**arguments))[:2000]
        except Exception as e:
            return f"工具执行出错：{type(e).__name__}: {e}"
```

`call()` 永远返回文本，不抛异常：找不到工具、函数内部报错，都变成一句话交回给模型。

![函数、Tool、ToolBox、LLM 的关系](images/fig3-tool-layers.png)

回到四样东西的关系：普通函数被 `Tool` 包一层，签名变成参数声明，docstring 变成工具描述；`ToolBox` 把 N 个工具的 schema 拼成一段文本交给 `describe()`，把模型输出的名字和参数交给 `call()`；模型那头从头到尾只收发字符串。

### 例子：两个工具

补上 `write_file`，和上面的 `read_file` 一起装进 `ToolBox`：

```python
def write_file(path: str, content: str) -> str:
    """把文本写入文件，文件已存在会覆盖。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {len(content)} 个字符到 {path}"


from tool import Tool, ToolBox

box = ToolBox(
    Tool(read_file, params={"path": "文件路径", "limit": "最多返回多少个字符"}),
    Tool(write_file, params={"path": "目标文件路径", "content": "要写入的完整内容"}),
)
print(box.describe())
```

`read_tool.schema` 就是上面那份规范声明；`box.describe()` 把两个工具的 schema 拼成一个 JSON 数组（完整输出见 notebook）。分发试三条路：

```python
print(box.call("read_file", {"path": "notes.txt"}))
print(box.call("read_file", {"path": "不存在的文件.txt"}))
print(box.call("read_lines", {"path": "notes.txt"}))
```

````text
项目：agent-from-scratch
预算：128 元
已用：96 元
剩余：32 元

工具执行出错：FileNotFoundError: [Errno 2] No such file or directory: '不存在的文件.txt'
没有这个工具：read_lines（可用：read_file, write_file）
````

## 四、两个工具一起用

任务：读 `notes.txt`，把内容翻译成英文，写进 `notes_en.txt`。

翻译是模型自己的能力，工具负责读写。读、翻、写、收尾，前面只跑两轮的写法在这里不够用，需要增加对应的轮次。

![两个工具，三个来回](images/fig2-two-tools.gif)

工具声明换成 `box.describe()`，循环最多跑 `max_steps` 轮：

````python
SYSTEM4 = '''你要用工具完成任务。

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
            if re.search(r"DSML|<\|\|", content):        # 模型切回了它训练时的原生格式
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
````

输出：

````text
[0] system    你要用工具完成任务。 … ] （共 1253 字符，已折叠）
[1] user      读 notes.txt，把内容翻译成英文，写进 notes_en.txt
[2] assistant ```tool
              {"name": "read_file", "arguments": {"path": "notes.txt"}}
              ```
[3] user      工具结果：项目：agent-from-scratch
              预算：128 元
              已用：96 元
              剩余：32 元
[4] assistant ```tool
              {"name": "write_file", "arguments": {"path": "notes_en.txt", "content": "Project: agent-from-scratch\nBudget: 128 CNY\nSpent: 96 CNY\nRemaining: 32 CNY\n"}}
              ```
[5] user      工具结果：已写入 76 个字符到 notes_en.txt
[6] assistant 已完成：读取 notes.txt 并翻译为英文，写入 notes_en.txt。
````

`[0]` 那行折叠了，工具声明一千多字符，铺开会占满屏幕。每一轮长两条：模型看到的永远是「自己上一轮说了什么 + 工具结果是什么」。翻译发生在模型生成 `[4]` 那条消息的时候，整段英文已经写在 `write_file` 的 `content` 参数里，工具只负责落盘。最后看一眼文件：

```python
print("─── 原始 notes.txt ───")
print(open("notes.txt", encoding="utf-8").read())
print("─── 写出 notes_en.txt ───")
print(open("notes_en.txt", encoding="utf-8").read())
```

```text
─── 原始 notes.txt ───
项目：agent-from-scratch
预算：128 元
已用：96 元
剩余：32 元

─── 写出 notes_en.txt ───
Project: agent-from-scratch
Budget: 128 CNY
Spent: 96 CNY
Remaining: 32 CNY
```
