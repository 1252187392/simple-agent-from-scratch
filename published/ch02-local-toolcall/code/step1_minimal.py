"""
最简版：不传 tools 参数，用 JSON Schema 描述工具，用 JSON 代码块调用。

这一章的例子都是"一次调用一个工具"：模型输出一个调用，客户端执行，
结果回灌，模型据结果给答案。多步循环放在文件末尾，是下一章的内容。

跑法：  python step1_minimal.py
"""
import json
import re

import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    **EXTRA_HEADERS,
}


def chat(messages, **params):
    body = {"model": MODEL, "messages": messages, **params}
    resp = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS, json=body, timeout=180)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()["choices"][0]["message"].get("content") or ""


# ── 工具本身：普通的 Python 函数 ──────────────────────────
def read_file(path: str, limit: int = 2000) -> str:
    """读文件全文，最多返回 limit 个字符。"""
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


def write_file(path: str, content: str) -> str:
    """写文件，返回写了多少字符。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {len(content)} 个字符到 {path}"


TOOLS = {"read_file": read_file, "write_file": write_file}


# ── 工具声明：和原生 tools 参数一模一样的 JSON Schema ──────
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": ("读取文本文件的全部内容。需要知道文件里写了什么时用它，"
                            "不要猜文件内容。文件不存在会返回错误，换路径再试。"),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径，相对当前目录"},
                    "limit": {"type": "integer",
                              "description": "最多读多少字符，默认 2000"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": ("把文本写入文件，文件已存在会覆盖。"
                            "需要保存结果、生成新文件时用它。"),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目标文件路径，相对当前目录"},
                    "content": {"type": "string", "description": "要写入的完整内容"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
]


# ── 约定格式：schema 放进 prompt，输出格式也写死 ────────────
SYSTEM = f"""你是一个会使用工具的助手。可用工具用 JSON Schema 描述如下：

{json.dumps(TOOLS_SCHEMA, ensure_ascii=False, indent=2)}

需要调用工具时，只输出一个 JSON 代码块，不要输出别的文字：
```tool
{{"name": "工具名", "arguments": {{"参数名": "参数值"}}}}
```

工具结果会以「工具结果：...」的形式返回给你。
任务完成后，输出：
```final
最终答案
```
"""


# ── 解析：从文本里把 JSON 块抠出来 ──────────────────────
TOOL_RE = re.compile(r"```tool\s*(\{.*?\})\s*```", re.S)
FINAL_RE = re.compile(r"```final\s*(.*?)\s*```", re.S)


def parse_call(text):
    """没有工具块就返回 None。"""
    m = TOOL_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None                      # 坏 JSON 当成没解析到
    return {"name": obj.get("name"),
            "arguments": obj.get("arguments") or {}}


def parse_final(text):
    m = FINAL_RE.search(text)
    return m.group(1).strip() if m else text.strip()


# ── 打印：模型看到的只有 messages，所以就把 messages 打出来 ──
def show(messages, since=0, title=""):
    """按数组顺序打印 messages。since 之前的只占一行，多步循环时用。"""
    if title:
        print(f"── {title} ──")
    print(f"   messages {len(messages)} 条"
          + (f"，只展开新增的 {len(messages) - since} 条" if since else ""))
    for i, m in enumerate(messages):
        role, content = m["role"], m["content"] or ""
        if i < since:                                  # 前面的轮次，折叠成一行
            if role == "system":
                print(f"   [{i}] {role:<9} {len(content)} 字符 · 已折叠")
            else:
                one = content.replace("\n", " ⏎ ")
                print(f"   [{i}] {role:<9} "
                      + (one if len(one) <= 26 else one[:26] + "…"))
            continue
        prefix = f"   [{i}] {role:<9} "
        if role == "system":                           # schema 太长，不铺开
            print(f"{prefix}{len(content)} 字符 · 已折叠（工具声明 + 格式约定）")
            continue
        lines = content.splitlines() or [""]
        while len(lines) > 1 and not lines[0].strip():  # 开头空行会把首行顶成空白
            lines.pop(0)
        while len(lines) > 1 and not lines[-1].strip():
            lines.pop()
        mark = "   ← 回灌（role 是 user）" if content.startswith("工具结果：") else ""
        print(f"{prefix}{lines[0]}{mark}")
        for line in lines[1:]:
            print(" " * len(prefix) + line)


# ── 一次调用：模型要工具 → 执行 → 结果回灌 → 模型给答案 ────
def call_once(task, verbose=True):
    """只跑一次工具调用，最多两轮对话。"""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    if verbose:
        show(messages, title="第 1 轮 · 发给模型的 messages")

    content = chat(messages, max_tokens=800, temperature=0.2)     # 第 1 轮
    messages.append({"role": "assistant", "content": content})
    call = parse_call(content)
    if call is None:                       # 没要工具，直接就是答案
        return parse_final(content)

    fn = TOOLS.get(call["name"])
    try:
        result = fn(**call["arguments"]) if fn else f"没有这个工具：{call['name']}"
    except Exception as e:
        result = f"工具执行出错：{e}"        # 报错也要回灌，别往下抛

    result = str(result)[:2000]
    if verbose:                            # 客户端做的事，模型看不见
        print(f"   客户端：执行 {call['name']}({call['arguments']})")
        shown = result if len(result) <= 120 else result[:120] + "…"
        print(f"            → {shown!r}"
              + (f"（共 {len(result)} 字符）" if len(result) > 120 else ""))

    messages.append({"role": "user", "content": f"工具结果：{result}"})   # 回灌
    if verbose:
        show(messages, since=len(messages) - 2,
             title="第 2 轮 · 发给模型的 messages")

    content = chat(messages, max_tokens=800, temperature=0.2)     # 第 2 轮
    if verbose:                            # 这一轮没有再发请求，直接返回
        print("   响应（没进 messages，函数在这就返回了）：")
        for line in (content.strip().splitlines() or [""]):
            print("      " + line)
        if parse_call(content):
            print("   ↑ 还是工具块：客户端给不了第二次执行，只能原样当答案返回")
    return parse_final(content)


# ── 引子：把"一次"变成"多步"，只需要一个 while（下一章展开）──
def run(task, max_steps=6, verbose=False):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        content = chat(messages, max_tokens=800, temperature=0.2)
        messages.append({"role": "assistant", "content": content})
        call = parse_call(content)
        if call is None:                                  # 没有工具块 = 结束
            return parse_final(content)
        if verbose:
            print(f"[第 {step} 轮] {call['name']}({call['arguments']})")
        try:
            result = str(TOOLS[call["name"]](**call["arguments"]))
        except Exception as e:
            result = f"工具执行出错：{e}"
        messages.append({"role": "user", "content": f"工具结果：{result[:2000]}"})
    return "达到步数上限"


if __name__ == "__main__":
    tasks = [
        "notes.txt 第一行写了什么",                       # 一次 read_file
        "把「已完成」三个字写进 status.txt",                # 一次 write_file
    ]
    for task in tasks:
        print("=" * 70)
        print("任务：", task)
        print("\n最终答案：", call_once(task))

    print("=" * 70)
    print("任务： 读 README.md 的第一行（文件不存在）")
    print("\n最终答案：", call_once("读 README.md 的第一行，告诉我写了什么"))
