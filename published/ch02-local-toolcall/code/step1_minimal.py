"""
最简版：不传 tools 参数，用 JSON Schema 描述工具，用 JSON 代码块调用。

跑法：  python step1_minimal.py
"""
import ast
import json
import operator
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
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    raise ValueError("表达式里只允许数字和 + - * /")


def calc(expr):
    """算一个算术表达式。用 ast 走一遍，避免 eval 执行任意代码。"""
    return _eval(ast.parse(expr, mode="eval").body)


def read_file(path, limit=2000):
    """读文件前 limit 个字符。"""
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


TOOLS = {"calc": calc, "read_file": read_file}


# ── 工具声明：和原生 tools 参数一模一样的 JSON Schema ──────
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": ("计算一个算术表达式，支持 + - * / 和括号。"
                            "需要精确计算时用它，不要自己心算。"
                            "不要用它做字符串、比较或赋值。"),
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string",
                             "description": "要计算的表达式，例如 1234*5678"}
                },
                "required": ["expr"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": ("读取文本文件的全部内容（最多返回 2000 字符）。"
                            "需要看文件里写了什么时用它，不要猜文件内容。"),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径，相对当前目录"},
                    "limit": {"type": "integer", "description": "最多读多少字符，默认 2000"},
                },
                "required": ["path"],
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
    """没有工具块就返回 None（视为任务结束）。"""
    m = TOOL_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None                      # 坏 JSON 当成没解析到，交给上层重试
    return {"name": obj.get("name"),
            "arguments": obj.get("arguments") or {}}


def parse_final(text):
    m = FINAL_RE.search(text)
    return m.group(1).strip() if m else text.strip()


# ── 循环：调模型 → 解析 → 执行 → 结果回灌 ────────────────
def run(task, max_steps=6, verbose=True):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        content = chat(messages, max_tokens=800, temperature=0.2)
        messages.append({"role": "assistant", "content": content})
        if verbose:
            print(f"\n[第 {step} 轮] 模型输出：\n{content}")

        call = parse_call(content)
        if call is None:                       # 没有工具块 = 结束
            return parse_final(content)

        fn = TOOLS.get(call["name"])
        try:
            result = fn(**call["arguments"]) if fn else f"没有这个工具：{call['name']}"
        except Exception as e:
            result = f"工具执行出错：{e}"

        result = str(result)[:2000]
        if verbose:
            print(f"[执行] {call['name']}({call['arguments']}) -> {result[:200]!r}")
        # 结果当作一条 user 消息回灌，模型下一轮才看得见
        messages.append({"role": "user", "content": f"工具结果：{result}"})
    return "达到步数上限"


if __name__ == "__main__":
    tasks = [
        "读 notes.txt 里的预算，把它乘以 8，告诉我结果",
        "读 README.md 的第一行，告诉我写了什么",      # 这个文件不存在
    ]
    for task in tasks:
        print("=" * 70)
        print("任务：", task)
        answer = run(task)
        print("\n最终答案：", answer)
