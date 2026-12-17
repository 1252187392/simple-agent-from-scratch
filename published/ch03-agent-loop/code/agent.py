"""
第 3 篇的核心：最小 agent loop，以及把「停」当一等公民处理的版本。

一个最小循环只有四个要件：
  1. 状态：messages 累积（只追加，不改写）
  2. 动作：调模型 chat(messages)
  3. 回灌：有工具调用就执行，把结果以 user 消息塞回 messages
  4. 判定：没有工具调用就结束

run() 在每个要件之外补上终止判定：
  完成 / 达到步数上限 / 被截断 / 解析失败 / 无进展 / 预算超限 / 出错

第 2 篇的 Tool / ToolBox 这里自带一份，本章不跨章 import。
"""
import hashlib
import json
import re
import time
from pathlib import Path

import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    **EXTRA_HEADERS,
}

# 所有可能的结束状态（中文枚举，和第 2 篇的状态字符串风格一致）
STATUSES = ["完成", "达到步数上限", "被截断", "解析失败", "无进展", "预算超限", "出错"]


# ── 模型调用：一次调用 = 一步（turn）──────────────────────
def chat(messages, max_tokens=800, thinking=False):
    """调一次模型，返回 content / finish_reason / usage / 耗时。

    默认关思考（reasoning_effort="none"，本端点实测可确定性关掉）。
    开思考时 reasoning tokens 会计入 completion_tokens，也会挤占 max_tokens。
    """
    body = {"model": MODEL, "messages": messages,
            "max_tokens": max_tokens, "temperature": 0.2}
    if not thinking:
        body["reasoning_effort"] = "none"
    t0 = time.time()
    resp = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS,
                      json=body, timeout=180)
    elapsed = time.time() - t0
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    oc = usage.get("opencode") or {}
    return {
        "content": choice["message"].get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "in": usage.get("prompt_tokens", 0),
        "out": usage.get("completion_tokens", 0),
        "reasoning": details.get("reasoning_tokens", 0),
        # 端点返回的 list_cost 是本次调用的标价（同一个响应里还有 allowance 等字段）
        "cost": oc.get("list_cost", 0.0) or 0.0,
        "elapsed": elapsed,
    }


# ── 工具：普通的 Python 函数 + 描述 ─────────────────────────
def read_file(path: str, limit: int = 2000) -> str:
    """读取文本文件的全部内容。需要知道文件里写了什么时用它。"""
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


def write_file(path: str, content: str) -> str:
    """把文本写入文件，文件已存在会覆盖。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {len(content)} 个字符到 {path}"


TOOLS = {"read_file": read_file, "write_file": write_file}

TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "读取文本文件的全部内容。需要知道文件里写了什么时用它，不要猜文件内容。",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string", "description": "文件路径"},
                                      "limit": {"type": "integer", "description": "最多返回多少字符，默认 2000"}},
                       "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "把文本写入文件，文件已存在会覆盖。需要保存结果时用它。",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string", "description": "目标文件路径"},
                                      "content": {"type": "string", "description": "要写入的完整内容"}},
                       "required": ["path", "content"], "additionalProperties": False}}},
]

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


class ToolBox:
    """一组工具：给出声明文本，分发调用。报错也变成文本回灌给模型。"""

    def __init__(self, tools):
        self.tools = dict(tools)

    def describe(self):
        return json.dumps(TOOLS_SCHEMA, ensure_ascii=False, indent=2)

    def call(self, name, arguments):
        fn = self.tools.get(name)
        if fn is None:
            return f"没有这个工具：{name}（可用：{', '.join(self.tools)}）"
        try:
            return str(fn(**arguments))[:2000]
        except Exception as e:                     # noqa: BLE001
            return f"工具执行出错：{type(e).__name__}: {e}"


toolbox = ToolBox(TOOLS)


# ── 解析：从文本里抠工具调用 ────────────────────────────────
TOOL_RE = re.compile(r"```tool\s*(\{.*?\})\s*```", re.S)
FINAL_RE = re.compile(r"```final\s*(.*?)\s*```", re.S)


def extract_call(text):
    """返回 (call, problem)。

    - ({"name", "arguments"}, None)：解析到一个工具调用
    - (None, None)：文本里没有工具块 → 模型在给最终回答
    - (None, "bad_json")：有 ```tool 的痕迹但块不完整或 JSON 解析失败
    """
    m = TOOL_RE.search(text)
    if not m:
        if "```tool" in text:                  # 只有开头，没有收尾，或被截断
            return None, "bad_json"
        return None, None
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None, "bad_json"
    if not isinstance(obj, dict) or not obj.get("name"):
        return None, "bad_json"
    return {"name": obj["name"], "arguments": obj.get("arguments") or {}}, None


def parse_final(text):
    m = FINAL_RE.search(text)
    return m.group(1).strip() if m else text.strip()


def call_key(call):
    """工具调用的指纹：同一个工具 + 同一份参数（键排序后）算同一个 key。"""
    blob = json.dumps([call["name"], call["arguments"]],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()


# ── 循环：四要件 + 各种终止判定 ─────────────────────────────
def run(task, max_steps=6, max_tokens=800, thinking=False,
        budget_tokens=None, repeat_limit=3, verbose=True):
    """跑一个任务，直到停下来。返回值里带状态、步数、token 与已执行的工具。

    - max_steps：模型调用次数上限（一次模型调用算一步，含最后那条纯文本回复）。
    - budget_tokens：累计 prompt+completion token 的预算，调用前检查。
    - repeat_limit：同一 (name, arguments) 连续出现 N 次判「无进展」。
    """
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    total_in = total_out = total_reasoning = 0
    total_cost = 0.0
    calls = []                     # 已执行的工具调用（副作用现场）
    steps_log = []                 # 每一步的 usage / finish_reason / 耗时
    t0 = time.time()
    last_content = ""
    last_finish = None
    last_key = None
    repeat_streak = 0

    def result(status, steps, final=None, error=None):
        return {
            "status": status,
            "steps": steps,
            "in": total_in,
            "out": total_out,
            "reasoning": total_reasoning,
            "tokens": total_in + total_out,
            "cost": total_cost,
            "elapsed": round(time.time() - t0, 2),
            "final": final,
            "last_content": last_content,
            "finish_reason": last_finish,
            "calls": calls,
            "steps_log": steps_log,
            "messages": messages,
            "error": error,
        }

    for step in range(1, max_steps + 1):
        # 1. 预算检查放在调用之前：可能超出的只是最后那一条回复
        if budget_tokens is not None and (total_in + total_out) >= budget_tokens:
            return result("预算超限", step - 1)

        # 2. 调模型（网络 / HTTP 异常按「出错」退出）
        try:
            r = chat(messages, max_tokens=max_tokens, thinking=thinking)
        except Exception as e:                     # noqa: BLE001
            return result("出错", step - 1, error=f"{type(e).__name__}: {e}")

        total_in += r["in"]
        total_out += r["out"]
        total_reasoning += r["reasoning"]
        total_cost += r["cost"]
        last_content = r["content"]
        last_finish = r["finish_reason"]
        steps_log.append({"step": step, "in": r["in"], "out": r["out"],
                          "reasoning": r["reasoning"],
                          "finish_reason": r["finish_reason"],
                          "elapsed": round(r["elapsed"], 2),
                          "content_len": len(r["content"])})
        messages.append({"role": "assistant", "content": r["content"]})

        if verbose:
            print(f"  [轮 {step}] finish={str(r['finish_reason']):8s} "
                  f"in={r['in']:5d} out={r['out']:4d} "
                  f"(思考 {r['reasoning']}) {r['elapsed']:.1f}s")

        # 3. 终止判定：先看 finish_reason，再解析内容
        if r["finish_reason"] == "length":
            return result("被截断", step, final=None)

        call, problem = extract_call(r["content"])
        if problem == "bad_json":
            return result("解析失败", step)

        if call is None:
            # 没有工具调用 = 按框架约定结束
            return result("完成", step, final=parse_final(r["content"]))

        # 重复调用检测：连续 N 次同一个指纹，不再执行
        key = call_key(call)
        repeat_streak = repeat_streak + 1 if key == last_key else 1
        last_key = key
        if repeat_limit and repeat_streak >= repeat_limit:
            if verbose:
                print(f"         连续 {repeat_streak} 次相同调用：{call['name']}({call['arguments']})")
            return result("无进展", step)

        # 4. 执行工具 + 回灌（工具报错也是文本，循环继续）
        out = toolbox.call(call["name"], call["arguments"])
        calls.append({"step": step, "name": call["name"],
                      "arguments": call["arguments"], "result": out[:200]})
        messages.append({"role": "user", "content": f"工具结果：{out}"})
        if verbose:
            args = json.dumps(call["arguments"], ensure_ascii=False)
            short = out if len(out) <= 60 else out[:60] + "…"
            print(f"         → {call['name']}({args[:80]}) => {short!r}")

    # 5. for 循环走完 = 步数耗尽（不是成功）
    return result("达到步数上限", max_steps)


# ── 小工具：结果摘要、清理实验文件 ──────────────────────────
def summary(r):
    """一行摘要，方便实验对照。"""
    parts = [f"状态={r['status']}", f"步数={r['steps']}",
             f"累计 in={r['in']} out={r['out']}",
             f"耗时 {r['elapsed']}s"]
    if r["reasoning"]:
        parts.append(f"思考 {r['reasoning']}")
    if r["cost"]:
        parts.append(f"list_cost={r['cost']:.6f}")
    if r["error"]:
        parts.append(f"错误={r['error']}")
    return " | ".join(parts)


def reset(*names):
    """删掉上一次实验留下的产物文件，保证这次从干净状态开始。"""
    for name in names:
        p = Path(name)
        if p.exists():
            p.unlink()


def show(messages, since=0):
    """按数组顺序打印 messages，和模型看到的一样。"""
    print(f"   messages {len(messages)} 条"
          + (f"，只展开新增的 {len(messages) - since} 条" if since else ""))
    for i, m in enumerate(messages):
        role, content = m["role"], m["content"] or ""
        if i < since:
            one = content.replace("\n", " ⏎ ")
            print(f"   [{i}] {role:<9} " + (one if len(one) <= 26 else one[:26] + "…"))
            continue
        prefix = f"   [{i}] {role:<9} "
        if role == "system":
            print(f"{prefix}{len(content)} 字符 · 已折叠（工具声明 + 格式约定）")
            continue
        lines = content.splitlines() or [""]
        while len(lines) > 1 and not lines[0].strip():
            lines.pop(0)
        while len(lines) > 1 and not lines[-1].strip():
            lines.pop()
        mark = "   ← 回灌（role 是 user）" if content.startswith("工具结果：") else ""
        print(f"{prefix}{lines[0]}{mark}")
        for line in lines[1:]:
            print(" " * len(prefix) + line)


if __name__ == "__main__":
    print("已定义的状态：", " / ".join(STATUSES))
    print("可用工具：", ", ".join(TOOLS))
