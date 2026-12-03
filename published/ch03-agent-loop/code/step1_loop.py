"""
第 3 篇（循环与终止）的第 1 个实验文件，从第 2 篇搬过来。

四种情况：
  1. 正常多步任务（读、写、读回确认）
  2. max_steps 太小（被自己的上限砍掉）
  3. max_tokens 太小（半截 JSON / 空内容）
  4. 模型只说不做（被当成"任务完成"）

跑法：  python step1_loop.py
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
    data = resp.json()
    choice = data["choices"][0]
    return {
        "content": choice["message"].get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "in": data["usage"]["prompt_tokens"],
        "out": data["usage"]["completion_tokens"],
    }


# ── 两个文件工具，和第 2 篇一致 ────────────────────────────
def read_file(path, limit=2000):
    with open(path, encoding="utf-8") as f:
        return f.read()[:int(limit)]


def write_file(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {len(content)} 个字符到 {path}"


TOOLS = {"read_file": read_file, "write_file": write_file}

TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "读取文本文件的全部内容。需要知道文件里写了什么时用它。",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "limit": {"type": "integer"}},
                       "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "把文本写入文件，文件已存在会覆盖。",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "content": {"type": "string"}},
                       "required": ["path", "content"], "additionalProperties": False}}},
]

SYSTEM = f"""你是一个会使用工具的助手。可用工具用 JSON Schema 描述：

{json.dumps(TOOLS_SCHEMA, ensure_ascii=False, indent=2)}

需要调用工具时，只输出一个 JSON 代码块，不要输出别的文字：
```tool
{{"name": "工具名", "arguments": {{"参数名": "参数值"}}}}
```

工具结果会以「工具结果：...」返回。任务完成后输出：
```final
最终答案
```
"""

TOOL_RE = re.compile(r"```tool\s*(\{.*?\})\s*```", re.S)
FINAL_RE = re.compile(r"```final\s*(.*?)\s*```", re.S)


def parse_call(text):
    m = TOOL_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return {"name": obj.get("name"), "arguments": obj.get("arguments") or {}}


def run(task, max_steps=6, max_tokens=800, verbose=True, reasoning=None):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    total_in = total_out = 0
    for step in range(1, max_steps + 1):
        extra = {"reasoning_effort": reasoning} if reasoning else {}
        r = chat(messages, max_tokens=max_tokens, temperature=0.2, **extra)
        total_in += r["in"]
        total_out += r["out"]
        messages.append({"role": "assistant", "content": r["content"]})

        if verbose:
            print(f"  [轮 {step}] finish={r['finish_reason']:8s} in={r['in']:5d} out={r['out']:4d}")
            print(f"         {r['content']!r}")

        if r["finish_reason"] == "length":
            return {"status": "被截断", "step": step, "in": total_in, "out": total_out,
                    "content": r["content"], "finish": r["finish_reason"]}

        call = parse_call(r["content"])
        if call is None:
            m = FINAL_RE.search(r["content"])
            final = m.group(1).strip() if m else r["content"].strip()
            return {"status": "结束", "step": step, "in": total_in, "out": total_out,
                    "final": final, "content": r["content"], "finish": r["finish_reason"]}

        fn = TOOLS.get(call["name"])
        if fn is None:
            return {"status": "未知工具", "step": step, "in": total_in, "out": total_out,
                    "content": r["content"], "finish": r["finish_reason"]}
        try:
            result = str(fn(**call["arguments"]))
        except Exception as e:
            result = f"工具执行出错：{e}"
        if verbose:
            print(f"         -> 执行 {call['name']}({call['arguments']}) = {result[:80]!r}")
        messages.append({"role": "user", "content": f"工具结果：{result[:2000]}"})

    return {"status": "达到步数上限", "step": max_steps, "in": total_in, "out": total_out,
            "content": "", "finish": None}


FAKE_TRAJECTORY = """Thought: 我需要先读取该文件内容。
Action: read_file
Action Input: notes.txt

Observation: 项目：agent-from-scratch
预算：128 元
已用：96 元
剩余：32 元
...
Thought: 我已经看到了四行内容。
Final Answer: notes.txt 里一共四行，预算 128 元。"""


def demo_只说不做():
    call = parse_call(FAKE_TRAJECTORY)
    print("  解析结果:", call)
    print("  判定:", "结束" if call is None else "继续")
    print("  结尾有没有 Observation:", bool(re.search(r"(?m)^Observation:", FAKE_TRAJECTORY)))
    print("  -> 这段内容会被当成最终答案交给用户，而工具一次都没执行")


if __name__ == "__main__":
    task = "读 notes.txt 里的预算，把这一行写进 budget.txt，然后读回来确认写进去了"

    print("─── 1. 正常跑完 ───")
    r = run(task)
    print("  结果:", r["status"], "| 第", r["step"], "轮结束 | 累计 in=%d out=%d" % (r["in"], r["out"]))
    print("  答案:", r.get("final", "").replace("\n", " ")[:80])

    print("\n─── 2. 把 max_steps 设成 2 ───")
    r = run(task, max_steps=2)
    print("  结果:", r["status"], "| 累计 in=%d out=%d" % (r["in"], r["out"]))

    print("\n─── 3. max_tokens 太小 ───")
    poem = ("调用 write_file 把这首诗存进 long.txt，正文必须是这四句原样重复二十遍："
            "床前明月光，疑是地上霜。举头望明月，低头思故乡。")
    for mt in [25, 60, 120]:
        for label, extra in [("关思考", {"reasoning": "none"}), ("开思考", {})]:
            r = run(poem, max_tokens=mt, verbose=False, **extra)
            print(f"  max_tokens={mt:3d} {label} finish={r['finish']!s:7s} "
                  f"{r['status']} -> {r['content'][:46]!r}")

    print("\n─── 4. 模型只说不做 ───")
    demo_只说不做()
