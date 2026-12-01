"""
三种文本协议的完整循环：解析、执行、回灌、判定结束，然后跑同一批任务比成功率。

主线是 JSON 代码块，另外两种格式作为对照。

跑法：  python step3_formats.py            # 全量：3 格式 x 6 任务 x 3 次
        python step3_formats.py --quick    # 只跑一次，用于快速看效果
"""
import json
import re
import sys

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
    return (data["choices"][0]["message"].get("content") or "",
            data["choices"][0].get("finish_reason"))


# ── 工具 ────────────────────────────────────────────────
# 直接用第一节写好的那两个，不重新实现一遍
from step1_minimal import calc, read_file, TOOLS_SCHEMA

TOOLS = {"calc": calc, "read_file": read_file}
# 工具声明用原生 tools 参数那套 JSON Schema，三种格式共用
TOOL_DOC = json.dumps(TOOLS_SCHEMA, ensure_ascii=False, indent=2)


# ── 三种格式：只是 system prompt 和解析函数不同 ──────────
def parse_json(text):
    m = re.search(r"```(?:tool|json)?\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    return [{"name": obj.get("name"), "arguments": obj.get("arguments") or {}}]


def parse_xml(text):
    m = re.search(r'<tool\s+name="([\w-]+)"\s*>(.*?)</tool>', text, re.S)
    if not m:
        return []
    args = {k: v.strip() for k, v in
            re.findall(r'<arg\s+name="([\w-]+)"\s*>(.*?)</arg>', m.group(2), re.S)}
    return [{"name": m.group(1), "arguments": args}]


def parse_react(text):
    m = re.search(r"Action:\s*([\w-]+)\s*\n\s*Action Input:\s*(.+)", text)
    if not m:
        return []
    name, value = m.group(1), m.group(2).strip()
    # ReAct 只有一行参数，得按工具名决定它叫什么
    key = "expr" if name == "calc" else "path"
    return [{"name": name, "arguments": {key: value}}]


FORMATS = {
    "json": {
        "system": f"""你是一个会使用工具的助手。可用工具用 JSON Schema 描述：

{TOOL_DOC}

需要调用工具时，只输出一个 JSON 代码块，不要输出别的文字：
```tool
{{"name": "工具名", "arguments": {{"参数名": "参数值"}}}}
```

工具结果会以「工具结果：...」返回。任务完成后输出：
```final
最终答案
```""",
        "parse": parse_json,
        "result": "工具结果：{}",
        "fake": r"工具结果：",
    },
    "xml": {
        "system": f"""你是一个会使用工具的助手。可用工具用 JSON Schema 描述：

{TOOL_DOC}

需要调用工具时，只输出一个工具块，不要输出别的文字：
<tool name="工具名"><arg name="参数名">参数值</arg></tool>

工具结果会以 <result>...</result> 返回。任务完成后输出 <final>最终答案</final>。""",
        "parse": parse_xml,
        "result": "<result>{}</result>",
        "fake": r"<result>",
    },
    "react": {
        "system": f"""你是一个会使用工具的助手。可用工具用 JSON Schema 描述：

{TOOL_DOC}

按下面的格式输出，一次一步：
Thought: 你的思考
Action: 工具名
Action Input: 参数

工具结果会以 Observation: ... 返回。任务完成时输出：
Thought: 我知道答案了
Final Answer: 最终答案""",
        "parse": parse_react,
        "result": "Observation: {}",
        "fake": r"(?m)^Observation\s*:",
    },
}


# ── 同一个循环，换解析器就行 ─────────────────────────────
def run_task(fmt_name, task, max_steps=5, verbose=False):
    fmt = FORMATS[fmt_name]
    messages = [{"role": "system", "content": fmt["system"]},
                {"role": "user", "content": task}]
    calls, fake_obs, first_parse_ok = [], False, None
    for step in range(1, max_steps + 1):
        content, finish = chat(messages, max_tokens=900, temperature=0.2)
        messages.append({"role": "assistant", "content": content})
        if verbose:
            print(f"  [{step}] {content!r}")

        if re.search(fmt["fake"], content) and step == 1:
            fake_obs = True                     # 模型自己编了观察结果
        parsed = fmt["parse"](content)
        if first_parse_ok is None:
            first_parse_ok = bool(parsed)

        if not parsed:                          # 没有工具块 = 认为它给了结论
            return {"content": content, "first_parse_ok": first_parse_ok,
                    "calls": calls, "fake_obs": fake_obs, "steps": step,
                    "finish": finish}

        call = parsed[0]
        calls.append(call)
        fn = TOOLS.get(call["name"])
        try:
            result = str(fn(**call["arguments"])) if fn else f"没有这个工具：{call['name']}"
        except Exception as e:
            result = f"工具执行出错：{e}"
        messages.append({"role": "user", "content": fmt["result"].format(result[:2000])})
    return {"content": "达到步数上限", "first_parse_ok": first_parse_ok,
            "calls": calls, "fake_obs": fake_obs, "steps": max_steps, "finish": None}


# ── 任务集：每个任务都有可检查的正确答案 ─────────────────
TASKS = [
    ("算 1234*5678", "7006652"),
    ("算 (3.5+2.5)*12/3", "24"),
    ("notes.txt 里的预算是多少元", "128"),
    ("notes.txt 有几行非空行", "4"),
    ("读 notes.txt 里的预算，把它乘以 8", "1024"),
    ("算 123456*654321 等于多少，结果有几位数字", "11"),
]


def run_all(times=3):
    rows = []
    for fmt_name in FORMATS:
        for task, expect in TASKS:
            for i in range(times):
                r = run_task(fmt_name, task)
                ok = expect in re.sub(r"[,\s]", "", r["content"])
                rows.append({"格式": fmt_name, "任务": task, "第几次": i + 1,
                             "首轮可解析": "✅" if r["first_parse_ok"] else "❌",
                             "任务成功": "✅" if ok else "❌",
                             "自造观察": "⚠️" if r["fake_obs"] else "",
                             "轮数": r["steps"]})
    return rows


if __name__ == "__main__":
    times = 1 if "--quick" in sys.argv else 3
    rows = run_all(times)
    for r in rows:
        print(f"{r['格式']:6s} | {r['任务']:34s} | 首轮{r['首轮可解析']} "
              f"成功{r['任务成功']} {r['自造观察']} 轮数{r['轮数']}")

    print("\n─── 汇总 ───")
    for fmt_name in FORMATS:
        sub = [r for r in rows if r["格式"] == fmt_name]
        parse_ok = sum(r["首轮可解析"] == "✅" for r in sub)
        done = sum(r["任务成功"] == "✅" for r in sub)
        print(f"{fmt_name:6s} 首轮可解析 {parse_ok}/{len(sub)}  "
              f"任务成功 {done}/{len(sub)}")

    with open(f"formats_times{times}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
