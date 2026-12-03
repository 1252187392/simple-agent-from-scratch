"""
三种文本协议的完整循环：解析、执行、回灌、判定结束，然后跑同一批任务比成功率。

主线是 JSON 代码块，另外两种格式作为对照。工具只有两个：read_file / write_file。

跑法：  python step3_formats.py            # 全量：3 格式 x 6 任务 x 3 次
        python step3_formats.py --quick    # 只跑一次
"""
import json
import os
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


# ── 工具：直接用第一节那两个 ─────────────────────────────
from step1_minimal import read_file, write_file, TOOLS_SCHEMA

TOOLS = {"read_file": read_file, "write_file": write_file}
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
    # ReAct 只有一行参数，写文件的两个参数根本放不下，只能先保住 path
    args = {"path": value}
    return [{"name": name, "arguments": args}]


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


# ── 任务集：每个任务都能验，答案要么在回复里，要么在写出来的文件里 ──
TASKS = [
    ("notes.txt 第一行写了什么", "项目", None),
    ("notes.txt 里的预算是多少元", "128", None),
    ("notes.txt 有几行非空行", "4", None),
    ("把「已完成」三个字写进 status.txt", "已完成", "status.txt"),
    ("把数字 1024 写进 answer.txt", "1024", "answer.txt"),
    ("把「预算 128 元」写进 budget.txt", "预算", "budget.txt"),
]


def success(r, expect, outfile):
    """写文件的任务只看文件有没有落地，读任务才看回复。

    模型完全可能在没调用工具的情况下说"已完成"，所以写任务不能认回复。
    """
    if outfile is not None:
        if not os.path.exists(outfile):
            return False
        body = open(outfile, encoding="utf-8").read()
        return expect in re.sub(r"[,\s]", "", body)
    return expect in re.sub(r"[,\s]", "", r["content"])


def run_all(times=3):
    rows = []
    for fmt_name in FORMATS:
        for task, expect, outfile in TASKS:
            for i in range(times):
                if outfile and os.path.exists(outfile):
                    os.remove(outfile)          # 别让上一轮的文件冒充这一轮
                r = run_task(fmt_name, task)
                ok = success(r, expect, outfile)
                rows.append({"格式": fmt_name, "任务": task, "第几次": i + 1,
                             "首轮可解析": "✅" if r["first_parse_ok"] else "❌",
                             "任务成功": "✅" if ok else "❌",
                             "轮数": r["steps"]})
    return rows


if __name__ == "__main__":
    times = 1 if "--quick" in sys.argv else 3
    rows = run_all(times)
    for r in rows:
        print(f"{r['格式']:6s} | {r['任务']:34s} | 首轮{r['首轮可解析']} "
              f"成功{r['任务成功']} 轮数{r['轮数']}")

    print("\n─── 汇总 ───")
    for fmt_name in FORMATS:
        sub = [r for r in rows if r["格式"] == fmt_name]
        parse_ok = sum(r["首轮可解析"] == "✅" for r in sub)
        done = sum(r["任务成功"] == "✅" for r in sub)
        print(f"{fmt_name:6s} 首轮可解析 {parse_ok}/{len(sub)}  "
              f"任务成功 {done}/{len(sub)}")

    with open(f"formats_times{times}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
