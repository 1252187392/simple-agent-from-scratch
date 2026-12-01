"""
守格式：怎么让模型按约定输出，以及解析失败之后怎么办。

三组实验：
  A. 完全不给格式约定，模型自己会怎么写（5 次采样）
  B. JSON 围栏 vs XML，多行中文参数，4 个模型 x 有无 few-shot
  C. 解析失败回灌重试

跑法：  python step4_guard.py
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


def chat(messages, model=MODEL, **params):
    body = {"model": model, "messages": messages, **params}
    resp = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS, json=body, timeout=180)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    return data["choices"][0]["message"].get("content") or "", data["choices"][0].get("finish_reason")


TOOL_DOC = "- write_note(title, body)：把一条笔记追加到 notes.log，body 可以是多行文本"

TASK = ('调用 write_note，标题是"静夜思"，正文是这首诗的完整四句：'
        '床前明月光，疑是地上霜。举头望明月，低头思故乡。')

FENCE_FMT = """调用工具时只输出一个 JSON 代码块，不要输出别的文字：
```tool
{"name": "工具名", "arguments": {"参数名": "参数值"}}
```"""

XML_FMT = """调用工具时只输出一个工具块，不要输出别的文字：
<tool name="工具名"><arg name="参数名">参数值</arg></tool>"""

FEW_SHOTS = {
    "xml": """
格式示例（只看格式，内容无关）：

用户：把"第一行 第二行"存成标题为"测试"的笔记
你的输出：
<tool name="write_note"><arg name="title">测试</arg><arg name="body">第一行
第二行</arg></tool>

用户：把数字 42 存成标题为"答案"的笔记
你的输出：
<tool name="write_note"><arg name="title">答案</arg><arg name="body">42</arg></tool>
""",
    "fence": """
格式示例（只看格式，内容无关）：

用户：把"第一行 第二行"存成标题为"测试"的笔记
你的输出：
```tool
{"name": "write_note", "arguments": {"title": "测试", "body": "第一行\\n第二行"}}
```

用户：把数字 42 存成标题为"答案"的笔记
你的输出：
```tool
{"name": "write_note", "arguments": {"title": "答案", "body": "42"}}
```
""",
}


def build_system(fmt_text, with_shot, fmt_name="xml"):
    s = f"你是一个会使用工具的助手。可用工具：\n\n{TOOL_DOC}\n\n{fmt_text}\n"
    if with_shot:
        s += FEW_SHOTS[fmt_name]
    return s


# ── 宽松解析（复用本节之前的思路，只认 write_note）───────────
def parse(text):
    m = re.search(r'<tool\s+name="([\w-]+)"\s*>(.*?)</tool>', text, re.S)
    if m:
        args = {k: v.strip() for k, v in
                re.findall(r'<arg\s+name="([\w-]+)"\s*>(.*?)</arg>', m.group(2), re.S)}
        return {"name": m.group(1), "arguments": args}
    m = re.search(r"```(?:tool|json)\s*(.*?)(?:```|$)", text, re.S)
    if m:
        raw = re.sub(r",\s*([}\]])", r"\1", m.group(1))
        try:
            obj = json.loads(raw)
            return {"name": obj["name"], "arguments": obj.get("arguments") or {}}
        except Exception:
            return None
    return None


def check(content):
    call = parse(content)
    outside = re.sub(r"<tool.*?</tool>|```.*?(```|$)", "", content, flags=re.S).strip()
    body = (call or {}).get("arguments", {}).get("body", "")
    return {
        "可解析": call is not None,
        "参数完整": "低头思故乡" in body,
        "无多余正文": outside == "",
    }


# ── 实验 A：不给格式约定 ─────────────────────────────────
def exp_a():
    sys_prompt = f"你是一个会使用工具的助手。可用工具：\n\n{TOOL_DOC}\n"
    print("─── A. 完全不给格式约定，5 次采样 ───")
    shapes = []
    for i in range(5):
        content, _ = chat([{"role": "system", "content": sys_prompt},
                           {"role": "user", "content": TASK}],
                          max_tokens=600, temperature=0.2)
        tags = re.findall(r"<[^>]*tool[^>]*>|```\w*", content)
        shapes.append(" ".join(tags))
        print(f"  第 {i+1} 次: {tags}")
        print(f"          {content[:150]!r}")
    print(f"  5 次里出现了 {len(set(shapes))} 种标签写法\n")
    return shapes


# ── 实验 B：格式 x 模型 x few-shot ────────────────────────
MODELS = ["deepseek-v4.1-flash", "qwen3.8-flash", "mimo-v2.6-flash", "longcat-2.5"]


def exp_b(runs=3):
    print("─── B. 多行中文参数，JSON 围栏 vs XML ───")
    rows = []
    for fmt_name, fmt_text in [("xml", XML_FMT), ("fence", FENCE_FMT)]:
        for model in MODELS:
            for shot in [0, 2]:
                stat = {"ok": 0, "full": 0, "clean": 0, "n": 0}
                for _ in range(runs):
                    content, finish = chat(
                        [{"role": "system", "content": build_system(fmt_text, shot, fmt_name)},
                         {"role": "user", "content": TASK}],
                        model=model, max_tokens=700, temperature=0.2)
                    r = check(content)
                    stat["n"] += 1
                    stat["ok"] += r["可解析"]
                    stat["full"] += r["参数完整"]
                    stat["clean"] += r["无多余正文"]
                rows.append({"格式": fmt_name, "模型": model, "示例": shot, **stat})
                print(f"  {fmt_name:6s} {model:20s} 示例{shot} "
                      f"可解析 {stat['ok']}/{stat['n']} "
                      f"参数完整 {stat['full']}/{stat['n']} "
                      f"无多余正文 {stat['clean']}/{stat['n']}")
    return rows


# ── 实验 C：解析失败回灌重试 ─────────────────────────────
POEM_TASK = ("调用 write_note 把这首诗存下来，正文必须是这四句原样重复二十遍："
             "床前明月光，疑是地上霜。举头望明月，低头思故乡。")


def run_with_retry(task, max_tries=3, first_max_tokens=25):
    system = build_system(FENCE_FMT, 0)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": task}]
    log = []
    for attempt in range(1, max_tries + 1):
        # 第一轮故意给很小的输出上限，模拟被截断
        mt = first_max_tokens if attempt == 1 else 700
        content, finish = chat(messages, max_tokens=mt, temperature=0.2,
                               reasoning_effort="none")
        messages.append({"role": "assistant", "content": content})
        call = parse(content)
        body = (call or {}).get("arguments", {}).get("body", "")
        log.append({"尝试": attempt, "finish": finish, "原始输出": content[:120],
                    "可解析": bool(call), "参数完整": "低头思故乡" in body})

        if call and "低头思故乡" in body:
            return log, call
        # 失败原因要具体，模型才知道改什么
        why = "输出被截断，JSON 不完整" if finish == "length" else \
              ("解析不出工具块" if not call else "body 参数不完整")
        messages.append({"role": "user",
                         "content": f"上一次的输出有问题：{why}。"
                                    f"请重新输出一个完整的工具块，所有参数都写全。"})
    return log, None


def exp_c():
    print("\n─── C. 解析失败之后：把错误回灌 ───")
    log, call = run_with_retry(TASK)
    for item in log:
        print(f"  第 {item['尝试']} 次 finish={item['finish']:6s} "
              f"可解析={item['可解析']} 参数完整={item['参数完整']}")
    print("  最终拿到:", json.dumps(call, ensure_ascii=False)[:160] if call else None)
    return log


if __name__ == "__main__":
    if "--a" in sys.argv:
        exp_a()
    elif "--b" in sys.argv:
        rows = exp_b()
        with open("guard_b.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    elif "--c" in sys.argv:
        exp_c()
    else:
        exp_a()
        rows = exp_b()
        with open("guard_b.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        exp_c()
