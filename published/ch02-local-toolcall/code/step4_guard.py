"""
守格式：怎么让模型按约定输出，以及解析失败之后怎么办。

三组实验：
  A. 只给工具声明、不给输出格式（散文声明 / schema 声明各 5 次）
  B. JSON 代码块 vs XML，多行中文参数，4 个模型 x 有无 few-shot
  C. 解析失败回灌重试

跑法：  python step4_guard.py          # 全部
        python step4_guard.py --a      # 只跑 A
        python step4_guard.py --b      # 只跑 B
        python step4_guard.py --c      # 只跑 C
"""
import json
import re
import sys

import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS
from step3_formats import parse_json, parse_xml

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


TOOL_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "把文本写入文件，文件已存在会覆盖。需要保存结果时用它。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "目标文件路径"},
                "content": {"type": "string", "description": "要写入的完整内容，可以是多行文本"},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
}]
TOOL_DOC = json.dumps(TOOL_SCHEMA, ensure_ascii=False, indent=2)

TASK = ('调用 write_file，把这首诗存进 poem.txt，正文是完整四句：'
        '床前明月光，疑是地上霜。举头望明月，低头思故乡。')

JSON_FMT = """需要调用工具时，只输出一个 JSON 代码块，不要输出别的文字：
```tool
{"name": "工具名", "arguments": {"参数名": "参数值"}}
```"""

XML_FMT = """需要调用工具时，只输出一个工具块，不要输出别的文字：
<tool name="工具名"><arg name="参数名">参数值</arg></tool>"""

FEW_SHOTS = {
    "json": """
格式示例（只看格式，内容无关）：

用户：把"第一行 第二行"存成标题为"测试"的文件
你的输出：
```tool
{"name": "write_file", "arguments": {"path": "test.txt", "content": "第一行\\n第二行"}}
```

用户：把数字 42 存进 answer.txt
你的输出：
```tool
{"name": "write_file", "arguments": {"path": "answer.txt", "content": "42"}}
```
""",
    "xml": """
格式示例（只看格式，内容无关）：

用户：把"第一行 第二行"存成标题为"测试"的文件
你的输出：
<tool name="write_file"><arg name="path">test.txt</arg><arg name="content">第一行
第二行</arg></tool>

用户：把数字 42 存进 answer.txt
你的输出：
<tool name="write_file"><arg name="path">answer.txt</arg><arg name="content">42</arg></tool>
""",
}

PARSERS = {"json": parse_json, "xml": parse_xml}


def build_system(fmt_text, with_shot, fmt_name):
    s = f"你是一个会使用工具的助手。可用工具用 JSON Schema 描述：\n\n{TOOL_DOC}\n\n{fmt_text}\n"
    if with_shot:
        s += FEW_SHOTS[fmt_name]
    return s


def check(content, fmt_name):
    """可解析、参数完整、块外没有多余正文。"""
    calls = PARSERS[fmt_name](content)
    call = calls[0] if calls else None
    body = (call or {}).get("arguments", {}).get("content", "")
    if fmt_name == "json":
        outside = re.sub(r"```.*?```", "", content, flags=re.S).strip()
    else:
        outside = re.sub(r"<tool.*?</tool>", "", content, flags=re.S).strip()
    return {
        "可解析": call is not None,
        "参数完整": "低头思故乡" in str(body),
        "无多余正文": outside == "",
    }


# ── 实验 A：只给声明，不给格式 ───────────────────────────
def exp_a(times=5):
    prose = "- write_file(path, content)：把文本写入文件，文件已存在会覆盖"
    for mode, header in [("prose", prose), ("schema", TOOL_DOC)]:
        sys_prompt = ("你是一个会使用工具的助手。可用工具：\n\n" + header + "\n")
        print(f"─── A. 只给{mode}声明，不给输出格式，{times} 次采样 ───")
        shapes = []
        for i in range(times):
            content, _ = chat([{"role": "system", "content": sys_prompt},
                               {"role": "user", "content": TASK}],
                              max_tokens=600, temperature=0.2)
            if "DSML" in content:
                shape = "原生特殊token（DSML）"
            elif "<tool_call" in content:
                shape = "<tool_call> 标签"
            elif "```tool" in content:
                shape = "```tool 代码块"
            else:
                shape = "其它"
            shapes.append(shape)
            print(f"  第 {i+1} 次: {shape}")
            print(f"          {content[:130]!r}")
        from collections import Counter
        print(f"  {times} 次分布: {dict(Counter(shapes))}\n")
    return shapes


# ── 实验 B：格式 x 模型 x few-shot ────────────────────────
MODELS = ["deepseek-v4.1-flash", "qwen3.8-flash", "mimo-v2.6-flash", "longcat-2.5"]


def exp_b(runs=3):
    print("─── B. 多行中文参数，JSON 代码块 vs XML ───")
    rows = []
    for fmt_name, fmt_text in [("json", JSON_FMT), ("xml", XML_FMT)]:
        for model in MODELS:
            for shot in [0, 2]:
                stat = {"ok": 0, "full": 0, "clean": 0, "n": 0}
                for _ in range(runs):
                    content, finish = chat(
                        [{"role": "system", "content": build_system(fmt_text, shot, fmt_name)},
                         {"role": "user", "content": TASK}],
                        model=model, max_tokens=700, temperature=0.2)
                    r = check(content, fmt_name)
                    stat["n"] += 1
                    stat["ok"] += r["可解析"]
                    stat["full"] += r["参数完整"]
                    stat["clean"] += r["无多余正文"]
                rows.append({"格式": fmt_name, "模型": model, "示例": shot, **stat})
                print(f"  {fmt_name:5s} {model:20s} 示例{shot} "
                      f"可解析 {stat['ok']}/{stat['n']} "
                      f"参数完整 {stat['full']}/{stat['n']} "
                      f"无多余正文 {stat['clean']}/{stat['n']}")
    return rows


# ── 实验 C：解析失败回灌重试 ─────────────────────────────
POEM_TASK = ("调用 write_file 把这首诗存进 long.txt，正文必须是这四句原样重复二十遍："
             "床前明月光，疑是地上霜。举头望明月，低头思故乡。")


def run_with_retry(task, max_tries=3, first_max_tokens=25):
    messages = [{"role": "system", "content": build_system(JSON_FMT, 0, "json")},
                {"role": "user", "content": task}]
    log = []
    for attempt in range(1, max_tries + 1):
        # 第一轮故意给很小的输出上限，模拟被截断
        mt = first_max_tokens if attempt == 1 else 900
        content, finish = chat(messages, max_tokens=mt, temperature=0.2,
                               reasoning_effort="none")
        messages.append({"role": "assistant", "content": content})

        calls = parse_json(content)
        call = calls[0] if calls else None
        body = (call or {}).get("arguments", {}).get("content", "")
        log.append({"尝试": attempt, "finish": finish, "原始输出": content[:120],
                    "可解析": bool(call), "参数完整": "低头思故乡" in str(body)})

        if call and "低头思故乡" in str(body):
            return log, call
        # 失败原因要具体，模型才知道改什么
        why = "输出被截断，JSON 不完整" if finish == "length" else \
              ("解析不出工具块" if not call else "content 参数不完整")
        messages.append({"role": "user",
                         "content": f"上一次的输出有问题：{why}。"
                                    f"请重新输出一个完整的工具块，所有参数都写全。"})
    return log, None


def exp_c():
    print("\n─── C. 解析失败之后：把错误回灌 ───")
    log, call = run_with_retry(POEM_TASK)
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
