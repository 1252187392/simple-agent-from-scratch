"""
工具变多之后：选错率、prompt 成本、一次要多个调用怎么办。

跑法：  python step6_many_tools.py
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

# 工具目录：名字 + 一句话说明 + 参数
CATALOG = {
    "base64_encode": ("把文本编码成 base64", ["text"]),
    "count_words": ("统计一个文件的字符数和行数", ["path"]),
    "calc": ("计算一个算术表达式", ["expr"]),
    "read_file": ("读取文件的全部内容", ["path"]),
    "list_dir": ("列出目录下的文件", ["path"]),
    "search_text": ("在目录里搜关键字，返回命中的行", ["keyword", "path"]),
    "get_time": ("获取当前时间和日期", []),
    "hash_text": ("对文本计算哈希值", ["text", "algo"]),
    "base64_decode": ("把 base64 字符串解码回文本", ["text"]),
    "json_format": ("格式化一段 JSON 文本", ["text"]),
    "random_num": ("生成一个随机整数", ["n"]),
    "fetch_url": ("抓取网页的正文", ["url"]),
    "send_email": ("发送一封邮件", ["to", "subject", "body"]),
    "create_dir": ("创建目录", ["path"]),
    "delete_file": ("删除文件", ["path"]),
    "rename_file": ("重命名文件", ["old", "new"]),
}

# 两个目标任务排在最前，否则"2 个工具"那一档根本没有答案可选
ORDER = ["base64_encode", "count_words"] + [k for k in CATALOG
                                            if k not in ("base64_encode", "count_words")]
TASKS = [("把字符串 hello 转成 base64", "base64_encode"),
         ("统计 notes.txt 有多少个字符", "count_words")]

FORMAT_LINE = """需要调用工具时，只输出一个工具块，不要输出别的文字：
<tool name="工具名"><arg name="参数名">参数值</arg></tool>"""


def build_system(n):
    lines = []
    for name in ORDER[:n]:
        desc, args = CATALOG[name]
        lines.append(f"- {name}({', '.join(args)})：{desc}")
    return f"""你是一个会使用工具的助手。可用工具：

{chr(10).join(lines)}

{FORMAT_LINE}
"""


def chat(messages, **params):
    body = {"model": MODEL, "messages": messages, **params}
    resp = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS, json=body, timeout=180)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    return (data["choices"][0]["message"].get("content") or "",
            data["usage"]["prompt_tokens"])


def chosen(content):
    names = re.findall(r'<tool\s+name="([\w-]+)"', content)
    return names[0] if names else None


def exp_tool_count(runs=3):
    print("─── 工具数量 vs 选对率 / prompt 开销 ───")
    rows = []
    for n in [2, 4, 8, 16]:
        system = build_system(n)
        for task, expect in TASKS:
            hit, tokens = 0, 0
            for _ in range(runs):
                content, pt = chat([{"role": "system", "content": system},
                                    {"role": "user", "content": task}],
                                   max_tokens=400, temperature=0.2)
                tokens = pt
                hit += chosen(content) == expect
            rows.append({"工具数": n, "任务": task, "选对": f"{hit}/{runs}",
                         "prompt_tokens": tokens})
            print(f"  {n:2d} 个工具 | {task:24s} 目标 {expect:14s} 选对 {hit}/{runs}  "
                  f"prompt_tokens={tokens}")
    return rows


def exp_parallel():
    print("\n─── 一次要多个结果：约定怎么写，模型就怎么做 ───")
    task = "同时做两件事：算 12*34，再算 56*78。两个块都要输出。"

    strict = f"""你是一个会使用工具的助手。可用工具：

- calc(expr)：计算算术表达式

{FORMAT_LINE}"""

    multi = """你是一个会使用工具的助手。可用工具：

- calc(expr)：计算算术表达式

需要调用工具时输出工具块，可以一次输出多个，每个块单独占一行：
<tool name="工具名"><arg name="参数名">参数值</arg></tool>"""

    for label, system in [("只允许一个块", strict), ("允许多个块", multi)]:
        content, _ = chat([{"role": "system", "content": system},
                           {"role": "user", "content": task}],
                          max_tokens=1200, temperature=0.2)
        calls = re.findall(r'<tool\s+name="([\w-]+)"\s*>(.*?)</tool>', content, re.S)
        print(f"  {label}: 解析出 {len(calls)} 个块 {[c[0] for c in calls]}")
        print(f"    原文: {content[:140]!r}")
        for name, inner in calls:
            args = dict(re.findall(r'<arg\s+name="([\w-]+)"\s*>(.*?)</arg>', inner, re.S))
            print(f"      按顺序执行 {name}({args})")


def exp_param_semantics():
    """参数说明写不清，模型会自己拍一个值。"""
    print("\n─── 参数的语义没写清，模型就自己编一个 ───")
    system = """你是一个会使用工具的助手。可用工具：

- search_text(keyword, path, limit)：在 path 下搜关键字，limit 是最多返回几条

需要调用工具时，只输出一个工具块：
<tool name="工具名"><arg name="参数名">参数值</arg></tool>"""
    for task in ["在 notes.txt 里搜“预算”，最多返回 2 条",
                 "在 notes.txt 里搜“剩余”，返回全部命中"]:
        for _ in range(2):
            content, _ = chat([{"role": "system", "content": system},
                               {"role": "user", "content": task}],
                              max_tokens=400, temperature=0.2)
            print(f"  {task} -> {content.strip()[:110]!r}")


if __name__ == "__main__":
    import sys
    if "--param" in sys.argv:
        exp_param_semantics()
        raise SystemExit
    rows = exp_tool_count()
    with open("tools_count.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    exp_parallel()
