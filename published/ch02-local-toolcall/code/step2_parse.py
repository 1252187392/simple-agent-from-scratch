"""
解析层：同一个模型输出，naive 解析器和宽松解析器的区别。

这一节全部跑在本地，不调 API。样本里哪些是真实输出、哪些是手工构造，注释里标了。

跑法：  python step2_parse.py
"""
import json
import re

# ── 样本：工具都是 read_file / write_file ───────────────────────
SAMPLES = {
    # 真实：约定就是 ```tool + JSON，这是正常输出
    "标准块": '```tool\n{"name": "read_file", "arguments": {"path": "notes.txt"}}\n```',
    # 手工构造：围栏名字写错的样子
    "围栏写成 json": '```json\n{"name": "read_file", "arguments": {"path": "notes.txt"}}\n```',
    # 手工构造：没写围栏，直接一个对象
    "裸对象": '{"name": "read_file", "arguments": {"path": "notes.txt"}}',
    # 手工构造：照真实截断的形状（关思考 + max_tokens 太小，长参数写到一半）
    "被截断": '```tool\n{"name": "write_file", "arguments": {"path": "poem.txt", "content": "床前明月光，疑是地上霜。举头望',
    # 手工构造，用来测修复逻辑
    "单引号 + 尾逗号": "```tool\n{'name': 'read_file', 'arguments': {'path': 'notes.txt',},}\n```",
    # 真实：参数实验里模型给的 limit 就是整数
    "数字参数": '```tool\n{"name": "read_file", "arguments": {"path": "notes.txt", "limit": 20}}\n```',
    # 真实：正文里说"我要调用"，但没有工具块
    "只说不做": "我会调用 read_file 读取 notes.txt，然后告诉你写了什么。",
}


# ── 版本 1：天真的写法 ─────────────────────────────────────
def naive_parse(text):
    """约定什么就只认什么，其它一律当解析失败。"""
    m = re.search(r"```tool\s*(.*?)```", text, re.S)
    if not m:
        return None
    return json.loads(m.group(1))           # 抛异常就往上报


# ── 版本 2：宽松的写法 ─────────────────────────────────────
def _fix_json(s):
    """修三种最常见的坏 JSON：尾逗号、单引号、代码块残留。"""
    s = re.sub(r",\s*([}\]])", r"\1", s)          # 尾逗号
    s = s.replace("'", '"')                        # 单引号
    return s


def tolerant_parse(text):
    """四层兜底，全部失败才返回 None。"""
    # 先定位对象起点：围栏可有可无，名字随便叫
    m = re.search(r"```(?:tool|json)?\s*\{", text)
    start = m.end() - 1 if m else (text.find("{") if "{" in text else -1)
    if start < 0:
        return None
    raw = text[start:].split("```")[0].rstrip()

    # 第 1 层：原样解析
    # 第 2 层：砍到最后一个 } 再解析（后面多半跟了废话）
    # 第 3 层：修掉尾逗号和单引号再解析
    candidates = [raw, raw[:raw.rfind("}") + 1], _fix_json(raw)]
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            return {"name": obj["name"], "arguments": obj.get("arguments") or {}}

    # 第 4 层：被截断/没闭合，只能正则抠字段
    name = re.search(r'"name"\s*:\s*"([\w-]+)"', raw)
    if name:
        args = {}
        # 字符串值，结尾的引号可缺（被截断的那一个就是缺的）
        for k, v in re.findall(r'"(\w+)"\s*:\s*"([^"]*)"?', raw):
            args[k] = v
        # 数字值
        for k, v in re.findall(r'"(\w+)"\s*:\s*(-?\d+(?:\.\d+)?)', raw):
            args[k] = float(v) if "." in v else int(v)
        args.pop("name", None)
        args.pop("arguments", None)
        return {"name": name.group(1), "arguments": args}
    return None


# ── 类型对比：同一个 limit，JSON 和 XML 拿到的类型不一样 ─────
JSON_LIMIT = '```tool\n{"name": "read_file", "arguments": {"limit": 20}}\n```'
XML_LIMIT = '<tool name="read_file"><arg name="limit">20</arg></tool>'


def xml_parse(text):
    m = re.search(r'<tool\s+name="([\w-]+)"\s*>(.*?)</tool>', text, re.S)
    if not m:
        return None
    args = {k: v.strip() for k, v in
            re.findall(r'<arg\s+name="([\w-]+)"\s*>(.*?)</arg>', m.group(2), re.S)}
    return {"name": m.group(1), "arguments": args}


if __name__ == "__main__":
    print(f"{'样本':16s} {'naive':38s} {'宽松':38s}")
    print("-" * 96)
    for label, text in SAMPLES.items():
        try:
            n = repr(naive_parse(text))
        except Exception as e:
            n = f"抛 {type(e).__name__}"
        t = repr(tolerant_parse(text))
        print(f"{label:16s} {n[:36]:38s} {t[:36]:38s}")

    print("\n─── 宽松解析器的结果，展开看 ───")
    for label, text in SAMPLES.items():
        print(f"{label:16s} -> {tolerant_parse(text)}")

    print("\n─── 参数类型 ───")
    j = tolerant_parse(JSON_LIMIT)["arguments"]["limit"]
    x = xml_parse(XML_LIMIT)["arguments"]["limit"]
    print(f"JSON: limit={j!r}  类型 {type(j).__name__}")
    print(f"XML : limit={x!r}  类型 {type(x).__name__}")
