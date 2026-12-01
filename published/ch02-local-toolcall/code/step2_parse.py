"""
解析层：同一个模型输出，naive 解析器和宽松解析器的区别。

这一节全部跑在本地，不调 API —— 样本是从真实调用里抄下来的（下面会标注来源），
所以你可以反复重跑，结果不变。
"""
import json
import re

# ── 真实样本：都是从 deepseek-v4.1-flash 上抄下来的原文 ──────────
SAMPLES = {
    # 没有约定标签名时，模型三次给出三种写法
    "自创标签 1": '<tool_call name="calc">\n<arg name="expr">1234*5678</arg>\n</tool_call>',
    "自创标签 2": '<toolcall name="calc">\n<parameter name="expr">12*34</parameter>\n</toolcall>',
    # 约定的是 ```tool，模型偶尔写成 ```json
    "围栏写成 json": '```json\n{"name": "calc", "arguments": {"expr": "12*34"}}\n```',
    # 关掉思考 + max_tokens 太小，JSON 被截成半截
    "被截断": '```tool\n{"name": "write_note", "arguments": {"title": "静夜思", "body": "床前明月光，疑是地上霜。举头望',
    # 模型自己改了引号风格（手工构造，用来测修复逻辑）
    "单引号 + 尾逗号": "```tool\n{'name': 'calc', 'arguments': {'expr': '12*34',},}\n```",
    # 正文里说"我要调用"，但没有工具块
    "只说不做": "我会调用 calc 计算 1234*5678，然后告诉你结果。",
}


# ── 版本 1：天真的写法 ─────────────────────────────────────
def naive_parse(text):
    """约定什么就只认什么，其它一律当解析失败。"""
    m = re.search(r"```tool\s*(.*?)```", text, re.S)
    if not m:
        return None
    return json.loads(m.group(1))           # 抛异常就往上报


# ── 版本 2：宽松的写法 ─────────────────────────────────────
FENCE_RE = re.compile(r"```(?:tool|json|xml)?\s*(.*?)(?:```|$)", re.S)
JSON_OBJ_RE = re.compile(r'\{.*\}', re.S)
XML_CALL_RE = re.compile(r'<(\w*?tool\w*)\s+name="([\w-]+)"\s*>(.*?)(?:</\1>|$)', re.S)
XML_ARG_RE = re.compile(r'<(\w+)\s+name="([\w-]+)"\s*>(.*?)</\1>', re.S)


def _fix_json(s):
    """修几种最常见的坏 JSON：尾逗号、单引号、裸换行。"""
    s = re.sub(r",\s*([}\]])", r"\1", s)          # 尾逗号
    s = s.replace("'", '"')                        # 单引号
    return s


def tolerant_parse(text):
    """三层兜底，全部失败才返回 None。"""
    # 第 1 层：XML 形状（不管标签叫 tool / tool_call / toolcall）
    m = XML_CALL_RE.search(text)
    if m:
        args = {k: v.strip() for _, k, v in XML_ARG_RE.findall(m.group(3))}
        return {"name": m.group(2), "arguments": args}

    # 第 2 层：JSON 形状，围栏可有可无、名字随便叫
    m = FENCE_RE.search(text) or JSON_OBJ_RE.search(text)
    if not m:
        return None
    raw = m.group(1) if m.re is FENCE_RE else m.group(0)
    for candidate in (raw, _fix_json(raw), raw[:raw.rfind("}") + 1] or raw):
        try:
            obj = json.loads(_fix_json(candidate))
        except json.JSONDecodeError:
            continue
        if "name" in obj:
            return {"name": obj["name"], "arguments": obj.get("arguments") or {}}

    # 第 3 层：被截断/没闭合，只能用正则抠字段
    name = re.search(r'"?name"?\s*:\s*"([\w-]+)"', raw)
    if name:
        args = dict(re.findall(r'"(\w+)"\s*:\s*"([^"]*)"', raw))
        args.pop("name", None)
        return {"name": name.group(1), "arguments": args}
    return None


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
