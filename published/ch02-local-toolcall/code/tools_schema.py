"""
从函数签名生成工具声明，再和手写版逐字段比对。

跑法：  python tools_schema.py
"""
import inspect
import json

from step1_minimal import TOOLS_SCHEMA, read_file, write_file

TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def schema_from(func):
    """从带类型注解的函数生成原生 tools 那套 JSON Schema。"""
    sig = inspect.signature(func)
    props, required = {}, []
    for p in sig.parameters.values():
        props[p.name] = {"type": TYPES[p.annotation]}
        if p.default is inspect._empty:        # 没有默认值 = 必填
            required.append(p.name)
    doc = (func.__doc__ or "").strip().splitlines()
    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": doc[0] if doc else "",
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def to_string_style(func):
    """另一门课教的那种单行散文声明，作为对照。"""
    sig = inspect.signature(func)
    py = {str: "str", int: "int", float: "float", bool: "bool"}
    args = ", ".join(
        f"{p.name}: {py.get(p.annotation, 'any')}" for p in sig.parameters.values()
    )
    ret = py.get(sig.return_annotation, "any")
    return f"Tool Name: {func.__name__}, Description: {(func.__doc__ or '').strip()}, Arguments: {args}, Outputs: {ret}"


def strip_desc(node):
    """去掉 description，只比结构。"""
    if isinstance(node, dict):
        return {k: strip_desc(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [strip_desc(x) for x in node]
    return node


if __name__ == "__main__":
    print("─── 从签名生成的声明 ───")
    for fn in (read_file, write_file):
        print(json.dumps(schema_from(fn), ensure_ascii=False, indent=2))

    print("\n─── 和手写的 TOOLS_SCHEMA 比结构 ───")
    hand = {t["function"]["name"]: t for t in TOOLS_SCHEMA}
    for fn in (read_file, write_file):
        gen = schema_from(fn)
        same = strip_desc(gen) == strip_desc(hand[fn.__name__])
        print(f"  {fn.__name__:11s} 结构一致: {same}")

    print("\n─── 另一种生成方式：单行散文（HF 课程的做法）───")
    for fn in (read_file, write_file):
        print("  " + to_string_style(fn))
