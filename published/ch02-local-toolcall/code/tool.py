"""
把「普通函数」变成「能交给模型的工具」。

一条规矩：名字、参数类型、哪些必填，这些都写在函数签名里，不该重复抄一遍；
真正需要人写的只有语义——这个工具是干什么的、每个参数是什么意思。

跑法：  python tool.py
"""
import inspect
import json

TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


class Tool:
    """一个工具 = 一个普通函数 + 一小段人写的语义。"""

    def __init__(self, fn, *, name=None, description=None, params=None):
        self.fn = fn
        self.name = name or fn.__name__
        self.description = description or self._first_line(fn.__doc__)
        self.params = params or {}
        self.schema = {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        p.name: {
                            "type": (TYPES.get(p.annotation)
                                     or TYPES.get(type(p.default))
                                     or "string"),
                            "description": self.params.get(p.name, ""),
                        }
                        for p in self.signature.parameters.values()
                    },
                    "required": [p.name for p in self.signature.parameters.values()
                                 if p.default is inspect._empty],
                    "additionalProperties": False,
                },
            },
        }

    @property
    def signature(self):
        return inspect.signature(self.fn)

    def __call__(self, **arguments):
        return self.fn(**arguments)

    @staticmethod
    def _first_line(doc):
        return (doc or "").strip().splitlines()[0] if (doc or "").strip() else ""


class ToolBox:
    """一组工具：统一生成声明文本，统一分发调用。"""

    def __init__(self, *tools):
        self.tools = {t.name: t for t in tools}

    def schema(self):
        return [t.schema for t in self.tools.values()]

    def describe(self):
        return json.dumps(self.schema(), ensure_ascii=False, indent=2)

    def call(self, name, arguments):
        """找不到工具、函数内部报错，都返回文本——报错也要回灌给模型。"""
        tool = self.tools.get(name)
        if tool is None:
            return f"没有这个工具：{name}（可用：{', '.join(self.tools)}）"
        try:
            return str(tool(**arguments))[:2000]
        except Exception as e:                     # noqa: BLE001
            return f"工具执行出错：{type(e).__name__}: {e}"


if __name__ == "__main__":
    def add(a: int, b: int = 1) -> str:
        """把两个数加起来。"""
        return str(a + b)

    box = ToolBox(Tool(add, params={"a": "被加数", "b": "加数，默认 1"}))
    print(box.describe())
    print("调用 ->", box.call("add", {"a": 2}))
    print("调不存在的 ->", box.call("nope", {}))
