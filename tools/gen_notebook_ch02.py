"""生成并执行第 2 篇的 notebook（带真实输出）。"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent   # 仓库根，换机器也能跑
CH = ROOT / "published" / "ch02-local-toolcall"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                             "name": "python3"}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 从零实现 Agent（二）：不用 tools 参数，自己实现 function call

这是可执行的配套 notebook。逻辑都在 `./code/` 的 `.py` 文件里，这里只负责调用和展示真实输出。
改任何一个参数重跑，看到的就是刚生成的结果。

配套文章：`./article.md`

> 这一章的例子都是"一次调用一个工具"。多步循环在最后一节露个骨架，展开在下一篇。
""")

code("""
import os, sys, json
from pathlib import Path
import pandas as pd

EP = Path.cwd() / "code"
os.chdir(EP)                 # notes.txt 等文件在 code/ 下
sys.path.insert(0, str(EP))

import config
print("endpoint :", config.BASE_URL)
print("model    :", config.MODEL)
print("key      :", "已加载" if config.API_KEY else "缺失")
""")

# ── 第 2 节 ──
md("""
## 二、一次调用

`call_once()` 只走两轮：模型要工具，客户端执行并把结果回灌，模型给答案。
""")

code("""
import importlib
import step1_minimal as s1

s1 = importlib.reload(s1)
print("任务：notes.txt 第一行写了什么")
print("答案：", s1.call_once("notes.txt 第一行写了什么"))
""")

md("""
### 写文件时，模型有时会想再读一次

写完之后它可能不放心，再发一个 `read_file` 想核对。这一章的客户端只支持一次调用，
遇到这种情况只能把那个工具块当答案返回，`call_once` 会打一行提示。

下面这次运行模型直接给了结论，没走那条路——同一份代码，换个时间跑就可能看见。
""")

code("""
print("任务：把「已完成」三个字写进 status.txt")
print("答案：", s1.call_once("把「已完成」三个字写进 status.txt"))
""")

md("""
### 声明可以从签名生成

`tools_schema.py` 用 `inspect` 从类型注解生成同一份 schema，再和手写版比结构。
""")

code("""
import importlib
import tools_schema as ts

ts = importlib.reload(ts)
hand = {t["function"]["name"]: t for t in s1.TOOLS_SCHEMA}
for fn in (ts.read_file, ts.write_file):
    gen = ts.schema_from(fn)
    print(fn.__name__, "结构一致:", ts.strip_desc(gen) == ts.strip_desc(hand[fn.__name__]))
print("散文版:", ts.to_string_style(ts.read_file))
""")

# ── 第 3 节 ──
md("""
## 三、解析

七个样本，两个解析器。这一节不调 API。
""")

code("""
from step2_parse import SAMPLES, naive_parse, tolerant_parse

rows = []
for label, text in SAMPLES.items():
    try:
        naive = repr(naive_parse(text))
    except Exception as e:
        naive = f"抛 {type(e).__name__}"
    rows.append({"样本": label, "naive": naive[:34], "宽松": repr(tolerant_parse(text))[:46]})
pd.DataFrame(rows)
""")

md("""
被截断那条：宽松解析器捞回了工具名和 `path`，`content` 是半句诗。解析成功不等于参数完整。
""")

code("""
print(tolerant_parse(SAMPLES["被截断"]))
print("只说不做 ->", tolerant_parse(SAMPLES["只说不做"]))
print("JSON 的 limit:", repr(tolerant_parse(SAMPLES["数字参数"])["arguments"]["limit"]))
""")

# ── 第 4 节 ──
md("""
## 四、三种格式

同一条任务跑三种格式，看第一轮输出的形状。`run_task` 是 `step3_formats.py` 里的完整循环。
""")

code("""
import importlib
import step3_formats as s3

s3 = importlib.reload(s3)
task = "把「已完成」三个字写进 status.txt"
for fmt in s3.FORMATS:
    if os.path.exists("status.txt"):
        os.remove("status.txt")
    r = s3.run_task(fmt, task)
    print(f"{fmt:6s} 首轮可解析={r['first_parse_ok']} 轮数={r['steps']} "
          f"调用={[c['name'] for c in r['calls']]}")
    print("       文件写出来了吗:", os.path.exists("status.txt"))
""")

# ── 第 5 节 ──
md("""
## 五、守格式

### 只给声明，不给格式
""")

code("""
import importlib
import step4_guard as s4

s4 = importlib.reload(s4)
shapes = s4.exp_a()
print("两组各 5 次的分布见上面输出")
""")

md("""
### few-shot 有没有用

同一个模型，同一条任务，不加示例和加两个示例各跑 3 次。把 `MODELS` 换成别的模型可以自己比。
""")

code("""
rows = []
for shot in [0, 2]:
    for _ in range(3):
        content, finish = s4.chat(
            [{"role": "system", "content": s4.build_system(s4.JSON_FMT, shot, "json")},
             {"role": "user", "content": s4.TASK}],
            max_tokens=700, temperature=0.2)
        r = s4.check(content, "json")
        rows.append({"示例数": shot, "finish": finish,
                     "可解析": r["可解析"], "参数完整": r["参数完整"],
                     "无多余正文": r["无多余正文"]})
pd.DataFrame(rows)
""")

md("""
### 解析失败回灌

第一条故意给 25 token 的输出上限，制造截断。
""")

code("""
log, call = s4.run_with_retry(s4.POEM_TASK)
for item in log:
    print(f"第 {item['尝试']} 次 finish={item['finish']} "
          f"可解析={item['可解析']} 参数完整={item['参数完整']}")
print("最终:", json.dumps(call, ensure_ascii=False)[:120])
""")

# ── 第 6 节 ──
md("""
## 六、工具变多与一次多个

只跑每档各 1 次，完整的三次采样在 `python step5_many_tools.py`。
""")

code("""
import importlib
import step5_many_tools as s5

s5 = importlib.reload(s5)
rows = []
for n in [2, 8, 16]:
    system = s5.build_system(n)
    content, pt, _ = s5.chat([{"role": "system", "content": system},
                              {"role": "user", "content": "把字符串 hello 写进 hello.txt"}],
                             max_tokens=400, temperature=0.2)
    rows.append({"工具数": n, "选中": s5.chosen(content), "prompt_tokens": pt})
pd.DataFrame(rows)
""")

md("""
### 约定决定不了能不能一次输出多个块
""")

code("""
s5.exp_parallel()
""")

md("""
### 参数语义
""")

code("""
s5.exp_param_semantics()
""")

# ── 第 8 节 ──
md("""
## 八、把一次变成多步

`run()` 就是第 2 节的 `call_once` 加一个 `for`：有工具块就再调一轮，没有就结束。
这一章只用它验证一下骨架能跑，循环的坑在第 3 篇。
""")

code("""
print("任务：读 notes.txt 的预算，写进 budget.txt，再读回来确认")
print("答案：", s1.run("读 notes.txt 里的预算，把这一行写进 budget.txt，然后读回来确认", verbose=True))
""")

md("""
---

## 接下来

- 第 1 篇：`../ch01-llm-api/article.md`
- 番外（provider 封装）：`../aux01-provider/article.md`
- 下一篇（循环与终止）：`../ch03-agent-loop/`
""")

nb.cells = cells
print("执行 notebook ...")
client = NotebookClient(nb, timeout=900, kernel_name="python3",
                        resources={"metadata": {"path": str(CH)}})
client.execute()

out = CH / "notebook.ipynb"
nbf.write(nb, str(out))
print("已生成:", out, "| cell 数:", len(nb.cells))
