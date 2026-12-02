"""生成并执行第 2 篇的 notebook（带真实输出）。"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path.home() / "agent-from-scratch"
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
改任何一个数字重跑，看到的都是刚生成的结果。

配套文章：`./article.md`

> 建议按顺序执行。第 2、3 节不调 API，跑得很快；第 4 到 7 节会发起真实请求。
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
## 二、最简版

`run()` 就是六段代码拼起来的循环。下面让它读一行、再写一行，两个工具都用上。
""")

code("""
import importlib
import step1_minimal as s1

s1 = importlib.reload(s1)
print("任务：读 notes.txt，把第一行写进 first.txt")
answer = s1.run("读 notes.txt，把第一行写进 first.txt")
print("\\n最终答案：", answer)
""")

md("""
### 工具报错也要回灌

同一个循环，任务指向一个不存在的文件。模型会拿到错误文本，然后自己处理。
""")

code("""
answer = s1.run("读 README.md 的第一行，告诉我写了什么")
print("\\n最终答案：", answer)
""")

# ── 第 3 节 ──
md("""
## 三、解析

六个真实样本，两个解析器。这一节不调 API。
""")

code("""
from step2_parse import SAMPLES, naive_parse, tolerant_parse

rows = []
for label, text in SAMPLES.items():
    try:
        naive = repr(naive_parse(text))
    except Exception as e:
        naive = f"抛 {type(e).__name__}"
    rows.append({"样本": label, "naive": naive[:34], "宽松": repr(tolerant_parse(text))[:44]})
pd.DataFrame(rows)
""")

md("""
被截断那条：宽松解析器捞回了工具名和 `path`，`content` 是半句诗。解析成功不等于参数完整。
""")

code("""
print(tolerant_parse(SAMPLES["被截断"]))
print("最终还是 None:", tolerant_parse(SAMPLES["只说不做"]))
""")

# ── 第 4 节 ──
md("""
## 四、三种格式

用同一条任务跑三种格式，看第一轮输出的形状。`run_task` 是 `step3_formats.py` 里的完整循环。
""")

code("""
import importlib
import step3_formats as s3

s3 = importlib.reload(s3)
task = "把 notes.txt 的第一行原样写入 first.txt"
for fmt in s3.FORMATS:
    r = s3.run_task(fmt, task)
    print(f"{fmt:6s} 首轮可解析={r['first_parse_ok']} 轮数={r['steps']} "
          f"调用={[c['name'] for c in r['calls']]}")
    print("       结论:", r["content"][:60].replace("\\n", " "))
""")

# ── 第 5 节 ──
md("""
## 五、守格式

### 不给格式约定，模型自己发明标签
""")

code("""
import importlib
import step4_guard as s4

s4 = importlib.reload(s4)
shapes = s4.exp_a()
print("5 次里出现的标签写法种类:", len(set(shapes)))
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
## 六、循环

### 正常跑完

看每轮的 `in` 怎么涨：每轮都把完整历史重发一遍。
""")

code("""
import importlib
import step5_loop as s5

s5 = importlib.reload(s5)
r = s5.run("读 notes.txt 里的预算，把这一行写进 budget.txt，然后读回来确认写进去了",
           verbose=False)
print("状态:", r["status"], "| 轮数:", r["step"], "| 累计 in/out:", r["in"], r["out"])
print("答案:", r.get("final", "")[:80])
""")

md("""
### 步数上限与截断
""")

code("""
r = s5.run("读 notes.txt 里的预算，把这一行写进 budget.txt，然后读回来确认", max_steps=2, verbose=False)
print("max_steps=2 ->", r["status"], "| 累计 in:", r["in"])

poem = ("调用 write_file 把这首诗存进 long.txt，正文必须是这四句原样重复二十遍："
        "床前明月光，疑是地上霜。举头望明月，低头思故乡。")
rows = []
for mt in [25, 60, 120]:
    for label, extra in [("关思考", {"reasoning": "none"}), ("开思考", {})]:
        rr = s5.run(poem, max_tokens=mt, verbose=False, **extra)
        rows.append({"max_tokens": mt, "思考": label, "finish": rr["finish"],
                     "结论": rr["status"], "开头": repr(rr["content"][:34])})
pd.DataFrame(rows)
""")

# ── 第 7 节 ──
md("""
## 七、工具变多与一次多个

### 工具数量

只跑每档各 1 次，完整的三次采样在 `python step6_many_tools.py`。
""")

code("""
import importlib
import step6_many_tools as s6

s6 = importlib.reload(s6)
rows = []
for n in [2, 8, 16]:
    system = s6.build_system(n)
    content, pt, _ = s6.chat([{"role": "system", "content": system},
                             {"role": "user", "content": "把字符串 hello 写进 hello.txt"}],
                            max_tokens=400, temperature=0.2)
    rows.append({"工具数": n, "选中": s6.chosen(content),
                 "prompt_tokens": pt})
pd.DataFrame(rows)
""")

md("""
### 约定决定能不能一次输出多个块
""")

code("""
s6.exp_parallel()
""")

md("""
### 参数语义

"返回全部命中"没有对应的值，模型会自己拍一个数。
""")

code("""
s6.exp_param_semantics()
""")

md("""
---

## 接下来

主线第 2 篇：`./article.md`
第 1 篇：`../ch01-llm-api/article.md`
番外（provider 封装）：`../aux01-provider/article.md`

下一篇处理上下文：历史越来越长，什么时候裁、裁哪里、裁了以后模型还认不认得任务。
""")

nb.cells = cells
print("执行 notebook ...")
client = NotebookClient(nb, timeout=900, kernel_name="python3",
                        resources={"metadata": {"path": str(CH)}})
client.execute()

out = CH / "notebook.ipynb"
nbf.write(nb, str(out))
print("已生成:", out, "| cell 数:", len(nb.cells))
