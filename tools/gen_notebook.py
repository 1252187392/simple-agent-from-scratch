"""生成并执行 ep01 notebook（带真实输出）。"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path.home() / "agent-from-scratch"
NB_DIR = ROOT / "published" / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                             "name": "python3"}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ─────────────────────────────────────────────────────────
md("""
# 从零实现 Agent（一）：怎么调用 LLM 的 API

这是可执行的配套 notebook。逻辑都在 `../code/` 的 `.py` 文件里，这里只负责**调用和展示真实输出**，
所以你可以改任何一个参数重跑，看到的数据就是刚生成的。

配套文章：`../articles/第1篇-怎么调用LLM的API.md`

> 覆盖正文第 1~6 节。Anthropic 协议和 provider 封装拆到了番外篇。
""")

code("""
import sys, json, time
from pathlib import Path
import httpx
import pandas as pd

# 把配套代码加进路径：逻辑不在这个 notebook 里重复实现
EP = Path.cwd().parent / "code"
sys.path.insert(0, str(EP))

import config
print("endpoint :", config.BASE_URL)
print("model    :", config.MODEL)
print("key      :", "已加载" if config.API_KEY else "缺失")
""")

# ── 第 1 节 ──
md("""
## 一、发第一个请求

`chat()` 就是一次 POST。注意返回的 dict 已经把字段整理好了。
""")

code("""
from step1_basic import chat

r = chat([{"role": "user", "content": "用一句话解释什么是 HTTP"}], max_tokens=200)
print("正文 :", r["content"])
print("结束 :", r["finish_reason"])
print("用量 : in=%d out=%d reasoning=%d" % (
    r["input_tokens"], r["output_tokens"], r["reasoning_tokens"]))
""")

md("""
### 模型不记得上一轮

下面两段发给模型的内容不同，回答也不同。模型本身是无状态的，
"多轮对话"是你每次把历史重新拼进去。
""")

code("""
# A：带完整历史
history = [
    {"role": "system", "content": "你是一个只用数字回答的机器人。"},
    {"role": "user", "content": "3 加 4 等于几？"},
    {"role": "assistant", "content": "7"},
    {"role": "user", "content": "再加 5 呢？"},
]
a = chat(history, max_tokens=600)

# B：只发最后一句
b = chat([{"role": "user", "content": "再加 5 呢？"}], max_tokens=600)

print("带历史   :", repr(a["content"]), " input_tokens =", a["input_tokens"])
print("只有一句 :", repr(b["content"]), " input_tokens =", b["input_tokens"])
""")

# ── 第 2 节 ──
md("""
## 二、读响应

原始响应长这样（注意 `reasoning_content` 不是 OpenAI 标准字段）。
""")

code("""
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {"Authorization": f"Bearer {API_KEY}",
           "Content-Type": "application/json", **EXTRA_HEADERS}

resp = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS, json={
    "model": MODEL,
    "messages": [{"role": "user", "content": "说“好”"}],
    "max_tokens": 100,
}, timeout=120)

print(json.dumps(resp.json(), ensure_ascii=False, indent=2)[:1200])
""")

md("""
### usage 分三项看

`completion_tokens` **包含** `reasoning_tokens`，不是相加。
""")

code("""
d = resp.json()
u = d["usage"]
pd.DataFrame([{
    "prompt_tokens": u["prompt_tokens"],
    "completion_tokens": u["completion_tokens"],
    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
    "list_cost": (u.get("opencode") or {}).get("list_cost"),
}])
""")

md("""
### finish_reason：`length` 意味着输出是残缺的

用同一个问题，只改输出上限：
""")

code("""
Q = "甲仓是乙仓3倍，从甲运40吨到乙后相等，求各多少？只输出 a,b"
for mt in [20, 60, 300]:
    r = chat([{"role": "user", "content": Q}], max_tokens=mt)
    print(f"max_tokens={mt:4d}  finish={r['finish_reason']:8s}  content={r['content']!r}")
""")

# ── 第 3 节 ──
md("""
## 三、流式

`chat_stream()` 逐块产出增量。跑这个 cell 你会看到它**先流思考，后流正文**。
""")

code("""
from step2_stream import chat_stream

buf = {"reasoning": "", "content": ""}
t0 = time.time()
first = None
for kind, payload in chat_stream(
        [{"role": "user", "content": "从 1 数到 8，只输出数字，用逗号隔开"}],
        max_tokens=400):
    if kind == "usage":
        continue
    if first is None:
        first = time.time() - t0
    buf[kind] += payload

print("\\n正文      :", repr(buf["content"]))
print(f"首字延迟  : {first:.2f}s")
print(f"总耗时    : {time.time() - t0:.2f}s")
print("思考字符  :", len(buf["reasoning"]), "（先流完，不展示给用户）")
""")

# ── 第 5 节 thinking ──
md("""
## 五、thinking

### 默认是开着的

`deepseek-v4.1-flash` 不传任何参数也会思考。
""")

code("""
from step3_thinking import call, TASK

r = call(max_tokens=800)
print("默认状态 reasoning_tokens =", r["reasoning_tokens"],
      "→", "开着" if r["reasoning_tokens"] else "关着")
""")

md("""
### 六种关法，只有两种生效

**改任何一格重跑，你会得到和文章一样的结论。**
""")

code("""
cases = [
    ("（默认，不传）", {}),
    ("reasoning_effort=none", {"reasoning_effort": "none"}),
    ("thinking={type:disabled}", {"thinking": {"type": "disabled"}}),
    ("reasoning_effort=minimal", {"reasoning_effort": "minimal"}),
    ("enable_thinking=false", {"enable_thinking": False}),
    ("reasoning={enabled:false}", {"reasoning": {"enabled": False}}),
]

rows = []
for name, extra in cases:
    r = call(max_tokens=800, **extra)
    ok = r["reasoning_tokens"] == 0
    rows.append({"写法": name,
                 "reasoning_tokens": r["reasoning_tokens"],
                 "真的关掉了吗": "✅ 关闭" if ok else "❌ 仍在思考"})
pd.DataFrame(rows)
""")

md("""
### 强度控制靠不住

同一道题跑 3 次，看 `reasoning_tokens` 的分布——注意 `high` 不一定比 `low` 多。
""")

code("""
rows = []
for name, extra in [
    ("默认", {}),
    ("low", {"reasoning_effort": "low"}),
    ("high", {"reasoning_effort": "high"}),
    ("none", {"reasoning_effort": "none"}),
]:
    vals = [call(max_tokens=1200, **extra)["reasoning_tokens"] for _ in range(3)]
    rows.append({"设置": name, "三次采样": str(vals),
                 "中位数": sorted(vals)[1], "答案": call(max_tokens=1200, **extra)["content"][:6]})
pd.DataFrame(rows)
""")

md("""
### 关掉思考：省钱，但推理搬进了正文

对比开和关时模型实际输出的内容。
""")

code("""
on = call(max_tokens=1200)
off = call(max_tokens=1200, reasoning_effort="none")
print("开思考 → 正文:", repr(on["content"]), f"（{len(on['content'])} 字符）")
print("关思考 → 正文:", repr(off["content"]), f"（{len(off['content'])} 字符）")
print()
print("总输出 token:", on["out_tokens"], "→", off["out_tokens"])
""")

# ── 第 6 节 ──
md("""
## 六、出错与重试

同一套重试逻辑，面对五种情况：
""")

code("""
from step4_errors import chat_with_retry

msg = [{"role": "user", "content": "说“好”"}]
rows = []
for name, model in [
    ("正常模型", MODEL),
    ("套餐不含 glm-5.2", "glm-5.2"),
    ("已废弃 mimo", "mimo-v2.5-pro"),
    ("上游抖动 kimi", "kimi-k2.7-code"),
    ("不存在模型", "no-such-model-xyz"),
]:
    try:
        res, n, err = chat_with_retry(msg, model=model, max_tokens=300)
        if err:
            rows.append({"场景": name, "请求次数": n, "结果": str(err)[:52]})
        else:
            rows.append({"场景": name, "请求次数": n,
                         "结果": "成功: " + res["content"][:12]})
    except Exception as e:
        rows.append({"场景": name, "请求次数": "?", "结果": str(e)[:52]})
pd.DataFrame(rows)
""")

md("""
**只有"上游抖动"会被重试。** 其余四种一次就放弃——它们的 4xx 是配置错或永久下线，重试只是烧钱。
""")

md("""
---

## 接下来

Anthropic 协议、provider 封装、配置化接入这三块看结构更清楚，已经拆成独立的番外篇：

`../articles/番外-支持多个后端.md`

主线第 1 篇：`../articles/第1篇-怎么调用LLM的API.md`

下一篇让模型输出工具调用，不依赖 API 原生的 function calling，自己在 prompt 和解析器这一层做。
""")

nb.cells = cells

print("执行 notebook ...")
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(NB_DIR)}})
client.execute()

out = NB_DIR / "ep01-调用API.ipynb"
nbf.write(nb, str(out))
print("已生成:", out)
print("cell 数:", len(nb.cells))
