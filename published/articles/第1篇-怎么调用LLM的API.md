# 从零实现 Agent（一）：怎么调用 LLM 的 API

这个系列用纯 Python 从零写一个 Agent，第一篇先把 LLM 的 API 调明白。

原因很直接：Agent 的每一次"思考"都是一次 API 调用。这件事没搞透，后面做工具调用、多轮循环、上下文管理，全都要返工。

本篇产出：

- 一个不依赖 SDK 的最小客户端，直接用 httpx
- 流式、thinking、错误重试都能跑

代码在本机跑过。环境 Windows + Python 3.14 + httpx，后端用 opencode-go（OpenAI 兼容协议），模型 `deepseek-v4.1-flash`。

## 目录

1. [发第一个请求](#一发第一个请求)
2. [读响应](#二读响应)
3. [流式](#三流式)
4. [采样参数](#四采样参数)
5. [thinking](#五thinking)
6. [出错与重试](#六出错与重试)
7. [小结](#七小结)

只想看结论的可以直接跳到第七节的九条清单。

---

## 一、发第一个请求

调一个 LLM 需要三样东西：

| 东西 | 从哪来 | 举例 |
|---|---|---|
| endpoint | 服务商给的 base_url | `https://opencode.ai/zen/go/v1` |
| api key | 控制台生成 | `oc_sk_...` |
| 模型名 | 服务商的模型列表 | `deepseek-v4.1-flash` |

调用本身没什么特别的，就是往 `{base_url}/chat/completions` POST 一个 JSON。官方 openai SDK 也是这么发的，只是帮你包了重试、超时、类型检查。这里直接发，是为了看清每一步。

### 最小可跑代码

```python
import httpx

BASE_URL = "https://opencode.ai/zen/go/v1"
API_KEY = "你的 key"

resp = httpx.post(
    f"{BASE_URL}/chat/completions",
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    },
    json={
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "用一句话解释什么是 HTTP"}],
        "max_tokens": 200,
    },
    timeout=120,
)
print(resp.status_code)
print(resp.json())
```

跑通以后响应大概长这样（精简过）：

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "HTTP 是一种应用层通信协议……",
      "reasoning_content": "用户让我用一句话解释……"
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 35,
    "completion_tokens": 63
  }
}
```

### 有些端点还要额外的 header

上面那段代码在多数服务商能跑，但有的端点有自己要求的头。

我用的 opencode-go 少一个头就 400：

```http
HTTP 400
{"type":"error","error":{"type":"MissingSessionID",
 "message":"Request is missing x-opencode-session and cannot be routed efficiently."}}
```

补上就行：

```python
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "x-opencode-session": "任意字符串",
}
```

所以"OpenAI 兼容"这个词的意思是主协议长得像，不保证不多要东西。后面如果要封装 provider，得给这个留个位置。

### messages 怎么写

`messages` 是个数组，每条消息有 `role` 和 `content`：

```python
messages = [
    {"role": "system", "content": "你是一个只用数字回答的机器人。"},
    {"role": "user", "content": "3 加 4 等于几？"},
]
```

三种 role 的分工：

| role | 作用 | 注意 |
|---|---|---|
| `system` | 设定角色、规则、输出格式 | 有些模型对它的服从度不高，规则要简短 |
| `user` | 用户的输入 | 多模态时 `content` 可以变成数组 |
| `assistant` | 模型之前的回答 | 多轮对话时要把历史回答填回来 |

### 模型不记得上一轮

这条不理解，后面会一直绕不出来。

想让它接着上一轮聊，你得每次把完整历史重新发一遍：

```python
history = [
    {"role": "system", "content": "你是一个只用数字回答的机器人。"},
    {"role": "user", "content": "3 加 4 等于几？"},
    {"role": "assistant", "content": "7"},      # ← 上一轮的回答，你自己存的
    {"role": "user", "content": "再加 5 呢？"},
]
```

同样问"再加 5"，一次带历史，一次只发最后一句：

```python
a = chat(history, max_tokens=600)                       # 带完整历史
b = chat([{"role": "user", "content": "再加 5 呢？"}],   # 只发最后一句
         max_tokens=600)
print(repr(a["content"]), a["input_tokens"])
print(repr(b["content"]), b["input_tokens"])
```
```
'12' 58
'你是指"在刚才的结果上再加 5"吗？我这边没有上一条具体数值/上下文，请把要加 5 的数或题目再发一下。' 36
```

带历史它答 12。不带历史，它连"再加 5"加在什么都不确定。这里省下的 22 个 input_token，换来一句完全没用的追问。

> 所谓"多轮对话"，是客户端在替模型记。模型本身没有记忆。

历史越长，input_tokens 越大，速度越慢，钱越多。后面所有上下文管理的问题都是从这儿长出来的。

---

## 二、读响应

响应里有四个字段值得看：

| 字段 | 位置 | 用途 |
|---|---|---|
| 正文 | `choices[0].message.content` | 你要的结果 |
| 思考 | `choices[0].message.reasoning_content` | 模型的推理过程，非标准字段 |
| 结束原因 | `choices[0].finish_reason` | 为什么停 |
| 用量 | `usage` | 计费和监控 |

### reasoning_content 是扩展字段

DeepSeek 系模型加的，OpenAI 官方响应里没有。读的时候要容错：

```python
content = msg.get("content") or ""
reasoning = msg.get("reasoning_content") or ""
```

### usage 分三项看

```json
"usage": {
  "prompt_tokens": 35,
  "completion_tokens": 63,
  "completion_tokens_details": {"reasoning_tokens": 43}
}
```

- `prompt_tokens` 是你发过去的
- `completion_tokens` 是模型生成的，输出通常比输入贵
- `reasoning_tokens` 是其中用于思考的部分

`completion_tokens` 已经包含 `reasoning_tokens`，不是相加的关系。这一点到第五节会变成麻烦。

有的端点还会塞私有字段，opencode-go 就是这样：

```json
"usage": {
  "cost": 0,
  "opencode": {"billing_source": "go", "list_cost": 0.00000705, "allowance": 0.00000423}
}
```

这是真实的单次调用成本，做监控能用上。

### finish_reason 要处理

| 值 | 含义 | 该怎么处理 |
|---|---|---|
| `stop` | 正常结束 | 用 content |
| `length` | 撞上 max_tokens，输出是残缺的 | 不能当成功，见第五节 |
| `tool_calls` | 有工具要执行 | 第二篇的内容 |

最小实现通常只判断 `content` 有没有值，不看 `finish_reason`。碰上 `length` 就把半截答案当完整的交出去了。

---

## 三、流式

非流式要等模型全部生成完才返回。流式是生成一点返回一点。

### 加一个参数就行

```python
body = {
    "model": "deepseek-v4.1-flash",
    "messages": messages,
    "max_tokens": 400,
    "stream": True,          # ← 就这一行
}
```

响应从 JSON 变成 `text/event-stream`（SSE，服务器保持连接，有内容就推一行），一行一帧：

```text
data: {"choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"choices":[{"delta":{"reasoning_content":"我们需要"},"finish_reason":null}]}

data: {"choices":[{"delta":{"reasoning_content":"回答中文。"},"finish_reason":null}]}

...

data: {"choices":[{"delta":{"content":"1,2,3"},"finish_reason":null}]}

data: [DONE]
```

三件事要记住：

1. 每帧是增量（delta），不是完整消息，要自己拼
2. 思考（`reasoning_content`）先流完，正文（`content`）后到
3. `usage` 只在最后一帧出现，中途拿不到

### 解析代码

```python
import json
import httpx

def chat_stream(messages, **params):
    body = {"model": "deepseek-v4.1-flash", "messages": messages,
            "stream": True, **params}
    # 超时拆开：连接 10s，读取 180s
    timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)

    with httpx.stream("POST", f"{BASE_URL}/chat/completions",
                      headers=HEADERS, json=body, timeout=timeout) as resp:
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                return
            chunk = json.loads(payload)
            if chunk.get("usage"):
                yield "usage", chunk["usage"]
            delta = chunk["choices"][0].get("delta") or {}
            if delta.get("reasoning_content"):
                yield "reasoning", delta["reasoning_content"]
            if delta.get("content"):
                yield "content", delta["content"]
```

### 超时要拆开设

```python
httpx.Timeout(connect=10.0, read=180.0, ...)
```

`connect` 是建连超时，`read` 是两次数据之间最长等多久。用一个总超时（比如 60 秒）会把长回答砍断。

### 实测

一次"从 1 数到 8"的调用，边收边统计：

```python
t0 = time.time()
first = None
buf = {"reasoning": "", "content": ""}
for kind, payload in chat_stream(messages, max_tokens=400):
    if kind == "usage":
        continue
    if first is None:
        first = time.time() - t0        # 第一个增量到达的时刻
    buf[kind] += payload

print(buf["content"])
print(f"思考 {len(buf['reasoning'])} 字符，正文 {len(buf['content'])} 字符")
print(f"首字 {first:.2f}s，总耗时 {time.time() - t0:.2f}s")
```
```
1,2,3,4,5,6,7,8
思考 204 字符，正文 15 字符
首字 1.99s，总耗时 2.65s
```

204 个字符的思考，最后只吐出 15 个字符的答案，而且这 204 个字符用户一个字都看不到。流式改善的是首字延迟，总耗时不变。

对 Agent 还有个用处：流式过程中就能看到 `tool_calls` 的参数，不用等整轮结束。第二篇会用到。

---

## 四、采样参数

要调的其实就三个：

| 参数 | 作用 | 建议取值 |
|---|---|---|
| `temperature` | 输出的随机性 | 事实问答、写代码 0~0.3；创意写作 0.7~1.0 |
| `top_p` | 采样池大小 | 一般不动，别和 temperature 同时调 |
| `max_tokens` | 这一轮输出上限 | 见第五节，thinking 模型要给足 |

关于 `max_tokens` 有个常见误解：它不是上下文长度。

上下文窗口是输入加输出，共享一份预算。`max_tokens` 只限制这一轮生成多少。

比如模型窗口 128k，你发了 100k 输入，这轮最多只能输出 28k。这时候 `max_tokens` 设 32000 会被截断。

---

## 五、thinking

下面五个小节全部是实测。各家对 thinking 的实现不统一，文档写了不保证生效。

### 先确认它开没开

`deepseek-v4.1-flash` 不传任何参数，响应里就有 `reasoning_content`。

所以第一步不是研究怎么开，是看看它现在什么状态：

```python
r = chat(messages)
print(bool(r["reasoning_tokens"]))    # True 就是开着
```

### 怎么关：试了六种，两种有用

同一个模型上试了六种写法，每次都把 `reasoning_tokens` 打出来：

```python
for name, extra in [
    ("默认", {}),
    ("effort=none", {"reasoning_effort": "none"}),
    ("thinking=disabled", {"thinking": {"type": "disabled"}}),
    ("effort=minimal", {"reasoning_effort": "minimal"}),
    ("enable_thinking=false", {"enable_thinking": False}),
    ("reasoning.enabled=false", {"reasoning": {"enabled": False}}),
]:
    r = call(max_tokens=800, **extra)
    print(f"{name:24s} {r['reasoning_tokens']}")
```
```
默认                      108
effort=none                 0
thinking=disabled           0
effort=minimal             61
enable_thinking=false      80
reasoning.enabled=false    65
```

两个 0 夹在四个非零中间。后四种不报错也不警告，直接忽略，你以为关了，实际每次都在花钱思考。这类行为只能靠实测发现。

### 强度控制不准

同一道题（甲仓是乙仓 3 倍，从甲运 40 吨到乙后相等），每个配置跑三次：

```python
for name, extra in [("默认", {}), ("low", {"reasoning_effort": "low"}),
                    ("high", {"reasoning_effort": "high"}),
                    ("none", {"reasoning_effort": "none"})]:
    vals = [call(max_tokens=1200, **extra)["reasoning_tokens"] for _ in range(3)]
    print(f"{name:6s} {vals}")
```
```
默认    [148, 139, 72]
low    [99, 70, 123]
high   [91, 67, 76]
none   [0, 0, 0]
```

`high`（中位数 76）比 `low`（99）还少，而且同一个配置三次能差一倍。这个端点的强度映射是乱的，要严格控制成本只能全关，或者换模型。

我一开始用"1+1 等于几"测，五个参数全是 20 token 左右，看起来完全一样。后来换成需要多步推理的题才看出差别。简单题的思考本来就短，参数根本没机会起作用。

### 关掉思考，推理搬了个家

同一道题跑两轮，每轮分别开关一次思考：

```python
for i in range(2):
    on = call(max_tokens=1200)
    off = call(max_tokens=1200, reasoning_effort="none")
    print(f"第{i+1}次  开思考 总{on['out_tokens']:3d} token  "
          f"关思考 总{off['out_tokens']:3d} token（正文 {len(off['content'])} 字符）")
```
```
第1次  开思考 总 78 token  关思考 总 39 token（正文 60 字符）
第2次  开思考 总 60 token  关思考 总 66 token（正文 103 字符）
```

第一轮省了一半，第二轮反而多了 6 个。看关思考之后的正文就明白为什么：它先把题意写成 LaTeX 公式，再一步步解方程，最后才给出 `120,40`，整段 60 到 103 个字符。

推理没消失，只是从 `reasoning_content` 挪进了 `content`。省不省钱取决于它挪了多少进正文，但正文被污染是每次都会发生的。

对 Agent 是坏消息。第二篇要让模型输出工具调用的 JSON，关掉思考后它会在 JSON 前面写一堆推导，解析器得能跳过这些噪声。省下来的钱，会在解析上还回去。

### max_tokens 包含思考 token

```python
for mt in [20, 60, 300]:
    r = call(max_tokens=mt)
    print(f"mt={mt:<4d} reasoning={r['reasoning_tokens']:<4d} "
          f"content={r['content']!r} finish={r['finish_reason']}")
```
```
mt=20   reasoning=20   content='' finish=length
mt=60   reasoning=60   content='' finish=length
mt=300  reasoning=65   content='120,40' finish=stop
```

设 20 的时候，思考把 20 个 token 全吃光，正文一个字没有，`finish_reason` 是 `length`，但不会报任何错。

> 模型没答错，是它的预算在思考阶段就用完了。

所以 thinking 模型下 `max_tokens` 要给足。我的经验是正常输出量的 3 到 5 倍。按非 thinking 模型的习惯设 200、300，会经常拿到空回答，排查起来很费时间。

---

## 六、出错与重试

### 五种情况，四种是 4xx

| 场景 | HTTP | 错误类型 | 该重试？ |
|---|---|---|---|
| 正常模型 | 200 | — | — |
| 套餐不含的模型 | 400 | `Model isn't included` | ❌ 配置错 |
| 已废弃的模型 | 410 | `ModelDeprecated` | ❌ 永久下线 |
| 上游抖动 | 400 | `Upstream request failed` | ✅ 可重试 |
| 完全不存在模型 | 400 | `Model isn't included` | ❌ 配置错 |
| 缺必需 header | 400 | `MissingSessionID` | ❌ 配置错 |

第一条的完整报错是 `Model glm-5.2 isn't included in OpenCode Go. See the models it includes at ...`。意思是这个模型不在你买的套餐里。换模型或者升级套餐，重试没用。

三个不同的 400，含义完全不一样。

> 重试策略要绑在错误类型上，不是绑在 HTTP 状态码上。

按状态码粗暴重试会同时出两个问题：该放弃的白白烧钱，该重试的可能永远等不到。

### 分类规则

```python
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

# 业务错误码黑名单：即使状态码看着能重试，这些也不该重试
FATAL_CODES = {
    "ModelDeprecated", "MissingSessionID", "InvalidAPIKey",
    "ModelNotFound", "invalid_request_error",
}

def classify(resp):
    data = resp.json()
    err = data.get("error") or {}
    code = err.get("type") or err.get("code") or "unknown"
    msg = err.get("message", "")

    retryable = resp.status_code in RETRYABLE_STATUS and code not in FATAL_CODES

    # 特例：400 + 上游抖动，值得重试
    if resp.status_code == 400 and "upstream" in msg.lower():
        retryable = True

    return {"status": resp.status_code, "code": code, "msg": msg,
            "retryable": retryable}
```

### 重试函数

```python
import time

def chat_with_retry(messages, max_retries=3, **params):
    backoff = 1.0
    for attempt in range(max_retries + 1):
        try:
            resp = httpx.post(f"{BASE_URL}/chat/completions",
                              headers=HEADERS,
                              json={"messages": messages, **params},
                              timeout=httpx.Timeout(10.0, read=180.0))
        except (httpx.ConnectError, httpx.ReadTimeout):
            if attempt == max_retries:
                raise
            time.sleep(backoff)
            backoff *= 2
            continue

        if resp.status_code == 200:
            return resp.json()

        err = classify(resp)
        if not err["retryable"]:
            raise RuntimeError(f"HTTP {err['status']} [{err['code']}] {err['msg']}")

        if attempt == max_retries:
            raise RuntimeError(f"重试 {max_retries} 次仍失败: {err['msg']}")
        time.sleep(backoff)
        backoff *= 2
```

### 验证：不可重试的只发一次

```python
for name, model in [("正常", MODEL), ("套餐不含", "glm-5.2"),
                    ("已废弃", "mimo-v2.5-pro"), ("上游抖动", "kimi-k2.7-code"),
                    ("不存在", "no-such-model-xyz")]:
    res, n, err = chat_with_retry(msg, model=model, max_tokens=300)
    print(f"{name:8s} 请求{n}次  {err.code if err else '成功'}")
```
```
正常       请求1次  成功
套餐不含     请求1次  server_error
已废弃      请求1次  ModelDeprecated
上游抖动     请求4次  server_error
不存在      请求1次  server_error
```

只有"上游不可用"重试了三次，其余一次就放弃。

另一次运行更有意思：调 `kimi` 时 `Upstream request failed` 第二次就成功了。同一类错误时好时坏，这就是上游抖动。如果一律"遇 400 就放弃"，本来重试一次就能过的请求会白白失败。

结论：能判断重试有意义的才重试，其余立刻把原始错误抛出去。别把所有异常套一层 `try: ... except: retry()`。

---

## 七、小结

本篇做完的事：

- 用裸 httpx 打通了 LLM 调用，没有用任何 SDK
- 流式、thinking、错误重试都跑过真实数据

九条结论，每条都能复现：

| # | 结论 |
|---|---|
| 1 | "OpenAI 兼容"的端点可能还要求额外的 header |
| 2 | 多轮对话是客户端重放历史，模型本身无状态 |
| 3 | 思考在 `reasoning_content`，先于正文流到 |
| 4 | 六种关思考写法只有两种真正生效，其余静默忽略 |
| 5 | 强度控制不可靠，`high` 可能比 `low` 思考更少 |
| 6 | 关思考省钱，但推理会搬进正文污染输出 |
| 7 | `max_tokens` 包含思考 token，设小了正文为空 |
| 8 | 同一个 400 有四种含义，重试策略必须绑错误类型 |
| 9 | 配置里列出的模型不代表能用，6 个里只有 2 个跑通 |

### 可选阅读：支持多个后端

本篇只对着一个端点写。如果你需要同时接 OpenAI 兼容和 Anthropic 两套协议，
见番外篇《把两套 LLM 协议封装成一个 provider》。那篇不影响主线，可以先跳过。

### 下一篇

现在能调模型、能让它输出文本了。下一篇让它输出工具调用，而且不用 API 原生的
function calling，自己在 prompt 和解析器这一层做。
