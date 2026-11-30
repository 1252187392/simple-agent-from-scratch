# 番外：把两套 LLM 协议封装成一个 provider

这是《从零实现 Agent》的可选篇，不影响主线。

第 1 篇只对着一个端点（opencode-go）把 API 调通了。如果你要同时接好几家服务，
比如一堆"OpenAI 兼容"的端点和 Anthropic，就需要一层转换。

这篇讲三件事：两套协议差在哪、怎么抽出一层 provider、怎么用配置切换后端。

前提是读过第 1 篇，知道 `messages` 怎么写、`usage` 怎么看、`thinking` 是什么。

## 目录

1. [换成 Anthropic 怎么调](#一换成-anthropic-怎么调)
2. [封装成 provider](#二封装成-provider)
3. [配置化接入](#三配置化接入)

---

## 一、换成 Anthropic 怎么调

> 本机只有 OpenAI 兼容端点，这一节的代码按 Anthropic Messages API 官方文档写，没实跑。响应解析在第二节用 fixture（按文档手写的响应样本）验证过，但真实调用没试过。要照着上线，先自己跑一遍。

### 请求形状

| | OpenAI 兼容 | Anthropic |
|---|---|---|
| 路径 | `POST /v1/chat/completions` | `POST /v1/messages` |
| 认证 | `Authorization: Bearer <key>` | `x-api-key: <key>` 加 `anthropic-version` |
| system | `messages` 数组里的一条 | 顶层参数 |
| content | 字符串 | block 数组 `[{"type":"text","text":"..."}]` |
| 结束原因 | `finish_reason: "stop"` | `stop_reason: "end_turn"` |
| 思考 | `reasoning_content` 字段 | content 里 `type="thinking"` 的 block |

### Anthropic 的请求

```python
body = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 1024,
    "system": "你是一个简洁的助手。",        # ← 顶层
    "messages": [
        {"role": "user", "content": [        # ← block 数组
            {"type": "text", "text": "1+1=?"}
        ]}
    ],
}
headers = {
    "x-api-key": API_KEY,
    "anthropic-version": "2023-06-01",
    "Content-Type": "application/json",
}
```

### Anthropic 的响应

```json
{
  "content": [
    {"type": "thinking", "thinking": "用户问 1+1……", "signature": "EqQBCgIYAhIM..."},
    {"type": "text", "text": "2"}
  ],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 24, "output_tokens": 31}
}
```

正文和思考都在 `content` 数组里，按 `type` 挑：

```python
def parse_anthropic(data):
    text, think, sig = [], [], ""
    for b in data.get("content", []):
        if b.get("type") == "text":
            text.append(b["text"])
        elif b.get("type") == "thinking":
            think.append(b.get("thinking", ""))
            sig = b.get("signature", "")
    return {
        "content": "".join(text),
        "reasoning": "".join(think),
        "signature": sig,
        "finish_reason": data.get("stop_reason"),
    }
```

### thinking 的两个硬约束

```python
body["thinking"] = {"type": "enabled", "budget_tokens": 2048}
body["max_tokens"] = 4096      # 必须大于 budget_tokens
# 且：开 thinking 时 temperature 必须为 1 或不传，同时设有值会 400
```

### thinking block 必须回传

OpenAI 兼容端点返回思考内容，下一轮传不传无所谓。

Anthropic 不行。开了 thinking 又要继续多轮，下一轮必须把 thinking block 连同 signature 原样带上，否则请求被拒。

```python
next_messages.append({
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": "...", "signature": "EqQBCgIYAhIM..."},  # 必须原样
        {"type": "text", "text": "2"},
    ]
})
```

### 三条互斥规则

| | OpenAI 兼容（opencode） | Anthropic | DeepSeek 官方 |
|---|---|---|---|
| 开启方式 | 默认开 | `thinking: {type, budget_tokens}` | 换模型 |
| 响应位置 | `reasoning_content` | content 里的 thinking block | `reasoning_content` |
| 回灌下一轮 | 无害 | 必须原样带 signature | 禁止回灌 |

这三条没法用一个字段统一。所以封装 provider 时，思考的处理不能放公共层，得由各自的 adapter 负责。

---

## 二、封装成 provider

上一篇都是对着一个端点写。现在要支持两套协议，得抽一层。

### 内部表示

第一个决定：`content` 用字符串还是 block 数组。block 数组就是 `[{"type": "text", "text": "..."}]` 这种结构，Anthropic 原生就用它，OpenAI 兼容端点只用纯字符串。

```python
@dataclass
class Block:
    type: str          # text | thinking | tool_use | tool_result
    text: str = ""
    signature: str = ""                     # Anthropic 的 thinking 需要
    data: dict = field(default_factory=dict)

@dataclass
class Msg:
    role: str
    content: list[Block]
```

我选 block 数组。字符串表达不了三种情况：

1. 一条消息里既有文本又有工具调用（第二篇要用）
2. Anthropic 的 thinking block 和 signature
3. 工具结果的归组

内部表示能装什么，决定了 adapter 能不能无损转换。这个选错，后面补不回来。

### Provider 接口

每个 provider 做三件事：

| 方法 | 职责 |
|---|---|
| `headers()` | 生成该厂商的认证头（可能要额外头） |
| `to_native(msgs)` | 内部表示 → 厂商请求体 |
| `parse(data)` | 厂商响应 → 统一的 `ChatResult` |

统一结果对象：

```python
@dataclass
class ChatResult:
    text: str
    reasoning: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    thinking_signature: str = ""
    raw: Any = None
```

### 基类

先把三个方法定成抽象接口，再把"发请求、判状态码"这段公共流程写进 `chat()`：

```python
class Provider:
    kind = "base"
    caps: dict = {}

    def __init__(self, config):
        self.cfg = config
        self.api_key = os.environ.get(config["key_env"], "")

    def to_native(self, msgs, **params):
        raise NotImplementedError

    def parse(self, data):
        raise NotImplementedError

    def headers(self):
        raise NotImplementedError

    def chat(self, msgs, **params):
        body = self.to_native(msgs, **params)
        resp = httpx.post(f"{self.cfg['base_url']}{self.cfg['path']}",
                          headers=self.headers(), json=body,
                          timeout=httpx.Timeout(10.0, read=300.0))
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        return self.parse(resp.json())
```

子类只管两个方向的转换，不碰 HTTP。

### OpenAI 兼容实现

```python
class OpenAIProvider(Provider):
    kind = "openai"

    def headers(self):
        h = {"Authorization": f"Bearer {self.api_key}",
             "Content-Type": "application/json"}
        h.update(self.cfg.get("extra_headers", {}))      # ← 非标准头在这
        return h

    def to_native(self, msgs, model=None, **params):
        out = []
        for m in msgs:
            text = "".join(b.text for b in m.content if b.type == "text")
            out.append({"role": m.role, "content": text})
        body = {"model": model or self.cfg["default_model"], "messages": out}
        body.update(params)
        return body

    def parse(self, data):
        ch = data["choices"][0]
        msg = ch["message"]
        u = data.get("usage", {})
        return ChatResult(
            text=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            finish_reason=ch.get("finish_reason") or "",
            input_tokens=u.get("prompt_tokens", 0),
            output_tokens=u.get("completion_tokens", 0),
            raw=data,
        )
```

### Anthropic 实现

这段比较长，重点看两处：`system` 从 messages 里被提到了顶层，`thinking` block 连同 signature 原样塞回 content 数组。

```python
class AnthropicProvider(Provider):
    kind = "anthropic"

    # ── 请求方向：内部表示 → Anthropic 格式 ──

    def headers(self):
        return {"x-api-key": self.api_key,
                "anthropic-version": self.cfg.get("version", "2023-06-01"),
                "Content-Type": "application/json"}

    def to_native(self, msgs, model=None, **params):
        system_parts, out = [], []
        for m in msgs:
            if m.role == "system":                       # ← 提到顶层
                system_parts.append("".join(b.text for b in m.content))
                continue
            blocks = []
            for b in m.content:
                if b.type == "text":
                    blocks.append({"type": "text", "text": b.text})
                elif b.type == "thinking":
                    blocks.append({"type": "thinking", "text": b.text,
                                   "signature": b.signature})   # ← 原样回传
            out.append({"role": m.role, "content": blocks})

        body = {"model": model or self.cfg["default_model"],
                "messages": out,
                "max_tokens": params.pop("max_tokens", 1024)}
        if system_parts:
            body["system"] = "\n".join(system_parts)
        return body

    # ── 响应方向：Anthropic 格式 → ChatResult ──

    def parse(self, data):
        text, think, sig = [], [], ""
        for b in data.get("content", []):
            if b.get("type") == "text":
                text.append(b["text"])
            elif b.get("type") == "thinking":
                think.append(b.get("thinking", ""))
                sig = b.get("signature", "")
        u = data.get("usage", {})
        return ChatResult(
            text="".join(text), reasoning="".join(think),
            finish_reason=data.get("stop_reason") or "",
            input_tokens=u.get("input_tokens", 0),
            output_tokens=u.get("output_tokens", 0),
            thinking_signature=sig, raw=data,
        )
```

### 验证

```python
oc = make_provider("opencode")
r = oc.chat([Msg.user("3 加 4 等于几？")], max_tokens=600)
```

两边 `to_native` 生成的请求体：

```text
[opencode]
{"model":"deepseek-v4.1-flash",
 "messages":[{"role":"user","content":"3 加 4 等于几？"}],
 "max_tokens":2048}

[anthropic]
{"model":"claude-sonnet-4-5",
 "messages":[{"role":"user","content":[{"type":"text","text":"3 加 4 等于几？"}]}],
 "system":"只用数字回答。",
 "max_tokens":2048}
```

形状完全不同，调用方代码一行没改。

---

## 三、配置化接入

### 配置表

```python
PROVIDERS = {
    "opencode": {
        "kind": "openai",
        "base_url": "https://opencode.ai/zen/go/v1",
        "path": "/chat/completions",
        "key_env": "OC_KEY",
        "default_model": "deepseek-v4.1-flash",
        "extra_headers": {"x-opencode-session": "my-session"},
        "caps": {
            "returns_reasoning": True,
            "thinking_default_on": True,
            "thinking_off_style": "reasoning_effort_none",
        },
    },
    "anthropic": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com",
        "path": "/v1/messages",
        "key_env": "ANTHROPIC_KEY",
        "default_model": "claude-sonnet-4-5",
        "caps": {
            "returns_reasoning": True,
            "thinking_default_on": False,
            "requires_signature_return": True,
        },
    },
}

KINDS = {"openai": OpenAIProvider, "anthropic": AnthropicProvider}

def make_provider(name, **overrides):
    cfg = dict(PROVIDERS[name])
    cfg.update(overrides)
    cls = KINDS[cfg["kind"]]
    p = cls(cfg)
    p.caps = cfg.get("caps", {})
    return p
```

工厂里没有一处 `if name == "opencode"`，差异全在配置和子类。

### caps 才是关键

写配置化容易只做到"读配置文件"，代码里照样一堆厂商判断，因为配置表达不了能力差异。

`caps` 就是把实测出来的行为写成数据：

| 能力 | 怎么知道的 | 用在哪 |
|---|---|---|
| `extra_headers` 需要 session 头 | 不发 → 400 MissingSessionID | `OpenAIProvider.headers()` |
| `thinking_default_on: True` | 不传参数也有 reasoning_content | 决定要不要显式关 |
| `thinking_off_style` | 试了 6 种写法只有 2 种生效 | 关思考时传哪个参数 |
| `requires_signature_return` | Anthropic 文档明确要求 | assistant 消息要不要带 thinking block |

### 换后端只改一个字符串

```python
# 业务代码只认这个
provider = make_provider("opencode")
result = provider.chat(messages, max_tokens=600)
print(result.text, result.reasoning, result.finish_reason)

# 换后端只改一个字符串
provider = make_provider("anthropic")
result = provider.chat(messages, max_tokens=600)   # 同一段代码
```

---

## 四、小结

三条结论：

| # | 结论 |
|---|---|
| 1 | 两套协议的消息模型不同，差异不止是字段名 |
| 2 | 内部表示选 block 数组，因为字符串装不下 thinking 和工具调用 |
| 3 | 配置化真正的难点是能力探测，不是读配置文件 |

回到主线：第 1 篇讲怎么调通，第 2 篇讲怎么让模型输出工具调用。
