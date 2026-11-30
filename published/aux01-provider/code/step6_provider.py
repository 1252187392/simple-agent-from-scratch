"""
第 8-9 节：封装成 provider，实现配置化接入。

设计要点：
  1. 内部消息用 block 数组（能表达"一条消息里既有文本又有工具调用"）
  2. 每个 provider 只做两件事：to_native / from_native
  3. 业务代码只认 Provider 接口，不认厂商
  4. 厂商差异（参数名、必需 header、thinking 开关写法）收进 caps 声明

跑法：python step6_provider.py
"""
import os
import json
from dataclasses import dataclass, field
from typing import Any

import httpx

import config  # noqa: F401  只为触发 .env 加载，下面的 PROVIDERS 从环境变量取 key

# ══════════════════════════════════════════════════════════════
# 内部表示
# ══════════════════════════════════════════════════════════════

@dataclass
class Block:
    type: str                      # "text" | "thinking" | "tool_use" | "tool_result"
    text: str = ""
    signature: str = ""            # Anthropic 的 thinking block 需要
    data: dict = field(default_factory=dict)   # 工具调用等结构化内容


@dataclass
class Msg:
    role: str                      # "system" | "user" | "assistant" | "tool"
    content: list[Block]

    @staticmethod
    def user(text: str) -> "Msg":
        return Msg("user", [Block("text", text=text)])

    @staticmethod
    def assistant(text: str, thinking: str = "", signature: str = "") -> "Msg":
        blocks = []
        if thinking:
            blocks.append(Block("thinking", text=thinking, signature=signature))
        blocks.append(Block("text", text=text))
        return Msg("assistant", blocks)


@dataclass
class ChatResult:
    text: str
    reasoning: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    thinking_signature: str = ""
    raw: Any = None


# ══════════════════════════════════════════════════════════════
# Provider 基类
# ══════════════════════════════════════════════════════════════

class Provider:
    kind = "base"
    caps: dict = {}

    def __init__(self, config: dict):
        self.cfg = config
        self.api_key = os.environ.get(config["key_env"], "")

    def to_native(self, msgs: list[Msg], **params) -> dict:
        raise NotImplementedError

    def parse(self, data: dict) -> ChatResult:
        raise NotImplementedError

    def chat(self, msgs: list[Msg], **params) -> ChatResult:
        body = self.to_native(msgs, **params)
        resp = httpx.post(f"{self.cfg['base_url']}{self.cfg['path']}",
                          headers=self.headers(), json=body,
                          timeout=httpx.Timeout(10.0, read=300.0))
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        return self.parse(resp.json())

    def headers(self) -> dict:
        raise NotImplementedError

    def _apply_thinking(self, body: dict, thinking: bool | None):
        """按本 provider 的实测写法开关 thinking。"""
        if thinking is None:
            return
        style = self.caps.get("thinking_off_style")
        if thinking:
            return
        if style == "reasoning_effort_none":
            body["reasoning_effort"] = "none"
        elif style == "thinking_disabled":
            body["thinking"] = {"type": "disabled"}
        # 其他 provider 若不支持关闭，就什么都不加（如实反映能力）


# ══════════════════════════════════════════════════════════════
# 实现一：OpenAI 兼容（opencode-go / deepseek / vllm ...）
# ══════════════════════════════════════════════════════════════

class OpenAIProvider(Provider):
    kind = "openai"

    def headers(self):
        h = {"Authorization": f"Bearer {self.api_key}",
             "Content-Type": "application/json"}
        h.update(self.cfg.get("extra_headers", {}))     # ← 必需的非标准头
        return h

    def to_native(self, msgs, model=None, **params):
        out = []
        for m in msgs:
            text = "".join(b.text for b in m.content if b.type == "text")
            out.append({"role": m.role, "content": text})
        body = {"model": model or self.cfg["default_model"], "messages": out}
        body.update(params)
        self._apply_thinking(body, params.get("thinking"))
        body.pop("thinking", None)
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


# ══════════════════════════════════════════════════════════════
# 实现二：Anthropic Messages（未实跑，按文档实现）
# ══════════════════════════════════════════════════════════════

class AnthropicProvider(Provider):
    kind = "anthropic"

    def headers(self):
        return {"x-api-key": self.api_key,
                "anthropic-version": self.cfg.get("version", "2023-06-01"),
                "Content-Type": "application/json"}

    def to_native(self, msgs, model=None, **params):
        system_parts, out = [], []
        for m in msgs:
            if m.role == "system":                     # ← system 提到顶层
                system_parts.append("".join(b.text for b in m.content))
                continue
            blocks = []
            for b in m.content:
                if b.type == "text":
                    blocks.append({"type": "text", "text": b.text})
                elif b.type == "thinking":
                    blocks.append({"type": "thinking", "thinking": b.text,
                                   "signature": b.signature})   # ← 原样回传
            out.append({"role": m.role, "content": blocks})

        body = {"model": model or self.cfg["default_model"],
                "messages": out,
                "max_tokens": params.pop("max_tokens", 1024)}
        if system_parts:
            body["system"] = "\n".join(system_parts)
        if params.pop("thinking", None):
            body["thinking"] = {"type": "enabled", "budget_tokens": 2048}
            body["max_tokens"] = max(body["max_tokens"], 4096)
        return body

    def parse(self, data):
        text, think, sig, blocks = [], [], "", []
        for b in data.get("content", []):
            if b.get("type") == "text":
                text.append(b["text"])
            elif b.get("type") == "thinking":
                think.append(b.get("thinking", ""))
                blocks.append(b)
                sig = b.get("signature", "")
        u = data.get("usage", {})
        return ChatResult(
            text="".join(text), reasoning="".join(think),
            finish_reason=data.get("stop_reason") or "",
            input_tokens=u.get("input_tokens", 0),
            output_tokens=u.get("output_tokens", 0),
            thinking_signature=sig, raw=data,
        )


# ══════════════════════════════════════════════════════════════
# 配置化接入：配置文件 + 工厂 + 能力声明
# ══════════════════════════════════════════════════════════════

PROVIDERS = {
    "opencode": {
        "kind": "openai",
        "base_url": "https://opencode.ai/zen/go/v1",
        "path": "/chat/completions",
        "key_env": "OC_KEY",
        "default_model": "deepseek-v4.1-flash",
        # ↓ 实测得出：缺这个头直接 400 MissingSessionID
        "extra_headers": {"x-opencode-session": "ep01-demo"},
        # ↓ 实测得出：默认开思考；只有这两种写法能关
        "caps": {"returns_reasoning": True,
                 "thinking_default_on": True,
                 "thinking_off_style": "reasoning_effort_none"},
    },
    "deepseek": {
        "kind": "openai",
        "base_url": "https://api.deepseek.com",
        "path": "/chat/completions",
        "key_env": "DEEPSEEK_KEY",
        "default_model": "deepseek-chat",
        "caps": {"returns_reasoning": True},
    },
    "anthropic": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com",
        "path": "/v1/messages",
        "key_env": "ANTHROPIC_KEY",
        "default_model": "claude-sonnet-4-5",
        "caps": {"returns_reasoning": True,
                 "thinking_default_on": False,
                 "thinking_off_style": None,      # 不传就是关
                 "requires_signature_return": True},
    },
}

KINDS = {"openai": OpenAIProvider, "anthropic": AnthropicProvider}


def make_provider(name: str, **overrides) -> Provider:
    """按名字创建 provider。这里没有一处 if name == 'xxx' 的分支。"""
    cfg = dict(PROVIDERS[name])
    cfg.update(overrides)
    cls = KINDS[cfg["kind"]]
    p = cls(cfg)
    p.caps = cfg.get("caps", {})
    return p


# ══════════════════════════════════════════════════════════════
# 验证
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("─── 1. 用统一接口调用（真跑 opencode）───")
    oc = make_provider("opencode")
    msgs = [Msg("system", [Block("text", text="只用数字回答。")]),
            Msg.user("3 加 4 等于几？")]
    r = oc.chat(msgs, max_tokens=600)
    print(f"  text={r.text!r} finish={r.finish_reason} "
          f"in={r.input_tokens} out={r.output_tokens}")
    print(f"  （思考 {len(r.reasoning)} 字符，没混进 text）")

    print("\n─── 2. 多轮：assistant 的思考要带着走吗？看 caps ──")
    msgs.append(Msg.assistant(r.text, thinking=r.reasoning))
    msgs.append(Msg.user("再加 5 呢？"))
    r2 = oc.chat(msgs, max_tokens=600)
    print(f"  text={r2.text!r}")
    print(f"  opencode caps: requires_signature_return="
          f"{oc.caps.get('requires_signature_return', False)}  → 回传思考无害")

    print("\n─── 3. 同一段代码换 provider，只改配置 ──")
    an = make_provider("anthropic")
    for name, p in [("opencode", oc), ("anthropic", an)]:
        body = p.to_native(msgs[:2], max_tokens=2048)
        print(f"\n  [{name}] 请求体：")
        print("  " + json.dumps(body, ensure_ascii=False, indent=2).replace("\n", "\n  "))

    print("\n  ↑ 两边的形状完全不同，但调用方代码一行没变。")
    print("  差异全部收在 to_native 里，业务层看不到。")

    print("\n─── 4. 能力声明来自实测，不是猜的 ──")
    for name in PROVIDERS:
        print(f"  {name:12s} kind={PROVIDERS[name]['kind']:10s} caps={PROVIDERS[name]['caps']}")
