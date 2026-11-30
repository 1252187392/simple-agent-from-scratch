"""
第 7 节：换成 Anthropic 怎么调。

⚠️ 本机只有 opencode-go（OpenAI 兼容协议），没有 Anthropic 端点。
   本节代码按 Anthropic Messages API 官方文档编写，**未实跑**。
   第 8 节会用 fixture 验证解析逻辑，不让未跑通的代码藏着 bug。
"""
import json

# ── 请求形状：和 OpenAI 兼容端点比，三处根本不同 ──
#
#   OpenAI 兼容                      Anthropic
#   ─────────────────────────────    ─────────────────────────────────
#   POST /v1/chat/completions        POST /v1/messages
#   Authorization: Bearer <key>      x-api-key: <key>  + anthropic-version
#   system 是 messages 里的第一条      system 是顶层参数
#   content: "字符串"                 content: [{type:"text", text:"..."}]
#   finish_reason: "stop"            stop_reason: "end_turn"
#   reasoning 在 reasoning_content    thinking 是 content 里的一个 block


def build_anthropic_request(user_text: str, *, thinking: bool = False) -> dict:
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "system": "你是一个简洁的助手。",          # ← 顶层参数，不在 messages 里
        "messages": [
            {"role": "user", "content": [           # ← content 是 block 数组
                {"type": "text", "text": user_text}
            ]}
        ],
    }
    if thinking:
        body["thinking"] = {"type": "enabled", "budget_tokens": 2048}
        body["max_tokens"] = 4096                   # 必须大于 budget_tokens
        # 注意：开 thinking 时 temperature 必须为 1 或不传，同时设会 400
    return body


# ── 响应形状：正文在 content 数组里，要按 type 挑 ──
def parse_anthropic_response(data: dict) -> dict:
    text_parts, thinking_parts, thinking_blocks = [], [], []
    for block in data.get("content", []):
        if block.get("type") == "text":
            text_parts.append(block["text"])
        elif block.get("type") == "thinking":
            thinking_parts.append(block.get("thinking", ""))
            thinking_blocks.append(block)           # ★ 必须原样保留
    u = data.get("usage", {})
    return {
        "content": "".join(text_parts),
        "reasoning": "".join(thinking_parts),
        "thinking_blocks": thinking_blocks,
        "finish_reason": data.get("stop_reason"),
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
    }


# ── 一份按官方文档手写的响应样本（fixture）──
FIXTURE_RESPONSE = {
    "id": "msg_01XyZ",
    "type": "message",
    "role": "assistant",
    "content": [
        {"type": "thinking",
         "thinking": "用户问 1+1，直接回答数字即可。",
         "signature": "EqQBCgIYAhIM..."},
        {"type": "text", "text": "2"},
    ],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 24, "output_tokens": 31},
}


if __name__ == "__main__":
    print("─── 请求体长什么样 ───")
    print(json.dumps(build_anthropic_request("1+1=?", thinking=True),
                     ensure_ascii=False, indent=2))

    print("\n─── 解析 fixture 响应 ───")
    r = parse_anthropic_response(FIXTURE_RESPONSE)
    for k, v in r.items():
        print(f"  {k:16s} = {v!r}")

    print("\n─── 最关键的差异：thinking block 必须回传 ───")
    print("  下一轮请求的 messages 里，assistant 消息要原样带上 thinking block：")
    next_msg = {
        "role": "assistant",
        "content": r["thinking_blocks"] + [{"type": "text", "text": r["content"]}],
    }
    print("  " + json.dumps(next_msg, ensure_ascii=False)[:200])
    print("\n  若丢掉 signature，Anthropic 会拒绝该 block —— 这不是建议，是硬要求。")
    print("  OpenAI 兼容端点没有这个问题（它根本不返回思考内容）。")
