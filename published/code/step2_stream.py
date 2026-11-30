"""
第 3 节：流式调用。

要点：
  - stream=True 返回 text/event-stream，一行一个 "data: {...}"
  - 每个 chunk 是增量（delta），要自己拼接
  - usage 只在最后一个 chunk 出现
"""
import json
import time
import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    **EXTRA_HEADERS,
}


def chat_stream(messages, model=MODEL, **params):
    """逐块产出 ("reasoning"|"content"|"usage", payload)。"""
    body = {"model": model, "messages": messages, "stream": True, **params}
    # 超时拆开：连接 10s，读取 180s（长回答不会被砍）
    timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)

    with httpx.stream("POST", f"{BASE_URL}/chat/completions",
                      headers=HEADERS, json=body, timeout=timeout) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.read()[:300]}")

        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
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


if __name__ == "__main__":
    print("─── 流式：每个 chunk 是增量，不是完整消息 ───")
    t0 = time.time()
    first_token_at = None
    reasoning_parts, content_parts, usage = [], [], None
    n_chunk = 0

    for kind, payload in chat_stream(
            [{"role": "user", "content": "从 1 数到 8，只输出数字，用逗号隔开"}],
            max_tokens=400):
        if kind == "usage":
            usage = payload
            continue
        n_chunk += 1
        if first_token_at is None:
            first_token_at = time.time() - t0
        if kind == "reasoning":
            reasoning_parts.append(payload)
        else:
            content_parts.append(payload)
        if n_chunk <= 12:                      # 只展示前 12 块
            print(f"  [{n_chunk:02d}] {kind:9s} {payload!r}")

    print(f"  ... 共 {n_chunk} 个增量块，自己拼起来才是完整回答")
    print(f"\n  拼接结果 : {''.join(content_parts)!r}")
    print(f"  首字延迟 : {first_token_at:.2f}s   （用户开始看到东西的时间）")
    print(f"  总耗时   : {time.time() - t0:.2f}s")
    print(f"  思考字符 : {len(''.join(reasoning_parts))}（先于正文流完，不显示给用户）")
    if usage:
        d = usage.get("completion_tokens_details") or {}
        print(f"  token    : in={usage.get('prompt_tokens')} "
              f"out={usage.get('completion_tokens')} "
              f"reasoning={d.get('reasoning_tokens')}")
