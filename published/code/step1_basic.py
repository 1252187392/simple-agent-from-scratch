"""
第 1-2 节：怎么发一次请求，怎么读响应。

跑法：  set OC_KEY=...  (Windows)  /  export OC_KEY=...
       python step1_basic.py
"""
import json
import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    **EXTRA_HEADERS,
}


def chat(messages, model=MODEL, **params):
    """一次非流式调用。返回统一形状的 dict，而不是裸 JSON。"""
    body = {"model": model, "messages": messages, **params}
    resp = httpx.post(f"{BASE_URL}/chat/completions",
                      headers=HEADERS, json=body, timeout=120)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    choice = data["choices"][0]
    usage = data["usage"]
    msg = choice["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {})
                            .get("reasoning_tokens", 0),
    }


if __name__ == "__main__":
    # 1. 最小调用：一条 user 消息
    print("─── 最小调用 ───")
    r = chat([{"role": "user", "content": "用一句话解释什么是 HTTP"}],
             max_tokens=200, temperature=0.7)
    print("content      :", r["content"])
    print("finish_reason:", r["finish_reason"])
    print("tokens       : in=%d out=%d reasoning=%d"
          % (r["input_tokens"], r["output_tokens"], r["reasoning_tokens"]))

    # 2. 带 system：模型不记得上一轮，历史全靠自己拼
    print("\n─── system + 多轮历史 ───")
    history = [
        {"role": "system", "content": "你是一个只用数字回答的机器人。"},
        {"role": "user", "content": "3 加 4 等于几？"},
        {"role": "assistant", "content": "7"},
        {"role": "user", "content": "再加 5 呢？"},
    ]
    r2 = chat(history, max_tokens=600)
    print("content      :", r2["content"])
    print("（模型并不记得“7”，是我们把 3+4=7 这段历史重新发了一遍）")
    print("input_tokens : %d  ← 历史越长，这个数越大，钱也越多" % r2["input_tokens"])
