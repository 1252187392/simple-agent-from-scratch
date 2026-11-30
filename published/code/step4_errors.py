"""
第 6 节：出错了怎么办。

核心观点：重试策略必须绑在错误类型上，不是"失败了就重试三次"。
  429 / 5xx  -> 退避重试
  400 / 401 / 404 / 410 -> 立即放弃，重试只是浪费时间和钱
  而且同一个 400 里，含义也可能完全不同（见下）

真实验例（opencode-go）：
  glm-5.2        400  Model isn't included    -> 套餐不含，配置错
  kimi-k2.7-code 400  Upstream unavailable    -> 上游临时故障，其实可重试
  mimo-v2.5-pro  410  ModelDeprecated         -> 永久下线
  （缺 session 头）400 MissingSessionID        -> 配置错
"""
import time
import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    **EXTRA_HEADERS,
}

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
# 业务码黑名单：即使状态码可重试，这些也不该重试
FATAL_CODES = {"ModelDeprecated", "MissingSessionID", "InvalidAPIKey",
               "ModelNotFound", "invalid_request_error"}


class LLMError(Exception):
    def __init__(self, status, code, msg, retryable):
        super().__init__(f"HTTP {status} [{code}] {msg}")
        self.status, self.code, self.msg = status, code, msg
        self.retryable = retryable


def classify(resp) -> LLMError:
    """把 HTTP 响应翻译成内部异常，并判断该不该重试。"""
    try:
        data = resp.json()
    except Exception:
        return LLMError(resp.status_code, "non_json", resp.text[:150],
                        resp.status_code in RETRYABLE_STATUS)

    err = data.get("error") or {}
    code = err.get("type") or err.get("code") or "unknown"
    msg = err.get("message", "")

    retryable = resp.status_code in RETRYABLE_STATUS and code not in FATAL_CODES
    # 特例：400 + "Upstream request failed" 是上游抖动，值得重试
    if resp.status_code == 400 and "upstream" in msg.lower():
        retryable = True
    return LLMError(resp.status_code, code, msg, retryable)


def chat_with_retry(messages, model=MODEL, max_retries=3, **params):
    """返回 (结果 dict | None, 实际请求次数, 异常 | None)。"""
    n = 0
    backoff = 1.0
    last = None
    for attempt in range(max_retries + 1):
        n += 1
        body = {"model": model, "messages": messages, **params}
        try:
            resp = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS,
                              json=body, timeout=httpx.Timeout(10.0, read=180.0))
        except (httpx.ConnectError, httpx.ReadTimeout) as e:
            last = LLMError(0, "network", str(e), True)
            if attempt < max_retries:
                time.sleep(backoff)
                backoff *= 2
            continue

        if resp.status_code == 200:
            d = resp.json()
            return {"content": d["choices"][0]["message"].get("content") or ""}, n, None

        last = classify(resp)
        if not last.retryable:
            return None, n, last            # 立即放弃，不浪费重试
        if attempt < max_retries:
            time.sleep(backoff)
            backoff *= 2
    return None, n, last


if __name__ == "__main__":
    msg = [{"role": "user", "content": "说“好”"}]
    cases = [
        ("正常模型",              {"model": MODEL}),
        ("套餐不含的模型",         {"model": "glm-5.2"}),
        ("已废弃的模型",           {"model": "mimo-v2.5-pro"}),
        ("上游不可用",             {"model": "kimi-k2.7-code"}),
        ("完全不存在的模型",       {"model": "no-such-model-xyz"}),
    ]

    print(f"{'场景':22s}{'请求次数':>8s}  {'是否重试':>8s}  {'错误类型':24s} 结果")
    print("-" * 92)
    for name, kw in cases:
        t = time.time()
        res, n, err = chat_with_retry(msg, max_tokens=300, **kw)
        dt = time.time() - t
        if err:
            print(f"{name:22s}{n:>8d}  {'否' if n == 1 else '是':>8s}  "
                  f"{err.code:24s} {err.msg[:40]}")
        else:
            print(f"{name:22s}{n:>8d}  {'-':>8s}  {'-':24s} 成功: {res['content']!r} ({dt:.1f}s)")

    print("\n关键：前四行里有 3 种都是 400，但只有一个值得重试。")
    print("按状态码粗暴重试，要么浪费时间，要么永远等不到结果。")

    print("\n─── 缺 session 头会怎样 ───")
    bad_headers = {k: v for k, v in HEADERS.items() if k != "x-opencode-session"}
    r = httpx.post(f"{BASE_URL}/chat/completions", headers=bad_headers,
                   json={"model": MODEL, "messages": msg, "max_tokens": 10}, timeout=60)
    e = classify(r)
    print(f"  {e}  retryable={e.retryable}  ← 这是配置错误，重试 100 次也没用")
