"""验证文章第六节的代码（dict 版 classify）确实可跑。"""
import time
import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    **EXTRA_HEADERS,
}

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
FATAL_CODES = {
    "ModelDeprecated", "MissingSessionID", "InvalidAPIKey",
    "ModelNotFound", "invalid_request_error",
}


def classify(resp):
    try:
        data = resp.json()
    except Exception:
        data = {}
    err = data.get("error") or {}
    code = err.get("type") or err.get("code") or "unknown"
    msg = err.get("message", "")
    retryable = resp.status_code in RETRYABLE_STATUS and code not in FATAL_CODES
    if resp.status_code == 400 and "upstream" in msg.lower():
        retryable = True
    return {"status": resp.status_code, "code": code, "msg": msg, "retryable": retryable}


def chat_with_retry(messages, max_retries=3, **params):
    backoff = 1.0
    n = 0
    for attempt in range(max_retries + 1):
        n += 1
        try:
            resp = httpx.post(f"{BASE_URL}/chat/completions",
                              headers=HEADERS,
                              json={"model": params.pop("model", MODEL),
                                    "messages": messages, **params},
                              timeout=httpx.Timeout(10.0, read=180.0))
        except (httpx.ConnectError, httpx.ReadTimeout):
            if attempt == max_retries:
                raise
            time.sleep(backoff); backoff *= 2
            continue
        if resp.status_code == 200:
            return resp.json(), n
        err = classify(resp)
        if not err["retryable"]:
            raise RuntimeError(f"HTTP {err['status']} [{err['code']}] {err['msg']}")
        if attempt == max_retries:
            raise RuntimeError(f"重试 {max_retries} 次仍失败: {err['msg']}")
        time.sleep(backoff); backoff *= 2


if __name__ == "__main__":
    msg = [{"role": "user", "content": "说“好”"}]
    for name, model in [("正常", MODEL), ("套餐不含", "glm-5.2"),
                        ("已废弃", "mimo-v2.5-pro"), ("上游抖动", "kimi-k2.7-code")]:
        try:
            d, n = chat_with_retry(msg, max_tokens=200, model=model)
            print(f"{name:10s} 请求 {n} 次 -> 成功: {d['choices'][0]['message']['content']!r}")
        except RuntimeError as e:
            print(f"{name:10s} 请求 {n} 次 -> {str(e)[:70]}")
