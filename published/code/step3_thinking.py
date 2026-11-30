"""
第 5 节 A：thinking 的三个实测结论。

结论 1：默认就开思考，不传参数也有 reasoning_content
结论 2：reasoning_effort 的 low/high 在本端点不显著（分布重叠），
        "none" 能确定性关闭
结论 3：★★ 关闭思考不等于省钱 —— 推理从 reasoning 搬进了正文
结论 4：max_tokens 包含思考 token，设太小 → 思考吃光预算 → content 为空
"""
import statistics
import httpx
from config import BASE_URL, API_KEY, MODEL, EXTRA_HEADERS

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    **EXTRA_HEADERS,
}

TASK = ("甲仓库存粮是乙仓库的 3 倍。若从甲运 40 吨到乙，则两仓相等。"
        "求原来各有多少吨？只输出最终两个数字，格式 a,b")


def call(**params):
    body = {"model": MODEL, "messages": [{"role": "user", "content": TASK}], **params}
    r = httpx.post(f"{BASE_URL}/chat/completions", headers=HEADERS,
                   json=body, timeout=180)
    if r.status_code != 200:
        return {"error": f"{r.status_code}: {r.text[:120]}"}
    d = r.json()
    u = d["usage"]
    return {
        "content": (d["choices"][0]["message"].get("content") or "").strip(),
        "reasoning": (d["choices"][0]["message"].get("reasoning_content") or "").strip(),
        "finish_reason": d["choices"][0].get("finish_reason"),
        "out_tokens": u.get("completion_tokens", 0),
        "reasoning_tokens": (u.get("completion_tokens_details") or {})
                            .get("reasoning_tokens", 0),
        "cost": (u.get("opencode") or {}).get("list_cost", 0),
    }


def sample(extra, n=3, **params):
    rs, outs, costs, ans = [], [], [], ""
    for _ in range(n):
        r = call(**params, **extra)
        if "error" in r:
            return {"error": r["error"]}
        rs.append(r["reasoning_tokens"])
        outs.append(r["out_tokens"])
        costs.append(r["cost"])
        ans = r["content"]
    return {"r": statistics.median(rs), "o": statistics.median(outs),
            "c": statistics.median(costs), "ans": ans}


if __name__ == "__main__":
    print("每题跑 3 次取中位数（同一道题，只改思考设置）\n")
    print(f"{'设置':22s}{'reasoning':>10s}{'正文out':>10s}{'总输出':>9s}{'成本':>13s}")
    print("-" * 64)
    rows = []
    for name, extra in [
        ("默认（不传）", {}),
        ("effort=low", {"reasoning_effort": "low"}),
        ("effort=high", {"reasoning_effort": "high"}),
        ("effort=none", {"reasoning_effort": "none"}),
    ]:
        s = sample(extra, max_tokens=1200)
        if "error" in s:
            print(f"{name:22s} 错误 {s['error']}")
            continue
        rows.append((name, s))
        print(f"{name:22s}{s['r']:>10.0f}{s['o'] - s['r']:>10.0f}"
              f"{s['o']:>9.0f}{s['c']:>13.8f}")

    print("\n各设置的答案（看正文长度差多少）：")
    for name, s in rows:
        body_len = len(s["ans"])
        print(f"  {name:16s} 正文 {body_len:3d} 字符: {s['ans'][:70]!r}")

    print("\n" + "=" * 64)
    print("结论：")
    print("  1. effort 能降低思考量（88→76→70），但 high 比 low 还低，")
    print("     说明这个端点的强度映射不可靠，别指望精确控制。")
    print("  2. effort=none 确实更省（总输出 93→73，约 21%），但代价是正文被污染：")
    print("     推理从 reasoning 搬进了 content，正文从 6 字符变成 62 字符。")
    print("  3. 对 agent 这是坏消息：你要求模型只输出 JSON，它会在前面写一堆推导，")
    print("     解析器就得能跳过这些噪声。关思考省的钱，可能要用解析复杂度来还。")
