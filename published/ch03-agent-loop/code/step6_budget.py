"""
E6 预算上限：把 token 预算设成 900，看循环是在调用前刹车，还是等超了才停。

同一个 E1 任务，budget_tokens=900：前两轮累计 931 token（技术在第二轮后已超预算），
第三轮调用前检查发现超了，直接记「预算超限」并保留现场。
注意：预算是「调用前检查」，所以最后一条回复的成本可能让总量超出预算。

跑法：  python step6_budget.py
"""
from pathlib import Path

from agent import run, summary, reset

TASK = ("读 notes.txt 里「剩余」那一行，把这一行原样写进 budget.txt，"
        "然后读回 budget.txt 确认写进去了，最后告诉我写进去的内容。")


def main():
    reset("budget.txt")

    print("─── E6 token 预算上限（budget_tokens=900）───")
    print("任务:", TASK)
    r = run(TASK, max_steps=6, max_tokens=800, budget_tokens=900, verbose=True)
    print("  结果:", summary(r))
    print("  已执行的工具:", [(c["step"], c["name"]) for c in r["calls"]])
    print("  累计 token:", r["tokens"], "（预算 900，超出", r["tokens"] - 900, "）")
    print("  最终答案:", r["final"])
    p = Path("budget.txt")
    print("  budget.txt 是否存在:", p.exists())


if __name__ == "__main__":
    main()
