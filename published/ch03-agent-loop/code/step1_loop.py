"""
E1 正常多步任务：最小 agent loop 跑通一次完整闭环。

任务：读 notes.txt 里的预算行 → 写进 budget.txt → 读回确认 → 给最终回答。
看三件事：
  1. status 是不是「完成」，一共几步；
  2. 每轮 prompt_tokens 是不是在涨（整段历史每轮重发）；
  3. 最后 budget.txt 里是不是真的有内容。

循环本体在 agent.py（四要件 + 终止判定），这个文件只演示正常路径。
跑法：  python step1_loop.py
"""
from agent import run, summary, show, reset

TASK = ("读 notes.txt 里「剩余」那一行，把这一行原样写进 budget.txt，"
        "然后读回 budget.txt 确认写进去了，最后告诉我写进去的内容。")


def main():
    reset("budget.txt")

    print("─── E1 正常多步任务 ───")
    print("任务:", TASK)
    r = run(TASK, max_steps=6, max_tokens=800, verbose=True)
    print("  结果:", summary(r))

    # 每轮输入 token：循环的账写在 messages 里
    print("  每轮 prompt_tokens:", [s["in"] for s in r["steps_log"]])
    print("  每轮新增 messages 条数: 每轮 +2（assistant + 回灌的 user）")

    print("\n─── 最终 messages（模型眼里的全部世界）───")
    show(r["messages"])

    print("\n─── 最终答案 ───")
    print(" ", (r["final"] or "").replace("\n", " "))

    print("\n─── 磁盘上的 budget.txt ───")
    try:
        print(" ", repr(open("budget.txt", encoding="utf-8").read()))
    except FileNotFoundError:
        print("  文件不存在")


if __name__ == "__main__":
    main()
