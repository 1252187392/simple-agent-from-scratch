"""
E2 步数上限：同一个正常任务，把 max_steps 砍到 2。

看三件事：
  1. status 是「达到步数上限」，不是「完成」；
  2. 没有最终回答，但已经执行的工具（副作用）可能还在磁盘上；
  3. max_steps 按「模型调用次数」算，最后一次调用没有多余的一轮收尾。

跑法：  python step2_max_steps.py
"""
from pathlib import Path

from agent import run, summary, reset

TASK = ("读 notes.txt 里「剩余」那一行，把这一行原样写进 budget.txt，"
        "然后读回 budget.txt 确认写进去了，最后告诉我写进去的内容。")


def main():
    reset("budget.txt")

    print("─── E2 max_steps=2 砍断正常任务 ───")
    print("任务:", TASK)
    r = run(TASK, max_steps=2, max_tokens=800, verbose=True)

    print("  结果:", summary(r))
    print("  最终答案:", r["final"])
    print("  已执行的工具:")
    for c in r["calls"]:
        print(f"    第 {c['step']} 轮 {c['name']}({c['arguments']})")

    p = Path("budget.txt")
    print("  磁盘上的 budget.txt:", repr(p.read_text(encoding="utf-8")) if p.exists() else "不存在")
    print("  → 触顶是异常终止；检查副作用：", "文件已留下，但任务没做完" if p.exists() else "没有留下文件")


if __name__ == "__main__":
    main()
