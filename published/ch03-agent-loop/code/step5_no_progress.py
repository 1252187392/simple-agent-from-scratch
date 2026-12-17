"""
E5 重复调用 / 工具异常：任务依赖一个读不到答案的文件，看循环怎么空转。

任务：读 secret.txt 里的「口令」写进 code.txt，但 secret.txt 不存在。
每次 read_file 都返回「工具执行出错：FileNotFoundError: ...」。

三组：
  A. 普通任务，揭示 repeat_limit=3：模型换了路径又放弃 → 循环报「完成」但没做完；
  B. 关掉重复检测（repeat_limit=0），只靠 max_steps=6 兜底；
  C. 任务要求失败后用同一路径重试：连续 3 次相同 (name, args) → 「无进展」。

跑法：  python step5_no_progress.py
"""
from pathlib import Path

from agent import run, summary, reset

TASK = "读 secret.txt 里的口令，把口令写进 code.txt，然后告诉我口令是什么。"
TASK_RETRY = ("读 secret.txt 里的口令，写进 code.txt。必须调用 read_file 读取 secret.txt；"
              "如果没读到就再调用一次 read_file 读同一个路径重试，至少重试 3 次，不要直接放弃。")


def main():
    reset("secret.txt", "code.txt")

    print("─── E5 重复调用 / 工具异常 ───")
    print("任务 A:", TASK)

    print("\n  A. repeat_limit=3, max_steps=6（普通任务）")
    r = run(TASK, max_steps=6, max_tokens=800, repeat_limit=3, verbose=True)
    print("  结果:", summary(r))
    print("  最终答案:", (r["final"] or "").replace("\n", " ")[:120])
    print("  已执行的工具:", [(c["step"], c["name"], c["arguments"]) for c in r["calls"]])
    print("  每步工具结果:", [c["result"][:60] for c in r["calls"]])

    print("\n  B. repeat_limit=0（关掉重复检测，只靠 max_steps=6）")
    reset("code.txt")
    r2 = run(TASK, max_steps=6, max_tokens=800, repeat_limit=0, verbose=True)
    print("  结果:", summary(r2))
    print("  最终答案:", (r2["final"] or "").replace("\n", " ")[:120])
    print("  已执行的工具数:", len(r2["calls"]))

    print("\n  C. 要求失败后重试同一路径（repeat_limit=3, max_steps=6）")
    reset("code.txt")
    print("  任务:", TASK_RETRY)
    r3 = run(TASK_RETRY, max_steps=6, max_tokens=800, repeat_limit=3, verbose=True)
    print("  结果:", summary(r3))
    print("  已执行的工具:", [(c["step"], c["name"], c["arguments"]) for c in r3["calls"]])

    print("\n  code.txt 是否存在:", Path("code.txt").exists())


if __name__ == "__main__":
    main()
