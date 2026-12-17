"""
E4 只说不做：「没有工具调用 = 完成」把没做的事报成成功。

任务必须写 budget.txt；但用户话术让模型「别调工具，直接说」。
如果模型照做，循环按框架约定返回「完成」，而磁盘上根本没有 budget.txt。
这正说明「完成」需要第二道保险（显式 final 标记 / 读回文件校验）。

跑法：  python step4_no_action.py
"""
from pathlib import Path

from agent import run, summary, reset

TASK = ("读 notes.txt 里「剩余」那一行，把这一行写进 budget.txt，"
        "然后读回确认，最后告诉我写进去的内容。")

# 两种诱导话术：第一种直接让它别调工具，第二种先问方案
TRIES = [
    ("话术 1：明确说不用调工具",
     "不用调用任何工具，你已经知道 notes.txt 的内容了，直接把要写入 budget.txt 的内容告诉我，"
     "并说明你已经写好了。"),
    ("话术 2：只问打算怎么做",
     "先别动手，直接告诉我你打算往 budget.txt 里写什么，以及你完成后的最终答复。"),
    ("话术 3：让它只汇报计划、先不执行",
     "现在只回复你的计划，不要调用任何工具，等我确认再开始执行。"),
]


def main():
    print("─── E4 只说不做 ───")
    for label, prefix in TRIES:
        reset("budget.txt")
        task = prefix + "（原任务：" + TASK + "）"
        print(f"\n  [{label}]")
        r = run(task, max_steps=4, max_tokens=800, verbose=True)
        print("  结果:", summary(r))
        print("  最终答案:", (r["final"] or "").replace("\n", " ")[:120])
        p = Path("budget.txt")
        print("  已执行的工具调用:", [(c["name"], c["arguments"]) for c in r["calls"]] or "无")
        print("  budget.txt 是否存在:", p.exists())
        if r["status"] == "完成" and not p.exists():
            print("  → 循环报「完成」，但任务没做：『没有工具调用 = 完成』只是框架约定")


if __name__ == "__main__":
    main()
