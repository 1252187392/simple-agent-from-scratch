"""
E3 截断：max_tokens 太小 + finish_reason=length，半截 JSON 怎么产生、怎么被误判。

任务让模型写一段很长的诗，max_tokens 取 25 / 60 / 120，关思考 / 开思考各一次。
每档对比两种判定顺序：
  A. 先看 finish_reason（我们 run() 的做法）：length 直接记「被截断」，不解析；
  B. 直接解析内容（第 2 篇 run() 的做法）：没解析到工具块就当最终答案。

注意：开思考时 reasoning tokens 计入 completion_tokens，也会挤占 max_tokens。

跑法：  python step3_truncation.py
"""
from agent import extract_call, run, reset

TASK = ("调用 write_file 把这首诗存进 long.txt，正文必须是这四句原样重复二十遍："
        "床前明月光，疑是地上霜。举头望明月，低头思故乡。")
LEVELS = [25, 60, 120]


def main():
    reset("long.txt")

    print("─── E3 max_tokens 截断（关思考 / 开思考 对照）───")
    rows = []
    for mt in LEVELS:
        for label, thinking in [("关思考", False), ("开思考", True)]:
            reset("long.txt")
            r = run(TASK, max_steps=1, max_tokens=mt, thinking=thinking,
                    repeat_limit=0, verbose=False)
            # 对照 B：如果直接解析这一条 content，会得到什么
            call, problem = extract_call(r["last_content"])
            naive = ("半截 JSON / 解析失败" if problem == "bad_json"
                     else "解析到工具调用" if call
                     else "当最终答案返回（误报完成）")
            rows.append((mt, label, r))
            print(f"  max_tokens={mt:3d} {label} | finish={str(r['finish_reason']):7s} "
                  f"status={r['status']:<4s} in={r['in']:4d} out={r['out']:3d} "
                  f"思考={r['reasoning']:3d} | content={len(r['last_content']):3d} 字符")
            print(f"      先看 finish_reason → {r['status']}；直接解析 → {naive}")
            print(f"      content[:90] = {r['last_content'][:90]!r}")

    print("\n─── 汇总 ───")
    print(f"  {'max_tokens':>10s} {'思考':<6s} {'finish':<8s} {'status':<6s} {'out':>4s} {'思考tok':>6s}")
    for mt, label, r in rows:
        print(f"  {mt:10d} {label:<6s} {str(r['finish_reason']):<8s} "
              f"{r['status']:<6s} {r['out']:4d} {r['reasoning']:6d}")


if __name__ == "__main__":
    main()
