"""校验 published 下各章 article.md 的结构。

用法: python tools/check_md.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 每章一个目录，文章统一叫 article.md
ARTICLES = ROOT / "published"

FENCE = re.compile(r"^(`{3,})\s*([^\s`]*)\s*$")   # ```lang / ````text / ```


def scan_fences(lines):
    """返回 (外层围栏行号列表, 未闭合的起始行号或 None)。

    围栏长度要配对：````text 里可以再写 ```tool，四个反引号那个才是外壳。
    """
    outer, open_at, open_len = [], None, 0
    for i, l in enumerate(lines):
        m = FENCE.match(l.strip())
        if open_at is None:
            if m:
                open_at, open_len = i, len(m.group(1))
                outer.append(i)
        elif m and len(m.group(1)) >= open_len:
            open_at, open_len = None, 0
    return outer, open_at


def check(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    issues = []

    outer, unclosed = scan_fences(lines)
    if unclosed is not None:
        issues.append(f"第 {unclosed+1} 行代码块未闭合")

    fence_lines = set(outer)
    inside = set()
    open_at, open_len = None, 0
    for i, l in enumerate(lines):
        m = FENCE.match(l.strip())
        if open_at is None:
            if m:
                open_at, open_len = i, len(m.group(1))
        else:
            inside.add(i)
            if m and len(m.group(1)) >= open_len:
                open_at, open_len = None, 0
    inside -= fence_lines                     # 围栏行本身不算正文

    for i, l in enumerate(lines):
        if i in inside or i in fence_lines:
            continue
        if l.strip().startswith("|") and i > 0:
            prev = lines[i - 1].strip()
            if prev and not prev.startswith("|"):
                issues.append(f"第 {i+1} 行表格前无空行")
        if l.strip() in ("---", "===") and i > 0:
            prev = lines[i - 1].strip()
            if prev and not prev.startswith(("|", "#", "-", ">", "```")):
                issues.append(f"第 {i+1} 行 `---` 紧贴正文，会变成 setext 标题")
        if l.count("`") % 2:
            issues.append(f"第 {i+1} 行反引号不成对")

    return issues


def main():
    files = sorted(ARTICLES.glob("*/article.md"))
    if not files:
        sys.exit(f"{ARTICLES} 下没有 */article.md")
    total = 0
    for p in files:
        issues = check(p)
        total += len(issues)
        flag = "OK" if not issues else f"{len(issues)} 个问题"
        print(f"{p.parent.name:24s} {flag}")
        for msg in issues:
            print(f"    - {msg}")
    print(f"\n合计 {total} 个问题")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
