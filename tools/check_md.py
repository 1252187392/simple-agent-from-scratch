"""校验 published/articles 下的 markdown 结构。

用法: python tools/check_md.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 每章一个目录，文章统一叫 article.md
ARTICLES = ROOT / "published"


def check(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    issues = []

    fences = [i for i, l in enumerate(lines) if l.strip().startswith("```")]
    if len(fences) % 2:
        issues.append(f"代码块未闭合（``` 出现 {len(fences)} 次）")

    for i, l in enumerate(lines):
        if l.strip().startswith("|") and i > 0:
            prev = lines[i - 1].strip()
            if prev and not prev.startswith("|"):
                issues.append(f"第 {i+1} 行表格前无空行")

    in_code = False
    for i, l in enumerate(lines):
        if l.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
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
