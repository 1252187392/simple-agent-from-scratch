"""把文章渲染成 HTML 预览，输出到 drafts/preview/。

用法: python tools/render_preview.py
"""
from pathlib import Path
import markdown

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "published"
OUT = ROOT / "drafts" / "preview"

CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
  line-height:1.75; color:#24292f; background:#fff; max-width:780px;
  margin:0 auto; padding:40px 24px 80px; font-size:16px; }
h1 { font-size:1.85em; border-bottom:1px solid #d0d7de; padding-bottom:.3em; margin-top:0; }
h2 { font-size:1.4em; border-bottom:1px solid #d8dee4; padding-bottom:.25em; margin-top:2em; }
h3 { font-size:1.12em; margin-top:1.6em; }
p { margin:.9em 0; }
a { color:#0969da; text-decoration:none; } a:hover { text-decoration:underline; }
code { background:#f6f8fa; padding:.15em .35em; border-radius:5px;
  font-family:"Cascadia Code",Consolas,monospace; font-size:.88em; }
pre { background:#f6f8fa; padding:14px 16px; border-radius:6px; overflow-x:auto;
  line-height:1.5; margin:1em 0; }
pre code { background:none; padding:0; font-size:.85em; }
table { border-collapse:collapse; margin:1.2em 0; display:block; overflow-x:auto; }
th,td { border:1px solid #d0d7de; padding:7px 13px; font-size:.92em; }
th { background:#f6f8fa; font-weight:600; }
tr:nth-child(2n) td { background:#fbfcfd; }
blockquote { margin:1.2em 0; padding:.4em 1em; color:#57606a;
  border-left:4px solid #d0d7de; background:#f9fafb; }
blockquote p { margin:.4em 0; }
hr { border:0; border-top:1px solid #d8dee4; margin:2.4em 0; }
ul,ol { padding-left:1.8em; } li { margin:.3em 0; }
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for src in sorted(ARTICLES.glob("*/article.md")):
        body = markdown.markdown(
            src.read_text(encoding="utf-8"),
            extensions=["tables", "fenced_code", "toc", "codehilite", "sane_lists"],
            extension_configs={"codehilite": {"noclasses": True}},
        )
        chapter = src.parent.name
        html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{chapter}</title><style>{CSS}</style></head><body>{body}</body></html>"""
        dst = OUT / f"{chapter}.html"
        dst.write_text(html, encoding="utf-8")
        print(f"{dst.relative_to(ROOT)}  ({len(html)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
