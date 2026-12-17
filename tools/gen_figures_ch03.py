"""生成第 3 篇的配图：agent loop 四要件 + 终止状态。

手写 SVG 坐标，和 `tools/gen_figures_ch02.py` 一样用 Chrome 截图成 PNG。
跑法：  python tools/gen_figures_ch03.py
依赖：  Chrome（路径见 CHROME）
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "published" / "ch03-agent-loop" / "images"
TMP = ROOT / "_figtmp"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

W, H = 1240, 700
FONT = "'PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif"
MONO = "'SF Mono','Menlo','Consolas',monospace"
INK = "#1f2328"
MUTED = "#6b7280"
LINE = "#c9ced6"
ACCENT = "#0b6bcb"
GREEN = "#1a7f37"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

DEFS = ('<defs><marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker>'
        '<marker id="arwB" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{ACCENT}"/></marker></defs>')


def box(x, y, w, h, title, sub="", stroke=LINE, fill="#ffffff", tcolor=INK):
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" '
         f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>',
         f'<text x="{x + w / 2}" y="{y + (h / 2 - 6 if sub else h / 2 + 5)}" '
         f'font-size="16" font-weight="600" fill="{tcolor}" text-anchor="middle">{title}</text>']
    if sub:
        s.append(f'<text x="{x + w / 2}" y="{y + h / 2 + 16}" font-size="12" '
                 f'fill="{MUTED}" text-anchor="middle">{sub}</text>')
    return s


def line(x1, y1, x2, y2, marker="arw", color=INK, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="1.8"{d} marker-end="url(#{marker})"/>')


def text(x, y, s, size=14, color=INK, weight="400", anchor="start", mono=False):
    ff = MONO if mono else FONT
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}" font-family="{ff}">{s}</text>')


def build():
    s = [f'<rect width="{W}" height="{H}" fill="#ffffff"/>', DEFS]
    # 标题
    s.append(text(60, 52, "一个最小 agent loop，和它该有的终止状态", 25, INK, "600"))
    s.append(text(60, 80, "循环本体只有四个要件；把「停」当一等公民，是状态枚举而不是一个 bool", 14, MUTED))

    # 四要件（左半区）
    s += box(70, 130, 180, 78, "messages", "状态：只追加不改写")
    s += box(320, 130, 180, 78, "chat(messages)", "一次模型调用 = 一步")
    s += box(570, 130, 170, 78, "终止判定", "先看 finish_reason")
    s.append(line(250, 169, 314, 169))
    s.append(line(500, 169, 564, 169))

    # 有工具调用 → 执行 → 回灌
    s += box(320, 290, 180, 78, "执行工具", "ToolBox.call(name, args)")
    s.append(f'<path d="M 630 208 L 630 250 L 410 250 L 410 284" fill="none" '
             f'stroke="{INK}" stroke-width="1.8" marker-end="url(#arw)"/>')
    s.append(text(520, 242, "有工具调用", 12, MUTED, anchor="middle"))
    # 回灌：从执行工具回到 messages
    s.append(f'<path d="M 320 329 C 190 329, 160 290, 160 214" fill="none" '
             f'stroke="{ACCENT}" stroke-width="1.8" marker-end="url(#arwB)"/>')
    s.append(text(182, 300, "回灌 user 消息", 12, ACCENT))

    # 无工具调用 → 完成
    s += box(570, 290, 170, 78, "完成", "框架约定，不是语义保证", stroke=GREEN)
    s.append(line(655, 208, 655, 284))
    s.append(text(663, 240, "无工具调用", 12, MUTED))

    # 右侧：代码骨架
    rx, ry, rw, rh = 790, 120, 390, 258
    s.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" '
             f'fill="#f6f8fa" stroke="{LINE}" stroke-width="1.4"/>')
    s.append(text(rx + 20, ry + 32, "循环的判定顺序（code/agent.py）", 13, MUTED, "600"))
    code_lines = [
        "for step in range(1, max_steps + 1):",
        "    if 预算已用完:      return 预算超限",
        "    r = chat(messages, max_tokens=...)",
        "    if r.finish_reason == \"length\":",
        "        return 被截断          # 先看这个",
        "    call = extract_call(r.content)",
        "    if call 解析失败:   return 解析失败",
        "    if call is None:    return 完成",
        "    if 同一调用 × N:    return 无进展",
        "    messages.append(执行结果回灌)",
        "return 达到步数上限            # 不是成功",
    ]
    for i, ln in enumerate(code_lines):
        s.append(text(rx + 20, ry + 62 + i * 18, ln, 11.5, INK, mono=True))

    # 底部：其余终止状态
    by = 405
    s.append(text(60, by - 12, "外部上限 / 异常：不是「完成」，也不该自动重试", 14, MUTED, "600"))
    chips = [
        ("达到步数上限", "max_steps 次模型调用用完"),
        ("被截断", "finish_reason == \"length\""),
        ("解析失败", "有 tool 块但 JSON 不完整"),
        ("无进展", "同一 (name, args) 连续 N 次"),
        ("预算超限", "累计 token 达到预算（调用前检查）"),
        ("出错", "HTTP / 网络异常"),
    ]
    cw, ch = 250, 66
    for i, (name, desc) in enumerate(chips):
        col, row = i % 3, i // 3
        x = 60 + col * (cw + 14)
        y = by + row * (ch + 14)
        s.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="10" '
                 f'fill="#fff" stroke="{LINE}" stroke-width="1.4"/>')
        s.append(text(x + 16, y + 27, name, 15, INK, "600"))
        s.append(text(x + 16, y + 49, desc, 11.5, MUTED))

    # 底部：一句话
    s.append(text(60, 640, "触顶时保留现场：列出已执行的工具调用与副作用；"
                           "KPI 不是「跑完」，是「停在可解释的地方」。", 13, MUTED))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" font-family="{FONT}">' + "\n".join(s) + "</svg>")


def main():
    svg = build()
    svg_path = OUT / "fig1-loop-and-stops.svg"
    svg_path.write_text(svg, encoding="utf-8")
    tmp_html = TMP / "fig1.html"
    tmp_html.write_text(f"<!DOCTYPE html><html><body style='margin:0'>{svg}</body></html>",
                        encoding="utf-8")
    png_path = OUT / "fig1-loop-and-stops.png"
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=2",
                    f"--screenshot={png_path}",
                    f"--window-size={W},{H}", f"file://{tmp_html}"],
                   check=False, capture_output=True)
    print("fig1-loop-and-stops: png",
          png_path.stat().st_size // 1024 if png_path.exists() else "FAILED", "KB")


if __name__ == "__main__":
    main()
