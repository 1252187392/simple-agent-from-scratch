"""生成第 2 篇的两张时序图（SVG），再调 Chrome 转成 PNG。

为什么手写 SVG 而不用图像生成模型：中文标签和技术片段容易被画错，手写的坐标可控，
改一行字重跑就一致。图注里的数字（两次调用、三个来回）和正文必须对得上。

跑法：  python tools/gen_figures_ch02.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "published" / "ch02-local-toolcall" / "images"
OUT.mkdir(parents=True, exist_ok=True)

W = 1240
LM = 80
MODEL_X = 350
CLIENT_X = 880
SELF_X = CLIENT_X + 26
SELF_W = 300
FONT = "'PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif"
MONO = "'SF Mono','Menlo','Consolas',monospace"

INK = "#1f2328"
MUTED = "#6b7280"
LINE = "#c9ced6"
ACCENT = "#0b6bcb"

DEFS = ('<defs><marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>')


def seq(steps, title, subtitle, height):
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
         f'viewBox="0 0 {W} {height}" font-family="{FONT}">',
         f'<rect width="{W}" height="{height}" fill="#ffffff"/>', DEFS,
         f'<text x="{LM}" y="50" font-size="26" font-weight="600" fill="{INK}">{title}</text>',
         f'<text x="{LM}" y="80" font-size="15" fill="{MUTED}">{subtitle}</text>']

    for x, label, sub in ((MODEL_X, "模型", "只读文本、只写文本"),
                          (CLIENT_X, "你的进程", "解析 / 执行 / 回灌")):
        s.append(f'<rect x="{x-88}" y="100" width="176" height="54" rx="10" fill="#fff" '
                 f'stroke="{LINE}" stroke-width="1.5"/>')
        s.append(f'<text x="{x}" y="123" font-size="16.5" font-weight="600" fill="{INK}" '
                 f'text-anchor="middle">{label}</text>')
        s.append(f'<text x="{x}" y="142" font-size="12" fill="{MUTED}" '
                 f'text-anchor="middle">{sub}</text>')
        s.append(f'<line x1="{x}" y1="154" x2="{x}" y2="{height-46}" stroke="{LINE}" '
                 f'stroke-width="1.5" stroke-dasharray="5 6"/>')

    y = 212
    for i, st in enumerate(steps, 1):
        kind, label = st["dir"], st["label"]

        if kind == "self":
            box_h = 18 + len(label) * 21 + (26 if st.get("code") else 0)
            s.append(f'<rect x="{SELF_X}" y="{y-26}" width="{SELF_W}" height="{box_h}" rx="8" '
                     f'fill="#f7f9fc" stroke="{ACCENT}" stroke-width="1.2"/>')
            ty = y - 4
            for ln in label:
                s.append(f'<text x="{SELF_X+16}" y="{ty}" font-size="13" fill="{INK}">{ln}</text>')
                ty += 21
            if st.get("code"):
                s.append(f'<text x="{SELF_X+16}" y="{ty+2}" font-size="12" fill="{ACCENT}" '
                         f'font-family="{MONO}">{st["code"]}</text>')
            y += box_h + 34
            continue

        a, b = (MODEL_X, CLIENT_X) if kind == "to_client" else (CLIENT_X, MODEL_X)
        s.append(f'<line x1="{a}" y1="{y}" x2="{b}" y2="{y}" stroke="{INK}" '
                 f'stroke-width="1.5" marker-end="url(#arw)"/>')
        s.append(f'<circle cx="{a}" cy="{y}" r="12" fill="{ACCENT}"/>')
        s.append(f'<text x="{a}" y="{y+4}" font-size="12" fill="#fff" text-anchor="middle" '
                 f'font-weight="600">{i}</text>')
        ty = y - 12 - (len(label) - 1) * 19
        for ln in label:
            s.append(f'<text x="{(MODEL_X+CLIENT_X)//2}" y="{ty}" font-size="13.5" fill="{INK}" '
                     f'text-anchor="middle">{ln}</text>')
            ty += 19
        if st.get("code"):
            s.append(f'<text x="{(MODEL_X+CLIENT_X)//2}" y="{y+20}" font-size="12" fill="{ACCENT}" '
                     f'font-family="{MONO}" text-anchor="middle">{st["code"]}</text>')
        y += st.get("gap", 82)

    s.append("</svg>")
    return "\n".join(s)


one = seq([
    {"dir": "to_client", "label": ["system：工具声明", "user：notes.txt 第一行写了什么？"], "gap": 92},
    {"dir": "to_model", "label": ["assistant：一段纯文本，没有任何东西被执行"],
     "code": '```tool {"name":"read_file","arguments":{"path":"notes.txt"}} ```', "gap": 96},
    {"dir": "self", "label": ["从那段文本里抠出 JSON，拿到 name 和 arguments",
                              "在本地调 read_file(path=\"notes.txt\")",
                              "把返回值拼成一条新消息"],
     "code": 'content = f"工具结果：{result}"'},
    {"dir": "to_client", "label": ["user：工具结果：项目：agent-from-scratch / 预算：128 元 …"],
     "code": "role 还是 user，不是 tool", "gap": 92},
    {"dir": "to_model", "label": ["assistant：第一行是「项目：agent-from-scratch」"]},
], "一次工具调用，模型被调用两次",
    "模型全程只读文本、只写文本。框里那三件事是我们在本地干的。", 700)

two = seq([
    {"dir": "to_client", "label": ["user：读 notes.txt，翻成英文，写进 notes_en.txt"], "gap": 92},
    {"dir": "to_model", "label": ["assistant：先读文件"],
     "code": '```tool {"name":"read_file","arguments":{"path":"notes.txt"}} ```', "gap": 96},
    {"dir": "to_client", "label": ["user：工具结果：项目：agent-from-scratch …"], "gap": 92},
    {"dir": "to_model", "label": ["assistant：译文已经在参数里，只差落盘"],
     "code": '```tool {"name":"write_file","arguments":{"path":"notes_en.txt",…}} ```', "gap": 96},
    {"dir": "to_client", "label": ["user：工具结果：已写入 78 个字符到 notes_en.txt"], "gap": 92},
    {"dir": "to_model", "label": ["assistant：已完成（这一轮没有 tool 块，循环停）"]},
], "两个工具，三个来回",
    "每轮 messages 长两条。直到某一轮不再出现 tool 块，循环才停。", 800)

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

for name, svg, h in (("fig1-one-call", one, 700), ("fig2-two-tools", two, 800)):
    svg_path = OUT / f"{name}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    print("wrote", svg_path)
    if Path(CHROME).exists():
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=2",
                        f"--screenshot={OUT / (name + '.png')}",
                        f"--window-size={W},{h}", f"file://{svg_path}"],
                       check=False, capture_output=True)
        print("  png:", OUT / f"{name}.png")
    else:
        print("  没找到 Chrome，跳过 PNG；用浏览器打开 svg 再截图也行")
