"""生成第 2 篇的两张图：静态 PNG + 逐条浮现的 GIF。

不走上图模型：中文标签和代码片段容易被画错，手写坐标可控，改一行字重跑就一致。
不做网页动效：notebook 和 GitHub 的 markdown 都直接播 GIF，CSS 动画到了那边不会动。

跑法：  python tools/gen_figures_ch02.py
依赖：  Chrome（截帧）、ffmpeg（合成 GIF，路径见 FFMPEG）
"""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "published" / "ch02-local-toolcall" / "images"
TMP = ROOT / "_figtmp"                    # 逐帧中间文件，用完删掉，不进仓库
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

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FFMPEG = "/Users/kariters/.hermes/tools/ffmpeg-9.0.1-darwin-x64/ffmpeg"

DEFS = ('<defs><marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>')

FPS = 10          # 动画帧率，也是 GIF 的最小时间单位
FADE = (0.35, 0.7, 1.0)
HOLD_STEP = 9     # 每条消息淡入后停 0.9s
HOLD_HEAD = 8     # 只有标题和泳道的空场 0.8s
HOLD_END = 22     # 收尾多停 2.2s，让人看清全貌


def head_parts(title, subtitle, height):
    s = [f'<text x="{LM}" y="50" font-size="26" font-weight="600" fill="{INK}">{title}</text>',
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
    return s


def step_parts(st, i, y):
    """画一条消息，返回 (svg 片段列表, 下一条的 y)。"""
    kind, label = st["dir"], st["label"]
    s = []

    if kind == "self":
        box_h = 18 + len(label) * 21 + (26 if st.get("code") else 0)
        # 编号要继续走下去，否则读者会以为漏了一步
        s.append(f'<circle cx="{CLIENT_X}" cy="{y-24}" r="12" fill="{ACCENT}"/>')
        s.append(f'<text x="{CLIENT_X}" y="{y-20}" font-size="12" fill="#fff" '
                 f'text-anchor="middle" font-weight="600">{i}</text>')
        s.append(f'<rect x="{SELF_X}" y="{y-26}" width="{SELF_W}" height="{box_h}" rx="8" '
                 f'fill="#f7f9fc" stroke="{ACCENT}" stroke-width="1.2"/>')
        ty = y - 4
        for ln in label:
            s.append(f'<text x="{SELF_X+16}" y="{ty}" font-size="13" fill="{INK}">{ln}</text>')
            ty += 21
        if st.get("code"):
            s.append(f'<text x="{SELF_X+16}" y="{ty+2}" font-size="12" fill="{ACCENT}" '
                     f'font-family="{MONO}">{st["code"]}</text>')
        return s, y + box_h + 34

    # to_model：进程发出的 system / user（含回灌结果），箭头指向模型
    # to_client：模型发出的 assistant，箭头指回进程
    a, b = (CLIENT_X, MODEL_X) if kind == "to_model" else (MODEL_X, CLIENT_X)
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
    return s, y + st.get("gap", 82)


def build(steps, title, subtitle, height):
    head = head_parts(title, subtitle, height)
    groups, y = [], 212
    for i, st in enumerate(steps, 1):
        g, y = step_parts(st, i, y)
        groups.append(g)
    return head, groups


def svg_doc(head, groups, height, upto=-1, alpha=1.0):
    """upto=-1 只有空场；upto=k 表示前 k 条已就位，第 k 条按 alpha 淡入。"""
    body = list(head)
    for j, g in enumerate(groups):
        if j < upto:
            body.extend(g)
        elif j == upto:
            body.append(f'<g opacity="{alpha}">')
            body.extend(g)
            body.append("</g>")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
            f'viewBox="0 0 {W} {height}" font-family="{FONT}">'
            f'<rect width="{W}" height="{height}" fill="#ffffff"/>' + DEFS
            + "\n".join(body) + "</svg>")


def shoot(svg_text, height, png_path):
    tmp_svg = TMP / (png_path.stem + ".svg")
    tmp_svg.write_text(svg_text, encoding="utf-8")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=2",
                    f"--screenshot={png_path}",
                    f"--window-size={W},{height}", f"file://{tmp_svg}"],
                   check=False, capture_output=True)


def make(name, steps, title, subtitle, height):
    head, groups = build(steps, title, subtitle, height)
    full = svg_doc(head, groups, height, upto=len(groups))
    (OUT / f"{name}.svg").write_text(full, encoding="utf-8")

    work = TMP / name
    if work.exists():
        shutil.rmtree(work)
    (work / "seq").mkdir(parents=True)

    # 唯一状态：空场 → 每条消息的 3 个透明度 → 收尾
    states = [(svg_doc(head, groups, height), HOLD_HEAD)]
    for k in range(len(groups)):
        for idx, a in enumerate(FADE):
            states.append((svg_doc(head, groups, height, k, a),
                           HOLD_STEP if idx == len(FADE) - 1 else 2))
    states.append((full, HOLD_END))

    n = 0
    for i, (svg_text, ticks) in enumerate(states):
        png = work / f"state_{i:03d}.png"
        shoot(svg_text, height, png)
        for _ in range(ticks):
            n += 1
            shutil.copy(png, work / "seq" / f"{n:05d}.png")

    gif = OUT / f"{name}.gif"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", str(work / "seq" / "%05d.png"),
                    "-filter_complex",
                    f"scale={W}:-1:flags=lanczos,split[a][b];"
                    f"[a]palettegen=max_colors=160:stats_mode=diff[p];"
                    f"[b][p]paletteuse=dither=bayer:bayer_scale=3",
                    "-loop", "0", str(gif)], check=True)

    shutil.copy(work / f"state_{len(states)-1:03d}.png", OUT / f"{name}.png")
    print(f"{name}: {len(states)} 个状态 / {n} 帧 / {n / FPS:.1f}s -> "
          f"gif {gif.stat().st_size // 1024} KB, png "
          f"{(OUT / f'{name}.png').stat().st_size // 1024} KB")


ONE = [
    {"dir": "to_model", "label": ["system：工具声明", "user：notes.txt 第一行写了什么？"], "gap": 92},
    {"dir": "to_client", "label": ["assistant：一段纯文本，没有任何东西被执行"],
     "code": '```tool {"name":"read_file","arguments":{"path":"notes.txt"}} ```', "gap": 96},
    {"dir": "self", "label": ["从那段文本里抠出 JSON，拿到 name 和 arguments",
                              "在本地调 read_file(path=\"notes.txt\")",
                              "把返回值拼成一条新消息"],
     "code": 'content = f"工具结果：{result}"'},
    {"dir": "to_model", "label": ["user：工具结果：项目：agent-from-scratch / 预算：128 元 …"],
     "code": "role 还是 user，不是 tool", "gap": 92},
    {"dir": "to_client", "label": ["assistant：第一行是「项目：agent-from-scratch」"]},
]

TWO = [
    {"dir": "to_model", "label": ["user：读 notes.txt，翻成英文，写进 notes_en.txt"], "gap": 92},
    {"dir": "to_client", "label": ["assistant：先读文件"],
     "code": '```tool {"name":"read_file","arguments":{"path":"notes.txt"}} ```', "gap": 96},
    {"dir": "to_model", "label": ["user：工具结果：项目：agent-from-scratch …"], "gap": 92},
    {"dir": "to_client", "label": ["assistant：译文已经在参数里，只差落盘"],
     "code": '```tool {"name":"write_file","arguments":{"path":"notes_en.txt",…}} ```', "gap": 96},
    {"dir": "to_model", "label": ["user：工具结果：已写入 78 个字符到 notes_en.txt"], "gap": 92},
    {"dir": "to_client", "label": ["assistant：已完成（这一轮没有 tool 块，循环停）"]},
]

if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    make("fig1-one-call", ONE, "一次工具调用，模型被调用两次",
         "模型全程只读文本、只写文本。框里那三件事是我们在本地干的。", 700)
    make("fig2-two-tools", TWO, "两个工具，三个来回",
         "每轮 messages 长两条。直到某一轮不再出现 tool 块，循环才停。", 800)
    make_fig3()
    shutil.rmtree(TMP, ignore_errors=True)


# ── 第三张图：函数 → Tool → ToolBox → LLM，各管一段 ─────────────────
F3_W, F3_H = 1240, 790


def f3_text(x, y, s, size=13, fill=INK, weight=None, anchor="start", mono=False):
    fam = f' font-family="{MONO}"' if mono else ""
    wt = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"{wt}{fam} xml:space="preserve">{s}</text>')


def f3_box(x, y, w, h, title, lines, accent=False, fill="#ffffff"):
    stroke = ACCENT if accent else LINE
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" '
         f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>',
         f3_text(x + 24, y + 34, title, size=16.5, weight="600")]
    ty = y + 68
    for ln, mono in lines:
        s.append(f3_text(x + 24, ty, ln, size=12.5,
                         fill=INK if mono else MUTED, mono=mono))
        ty += 26 if mono else 24
    return s


def fig3_svg():
    LX, LW = 60, 470
    RX, RW = 800, 380
    s = [f'<text x="{LM}" y="50" font-size="26" font-weight="600" fill="{INK}">'
         f'函数、Tool、ToolBox、LLM 的关系</text>',
         f'<text x="{LM}" y="80" font-size="15" fill="{MUTED}">'
         f'左边是你的进程，右边是模型。中间那层把函数变成模型看得懂的文本，'
         f'再把模型输出的文本变回一次函数调用。</text>']

    # 普通函数
    s += f3_box(LX, 120, LW, 170, "普通函数（2 个）", [
        ('def read_file(path, limit=2000):', True),
        ('    """读取文本文件的全部内容…"""', True),
        ('def write_file(path, content):', True),
        ('    """把文本写入文件，已存在会覆盖…"""', True),
    ])
    # 箭头：函数 → Tool
    s += [f'<line x1="110" y1="294" x2="110" y2="342" stroke="{INK}" '
          f'stroke-width="1.5" marker-end="url(#arw)"/>',
          f3_text(136, 312, "Tool(read_file, params={...})", size=12.5, mono=True, fill=ACCENT),
          f3_text(136, 334, "签名定参数，docstring 第一行当描述，参数含义人写", size=12.5, fill=MUTED)]
    # Tool
    s += f3_box(LX, 348, LW, 104, "Tool", [
        ('一个工具 = 普通函数 + 一小段人写的语义', False),
        ('.schema = {name, description, parameters, required}', True),
    ])
    # 箭头：Tool → ToolBox
    s += [f'<line x1="110" y1="456" x2="110" y2="496" stroke="{INK}" '
          f'stroke-width="1.5" marker-end="url(#arw)"/>',
          f3_text(136, 482, "ToolBox(read_tool, write_tool)　装起来", size=12.5, mono=True, fill=ACCENT)]
    # ToolBox
    s += f3_box(LX, 502, LW, 186, "ToolBox", [
        ('describe()  →  N 份 schema 拼成一段 JSON', True),
        ('call(name, arguments)  →  按名字找 Tool', True),
        ('        →  fn(**arguments)  →  字符串', True),
    ], accent=True, fill="#f7f9fc")
    # LLM
    s += f3_box(RX, 470, RW, 240, "LLM", [
        ('只读写文本，不知道 Tool 和 ToolBox', False),
        ('system 里看到的是 describe() 的结果', False),
        ('输出的是 {"name", "arguments"}', True),
    ])
    # 三条跨栏箭头
    cx = (LX + LW + RX) // 2
    arrows = [(556, "to_right", "describe() 的 JSON", "拼进 system"),
              (620, "to_left", "assistant 的 tool 块", '{"name", "arguments"}'),
              (684, "to_right", "call() 把结果拼成", "user 消息回传")]
    for y, d, l1, l2 in arrows:
        if d == "to_right":
            x1, x2 = LX + LW, RX
        else:
            x1, x2 = RX, LX + LW
        s.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{INK}" '
                 f'stroke-width="1.5" marker-end="url(#arw)"/>')
        s.append(f3_text(cx, y - 14, l1, size=12.5, anchor="middle"))
        s.append(f3_text(cx, y + 20, l2, size=12.5, anchor="middle", fill=MUTED))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{F3_W}" height="{F3_H}" '
            f'viewBox="0 0 {F3_W} {F3_H}" font-family="{FONT}">'
            f'<rect width="{F3_W}" height="{F3_H}" fill="#ffffff"/>' + DEFS
            + "\n".join(s) + "</svg>")


def make_fig3():
    TMP.mkdir(parents=True, exist_ok=True)
    svg = fig3_svg()
    (OUT / "fig3-tool-layers.svg").write_text(svg, encoding="utf-8")
    shoot(svg, F3_H, OUT / "fig3-tool-layers.png")
    print("fig3-tool-layers: png",
          (OUT / "fig3-tool-layers.png").stat().st_size // 1024, "KB")
