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
]

TWO = [
    {"dir": "to_client", "label": ["user：读 notes.txt，翻成英文，写进 notes_en.txt"], "gap": 92},
    {"dir": "to_model", "label": ["assistant：先读文件"],
     "code": '```tool {"name":"read_file","arguments":{"path":"notes.txt"}} ```', "gap": 96},
    {"dir": "to_client", "label": ["user：工具结果：项目：agent-from-scratch …"], "gap": 92},
    {"dir": "to_model", "label": ["assistant：译文已经在参数里，只差落盘"],
     "code": '```tool {"name":"write_file","arguments":{"path":"notes_en.txt",…}} ```', "gap": 96},
    {"dir": "to_client", "label": ["user：工具结果：已写入 78 个字符到 notes_en.txt"], "gap": 92},
    {"dir": "to_model", "label": ["assistant：已完成（这一轮没有 tool 块，循环停）"]},
]

if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    make("fig1-one-call", ONE, "一次工具调用，模型被调用两次",
         "模型全程只读文本、只写文本。框里那三件事是我们在本地干的。", 700)
    make("fig2-two-tools", TWO, "两个工具，三个来回",
         "每轮 messages 长两条。直到某一轮不再出现 tool 块，循环才停。", 800)
    shutil.rmtree(TMP, ignore_errors=True)
