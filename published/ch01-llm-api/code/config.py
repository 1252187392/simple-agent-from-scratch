"""配置：优先读同目录 .env，其次读环境变量。"""
import os
from pathlib import Path


def _load_dotenv():
    p = Path(__file__).with_name(".env")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"\''))


_load_dotenv()

BASE_URL = os.environ.get("OC_BASE", "https://opencode.ai/zen/go/v1")
API_KEY = os.environ.get("OC_KEY", "")
MODEL = os.environ.get("OC_MODEL", "deepseek-v4.1-flash")

# 注意：这不是标准 OpenAI 头。opencode-go 少了它直接 400 MissingSessionID。
EXTRA_HEADERS = {"x-opencode-session": "ep01-demo"}

if not API_KEY:
    raise SystemExit("没有 key：在 ep01/.env 里写 OC_KEY=...，或设置环境变量")
