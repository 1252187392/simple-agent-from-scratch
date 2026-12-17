# 从零实现 Agent

用纯 Python 从零写一个 Agent，边写边记录，每章配可运行的代码和 Jupyter notebook。

## 目录

```
published/                 最终产物，面向读者
  ch01-llm-api/            第 1 篇：LLM 调用
    article.md             正文
    code/                  本章代码，自带 config.py，不跨章依赖
    notebook.ipynb         可执行演示（带真实输出）
  ch02-local-toolcall/     第 2 篇：自己实现工具调用（只讲一次调用）
    article.md
    code/
    notebook.ipynb
  ch03-agent-loop/         第 3 篇：循环与终止
    article.md             正文
    code/                  agent.py + step1–step6
    notebook.ipynb
    images/
  aux01-provider/          番外：多协议封装
    article.md
    code/
  requirements.txt

drafts/                    过程产物
  ch01/
    大纲与素材.md           讨论定下的大纲 + 实测数据汇总
    备份/                  改写前的版本
  preview/                 渲染出来的 HTML 预览（生成物，不提交）

tools/                     生成与校验脚本
  gen_notebook.py          重新生成第 1 篇 notebook（会真跑一遍 API）
  gen_notebook_ch02.py     重新生成第 2 篇 notebook
  gen_notebook_ch03.py     重新生成第 3 篇 notebook
  gen_figures_ch03.py      生成第 3 篇配图
  render_preview.py        把各章文章渲染成 HTML 预览
  check_md.py              校验 markdown 结构

scratch/                   一次性探测脚本（不提交）
```

一章一个目录，进去就是该章的全部内容：正文、代码、notebook。`code/` 自包含，
每章都有自己的 `config.py` 和 `.env.example`，读者下载一章就能独立跑，不用管别的章。

`published/` 和 `drafts/` 的分界是"能不能给读者看"。

## 文章

| 目录 | 标题 |
|---|---|
| `published/ch01-llm-api/` | LLM 调用需要知道的事儿 |
| `published/ch02-local-toolcall/` | 不用 tools 参数，自己实现工具调用 |
| `published/ch03-agent-loop/` | 循环与终止 |
| `published/aux01-provider/` | 把两套 LLM 协议封装成一个 provider |

## 跑起来

```bash
cd published/ch01-llm-api/code
pip install -r ../../requirements.txt

cp .env.example .env      # 填 OC_KEY / OC_BASE / OC_MODEL
python step1_basic.py
```

`step1_basic.py` 到 `step4_errors.py` 对应正文各节，每个都能单独运行。
番外的 `step5_anthropic.py` / `step6_provider.py` 在 `aux01-provider/code/` 下。

第 2 篇：

```bash
cd published/ch02-local-toolcall/code
python step1_minimal.py        # 最简版循环
python step2_parse.py          # 解析器对比，不调 API
python step3_formats.py        # 三种格式 x 6 任务 x 3 次，约 7 分钟
python step4_guard.py          # --a / --b / --c 三组守格式实验
python step5_many_tools.py     # 工具数量、参数语义、并行块
```

第 3 篇：

```bash
cd published/ch03-agent-loop/code
python step1_loop.py        # E1 正常多步任务（循环四要件跑通）
python step2_max_steps.py   # E2 max_steps 上限砍断正常任务
python step3_truncation.py  # E3 max_tokens 截断（关/开思考对照）
python step4_no_action.py   # E4 只说不做（无工具调用被当完成）
python step5_no_progress.py # E5 重复调用 / 工具异常
python step6_budget.py      # E6 token 预算上限
python agent.py             # 不调 API，打印状态枚举与可用工具
```

notebook：

```bash
cd published/ch01-llm-api
pip install -r ../requirements.txt
jupyter lab
```

notebook 的逻辑大部分 `import` 自 `./code/`，里面只有调用和展示，改参数重跑得到的就是新数据。第 2 篇例外：它的第二段是自包含的，一个 cell 里放完整的一条链路，方便先看清结构再拆模块。

## 环境

- Python 3.11+
- 示例用 opencode-go 端点（OpenAI 兼容协议）+ `deepseek-v4.1-flash`
- 没有 opencode-go 账号可以用 DeepSeek 官方 API 替代：`BASE_URL` 改 `https://api.deepseek.com`，模型用 `deepseek-chat`，文档见 https://api-docs.deepseek.com/zh-cn/
- 换别的 OpenAI 兼容端点，改 `.env` 里三个值即可

## 关于数据

文中 token 数、耗时、成本都是真实运行结果，但 thinking 相关的数字每次跑都不一样
（同一配置的 reasoning_tokens 能差一倍），正文里已经说明了这一点，自己复现时对不上是正常的。
