# 从零实现 Agent

用纯 Python 从零写一个 Agent，边写边记录，每篇配可运行的代码和 Jupyter notebook。

## 目录

```
published/          最终产物，面向读者
  articles/         定稿文章
  code/             配套代码（每篇对应一组 step*.py）
  notebooks/        可执行的 Jupyter notebook（带真实输出）

drafts/             过程产物，出版前的工作区
  大纲与素材.md      讨论定下的大纲 + 实测数据汇总
  备份/             改写前的版本
  preview/          渲染出来的 HTML 预览（生成物，不提交）

tools/              生成与校验脚本
  gen_notebook.py   重新生成 notebook（会真跑一遍 API）
  render_preview.py 把文章渲染成 HTML 预览
  check_md.py       校验 markdown 结构

scratch/            一次性探测脚本（不进 git）
```

`published/` 和 `drafts/` 的分界是"能不能给读者看"：`published/` 里的东西可以直接发布或提交，
`drafts/` 里的东西还在改。

## 文章

| # | 标题 | 文件 |
|---|---|---|
| 1 | 怎么调用 LLM 的 API | `published/articles/第1篇-怎么调用LLM的API.md` |
| 番外 | 把两套 LLM 协议封装成一个 provider | `published/articles/番外-支持多个后端.md` |

## 跑起来

代码用 `httpx` 直接调 API，不依赖任何 SDK。

```bash
cd published/code
pip install -r requirements.txt

# 复制配置模板，填上自己的 key
cp .env.example .env
# 编辑 .env，填 OC_KEY / OC_BASE / OC_MODEL

python step1_basic.py
```

`step1_basic.py` 到 `step6_provider.py` 对应文章各节，每个都能单独运行。

notebook：

```bash
cd published/notebooks
pip install httpx pandas jupyterlab
jupyter lab
```

notebook 的逻辑全部 `import` 自 `../code/`，里面只有调用和展示，所以改参数重跑得到的就是新数据。

## 环境

- Python 3.11+
- 示例用的是 opencode-go 端点（OpenAI 兼容协议）+ `deepseek-v4.1-flash`
- 换成别的 OpenAI 兼容端点，改 `.env` 里的三个值就行

## 关于数据

文中的 token 数、耗时、成本都是真实运行结果，但**thinking 相关的数字每次跑都不一样**
（同一配置的 reasoning_tokens 能差一倍），文章里已经说明了这一点。自己复现时对不上是正常的。
