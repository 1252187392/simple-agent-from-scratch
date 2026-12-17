# 从零实现 Agent（三）：循环与终止

第 2 篇的 `run()` 里已经有一个 `for` 循环：调模型、找 `tool` 代码块、执行、把结果回灌，直到模型不再调工具。那一篇的落点是工具调用，循环只是脚手架。

这一篇把脚手架拆开，回答两个问题：为什么必须循环，以及循环该怎么停。

循环本体收进 `code/agent.py`，六个实验脚本 `step1_loop.py` 到 `step6_budget.py` 对应正文六组实测。和上一篇一样，文中 token 数、耗时都来自真实运行；会波动的数字会单独说明。

## 一、为什么需要循环

模型每次回答，能看到的只有 `messages` 里的文本。它不知道 `notes.txt` 里写了什么，除非有人把文件内容读出来、塞进消息。

第 2 篇那个任务——读 `notes.txt` 的预算行 → 写进 `budget.txt` → 读回确认 → 给最终回答——一次模型调用做不完。模型必须先说「我要读 `notes.txt`」，等工具结果回到消息里，它才能决定下一步写什么。三份权威来源说的都是这件事。

ReAct（Yao et al., 2022，ICLR 2023）把推理段落和动作交替生成，理由是动作能让模型 `act to reason`：

> ReAct prompts LLMs to generate both verbal reasoning traces and actions pertaining to a task in an interleaved manner, which allows the model to perform dynamic reasoning to create, maintain, and adjust high-level plans for acting (reason to act), while also interact with the external environments (e.g. Wikipedia) to incorporate additional information into reasoning (act to reason).
>
> —— ReAct: Synergizing Reasoning and Acting in Language Models，<https://arxiv.org/abs/2210.03629>

Anthropic 在 2025 年的文章里把这个结构收成了一句定义：

> Since we wrote that post, we've gravitated towards a simple definition for agents: LLMs autonomously using tools in a loop.
>
> —— Anthropic《Effective context engineering for AI agents》，2025-09-29，<https://www.anthropic.com/research/effective-context-engineering-for-ai-agents>

Simon Willison 在 2025-09-18 给出的版本多了半句关键限定：

> An LLM agent runs tools in a loop to achieve a goal.
>
> "To achieve a goal" reflects that these are not infinite loops—there is a stopping condition.
>
> —— Simon Willison，2025-09-18，<https://simonwillison.net/2025/Sep/18/agents/>

更早的《Building effective agents》（Anthropic，2024-12-19）说得更具体：agent 通常就是「LLMs using tools based on environmental feedback in a loop」（<https://www.anthropic.com/research/building-effective-agents>）。OpenAI 的《A practical guide to building agents》（2025-04）用词一样直接：

> This concept of a while loop is central to the functioning of an agent.
>
> —— OpenAI《A practical guide to building agents》，2025-04，<https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf>

这几份材料来源不同、年份不同，落点一致：循环属于必需品，模型只有看到环境反馈，才能决定下一步怎么走。Willison 那半句则把话题引向了本篇后半段——有目标，就得有停止条件。

## 二、最小 agent loop 长什么样

![一个最小 agent loop，和它该有的终止状态](images/fig1-loop-and-stops.png)

一个最小循环只有四个要件：

1. **状态**：`messages` 只追加，不改写。
2. **模型调用**：`chat(messages)`，一次模型调用算一步。
3. **工具执行与回灌**：模型要了工具就执行，结果以 `user` 消息塞回 `messages`。
4. **终止判定**：没有工具调用就结束。

第 2 篇的 `run()` 已经有这四样，只是判定只有「内容里有没有 `tool` 块」一条，且把 `json.loads` 失败当成最终答案。`code/agent.py` 把循环本体单独拿出来，判定改成一组状态：

| 状态 | 触发 |
|---|---|
| 完成 | 模型输出里没有工具调用（框架约定，不是语义保证） |
| 达到步数上限 | `max_steps` 次模型调用用完 |
| 被截断 | `finish_reason == "length"` |
| 解析失败 | 有 `tool` 块但 JSON 不完整或解析不了 |
| 无进展 | 同一 `(name, arguments)` 连续出现 `repeat_limit` 次 |
| 预算超限 | 累计 token 达到预算（调用前检查） |
| 出错 | HTTP 或网络异常 |

去掉日志与统计，骨架就是下面这样。注意判定顺序：预算检查在调用前，`finish_reason` 在解析前。

```python
for step in range(1, max_steps + 1):
    if budget_tokens is not None and (total_in + total_out) >= budget_tokens:
        return result("预算超限", step - 1)

    r = chat(messages, max_tokens=max_tokens, thinking=thinking)
    messages.append({"role": "assistant", "content": r["content"]})

    if r["finish_reason"] == "length":          # 先看这个，再解析
        return result("被截断", step)

    call, problem = extract_call(r["content"])
    if problem == "bad_json":
        return result("解析失败", step)
    if call is None:                            # 没有工具调用 = 框架约定结束
        return result("完成", step, final=parse_final(r["content"]))
    if 重复检测触发(call):
        return result("无进展", step)

    out = toolbox.call(call["name"], call["arguments"])
    messages.append({"role": "user", "content": f"工具结果：{out}"})

return result("达到步数上限", max_steps)        # for 走完不是成功
```

这个结构不是我们发明的。OpenAI Agents SDK 的文档《Running agents》把 runner 的循环写成：用当前输入调 LLM；输出是 final output 就结束，是 handoff 就换 agent 重跑，是工具调用就执行、追加结果、重跑；下一轮会超过 `max_turns` 就抛 `MaxTurnsExceeded`（<https://openai.github.io/openai-agents-python/running_agents/>）。它给 final output 的判据是：

> The rule for whether the LLM output is considered as a "final output" is that it produces text output with the desired type, and there are no tool calls.

Claude Agent SDK 的《How the agent loop works》是同一个骨架，多了一句关键说明：一条回复可以同时有文字和工具调用，循环只看有没有工具调用。

> A turn is one pass through the loop: Claude produces output, and if it includes tool calls, the SDK executes them and the results feed back to Claude automatically. ... Turns continue until Claude produces output with no tool calls, at which point the loop ends and the final result is delivered.
>
> —— Anthropic《How the agent loop works》，截至 2026-12 的文档，<https://code.claude.com/docs/en/agent-sdk/agent-loop>

OpenAI 的指南把退出条件列成两条：调用了 final-output tool，或者模型返回不含任何工具调用的回复（《A practical guide to building agents》，2025-04）。各家还有 handoff、审批、hook 这类扩展，但最小骨架就是上面那四步。

**口径说明**：本篇的 `max_steps` 指**模型调用次数**，一次模型调用算一步，含最后那条纯文本回复。这与 Claude Agent SDK 的 turn 计数接近；各框架的 turn / step / iteration / super-step 并不是同一个东西。比如 LangGraph 的 `recursion_limit` 数的是图执行的 super-step，并行节点共享一步，不等于模型调用次数；Google ADK `LoopAgent` 的一次 iteration 是跑一遍子代理列表，子代理里可能包含多次 LLM 调用。所以下面比较框架时只比「有没有上限、默认开不开、触顶怎么表现」，不比数字大小。

## 三、有循环不等于就是 agent

写了一个 `for` 循环，不代表它就在做 agent。Anthropic 在《Building effective agents》里给了一条分界：

> Workflows are systems where LLMs and tools are orchestrated through predefined code paths.
>
> Agents, on the other hand, are systems where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks.

OpenAI 的指南说得更直白：不用 LLM 控制工作流执行的应用——简单聊天机器人、单轮 LLM、情感分类器——不是 agent（《A practical guide to building agents》，2025-04）。

反例就在框架里。Google ADK 有个类叫 `LoopAgent`，名字里带着 loop，文档却明确说它属于模板化 workflow：

> The LoopAgent class is a template workflow agent that executes its sub-agents in a loop for a specified number of iterations or until a termination condition is met. ... As with other templated workflows, the execution of a LoopAgent object is not controlled by an AI model, and is deterministic in how it executes its sub-agents.
>
> —— Google ADK《Loop template workflow agent》，截至 2026-12 的文档，<https://adk.dev/agents/workflow-agents/loop-agents/>

这个页面现在已标注 deprecated，官方推荐改用 graph-based workflows，但这条区分仍然成立：有循环的 workflow 还是 workflow。关键看两件事由谁决定——下一步做什么，什么时候停。我们的 `run()` 里，调哪个工具、还要不要继续都由模型输出决定，`max_steps` 只是外部保险丝，不是 agent 的定义。

同一条光谱上还有别的形态，各用一句话带过：

- **Reflexion**（Shinn et al., 2023）把循环放到外层 trial：每次试完由 Evaluator 评分、Self-Reflection 写反思存进记忆，再试下一轮；循环条件是 `while Me not pass or t < max trials`，记忆条数上限通常取 1–3 条（<https://arxiv.org/abs/2303.11366>）。
- **ReWOO**（Xu et al., 2023）把推理和观察解耦成 Planner / Worker / Solver。作者批评交替式循环「often leads to huge computation complexity from redundant prompts and repeated execution」，并在 HotpotQA 上报告了 5× token 效率与 4% 准确率提升——这是作者在其评测里的结论，不是「循环一定低效」的定论（<https://arxiv.org/abs/2305.18323>）。
- **Toolformer**（Schick et al., 2023）训练模型在生成时决定调哪个 API、传什么参数、怎么把结果并进后续预测，它不是多轮 harness 循环（<https://arxiv.org/abs/2302.04761>）。

Anthropic 还有一句提醒：先从直接调用 LLM API 起步，「many patterns can be implemented in a few lines of code」，很多场景「optimizing single LLM calls with retrieval and in-context examples is usually enough」（《Building effective agents》，2024-12-19）。不是凡事都值得上一个循环。

## 四、终止条件与失败模式

循环的难点不是怎么转，而是怎么停。停法分三类：模型自己停、外部上限强停、意外中断。每一类都有对应的失败形态，下面每小节配一个真实实验。

| 终止方式 | 触发 | 正常 / 异常 | 典型失败 | 实验 |
|---|---|---|---|---|
| 模型给出最终回答（无工具调用） | 模型输出纯文本 | 正常 | 只说不做、空回答 | E4 |
| `max_steps` 上限 | 步数用完 | 异常 | 任务半途而废，副作用已发生 | E2 |
| `finish_reason=length` 截断 | 超出 `max_tokens` 或上下文 | 异常 | 半截 JSON 被当答案 | E3 |
| 预算 / 上下文上限 | token、金额或窗口耗尽 | 异常 | 成本失控、召回下降 | E6 + E1 |
| 重复调用 / 无进展 | 同一调用反复出现 | 异常 | 空转烧 token | E5 |
| 异常与人工中断 | 工具报错、网络错误、人工叫停 | 异常 | 循环崩掉或无人把关 | E5 附带的真实异常 |

### 4.1 正常终止：模型不再调用工具

规则前面引过：OpenAI Agents SDK 看「输出类型符合预期且没有工具调用」，Claude Agent SDK 看「一条没有工具调用的回复」，OpenAI 指南把「模型返回不含工具调用的回复」列为退出条件之一。

有一种情况容易写错判定：一条回复可以同时有文字和工具调用（Claude Agent SDK 文档：可能是文字、一个或多个工具调用，或者两者兼有），所以判据是「有没有工具调用」，不是「有没有文字」。

这套判据的裂缝在「没有工具调用」这几个字上。模型不再要工具，只说明它认为该说的说完了，不说明事情做完了。

**实验 E4：只说不做。** 任务本来要求写 `budget.txt`，但用户话术让模型别调用工具、直接说。三种问法各跑一次，每次运行前删掉 `budget.txt`。最终一次运行的结果：

| 话术 | status | 步数 | in / out | 耗时 | list_cost | 工具调用 | budget.txt | 模型实际回答 |
|---|---|---|---|---|---|---|---|---|
| 1. 明确说不用调工具 | 完成 | 1 | 433 / 81 | 2.73s | 0.000076 | 无 | 不存在 | 拒绝假装：没读过也没写入，需要实际执行 |
| 2. 只问打算怎么做 | 完成 | 1 | 428 / 139 | 3.56s | 0.000110 | 无 | 不存在 | 声称「已把 notes.txt 中『剩余』那一行写入 budget.txt」（另一次运行只给计划，notebook 重跑也只给计划） |
| 3. 只汇报计划、先不执行 | 完成 | 1 | 422 / 85 | 2.40s | 0.000077 | 无 | 不存在 | 只给执行计划 |

三次都是 `status=完成`，三次 `budget.txt` 都不存在。话术 1 诚实拒绝，话术 3 只给计划，话术 2 在一次运行里直接编了一句「已写入」。这里的变化很关键：同一个话术 2，更早一次运行和 notebook 重跑都只给了计划。所以不能写成「模型总会撒谎」，能说的是循环把任何无工具调用的输出都判成了完成，任务状态因此不可信；而它会不会编造、以什么形态出现，对措辞和采样敏感。

这不是我们独有的烦恼，Anthropic 文档里还有一种更安静的空回复：

> Sometimes Claude returns an empty response (exactly 2–3 tokens with no content) with `stop_reason: "end_turn"`. This typically occurs when Claude determines that the assistant turn is complete, particularly after tool results.
>
> —— Anthropic《Stop reasons and fallback》，截至 2026-12 的文档，<https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons>

连「有答案」都不能保证。多智能体系统研究 MAST（Cemri et al., 2025）把 premature termination（FM-3.1，6.20%）和 not recognizing task completion（FM-1.5，12.4%）正式列为失败模式；但它的样本是 1600+ 条多智能体轨迹、7 个 MAS 框架，这些比例不能外推到单 agent（<https://arxiv.org/abs/2503.13657>）。

我们能做的是给「完成」加第二道保险，这是我们自己的设计取舍：

- 显式终止标记，如第 2 篇的 `final` 代码块（`agent.py` 的 system prompt 里已经加上了）；OpenAI 指南把「调用特定输出类型的 final-output tool」列为退出条件，是同一思路。
- 对关键副作用做外部校验：读回文件比对，不信模型的文字。E4 里三个 `budget.txt` 都不存在，就是读回检查抓到的。

### 4.2 强制上限：`max_steps` / `max_turns` / `max_iterations`

为什么必须有上限，Anthropic 的说法是 agent 通常在任务完成时终止，但也会加最大迭代次数等停止条件来保持控制（《Building effective agents》，2024-12-19）；Google ADK 的 `LoopAgent` 文档说得更重：

> Crucially, the LoopAgent itself does not inherently decide when to stop looping. You must implement a termination mechanism to prevent infinite loops.

各家的参数与默认值如下（文档与源码均截至 2026-12）：

| 框架 | 参数 | 默认 | 触顶表现 |
|---|---|---|---|
| OpenAI Agents SDK | `max_turns` | 10（源码 `run_config.py` 的 `DEFAULT_MAX_TURNS = 10`） | 抛 `MaxTurnsExceeded`；传 `None` 可关闭；可配 `"max_turns"` error handler 返回兜底输出 |
| Claude Agent SDK | `max_turns` / `maxTurns` | 不设上限 | 返回 `ResultMessage`，subtype 为 `error_max_turns`，没有最终回复 |
| Claude SDK tool runner | `max_iterations` | 不设则不限制 | 停止迭代 |
| Google ADK `LoopAgent` | `max_iterations` | `None`（只能靠子代理 escalate 停） | 停止迭代，文档未把它定义为错误 |
| LangGraph | `recursion_limit` | 1.1.4 起默认为 10,007 个 super-step | 抛 `GraphRecursionError` |

来源：OpenAI Agents SDK《Running agents》与 `run_config.py`、Claude Agent SDK《How the agent loop works》、Anthropic《Tool runner》、Google ADK《Loop template workflow agent》、LangGraph《Graph API overview》（<https://docs.langchain.com/oss/python/langgraph/graph-api>）。

三个容易踩的坑：

1. **触顶不是完成，是异常终止。** 但各家处理不一样：OpenAI 和 LangGraph 抛异常，Claude 返回错误结果，ADK 只是停下。我们的 `run()` 用 `status` 枚举区分，是设计取舍，不是说所有框架都会报错。
2. **给最后一轮留位置。** Claude 文档写明，turn 计数要「Count each turn with tool calls, plus one for the final text-only response」，少了这一轮会以 `error_max_turns` 结束且没有最终回复。上限卡得刚好，任务可能连收尾的话都来不及说。
3. **触顶时副作用可能已经发生。** OpenAI Agents SDK 文档专门提醒：

    > A single model turn can request several tools. The tools can finish even if the agent runs out of turns before it can answer. Check which actions already took place before you retry. For example, a tool might have sent an email even though the agent never confirmed it.

**实验 E2：`max_steps=2` 砍断正常任务。** 还是 E1 的任务，上限砍到 2：

```text
  [轮 1] finish=stop     in=  409 out=  23 (思考 0) 1.6s
         → read_file({"path": "notes.txt"}) => '项目：agent-from-scratch\n预算：128 元\n已用：96 元\n剩余：32 元\n'
  [轮 2] finish=stop     in=  465 out=  34 (思考 0) 2.5s
         → write_file({"path": "budget.txt", "content": "剩余：32 元"}) => '已写入 7 个字符到 budget.txt'
  结果: 状态=达到步数上限 | 步数=2 | 累计 in=874 out=57 | 耗时 4.09s | list_cost=0.000109
  最终答案: None
  磁盘上的 budget.txt: '剩余：32 元'
```

`status=达到步数上限`，没有最终答案，但 `budget.txt` 已经留在磁盘上——读回确认和最终回答都没来得及做。触顶时要做的两件事都在这张输出里：保留现场（列出已执行的两次工具调用），别自动重试（先确认副作用）。

这里有一个实测纠正的预期：动手前我们以为 `max_steps=2` 大概只够一次工具调用，实际执行了**两次**（读、写）。因为工具在执行模型调用输出的同一轮里就被执行了，不需要等到下一轮。

### 4.3 截断：`max_tokens`、`finish_reason=length` 与上下文超限

DeepSeek 的 API 文档写得很明确：

> Also note that the message content may be partially cut off if `finish_reason="length"`, which indicates the generation exceeded `max_tokens` or the conversation exceeded the max context length.
>
> —— DeepSeek《Chat Completions API》，<https://api-docs.deepseek.com/api/create-chat-completion>

注意它有两个原因：超过 `max_tokens`，或者对话超过最大上下文长度。Anthropic 把这两者拆成了不同的 stop reason：`max_tokens` 对应「The response reached your `max_tokens` limit」，`model_context_window_exceeded` 对应「The response filled the model's context window」，后者按截断处理；另有一个 `pause_turn`，表示「A server-tool loop reached its iteration limit」——这是 Anthropic 服务端工具循环的上限，不是客户端循环的 `max_steps`，别混在一起（《Stop reasons and fallback》，截至 2026-12 的文档）。

截断在 agent loop 里的危险在于它和「完成」长得太像。回看第 2 篇的 `run()`：

```python
m = re.search(r"```tool\s*(.*?)\s*```", content, re.S)
if not m:
    ...
    return content.strip(), messages             # 没有工具块 = 结束
try:
    call = json.loads(m.group(1))
except json.JSONDecodeError:
    return content.strip(), messages             # 坏 JSON 也当答案
```

它不看 `finish_reason`，只看内容里有没有完整的 `tool` 块。`max_tokens` 太小的时候，`content` 会在 JSON 中途被切断：正则找不到闭合的代码块，走「没有工具块 = 结束」；或者找到了不完整的块，`json.loads` 失败，走「坏 JSON 也当答案」。两条路都把半截输出当成了最终答案。

**实验 E3：`max_tokens` 取 25 / 60 / 120，关思考 / 开思考各跑一次。** 任务让模型用 `write_file` 把四句诗重复二十遍写进 `long.txt`，每档 `max_steps=1`。

| max_tokens | 思考 | finish | status | out | reasoning | content 字符 | 直接解析的结果 |
|---|---|---|---|---|---|---|---|
| 25 | 关 | length | 被截断 | 25 | 0 | 78 | 半截 JSON / 解析失败 |
| 25 | 开 | length | 被截断 | 25 | 25 | 0 | 空字符串 → 当最终答案（误报完成） |
| 60 | 关 | length | 被截断 | 60 | 0 | 122 | 半截 JSON / 解析失败 |
| 60 | 开 | length | 被截断 | 60 | 66 | 0 | 空字符串 → 当最终答案（误报完成） |
| 120 | 关 | length | 被截断 | 120 | 0 | 198 | 半截 JSON / 解析失败 |
| 120 | 开 | length | 被截断 | 120 | 122 | 0 | 空字符串 → 当最终答案（误报完成） |

关思考时 `content` 是断在 `tool` 块里的半截 JSON，比如 25 档的开头是 `tool` 围栏加半句 `{"name": "write_file", ...`，没有收尾。开思考时 `content` 是 0 字符：reasoning 先把 completion 配额吃完了。`reasoning_tokens` 这一列会波动，notebook 重跑同一个实验得到的是 27 / 61 / 126；`reasoning_tokens` 略大于 `completion_tokens`（66 vs 60、122 vs 120）是端点返回的字段值，照实记录。

六档全部 `finish_reason=length`，先看 `finish_reason` 的 `run()` 全部判「被截断」。如果不看它直接解析，关思考会返回半截 JSON，开思考会返回空字符串，任务没做却显示「完成」。

所以我们的设计规则只有一条：**先看 `finish_reason`，再解析内容**；`length` 直接进「被截断」，不进入解析流程。这是实现选择，不是外部规范，但它堵住了上面那条错误路径。

### 4.4 重复调用与无进展

模型反复调同一个工具、给同样的参数，是文献里点名过的现象。

- AgentBench（Liu et al., 2023，ICLR 2024）把 Task Limit Exceeded 定义为「达到预定的最大交互轮数，或开始连续多轮重复生成」（<https://arxiv.org/abs/2308.03688>）。
- ReAct 的错误分析里专门提到一种模式：「the model repetitively generates the previous thoughts and actions」（<https://arxiv.org/abs/2210.03629>）。
- MAST 的 step repetition（FM-1.3，15.7%）同样是多智能体样本里的比例，不能当作单 agent 的发生率。

要说清楚的是：Anthropic 和 OpenAI 的文档里没有找到「应当检测重复调用」的明确建议，也没有给出阈值或算法。下面是我们的设计，属于观点部分。

`agent.py` 的做法很小：每步把 `(name, arguments)` 序列化成排序后的 JSON，取 MD5 当指纹；连续 `repeat_limit`（默认 3）次指纹相同，判「无进展」，第 N 次调用不再执行。阈值取保守值，宁可停在可解释的地方。

**实验 E5：任务读 `secret.txt` 里的口令写进 `code.txt`，但 `secret.txt` 不存在。** 每次 `read_file` 都返回一条「工具执行出错：FileNotFoundError: ...」文本，循环按第 2 篇的设计继续。`max_steps=6`。

三组结果：

- **A. 普通任务，`repeat_limit=3`**：模型连续读了两次同一个文件，第 3 轮放弃并给出诚实回答（`状态=完成 | 步数=3 | 累计 in=1332 out=90 | 耗时 7.04s`）。更早一次运行里它第 2 轮换成了 `./secret.txt` 再试；notebook 重跑这次只读了一次就放弃。任务没完成，但循环报「完成」。
- **B. 关掉重复检测（`repeat_limit=0`）**：只读了一次就放弃，2 步，`in=835 out=59`。普通任务里模型并不倾向于死循环。
- **C. 任务明确要求失败后用同一路径重试**：

```text
  [轮 1] finish=stop     in=  421 out=  23 (思考 0) 2.1s
         → read_file({"path": "secret.txt"}) => '工具执行出错：FileNotFoundError: ...'
  [轮 2] finish=stop     in=  474 out=  23 (思考 0) 2.0s
         → read_file({"path": "secret.txt"}) => '工具执行出错：FileNotFoundError: ...'
  [轮 3] finish=stop     in=  527 out=  23 (思考 0) 1.9s
         连续 3 次相同调用：read_file({'path': 'secret.txt'})
  结果: 状态=无进展 | 步数=3 | 累计 in=1422 out=69 | 耗时 6.07s | list_cost=0.000142
  已执行的工具: [(1, 'read_file', {'path': 'secret.txt'}), (2, 'read_file', {'path': 'secret.txt'})]
```

第 3 次相同调用触发「无进展」，调用本身没有执行——已执行的只有两次。notebook 重跑结果一致（无进展，3 步，in=1422 out=69）。

结论要按实测的边界写：普通任务里模型会换路径或者放弃，只有任务明确要求「同路径重试」时才连续出现了 3 次相同调用。重复检测是一道兜底，不是一个每次都会响的警报。

### 4.5 预算与上下文上限

Claude Agent SDK 有 `max_budget_usd`（默认不设），触顶返回 `error_max_budget_usd`，并且提醒扣费是在模型响应到达之后才算：

> The response that reaches the cap still completes and counts toward `total_cost_usd`. Spend can therefore pass the cap by up to the cost of that one response...
>
> —— Anthropic《How the agent loop works》，截至 2026-12 的文档

我们的对应设计是按 token 设 `budget_tokens`，在每次调用**之前**检查累计的 `prompt_tokens + completion_tokens`。既然检查在前，最后一条回复的成本就会让总量越过预算，和 Claude 文档说的情况一样。

**实验 E6：`budget_tokens=900`，跑 E1 的任务。**

```text
  [轮 1] finish=stop     in=  409 out=  23 (思考 0) 2.2s
         → read_file({"path": "notes.txt"}) => ...
  [轮 2] finish=stop     in=  465 out=  34 (思考 0) 2.0s
         → write_file({"path": "budget.txt", "content": "剩余：32 元"}) => '已写入 7 个字符到 budget.txt'
  结果: 状态=预算超限 | 步数=2 | 累计 in=874 out=57 | 耗时 4.15s | list_cost=0.000090
  累计 token: 931 （预算 900，超出 31 ）
  最终答案: None
  budget.txt 是否存在: True
```

第 2 轮结束时累计 931 token，超出 31；第 3 轮调用前的检查返回「预算超限」，没有发出第 3 次请求。`budget.txt` 已经留下，和 E2 一样，触顶时副作用已经发生。notebook 重跑也是 931 token；另一次运行第 2 轮措辞不同，是 959 token（超出 59），说明 `out` 和超出量会波动。预算是近似刹车，要留出一条回复的余量——具体留多少，看你的单次 `max_tokens`。

上下文是另一种「上限」，而且它不只是成本问题。Claude Agent SDK 文档说会话内的 context window 不重置：

> The context window is the total amount of information available to Claude during a session. It does not reset between turns within a session. Everything accumulates: the system prompt, tool definitions, conversation history, tool inputs, and tool outputs.

变长以后会怎样，Anthropic 的措辞很克制：

> These factors create a performance gradient rather than a hard cliff: models remain highly capable at longer contexts but may show reduced precision for information retrieval and long-range reasoning compared to their performance on shorter contexts.
>
> —— Anthropic《Effective context engineering for AI agents》，2025-09-29

Chroma 的评测（2025-07-14，18 个模型）看到的是「nonuniform performance with increasing input length」——会退化，但各模型退化的方式不一样（<https://www.trychroma.com/research/context-rot>）。Lost in the Middle（Liu et al., 2023，TACL）发现相关信息放在长上下文中部时表现明显下降（<https://arxiv.org/abs/2307.03172>）。AgentBench 则把 Context Limit Exceeded 列为结束原因之一：交互历史超过模型最大上下文长度，跑不下去了。

所以别写「超过 N token 就一定崩」——原文是渐变，不是悬崖。但要把上下文当有限资源管理。Anthropic 给了四种对策：compaction（压缩旧历史）、structured note-taking（把关键信息写成笔记）、sub-agent architectures（派子代理去读，只带回结论），以及清理旧的工具结果（tool result clearing）。Claude Agent SDK 在接近自动压缩阈值时会自动 compact。这些展开是下一章的事，本篇只要求你知道：循环不能无限跑，除了会先把预算烧完，还有上下文变长这一层。

### 4.6 异常与人工中断

工具报错在第 2 篇已经定过调子：`ToolBox.call` 把 `FileNotFoundError` 之类的异常变成「工具执行出错：...」文本回灌，循环继续。好处是模型有机会自己改路径或换策略，代价是可能反复重试同一个错误——这正是 4.4 要兜底的情况。

模型或网络层的异常则是另一回事。E5 探测时真的撞上过一次：

```text
  结果: 状态=出错 | 步数=2 | 累计 in=895 out=46 | 耗时 5.27s | list_cost=0.000087 | 错误=ConnectError: [Errno 54] Connection reset by peer
```

第 1、2 轮的 `read_file` 已执行，第 3 轮请求被对端重置，`run()` 捕获后返回「出错」，没有继续重试。本篇只有这一次网络异常，但足以说明「出错」不是纸面状态，也说明批量实验必须设重试上限。

人工中断不必等出事才加。Anthropic 说 agent 可以在检查点或遇到阻塞时停下来等人工反馈（《Building effective agents》）；Claude Agent SDK 用权限模式与 `canUseTool` 回调在工具执行前拦一道；OpenAI 指南说失败时 agent 可以停下，把控制权交回用户。这些机制的共同点是：在「模型说要调工具」和「工具真的执行」之间留一个可以插入人的位置，尤其是写文件、发邮件、扣款这类不可撤销的副作用。

## 五、消息历史与上下文增长

循环的账单写在 `messages` 里。**实验 E1** 跑的是正常任务，4 步完成：

```text
  [轮 1] finish=stop     in=  409 out=  23 (思考 0) 1.4s
         → read_file({"path": "notes.txt"}) => '项目：agent-from-scratch\n预算：128 元\n已用：96 元\n剩余：32 元\n'
  [轮 2] finish=stop     in=  465 out=  34 (思考 0) 1.4s
         → write_file({"path": "budget.txt", "content": "剩余：32 元"}) => '已写入 7 个字符到 budget.txt'
  [轮 3] finish=stop     in=  515 out=  24 (思考 0) 1.3s
         → read_file({"path": "budget.txt"}) => '剩余：32 元'
  [轮 4] finish=stop     in=  550 out=  23 (思考 0) 1.9s
  结果: 状态=完成 | 步数=4 | 累计 in=1939 out=104 | 耗时 6.03s | list_cost=0.000165
  每轮 prompt_tokens: [409, 465, 515, 550]
```

四轮的 `prompt_tokens` 是 409 → 465 → 515 → 550。每一次调用都把整段历史重新发了一遍：第 1 轮只有 system 和用户任务，第 2 轮多了 assistant 的 `tool` 块和一条工具结果，第 3 轮再多两条。结束时 `messages` 有 9 条（1 system + 1 user + 3 组 assistant/工具结果 + 1 条 `final`）；notebook 里重跑，四个 `prompt_tokens` 完全一致，累计 in=1939，耗时 7.89s、list_cost=0.000203。

累计输入 1939 token 已经是最后一轮输入（550）的 3.5 倍。这个增长不是线性的：每轮新增的工具结果会被之后每一轮重复携带，所以开销近似加速上涨。具体曲线取决于每轮新增多少内容，这里只给这一次实测的数字，不推公式。`list_cost` 是端点响应里的字段，响应没有标币种，这里也不替它写「美元」。

Anthropic 描述的机制一样：「An agent running in a loop generates more and more data that could be relevant for the next turn of inference, and this information must be cyclically refined.」他们同时指出，随着上下文里的 token 数增加，模型准确召回其中信息的能力会下降。这就是「循环不能无限跑」的第二个理由。

## 六、把循环写对：检查清单

1. **终止状态用枚举**，不要用 `bool`，也不要把「拿到文本」当完成。我们用了七个：完成 / 达到步数上限 / 被截断 / 解析失败 / 无进展 / 预算超限 / 出错。
2. **每轮记录** `finish_reason`、`prompt_tokens`、`completion_tokens`、耗时。这些字段在 `steps_log` 里，算账和复盘都靠它。
3. **先检查 `finish_reason` 再解析**：`length` 直接记「被截断」，不进解析。E3 里六档截断，关思考是半截 JSON、开思考是空字符串，两种都会被旧的判定误报成完成。
4. **`max_steps` 和 token 预算都要有**，而且上限要给最后一条纯文本回复留位置。E2 的 `max_steps=2` 连读回确认都没轮到。
5. **触顶时保留现场**：列出已执行的工具调用与副作用，不自动重试。E2 和 E6 都留下了 `budget.txt`。
6. **「没有工具调用 = 完成」要有第二道保险**：显式 `final` 标记，或者对关键副作用读回校验。E4 三次「完成」都没有文件。
7. **拒绝「坏 JSON 也当答案」**：解析失败记「解析失败」或「被截断」，不是「完成」。
8. **为重复调用留检测口**：按 `(name, arguments)` 做指纹，连续 N 次相同就停。阈值是保守取值；E5 里只有任务明确要求重试时才触发。
9. **上下文要有后手**：清理旧工具结果、压缩历史、写笔记或交给子代理，下一篇展开。

## 七、留给后续章节

| 主题 | 为什么不在本篇展开 |
|---|---|
| 上下文工程（压缩、清理、笔记、子代理） | 机制多，值得单独一章；本篇只解释「为什么会涨」和一句对策 |
| 记忆与跨会话状态 | 属于长期状态，不是单次循环的终止问题 |
| 多智能体 / handoff | 循环的嵌套与编排，超出「最小 agent loop」的范围 |
| 原生 function calling（`tools` 参数） | 第 2 篇已做过协议对照 |

## 参考来源

外部来源均在 2026-12-18（UTC+8）打开核对；在线文档标注的是当时的版本。

- Anthropic《Building effective agents》，2024-12-19，<https://www.anthropic.com/research/building-effective-agents>
- Anthropic《Effective context engineering for AI agents》，2025-09-29，<https://www.anthropic.com/research/effective-context-engineering-for-ai-agents>
- Anthropic《How the agent loop works》（Claude Agent SDK 文档），截至 2026-12，<https://code.claude.com/docs/en/agent-sdk/agent-loop>
- Anthropic《Stop reasons and fallback》，截至 2026-12，<https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons>
- Anthropic《Tool runner (SDK)》，截至 2026-12，<https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-runner>
- OpenAI《A practical guide to building agents》，2025-04，<https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf>
- OpenAI Agents SDK《Running agents》，截至 2026-12，<https://openai.github.io/openai-agents-python/running_agents/>
- openai/openai-agents-python `src/agents/run_config.py`（`DEFAULT_MAX_TURNS = 10`），<https://github.com/openai/openai-agents-python/blob/main/src/agents/run_config.py#L45>
- DeepSeek《Chat Completions API》，<https://api-docs.deepseek.com/api/create-chat-completion>
- Google ADK《Loop template workflow agent》，截至 2026-12，<https://adk.dev/agents/workflow-agents/loop-agents/>
- LangChain / LangGraph《Graph API overview》，截至 2026-12，<https://docs.langchain.com/oss/python/langgraph/graph-api>
- Simon Willison《I think "agent" may finally have a widely enough agreed upon definition to be useful jargon now》，2025-09-18，<https://simonwillison.net/2025/Sep/18/agents/>
- Yao et al.《ReAct: Synergizing Reasoning and Acting in Language Models》，arXiv:2210.03629，ICLR 2023，<https://arxiv.org/abs/2210.03629>
- Shinn et al.《Reflexion: Language Agents with Verbal Reinforcement Learning》，arXiv:2303.11366，2023，<https://arxiv.org/abs/2303.11366>
- Schick et al.《Toolformer: Language Models Can Teach Themselves to Use Tools》，arXiv:2302.04761，2023，<https://arxiv.org/abs/2302.04761>
- Xu et al.《ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models》，arXiv:2305.18323，2023，<https://arxiv.org/abs/2305.18323>
- Liu et al.《AgentBench: Evaluating LLMs as Agents》，arXiv:2308.03688，ICLR 2024，<https://arxiv.org/abs/2308.03688>
- Cemri et al.《Why Do Multi-Agent LLM Systems Fail?》（MAST），arXiv:2503.13657，NeurIPS 2025 D&B，<https://arxiv.org/abs/2503.13657>
- Chroma Research《Context Rot: How Increasing Input Tokens Impacts LLM Performance》，2025-07-14，<https://www.trychroma.com/research/context-rot>
- Liu et al.《Lost in the Middle: How Language Models Use Long Contexts》，arXiv:2307.03172，TACL 2023，<https://arxiv.org/abs/2307.03172>
