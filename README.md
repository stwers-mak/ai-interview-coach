# 追问 · AI 面试训练室

> 真正的面试，不是背答案，是接得住追问。

「追问」是一个本地优先的 AI 面试训练项目：贴入目标岗位 JD 和真实经历，系统先梳理能力点与证据缺口，再顺着你的回答继续追问；结束时不只给一句评价，而是把四个维度的反馈、原话依据和下一步建议一起还给你。

技术栈：Python 3.11 · FastAPI · LangGraph · SQLite · 原生 JavaScript（无前端构建步骤）

![首页（桌面）](docs/screenshots/final-home-desktop.png)

| 面试室 · 即时追问 | 四维复盘 |
| --- | --- |
| ![面试室追问](docs/screenshots/final-room-followup-desktop.png) | ![复盘首页](docs/screenshots/final-report-desktop.png) |

| 面试室 · 回答提示 | 复盘 · 为什么这样问 |
| --- | --- |
| ![面试室](docs/screenshots/final-room-desktop.png) | ![复盘路径](docs/screenshots/final-report-path-desktop.png) |

## 它有什么不同

- **顺着回答追问，而不是读题单。** 每次只抓最影响可信度的一个证据缺口，同一道主问题最多追问一层；答得具体就换能力点，答不出来就自然收束，不无休止追问。
- **证据决定覆盖，不是答得多就算会。** 只有可核对的个人动作、取舍、结果或适用边界才会被记为积极证据；空泛表态、重复回答或单纯客套不会把能力状态顶上去。
- **不会的题不硬扣分。** 对明确说明“不会 / 不是我做的 / 目前没验证过”或只报了边界、还没展开做法的回答，系统标记为「本轮未评分」，不计入低分、不算能力短板、不强行追问。复盘会保留诚实边界，并给出明确标注为通用示例的参考答法，而不是替用户编造经历。
- **模型给建议，代码守边界。** LangGraph 负责岗位分析、策略规划、面试官、评估官、复盘教练等结构化任务；覆盖状态、追问次数、调用预算、决策校验和证据账本由代码维护。
- **两种模式可切换。** 无网络、无 key 也能用内置确定性离线引擎完整走通；在本机 `.env` 填入自己的 DeepSeek API key 后可切换真实模型。
- **本地优先。** 对话、工单式的证据与复盘保存在本机 SQLite；支持流式对话、刷新续接、Markdown 复制和浏览器打印 / 存 PDF。

### 不会时的复盘长什么样

![不会不扣分与通用参考答法](docs/screenshots/nonanswer-report-reference-desktop.png)

## 三个段落

1. **准备台**：填写目标岗位 JD 与经历 / 简历要点，或先载入三份完全虚构的校招示例材料试手。
2. **面试室**：开始自适应面试。每轮先保存原始回答，再由后端完成证据抽取、策略提案、规则校验，前台只展示「为什么问」、追问依据和回答提示，不在过程中弹分数或隐藏评分。
3. **复盘**：给出四维训练反馈、提问路径（聊了哪些能力点、哪些细节还值得补、每次为什么这样问）、逐题原话与更好的表达、以及少量优先改进动作。

手机端（390px 宽）也能查看面试室与复盘：

| 首页 | 面试室 | 复盘 |
| --- | --- | --- |
| ![手机首页](docs/screenshots/final-home-mobile.png) | ![手机面试室](docs/screenshots/final-room-mobile.png) | ![手机复盘](docs/screenshots/final-report-mobile.png) |

## 快速开始

环境：Windows 10/11、Python 3.11（`py -3.11` 可用）。

```powershell
git clone https://github.com/stwers-mak/ai-interview-coach.git
cd ai-interview-coach
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\start.ps1
```

打开 <http://127.0.0.1:8020>。默认 `.env` 是离线 `stub` 模式，不消耗 API；FastAPI 文档在 `/docs`。

也可以不用脚本：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8020
```

### 切换真实模型

编辑本机 `.env`（该文件已在 `.gitignore` 中）：

```dotenv
LLM_MODE=real
LLM_API_KEY=你的本机 DeepSeek API key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

重启服务生效。密钥只在本机读取，不进入前端、接口响应或复盘报告。真实模型会产生 API 费用；`.env.example` 默认离线，切勿提交 `.env`。

主要环境变量：

| 变量 | 默认（模板） | 说明 |
| --- | --- | --- |
| `LLM_MODE` | `stub` | `stub` 强制离线；`real` / `auto` 在有 key 时调用真实模型 |
| `LLM_API_KEY` | 空 | 只放在本机 `.env`；未填时即使写 `real` 也会降级并明确标注 |
| `LLM_MODEL` | `deepseek-chat` | OpenAI 兼容模型名 |
| `INTERVIEW_PIPELINE` | `adaptive`（模板） | `adaptive` 为证据账本 + 策略规划 + 规则守卫；`classic` 为旧逐题评估流程。代码在变量未设置时回退 `classic` |
| `INTERVIEW_DB_PATH` | `data/interview.db` | 本地 SQLite 路径 |
| `DAILY_LLM_LIMIT` | `120` | 本机每日真实模型调用软上限 |
| `MAX_SESSION_LLM_CALLS` | `40` | 单场模型调用总预算 |
| `SOFT_SESSION_LLM_CALLS` | `30` | 单场预算软提醒阈值 |

## 工程结构

```text
app/                 FastAPI 入口、配置、数据库、模型客户端
  agents/            LangGraph 自适应流水线与各角色节点
  adaptive.py        证据账本、策略校验、覆盖状态等纯逻辑
  adaptive_runtime.py 状态装订、技能 / 追问 / 预算守卫
  guardrails.py      策略过滤与输出边界
  llm.py             离线规则引擎与真实模型调用、确定性降级
web/                 原生 HTML/CSS/JS 单页应用（准备台 / 面试室 / 复盘）
tests/               pytest：API、自适应、非回答、规则、可靠性回归
benchmarks/          可选的真实 / 离线自适应门槛脚本
scripts/real_smoke.py  HTTP 全流程冒烟（会调用当前配置的模型）
docs/showcase/        本项目自包含案例展示页及其可编辑源文件
docs/screenshots/     少量实机截图
requirements.txt / pytest.ini / .env.example / start.ps1
```

核心链路：`原始回答 → 证据入账 → 策略提案 → 规则守卫 → 追问 / 换能力点 / 收束 → 复盘`。

- 证据抽取只接收原话里可回查的引用，并区分积极证据、笼统回答、非回答与边界声明。
- 规划器可以提出追问、换方向、继续下一能力点或进入复盘；是否允许执行由代码侧守卫按状态与预算裁决。
- 真实模型单步失败、超时或输出不合格时会记录并确定性降级或安全跳过，不把失败当作候选人低分。
- SSE 推送聊天与流水线事件；回放通过事件序号续接，前端有低频轮询兜底。
- 页面没有外部字体、图标 CDN 或第三方统计脚本。

## 测试与冒烟

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
.\.venv\Scripts\python.exe scripts\real_smoke.py --base-url http://127.0.0.1:8020
```

测试覆盖 API 全流程、提前结束、自适应证据与守卫纯函数、预算边界、模型失败降级、规则脱敏与文本边界；非回答测试验证不会的题不计分、不记入能力短板、不泄漏为开放追问，且全未评分报告不会生成个人化改进。实机 QA 曾用 Edge CDP 在 1440×900 与 390×844 检查首页、面试室和复盘；最终截图见 `docs/screenshots/final-*.png`。

> `scripts/real_smoke.py` 使用当前配置的模型，真实模式会消耗 API 配额。`data/`、`.env`、本地录屏、原始 QA 脚本和临时报告不会进入仓库。

## 本地案例展示页

`docs/showcase/index.html` 是可直接双击打开的自包含展示页（图片已内联，无外部依赖）。要改版，编辑 `template.html` 与 `assets/`，再运行：

```powershell
python docs\showcase\build_showcase.py
```

预览图：`docs/showcase/预览-桌面端.png`、`docs/showcase/预览-手机端.png`（仅本地保留）。

## 边界说明

- **全部示例为虚构材料**：示例岗位、公司、候选人、项目、回答与分数只用于演示；截图中的页面来自本地演示库。
- **评分只是训练反馈**：四维分数用于提示下一步练习方向，不代表录用概率，也不替代真实面试官的判断。
- **离线引擎不是真实模型**：`stub` 适合验证流程与自动化测试，不代表真实模型上限；真实模型也会受材料质量、回答与模型能力影响。
- **安全边界**：当前是本地单机应用，没有多租户鉴权、公网暴露防护或生产监控，不应直接对公网无认证部署。
- **本地数据**：真实对话保存在本机 SQLite，模型调用只发送对话所需文本到配置的模型服务；使用真实模型前请自行确认数据与隐私要求。

## 许可

本项目采用 [MIT License](LICENSE)。转载请注明或保留原始版权声明。
