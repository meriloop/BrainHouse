![暮色中的山间小屋，两侧是独立书房，中间是共用会议室](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">每个智能体用独立的 SQLite 数据库保存记忆，需要决策时再一起讨论。</p>
<p align="center"><samp>0.2.0 &nbsp; / &nbsp; Python 3.11+ &nbsp; / &nbsp; 仅依赖标准库 &nbsp; / &nbsp; MIT</samp></p>

<p align="center"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <strong>简体中文</strong></p>

## BrainHouse 能做什么

BrainHouse 是一个 Python 库，用于研究多个智能体如何利用各自的记忆共同决策。Studio 通过一个固定示例展示从检索事实到得出结论的过程。使用 Python API 可以自定义任务、接入模型并持久保存记忆。

**试用计划可以邀请多少人？** 客服可以接待 12 人，服务器可以承载 25 人。决策需要同时满足两个上限。修改一条事实，重新运行讨论，再检查哪条记录决定了新的结果。

[观看 36 秒演示](docs/studio.mp4) · [英文操作指南](docs/studio.md)

[快速开始](#快速开始) · [通过 Basalt 连接本地模型](#通过-basalt-连接本地模型) · [可选的云端模型](#可选的云端模型) · [本地语义检索](#本地语义检索) · [本地记忆](#本地记忆) · [常见问题](#常见问题)

## 快速开始

安装 Python 3.11 或更高版本。克隆仓库或解压源码后，在包含 `pyproject.toml` 的目录打开终端。离线演示只用标准库，无需安装依赖或提供 API 密钥。如果系统使用 `python3` 或 `py`，请在所有示例中替换 `python`。

```sh
python --version
python -m brainhouse.studio
```

打开 [BrainHouse Studio](http://127.0.0.1:8765)，点击 **Run council**。记忆图旁会实时显示提案、互评和修订。切换智能体，选择节点查看来源，再点击决策节点查看检索到的记录。将 Support 的上限从 12 调到 40，重新运行，最终名额将从 12 变为 25。

默认使用本地规则和临时 SQLite 数据库。点击 **Export JSON** 保存记录，使用 **Open JSON** 重新打开。回放不会调用模型。通过[服务器端配置](docs/studio.md#optional-model-mode)可以连接 Basalt 等兼容的本地服务，也可以显式启用云端服务。

点击 **Play example** 查看本地模型在上限为 12 人时建议邀请 14 人的记录。回放无需运行模型或另行下载文件。

**Stop** 中断本轮讨论，提供商仍可能完成已收到的请求。在终端按 **Ctrl+C** 关闭 Studio。

## 安装库

如需在其他项目中导入 BrainHouse，请根据操作系统创建并激活虚拟环境。

**Windows · PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux · Bash**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

在源码目录运行 `python -m pip install .`。构建时可能需要下载工具。如需离线安装，请改为在下载的 wheel 文件所在目录执行以下命令。

```sh
python -m pip install --no-index ./meriloop_brainhouse-0.2.0-py3-none-any.whl
```

## 通过 Basalt 连接本地模型

单独启动 Basalt 并加载模型。服务器必须在 `127.0.0.1` 上通过 HTTP 提供兼容 OpenAI 的 `/v1/chat/completions` 接口，且无需身份验证。记下服务器的**端口号**和**准确的模型 ID**，保持服务运行。在另一个终端激活环境，选择下方一组命令。

**PowerShell 7**

```powershell
pwsh -NoProfile -Command {
    $port = Read-Host "Local model server port"
    $env:BRAINHOUSE_ORIGIN = "http://127.0.0.1:$port"
    $env:BRAINHOUSE_MODEL = Read-Host "Local model ID"
    python -m brainhouse.studio --mode local --port 0
}
```

**Bash**

```bash
(
    read -r -p "Local model server port: " port
    read -r -p "Local model ID: " model
    BRAINHOUSE_ORIGIN="http://127.0.0.1:$port" BRAINHOUSE_MODEL="$model" \
        python -m brainhouse.studio --mode local --port 0
)
```

首次提示时只输入端口号。Studio 会为浏览器另选一个空闲端口。打开 **BrainHouse Studio (local)** 输出的地址，点击 **Run council**。完整一轮会向同一模型发送七次请求。每次回复应包含一个 JSON 对象，例如 `{"count":12}`，数值为 0 到 999 之间的整数。Studio 根据数字生成显示文本。回放不会请求模型。

## 可选的云端模型

为 Studio 进程设置 `BRAINHOUSE_ORIGIN`，值为不含路径和查询参数的 HTTPS 服务地址，并通过 `BRAINHOUSE_MODEL` 指定模型 ID。若需要密钥，通过密钥管理器注入 `BRAINHOUSE_API_KEY`。不要把密钥写入文件、命令、网址或浏览器。运行 `python -m brainhouse.studio --mode cloud --port 0`。每次确认运行后，合成数据和公开数字将发送给提供商，可能产生费用。[连接设置](docs/studio.md#optional-model-mode)。

## 本地语义检索

聊天模型负责生成回复，独立的编码器负责按语义检索。Studio 使用词法检索以保证回放可复现。若要通过 Python API 或检索测试使用语义向量，请在源码目录安装可选依赖。准备可信的本地 Sentence Transformers 模型目录，其中需包含 `modules.json` 和 safetensors 权重。

```sh
python -m pip install ".[semantic]"
```

**PowerShell**

```powershell
$env:BRAINHOUSE_ENCODER_DIR = Read-Host "Local encoder directory"
```

**Bash**

```bash
read -r -p "Local encoder directory: " BRAINHOUSE_ENCODER_DIR
export BRAINHOUSE_ENCODER_DIR
```

在当前终端将 `BRAINHOUSE_ENCODER_DIR` 设为该目录。运行 `python -m brainhouse.retrieval_probe`，比较 `baseline` 和 `candidate`，并检查是否回退到词法检索。编码器从本地文件加载，在 CPU 上运行。[Python 接入示例](docs/storage.md#optional-semantic-search)。

## 离线试用

Alice 知道 Kestrel 的发布日期，Bob 知道 Merlin 的发布日期。他们能从自己的记忆中查到对方保存的日期吗？

在仓库根目录下用 Python 3.11 或更高版本运行以下命令。示例使用临时数据库，无需 API 密钥。

```sh
python -m brainhouse
```

```text
After reopening both databases
Query      Alice   Bob
Kestrel    hit     -
Merlin     -       hit

Council / scripted responses
alice: Limit Tuesday to a pilot.
bob: Keep the full release on Friday.
decision: Pilot Tuesday. Full release Friday.
```

第一部分将数据写入两个 SQLite 文件，关闭并重新打开数据库，然后分别执行两次查询。第二部分用预设回答演示讨论流程。[查看示例源码](brainhouse/__main__.py)。

## 本地记忆

要在其他项目中使用 BrainHouse，请在仓库根目录运行 `python -m pip install .`。每个智能体都有专属目录。重新使用相同的根目录和智能体 ID 即可读取之前的记忆。

示例将数据存入 `data/apartments/alice/brain.db`。不要将此目录提交到 Git。使用 `reinforce=False` 可以在检索时保持记忆权重不变。

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("alice")) as alice:
    alice.learn("Kestrel launches on Tuesday.")

with Agent(house.apartment("alice")) as alice:
    print(alice.recall("Kestrel", reinforce=False)[0]["text"])
    # Kestrel launches on Tuesday.
```

## 共同决策

要处理自己的任务，请将下例中的两个 `Reviewer()` 替换为自定义的 `respond(stage, prompt)` 函数，并向 `run_council` 传入单独的 `arbitrate(stage, prompt)` 函数。两者都返回文本。如果模型保留对话历史，请为每个智能体使用独立会话。

| 阶段 | 信息流向 |
| --- | --- |
| 提案 | 每个智能体收到任务、从自身记忆中检索到的内容和自己的工具输出。 |
| 互评 | 每个智能体依次评估其他智能体的提案。 |
| 修订 | 每位提案者收到自己的原始提案和其他参与者给出的反馈。 |
| 汇总 | 仲裁者收到任务和修订后的提案。每个智能体将本轮讨论记录到自己的数据库中。 |

三个智能体完成一轮讨论需要调用响应函数 **13 次**。[查看英文接口说明和示例](docs/council.md)。

## 修改一条记忆，观察决策如何变化

一次试用可以邀请多少人？客服团队和服务器团队各自保存能支持的用户数量。两个智能体先独立提出名额，再根据对方的限制调整建议。

```sh
python -m brainhouse.pilot
```

```text
Support 12 / Servers 25 -> Invite 12 users.
Support 40 / Servers 25 -> Invite 25 users.
```

这个[示例](brainhouse/pilot.py)只使用 Python 规则，无需调用模型。修改任意一个输入值，就能看到哪一方的容量决定了最终名额。

### 昨天的决定今天还能用吗？

投票结束后，支持团队把人数上限从 12 人下调到 3 人。重新打开两个数据库，用轮次 ID 检查各自保存的决定。示例可离线运行，结束后会删除临时文件。

```python
from tempfile import TemporaryDirectory
from uuid import uuid4
from brainhouse import Agent, House, inspect_round, run_council
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root:
    house = House(root)
    key = uuid4()
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
    ):
        limit = support.learn("Pilot capacity: 12")
        servers.learn("Pilot capacity: 25")
        vote = run_council(
            "Pilot capacity", [support, servers], arbitrate=decide,
            round_id=key, require_current_sources=True,
        )
        print(vote["synthesis"])  # Invite 12 users.
        support.correct_fact(limit, "Pilot capacity: 3")

    with Agent(house.apartment("support")) as a, Agent(house.apartment("servers")) as b:
        report = inspect_round(key, [a, b], include_retrieval=True)
        assert report["same_synthesis"]
        for name, copy in report["participants"].items():
            assert copy["source_count"] == 1
            assert copy["proposal_backend"] == "lexical"
            assert copy["proposal_reinforced"] is True
            print(name, copy["status"])
```

两个智能体保存的决定相同。支持团队的上限已变更，因此状态为 `outdated`。基础设施团队自己的数据仍然有效，因此状态为 `current`。发出邀请前，请重新召集讨论。

如果讨论期间引用的记录发生变化，[来源检查](docs/council.md#changes-during-a-discussion)可能会抛出 `StaleProposal` 异常并中止本轮讨论。每个数据库单独提交，重试前请[检查各份记录](docs/council.md#check-the-copies-before-reusing-a-decision)。

## 衡量效果

请在源码目录运行本节命令，以便访问示例记录和文档。

```sh
python -m brainhouse.experiment
python -m brainhouse.experiment --studio-depth
python -m brainhouse.experiment --changing-limits
python -m brainhouse.experiment --round-lookup
python -m brainhouse.retrieval_probe
python -m brainhouse.retrieval_probe --history
python -m brainhouse.retrieval_probe --history --words
```

在项目根目录运行以下命令，查看示例中的邀请人数如何从 12 变为 14，并预览[同伴建议对比方案](docs/experiment.md#change-only-the-recommended-number)。两个命令均离线运行。第二个命令只准备八个请求，不会发送给模型。

```sh
python -m brainhouse.experiment --compare-arbiters docs/pilot-over-capacity.json
python -m brainhouse.experiment --compare-reviews docs/pilot-over-capacity.json --vary-review
```

用 [`--round-lookup`](docs/experiment.md#asking-about-a-specific-past-round) 检查答案是否来自指定轮次。[Python 示例](docs/council.md#read-a-decision-for-a-known-round) 展示了如何在更正事实后继续查阅原来的决策。

用 `agent.recall(query, kinds=("episode",), reinforce=False)` 查看以往的决策。如果还需要当前事实，请省略 `kinds`。用上面的命令比较两种[历史检索方式](docs/storage.md#retrieving-both-sources)。`--words` 按词频检索，忽略词序。

对比 `accuracy` 和 `joint_accuracy`。后者只统计答案正确且智能体已收到两项当前限额的情况。[检索深度测试](docs/experiment.md#studio-retrieval-depth)展示了 Studio 中每个智能体需要读取多少条记录。

在[基于规则的对照实验](docs/experiment.md)中，四种条件下的八个案例全部答对。智能体小组调用响应函数的次数是单个智能体的七倍。[检索测试](docs/storage.md#reproduce-the-retrieval-probe)展示了词汇检索的局限。要评估语义检索，请安装可选的 `semantic` 依赖并指定本地编码模型。

## 常见问题

- **No module named brainhouse** — 切换到含有 `pyproject.toml` 的目录，或使用同一个 Python 解释器安装 wheel。
- **端口占用** — 运行 `python -m brainhouse.studio --port 0` 并打开终端输出的地址。
- **Model error** — 检查服务器、模型 ID 和 JSON 格式。服务地址不应包含 `/v1`。更改配置后请重启 Studio。

## 适用范围

BrainHouse 是一个实验性 Python 库，适用于可信环境中的小型应用。检索时，系统对单词和相邻词对进行哈希计算，并扫描本地数据库中的记录。它可能漏掉同义表达，也可能返回无关结果。中文等没有空格分词的文本需要额外评估。

**存储兼容性。** 0.2.0 可以直接读取 0.1.0 的数据库。对于使用其他向量格式的早期原型，请使用新目录。

每个智能体只查询自己的数据库文件。拥有文件系统访问权限的代码仍可能读取其他文件，模型也可能在共享提案中透露本地信息。建议用虚构数据进行实验。

[存储机制](docs/storage.md) · [开发指南](CONTRIBUTING.md) · [MIT 许可证](LICENSE)
