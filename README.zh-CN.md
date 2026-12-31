![暮色中的山间小屋，两侧是独立书房，中间是共用会议室](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">基于 Python 的研究原型，用于观察多个 AI 智能体如何利用各自的 SQLite 记忆共同决策。</p>
<p align="center">
  <a href="https://github.com/meriloop/BrainHouse/actions/workflows/check.yml"><img src="https://github.com/meriloop/BrainHouse/actions/workflows/check.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/meriloop/BrainHouse/releases/latest"><img src="https://img.shields.io/github/v/release/meriloop/BrainHouse?color=e7a450" alt="GitHub release"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-16665b" alt="Python 3.11+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/core-standard%20library-525574" alt="标准库"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-253a3b" alt="MIT license"></a>
</p>

<p align="center"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <strong>简体中文</strong></p>

**BrainHouse 帮你找出多个 AI 智能体在哪一步出了错。** 每个智能体都有独立的 SQLite 记忆库。你可以查看它检索到的事实，对比最初的提议和修改后的答案，并追踪讨论如何走向最终决定。

![Studio 展示智能体的记忆和邀请 12 人的决定](docs/studio.gif)

[观看 36 秒演示](https://cdn.jsdelivr.net/gh/meriloop/BrainHouse@v0.2.0/docs/studio.mp4) · [完整指南](docs/guide.zh-CN.md) · [Studio](docs/studio.md) · [MCP](docs/mcp.md)

## 如何看懂这张图

客服只能接待 **12** 人，服务器最多支持 **25** 人。两个条件都要满足，所以最多能邀请 **12** 人。上方动画展示了离线规则给出的正确答案。下图是本地模型处理同一问题时的真实回放。

![客服检索到上限为 12，却把提议改成了 14。最终决定超出上限 2 人。](docs/recorded-decision.png)

| 看哪里 | 发生了什么 |
| --- | --- |
| 左侧 **Memory** | 每个圆圈是当前智能体的一条记录。点击 **#1 Capacity** 可以看到人员安排和 **12** 人的上限。金色边框标出检索到的记录。连线表示文本相似度，虚线代表较弱的匹配。 |
| 右侧 **Council** | 客服最初提议 **12** 人，在**第 6 步**评审对方提议时首次超出自己的上限，修订后的答案是 **14** 人。服务器团队从 **20** 人改为 **17** 人。 |
| **Decision** | 仲裁者选择了 **14** 人。双方分歧缩小了，但会有两人得不到接待。演示没有发送邀请。 |

图中可以确认客服已检索到正确的记录，因此值得检查评审环节。仅凭图无法判断模型为什么改变答案。当时仲裁者只收到了修订后的提议。[当前版本也会传入实测上限。](docs/experiment.md)

## 离线体验

在仓库根目录使用 Python 3.11 或更高版本运行以下命令。离线演示仅使用标准库，无需 API 密钥或下载模型。

```sh
python -m brainhouse.studio
```

打开 [Studio](http://127.0.0.1:8765)，点击 **Run council**。选择记忆图中的节点查看来源。修改 Support 的上限后再运行一次。

| 客服上限 | 服务器上限 | 规则决策 |
| ---: | ---: | ---: |
| 12 | 25 | 12 人 |
| 40 | 25 | 25 人 |

点击 **Play example**，然后选择 **First excess** 查看第 6 步。点击 **Measured limits** 中的 **Support 12**，对照原始记录检查答案。**Export JSON** 保存时间线，**Open JSON** 可在不调用模型的情况下回放。

Studio 使用临时数据库和固定场景。处理自己的任务时，请通过 Python API 指定持久化目录并提供自定义响应函数。

## 连接 MCP 客户端

请使用 Python 3.11 或更高版本从 `main` 安装。0.2.0 安装包尚未包含 MCP。Windows 用户请把 `.venv/bin/python` 换成 `.venv/Scripts/python.exe`。

```sh
git clone https://github.com/meriloop/BrainHouse.git
cd BrainHouse
python -m venv .venv
.venv/bin/python -m pip install ".[mcp]"
```

将以下条目合并到支持本地 **stdio** 服务器的客户端 MCP 配置中。请将两处示例路径替换为绝对路径，并使用仓库外的私有目录存储数据。

```json
{
  "mcpServers": {
    "brainhouse": {
      "command": "/example/BrainHouse/.venv/bin/python",
      "args": ["-m", "brainhouse.mcp_server", "--root", "/example/brainhouse-data", "--agent", "planner"]
    }
  }
}
```

重启客户端后，请它使用 `support=12` 和 `servers=25` 调用 `run_pilot`。离线演示使用临时记忆，预期结果为 **Invite 12 users.** 使用 `recall` 搜索指定智能体的持久记忆。如需启用 `remember`，请在 `args` 末尾添加 `--allow-write`。[示例与隐私说明](docs/mcp.md)

## 使用 Python 库

在仓库根目录安装 `python -m pip install .`。

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("support")) as agent:
    agent.learn("Pilot capacity: 12")

with Agent(house.apartment("support")) as agent:
    hits = agent.recall("Pilot capacity", reinforce=False)
    print(hits[0]["text"])  # Pilot capacity: 12
```

使用相同的目录和智能体 ID 即可重新打开记忆。常规检索只会查询该智能体的文件。拥有文件系统权限的代码仍可读取其他文件。请使用虚构数据，并在分享前检查提案。

## 讨论有什么作用？

在[离线对比实验](docs/experiment.md)中，单个规划器和双智能体小组都正确解决了全部八个案例。每个案例中，小组调用响应函数七次，单个规划器只调用一次。可以用这个实验研究额外开销以及缺失信息对结果的影响。

[安装与模型接入](docs/guide.zh-CN.md) · [记忆与检索](docs/storage.md) · [讨论 API](docs/council.md) · [参与开发](CONTRIBUTING.md) · [MIT](LICENSE)
