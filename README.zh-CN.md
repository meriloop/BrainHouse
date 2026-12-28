![暮色中的山间小屋，两侧是独立书房，中间是共用会议室](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">基于 Python 的研究原型，用于观察多个 AI 智能体如何利用各自的 SQLite 记忆共同决策。</p>
<p align="center"><samp>0.2.0 &nbsp; / &nbsp; Python 3.11+ &nbsp; / &nbsp; 仅依赖标准库 &nbsp; / &nbsp; MIT</samp></p>

<p align="center"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <strong>简体中文</strong></p>

试用计划可以邀请多少人？客服团队知道能接待多少人，服务器团队知道系统的承载上限。两个智能体分别在 SQLite 中保存自己的数据，各自提出人数建议，互相评审后修订方案，最后由仲裁者作出决定。

![Studio 展示智能体的记忆和邀请 12 人的决定](docs/studio.gif)

[观看 36 秒演示](https://cdn.jsdelivr.net/gh/meriloop/BrainHouse@v0.2.0/docs/studio.mp4) · [完整指南](docs/guide.zh-CN.md) · [Studio](docs/studio.md) · [MCP](docs/mcp.md)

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

点击 **Play example** 可回放一次本地模型的讨论。上限为 12 人，模型却建议邀请 14 人。沿时间线查看数字在哪一步发生了变化。**Export JSON** 保存公开记录，**Open JSON** 可在不调用模型的情况下回放。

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
