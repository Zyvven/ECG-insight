# 从加入仓库到交出第一份成果

[项目首页](README.md) · [进度表](docs/05_项目进度管理/README.md) · [任务卡](docs/03_DSH执行任务书/README.md) · [归档索引](docs/06_成果与验收/README.md)

## 第一次加入

先在 GitHub 接受仓库邀请。根据组内已确定的角色阅读对应任务。电脑上还没有本项目时，在准备存放项目的目录执行：

```powershell
git clone https://github.com/Zyvven/ECG-insight.git
Set-Location ECG-insight
git status
```

已经克隆过的成员直接打开原目录。先检查本地改动，有未保存的工作就先处理好，再切换分支。

| 角色 | 初次创建分支，只执行自己的一行 | 主要负责 |
|---|---|---|
| A | `git switch -c feat/data-model` | 数据、训练、预测函数 |
| B | `git switch -c feat/web` | 页面、本地接口、演示 |
| C | `git switch -c feat/evaluation` | 评估、测试、整合 |

如果分支已存在，去掉 `-c` 切换即可。首批分支都从最新 main 建立。后续新任务从最新 main 新建短分支，在合并请求里说明负责的模块。

## 用 DSH 开始一次任务

打开[第一天任务总览](docs/03_DSH执行任务书/Day01/README.md)，点击自己的岗位文件。把开头的指令复制给在本仓库目录中运行的 DSH。第一轮先提交给负责人复核，收到明确的通过结论后再做第二轮。

## 提交一次改动

下面以更新说明文档为例，把文件名和提交说明换成自己的。先看差异，再按文件名加入提交。推送自己的分支后在 GitHub 打开 Pull Request（合并请求），目标分支选 main。

```powershell
git status --short
git diff
git add -- docs/01_项目介绍/Web展示.md
git diff --cached --stat
git diff --cached
git commit -m "docs: 补充演示操作与验收结果"
git push -u origin HEAD
```

至少请另一位成员核对运行结果。遇到冲突先和文件负责人核对，保留双方工作。不要通过强制推送覆盖同伴的提交。共享接口调整同时改 [开发规范](docs/04_技术开发规范/README.md)。

## 进度和成果放在哪里

- 任务中碰到的阻塞和需要拍板的问题，在 GitHub Issues 记录复现步骤与影响。讨论确定的结论补进对应文档，避免只留在群聊。
- 每次合并请求写明改动、实测结果和未决事项。C 在同步后汇总 [当前状态](docs/05_项目进度管理/README.md)，附上合并请求或提交链接。
- 可公开的代码、文档、图表和脱敏汇总表进入版本管理。权重和课程包按[归档规则](docs/06_成果与验收/README.md)留存，仓库和课程提交包分开核对。
- 个人凭据、原始心电图、逐条预测、患者信息和本机环境不入库。提交前检查暂存区，特别注意截图、日志和演示素材。
