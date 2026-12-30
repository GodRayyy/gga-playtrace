# PlayTrace · 游戏智能体配对评测

[English](README.md) · [本地示例](notebooks/gga-playtrace.ipynb) · [比赛主页](https://www.kaggle.com/competitions/generalist-gaming-agent)

在同一款游戏、同一个种子和同样的时间预算下轮换运行两个策略。先用本地回归筛掉明显错误，再用真实模型检查新游戏和长局表现。项目以 V6.2 开局策略为基线，首个候选 V6.6.2 会在等待规划时复用曾有效的点击，并拦截部分误触导航和外链的操作。

## 从一场持平实验说起

V6.4 在四款练习游戏中平均提升 0.1181，但两轮增幅分别为 +0.2494 和 −0.0131，合计 4 胜 4 负。按游戏和种子重采样得到的 95% 区间为 [−0.0513, +0.3229]。公开榜上，V6.2 和 V6.4 都是 **0.372**。这个例子说明只看短测均值容易误判。项目没有给 V6.6.2 标注未经验证的榜单成绩。

[五格示例](notebooks/gga-playtrace.ipynb) 会生成两组平均增幅完全相同的合成数据。你可以看到为什么一次大幅领先无法通过稳定性检查，而跨游戏的小幅改善可以通过。

## 在本地运行

使用 macOS 或 Linux，推荐 Python 3.12。在仓库根目录运行以下命令。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./gga check
./gga test
```

默认运行 14 个合成场景，无需联网、显卡或比赛账号。缺少上游代码和历史记录时，依赖它们的测试会跳过。回归检查覆盖召回、导航键和链接，不会推理模型或预测公开榜成绩。

## 一次只改一个因素

以下分支都从 V6.2 出发。准备评测前先选择一个分支，例如执行 `git switch experiment/temporal-actor`，再运行 `./gga check` 和 `./gga test`。实验分支的候选策略只读取 `workbench/src/strategy.py`，主分支保留 V6.6.2 实验。

| 分支 | 改动 | 需核对的风险 |
| --- | --- | --- |
| [temporal-actor](https://github.com/GodRayyy/gga-playtrace/tree/experiment/temporal-actor) | 快速决策时同时查看当前画面和近期不同的一帧 | 判断是否更准，响应是否变慢 |
| [paced-turns](https://github.com/GodRayyy/gga-playtrace/tree/experiment/paced-turns) | 等待规划时允许补做少量鼠标动作 | 空等时间和过期指令 |
| [transition-memory](https://github.com/GodRayyy/gga-playtrace/tree/experiment/transition-memory) | 遇到相似画面时回忆上次输入的结果 | 重复操作和相似画面误判 |
| [visual-landmarks](https://github.com/GodRayyy/gga-playtrace/tree/experiment/visual-landmarks) | 在后续画面中定位规划器圈定的目标 | 目标移动后漏检，消失后误检 |
| [finish-inputs](https://github.com/GodRayyy/gga-playtrace/tree/experiment/finish-inputs) | 结合正在执行的动作和实际推理时间，保护尚未完成的按键、点击和拖动 | 动作截断与额外延时 |
| [click-verifier](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-verifier) | 画面稳定后放大局部，复核一次点击 | 改错目标和额外推理开销 |
| [observe-inputs](https://github.com/GodRayyy/gga-playtrace/tree/experiment/observe-inputs) | 单次点击或拖动后，等待有机会显示操作结果的画面，再请求下一步 | 重复操作次数和等待反馈的耗时 |
| [quick-turns](https://github.com/GodRayyy/gga-playtrace/tree/experiment/quick-turns) | 棋盘稳定时，快速决策最多续走两步，遇到歧义就交给规划器重新判断 | 节省的时间、被拒绝的续步和失效的计划 |
| [motion-lead](https://github.com/GodRayyy/gga-playtrace/tree/experiment/motion-lead) | 用前一帧验证目标运动，按近期输入延迟预测动作生效时的位置 | 预测误差、可匹配的目标比例和额外推理时长 |
| [click-outcome](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-outcome) | 对照连续点击前后的局部画面，标明刚生效的下一次输入 | 背景动画误触发和遗漏的点击反馈 |
| [resume-clicks](https://github.com/GodRayyy/gga-playtrace/tree/experiment/resume-clicks) | 在简单点击任务中，连续完成两次独占规划动作后恢复快速决策 | 等待耗时、有限步数谜题中的误操作 |
| [pointer-lead](https://github.com/GodRayyy/gga-playtrace/tree/experiment/pointer-lead) | 快速决策有延迟时，依据最近四帧的运动方向修正鼠标瞄准位置 | 目标停下、转向或选点偏差时的误判 |
| [check-handoff](https://github.com/GodRayyy/gga-playtrace/tree/experiment/check-handoff) | 规划期间若快速决策已发出多个动作，在首次接管前复核鼠标目标 | 目标过期、画面轻微平移和误撤销的有效动作 |
| [click-echo](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-echo) | 在快速决策画面标出最近一次已确认的点击 | 标记遮挡小目标或在切换场景后残留 |
| [action-contract](https://github.com/GodRayyy/gga-playtrace/tree/experiment/action-contract) | 让规划器给出适用和停止动作的条件 | 提示在执行前失效的频率 |
| [grounded-turns](https://github.com/GodRayyy/gga-playtrace/tree/experiment/grounded-turns) | 短规划先指出目标再给一次操作 | 完成的有效动作数及转回完整规划的原因 |
| [action-frames](https://github.com/GodRayyy/gga-playtrace/tree/experiment/action-frames) | 规划器按回执对齐早先画面和操作 | 最新输入的效果是否已经出现在画面中 |
| [compact-actor](https://github.com/GodRayyy/gga-playtrace/tree/experiment/compact-actor) | 快速决策较慢时暂时缩小后续图像 | 响应时间和漏看的细节 |
| [stay-in-game](https://github.com/GodRayyy/gga-playtrace/tree/experiment/stay-in-game) | 限制未列明的焦点切换和疑似外链点击 | 页面重载及误拦的有效输入 |
| [decision-clock](https://github.com/GodRayyy/gga-playtrace/tree/experiment/decision-clock) | 向规划器报告本局近期操作和规划耗时 | 模式选择和等待时间 |
| [cue-history](https://github.com/GodRayyy/gga-playtrace/tree/experiment/cue-history) | 提取相邻决策间出现的短暂局部闪烁 | 线索顺序及无关动画造成的误报 |
| [retry-notes](https://github.com/GodRayyy/gga-playtrace/tree/experiment/retry-notes) | 同一游戏重启后保留少量失败经验 | 经验的复用、撤销和跨局清理 |
| [planner-detail](https://github.com/GodRayyy/gga-playtrace/tree/experiment/planner-detail) | 鼠标操作时保留规划器最新图像的细节 | 定位准确率和输入处理时间 |
| [direct-play](https://github.com/GodRayyy/gga-playtrace/tree/experiment/direct-play) | 直接操作时限制通用开局程序再次接管 | 错误触发的开局动作和仍需帮助的菜单 |
| [alternating-review](https://github.com/GodRayyy/gga-playtrace/tree/experiment/alternating-review) | 稳定操作时在完整规划间穿插一次快速规划 | 回复完整性、回退次数和下一步动作耗时 |
| [click-pair](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-pair) | 在离散点击任务中对照两次点击生效时的图像 | 回执时间、裁切边界和额外图像的开销 |

含[并发预热](https://github.com/GodRayyy/gga-playtrace/commit/fd48770a79a3f20213aea2ef670434c08b0d105e)的分支在私有评测首局计时前，分别向快速决策器和规划器发送一张合成图。日志中的 `GGA_PREFLIGHT` 记录耗时。按同一评测环境比较，检查去掉首对后分差是否反向。预热仅用于实验。

另有一个[样例移动规划实验](https://github.com/GodRayyy/gga-playtrace/tree/experiment/guidance-horizon)。如果轨迹先模拟正在执行的动作，就要等新指令生效后再比较各方向的位置。在该分支运行 `python -m unittest workbench.test_guidance` 即可检查。这个示例独立于 GPU 评测。

本地回归检查覆盖程序逻辑和合成样本，游戏表现需要用真实模型做配对实验。可参考 [Goodpjw2008 的多次实测](https://www.kaggle.com/code/goodpjw2008/gga-many-versions-no-clear-gain)和[官方动作时序说明](https://www.kaggle.com/competitions/generalist-gaming-agent/data)。这些实验分支独立实现了各项改动，分支名不代表已取得榜单成绩。 点击复核借鉴了 [PACE](https://arxiv.org/abs/2612.17984) 的思路。

## 在 Kaggle 上运行

先阅读[比赛规则](https://www.kaggle.com/competitions/generalist-gaming-agent/rules)，确认已经参赛并有权访问[所列输入](runtime/inputs.json)。下载后先审阅上游代码，再执行生成的 Notebook。

```sh
python -m pip install 'kaggle==2.2.5'
kaggle auth login
./gga upstream
./gga prepare
./gga test
```

在仓库根目录新建仅本地使用的 `.playtrace.json`，内容为 `{"owner":"你的Kaggle用户名"}`。执行 `./gga save` 私有快存到自己的账号。首次保存会回读核验并记录编号，不运行 GPU。认证交给 Kaggle CLI。

- **交互调试**　连接干净的 Kaggle Jupyter 会话，打开 `live/gga-playtrace.ipynb` 并运行两格。完成后先保存再执行 `./gga collect`。每次只改 [workbench/src](workbench/src) 中的一项策略，执行 `./gga prepare` 并确认编辑器已更新，通常只需重跑第二格。启动环境或模型变化后重新初始化。
- **后台评测**　`./gga batch` 只预览，`./gga batch --run` 才会启动消耗配额的独立任务。`./gga remote` 查状态，`./gga fetch` 按回执取回对应结果。切换候选后也能用 `./gga fetch --build 构建编号 --stage screen` 取回旧任务。

实验室等待模型时，每分钟在日志中输出一次 `GGA_STARTUP`，显示已等待的秒数和最近一次报告的模型分片数。无法读取进度时显示 `unknown`。分片加载完成后还需要预热。

私有评测在等待模型 12 分钟时检查一次读取速度。模型至少有 30 个分片、完成度不超过 20%、近六分钟推进不超过总量的 10%，且最近 100 秒内记录的进度相差不超过一个分片时，实验会以 `slow_read` 结束，避免继续消耗 GPU 配额。近期采样不连续、分片计数回退或服务已重启时跳过这次检查。此时尚未开始游戏，不能计分，也不会自动发起新任务。

其他情况下先等模型 60 分钟。若分片已完成至少三分之二，且最近十分钟仍有进展，可每次延长十分钟，最多累计等 100 分钟。延长期间会消耗 GPU 配额。进度缺失、停滞或服务重启时不再延长。比赛入口沿用原来的启动设置。

用 `./gga remote --progress` 按本地回执查询具体版本，读取日志最多六秒，显示启动进度与日志中已出现的局数。可用 `./gga remote --progress --build BUILD_ID --stage blind` 查询较早的阶段。日志可能不完整，核验结果请用 `./gga fetch`。

如果后台请求缺少回执，`./gga status` 会标记 `request_unconfirmed`。这时 `./gga remote --progress` 会只读比对远端私有笔记本的最新版本与本地记录的代码和配置。即使两者相同，也可能是先前的快存，请先核对版本历史。检查会保留请求记录，继续阻止重复启动。

启动任务后，可用 `./gga fetch --wait 50` 在本机限时等待 50 分钟，按版本号自动取回结果。关闭本机进程不会取消云端任务，之后可以再次执行取回命令。归档前会核对该版本的代码、输入、逐局记录和评分规则。任务失败或数据异常时，诊断文件留在本机，不计入成绩，也不会自动重发任务。

等待期间，如果此前已确认该批次在排队或运行，而 Kaggle 暂时拒绝读取同一版本的状态，命令会在剩余时间允许时再尝试最多两轮，每轮间隔 45 秒。首次查询仍无法确认权限、回执变更或结果校验失败时会停止。重试仅查询状态。

## 从初筛到长局

依次执行 `./gga prepare`、`./gga prepare blind`、`./gga prepare long`。每阶段都要执行、保存和归档，再查看 `./gga status`。三阶段分别有 8、24、12 组对照，每局 90、120、600 秒。后两阶段要求平均归一化增幅至少 0.01，且各轮均值不下降。盲测还要求重采样区间下界为正。这些是实验门槛，反复针对盲测调参会削弱其独立性。

完整归档后，运行 `./gga diagnose` 核对半程、终局前 5 秒、首次干预之前和最终的配对分差。旧版本可用 `./gga diagnose --build 构建编号 --stage screen`。中途观测按动作生效帧或下一观测帧筛选，缺失时不补分。各组按游戏等权，干预类型可能重叠。报告还会比较首次干预之前的前三条非空指令。未干预时取整局，同序号的操作和参数须完全一致，相差一个像素也计为不同。结果用于解释波动，不改变门槛，也无法证明因果关系。

沿用相同编号可恢复进度。复测时在各阶段都加上 `--trial r2`，另存一份记录。游戏和种子保持不变，可检查模型采样和运行时延带来的波动。完整证据保存在 `outputs/scorebook/playtrace/`，全部通过后可用 `./gga freeze` 在本地冻结记录。工具不提交比赛。

原创部分采用 [MIT 许可](LICENSE)。[上游代码和贡献者](runtime/credits.json)、模型、数据及其依赖保留原有条款。仓库不分发上游 Notebook、游戏资源、权重、个人回放或比赛文件。
