// 中英切换。英文写在 index.html 里，这里只放中文。
// 每个带 data-i18n="key" 的元素，切到中文时用 ZH[key] 替换 innerHTML；没有对应 key 时保持英文。
// 公式用 \( \) / \[ \] 写，切换后会重新渲染。
//
// 用词约定：中文社区里习惯直接用英文的术语保留英文，例如 Benchmark、checkpoint、rollout、
// action chunk、latent、prior、probe、baseline、post-train、embedding、System-1、ViT-free、
// flow matching、World Transformer。隐状态 / 隐动作沿用团队中文稿的叫法。

const ZH = {
  "meta.title": "ORIGIN-0：以动作为中心的 Physical AI 预训练",

  "nav.overview": "概览",
  "nav.method": "方法",
  "nav.data": "数据",
  "nav.results": "Benchmark",
  "nav.videos": "视频",
  "nav.analysis": "分析",
  "nav.probing": "Latent Probing",
  "nav.real": "真机部署",
  "nav.citation": "引用",
  "nav.paper": "论文",

  "hero.eyebrow": "ZYT AI Team · 技术报告 · 2026 年 12 月",
  "hero.subtitle": "以动作为中心的 Physical AI 预训练",
  "hero.meta": "一个 1B 模型覆盖自动驾驶、导航与操作：从零训练、单阶段、无蒸馏。",
  "hero.paper": "论文（PDF）",
  "hero.code": "代码（即将发布）",
  "hero.bench": "Benchmark 结果",
  "hero.cap": "<b>系统总览。</b>(a) Training Engine：在约 28,000 小时的多领域数据上预训练 ORIGIN-0。(b) Inference Engine：在 latent 空间中闭环控制，可选 imagination rollout。(c) Data Engine：把原始数据处理成对齐、清洗后的预训练 episode。",


  "hl.kicker": "核心贡献",
  "hl.title": "一个训练目标，一个 backbone，<br>一个模型同时开车和操作机器人。",
  "hl.pill1": "从零训练",
  "hl.pill2": "单阶段",
  "hl.pill3": "无蒸馏",
  "hl.pill4": "不依赖预训练 ViT / VLM / 视频模型",
  "hl.c1.label": "训练目标",
  "hl.c1.t": "RAW 学习",
  "hl.c1.claim": "预测下一时刻的隐状态和隐动作，只解码物理动作，不重建任何像素。",
  "hl.c1.desc": "表征学习、世界建模和策略预训练统一成同一个 latent 空间里的三个自监督 loss。",
  "hl.c1.f1v": "3",
  "hl.c1.f1": "三个 loss，一个 latent 空间",
  "hl.c1.f2v": "0",
  "hl.c1.f2": "重建的像素",
  "hl.c1.f3v": "✓",
  "hl.c1.f3": "可从无动作视频中学习",
  "hl.c2.label": "模型架构",
  "hl.c2.t": "World Transformer",
  "hl.c2.claim": "ViT-free、physics-native 的 backbone，任意相机配置、任意帧率都能直接读取。",
  "hl.c2.desc": "3D 视线编码和物理时间编码把所有输入放进同一个 4D 时空坐标系；Generalist Action Interface 驱动任意本体。",
  "hl.c2.f1": "个 latent token 容纳任意输入",
  "hl.c2.f2": "原生时空建模",
  "hl.c2.f3v": "任意",
  "hl.c2.f3": "相机 · 分辨率 · 本体",
  "hl.c3.label": "基座模型",
  "hl.c3.claim": "首个在非玩具级 Physical AI Benchmark 上达到前沿水平的端到端 JEPA。",
  "hl.c3.desc": "同一个预训练模型迁移到开环与闭环驾驶、双臂操作和真实机器人。",
  "hl.c3.f1": "参数",
  "hl.c3.f2": "驾驶 · 导航 · 操作数据",
  "hl.c3.f3": "个 Benchmark + 2 种真机",
  "stat.wod.name": "WOD-E2E RFS",
  "stat.wod.note": "测试集开环规划；Spotlight 7.50",
  "stat.alpa.name": "AlpaSim Score",
  "stat.alpa.note": "闭环驾驶、零样本；预训练模型直接测试即为 80.5",
  "stat.rt.name": "RoboTwin 2.0 平均 SR",
  "stat.rt.note": "Clean 85.04% / Random 69.52%，仅 1.3B 参数",
  "stat.rd.name": "RoboDojo SR",
  "stat.rd.note": "Score 28.84；Memory 48.44%",
  "stat.lp.name": "LIBERO-Plus SR",
  "stat.lp.note": "10,030 个扰动任务上的零样本鲁棒性",

  "why.kicker": "Motivation",
  "why.title": "为动作而预训练，而不是为像素或文本",
  "why.lead": "现在的 Physical AI 路线，很大程度上是在选择继承哪个数字 AI 模型：VLA 继承 VLM，WAM 继承视频生成模型，表征类策略继承 DINO 或 V-JEPA。",
  "why.p1": "这些先验确实有用，但它们的训练目标都是为别的领域设计的。语言预训练学不到动作条件下的物理动力学；视频生成把大量容量花在与控制无关的外观细节上。真实机器人还有多相机、多帧率、多种动作空间，固定结构的 ViT backbone 很难应对。ORIGIN-0 的出发点是：训练目标应当 <b>action-centric</b>，架构应当 <b>physics-native</b>。",
  "why.thead": "<th>范式</th><th>核心建模</th><th>Pixel-free</th><th>从零训练</th><th>世界建模</th><th>可用无动作视频</th><th>直接输出策略</th><th>轨迹 rollout</th><th>跨本体</th>",
  "t.partial": "部分",
  "t.rawours": "RAW（本文）",
  "why.cap": "根据报告 Table 1 精简。\\(v_t\\)：视觉观测，\\(I_t\\)：任务指令，\\(s_t / a_t\\)：隐状态 / 隐动作，\\(u_t\\)：物理控制量。",

  "m.kicker": "方法",
  "m.title": "RAW 学习：在同一个 latent 空间里做三种预测",
  "m.p1": "ORIGIN-0 把观测历史编码成隐状态 \\(s_t\\)，再由 inverse dynamics encoder 从相邻状态 \\((s_t, s_{t+1})\\) 中推断出紧凑的隐动作 \\(a_t\\)。对 \\(-\\log p(u_t, s_{t+1} \\mid s_t)\\) 取变分上界，得到三个等权的 loss：",
  "m.eq": "\\[ \\mathcal{L}_{\\text{RAW}} = \\underbrace{\\mathcal{L}_{\\text{action}}}_{\\text{解码 } u_t} + \\underbrace{\\mathcal{L}_{\\text{dynamics}}}_{\\text{预测 } s_{t+1}} + \\underbrace{\\mathcal{L}_{\\text{policy}}}_{\\text{预测 } a_t} \\]",
  "m.c1.t": "Action Reconstruction",
  "m.c1.p": "用 flow matching decoder 把 latent 解码成可执行的 action chunk。这是唯一的显式解码目标，保证 latent 空间始终对应真实控制。",
  "m.c2.t": "Latent State Prediction",
  "m.c2.p": "Forward dynamics 预测下一时刻的隐状态，模型不渲染任何像素就能学到世界如何演化。",
  "m.c3.t": "Latent Action Prediction",
  "m.c3.p": "Prior 只看当前状态来预测隐动作。推理时它就是一个直接输出动作的 System-1 策略，不需要未来帧，也不需要搜索。",
  "m.fig1": "<b>RAW 训练目标。</b>\\(\\mathcal{L}_{\\text{action}}\\) 需要动作标签；\\(\\mathcal{L}_{\\text{dynamics}}\\) 和 \\(\\mathcal{L}_{\\text{policy}}\\) 适用于所有交互数据，包括无动作视频。关掉 \\(\\mathcal{L}_{\\text{policy}}\\) 后还能从失败数据中学习。",
  "m.pt1": "<b>防坍缩几乎没有额外成本。</b>对两个 latent 目标做 stop-gradient 就够了：沿用 SimSiam 的做法，dynamics 和 policy loss 不更新各自的目标，分别变成 \\(-\\log p_\\theta(\\mathrm{sg}(s_{t+1}) \\mid s_t, a_t)\\) 和 \\(-\\log p_\\theta(\\mathrm{sg}(a_t) \\mid s_t)\\)。action loss 保留完整梯度，物理动作监督仍然塑造两个 encoder。两者结合即可避免表征坍缩，不增加训练开销，也不需要 EMA target network 或需要调参的额外正则项。",
  "m.pt2": "<b>两种推理模式。</b>Single-chunk 控制只用 encoder、latent action prior 和 decoder（激活 0.9B），不需要未来帧，也不需要 inverse dynamics。Multi-chunk rollout 再加上 forward dynamics：根据预测的动作推演下一个 latent 状态并循环，不用重新编码图像就能规划长时程（激活 1.1B）。",
  "m.fig2": "<b>模型架构。</b>(a) 训练：inverse dynamics encoder 推断后验隐动作，同时作为 action interface 和 forward dynamics 的条件。(b) 推理：去掉 inverse dynamics encoder，由 latent action prior 驱动控制，forward dynamics 可以 rollout 未来的 latent。",
  "m.arch.title": "模型架构：围绕两个 latent 的五个模块",
  "m.arch.p1": "ORIGIN-0 用五个 Transformer 模块实现 RAW 的三种预测，模块结构相同（宽度 1024、各 12 层）。模块之间只通过两个 latent 交换信息：512 个 token 的隐状态 \\(s_t\\)，以及 32 个 token 的紧凑隐动作 \\(a_t\\)。World Transformer 负责生成 \\(s_t\\)；三个 latent dynamics 模块在 \\(s_t\\) 和 \\(a_t\\) 之间转换；Generalist Action Interface 把它们解码成物理控制指令。",
  "m.mod1.tag": "Encoder · 270M",
  "m.mod1.t": "World Transformer",
  "m.mod1.s": "传感器与指令 → 隐状态 \\(s_t\\)",
  "m.mod1.1": "<b>ViT-free 融合。</b>512 个 latent query 在每一层都通过 cross-attention 读取全部图像 patch、本体状态和指令 token。加相机或提分辨率只增加线性的读取开销。",
  "m.mod1.2": "<b>Plücker 射线。</b>每个 patch 都带有它在机器人或自车坐标系下的 3D 视线，针孔和鱼眼相机都适用。没有标定的视频改用可学习的 missing-calibration embedding。",
  "m.mod1.3": "<b>Physical-time RoPE。</b>时间注意力使用以秒为单位的时间戳，任意帧率的数据共用同一个时钟。训练窗口覆盖 7 秒到 42 秒。",
  "m.mod1.4": "<b>序列打包。</b>不同相机数量、分辨率和长宽比的样本可以放进同一个 batch，不需要 padding。",
  "m.mod2.tag": "Latent Dynamics · 620M",
  "m.mod2.t": "Inverse、Forward 与 Prior",
  "m.mod2.s": "全部在 latent 空间里推理，不碰像素",
  "m.mod2.1": "<b>Inverse dynamics</b> \\(g_\\psi(s_t, s_{t+1})\\) 从相邻两个状态推断隐动作。32 个 token 的信息瓶颈让无动作视频也能提供有效目标。只在训练时使用。",
  "m.mod2.2": "<b>Forward dynamics</b> \\(p_\\theta(s_{t+1} \\mid s_t, a_t)\\) 预测下一时刻状态，不需要渲染或重新编码画面就能做 multi-chunk rollout。",
  "m.mod2.3": "<b>Latent action prior</b> \\(p_\\theta(a_t \\mid s_t)\\) 根据当前状态和目标时间跨度给出隐动作，推理时就是 System-1 策略。",
  "m.mod3.tag": "Decoder · 430M",
  "m.mod3.t": "Generalist Action Interface",
  "m.mod3.s": "latent → 任意本体的控制指令",
  "m.mod3.1": "<b>连续时间查询。</b>在原生时间戳上查询指令，每个本体最多 5 个控制目标，执行频率与数据采样率无关。",
  "m.mod3.2": "<b>统一动作张量。</b>每个目标 10 维：相对 SE(3) 位姿（3D 平移 + 6D 旋转）加夹爪，或者绝对关节角。同一个 decoder 覆盖车辆、移动底盘、机械臂和关节控制。",
  "m.mod3.3": "<b>Flow matching。</b>x-prediction 的 flow matching decoder，按目标做 q01/q99 归一化；推理时 10 步 Euler 积分。",
  "m.tbl.head": "<th>模块</th><th>RAW 中的角色</th><th>输出形状</th><th>参数量</th><th>推理时是否启用</th>",
  "m.tbl.wot": "World Transformer",
  "m.tbl.inv": "Inverse Dynamics Encoder",
  "m.tbl.fwd": "Forward Dynamics Predictor",
  "m.tbl.lat": "Latent Action Predictor",
  "m.tbl.dec": "Flow-Matching Action Decoder",
  "m.tbl.always": "始终启用",
  "m.tbl.train": "仅训练",
  "m.tbl.multi": "Multi-chunk rollout",
  "m.tbl.total": "合计（训练 / rollout / single-chunk）",

  "d.kicker": "Data Engine",
  "d.title": "27,888 小时物理交互数据，统一一套协议",
  "d.p1": "从零预训练需要大量时间同步、空间一致、来自多种本体的 episode。Data Engine 从驾驶日志、遥操作、仿真和互联网视频中收集数据，把每个来源统一到同一条时间轴和同一套坐标约定上，再经过三阶段清洗。",
  "d.nav": "导航",
  "d.l1": "驾驶 8,741 h",
  "d.l2": "导航 1,769 h",
  "d.l3": "操作 17,378 h",
  "d.c.title": "数据采集：从公路到桌面的三个领域",
  "d.c1.tag": "8,741 h",
  "d.c1.t": "驾驶",
  "d.c1.s": "高速自车运动与多智能体交通",
  "d.c1.1": "<b>13 个驾驶数据集，3,242 h。</b>覆盖 25 个以上国家，包含左行和右行交通，相机配置从单前视到 8 路环视。",
  "d.c1.2": "<b>不只是乘用车。</b>有带挂车遮挡的重卡、频繁加塞的配送车，以及大雨、浓雾、降雪和施工路段。",
  "d.c1.3": "<b>IVPA-Driving，5,498 h。</b>自建的互联网驾驶视频数据集。用基于 ViPE 的三维重建恢复 6-DoF 相机轨迹，再转换成伪动作标签。",
  "d.c2.tag": "1,769 h",
  "d.c2.t": "导航",
  "d.c2.s": "室内、人行道和野外的低速运动",
  "d.c2.1": "<b>语言指令室内导航。</b>在 Habitat 中用 MPC 把 VLN-CE（R2R、RxR）的离散路径转换成连续可执行的轨迹。",
  "d.c2.2": "<b>真实移动机器人。</b>在人群中穿行的轮式机器人（RoboSense），以及在林道和山地行走的四足机器人（GrandTour）。",
  "d.c2.3": "<b>步行与骑行视频，1,432 h。</b>重建了轨迹的互联网第一视角视频，另加 EgoPet 的无动作动物视角视频。",
  "d.c3.tag": "17,378 h",
  "d.c3.t": "操作",
  "d.c3.s": "接触密集的单臂与双臂技能",
  "d.c3.1": "<b>真实多本体数据。</b>DROID、OXE、RoboMIND 1/2 和 RoboCOIN 覆盖十几种机器人平台、数百个真实环境和 400 多类物体。",
  "d.c3.2": "<b>双臂与移动操作。</b>交接、折叠、装配等双臂协作（ABC-130k），以及带移动底盘的双臂机器人（AgiBotWorld-Beta、Galaxea）。",
  "d.c3.3": "<b>大规模仿真。</b>InternData-A1 提供 70 个任务、63 万条轨迹，涵盖刚体、铰接体、柔性体和流体。各 Benchmark 的训练集用于跟踪闭环表现。",
  "d.src.sum": "展开全部数据来源",
  "d.src.head": "<th>领域</th><th>本体</th><th>采集方式</th><th>数据来源</th><th>时长 (h)</th>",
  "d.src.vehicle": "车辆",
  "d.src.log": "驾驶日志",
  "d.src.web": "互联网视频",
  "d.src.ego": "第一视角相机",
  "d.src.mobile": "移动机器人",
  "d.src.tele": "遥操作",
  "d.src.sim": "仿真",
  "d.src.single": "单臂",
  "d.src.dual": "双臂",
  "d.src.total": "合计",
  "d.a.title": "数据对齐：同一条时间轴、同一套坐标、同一个尺度",
  "d.a.p": "直接混合各来源的数据会带来相互冲突的监督：时钟不同步、坐标轴方向不同、各家夹爪对“张开”的定义也不一样。所以每条轨迹在训练前都要从三个方面统一。",
  "d.a1.t": "时间对齐",
  "d.a1.p": "以主相机为基准建立均匀时间轴，同步所有视角、状态、动作和指令。辅助视角缺帧只屏蔽该视角；主相机缺帧则屏蔽整个时间步，但不移动时间网格。",
  "d.a2.t": "空间对齐",
  "d.a2.p": "底盘统一为 FLU 坐标系，相机统一为 RDF 坐标系；末端原点按 URDF 移到夹爪抓取中心（TCP），夹爪开合归一化到 [0, 1]。每套设备用一个刚体变换对齐工作空间，保持真实距离不变。",
  "d.a3.t": "统计归一化",
  "d.a3.p": "车辆的运动以米计，夹爪以毫米计。驾驶、导航、机械臂、夹爪和关节各自单独统计 q01/q99、均值和标准差，避免大幅度运动压住精细操作。",
  "d.fig4": "<b>数据对齐。</b>(a) 带容差门控的共享时间轴，同步各路异步数据流。(b) 统一的底盘、相机、TCP 和夹爪约定，以及每套设备的工作空间刚体变换。",
  "d.q.title": "数据清洗：三个阶段的质量控制",
  "d.q.p": "清洗管线剔除损坏和不一致的数据，能修复的尽量修复而不是直接丢弃：缺失的位姿用正运动学补回，错误的指令根据视频重新标注。",
  "d.q1.t": "1 · 单模态质量",
  "d.q1.p": "去掉黑帧、损坏帧和卡帧，同时保留真实的停顿，并要求夹爪始终在画面内。用中值和高斯滤波抑制运动学尖峰。修正空白、截断或含糊的指令。",
  "d.q2.t": "2 · 跨模态一致性",
  "d.q2.p": "把 URDF 机器人模型投影到图像上，与 SAM3 分割的 mask 比较重合度。补偿延迟后检查状态是否跟随指令。用 VLM 核对视频和指令在物体、动作、方向、顺序和完成度上是否一致。",
  "d.q3.t": "3 · 轨迹与片段筛选",
  "d.q3.p": "驾驶数据保留有意义的停车，对直线巡航降采样。操作数据裁掉开头和结尾的空闲段，保留抓取前的对准。VLN-CE 去掉碰撞和卡住的片段。互联网视频在镜头切换处切分。",
  "d.fig5": "<b>数据清洗流程</b>，示例来自 Bridge、RoboCOIN、InternData-A1、DROID、AgiBotWorld-Beta、VLN-CE 和 IVPA。",
  "d.driving": "驾驶",
  "d.manip": "操作",

  "r.kicker": "Benchmark",
  "r.title": "同一个预训练模型，多个领域拿到前沿结果",
  "r.p1": "所有 Benchmark 都基于同一个 ORIGIN-0 预训练模型微调或直接评测。柱状图只列出各表中最强的对比方法，点“展开完整表格”可以看全部方法和子指标。",
  "r.wod.m": "开环规划 · RFS Overall（越高越好）",
  "r.wod.t": "Overall 8.22、Spotlight 7.50，超过 2025 挑战赛冠军 Poutine 和近期的 VLA 方法；3 s 和 5 s ADE 也最低。",
  "r.alpa.m": "闭环驾驶 · 零样本，441 个场景",
  "r.alpa.t": "预训练模型没用任何 AlpaSim 数据就拿到 80.5。只微调 action decoder 后升到 85.2，offroad 和 corridor 违规率都降了约 35%。",
  "r.rt.m": "双臂 50 个任务 · 只用 Clean 示范训练",
  "r.rt.t": "以 1.3B 参数取得 77.28% 的平均 SR，高于 5B+2B 的 EWAM（77.12%）和 16B 的 ViGAR（74.51%）；Clean 集上有 37 个任务 SR ≥ 80%。",
  "r.rd.m": "42 个任务、5 个能力维度 · SR",
  "r.rd.t": "SR 23.72%、Score 28.84，与 GPT-6 Astra（22.48% / 28.97）相当。得益于长上下文建模，Memory 维度达到 48.44%。Open-vocabulary 任务在没有 VLM 的情况下仍然很难。",
  "r.lp.m": "零样本鲁棒性 · 只在标准 LIBERO 上微调",
  "r.lp.t": "10,030 个扰动任务上总体 SR 78.1%：Light 97.4%、Noise 96.3%、Camera 78.0%。Language 扰动（26.4%）是不依赖预训练 VLM 的明显短板。",
  "v.title": "Rollout 视频",
  "v.p1": "每个视频汇总了一个 Benchmark 在多种场景下的评测 episode，全部来自同一个 ORIGIN-0 预训练模型。",
  "v.waymo": "<b>WOD-E2E 开环规划 · 11 个场景 · 1.5 分钟。</b>覆盖路口左转、施工区、骑行者横穿、摩托车倒地、高速路面障碍物、行人突然进入车道和夜间驾驶。Top view 中是模型根据三路前视相机预测的 5 s 轨迹。",
  "v.alpasim": "<b>AlpaSim 零样本闭环驾驶 · 10 个场景 · 2× 速。</b>覆盖跟车、交互、路线导航、信号灯和弱势道路使用者。模型训练时没有见过任何 AlpaSim 数据。",
  "v.robotwin": "<b>RoboTwin 2.0 双臂操作 · 12 个任务 × 3 个 episode。</b>全部在 Random 设定下评测，有杂物、新纹理和没见过的指令，而训练只用了 Clean 示范。",
  "v.liberoplus": "<b>LIBERO-Plus 零样本鲁棒性 · 9 个长程任务。</b>光照、纹理、相机视角和传感器噪声都有变化，画面为第三人称视角和腕部相机。策略只在标准 LIBERO 上微调过。",
  "v.robodojo": "<b>RoboDojo · 4 个能力维度共 8 个任务。</b>包括 Generalization、Precision、Long-horizon 和 Memory，画面为头部相机加左右腕部相机，下方是语言指令。",

  "a.kicker": "分析",
  "a.title": "性能从哪里来",
  "a.tab1": "预训练 Scaling",
  "a.tab2": "一个 checkpoint 跑全部任务",
  "a.tab3": "跨传感器泛化",
  "a.tab4": "训练目标消融",
  "a.s.p1": "29 个验证集上的开环误差持续下降。从第一次到最后一次评测，平均 ADE 在操作任务上降了 <b>73.0%</b>，域内驾驶降了 <b>90.4%</b>，零样本驾驶降了 <b>81.6%</b>。零样本驾驶 ADE 在前 100k 步就从 13.70 m 降到 2.55 m。",
  "a.fig10": "<b>预训练过程中的开环预测。</b>操作任务的 5 s 位置、朝向和关节误差，以及域内和零样本驾驶误差。",
  "a.s.p2": "闭环能力也同步提升。200k 到 800k 步之间，AlpaSim Score 从 63.7 升到 80.5。操作任务的平均 SR 在 EEF 控制下从 37.0% 升到 63.3%，在 Joint 控制下从 24.5% 升到 59.5%。",
  "a.fig12": "<b>预训练过程中的闭环性能。</b>左：AlpaSim 驾驶；中、右：四个操作 Benchmark 的平均 SR（EEF 控制 / Joint 控制）。",
  "a.u.p1": "同一个 1.3M 步的 checkpoint，不针对任何 Benchmark 做 post-train，也不切换控制模式，在 EEF 和 Joint 两种控制下对五个操作设定的平均 SR 为 <b>59.12%</b>。这些 Benchmark 的域内示范只占预训练数据的 0.82%。",
  "a.u.head": "<th>Benchmark</th><th>EEF</th><th>Joint</th><th>平均</th>",
  "a.u.mean": "五项平均",
  "a.fig13": "<b>预训练过程中各操作 Benchmark 的 SR</b>，上排 EEF 控制，下排 Joint 控制。三角形标出的是同一个 1,300k 步 checkpoint。",
  "a.g.p1": "<b>相机射线编码决定了能否迁移到新平台。</b>去掉相机参数后，域内 ADE 基本不变（4.52 m vs. 4.27 m），但在没见过的 Argoverse 2 上，零样本 ADE 从 4.04 m 涨到 6.51 m。保留射线编码时，零样本误差和域内误差相当。",
  "a.fig14": "<b>相机参数消融。</b>(a) 域内 PhysicalAI-AV；(b) 零样本 Argoverse 2。",
  "a.g.p2": "<b>分辨率增强让模型不再挑输入格式。</b>不做增强时，不同分辨率之间的 ADE 相差 6–7 m；加上增强后，从 16:9 到 9:16 的六种分辨率下差距都在 0.15 m 以内。",
  "a.g.p3": "<b>操作任务上结论一样。</b>在 RoboTwin 2.0 上扰动头部相机位姿后，baseline 从 64.2% 降到 56.3%，去掉相机参数的模型则从 66.7% 掉到 38.3%。",
  "a.o.p1": "四个变体用相同的数据和训练配置从零训练，完整的 RAW 目标始终误差最低。影响最大的是切断动作梯度回传到 encoder（Detach decoder inputs），零样本驾驶 ADE 上升了 145%。",
  "a.o.head": "<th>训练目标</th><th>操作 ADE 5s (cm)</th><th>操作 AOE 5s (rad)</th><th>零样本 ADE 5s (m)</th><th>零样本 FDE 5s (m)</th>",
  "a.o.full": "Full RAW",
  "a.o.dyn": "Detach dynamics inputs",
  "a.o.e2e": "End-to-end policy",
  "a.o.dec": "Detach decoder inputs",
  "a.fig17": "<b>训练目标消融</b>，前 100k 步。表中数值为 50 个 checkpoint 的中位数。",

  "p.kicker": "Latent Probing",
  "p.title": "不重建像素的表征里保留了什么",
  "p.p1": "ORIGIN-0 训练时从不重建像素，也没见过深度或语义标签。为了看清隐状态里有什么，我们冻结模型，在上面训练轻量的 probe。",
  "p.tab1": "像素解码",
  "p.tab2": "深度 Probing",
  "p.tab3": "Patch PCA",
  "p.px.p": "解码出的画面保留了驾驶需要的信息：车辆、行人和骑行者，车道线和斑马线，信号灯的位置和颜色。树叶、建筑窗格、招牌文字和车牌被抹平。与自车无关的信号灯（比如行人信号灯）也被忽略了。这种以动作为中心的压缩完全是训练目标自己带出来的。",
  "p.fig18": "<b>像素解码</b>：(a) nuPlan，(b) PhysicalAI-AV，(c) Waymo。每组左边是真实帧，右边是从 \\(s_t\\) 解码的画面。",
  "p.dp.p": "ORIGIN-0 只用 512 个 latent token（DINOv3 用 14,700 个 patch token），预测当前和未来（t + 0.2 s、t + 0.8 s）深度的效果与 DINOv3 相当。隐状态里既有场景几何，也有腕部运动时场景会怎么变化的信息。",
  "p.fig19": "<b>深度 Probing。</b>(a) 当前帧深度；(b, c) 不同腕部运动下的未来深度。",
  "p.pca.p": "对 patch embedding 做 PCA 可以看到，ORIGIN-0 从零学出了物体轮廓和精细几何，边界比 DINOv3 更清楚。",
  "p.fig20": "<b>物体轮廓</b>，依次为 approach、grasp、lift 三个阶段。",
  "p.fig21": "<b>精细几何与纹理。</b>",

  "w.kicker": "真机部署",
  "w.title": "从 Benchmark 到真实硬件",
  "w.nav.t": "宇树 Go2-W 导航",
  "w.nav.p": "全部计算在机载端完成（单张 RTX 5090）。全景相机画面切成左、前、右三个视角，目标以目标点加地图的形式给出。室外，机器狗沿人行道行进，绕开停放的电动车和行人，在红绿灯路口过街；室内，它在工位、玻璃隔间和窄走廊之间穿行。",
  "w.man.t": "松灵 PiPER 机械臂零样本操作",
  "w.man.p": "直接部署预训练模型，没用这个平台的任何数据。输入只有腕部鱼眼相机，输出是 6 个关节角加夹爪指令。三个任务全部完成：从收纳篮里取出塑料瓶、把茶包放进收纳篮、把文件夹从文件架拿到收纳篮。",
  "w.navvid": "<b>Go2-W 真机自主导航 · 室外与室内。</b>画面为全景相机拆出的左、前、右三个视角，室外段右上角是路线地图，室内段为自由漫游探索。视频做了 3× 到 16× 不等的加速，倍率标在画面右下角。",
  "w.vid": "<b>PiPER 机械臂真机运行 · 3 个任务。</b>左：第三人称视角，仅用于展示；右：腕部鱼眼相机，即模型的唯一输入。第三人称画面做了轻微加速，以便与腕部相机的录像对齐。",

  "o.kicker": "展望",
  "o.title": "ORIGIN-0 只是起点",
  "o.1": "<b>继续 Scaling。</b>模型扩展到 1B 以上，数据扩展到 28,000 小时以上，把大量无动作的真实世界视频和互联网视频用起来。",
  "o.2": "<b>结合 System-2。</b>把快速的 System-1 执行和 latent imagination，与推理能力、RL post-train 结合起来，处理长时程、开放式任务。",
  "o.3": "<b>更多本体。</b>把统一控制扩展到灵巧手、移动操作和全身人形机器人。",

  "c.kicker": "引用",
  "c.copy": "复制",
  "c.copied": "已复制",
  "footer": "© 2026 ZYT AI Team · 联系邮箱：<a href=\"mailto:jacky.zhou@zyt.com\">jacky.zhou@zyt.com</a>",

  "ui.fulltable": "展开完整表格",
  "ui.axisFrom": "坐标轴起点",
};

const I18N = (() => {
  const KEY = "origin0-lang";
  const original = new Map(); // element -> English innerHTML (before KaTeX)
  let lang = "en";
  let mathRenderer = null;

  function pick() {
    const q = new URLSearchParams(location.search).get("lang");
    if (q === "zh" || q === "en") return q;
    const saved = localStorage.getItem(KEY);
    if (saved === "zh" || saved === "en") return saved;
    return navigator.language?.toLowerCase().startsWith("zh") ? "zh" : "en";
  }

  // 收集当前页面上所有 data-i18n 元素的英文原文（只记一次）。
  function capture(root = document) {
    root.querySelectorAll("[data-i18n]").forEach((el) => {
      if (!original.has(el)) original.set(el, el.innerHTML);
    });
  }

  function apply(next) {
    lang = next;
    capture();
    original.forEach((en, el) => {
      const html = lang === "zh" ? ZH[el.dataset.i18n] ?? en : en;
      if (el.innerHTML !== html) el.innerHTML = html;
      mathRenderer?.(el);
    });
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = lang === "zh" ? ZH["meta.title"] : "ORIGIN-0: Embracing Action-Centric Physical AI Pretraining";
    document.querySelectorAll(".lang-switch [data-lang]").forEach((b) => {
      b.classList.toggle("active", b.dataset.lang === lang);
      b.setAttribute("aria-pressed", b.dataset.lang === lang);
    });
    localStorage.setItem(KEY, lang);
  }

  function t(key, en) {
    return lang === "zh" ? ZH[key] ?? en : en;
  }

  return {
    init(renderMath) {
      mathRenderer = renderMath;
      document.querySelectorAll(".lang-switch [data-lang]").forEach((b) =>
        b.addEventListener("click", () => b.dataset.lang !== lang && apply(b.dataset.lang))
      );
      apply(pick());
    },
    t,
    get lang() {
      return lang;
    },
  };
})();
