sudo modprobe -r nvidia_uvm
sudo modprobe nvidia_uvm

TODO:
1. 数据生成结束后生成各任务数据集划分，python data_process/generate_memory_splits.py
2. 合并各任务数据划分，python data_process/merge_memory_splits.py
3. 对使用的数据集生成merged_data.json，python data_process/generate_memory_merged_data.py
4. 对使用的数据集生成rgb_imgs.tensor，python Model/LLaMA-UAV/tools/preprocess_memory_image2tensor.py

BrushifyUrban/position_env_action: 151 episodes
LondonStreet/position_env_action: 68 episodes
ModernCityDowntown/position_env_action: 282 episodes
ModularPark/position_env_action: 247 episodes
NordicHarbour/position_env_action: 254 episodes
[写入] /home/hhl/TravelUAV/TravelUAV/data_memory/memory_dataset/position_env_action/trainset.json: 902 episodes / 130267 frames
[写入] /home/hhl/TravelUAV/TravelUAV/data_memory/memory_dataset/position_env_action/valset.json: 100 episodes / 16083 frames
BrushifyUrban/sequence: 151 episodes
LondonStreet/sequence: 77 episodes
ModernCityDowntown/sequence: 250 episodes
ModularPark/sequence: 25 episodes
NordicHarbour/sequence: 369 episodes
[写入] /home/hhl/TravelUAV/TravelUAV/data_memory/memory_dataset/sequence/trainset.json: 785 episodes / 191842 frames
[写入] /home/hhl/TravelUAV/TravelUAV/data_memory/memory_dataset/sequence/valset.json: 87 episodes / 21270 frames
BrushifyUrban/counting: 0 episodes
LondonStreet/counting: 0 episodes
ModernCityDowntown/counting: 0 episodes
ModularPark/counting: 71 episodes
NordicHarbour/counting: 0 episodes
[写入] /home/hhl/TravelUAV/TravelUAV/data_memory/memory_dataset/counting/trainset.json: 64 episodes / 3985 frames
[写入] /home/hhl/TravelUAV/TravelUAV/data_memory/memory_dataset/counting/valset.json: 7 episodes / 390 frames

every_frame_waypoint_feat--TravelUAV--memory_module 训练时没有冻结 mm_projector 和 vlm_attn，可能会导致相比 baseline 掉点，后面有时间可以重训一下。

/home/hhl/TravelUAV/TravelUAV/src/model_wrapper/utils/travel_util.py    里面选择是否加入 PROGRESS_LABEL_TOKEN

对比将 waypoints_feat 和 hidden_states 以及 压缩后的hidden_states（ obs_feat = hidden_states[labels == OBS_LABEL_TOKEN]） 作为记忆储存的效果。
对比每一帧记忆都储存（memory_small）和只储存关键帧（memory_module）

3. 实验判断：两个都必要，但都缺一个控制条件

  实验 A（waypoints_feat vs obs_feat）：必要。这是设计选择的核心证据，审稿人必问。建议拆两步：先做零训练的离线诊断（在
  TravelUAV_test 上 dump 三种特征，用 clips 的 mp↔unit 真值算“同地重访 vs 异地”的 cosine 分离度 + unit→memory 检索精度——debug_print
  的相似度矩阵基建都在），一两天就能定论且不烧训练；再上闭环训练对比。加第三组 obs+act（观测槽+动作槽）——Pos-Env-Act/Prospective
  的回指需要“我当时在这儿做了什么”。

  实验 B（每帧存 vs 只存 mp）：必要——这是“选择性存储”主张的核心。但必须加第三条件：等量均匀/随机采样（存储条数与 mp
  版相同，随机选帧）。否则"mp-only
  更好"分不清是“存得少”（冗余去除）还是“存得对”（任务相关选择）——这是这个主张能否成立的关键对照，审稿人一定会问。完整矩阵：

  ┌──────────┬──────────────────────────────────────────────────────────────────┐
  │   维度   │                               条件                               │
  ├──────────┼──────────────────────────────────────────────────────────────────┤
  │ 存储内容 │ waypoints_feat / obs_feat / obs+act（oracle mp 存储）            │
  ├──────────┼──────────────────────────────────────────────────────────────────┤
  │ 存储时机 │ oracle mp / learned gate / uniform-k / every-frame（用最优内容） │
  └──────────┴──────────────────────────────────────────────────────────────────┘

  公平性控制（否则实验 B 会输在杂音上）：
  - every-frame 给同等甚至更大预算——它仍然不占优，主张更强；
  - 每个 step 的 5 张子帧是近重复（~0.5 m 间隔），every-frame 版要么 stride 采样要么说明去重策略；
  - every-frame 版的检索监督用软标签（mp 附近 ±2 帧都算正样本），别让它输在标签稀疏上。

  报告建议：按四类任务分列成功率——Counting 主要吃 obs↔obs 通路、Pos-Env-Act 吃 unit→mem + act
  槽，这个分解能把“哪类记忆能力被哪个设计激活”讲成机制性故事，是论文的亮点。再加一个回归测试：原 seen_valset（无
  instruction_units）上带记忆模块跑——模块在 identity-at-init 下应退化为 no-op，性能不降，证明记忆模块不伤害基础导航。
  实验 B（每帧存 vs 只存 mp）：必要——这是“选择性存储”主张的核心。但必须加第三条件：等量均匀/随机采样（存储条数与 mp
  版相同，随机选帧）。否则"mp-only
  更好"分不清是“存得少”（冗余去除）还是“存得对”（任务相关选择）——这是这个主张能否成立的关键对照，审稿人一定会问。完整矩阵：

  ┌──────────┬──────────────────────────────────────────────────────────────────┐
  │   维度   │                               条件                               │
  ├──────────┼──────────────────────────────────────────────────────────────────┤
  │ 存储内容 │ waypoints_feat / obs_feat / obs+act（oracle mp 存储）            │
  ├──────────┼──────────────────────────────────────────────────────────────────┤
  │ 存储时机 │ oracle mp / learned gate / uniform-k / every-frame（用最优内容） │
  └──────────┴──────────────────────────────────────────────────────────────────┘

  公平性控制（否则实验 B 会输在杂音上）：
  - every-frame 给同等甚至更大预算——它仍然不占优，主张更强；
  - 每个 step 的 5 张子帧是近重复（~0.5 m 间隔），every-frame 版要么 stride 采样要么说明去重策略；
  - every-frame 版的检索监督用软标签（mp 附近 ±2 帧都算正样本），别让它输在标签稀疏上。

  报告建议：按四类任务分列成功率——Counting 主要吃 obs↔obs 通路、Pos-Env-Act 吃 unit→mem + act
  槽，这个分解能把“哪类记忆能力被哪个设计激活”讲成机制性故事，是论文的亮点。再加一个回归测试：原 seen_valset（无
  instruction_units）上带记忆模块跑——模块在 identity-at-init 下应退化为 no-op，性能不降，证明记忆模块不伤害基础导航。

  过程指标（除任务成功率外）：gate 的 PR-AUC（vs mp 真值）、unit→mem 检索 P/R、重访识别
  ROC——训练曲线早期能靠这些诊断问题出在哪一环。
  报告建议：按四类任务分列成功率——Counting 主要吃 obs↔obs 通路、Pos-Env-Act 吃 unit→mem + act
  槽，这个分解能把“哪类记忆能力被哪个设计激活”讲成机制性故事，是论文的亮点。再加一个回归测试：原 seen_valset（无
  instruction_units）上带记忆模块跑——模块在 identity-at-init 下应退化为 no-op，性能不降，证明记忆模块不伤害基础导航。

  过程指标（除任务成功率外）：gate 的 PR-AUC（vs mp 真值）、unit→mem 检索 P/R、重访识别
  ROC——训练曲线早期能靠这些诊断问题出在哪一环。

************************************************************************************************************************************

不改代码。按“从原始 PNG 到 key_frame 训练跑通”的依赖链，清单如下：
     
  A. 数据侧（你的转换器要产出的东西，每个 episode 目录内）

  1. merged_data.json（划分文件指向它，训练唯一入口）。必须包含原始格式全部字段：
     - conversations：单条 human turn，<image>\n 开头 + 指令全文。⚠️  格式陷阱：训练侧 refine_prompt=True 会截取 "degrees from you." 之后的部分当
       guided_prompt（Q-Former 视觉条件化用）——你的记忆指令模板要么保留“…degrees from you.”这个锚点句式（放在任务描述前），要么生成后验证
       preprocess_imgsp_uav L618-626 对无锚点文本的行为
     - trajectory：每帧一行 ≥6 列 [x,y,z,roll,pitch,yaw]（orientation 取 trajectory[frame-1, 3:6]）。⚠️  坐标语义（相对/世界）请对照原始
       Model/LLaMA-UAV/tools/generate_merged_json.py 的产出对齐——load 时有基于 trajectory[-1] 的旋转重定向
     - length（=帧数）、image_feature_path（⚠️  容易漏：dataset 用 "image_feature_path" in sources[0] 选分支，缺了直接走错分支）
  2. rgb_imgs.tensor：[T×5, 3, H, W]，每帧 5 个相机视图按管线期望的相机顺序堆叠、过 CLIP processor——直接改造
     Model/LLaMA-UAV/tools/preprocess_image2tensor.py 最稳（dtype/分辨率/相机序都对齐）。depth 目录训练不需要
  3. instruction_units.json（key_frame 辅助监督专用）：沿用 6 字段 schema + 新增 traj_idx（0-based，merged_data 行坐标），每个 mp 一个 unit、按 traj_idx
     升序；environment 字段是实际被 tokenize 的（不是 text），要写成有区分度的英文短语（"a red car", "the second intersection"），≤32 token
  4. 帧号坐标一致性：如果你的 merged_data 不做子采样（trajectory.json 行=帧 1:1），则 traj_idx 直接用 memory_points 的值；一旦有子采样必须换算——这是
     key_frame 标签正确性的命门

  B. 训练启动（零代码改动，等数据 + 空闲 GPU）

  --data_path data_memory/memory_dataset/<task>/trainset.json   # 或合并版（见 C-1）
  --dataset_path /data6/shared/TravelUAV_memory
  --model_name_or_path <stage-1 的 every_frame_hidden_states checkpoint>   # 6 卡那个跑完后
  --memory_type hidden_states --memory_mode key_frame
  --gate_loss_weight 0.5 --align_loss_weight 0.5
  --output_dir <新目录>        # 必须！auto-resume 会吃掉同目录旧 checkpoint
  其余 freeze/lr_multi 配置不变。
  
  C. 两个决策项

  1. 多任务怎么训：现在每个任务一个划分文件夹。四个任务合训只需把四个 trainset.json 拼接成一个文件（格式是平铺
     list，纯文本级合并，无需改代码）；还是按任务分训——建议合训（counting 只有 ~4k 帧，单独训不划算）
  2. 初始化：等 stage-1（every_frame+hidden_states）跑完从它起步（推荐），还是直接从 lora32-merged 起（不等 6 卡训练结束）

  D. 数据就绪后的冒烟流程（建议顺序）

  1. 重跑 generate_memory_splits.py——这次 merged_data.json 已存在，脚本内置的长度一致性校验会自动抓 trajectory/merged 不对齐的 episode（第一道防线）
  2. 单任务 ~20 步冒烟，看四个仪表：is_mp 正例比例合理（约 1-2%，即 N_mp/T）、BCE/InfoNCE 有限且下降、units_mask 全 True、loss 起点不爆炸（β=γ=0
     恒等初始化保证 ≈ stage-1 水平）
  3. 最直观的筛选正确性检查：训几百步后打印 bank_scores 的 top-w 帧号 vs 该 episode 的 traj_idx 集合的重合率（需要时我给你加一行调试打印）

  E. （顺带提醒，训练不需要）eval 侧将来要补的

  data_memory/meta/ 还是空的（要 map_spawnarea_info.json/object_description.json 对应 5 个新地图）；AirVLNSimulatorServerTool.py 的 env_exec_path_dict
  需要有这 5 个地图的 UE 环境二进制。这些等训练通了再弄。


    跑通还差什么（按优先级）

  ┌─────┬─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┬────────────────────────────┐
  │  #  │                                                                                                                      事项                                                                                                                    │           谁做             │
  ├─────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼────────────────────────────┤
  │ 1   │ 3 张地图的 UE 打包：LondonStreet / NordicHarbour / BrushifyUrban 需放到 /data6/shared/TravelUAV_env/closeloop_envs/<name>/Binaries/Linux/<name> + 同名 .sh（目录写入需 sudo，模板照抄 ModularPark.sh）。放好前 eval 只能覆盖 ModularPark +             │ 你（UE 侧）                 │
  │     │ ModernCityDowntown（约 40% 数据）                                                                                                                                                                                                             │                           │
  ├─────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼────────────────────────────┤
  │ 2   │ valset 划分：目前只有 trainset.json，正式评测数字需要独立划分                                                                                                                                                                                      │ 你定方案后我可以写切分脚本     │
  ├─────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼────────────────────────────┤
  │ 3   │ simulator server 重启：注册表改了要重启才认识新地图——但会杀掉正在跑的旧 eval 的模拟器，等它跑完/停掉再重启服务器                                                                                                                                           │ 你择时                     │
  ├─────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼────────────────────────────┤
  │ 4   │ model_path 指向：eval_memory.sh 里现在指向 stage-2 训练输出目录，训练完成后确认该目录保存了可加载的完整模型（save_steps 800 会自动存）                                                                                                                     │ 等训练                     │
  └─────┴─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┴────────────────────────────┘

  两个默认语义决策（已按此实现，不同意可改）

  1. 终点/成功判定 = 到 GT 轨迹终点的距离（PEA 返航任务的终点就是起点 ✓；sequence 的终点在末记忆点附近 ✓）
  2. PEA 无终点地标 → Dino 判停不触发，靠 maxWaypoints/stuck 结束——如果你希望 PEA 判停也用地标（比如最后路过的地标），说一声我来改

************************************************************************************************************************************  

  两个遗留事项（到时候找我了）

  1. B2 的 eval 前需要 merge：训练产物是 PeftModel（adapter）格式，需要适配 tools/merge_lora_checkpoint.py 转成可 from_pretrained 的全量模型（B1 无此问题，直接可 eval）
  2. eval 配对：eval_memory_sequence.sh 换 --model_path 指向 B2/B1 输出 + 换 --eval_save_path（如 memory_sequence/baseline_B2）即可

  到这一步，你的实验矩阵齐了：原始模型（未训练）→ B1（同预算无记忆）→ B2（强微调无记忆）→ key_frame（记忆模块），四个点在同一个 benchmark 上可比较。

  1. 不要在训练运行中修改数据集文件——训练在实时读它们；下轮训练前的“合成尾巴”（episode 末尾静止步，闭悬停分布缺口）在 collator 层做，不动数据
  2. B2 训练完成后 eval 前需要 merge LoRA（到时候找我了）

  下一步就绪的操作：等 key_frame 训完 → 跑 B2/B1 基线 → eval_memory_sequence.sh 正式跑 sequence（30 episodes）→ memory_metric.sh 出第一份记忆指标表。

************************************************************************************************************************************  
