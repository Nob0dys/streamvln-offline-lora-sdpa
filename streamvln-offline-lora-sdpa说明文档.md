# treamvln-offline-lora-sdpa说明文档

## 1. 目标与范围
- 训练数据：`/home/ubuntu/dataset/VLN-Trajectory-Data/R2R`
- 测试数据：`/home/ubuntu/dataset/VLN-Trajectory-Data/R2R/offline_r2r_val_unseen`
- 训练要求：在现有 StreamVLN 训练链路中加入 LoRA，并覆盖 `LLM + projector + ViT最后N层`
- 测试要求：不使用 Habitat SR/SPL，改为离线 `4动作分类 accuracy`
- 注意：保留原有仿真评测代码；新增离线 accuracy 入口

## 2. 本次代码改动

### 2.1 LoRA能力扩展（训练）
- 修改文件：`streamvln/args.py`
- 新增参数：
  - `lora_include_mm_projector`
  - `lora_include_vision_tower`
  - `lora_vision_tower_last_n_layers`
  - `lora_disable_bnb`

- 修改文件：`streamvln/streamvln_train.py`
- 关键改动：
  - 新增可配置 LoRA 目标模块选择器：`find_lora_target_modules(...)`
  - 新增 LoRA 注入封装：`apply_lora_adapters(...)`
  - LoRA 注入时机后移到视觉模块初始化之后，保证 ViT 模块可命中
  - 增加 PEFT bitsandbytes 兼容绕过（`lora_disable_bnb=True` 默认开启）
  - 当 `mm_tunable_parts` 与 LoRA 同时使用时，自动追加 `mm_lora_layer`，避免 LoRA 参数被冻结

### 2.2 离线测试指标切换（4动作accuracy）
- 新增文件：`streamvln_ext/entrypoints/eval_offline_action_acc_ext.py`
  - 自回归离线评测入口（保留）
- 新增文件：`streamvln_ext/entrypoints/eval_offline_action_acc_tf_ext.py`
  - teacher-forcing 离线评测入口（用于完整跑）

- 修改文件：`test_r2r_offline_action_acc.sh`
  - 新增 `EVAL_MODE`：`teacher_forcing` / `autoregressive`
  - 默认使用 `teacher_forcing` 完成全量评测
  - 导出 `STREAMVLN_EXT_FLAGS`，保证 token pruning 开关状态可追溯

- 新增文件：`train_r2r_offline_lora_sdpa.sh`
  - 离线 LoRA + SDPA 训练脚本
  - 导出 `STREAMVLN_EXT_FLAGS`

## 3. conda streamvln 环境版本
- 环境 Python：`3.9.23`
- 完整快照文件：`experiments_ext/results/streamvln_env_pip_freeze_20260417.txt`（201行）

关键版本（本次实际运行环境）：
- `torch==2.8.0+cu128`
- `torchvision==0.23.0+cu128`
- `transformers==4.45.1`
- `tokenizers==0.20.3`
- `peft==0.17.1`
- `deepspeed==0.14.4`
- `bitsandbytes==0.41.0`
- `accelerate==1.10.1`
- `datasets==4.5.0`
- `numpy==1.26.4`
- `scipy`（见 freeze 文件）
- `omegaconf==2.3.0`
- `triton==3.4.0`

## 4. 数据集路径与结构

### 4.1 训练集
- 路径：`/home/ubuntu/dataset/VLN-Trajectory-Data/R2R`
- 结构：
  - `annotations.json`（软链接到 `annotations_v1-3.json`）
  - `images/`
- 样本数：`10819`
- 字段：`['actions', 'id', 'instructions', 'video']`

### 4.2 测试集
- 路径：`/home/ubuntu/dataset/VLN-Trajectory-Data/R2R/offline_r2r_val_unseen`
- 结构：
  - `annotations.json`
  - `images/`
- 样本数：`1839`
- 字段：`['actions', 'id', 'instruction', 'video']`

### 4.3 字段兼容
- 已在离线评测中兼容 `instructions` 与 `instruction`
- 动作归一化：去首位 `-1`，动作空间限制到 `{0,1,2,3}`

## 5. 与原始仓库的差异（本工作相关）
原始仓库参考：`https://github.com/InternRobotics/StreamVLN`

本次关键差异（与离线 LoRA + SDPA 需求相关）：
- 新增离线 action accuracy 评测入口（不依赖 Habitat 指标）
- 新增 LoRA 目标范围控制，支持 `LLM + projector + ViT最后N层`
- LoRA 注入从“初始化前”调整为“视觉模块初始化后”
- 增加 PEFT+bnb 兼容绕过，解决当前机器 bnb CUDA 版本不匹配导致的注入失败
- 新增离线训练/测试脚本（含 token pruning 开关导出）

## 6. 训练执行记录（完整跑）

### 6.1 命令
- 脚本：`train_r2r_offline_lora_sdpa.sh`
- 运行时间点：`2026-04-17`
- 输出目录：`checkpoints/streamvln_offline_lora_sdpa_20260417_124723`

### 6.2 关键参数
- `attn_implementation=sdpa`
- `lora_enable=True`
- `lora_r=64`
- `lora_alpha=16`
- `lora_dropout=0.05`
- `lora_target_modules=q_proj,k_proj,v_proj,o_proj,up_proj,down_proj,gate_proj`
- `lora_include_mm_projector=True`
- `lora_include_vision_tower=True`
- `lora_vision_tower_last_n_layers=2`
- `mm_tunable_parts=mm_lora_layer`
- `max_steps=100`
- `num_train_epochs=1`
- `per_device_train_batch_size=1`
- `gradient_accumulation_steps=4`
- `learning_rate=1e-4`

### 6.3 LoRA命中统计（训练日志证据）
- `LoRA target module stats: llm=196, projector=2, vision=12, total=210`
- 证据位置：`checkpoints/streamvln_offline_lora_sdpa_20260417_124723/training.log`

### 6.4 训练耗时与结果
- 脚本统计耗时：`training_elapsed_seconds=287`
- Trainer统计：
  - `train_runtime=270.5874`
  - `train_steps_per_second=0.37`
  - `train_loss=0.17643695712089538`
- 模型保存目录：`checkpoints/streamvln_offline_lora_sdpa_20260417_124723`

## 7. 测试执行记录（完整跑）

### 7.1 命令
- 脚本：`test_r2r_offline_action_acc.sh`
- 模式：`EVAL_MODE=teacher_forcing`
- 模型：`checkpoints/streamvln_offline_lora_sdpa_20260417_124723`
- 数据：`/home/ubuntu/dataset/VLN-Trajectory-Data/R2R/offline_r2r_val_unseen`
- 输出目录：`experiments_ext/results/offline_action_acc_20260417_173843`

### 7.2 指标定义
- 指标名：`offline_action_micro_accuracy_min_len_teacher_forcing`
- 对每条样本从预测/标注序列中解析 `STOP/↑/←/→` 映射到 `{0,1,2,3}`
- 使用 `min_len` 对齐比较，汇总 micro accuracy
- 同时统计每类动作 accuracy

### 7.3 完整测试结果
- `num_episodes_eval=1839`
- `num_episodes_error=0`
- `num_actions_compared=67826`
- `num_actions_correct=38700`
- `overall_action_acc=0.5705776545867367`
- `per_class_action_acc`:
  - `0(STOP)=0.0`
  - `1(↑)=0.7406973878758009`
  - `2(←)=0.4365308523152604`
  - `3(→)=0.3895558223289316`
- 评测耗时：
  - 评测核心：`elapsed_seconds=729.3663284778595`
  - 脚本总耗时：`eval_elapsed_seconds=755`

### 7.4 结果文件
- `experiments_ext/results/offline_action_acc_20260417_173843/summary.json`
- `experiments_ext/results/offline_action_acc_20260417_173843/predictions.jsonl`
- `experiments_ext/results/offline_action_acc_20260417_173843/eval.log`
- `experiments_ext/results/offline_action_acc_20260417_173843/timing.txt`

## 8. Token Pruning 状态
- 本次训练与测试均显式关闭：
  - `enable_sliding_kv=false`
  - `enable_memory_loss=false`
  - `enable_voxel_proxy=false`
  - `enable_token_selection=false`
  - `enable_dynamic_memory=false`
  - `enable_multiscale_memory=false`
  - `enable_voxel_rgbd=false`
- 结论：本次结果是 `streamvln-offline-lora-sdpa`（无 token pruning）基线

## 9. 总耗时汇总
- 完整训练：`287 秒`
- 完整测试：`755 秒`
- 端到端（训练+测试）：`1042 秒`（约 `17.37 分钟`）

## 10. 一键复现实验

### 10.1 训练
```bash
MODEL_PATH=/home/ubuntu/model/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3 \
VIDEO_FOLDER=/home/ubuntu/dataset/VLN-Trajectory-Data/R2R \
/home/ubuntu/project/StreamVLN/train_r2r_offline_lora_sdpa.sh
```

### 10.2 测试
```bash
MODEL_PATH=/home/ubuntu/project/StreamVLN/checkpoints/streamvln_offline_lora_sdpa_20260417_124723 \
EVAL_MODE=teacher_forcing \
MAX_EPISODES=0 \
/home/ubuntu/project/StreamVLN/test_r2r_offline_action_acc.sh
```

## 11. 显存与 Batch Size 记录（新增）

### 11.1 训练
- batch size：
  - `per_device_train_batch_size=1`
  - `gradient_accumulation_steps=4`
  - `global_batch_size=4`
- 显存峰值：`83033 MiB`（约 `81.09 GiB`）

### 11.2 测试
- batch size：
  - `batch_size=1`（逐条样本推理）
- 显存峰值：`58454 MiB`（约 `57.08 GiB`）

## 12. 为什么使用 LoRA 后训练仍接近 81GiB（说明）

- 结论：在当前这套配置下，启用 LoRA 后训练显存仍接近 `81 GiB` 是正常现象。
- 直接证据：训练实测峰值为 `83033 MiB`（约 `81.09 GiB`）。
- 原因说明：
  - LoRA 主要减少的是“可训练参数”和“优化器状态”的开销。
  - 训练显存的大头通常仍是前向/反向过程中的激活占用，尤其在多模态与长序列输入场景下更明显。
  - 当前配置包含较重的视觉与上下文输入（如较长 `model_max_length`、多帧与历史步），因此总显存仍高。

## 13. 降显存建议（按优先级）

1. 优先降低 `model_max_length`。
2. 降低 `num_frames` 与 `num_history`。
3. 保持 `per_device_train_batch_size=1` 的同时，继续从输入规模而非 batch 侧减负。
4. 评估 QLoRA/量化训练路径（需先解决当前环境的 bitsandbytes 兼容问题）。
