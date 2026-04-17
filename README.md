# StreamVLN Offline LoRA + SDPA

本仓库整理了 StreamVLN 在离线 R2R 数据上的 LoRA 训练与离线动作精度评测方案，核心目标是：

- 在离线轨迹数据上完成训练与测试闭环
- 训练侧引入 LoRA，覆盖 LLM + projector + ViT 最后 N 层
- 测试侧不再使用 Habitat SR/SPL，改为 4 动作分类 accuracy

## 1. 项目目标

- 训练数据：/home/ubuntu/dataset/VLN-Trajectory-Data/R2R
- 测试数据：/home/ubuntu/dataset/VLN-Trajectory-Data/R2R/offline_r2r_val_unseen
- 训练要求：LoRA 覆盖 LLM + projector + ViT 最后 N 层
- 测试要求：离线 4 动作分类 accuracy（STOP/↑/←/→）

## 2. 主要改动文件

- streamvln/args.py
  - 新增 LoRA 范围参数：lora_include_mm_projector, lora_include_vision_tower, lora_vision_tower_last_n_layers, lora_disable_bnb
- streamvln/streamvln_train.py
  - 新增 LoRA 目标模块筛选与注入封装
  - LoRA 注入时机后移到视觉模块初始化后
  - 增加 PEFT + bitsandbytes 兼容绕过
- streamvln_ext/entrypoints/eval_offline_action_acc_ext.py
  - 新增自回归离线动作 accuracy 评测
- streamvln_ext/entrypoints/eval_offline_action_acc_tf_ext.py
  - 新增 teacher-forcing 离线动作 accuracy 评测
- train_r2r_offline_lora_sdpa.sh
  - 一键离线 LoRA + SDPA 训练脚本
- test_r2r_offline_action_acc.sh
  - 一键离线动作 accuracy 测试脚本，支持 EVAL_MODE 切换
- streamvln-offline-lora-sdpa说明文档.md
  - 本次实验与实现细节说明文档

## 3. 环境信息

- Python: 3.9.23
- 关键版本：
  - torch==2.8.0+cu128
  - torchvision==0.23.0+cu128
  - transformers==4.45.1
  - tokenizers==0.20.3
  - peft==0.17.1
  - deepspeed==0.14.4
  - bitsandbytes==0.41.0

完整依赖快照见：experiments_ext/results/streamvln_env_pip_freeze_20260417.txt

## 4. 训练配置与结果

### 4.1 关键训练参数

- attn_implementation=sdpa
- lora_enable=True
- lora_r=64
- lora_alpha=16
- lora_dropout=0.05
- lora_target_modules=q_proj,k_proj,v_proj,o_proj,up_proj,down_proj,gate_proj
- lora_include_mm_projector=True
- lora_include_vision_tower=True
- lora_vision_tower_last_n_layers=2
- mm_tunable_parts=mm_lora_layer
- max_steps=100
- num_train_epochs=1
- per_device_train_batch_size=1
- gradient_accumulation_steps=4

### 4.2 训练产物与指标

- 输出目录：checkpoints/streamvln_offline_lora_sdpa_20260417_124723
- LoRA 命中统计：llm=196, projector=2, vision=12, total=210
- train_runtime=270.5874
- train_loss=0.17643695712089538
- training_elapsed_seconds=287

## 5. 测试配置与结果

### 5.1 评测口径

- 指标：offline_action_micro_accuracy_min_len_teacher_forcing
- 动作集合：STOP/↑/←/→ -> {0,1,2,3}
- 对齐方式：min_len micro accuracy

### 5.2 全量测试结果

- 输出目录：experiments_ext/results/offline_action_acc_20260417_173843
- num_episodes_eval=1839
- num_episodes_error=0
- num_actions_compared=67826
- num_actions_correct=38700
- overall_action_acc=0.5705776545867367
- per_class_action_acc:
  - STOP=0.0
  - ↑=0.7406973878758009
  - ←=0.4365308523152604
  - →=0.3895558223289316
- eval_elapsed_seconds=755

## 6. 显存与 Batch Size

### 6.1 训练

- per_device_train_batch_size=1
- gradient_accumulation_steps=4
- global_batch_size=4
- 峰值显存：83033 MiB（约 81.09 GiB）

### 6.2 测试

- batch_size=1（逐条样本推理）
- 峰值显存：58454 MiB（约 57.08 GiB）

## 7. 为什么 LoRA 后显存仍高

在当前配置下，启用 LoRA 后训练显存仍接近 81 GiB 属于正常现象：

- LoRA 主要降低可训练参数与优化器状态开销
- 训练显存大头通常仍是前向/反向激活，尤其是多模态和长序列输入
- 当前配置中 model_max_length、帧数和历史步设置较重

## 8. 降显存建议

1. 优先降低 model_max_length
2. 降低 num_frames 与 num_history
3. 在 per_device_train_batch_size=1 前提下继续缩小输入规模
4. 评估 QLoRA/量化训练（需先解决 bitsandbytes 兼容）

## 9. 快速复现

### 9.1 训练

```bash
MODEL_PATH=/home/ubuntu/model/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3 \
VIDEO_FOLDER=/home/ubuntu/dataset/VLN-Trajectory-Data/R2R \
./train_r2r_offline_lora_sdpa.sh
```

### 9.2 测试

```bash
MODEL_PATH=/home/ubuntu/project/StreamVLN/checkpoints/streamvln_offline_lora_sdpa_20260417_124723 \
EVAL_MODE=teacher_forcing \
MAX_EPISODES=0 \
./test_r2r_offline_action_acc.sh
```

## 10. 说明文档

更完整记录见：streamvln-offline-lora-sdpa说明文档.md