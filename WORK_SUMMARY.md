# 项目工作记录（详细版）

## 0. 文档目的
本文档记录本次“知识发现作业”项目的完整实施过程、关键决策、代码改动、产出文件与复现方式，便于：
- 课程汇报与答辩时作为过程依据
- 小组成员协作时快速同步状态
- 后续实验迭代保持可复现

---

## 1. 项目背景与任务定义
- 任务方向：数据挖掘与医疗（胸部 X 光肺炎识别）
- 问题类型：二分类（`NORMAL` vs `PNEUMONIA`）
- 基本目标：
  1. 完成数据挖掘流程（数据理解、清洗、分析、可视化）
  2. 建立可运行基线模型并输出指标与图表
  3. 建立可复现的一键执行脚本

---

## 2. 环境检查与可用资源

### 2.1 GPU/CUDA 检查结论
- 设备：`NVIDIA GeForce RTX 4060 Laptop GPU`
- 驱动/CUDA（系统侧）可用
- 最终确定可用训练环境：`rapids-24`

### 2.2 环境问题排查
- 本机存在多个 Python/虚拟环境，部分环境 `torch` 为 CPU 版，或存在 DLL 导入问题
- 最终统一采用：`D:\anaconda\envs\rapids-24`

---

## 3. 数据集核查与路径规范化

### 3.1 目录与数据完整性检查
- 有效数据根目录：`archive/chest_xray`
- 检测到嵌套重复目录：`archive/chest_xray/chest_xray`
- 检测到无效解压残留：`archive/chest_xray/__MACOSX`
- 处理原则：训练仅使用 `archive/chest_xray`

### 3.2 样本规模统计
- `train`: 5216
  - NORMAL: 1341
  - PNEUMONIA: 3875
- `val`: 16
  - NORMAL: 8
  - PNEUMONIA: 8
- `test`: 624
  - NORMAL: 234
  - PNEUMONIA: 390
- `total`: 5856

### 3.3 数据特征与风险
- 类别不平衡（train 中 P/N ≈ 2.8896）
- `val` 极小（仅 16 张），可能导致验证指标波动较大

---

## 4. 基线工程搭建

### 4.1 项目结构搭建
已搭建：
- `src/chest_xray_cls/`（核心代码）
- `scripts/`（运行脚本）
- `configs/`（配置说明）
- `outputs/`（实验产物）

### 4.2 关键源码文件
- 训练入口：`scripts/train.py`
- 数据模块：`src/chest_xray_cls/data.py`
- 模型模块：`src/chest_xray_cls/model.py`
- 训练流程：`src/chest_xray_cls/train.py`
- 数据挖掘流程：`src/chest_xray_cls/data_pipeline.py`

### 4.3 基线模型设定
- 模型：`ResNet18`
- 权重：ImageNet 预训练（默认开启）
- 分类头：替换为 2 类输出
- 损失：加权交叉熵（针对类别不平衡）
- 优化器：`AdamW`

---

## 5. 一键脚本与稳定性修复

### 5.1 新增脚本
- PowerShell 一键训练：`scripts/run.ps1`
- Bash 一键训练：`scripts/run.sh`

### 5.2 重点修复问题
在多轮运行中处理了以下问题：
1. 训练进程与日志不同步（父进程提前返回）
2. 训练结束后 `summary.json` 缺失
3. 进度输出不可见或仅结束后回放
4. PowerShell 下退出码/格式字符串异常

### 5.3 当前脚本能力
- 显示训练开始/结束时间与总耗时
- 导出结果图与 JSON 到 `export/`
- 记录日志到 `outputs/.../logs/`
- 支持参数化配置（batch、worker、augmentation 等）

---

## 6. GPU 利用优化（训练性能）
已实现以下优化项：
- AMP 混合精度（可开关）
- `torch.backends.cudnn.benchmark=True`
- `channels_last` 内存格式
- DataLoader 优化：
  - `persistent_workers`
  - `prefetch_factor`
  - `pin_memory`

默认建议参数（4060）：
- `BatchSize=64`
- `NumWorkers=4`

---

## 7. 数据增强改造（已完成）

### 7.1 增强策略分级
新增 `--aug-level` / `-AugLevel`：
- `light`
- `medium`
- `strong`

### 7.2 增强操作（按强度递增）
- `RandomResizedCrop`
- `RandomHorizontalFlip`
- `RandomRotation`
- `RandomAffine`
- `GaussianBlur`（strong）
- `RandomErasing`（train only）

说明：增强仅作用于训练集；验证/测试集保持标准预处理，避免评估污染。

---

## 8. 数据挖掘流程（CRISP-DM）实现

### 8.1 已实现步骤
1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling Baseline（与训练脚本联动）
5. Evaluation（数据与模型两个层面）
6. 结果沉淀与复现

### 8.2 数据处理产出
目录：`outputs/data_mining/`

核心文件：
- `data_report.json`
- `manifest_full.csv`
- `manifest_clean.csv`
- `manifest_clean_with_label_id.csv`（NORMAL=0, PNEUMONIA=1）
- `manifest_train.csv`
- `manifest_val.csv`
- `manifest_test.csv`
- `duplicate_sha_groups.csv`
- `cross_split_duplicate_sha_groups.csv`

### 8.3 数据质量结论
- 非法扩展名：0
- 不可读图像：0
- 重复 SHA1 组：30
- 跨 split 重复组：0（未发现明显数据泄漏）

---

## 9. 可视化成果（可直接用于 PPT）
位于：`outputs/data_mining/`

已生成图：
- `class_distribution.png`
- `class_distribution_stacked.png`
- `overall_class_pie.png`
- `resolution_scatter.png`
- `resolution_hist.png`
- `aspect_ratio_hist.png`
- `filesize_hist.png`
- `sample_montage.png`
- `normal_pneumonia_examples.png`
- `augmentation_preview.png`

另有训练评估图（位于 `outputs/baseline/export/`）：
- `loss_curve.png`
- `acc_curve.png`
- `confusion_matrix.png`
- `roc_curve.png`

---

## 10. 当前训练结果（阶段性）
一次完整 baseline 结果（用户提供输出）：
- `best_val_auc = 1.0`
- `test_loss = 1.0245`
- `test_acc = 0.7548`
- `test_auc = 0.9405`

说明：AUC 较高，ACC 相对一般，反映阈值下分类表现仍有优化空间（可做阈值分析/校准）。

---

## 11. 复现命令（当前可直接运行）

### 11.1 训练
```powershell
.\scripts\run.ps1 -Epochs 12 -BatchSize 64 -NumWorkers 4 -AugLevel medium
```

### 11.2 数据挖掘流程
```powershell
D:\anaconda\Scripts\conda.exe run -n rapids-24 python scripts/data_pipeline.py --data-root archive/chest_xray --out-dir outputs/data_mining
```

---

## 12. 建议的下一步实验
1. 增强强度对照：`light/medium/strong` 三组对比
2. 学习率与 batch 对照：控制变量做 2x2 网格
3. 模型对照：ResNet18 vs DenseNet121 vs EfficientNet-B0
4. 阈值调优：基于 ROC/PR 选择业务导向阈值
5. 小验证集问题：补做 K-fold 或重划验证集

---

## 13. 附：文档与报告文件
- 总结报告：`WORK_SUMMARY.md`
- 数据挖掘报告：`outputs/data_mining/DATA_MINING_REPORT.md`
- 数据挖掘讲稿：`outputs/data_mining/PPT_DATA_MINING_SECTION.md`

