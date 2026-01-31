# Stego Lab (信息隐藏实验平台)

**Stego Lab** 是一个完整、可复现的空域图像信息隐藏（Steganography）算法实验框架。本项目旨在提供标准化的实验流程，涵盖从数据预处理、批量嵌入实验、指标计算到自动化绘图与结果可视化的全套解决方案。

支持的算法包括 **LSB Replacement (LSBR)**、**LSB Matching (LSBM)**、**LSBM Revisited** 以及 **EMD (Exploiting Modification Direction)**。

---

## 目录

- [环境与依赖](#一环境与依赖)
- [项目目录结构](#二项目目录结构)
- [快速开始](#三快速开始)
  - [数据预处理](#1-数据预处理)
  - [实验配置](#2-实验配置)
  - [运行实验](#3-运行实验-核心)
  - [结果可视化](#4-结果可视化)
- [支持的方法](#四支持的方法)
- [输出说明](#五输出说明)
- [实验复现建议](#实验复现建议)

---

## 一、环境与依赖

本项目基于 **Python 3.9** 开发，建议使用 Conda 管理虚拟环境。

### 1. 创建环境

```bash
conda create -n stego python=3.9
conda activate stego
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖库包括：`numpy`、`pandas`、`pillow`、`matplotlib`、`pyyaml`。

---

## 二、项目目录结构

```text
stego_lab/
├─ config/                 # 实验配置文件
│  └─ default.yaml         # 默认参数配置
├─ data/
│  ├─ raw_images/          # 原始图片输入
│  └─ processed_images/    # 预处理后的灰度图像
├─ tools/
│  └─ preprocess_images.py # 图像预处理脚本
├─ methods/                # 隐写算法实现
│  ├─ lsbr.py
│  ├─ lsbm.py
│  ├─ lsbm_revisited.py
│  └─ emd.py
├─ metrics/                # 指标计算模块
├─ plots/                  # 绘图与可视化模块
│  ├─ plot_curves.py
│  └─ sample_visuals.py
├─ output/                 # 实验输出（自动生成）
└─ main.py                 # 实验主入口
```

---

## 三、快速开始

所有命令均在项目根目录 `stego_lab/` 下执行。

### 1. 数据预处理

将原始图片放入 `data/raw_images/`，运行以下命令进行统一尺寸的灰度化预处理：

```bash
python tools/preprocess_images.py   --raw_dir data/raw_images   --out_dir data/processed_images   --size 512   --resize crop_square
```

参数说明：

- `--size`：目标尺寸（默认 512）
- `--resize`：缩放策略
  - `crop_square`：保持比例并中心裁剪（推荐）
  - `square`：强制拉伸
  - `none`：保持原尺寸

---

### 2. 实验配置

编辑 `config/default.yaml`：

```yaml
seed: 2026
alpha_list: [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
repeat: 5
methods: [lsbr, lsbm, lsbm_revisited, emd]
data_dir: data/processed_images
output_dir: output
```

---

### 3. 运行实验（核心）

```bash
python main.py --config config/default.yaml
```

执行流程：

1. 加载配置并锁定随机种子
2. 遍历所有图片、嵌入率与算法
3. 多次随机嵌入并计算指标
4. 输出明细与统计结果

生成文件：

- `output/results_long.csv`
- `output/results_agg.csv`

---

### 4. 结果可视化

#### A. 批量曲线图

```bash
python -m plots.plot_curves
```

输出：`output/figures/curve_*.png`

#### B. 单样本详细可视化

```bash
python -m plots.sample_visuals   --image "01_xxxx.png"   --alpha 0.20
```

输出：`output/figures/samples_<id>_alpha_0.20/`

---

## 四、支持的方法

| 方法 ID | 全称 | 说明 |
|------|------|------|
| lsbr | LSB Replacement | 直接替换最低有效位 |
| lsbm | LSB Matching | 随机 ±1 匹配 |
| lsbm_revisited | LSBM Revisited | 成对嵌入优化 |
| emd | Exploiting Modification Direction | 高嵌入效率分组方法 |

---

## 五、输出说明

- **results_long.csv**：逐次实验明细
- **results_agg.csv**：聚合统计结果（均值、方差）
- **config_snapshot.yaml**：运行配置快照
- **figures/**：所有生成图表

---

## 实验复现建议

1. 保留 `config_snapshot.yaml`
2. 使用 `results_agg.csv` 绘制最终图表
3. 可视化分析时固定随机种子以保持一致性
