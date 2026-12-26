# CrossStop-Net

**Learning Where to Continue and Where to Stop for Camouflaged Object Detection**

[English](README.md) · [第 50 轮权重](weights/crossstop-518-e50.safetensors) · [模型入口](model/model.py) · [实验配置](config.py) · [原始指标](resources/summary.csv)

当动物身上的条纹比轮廓更清晰时，分割模型在哪里应该继续，在哪里应该停下？CrossStop-Net 先判断相邻图像块是否属于同一前景，再沿像素间的方向预测何处进入或离开前景。输入一张 RGB 图片，即可输出原图尺寸的概率图和二值掩码。

![CrossStop-Net 网络总览，展示四阶段共享适配器、特征融合、方向转移解码和训练损失](assets/framework.png)

## 🔥 版本说明

本仓库提供论文主表使用的 **518 × 518、第 50 轮**模型。Git 中的 12.6 MB 权重保留了训练得到的参数和融合层的统计量。推理还需要从下方链接下载一次冻结的 EVA-02 Large 主干。

## ✈ 模型架构

[`SaliencyModel`](model/model.py) 由冻结的 EVA-02 Large、四个阶段内共享的适配器、特征融合层和解码器组成。24 个 Transformer 块每 6 个共享一套 CRA，在第 6、12、18、24 层输出 37 × 37 的特征。四路特征投影、拼接并融合为 256 通道，再由 DTD 恢复到输入分辨率。总参数 307,212,362，其中可训练参数 **3,157,130，约占 1.03%**。

| 模块 | 作用 | 代码 |
| --- | --- | --- |
| **CRA** 伪装关系适配器 | 判断相邻图像块同为前景、跨越轮廓或同为背景，据此调整四邻域特征传递。 | [适配器](model/adapter.py) · [邻域关系](model/relations.py) |
| **DTD** 方向转移解码器 | 用 PixelShuffle 恢复像素分辨率，预测残差及继续、进入、退出三类转移，用同一组转移概率细化两次。 | [融合层](model/model.py) · [解码器](model/relations.py) |
| **CTC** 轮廓与纹理竞争损失 | 沿 8 个前景像素接 8 个背景像素的路径，鼓励真实轮廓处的退出得分高于内部强纹理边缘。仅在训练中使用。 | [损失函数](objectives.py) |

## ✈ 环境与权重

原实验使用 Linux、Python 3.10、PyTorch 2.5.1、timm 1.0.28 和单张 NVIDIA V100。训练和四个测试集的批量推理需要 CUDA，单图或目录预测支持 CPU。

```bash
git clone https://github.com/Cherxy/CrossStop-Net.git
cd CrossStop-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

CPU 自检使用合成输入，检查 CRA、DTD、CTC、空掩码处理和损失反传，无需数据集或预训练权重。

从 [timm 的 EVA-02 Large 页面](https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/blob/main/model.safetensors) 下载约 1.22 GB 的主干文件。下列命令会按默认路径保存并核对两个权重文件。

```bash
mkdir -p checkpoints
curl -fL --retry 3 \
  https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/resolve/main/model.safetensors \
  -o checkpoints/eva02_large_patch14_448.safetensors
sha256sum -c resources/weights.sha256
```

已有主干文件时，可以设置环境变量 `EVA02_WEIGHTS` 指向它。[加载程序](checkpoint.py) 会核验主干文件的 SHA-256 和任务权重的全部键名。

## ✈ 图片预测

将 `/path/to/images` 换成图片或目录路径，输出目录需尚未创建。

```bash
python predict.py /path/to/images demo_out
```

例如，输入 `bird.jpg` 会得到 `demo_out/soft/bird.jpg.png` 和 `demo_out/binary/bird.jpg.png`。先将 logits 插值到原图尺寸，再取 sigmoid。概率大于 0.5 的像素判为前景。使用 CPU 时可追加 `--device cpu`，全程无需标注。

## ✈ 数据准备与训练

请从各数据集的提供方获取图片和标注。默认将 `Datasets` 放在仓库的同级目录中。每个 `Imgs` 目录中的图片与 `GT` 中的掩码按文件主名配对。

```text
workspace/
├── CrossStop-Net/
└── Datasets/
    ├── COD-TrainDataset/
    │   ├── Imgs/
    │   └── GT/
    └── COD-TestDataset/
        ├── CAMO/         {Imgs, GT}
        ├── CHAMELEON/    {Imgs, GT}
        ├── COD10K/       {Imgs, GT}
        └── NC4K/         {Imgs, GT}
```

可将 `COD_DATA_ROOT` 设为实际的 `Datasets` 路径。训练集包含 CAMO 1,000 对和 COD10K 3,040 对，详见[数据清单](resources/manifest_4040.csv)。

```bash
python check.py
python train.py
```

`check.py` 用真实数据做两步 CUDA 自检。`train.py` 重新初始化任务模块，从第 1 轮开始联合训练。中断后可用 `python train.py --resume` 从已完成的最后一轮继续。

| 项目 | 论文设置 |
| --- | --- |
| 输入与训练 | 518 × 518，批量 16，50 轮，随机种子 42 |
| 优化器 | AdamW，学习率从 1e-4 余弦衰减至 5e-6，权重衰减 5e-4，梯度裁剪 0.5，混合精度 |
| 损失 | BCE + IoU 损失 + 0.10 CRA + 0.10 DTD + 0.05 CTC，间隔 0.5 |

实验目录为 `runs/CrossStop-EVAonly_large_adapter_518_s42/`。每轮在 CAMO 上监测，`Model_Best.pth` 记录 CAMO 的最高 S-measure。主表固定使用第 50 轮的 **`Model_Last.pth`**。

## ✈ 评测结果

使用仓库自带的任务权重评测四个数据集。

```bash
python test.py
python eval.py
```

| 数据集 | 图像数 | S-measure ↑ | 平均 F ↑ | 平均 E ↑ | MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAMO | 250 | 0.917 | 0.903 | 0.957 | 0.026 |
| CHAMELEON | 76 | 0.932 | 0.911 | 0.971 | 0.017 |
| COD10K | 2,026 | 0.916 | 0.880 | 0.966 | 0.014 |
| NC4K | 4,121 | 0.922 | 0.911 | 0.962 | 0.022 |

表中数值来自[原始评测汇总](resources/summary.csv)的 `soft/full` 行。单尺度、无翻转，对 8 位非恒定概率图逐图做最小最大归一化。F 和 E 在 256 个阈值上取平均，F 的 β² 为 0.3。CAMO 用于逐轮监测及最终报告。**完整 COD10K 测试集包含 7 张也出现在训练集中的图像。**

预测保存在 `results/COD/<实验名>/`，评测汇总在 `eval/<实验名>/summary.csv`。切换检查点前请备份已有结果，避免同名输出被覆盖。不同 GPU 和混合精度环境下的像素值可能有差异。

**权重核验。** 紧凑权重与指定主干组合后，555 个状态张量与第 50 轮完整检查点逐一相同。在 RTX 4090 上用一张 CAMO 图片对照，两种加载方式的概率图和二值图均完全一致。另从四个测试集各抽一张图片与 V100 存档比较，部分像素值存在差异。上表使用原 V100 评测结果。

<details>
<summary>评测自己训练的检查点并导出紧凑权重</summary>

```bash
run=runs/CrossStop-EVAonly_large_adapter_518_s42
python verify.py
python test.py --checkpoint "$run/Model_Last.pth"
python eval.py
python verify.py --results
python export_weights.py "$run/Model_Last.pth" "$run/task.safetensors"
```

导出脚本会逐项核对冻结主干，只保留训练得到的层与缓冲区。可向 `predict.py` 或 `test.py` 传入 `--checkpoint` 指定权重。断点续训须使用完整的 `Model_Last.pth`。

</details>

## ✈ 可视化结果

![首列为原图，第二列为标注，第三列为 CrossStop-Net 预测，后续各列为对比方法](assets/comparison.png)

橙色表示前景。第一行可以观察水果旁边的蝴蝶，第三行可以比较细长鱼体的分割完整性。

## ✈ 引用与致谢

代码引用格式见[英文首页](README.md)。模型沿用 EVANet 对 [EVA-02](https://arxiv.org/abs/2303.11331) 的阶段共享适配思路，使用 [timm](https://github.com/huggingface/pytorch-image-models) 构建主干。评测代码来自 [PySODMetrics](https://github.com/lartpang/PySODMetrics)，仓库保留了[上游许可](py_sod_metrics/LICENSE)。
