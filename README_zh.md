# CrossStop-Net

*Learning Where to Continue and Where to Stop for Camouflaged Object Detection*

[English](README.md) · [论文结果](#benchmarks) · [图片推理](#quick-start) · [训练](#training)

本仓库提供 CrossStop-Net 的 PyTorch 实现，用于从单张 RGB 图像中分割伪装目标。

### 论文资源下载 · 518 × 518 · 第 50 轮

| 文件 | 下载地址 | 大小 |
| :--- | :--- | ---: |
| 任务权重 | [GitHub](weights/crossstop-518-e50.safetensors) · [Hugging Face](https://huggingface.co/Cherxy/CrossStop-Net/blob/main/crossstop-518-e50.safetensors) | 12.64 MB |
| 论文表 1 评测用概率图 | [Google Drive](https://drive.google.com/file/d/1I83NiLtZqWSoLRWP_a59l9520Rh8axCn/view?usp=drive_link) · [SHA-256 校验值](resources/predictions.sha256) | 127.33 MB |

GitHub 和 Hugging Face 上的任务权重完全一致。克隆本仓库后，只需另外[下载冻结的 EVA-02 Large 主干](#quick-start)。访问 Hugging Face 和 Google Drive 链接需要相应权限。

压缩包按测试集分为四个目录，共 6,473 张原图尺寸的灰度 PNG。复现[论文表 1](#benchmarks) 时请直接使用这些概率图，无需预先二值化。

![CrossStop-Net 网络结构](assets/framework.png)

我们冻结 EVA-02 Large 的主干参数，每 6 个 Transformer 块共享一个[伪装关系适配器（CRA）](model/adapter.py)。CRA 根据相邻图像块是否跨越目标轮廓，调整两者之间的特征传递。第 6、12、18、24 层的输出经[特征融合](model/model.py)后送入解码器。

[方向转移解码器（DTD）](model/relations.py)预测相邻像素间保持原类别、进入前景和离开前景的概率，再用这组概率对掩码做两次细化。

目标内部的纹理有时比轮廓更明显。训练时，[轮廓与纹理竞争损失（CTC）](objectives.py)鼓励模型给真实轮廓更高的退出得分。

<a id="benchmarks"></a>
## 论文结果

CrossStop-Net 的可训练参数量为 3.16M。下表摘自论文表 1，四个测试集均使用第 50 轮权重，输入分辨率为 518 × 518。

| 数据集 | S<sub>m</sub> ↑ | 平均 F<sub>β</sub> ↑ | 平均 E<sub>φ</sub> ↑ | MAE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| CAMO | 0.917 | 0.903 | 0.957 | 0.026 |
| CHAMELEON | 0.932 | 0.911 | 0.971 | 0.017 |
| COD10K | 0.916 | 0.880 | 0.966 | 0.014 |
| NC4K | 0.922 | 0.911 | 0.962 | 0.022 |

评测使用单尺度推理得到的概率图，未做翻转增强。训练期间每轮在 CAMO 上验证。COD10K 使用完整测试集，其中有 7 张图像也出现在训练集中。

<a id="visual-results"></a>
![CAMO 和 COD10K 上的分割结果。前三列依次为原图、标注和 CrossStop-Net 的预测。](assets/comparison.png)

<a id="quick-start"></a>
## 图片推理

实验环境为 Linux、Python 3.10、PyTorch 2.5.1 和 timm 1.0.28。

```bash
git clone https://github.com/Cherxy/CrossStop-Net.git
cd CrossStop-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`weights/` 下的 12.6 MB 文件包含适配器、融合层和解码器的权重。[EVA-02 Large 主干权重](https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/blob/main/model.safetensors)需单独下载。

```bash
mkdir -p checkpoints
curl -fL --retry 3 \
  https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/resolve/main/model.safetensors \
  -o checkpoints/eva02_large_patch14_448.safetensors
sha256sum -c resources/weights.sha256
```

本地已有主干权重时，可将环境变量 `EVA02_WEIGHTS` 指向该文件，跳过上面的下载步骤。

将 `bird.jpg` 换成单张图片或整个目录的路径。[`predict.py`](predict.py) 会创建输出目录，若目录已存在，请换个名字。

```bash
python predict.py bird.jpg demo_out
```

输出的概率图 `demo_out/soft/bird.jpg.png` 和二值掩码 `demo_out/binary/bird.jpg.png` 均与原图同尺寸。概率大于 0.5 的像素判为前景。用 CPU 推理时加上 `--device cpu`。

## 数据准备

训练集包含 CAMO 的 1,000 张图像和 COD10K 的 3,040 张图像。数据默认放在仓库同级的 `Datasets/` 下，也可通过 `COD_DATA_ROOT` 指定数据目录。

```text
Datasets/
├── COD-TrainDataset/
│   ├── Imgs/
│   └── GT/
└── COD-TestDataset/
    ├── CAMO/         {Imgs, GT}
    ├── CHAMELEON/    {Imgs, GT}
    ├── COD10K/       {Imgs, GT}
    └── NC4K/         {Imgs, GT}
```

图像和掩码按文件名配对，例如 `Imgs/bird.jpg` 对应 `GT/bird.png`。

<a id="training"></a>
## 训练

论文实验使用单张 NVIDIA V100，批量大小为 16，共训练 50 轮。优化器为 AdamW，学习率从 `1e-4` 余弦衰减至 `5e-6`。完整配置见 [config.py](config.py)。

```bash
python train.py
```

训练中断后，运行 `python train.py --resume` 从 `Model_Last.pth` 续训。论文主表使用最后一轮的 `Model_Last.pth`。`Model_Best.pth` 保存的是 CAMO 上 S-measure 最高的一轮。

<details>
<summary>训练前检查与损失设置</summary>

`python smoke_test.py` 使用合成输入在 CPU 上检查适配器、解码器和损失反传，无需权重和数据。准备好主干权重、训练集和四个测试集后，可运行 `python check.py`，在 GPU 上用真实数据做两步训练检查。

随机种子为 42，使用混合精度，权重衰减为 `5e-4`，梯度范数上限为 0.5。[损失函数](objectives.py)由 BCE、IoU 损失和三项辅助损失组成。CRA、DTD、CTC 的权重分别为 0.10、0.10、0.05，CTC 的间隔为 0.5。

</details>

<a id="evaluation"></a>
## 评测

默认使用仓库自带的权重，在 CUDA 设备上对四个测试集做推理。

```bash
python test.py
python eval.py
```

[`test.py`](test.py) 将预测图写入 `results/`。[`eval.py`](eval.py) 按文件名匹配 `GT/` 中的标注，结果保存在 `eval/`。切换权重前请备份这两个目录，避免同名文件被覆盖。

<details>
<summary>评测并导出自己训练的第 50 轮权重</summary>

```bash
run=runs/CrossStop-EVAonly_large_adapter_518_s42
python verify.py
python test.py --checkpoint "$run/Model_Last.pth"
python eval.py
python verify.py --results
python export_weights.py "$run/Model_Last.pth" "$run/task.safetensors"
```

`verify.py` 需要完整的 50 轮训练记录。导出后，在 `predict.py` 或 `test.py` 的命令中加上 `--checkpoint "$run/task.safetensors"` 即可加载新权重。续训仍需保留 `Model_Last.pth`。

</details>

## 引用与致谢

[代码引用格式](README.md#citation)

适配器的阶段内共享方式沿用 EVANet 的设计。主干使用 [timm](https://github.com/huggingface/pytorch-image-models) 中的 [EVA-02](https://arxiv.org/abs/2303.11331)，评测采用 [PySODMetrics](https://github.com/lartpang/PySODMetrics)（[许可](py_sod_metrics/LICENSE)）。
