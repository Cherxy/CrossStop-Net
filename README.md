# CrossStop-Net

**Learning Where to Continue and Where to Stop for Camouflaged Object Detection**

[中文说明](README_zh.md) · [Model weights](weights/crossstop-518-e50.safetensors) · [Quick start](#quick-start) · [Results](#results) · [Visual comparison](#visual-results)

When the stripes on an animal stand out more than its silhouette, where should its mask end? CrossStop-Net learns which neighboring patches belong together and which pixel transitions leave the object. It takes one RGB image and returns a foreground probability map and a binary mask.

![CrossStop-Net architecture. A frozen EVA-02 encoder with four stage-shared adapters feeds a directional decoder. Contour–texture competition is used during training.](assets/framework.png)

## 🔥 News

The 518 × 518 model is available with **epoch 50 weights**, training and evaluation code, and [full-precision benchmark scores](resources/summary.csv). The 12.6 MB checkpoint contains the learned parameters and buffers. Download the frozen EVA-02 backbone once before inference.

## ✈ Overview

| Component | What it learns | Implementation |
| --- | --- | --- |
| **CRA** · Camouflage Relation Adapter | Predicts foreground, crossing and background relations between adjacent patches. Each group of six encoder blocks shares one adapter. | [Adapter](model/adapter.py) · [Patch messages](model/relations.py) |
| **DTD** · Directional Transition Decoder | Predicts a pixel residual and continue, enter and exit scores. It reuses the transition probabilities for two rounds of refinement. | [Fusion](model/model.py) · [Decoder](model/relations.py) |
| **CTC** · Contour–Texture Competition | Encourages a higher exit score at the annotated contour than at a stronger internal texture edge on the same 16-pixel line. Used only during training. | [Objectives](objectives.py) |

[`SaliencyModel`](model/model.py) collects features at blocks 6, 12, 18 and 24 of EVA-02 Large. At 518 × 518, each feature grid is 37 × 37. Four projections feed a 256-channel fusion layer. PixelShuffle with scale factor 14 restores the input grid. The model trains **3,157,130 of 307,212,362 parameters** (1.03%).

<a id="quick-start"></a>
## ✈ Environment and quick start

The reference run used Linux, Python 3.10, PyTorch 2.5.1, timm 1.0.28 and a single NVIDIA V100. Use a CUDA-compatible PyTorch build for training and benchmark inference. Single-image prediction also runs on CPU.

```bash
git clone https://github.com/Cherxy/CrossStop-Net.git
cd CrossStop-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

The CPU smoke test exercises CRA, DTD, CTC and backpropagation on synthetic inputs. It needs no dataset or model files.

### Weights

| File | Source | Contents |
| --- | --- | --- |
| `checkpoints/eva02_large_patch14_448.safetensors` | [timm on Hugging Face](https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/blob/main/model.safetensors) | Frozen encoder, 1.22 GB |
| [`weights/crossstop-518-e50.safetensors`](weights/crossstop-518-e50.safetensors) | Included in this repository | Four CRAs, block scales, fusion, decoder and BatchNorm statistics |

```bash
mkdir -p checkpoints
curl -fL --retry 3 \
  https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/resolve/main/model.safetensors \
  -o checkpoints/eva02_large_patch14_448.safetensors
sha256sum -c resources/weights.sha256
```

Set `EVA02_WEIGHTS` to an existing backbone file to skip the download. The checksum command above uses the default paths. [The loader](checkpoint.py) verifies the encoder digest and requires every task tensor.

## ✈ Prediction

Pass one RGB file or a directory and choose a **new** output directory. Replace `/path/to/images` with your own input.

```bash
python predict.py /path/to/images demo_out
```

For `bird.jpg`, the script writes `demo_out/soft/bird.jpg.png` and `demo_out/binary/bird.jpg.png` at the original resolution. It resizes logits before applying sigmoid and thresholds probabilities at **> 0.5**. Add `--device cpu` for CPU inference. Ground-truth masks are unnecessary.

## ✈ Data preparation

Training and benchmark evaluation use paired images and masks with matching basenames. Obtain the datasets from their providers. The default layout places `Datasets` next to this repository.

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

To use a different location, set `COD_DATA_ROOT` to the directory containing `COD-TrainDataset` and `COD-TestDataset`. The [split manifest](resources/manifest_4040.csv) records file names, image hashes and overlaps. Training uses 1,000 CAMO and 3,040 COD10K pairs.

## ✈ Training

```bash
python check.py
python train.py
```

[`check.py`](check.py) runs a separate two-step CUDA preflight on real data. [`train.py`](train.py) starts a fresh run. After an interruption, run `python train.py --resume` to restore the last completed epoch.

| Setting | Paper configuration |
| --- | --- |
| Initialization | Frozen EVA-02 Large. All task modules trained jointly from epoch 1 |
| Input and schedule | 518 × 518, batch 16, 50 epochs, seed 42 |
| Optimizer | AdamW, cosine decay from 1e-4 to 5e-6, weight decay 5e-4, gradient clipping at 0.5, AMP |
| Objective | BCE + IoU loss + 0.10 CRA + 0.10 DTD + 0.05 CTC, margin 0.5 |

The experiment directory is `runs/CrossStop-EVAonly_large_adapter_518_s42/`. CAMO is monitored each epoch. All reported results use **`Model_Last.pth` at epoch 50**. `Model_Best.pth` tracks the highest monitored CAMO S-measure.

<details>
<summary>Evaluate a new training run or export compact weights</summary>

```bash
run=runs/CrossStop-EVAonly_large_adapter_518_s42
python verify.py
python test.py --checkpoint "$run/Model_Last.pth"
python eval.py
python verify.py --results
python export_weights.py "$run/Model_Last.pth" "$run/task.safetensors"
```

The exporter compares the frozen encoder against the original backbone and retains the trained layers and buffers. Use `--checkpoint` with either `predict.py` or `test.py` to select these weights. Only a full last checkpoint can resume training.

</details>

<a id="results"></a>
## ✈ Results

Run the supplied model on all four benchmarks with a CUDA GPU. Each evaluation writes to the same experiment directories, so preserve earlier outputs before switching checkpoints.

```bash
python test.py
python eval.py
```

| Dataset | Images | S-measure ↑ | Mean F ↑ | Mean E ↑ | MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAMO | 250 | 0.917 | 0.903 | 0.957 | 0.026 |
| CHAMELEON | 76 | 0.932 | 0.911 | 0.971 | 0.017 |
| COD10K | 2,026 | 0.916 | 0.880 | 0.966 | 0.014 |
| NC4K | 4,121 | 0.922 | 0.911 | 0.962 | 0.022 |

The table uses the `soft/full` rows of the [reference CSV](resources/summary.csv), one scale and no flips. [Evaluation](eval.py) uses 8-bit probability maps with per-image min–max normalization for nonconstant maps. F and E are averaged over 256 thresholds. F uses β² = 0.3. **The full COD10K split includes seven images also present in training.** CAMO served both for monitoring and reporting.

Predictions appear under `results/COD/<experiment>/` and metrics under `eval/<experiment>/summary.csv`. GPU and mixed-precision differences can affect individual pixel values.

**Verification.** Combining the supplied task weights with the specified backbone restored all 555 state tensors exactly. On an RTX 4090, the full and compact versions produced identical soft and binary PNGs for one CAMO example. A separate check on one image from each dataset found small pixel differences relative to the archived V100 predictions. The table reports the original V100 evaluation.

<a id="visual-results"></a>
## ✈ Visual results

![Six qualitative examples comparing the RGB input, ground truth, CrossStop-Net and six other methods.](assets/comparison.png)

Orange marks the predicted foreground. Compare the butterfly beside the fruit in the first row and the thin pipefish in the third. The second column shows the annotation. The third shows CrossStop-Net.

## ✈ Citation and acknowledgments

Use this software citation when referring to the implementation.

```bibtex
@misc{crossstopnet_code,
  title = {{CrossStop-Net}: Learning Where to Continue and Where to Stop for Camouflaged Object Detection},
  howpublished = {\url{https://github.com/Cherxy/CrossStop-Net}},
  note = {PyTorch implementation}
}
```

CrossStop-Net builds on EVANet's stage-shared adaptation of [EVA-02](https://arxiv.org/abs/2303.11331). The encoder is provided by [timm](https://github.com/huggingface/pytorch-image-models). Evaluation uses a bundled copy of [PySODMetrics](https://github.com/lartpang/PySODMetrics) with its [upstream license](py_sod_metrics/LICENSE).
