# CrossStop-Net

*Learning Where to Continue and Where to Stop for Camouflaged Object Detection*

[中文](README_zh.md) · [Results](#benchmarks) · [Inference](#quick-start) · [Training](#training)

PyTorch implementation of CrossStop-Net for camouflaged object detection.

### Paper downloads · 518 × 518 · Epoch 50

| File | Download | Size |
| :--- | :--- | ---: |
| Task weights | [GitHub](weights/crossstop-518-e50.safetensors) · [Hugging Face](https://huggingface.co/Cherxy/CrossStop-Net/blob/main/crossstop-518-e50.safetensors) | 12.64 MB |
| Probability maps for Table 1 | [Google Drive](https://drive.google.com/file/d/1I83NiLtZqWSoLRWP_a59l9520Rh8axCn/view?usp=drive_link) · [SHA-256](resources/predictions.sha256) | 127.33 MB |

The two weight files are identical. Cloning this repository gives you the task weights. For inference, [download the frozen EVA-02 Large backbone](#quick-start) separately. The Hugging Face and Google Drive links require access.

The ZIP contains 6,473 grayscale PNGs at the original image sizes, organized by test set. Use these maps directly for the [Table 1 metrics](#benchmarks) without applying a binary threshold.

![CrossStop-Net architecture](assets/framework.png)

The [Camouflage Relation Adapter (CRA)](model/adapter.py) controls how neighboring patches exchange features across a frozen EVA-02 Large encoder. Each group of six blocks shares one adapter. We [fuse the outputs](model/model.py) of blocks 6, 12, 18 and 24.

The [Directional Transition Decoder (DTD)](model/relations.py) predicts whether a step from one pixel to the next stays in the same class, enters the foreground or leaves it. Both refinement steps use the same transition probabilities.

When an internal texture edge has higher contrast than the object boundary, the [Contour–Texture Competition (CTC) loss](objectives.py) encourages the decoder to assign a higher exit score to the boundary.

<a id="benchmarks"></a>
## Results

CrossStop-Net has 3.16M trainable parameters. For the results below (Table 1 in the paper), we used the same epoch 50 checkpoint and 518 × 518 inputs on all four datasets.

| Dataset | S<sub>m</sub> ↑ | Mean F<sub>β</sub> ↑ | Mean E<sub>φ</sub> ↑ | MAE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| CAMO | 0.917 | 0.903 | 0.957 | 0.026 |
| CHAMELEON | 0.932 | 0.911 | 0.971 | 0.017 |
| COD10K | 0.916 | 0.880 | 0.966 | 0.014 |
| NC4K | 0.922 | 0.911 | 0.962 | 0.022 |

We evaluated soft masks from single-scale inference without flips and monitored CAMO after each epoch. The full COD10K test split includes seven images that also appear in the training set.

<a id="visual-results"></a>
![Qualitative comparison on CAMO and COD10K. The first three columns show the input, ground truth and CrossStop-Net prediction.](assets/comparison.png)

<a id="quick-start"></a>
## Inference

We used Python 3.10, PyTorch 2.5.1 and timm 1.0.28 on Linux.

```bash
git clone https://github.com/Cherxy/CrossStop-Net.git
cd CrossStop-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The 12.6 MB checkpoint in `weights/` contains the adapters, fusion layers and decoder. Download the [frozen EVA-02 Large backbone](https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/blob/main/model.safetensors) separately.

```bash
mkdir -p checkpoints
curl -fL --retry 3 \
  https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/resolve/main/model.safetensors \
  -o checkpoints/eva02_large_patch14_448.safetensors
sha256sum -c resources/weights.sha256
```

If you already have this file, skip the download and set `EVA02_WEIGHTS` to its path.

Replace `bird.jpg` with the path to an image or a directory. [`predict.py`](predict.py) requires a new output directory.

```bash
python predict.py bird.jpg demo_out
```

For `bird.jpg`, the script saves the probability map to `demo_out/soft/bird.jpg.png` and the binary mask to `demo_out/binary/bird.jpg.png`. Both keep the original image size. The foreground threshold is `p > 0.5`. Add `--device cpu` to run on CPU.

## Datasets

The training set combines 1,000 CAMO images and 3,040 COD10K images. The default data root is `../Datasets`. Set `COD_DATA_ROOT` to use a different location.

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

Pair each image with a PNG mask of the same name, e.g. `Imgs/bird.jpg` and `GT/bird.png`.

## Training

We trained on one NVIDIA V100 for 50 epochs with a batch size of 16. The [default configuration](config.py) uses AdamW with a cosine learning rate schedule from `1e-4` to `5e-6`.

```bash
python train.py
```

Run `python train.py --resume` to continue from `Model_Last.pth`. The paper uses the final checkpoint. `Model_Best.pth` records the highest CAMO S-measure.

<details>
<summary>Training checks and loss weights</summary>

`python smoke_test.py` checks the adapters, decoder and loss on CPU with synthetic inputs. Once the backbone, training set and all four test sets are in place, `python check.py` runs two optimization steps on a GPU.

We used seed 42, mixed precision, weight decay `5e-4` and a gradient norm limit of 0.5. The [training objective](objectives.py) adds three auxiliary losses to BCE and IoU loss. The weights for CRA, DTD and CTC are 0.10, 0.10 and 0.05, respectively. The CTC margin is 0.5.

</details>

## Evaluation

Run the following on a CUDA GPU to evaluate the bundled weights on all four test sets.

```bash
python test.py
python eval.py
```

[`test.py`](test.py) writes predictions to `results/`. [`eval.py`](eval.py) matches them to the masks in `GT/` and saves scores in `eval/`. Back up these directories before evaluating another checkpoint.

<details>
<summary>Evaluate and export your own epoch 50 checkpoint</summary>

```bash
run=runs/CrossStop-EVAonly_large_adapter_518_s42
python verify.py
python test.py --checkpoint "$run/Model_Last.pth"
python eval.py
python verify.py --results
python export_weights.py "$run/Model_Last.pth" "$run/task.safetensors"
```

`verify.py` requires the full 50-epoch training history. Pass `--checkpoint "$run/task.safetensors"` to `predict.py` or `test.py` to use the exported weights. Keep `Model_Last.pth` to resume training.

</details>

## Citation

```bibtex
@misc{crossstopnet_code,
  title = {{CrossStop-Net}: Learning Where to Continue and Where to Stop for Camouflaged Object Detection},
  howpublished = {\url{https://github.com/Cherxy/CrossStop-Net}},
  note = {PyTorch implementation}
}
```

## Acknowledgments

We follow EVANet in sharing adapters within each encoder stage. We use [timm](https://github.com/huggingface/pytorch-image-models) for [EVA-02](https://arxiv.org/abs/2303.11331) and [PySODMetrics](https://github.com/lartpang/PySODMetrics) for evaluation ([license](py_sod_metrics/LICENSE)).
