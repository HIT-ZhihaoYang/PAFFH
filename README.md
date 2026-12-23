# PAFFH

**Prototype-Guided Asymmetric Fusion and Feature Hallucination for Multimodal Temporal Action Segmentation Under Incomplete Streams**

PAFFH segments actions in untrimmed videos using precomputed RGB and skeleton features. The [model](paffh/models/paffh.py) combines prototype-guided feature decoupling, asymmetric fusion and feature hallucination.

## Configurations

| Data directory | Splits | ASFormer + TRGNet | ASFormer + DeST | DiffAct + TRGNet |
| --- | --- | --- | --- | --- |
| `gtea` | 1–4 | [YAML](config/gtea/config-asformer-trgnet.yaml) | [YAML](config/gtea/config-asformer-dest.yaml) | [YAML](config/gtea/config-diffact-trgnet.yaml) |
| `50salads` | 1–5 | [YAML](config/50salads/config-asformer-trgnet.yaml) | [YAML](config/50salads/config-asformer-dest.yaml) | [YAML](config/50salads/config-diffact-trgnet.yaml) |
| `FineFS` | 1–4 | [YAML](config/FineFS/config-asformer-trgnet.yaml) | [YAML](config/FineFS/config-asformer-dest.yaml) | [YAML](config/FineFS/config-diffact-trgnet.yaml) |
| `LARA` | 1 | [YAML](config/LARA/config-asformer-trgnet.yaml) | — | — |

Set `split` in the selected YAML to choose a fold. Both [train.py](train.py) and [evaluate.py](evaluate.py) default to [FineFS with ASFormer + TRGNet](config/FineFS/config-asformer-trgnet.yaml). The examples below use split 1.

## Setup

Run commands from the repository root unless stated otherwise. The reference environment uses Python 3.8, PyTorch 1.10.1 with CUDA 11.1 and NumPy 1.23.4. Install a PyTorch build suitable for your GPU, then install the remaining packages.

```bash
python -m pip install -r requirements.txt
```

### Checkpoints and outputs

| Directory | Contents | When needed |
| --- | --- | --- |
| `result/` | 40 PAFFH checkpoints, one per dataset, encoder pair and fold | Evaluate the released models |
| `weights/` | 41 single-stream encoder checkpoints | Initialize the branches enabled in the training YAML |
| `embeddings/` | Eight action and joint embedding arrays | Training and evaluation |
| `runs/` | New checkpoints, logs and evaluation scores created by the examples below | Local runs |

Both [`result/`](result/) and [`weights/`](weights/) are included when you clone this repository. No separate checkpoint download is required.

- **Evaluation** uses a full PAFFH checkpoint from `result/`. It contains both encoders.
- **Training** loads single-stream checkpoints from `weights/` for the branches enabled by `pretrained_i3d` and `pretrained_skel` in the YAML.

Each `result/<dataset>/<RGB>-<skeleton>/splitN/` directory contains one released `.prm` file. The fold number `N` matches `split` in the YAML.

**Both scripts default to `--output-root ./result`.** Training can overwrite a released checkpoint for the same configuration and fold. Use `--output-root ./runs` for new training runs. To evaluate a released model while keeping scores out of `result/`, pass both `--model` and `--output-root` as shown under [Evaluation](#evaluation).

## Data

### Downloads

For each dataset, download both streams in the same row. The first column links to the original dataset. The last column links to the features we extracted for PAFFH.

| Original dataset | Previously released modality | PAFFH features on Hugging Face |
| --- | --- | --- |
| [GTEA](https://cbs.ic.gatech.edu/fpv/) | [RGB I3D features · MS-TCN](https://zenodo.org/records/3625992) | [42 hand keypoints · 28 sequences](https://huggingface.co/datasets/HIT-YZH/PAFFH-GTEA-skeleton) |
| [50Salads](https://discovery.dundee.ac.uk/en/datasets/50-salads/) | [RGB I3D features · MS-TCN](https://zenodo.org/records/3625992) | [42 hand keypoints · 50 sequences](https://huggingface.co/datasets/HIT-YZH/PAFFH-50Salads-skeleton) |
| [FineFS](https://github.com/yanliji/FineFS-dataset) | [17-joint skeletons · FineFS authors](https://github.com/yanliji/FineFS-dataset#2-data-structure-and-download) | [I3D features · 1,167 sequences](https://huggingface.co/datasets/HIT-YZH/PAFFH-FineFS-I3D) |
| [LARa](https://zenodo.org/records/8189341) | [Full-rate skeletons · DeST](https://github.com/lyhisme/DeST#datasets) | [I3D features · 175 sequences with video](https://huggingface.co/datasets/HIT-YZH/PAFFH-LARa-I3D) |

- **GTEA and 50Salads** share the [MS-TCN](https://github.com/yabufarha/ms-tcn) feature archive. Use the I3D arrays from the corresponding dataset's `features/` folder and the `skeleton/` folder from Hugging Face.
- **FineFS** uses the authors' skeletons and annotations. Use [prepare_finefs.py](https://huggingface.co/datasets/HIT-YZH/PAFFH-FineFS-I3D/blob/main/preprocessing/prepare_finefs.py) to prepare the skeleton arrays. The [four PAFFH folds](https://huggingface.co/datasets/HIT-YZH/PAFFH-FineFS-I3D/tree/main/splits) match the split numbering in `csv/FineFS/`.
- **LARa** uses the full-rate DeST skeletons and frame labels as inputs to [prepare_lara.py](https://huggingface.co/datasets/HIT-YZH/PAFFH-LARa-I3D/blob/main/preprocessing/prepare_lara.py). Run this step only on full-rate data. The I3D features on Hugging Face already match the prepared timelines.

### Data layout

Place the prepared `I3D/` and `skeleton/` folders under `<dataset_dir>/<dataset>/MMfeatures/`. Keep matching filenames across the two streams and use the mapping and annotations for that dataset.

Set these fields in the selected YAML. Use the parent directory of the four dataset folders for `dataset_dir`.

```yaml
dataset: FineFS
dataset_dir: /path/to/V&STAS
csv_dir: ./csv
split: 1
```

The [loader](paffh/data.py) reads `<dataset_dir>/<dataset>/mapping.txt` and the lists in `<csv_dir>/<dataset>/`. The [42 CSV files](csv) cover 14 folds. For fold `N`, training concatenates `trainN.csv` and `valN.csv` in that order. Validation and standalone evaluation use `testN.csv`.

Each row gives four file paths in the columns `featureI3D`, `skeleton`, `label` and `boundary`. **The supplied CSVs contain absolute paths.** If the data location changes, update those paths as well as `dataset_dir`. For example, a GTEA sequence uses the following files.

```text
<dataset_dir>/gtea/
├── mapping.txt
├── MMfeatures/
│   ├── I3D/S2_Cheese_C1.npy
│   └── skeleton/S2_Cheese_C1.npy
├── gt_arr/S2_Cheese_C1.npy
└── gt_boundary_arr/S2_Cheese_C1.npy
```

`mapping.txt` contains one zero-based integer ID and action name per line. Labels and boundaries are one-dimensional arrays with one entry per frame.

| Dataset | Skeleton shape | RGB feature shape | Temporal stride in the loader |
| --- | --- | --- | --- |
| GTEA | `T × 42 × 3` | `2048 × T` | 1 |
| 50Salads | `T × 42 × 3` | `2048 × T` | 2 |
| FineFS | `3 × T × 17 × 1` | `T × 2048` | 1 |
| LARa | `6 × T × 19 × 1` | `T × 2048` when available | 1 |

The loader concatenates skeleton displacements and coordinates relative to joint zero. It aligns the streams to the label length, except for LARa sequences with RGB, where it uses the I3D length.

- **LARa** uses skeletons and labels sampled offline at stride four. The 361 sequences with 6,000 time steps and 16 with 6,001 time steps retain their prepared lengths. The 175 available I3D sequences already match their skeleton timelines. **Do not downsample again or trim the extra frame.** A missing I3D file sets the availability flag to zero. At inference, the skeleton hallucination head handles those sequences.
  The [LARa CSVs](csv/LARA) contain 238 training rows and 26 validation rows. The combined set has 264 distinct sequences, including 146 with RGB. The test set has 113 sequences, including 29 with RGB.

### Preparing the data files

If your CSV paths and arrays are ready, skip this step. The scripts in [utils](utils) each have their own `datasets` list. Select the desired dataset names in the script before running it. The scripts write to the selected datasets and can replace existing files.

- [generate_gt_array.py](utils/generate_gt_array.py) maps frame labels to IDs using `mapping.txt` and writes `gt_arr/`. Its lookup expects class names. For LARa annotations that already contain numeric IDs, use the prepared label arrays.
- [generate_boundary_array.py](utils/generate_boundary_array.py) reads the frame annotations and writes `gt_boundary_arr/`.
- [make_csv_files.py](utils/make_csv_files.py) reads `train.*` and `test.*` under each dataset's `splits/` folder. It assigns every tenth training entry to validation and writes the four path columns to the project CSVs.

The CSV script currently selects `50salads` and writes to `../csv` relative to the working directory. Start at the project root and switch to `utils/` before running it.

```bash
cd utils
python make_csv_files.py --dataset_dir "/path/to/V&STAS"
cd ..
```

## Evaluation

Use the YAML that matches the dataset, encoder pair and fold. This Bash example evaluates the single `.prm` file in the released FineFS split 1 directory and saves scores under `./runs/eval`.

```bash
python evaluate.py --config config/FineFS/config-asformer-trgnet.yaml \
    --model result/FineFS/ASFormer-TRGNet/split1/*.prm \
    --output-root ./runs/eval --test-mode full
```

If the directory contains multiple models, pass one exact file path to `--model`. Without `--model`, the evaluator loads the default checkpoint for the configured fold from the output root. Set `--test-mode` to choose the inputs at inference.

| Mode | Inputs | LARa test sequences |
| --- | --- | ---: |
| `full` (default) | All available streams | 113 |
| `missing_rgb` | Skeleton only | 113 |
| `missing_skel` | RGB only, skipping sequences without RGB | 29 |

Evaluation reports the video count, frame accuracy, edit score and F1 at 10%, 25% and 50% IoU. It saves a JSON file for each test mode under the selected output root.

For cross-validation, change `split` in the YAML and use the matching checkpoint for each fold. Average each metric across folds with equal weight.

## Training

### Encoder initialization

`pretrained_i3d` and `pretrained_skel` independently control which encoders are loaded and frozen. When a pretraining flag is false, the corresponding encoder trains from scratch. For example, the FineFS ASFormer + TRGNet YAML enables only skeleton pretraining. The paths below are relative to `weights/`. Use `--weights-root` or `PAFFH_WEIGHTS_ROOT` to select another directory.

```text
ASFormer/models/<dataset>/split_N/epoch-120.model
DiffAct/trained_models/<dataset>/split_N/release.model
DeST/result/<dataset>/splitN/*.prm
TRGNet/result/<dataset>/splitN/*.prm
```

### Train and evaluate a new model

```bash
python train.py --config config/gtea/config-asformer-trgnet.yaml --device cuda:0 --output-root ./runs
python evaluate.py --config config/gtea/config-asformer-trgnet.yaml --output-root ./runs
```

Use the same YAML, fold and output root for both commands. The default seed is 42. Use `--workers 0` for single-process loading or `--epochs 1` for a one-epoch run.

### Incomplete training streams

The default training run uses every available stream. For the incomplete-training table, use ASFormer + TRGNet on GTEA, 50Salads and FineFS. On LARa omit the flag to keep its natural RGB availability.

| Training setting | Flag | Stream masked during training |
| --- | --- | --- |
| 1.0R + 0.5S | `--train-missing skel` | Skeleton |
| 0.5R + 1.0S | `--train-missing rgb` | RGB |

```bash
python train.py --config config/gtea/config-asformer-trgnet.yaml --train-missing skel --output-root ./runs
python evaluate.py --config config/gtea/config-asformer-trgnet.yaml --train-missing skel --output-root ./runs
```

The masking rate is fixed at 0.5. Omit `--train-missing` to disable simulated masking. For each paired trainval sequence, the loader computes the MD5 of the UTF-8 filename including `.npy`. It masks the selected stream when `(int(digest, 16) % 1000) / 1000 < 0.5`. The selected videos stay fixed across epochs and seeds. Counts can differ from half of a particular split. Masked inputs are zero-filled and marked unavailable. The other stream and labels are retained.

A masked training run adds a subdirectory such as `train_missing_skel_0.5/` below its split directory. Use the same `--train-missing` selection for evaluation to locate the checkpoint. The test set keeps all available streams unless you explicitly change `--test-mode`.

## Citation

If you use PAFFH in your research, please cite our paper.

```bibtex
@inproceedings{yang2027paffh,
  title     = {{Prototype-Guided Asymmetric Fusion and Feature Hallucination for Multimodal Temporal Action Segmentation Under Incomplete Streams}},
  author    = {Yang, Zhihao and Ji, Haoyu and Huang, Wenze and Gao, Yu and Liu, Xueting and Tang, Ziyang and Guo, Jinbin and Ren, Weihong and Wang, Zhiyong and Liu, Honghai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

We adapted the RGB encoders from [ASFormer](https://github.com/ChinaYi/ASFormer) and [DiffAct](https://github.com/Finspire13/DiffAct) and the skeleton encoders from [DeST](https://github.com/lyhisme/DeST) and [TRG-Net](https://github.com/HaoyuJi/TRG-Net). We adapted the segment-level contrastive learning code from [LaSA](https://github.com/HaoyuJi/LaSA). We thank the authors for sharing their code.

The original [project license](LICENSE) and the upstream licenses for [ASFormer](licenses/ASFormer.txt), [DiffAct](licenses/DiffAct.txt) and [DeST](licenses/DeST.txt) are included.
