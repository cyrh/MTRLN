# MTRLN + Structural Knowledge Distillation

## Method Overview

**Title**: Few-shot Class-Incremental SAR Target Recognition via Multi-task Representation Learning Network with Structural Knowledge Distillation

**Authors**: Haohao Ren, Lei Miao, Liwei Fan, Yun Zhou, Lin Zou, Rongsheng Zhou (UESTC)

### Two-Stage Architecture

1. **Base Session — Multi-task Representation Learning**
   - **MR**: Mask reconstruction (self-supervised) `L_mr = Σ|y_m - y_rec|`, learns class-agnostic general features
   - **DML**: Dual-margin constrained cross-entropy (supervised), positive margin for base class discrimination + negative margin for general features
   - Total loss: `L_base = L_cls + α·L_mr`, α=0.002
2. **Incremental Session — Structural Knowledge Distillation**
   - Freeze feature extractor, update classification layers only
   - **KD**: Triplet angular cosine invariance to constrain intra-class structural relations
   - Total loss: `L_inc = L_pos + β·L_kr`, β=0.3
   - Select M=2 exemplars per old class via herding, joint retraining with new classes

### Experimental Configuration

- Dataset: MSTAR 10 classes (4 base + 6 incremental)
- Base classes: full samples, incremental classes: K=5 few-shot
- λ=0.5, α=0.002, β=0.3
- Feature extractor + decoder: 3 conv layers each

### Evaluation Metrics

- AA(t): Average accuracy at session t
- PD = AA(0) - AA(T): Performance drop (lower is better)

## File Structure

```
paper_impl/
├── CNN.py          Feature extractor (3 conv) + Decoder (3 deconv) + MaskReconstructor
├── data_loader.py  MSTAR loader, supports class subset + K-shot sampling
├── herding.py      Herding selection algorithm
├── model.py        MTRLN model: MR/DML/KD + training loop + exemplar replay
├── main.py         Entry point: base session + 6 incremental sessions, AA/PD evaluation
└── README.md       This file
```

## Usage

```bash
python main.py --train_root <TRAIN_DATA_PATH> --test_root <TEST_DATA_PATH> --gpu 0
```