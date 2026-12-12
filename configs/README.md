# Baseline configurations for four-class image classification

The [19 YAML files](baselines/) document the authors’ model configurations for the four-class baseline experiments in the HPRM-Former study. The models follow the order of Table A1 in Appendix A. Each `reference` identifies the corresponding publication in the manuscript.

Each file specifies the model variant, initialization, input format, feature extraction, pooling and classifier. The [shared training protocol](#shared-training-protocol) applies to the trainable parameters of each model.

## Model index

| Row | Model | Configuration details |
|---:|---|---|
| 1 | [SHViT](baselines/shvit_s4.yaml) | Single-head attention in the last two stages |
| 2 | [RepViT](baselines/repvit_m2_3.yaml) | Stage layout and squeeze-and-excitation blocks |
| 3 | [FireNet](baselines/firenet.yaml) | Layer sizes, pooling and the 84.08 M parameter check |
| 4 | [EdgeViT](baselines/edgevit_s.yaml) | Local and global mixing at four scales |
| 5 | [WA-YOLO](baselines/wa_yolo.yaml) | Wavelet and SimAM features, P2–P5 fusion and a 128-dimensional classifier input |
| 6 | [EfficientAtt](baselines/efficientatt.yaml) | Three VGG branches and a learned sum of class scores |
| 7 | [DeepSmoke](baselines/deepsmoke.yaml) | EfficientNet-B5 scaling and classification head |
| 8 | [CCPE-Swin](baselines/ccpe_swin.yaml) | Cross-contrast patch embedding, P3–P5 fusion and separate 384-to-640 projections |
| 9 | [EfficientViT](baselines/efficientvit_m5.yaml) | Stage depths and cascaded group attention |
| 10 | [SwiftFormer](baselines/swiftformer_l3.yaml) | Additive attention at the end of each stage |
| 11 | [CEVG-RTNet](baselines/cevg_rtnet.yaml) | Medium backbone, P2–P5 fusion and a 256-dimensional classifier input |
| 12 | [MASFNet-Cls](baselines/masfnet_cls.yaml) | P5 and P4 pooling with the detection heads removed |
| 13 | [SmokeRS2025](baselines/smokers2025.yaml) | YOLO11s with image-level pooling of class scores across three scales |
| 14 | [Chaturvedi2024](baselines/chaturvedi2024.yaml) | Convolutional and token paths with additive fusion |
| 15 | [EfficientFormer](baselines/efficientformer_v2_l.yaml) | Per-block expansion ratios and attention stages |
| 16 | [Inceptionformer](baselines/iformer_s.yaml) | Low-frequency heads for each block |
| 17 | [EfficientModel-v2](baselines/emov2_5m.yaml) | Hybrid blocks and a 288-dimensional classifier input |
| 18 | [PolaFormer++-B1](baselines/polaformerpp_b1.yaml) | Projection, pooling and 1×1 convolutional classifier |
| 19 | [MB-TaylorFormer](baselines/mb_taylorformer_v2_b.yaml) | Frozen dehazing front end and trainable EMOv2-5M classifier |

## Input and output

- The input is a batch of RGB images in `N × 3 × 224 × 224` order. Normalize RGB values in [0, 1] using the channel means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`. Entries with an input adapter describe its conversion inside the model.
- The output is one vector of four logits per image. For FSBench-40K the class order is `Fog`, `Normal`, `Smoke`, `SmokeFog`. Use the corresponding dataset label map when training separately on IIITDMJ or UIW.
- For the FSBench-40K warning analysis, predictions of either `Smoke` or `SmokeFog` trigger a warning. A swap between those two labels changes the four-class prediction while preserving the warning.

## Model configurations

The `implementation` field distinguishes classification architectures, adaptations of other tasks and cascaded models. Stage lists follow the order of the forward pass. The `pooling` and `classifier` fields describe how each model converts its features into four class scores.

### Multi-scale classifiers

WA-YOLO and CEVG-RTNet use levels P2–P5. CCPE-Swin uses P3–P5. The channel lists in `fusion` follow this level order, from the highest spatial resolution to the lowest.

1. A 1×1 convolution at each level aligns the channel dimensions. The top-down path upsamples each deeper feature map by nearest-neighbor interpolation and adds it to the next finer map.
2. A residual block with 3×3 convolutions, batch normalization and SiLU refines each level. Global average pooling produces one vector per level.
3. CCPE-Swin projects each 384-dimensional vector to 640 dimensions using a separate bias-free linear layer for each level. WA-YOLO and CEVG-RTNet retain the pooled dimensions of 128 and 256, respectively.
4. After LayerNorm, a shared linear layer scores each level. A softmax over levels produces image-specific weights. The final linear classifier maps the weighted sum of the vectors to four logits.

### SmokeRS2025

The [SmokeRS2025 entry](baselines/smokers2025.yaml) describes how we adapted YOLO11s for image classification. We retain the detection head and apply global average pooling to each class’s pre-sigmoid scores at P3, P4 and P5. We then average the three scales with equal weights to obtain one score per class. Box regression outputs do not enter the classification decision.

## Shared training protocol

Section 5.1 describes the training and evaluation protocol. In the [MB-TaylorFormer cascade](baselines/mb_taylorformer_v2_b.yaml), the pretrained dehazer stays frozen in evaluation mode throughout training. Only the EMOv2-5M classifier is optimized.

| Setting | Value |
|---|---|
| Training input | Random resized crop to 224 × 224 and random horizontal flip |
| Validation and test input | Bicubic resize of the shorter side to 256 pixels, then a 224 × 224 center crop |
| Optimizer | AdamW with betas (0.9, 0.999) and weight decay 0.05 |
| Batch size and duration | 128 images, 100 epochs |
| Learning rate | Linear warm-up from 0.000001 to 0.001 in 5 epochs, then cosine annealing to 0.00001 |
| Objective | Cross-entropy with label smoothing 0.1 |
| Training precision | Automatic mixed precision, with FP32 restoration in the cascade |
| Gradient clipping threshold | 5.0 |
| Seeds | 1, 6, 42, 123, 2026 |
| Selection | Select the checkpoint on validation data for each run and evaluate on the held-out test split |

## Structural checks

For a single RGB input of shape `[1, 3, 224, 224]`, each classifier returns logits of shape `[1, 4]`. A forward pass with synthetic data checks the input and output dimensions. Accuracy and timing measurements use separate evaluation procedures.

The [FireNet configuration](baselines/firenet.yaml) lists the parameter counts by layer. The [MB-TaylorFormer configuration](baselines/mb_taylorformer_v2_b.yaml) reports the dehazer and classifier separately. Its `component_profile` records the operation and parameter counts returned by THOP. THOP counts parameters by module, so its totals can differ from a direct sum over registered tensors.

For the separate HPRM-Former deployment protocol, see [Inference and deployment](../docs/INFERENCE.md).
