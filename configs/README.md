# Image classification baselines

The 19 YAML files in [baselines](baselines/) follow the row order of Appendix A, Table A1. Each describes the input, model variant, feature extraction, pooling and image classifier for a four-class task. The reference numbers follow the manuscript.

These specifications combine Appendix A with the available model implementations. They describe the four-class architecture and its input and output interfaces. The YAML files are reference documents, so an upstream training program may require different field names. They do not establish which source revision or profiling settings produced a historical run.

## Model index

| Row | Model | Configuration details |
|---:|---|---|
| 1 | [SHViT](baselines/shvit_s4.yaml) | Single-head attention in the last two stages |
| 2 | [RepViT](baselines/repvit_m2_3.yaml) | Stage layout and squeeze-and-excitation blocks |
| 3 | [FireNet](baselines/firenet.yaml) | Layer sizes, pooling and the 84.08 M parameter check |
| 4 | [EdgeViT](baselines/edgevit_s.yaml) | Local and global mixing at four scales |
| 5 | [WA-YOLO](baselines/wa_yolo.yaml) | Wavelet and SimAM features with a gated merge |
| 6 | [EfficientAtt](baselines/efficientatt.yaml) | Three VGG branches and a learned sum of class scores |
| 7 | [DeepSmoke](baselines/deepsmoke.yaml) | EfficientNet-B5 scaling and classification head |
| 8 | [CCPE-Swin](baselines/ccpe_swin.yaml) | Horizontal and vertical contrast before Swin stages |
| 9 | [EfficientViT](baselines/efficientvit_m5.yaml) | Stage depths and cascaded group attention |
| 10 | [SwiftFormer](baselines/swiftformer_l3.yaml) | Additive attention at the end of each stage |
| 11 | [CEVG-RTNet](baselines/cevg_rtnet.yaml) | Feature alignment and recursive enhancement |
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

## Reading the specifications

Stage lists run from the input toward the classifier. Spatial pooling averages or maximizes over height and width for each channel. Token pooling averages the token sequence. For multiple branches, each file specifies the fusion operation and the order of concatenation when applicable.

The `implementation` field identifies a classification architecture, a task adaptation or a cascade. For adapted networks, the citation identifies the design source. The project-specific readout appears under `pooling` and `classifier`. In particular, the WA-YOLO, CCPE-Swin and CEVG-RTNet entries describe the available classifier implementations. Their model sizes should be checked against the exact run artifacts before making a numerical comparison.

The [SmokeRS2025 entry](baselines/smokers2025.yaml) describes how we adapted YOLO11s for image classification. We retain the detection head and apply global average pooling to each class’s pre-sigmoid scores at P3, P4 and P5. We then average the three scales with equal weights to obtain one score per class. Box regression outputs do not enter the classification decision.

## Shared training protocol

The following settings summarize Section 5.1. The [cascade configuration](baselines/mb_taylorformer_v2_b.yaml) specifies the frozen front end, image conversion and trainable classifier.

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

Each configuration was checked against a forward pass with a synthetic RGB input of shape `[1, 3, 224, 224]` and an output of shape `[1, 4]`. This check covers the network interface only. Accuracy and latency require the trained weights and their evaluation environment.

[FireNet](baselines/firenet.yaml) includes layer counts so its total can be checked by hand. [MB-TaylorFormer](baselines/mb_taylorformer_v2_b.yaml) lists the dehazer and classifier separately. The component profile records the raw operation and parameter counts returned by THOP. Its module-based parameter count can differ from a direct sum over all model tensors. Keep the profiler convention fixed when comparing architectures.

For the separate HPRM-Former deployment protocol, see [Inference and deployment](../docs/INFERENCE.md).
