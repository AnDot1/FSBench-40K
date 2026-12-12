# HPRM-Former inference and deployment

[Model overview](HPRM_FORMER.md) · [PyTorch example](../README.md#hprm-former-model) · [中文说明](INFERENCE_zh-CN.md)

## Reported results

Table 14 of the manuscript reports the following measurements for HPRM-Former. FPS is measured one frame at a time. All three accuracy columns come from GPU evaluation.

| Runtime | CPU FPS | GPU FPS | FSBench-40K accuracy | IIITDMJ accuracy | UIW accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 44.65 | 73.94 | 98.50% | 99.83% | 99.71% |
| ONNX Runtime | 138.39 | 200.71 | 98.39% | 99.70% | 99.63% |

All models were timed in PyTorch on the same hardware with the same input dimensions, warm-up count and timing procedure. For HPRM-Former, dividing ONNX Runtime FPS by PyTorch FPS gives **3.10× on CPU** and **2.71× on GPU**. These ratios compare the two inference workflows. On GPU, only the ONNX Runtime measurement includes transfers between the host and the device.

## Workstation and export

The same workstation was used for all CPU measurements in Table 14, including both HPRM-Former implementations. Tables 6 and B2 describe the setup.

| Component | Configuration |
| :--- | :--- |
| CPU | Intel Core i9-10920X, 12 cores and 24 threads |
| GPU | One NVIDIA GeForce RTX 3090, 24 GB |
| Software | Python 3.9.23, PyTorch 2.5.1, CUDA 12.1, ONNX Runtime 1.19.2 |
| Model and input | FP32 weights and input, fixed shape `1 × 3 × 224 × 224` (NCHW) |
| ONNX export | PyTorch evaluation mode, opset 17, constant folding enabled |

### Runtime settings for Table 14

| Setting | PyTorch | ONNX Runtime |
| :--- | :--- | :--- |
| CPU | 12 intra-op threads, 4 inter-op threads | `CPUExecutionProvider`, 4 intra-op threads |
| GPU | CUDA, TF32 disabled for both matrix multiplication and cuDNN convolutions | `CUDAExecutionProvider` with `use_tf32=1`, followed by `CPUExecutionProvider` for fallback |
| Execution | Evaluation mode with gradients disabled | Graph optimization set to `ORT_ENABLE_ALL` |

FP32 describes the stored weights and input tensors. The TF32 settings determine whether eligible GPU operations may use TF32 arithmetic. Within each runtime, GPU timing and accuracy evaluation used the same arithmetic settings.

## Timing procedure

1. Prepare each RGB image before timing. Resize the shorter side to 256 pixels with bicubic interpolation, take a 224 × 224 center crop, and normalize using ImageNet statistics. Exclude decoding and preprocessing from the timer.
2. Use a batch size of one. Complete the current inference before submitting the next frame. Run 50 warm-up iterations per configuration, then time 300 consecutive single-frame inferences.
3. Measure the calls using the boundaries below. For a total measured time of `T` seconds, mean latency is `1000 × T / 300` ms per frame and throughput is `300 / T` FPS.

| Runtime | CPU timing | GPU timing |
| :--- | :--- | :--- |
| PyTorch | Model forward pass only | Place the input on the GPU before timing. Synchronize CUDA before starting the timer and again after the forward pass before stopping it. Neither the input nor the output transfer is timed. |
| ONNX Runtime | Elapsed time of `session.run()` | Start with a preprocessed input in host memory. Time `session.run()` until the output returns to the host. This includes the input transfer, inference and output transfer. |

## Accuracy and export checks

The [README example](../README.md#hprm-former-model) uses random weights and a synthetic input to check the model interface. Reproducing the accuracy measurements requires the trained checkpoints and the corresponding fixed test splits.

For each dataset and each seed (`1`, `6`, `42`, `123`, `2026`), the validation-selected checkpoint was exported to ONNX. Both runtimes evaluated the full test split on the GPU using the same preprocessed FP32 input for each image, class mapping and decision rules. The CPU check compared model outputs before and after export. Only the GPU evaluations contributed to accuracy and warning-error statistics.

Table 14 rounds the five-run mean accuracies from the first and last rows of Table D1 to two decimal places. The intermediate ONNX Runtime runs in Table D1 isolate the effects of graph optimization and TF32. With TF32 disabled, graph optimization was first disabled and then enabled. With the ONNX model, execution provider and graph optimization fixed, only `use_tf32` was then changed.
