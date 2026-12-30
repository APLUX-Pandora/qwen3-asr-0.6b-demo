# Qwen3-ASR-0.6B SDK

Loads encrypted Qwen3-ASR-0.6B `.pnpu` model pairs and transcribes speech on Qualcomm NPU (up to 180 s offline or unlimited native streaming).

## What's included

| Path | Content |
| --- | --- |
| `pandora_qwen3_asr/` | Python package (`from pandora_qwen3_asr import ASRModel`) |
| `include/` | C headers (`pandora_qwen3_asr.h`, `pandora_runtime.h`) |
| `lib/` | Prebuilt native PNPU library (`libpandora_qwen3_asr.so`) and 5-architecture DSP libraries (`lib/pnpu/`) |
| `wheels/` | Shared `pandora-runtime` wheel |
| `SHA256SUMS` | Checksums of the shipped files |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

```python
from pandora_qwen3_asr import ASRModel

with ASRModel.from_pretrained(
    "models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu",
) as model:
    result = model.transcribe("examples/assets/zh_short.wav")
    print(result.text, result.finish_reason)
```

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
