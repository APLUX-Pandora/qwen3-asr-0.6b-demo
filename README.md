# Qwen3-ASR-0.6B

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/Qwen3-ASR-0.6B"><img src="https://img.shields.io/badge/Hugging%20Face-QWEN3--ASR--0.6B-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: Qwen3-ASR-0.6B"></a>
  <a href="https://github.com/APLUX-Pandora/qwen3-asr-0.6b-demo"><img src="https://img.shields.io/badge/GitHub-QWEN3--ASR--0.6B-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: Qwen3-ASR-0.6B"></a>
</p>

Multilingual automatic speech recognition on Qualcomm NPU (PNPU).

Based on [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B).

**Demo recording**

https://github.com/user-attachments/assets/03b223fb-b79f-4267-b30e-be316cbe4794

On-device multilingual walkthrough on QCS8625 (32 seconds). Previews and transcribes English, Chinese, Japanese, and French speech clips with automatic language detection.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/qwen3-asr-0.6b-demo.git
cd qwen3-asr-0.6b-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its PNPU runtime libraries; no separate runtime installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

Install the system packages the Demo needs:

```bash
sudo apt install python3-venv
```

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

A single encrypted `.pnpu` model package works across all supported devices; see [Model setup](docs/MODEL_SETUP.md) for details.

For a private model, run `hf auth login` first.

| Variant | LM file | Audio encoder (`mmproj`) |
| --- | --- | --- |
| Q4_K_M | `targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu` | `targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu` |

```bash
hf download APLUX-Pandora/Qwen3-ASR-0.6B --local-dir models \
  --include "targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu" \
  --include "targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu \
  --port 8000
```

Open `http://<device-ip>:8000/` to use **Live** (`/`), **Multilingual** (`/multilingual`), and **Batch** (`/batch`) transcription tabs. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root:

```python
from pandora_qwen3_asr import ASRModel

with ASRModel.from_pretrained(
    "models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu",
) as model:
    result = model.transcribe("examples/assets/zh_short.wav")
    print(result.text, result.finish_reason)
```

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime](sdk/RUNTIME_API.md): hardware settings for advanced use
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python examples
- [Media attribution](docs/MEDIA_ATTRIBUTION.md): built-in Web Demo video and audio sources and licenses

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
