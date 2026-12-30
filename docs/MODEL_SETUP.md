# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its PNPU runtime libraries. Do not install separate NPU runtimes or configure custom library paths.

## Targets

A single universal encrypted `.pnpu` model pair runs across all supported Qualcomm SoCs below (not supported on QCS6490):

| SoC | Target folder |
| --- | --- |
| QCS8550 | `targets/pnpu/` |
| QCS9075 | `targets/pnpu/` |
| QCS8625 | `targets/pnpu/` |
| QCS8275 | `targets/pnpu/` |

Available model pair under `targets/pnpu/` in `APLUX-Pandora/Qwen3-ASR-0.6B`:

| Variant | LM file | Audio encoder (`mmproj`) |
| --- | --- | --- |
| Q4_K_M | `targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu` | `targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu` |

## Download

From the Demo root, in the activated environment, download the `Q4_K_M` LM and `Q8_0` audio encoder:

```bash
hf download APLUX-Pandora/Qwen3-ASR-0.6B --local-dir models \
  --include "targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu" \
  --include "targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu"
```

Run `hf auth login` first if the repository is private. `hf download` verifies each file's checksum automatically.

## Folder layout

After the download, `models/` looks like this:

```text
models/
└── targets/
    └── pnpu/
        ├── Qwen3-ASR-0.6B-Q4_K_M.pnpu
        └── mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu
```

The PNPU runtime uses 100% encrypted `.pnpu` packages verified at load time with live Aidlux LMS authorization. Unencrypted model files, tampered headers, and downgraded packages are rejected with `InputError`. Pass explicit file paths (`--model-file` and `--mmproj-file` in CLI and Web Demo, or `model_file` and `mmproj_file=` in Python).

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `InputError: model_file not found` or `is not a valid encrypted .pnpu package` | Confirm you downloaded both `.pnpu` files from `APLUX-Pandora/Qwen3-ASR-0.6B` under `targets/pnpu/` and passed their exact paths. |
| `ModelLoadError` or `BackendError` (LMS authorization error) | Run `sudo lms check` and confirm it returns `true`. |
| `InputError: audio exceeds maximum duration of 180.0 s` | Use `model.create_stream()` for unlimited continuous streaming (see [examples/python/05_long_audio.py](../examples/python/05_long_audio.py)). |
| `UnsupportedFeatureError` when passing `hotwords` | Qwen3-ASR does not have a dedicated hotwords API; pass domain terms through `prompt=` instead. |
