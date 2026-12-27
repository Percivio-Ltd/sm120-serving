# weight-verify v0.2

Compare an official checkpoint with a conversion, repack or quant. Either side can be a safetensors directory, a GGUF file or directory, or a Hugging Face Hub source. Python 3.9+ and NumPy. No GPU, framework, model code or Hub client required.

## Run

From this directory, with a Python environment of your choice

```sh
python3 -m pip install numpy
python3 verify_weights.py official candidate --mode full --json report.json
python3 -m weight_verify hf://org/model@revision candidate --mode headers
python3 -m weight_verify hf://org/model@revision hf://org/quant@revision --mode sample --seed 7
python3 -m weight_verify official hf://org/quants@revision/model-Q5_K.gguf --max-gb 0.5 --json sample.json
python3 -m weight_verify official model.gguf --probe-blocks 3 --probe-samples 16 --max-probe-rel-l2 .12
python3 -m weight_verify official-fp8 converted --format mxfp4 --mode full
python3 -m weight_verify official-bf16 converted --format nvfp4 --min-sqnr-db 18 --min-cosine .99 --mode full
```

Replace `org/model@revision` with the publisher's repository and revision. Prefer a commit hash. The Hub defaults to `main`. The report records the requested revision, a resolved commit when available, and SHA-256 of each index and shard header. Use a trusted reference. Matching its contents cannot establish the publisher's identity.

| Mode | Reads |
|---|---|
| `headers` | Metadata, index if present, and each shard's safetensors header or GGUF key/value and tensor tables |
| `sample` (default) | Headers plus up to `--sample-per-category 4` tensors per category and `--sample-elements 65536` values each. Larger tensors get up to four seeded windows across their length. |
| `full` | Every matched weight and scale. On the Hub this transfers the compared payloads in full. |

**A sample verdict covers only the selected bytes.** Check `complete`, `checked_elements` and the per-tensor `windows` (flat offset, count) in the JSON. Every mode compares the entire logical inventory. A header-only pass never issues an equivalence verdict.

## Remote reads

Hub reads prefer `model.safetensors.index.json`, then `model.safetensors`, then GGUF files discovered through the Hub model API. Local directories without an index prefer top-level safetensors. Specify a GGUF file to select one conversion in a mixed repository. Naming any member of `name-00001-of-0000N.gguf` selects the complete split set.

Shard reads require HTTP 206 and the exact `Content-Range`. GGUF headers stop at the aligned data boundary. A remote GGUF sample leaves part of each shard unread. If a required block or probe would finish reading a shard, use `--mode full`. Authentication uses `HF_TOKEN` or the standard Hugging Face token cache on the default Hub. Credentials are withheld from redirects and custom `--hf-base-url` mirrors.

`--max-gb` caps both sides **combined** in decimal GB (unlimited by default, zero disables remote reads). Terminal output and JSON `remote_bytes` count response-body bytes read for the reference, candidate and total, including listings, metadata, indexes, headers, repeated ranges and probes. HTTP headers, transport overhead and unread bodies are excluded. Requests must fit before dispatch when the size is known. The reader checks declared lengths before consuming bodies and bounds every streamed read. An unknown-length stream that exhausts the budget before EOF can be confirmed fails closed. Budget failures return `FAIL_DIFF` and exit 2.

## What counts as a difference

- Between safetensors checkpoints, `config.json`, `generation_config.json`, `tokenizer_config.json` and `tokenizer.json` get byte hashes and recursive, typed JSON comparisons. Missing files on just one side and semantic changes fail. Top-level `dtype`, `torch_dtype` and `quantization_config` in the model config may change for conversions. The report flags storage, architecture, RoPE, chat-template, special-token and vocabulary changes and gives up to 64 changes per file.
- The reader checks indexed names, byte counts, offsets, duplicates, gaps and overlaps. Missing, extra and shape-mismatched weights fail. Contiguous `gate_up_proj` and `qkv_proj` vectors or matrices can match split projections along axis 0, in gate/up and Q/K/V order. Split shapes determine the widths. Use `--no-fused` for strict names.
- Comparing decoded values permits exact dtype conversions. Changes to embeddings, norms, routing gates or `lm_head` fail by default, including a single changed bit in the same storage layout. `--allow-sensitive-diff` retains anomaly and quality checks.
- Each changed tensor must reach 15 dB SQNR and .98 cosine by default. These are adjustable screening thresholds. NaN, infinity, newly zeroed or collapsed weights and severe peer outliers fail. An unchanged zero bias is flagged without failing. For at least three comparable layer or expert tensors, a score 20 dB below the median triggers an outlier flag (scores capped at 100 dB for that test).

| Verdict | Exit | Meaning within the checked scope |
|---|---:|---|
| `BIT_EXACT` | 0 | Matching physical tensor bytes, layouts and metadata in the same format. GGUF also requires matching shard headers. |
| `LOSSLESS_EQUIVALENT` | 0 | Decoded values agree exactly across a conversion, repack or metadata reserialization. |
| `QUANTIZED_CLEAN` | 0 | Values differ and pass the configured policy. |
| `HEADERS_ONLY` | 0 | Metadata and inventory checks passed without reading weight data. |
| `FAIL_DIFF` | 2 | A check failed or input could not be verified. |

The JSON gives per-tensor and element-weighted category results. `rel_l2_err` uses the reference norm, `sqnr_db` is −20 log10 of that ratio, and infinite values use strings. `exact_match_frac` compares decoded values. Invalid pairs are flagged and excluded from metrics. The 99.9th percentile is exact through 65,536 finite pairs, then uses 64 bins per binary exponent (lower edges, under 1.6% relative error for normal numbers). SHA-256 covers each physical component in first-read order within the compared view.

## GGUF

The little-endian v2/v3 reader supports F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K and Q6_K. Windows decode only the blocks they touch. Other types, including IQ variants, Q2_K and Q3_K, fail with `unsupported_quant_type` even in header mode.

Dimensions reverse into row-major order. Names map to Hugging Face embeddings, output head, norms, attention projections, MLP projections, router, shared experts and stacked `[expert, out, in]` weights. Stacks can match individually named experts. Gate/up fusion uses contiguous gate then up rows within each expert. `--no-fused` disables splitting. Architecture-specific Q/K permutations, transposed matrices and custom expert packing require an adapter.

With GGUF, metadata hashes cover normalized fields. Cross-format checks compare available model type, dimensions, layer/head/expert counts, context and vocabulary sizes, token IDs, vocabulary by ID and merges. JSON lists `compared` and `unpaired` fields. A changed or one-sided chat template fails. Two GGUF inputs also compare the remaining `tokenizer.ggml.*` fields. Header hashes cover the original bytes.

## Synthetic probes

Add `--probe-blocks [N]` to `sample` or `full` to select up to N matched MLPs or individual experts (default 4 when enabled). Each gets `--probe-samples` inputs per family (default 8), seeded by `--seed`. Both Gaussian and sparse Laplace inputs are RMS-normalized. Gated blocks compute `down(activation(gate(x)) * up(x))`, including fused gate/up. Two-projection ReLU² blocks compute `down(relu(up(x))²)`. The config selects SiLU (fallback), ReLU² or tanh-approximate GELU.

Probes stream the selected matrices again, including in sample mode. Working memory scales with the chunk and input/activation batches. Biases, routing, attention and residual paths are excluded. These are synthetic sensitivity checks.

JSON `probe.blocks` reports each input family's relative L2 and cosine over the flattened batch, maximum absolute error and mean KL after a shared seeded 32-way random projection and softmax. This KL proxy does not measure model logits. Terminal and JSON summaries give the worst value of each metric per block and overall. Any family below `--min-probe-cosine` (default .99) or above `--max-probe-rel-l2` (default .05), nonfinite output or no eligible blocks fails with exit 2.

## Safetensors layouts

`--reference-format` and `--candidate-format` (`--format`) default to `auto`. Use an override for ambiguous packed bytes. All packing below is low nibble first, row-major, with scales in logical block order.

| Storage | Interpretation |
|---|---|
| F32, F16, BF16, FP8 E4M3FN and E5M2 | Direct values. FP8 can use multiplicative `weight_scale` or `weight_scale_inv`, including 2-D tiles described by `quantization_config.weight_block_size`. |
| MXFP4 | E2M1 pairs and one UE8M0 power of two per 32 values. Also accepts `*_blocks` with a final dimension of 16 bytes and matching `*_scales`. |
| NVFP4 | E2M1 pairs and one E4M3FN scale per 16 values. Multiply by optional scalar F32 `weight_scale_2` or divide by `weight_global_scale`. |
| `int8`, `int4` | Signed two's-complement values times floating block scales. INT4 packs two per byte. Use `--block-size` to check the inferred group size. |

For example, `proj.weight` pairs with `proj.weight_scale` or `proj.weight_scales`. Packed `proj.weight_packed` maps to `proj.weight`. Unsupported interleaving, zero points, swizzled scales and other container conventions need an adapter. Unmatched auxiliary tensors remain visible in the inventory.

Local reads map short windows. `--chunk-elements` defaults to 262,144 and is capped at 1,048,576. Weight working memory is independent of shard length. Inventory, reports and parsed metadata also consume memory proportional to their size. Limits are 32 MiB per header and 64 MiB per metadata file.

## Adapter

Use `--adapter my_layout:load` with a trusted module on the Python import path. The callable runs once per side. Return `None` for the built-in reader or a complete mapping of logical names to `CustomTensor`. A local directory can contain a custom container and no safetensors. The reader receives an element offset and count and returns a flat real array. Custom readers can establish numerical equivalence only.

```python
import numpy as np
from weight_verify.layout import CustomTensor

def load(location, tensors, config):
    if 'offset_bytes' not in tensors:
        return None
    raw = tensors['offset_bytes']

    def read(start, count):
        return np.frombuffer(raw.read(start, count), 'u1').astype(np.float32) - 128

    return {'proj.weight': CustomTensor(raw.shape, 'offset8', read)}
```

Run the offline tests from the repository root with `python3 -m unittest discover -s weight-verify/tests` or `python3 -m pytest -q weight-verify/tests`.
