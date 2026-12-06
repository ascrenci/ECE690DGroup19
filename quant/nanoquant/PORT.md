# NanoQuant -> T5 port note

Upstream: https://github.com/SamsungLabs/NanoQuant, commit `a9e0a430881ff80d83b622c3129e330dc33c04f5` (Apache-2.0,
arXiv 2602.06694). Simulation only: after quantization the model is dense fp32 with reconstructed weights.

## Upstream module -> role -> here
| Stage | Upstream (`src/nanoquant/`) | Generic or model-specific | Here |
|---|---|---|---|
| Hessian collection (diag input / output-grad second moments, online clipping, shrinkage) | `core/importance.py` | generic hooks; the loss and `model.model(...)` calls are decoder-only | `stats.py` (T5 seq2seq loss; online strategy only) |
| ADMM low-rank binary init | `core/admm_nq.py` (`admm_dbf.py` = alternative, dropped) | generic | `admm.py` |
| Block STE reconstruction (tune dense, ADMM, tune factors) | `core/compress_block.py` | generic | `recon.py` |
| Block loop and streams | `core/compress_model.py: compress_block_recon`, `utils/load_utils.py: cache_inputs_and_kwargs`, `utils/utils.py` (layer names, `get_decoder_layers`, `calculate_ranks`) | **model-specific** (OPT/Llama/Qwen/Gemma/Rnj-1) | replaced by `t5.py` |
| Model-level scale calibration (KL on logits) | `core/compress_model.py: compress_model_recon` | generic | `recon.kd_tune_scales` |
| Bit accounting | rank formula in `utils/utils.py: calculate_ranks` | generic | `t5.rank_for`, `bits.py` |
| Quantized linear | `modules/linear.py` | generic (kernel / packing parts excluded) | `linear.py` (dense simulation, fp32, no bias) |
| Out of scope | `kernel/` (CUDA, gemlite, marlin), `modules/hub.py`, `main.py`, `optimi/`, `utils/{data,eval}_utils.py` | | not ported |

## Dependencies
Upstream `pyproject.toml` lists: accelerate, cut_cross_entropy, datasets>=4, gemlite, lm_eval, loguru, optimum,
torch>=2.6, tqdm, transformers==4.51.3, zeus-ml (plus vendored `optimi`, MIT, an AdamW).
The ported core needs only torch (+numpy transitively). Replaced: `cut_cross_entropy` by the model's own T5 loss,
`optimi.AdamW` by `torch.optim.AdamW` (weight_decay 0), `tqdm`/`loguru` dropped. **No new dependency.**
Not used: gemlite, lm_eval, optimum, zeus-ml, triton, kernels.

## T5 adapter (`t5.py`)
(a) Quantized: attention q, k, v, o (self and cross) and FFN wi / wi_0 / wi_1 / wo, selected with
`configs.group_of`. Embeddings, lm_head, layer norms, relative bias untouched (tested).
(b) Streams: encoder blocks start from the embedded inputs; decoder blocks from the teacher-forced target embeddings,
with the full-precision encoder output passed as `encoder_hidden_states` (recorded from a teacher forward pass).
Each stream is replayed per sample (batch 1, own length, per-sample block kwargs incl. position bias).
(c) Block target: the fp32 block's output on the fp32 stream; the student stream is the output of the already
quantized earlier blocks. Importance weights = the block's `DenseReluDense.wo` output-gradient statistic (upstream: down_proj / fc2).
(d) Model level: KL(teacher || student) on decoder logits, training only the scale vectors.
Then every NanoQuantLinear is replaced by an `nn.Linear` with the reconstructed weight.

## Bits
Matrix (out, in) at rank r: `(r + 16) * (out + in)` bits (binary U, V plus two fp16 scale vectors; no other metadata).
`--target-bpw` -> rank = largest multiple of 32 with `(r + 16)(out + in) <= bpw * out * in`, min 32, max min(out, in)
(upstream rule). Embeddings / lm_head count `--embed-bits` (default 16) in `total_bytes`; others fp16.

## R1 shape checks (3 heads, inner dim 192; d_model 512; FFN 256..1024)
Shapes: q/k/v (192, 512), o (512, 192), wi_* (w, 512), wo (512, w).
- Upstream has no divisibility requirement on dims. Only the rank is rounded to a multiple of 32 and capped at
  min(out, in); 192 and 256..1024 are all multiples of 32. Transposed (out < in) matrices are handled by `is_transpose`.
- Rank (actual bpw) per target: attn 192x512 / FFN 256x512 / FFN 1024x512
  - 2.0: 192 (1.49) / 256 (1.59) / 512 (1.55). **C1 is capped by min(out, in): R1's matrices cannot reach 2.0 bpw.**
  - 1.0: 96 (0.80) / 128 (0.84) / 320 (0.98)
  - 0.8: 64 (0.57) / 96 (0.66) / 256 (0.80)
  - 0.55: 32 (0.34) / 64 (0.47) / 160 (0.52). The 32-rank floor is below target for the small attention matrices.
  Report the actual `body_bpw` per run, not the target.

## Human smoke test (not run by the agent)
```
git clone https://github.com/SamsungLabs/NanoQuant && cd NanoQuant && pip install -e .   # needs a CUDA GPU
python -m nanoquant.main --model_id facebook/opt-125m --qmodel_path opt125m-1bit.pt --num_calib_samples 128 \
  --nonfact_epochs 8 --fact_epochs 8 --admm_outer_iters 400 --ppl_task wikitext2
# this port, from <repo>/quant (CPU is fine but slow at 128 samples x 8 epochs; use a GPU box or cluster):
python -m nanoquant.run --checkpoint <dir> --checkpoint-id R1 --target-bpw 1.0 \
  --calib data/metrics-quant/calib-0-512.json --data model/data --out data/metrics-quant
```
