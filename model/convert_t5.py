#!/usr/bin/env python3
"""Convert a T5 checkpoint to Core ML (encoder + decoder) for on-device use.

Outputs, under --out:
  T5Encoder.mlpackage     input_ids, attention_mask            -> last_hidden_state
  T5Decoder.mlpackage     decoder_input_ids, encoder_hidden_states,
                          encoder_attention_mask, position     -> logits (1, vocab)
  t5_tokenizer/           tokenizer.json, tokenizer_config.json, config.json, t5_meta.json

First pass, deliberately simple (pruning/quantization/KV-cache come later):
  * fixed sequence lengths (inputs are padded),
  * decoder recomputes the whole prefix every step (no KV cache),
  * float32 weights by default (T5 is fragile in fp16); --precision fp16 and --quant A1..A5 opt in,
  * the decoder only returns logits for ONE position, selected by `position`,
    so we don't compute/copy a (max_dec x vocab) logits tensor every step.

Conversion works on any OS, but validation (running the Core ML models) needs macOS.
"""
import argparse
import copy
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

import latex_chars

QUANT = Path(__file__).resolve().parent.parent / "quant"
sys.path.insert(0, str(QUANT))
import configs  # noqa: E402  (quant/configs.py)

PROMPT = latex_chars.PROMPT  # shared with training; also written to t5_meta.json for the app
PRUNING = Path(__file__).resolve().parent.parent / "pruning"

# Core ML const names are the torch parameter names with "." -> "_" (plus prefixes/suffixes the converter adds).
_COREML_GROUPS = (
    (re.compile(r"(^|_)(shared|embed_tokens)_weight"), "embed"),
    (re.compile(r"(^|_)lm_head_weight"), "lm_head"),
    (re.compile(r"_(SelfAttention|EncDecAttention)_[qkvo]_weight"), "attn"),
    (re.compile(r"_DenseReluDense_(wi_0|wi_1|wi|wo)_weight"), "ffn"),
)


def coreml_group(const_name):
    """configs.group_of for a Core ML const name; None for norms, relative_attention_bias, activations."""
    return next((group for rx, group in _COREML_GROUPS if rx.search(const_name)), None)


def optimization_plan(cfg, weight_names):
    """[(kind, {const name: spec})] in the order to apply. Palettization first, then linear: the weight sets are
    disjoint, so each pass only touches its own consts."""
    by_kind = {"palettize": {}, "linear": {}}
    for name in weight_names:
        group = coreml_group(name)
        spec = group and configs.spec_for(cfg, group)
        if spec:
            by_kind[spec["kind"]][name] = spec
    return [(kind, specs) for kind, specs in by_kind.items() if specs]


def quantize(mlmodel, cfg):
    """Weight-only compression of a converted program; compute stays in the program's precision."""
    import coremltools as ct

    opt = ct.optimize.coreml
    names = list(opt.get_weights_metadata(mlmodel))
    # lm_head lives only in the decoder package; any other unmatched group means the const names changed
    missing = {g for g in configs.GROUPS if g != "lm_head" and configs.spec_for(cfg, g)} - {coreml_group(n) for n in names}
    if missing:
        raise ValueError(f"no Core ML weights matched {sorted(missing)}: check coreml_group against {names[:5]}")
    for kind, specs in optimization_plan(cfg, names):
        if kind == "linear":
            make = lambda s: opt.OpLinearQuantizerConfig(  # noqa: E731
                mode="linear_symmetric", dtype=f"int{s['bits']}", granularity=s["granularity"],
                block_size=s.get("block_size", 32), weight_threshold=configs.WEIGHT_THRESHOLD)
            apply = opt.linear_quantize_weights
        else:
            make = lambda s: opt.OpPalettizerConfig(  # noqa: E731
                mode="kmeans", nbits=s["bits"], granularity=s["granularity"],
                weight_threshold=configs.WEIGHT_THRESHOLD)
            apply = opt.palettize_weights
        mlmodel = apply(mlmodel, opt.OptimizationConfig(op_name_configs={n: make(s) for n, s in specs.items()}))
    return mlmodel


class EncoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder

    def forward(self, input_ids, attention_mask):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=False)[0]


class DecoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder
        self.lm_head = model.lm_head
        # t5-small ties input/output embeddings and rescales; flan-t5 does not.
        self.scale = model.config.d_model**-0.5 if model.config.tie_word_embeddings else 1.0

    def forward(self, decoder_input_ids, encoder_hidden_states, encoder_attention_mask, position):
        hidden = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=False,
        )[0]
        hidden = torch.index_select(hidden, 1, position) * self.scale  # (1, 1, d_model)
        return self.lm_head(hidden)[:, 0, :]  # (1, vocab)


def convert(model, enc_len, dec_len, out, precision="fp32", cfg=None):
    import coremltools as ct

    d_model = model.config.d_model
    ids = torch.zeros((1, enc_len), dtype=torch.int32)
    mask = torch.ones((1, enc_len), dtype=torch.int32)
    dec_ids = torch.zeros((1, dec_len), dtype=torch.int32)
    hidden = torch.zeros((1, enc_len, d_model), dtype=torch.float32)
    pos = torch.zeros((1,), dtype=torch.int32)

    def to_ml(module, example, inputs, outputs, path):
        print(f"tracing {path.name} ...")
        traced = torch.jit.trace(module.eval(), example, strict=False)
        print(f"converting {path.name} ...")
        ml = ct.convert(
            traced,
            inputs=inputs,
            outputs=outputs,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18 if cfg and configs.needs_ios18(cfg) else ct.target.iOS17,
            compute_precision={"fp32": ct.precision.FLOAT32, "fp16": ct.precision.FLOAT16}[precision],
        )
        if cfg:
            ml = quantize(ml, cfg)
        ml.save(str(path))

    to_ml(
        EncoderWrapper(model),
        (ids, mask),
        [
            ct.TensorType("input_ids", shape=(1, enc_len), dtype=np.int32),
            ct.TensorType("attention_mask", shape=(1, enc_len), dtype=np.int32),
        ],
        [ct.TensorType("last_hidden_state")],
        out / "T5Encoder.mlpackage",
    )
    to_ml(
        DecoderWrapper(model),
        (dec_ids, hidden, mask, pos),
        [
            ct.TensorType("decoder_input_ids", shape=(1, dec_len), dtype=np.int32),
            ct.TensorType("encoder_hidden_states", shape=(1, enc_len, d_model), dtype=np.float32),
            ct.TensorType("encoder_attention_mask", shape=(1, enc_len), dtype=np.int32),
            ct.TensorType("position", shape=(1,), dtype=np.int32),
        ],
        [ct.TensorType("logits")],
        out / "T5Decoder.mlpackage",
    )


def greedy_agrees(seq, ref):
    return seq[: len(ref)] == ref[: len(seq)]


def validate(model, tokenizer, enc_len, dec_len, out, fq=None, max_new=24):
    """Compare Core ML greedy decoding against PyTorch. Needs macOS.

    fq is the PyTorch fake-quant model for a --quant run: then the logit diffs are only printed and the run
    fails only when Core ML's greedy output differs from fq's."""
    if platform.system() != "Darwin":
        print("skipping validation (Core ML runtime needs macOS)")
        return
    import coremltools as ct

    cpu = ct.ComputeUnit.CPU_ONLY
    enc = ct.models.MLModel(str(out / "T5Encoder.mlpackage"), compute_units=cpu)
    dec = ct.models.MLModel(str(out / "T5Decoder.mlpackage"), compute_units=cpu)

    text = PROMPT + "x squared plus y squared equals r squared"
    token_ids = tokenizer(text, return_tensors="pt").input_ids[0].tolist()  # includes </s>
    assert len(token_ids) <= enc_len, "validation prompt longer than encoder length"
    n = len(token_ids)
    ids = np.zeros((1, enc_len), dtype=np.int32)
    ids[0, :n] = token_ids
    mask = np.zeros((1, enc_len), dtype=np.int32)
    mask[0, :n] = 1

    hidden = enc.predict({"input_ids": ids, "attention_mask": mask})["last_hidden_state"]

    start, eos = model.config.decoder_start_token_id, model.config.eos_token_id
    seq = [start]
    first_logits = None
    for step in range(min(max_new, dec_len - 1)):
        dec_in = np.zeros((1, dec_len), dtype=np.int32)
        dec_in[0, : len(seq)] = seq
        logits = dec.predict(
            {
                "decoder_input_ids": dec_in,
                "encoder_hidden_states": hidden,
                "encoder_attention_mask": mask,
                "position": np.array([step], dtype=np.int32),
            }
        )["logits"]
        if first_logits is None:
            first_logits = logits[0]
        nxt = int(np.argmax(logits[0]))
        seq.append(nxt)
        if nxt == eos:
            break

    def reference(m):
        with torch.no_grad():
            ref_in = torch.tensor([token_ids])
            logits = m(input_ids=ref_in, decoder_input_ids=torch.tensor([[start]])).logits[0, 0].numpy()
            return float(np.abs(first_logits - logits).max()), m.generate(ref_in, do_sample=False, max_new_tokens=max_new)[0].tolist()

    diff, ref = reference(model)
    print(f"first-step max |logit diff| vs PyTorch: {diff:.5f}")
    print(f"Core ML : {tokenizer.decode(seq, skip_special_tokens=True)!r}")
    print(f"PyTorch : {tokenizer.decode(ref, skip_special_tokens=True)!r}")
    print(f"greedy agrees with PyTorch: {greedy_agrees(seq, ref)}")
    if fq is None:
        if not greedy_agrees(seq, ref):
            print("WARNING: greedy outputs differ")
        if diff > 0.05:
            sys.exit(f"validation failed: logits differ by {diff}")
        return
    fq_diff, fq_ref = reference(fq)
    print(f"first-step max |logit diff| vs fake-quant: {fq_diff:.5f}")
    print(f"Fake-quant : {tokenizer.decode(fq_ref, skip_special_tokens=True)!r}")
    print(f"greedy agrees with fake-quant: {greedy_agrees(seq, fq_ref)}")
    if not greedy_agrees(seq, fq_ref):
        sys.exit("validation failed: Core ML greedy output differs from the fake-quant model")


def load(path):
    """A HF checkpoint, or a pruned one: pruning/surgery.py's model.pt + spec.json next to the base config and
    tokenizer. Returns (model, tokenizer, tokenizer in the model's id space, kept vocab ids or None)."""
    tok = AutoTokenizer.from_pretrained(path, clean_up_tokenization_spaces=False)
    if not (Path(path) / "spec.json").exists():
        return T5ForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32).eval(), tok, tok, None
    sys.path.insert(0, str(PRUNING))
    import surgery
    import vocab

    model = T5ForConditionalGeneration(T5Config.from_pretrained(path))
    kept = surgery.load(model, Path(path))
    return model.eval(), tok, tok if kept is None else vocab.Remapped(tok, kept, len(tok)), kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/flan-t5-small")
    ap.add_argument("--out", type=Path, default=Path("HelloWorld/Models"))
    ap.add_argument("--enc-len", type=int, default=128, help="max encoder tokens (padded)")
    ap.add_argument("--dec-len", type=int, default=128, help="max decoder tokens (padded)")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32", help="fp16 is variant A0")
    ap.add_argument("--quant", choices=["A1", "A2", "A3", "A4", "A5"], help="weight-only config from quant/configs.py")
    args = ap.parse_args()
    cfg = configs.CONFIGS[args.quant] if args.quant else None

    args.out.mkdir(parents=True, exist_ok=True)
    tok_dir = args.out / "t5_tokenizer"

    print(f"loading {args.model} ...")
    model, tokenizer, model_tokenizer, kept = load(args.model)
    latex_chars.check_tokenizer(tokenizer)  # the LaTeX<->T5 character mapping relies on this vocab
    quant_id = args.quant
    marker = Path(args.model) / "gptq.json"
    if marker.exists():
        if args.quant:
            ap.error("GPTQ checkpoint is already quantized: drop --quant")
        import gptq

        gptq.restore(model, args.model)
        quant_id = json.loads(marker.read_text())["config"]
        # attn/ffn carry GPTQ scales (_COREML_ buffers) that ct.convert turns into 4-bit consts; only embed/lm_head left
        cfg = {**configs.CONFIGS[quant_id], "attn": None, "ffn": None}

    tokenizer.save_pretrained(tok_dir)
    model.config.save_pretrained(tok_dir)  # swift-transformers wants config.json next to the tokenizer
    (tok_dir / "t5_meta.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "prompt": PROMPT,
                "maxEncoderLength": args.enc_len,
                "maxDecoderLength": args.dec_len,
                "padTokenId": model.config.pad_token_id,
                "eosTokenId": model.config.eos_token_id,
                "decoderStartTokenId": model.config.decoder_start_token_id,
                "vocabSize": model.config.vocab_size,
                # T5 output -> LaTeX, applied in order (see latex_chars.py)
                "latexDecode": [list(step) for step in latex_chars.DECODE_STEPS],
                # Pruned vocab: model id i is tokenizer id keptIds[i]. Null when the vocab is unpruned.
                "keptIds": kept,
                "precision": args.precision,
                "quant": quant_id,
            },
            indent=2,
        )
    )

    convert(model, args.enc_len, args.dec_len, args.out, args.precision, cfg)
    if not args.no_validate:
        fq = None
        if cfg:
            import fakequant

            fq = copy.deepcopy(model)
            fakequant.apply(fq, cfg)
        validate(model, model_tokenizer, args.enc_len, args.dec_len, args.out, fq)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
