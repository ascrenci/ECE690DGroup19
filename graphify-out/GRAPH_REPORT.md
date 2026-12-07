# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 126 files · ~40,588 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 13 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1095 nodes · 2056 edges · 105 communities (50 shown, 55 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 52 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1487264c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- metrics.py
- Metatron
- pytest
- model/tests/conftest.py
- T5Translator
- packages
- nas.py
- Transcriber
- test_prepare_data.py
- test_run.py
- steps
- report.py
- test_configs.py
- model/tests/conftest.py
- apply
- test_train_t5.py
- test_coreml_eval.py
- .swiftlint.yml
- convert_t5.py
- configs.py
- test_fakequant.py
- json
- metrics.py
- main
- run_validate
- NoteBuilder
- quantize
- optimization_plan
- Package.swift
- steps
- gptq.py
- test_audit.py
- t5.py
- test_distill.py
- test_nanoquant.py
- surgery.py
- test_bits.py
- factorize_and_replace
- Int
- NanoQuantLinear
- ContentView.swift
- Working agreements
- recon.py
- FakeModel
- FakeTokenizer
- properties
- NotesKit
- MetatronTests
- kd_tune_scales
- T5Translator
- fixture
- FakeDataset
- base
- env
- preBuildScripts
- Foundation
- .convert
- Enc
- vocab.py
- EncoderWrapper
- nanoquant/bits.py
- base
- Remapped
- FakeTrainer
- NanoQuant -> T5 port note
- env
- _Module
- _NoGrad
- _Arr
- _optimize
- big
- .accepts

## God Nodes (most connected - your core abstractions)
1. `group_of()` - 16 edges
2. `main()` - 16 edges
3. `T5Translator` - 15 edges
4. `NoteBuilder` - 15 edges
5. `prune()` - 15 edges
6. `NanoQuantLinear` - 14 edges
7. `apply()` - 14 edges
8. `main()` - 14 edges
9. `quantize()` - 14 edges
10. `factorize_admm_nanoquant()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → Metatron/T5Translator.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → Metatron/ContentView.swift
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → Metatron/Transcriber.swift
- `T5 adapter (`t5.py`)` --references--> `group_of()`  [INFERRED]
  quant/nanoquant/PORT.md → quant/configs.py

## Import Cycles
- None detected.

## Communities (105 total, 55 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.05
Nodes (43): check_tokenizer(), decode(), encode(), normalize(), normalize_spoken(), roundtrip_ok(), roundtrip_ok_many(), token_ids() (+35 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.13
Nodes (12): convert(), DecoderWrapper, test_convert_default_is_fp32_ios17_without_quant(), test_convert_fails_when_a_quantized_group_matches_no_const(), test_convert_fp16(), test_convert_int4_per_block(), test_convert_quantizes_between_convert_and_save(), test_convert_saves_encoder_and_decoder() (+4 more)

### Community 2 - "metrics.py"
Cohesion: 0.08
Nodes (22): Get the images (not in git), Get the results (tracked in git), Handover: pruning results, Reproduce a row, What the results say, choose(), influence(), batches() (+14 more)

### Community 3 - "Metatron"
Cohesion: 0.17
Nodes (12): package, product, dependencies, deploymentTarget, platform, preBuildScripts, scheme, type (+4 more)

### Community 4 - "pytest"
Cohesion: 0.09
Nodes (20): make_model(), model(), no_gpu(), rows(), tok(), _key(), load(), sample() (+12 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.16
Nodes (4): coreml(), _fake_convert(), _MLModel, tok()

### Community 6 - "T5Translator"
Cohesion: 0.16
Nodes (4): args(), test_channel_only_prunes_just_one_part(), test_reeval_reproduces_a_saved_model_and_uses_extra_eval_rows(), test_run_id_covers_every_method_variant()

### Community 7 - "packages"
Cohesion: 0.17
Nodes (12): from, url, path, packages, LaTeXSwiftUI, NotesKit, swift-transformers, WhisperKit (+4 more)

### Community 8 - "nas.py"
Cohesion: 0.08
Nodes (23): runs-on, steps, env, GH_TOKEN, T5_QUANT, T5_RELEASE, jobs, build (+15 more)

### Community 9 - "Transcriber"
Cohesion: 0.17
Nodes (6): Project in one paragraph, AVFoundation, ContentView, .body, Transcriber, WhisperKit

### Community 10 - "test_prepare_data.py"
Cohesion: 0.11
Nodes (23): jobs, pruning, python, quant, swift, name, on, pull_request (+15 more)

### Community 24 - "apply"
Cohesion: 0.09
Nodes (36): apply(), ffn_importance(), head_importance(), top(), uniform(), attentions(), blocks(), drop_layers() (+28 more)

### Community 25 - "test_train_t5.py"
Cohesion: 0.13
Nodes (7): data_dir(), model(), run(), _run(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), fit(), main()

### Community 26 - "test_coreml_eval.py"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - ".swiftlint.yml"
Cohesion: 0.17
Nodes (17): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+9 more)

### Community 28 - "convert_t5.py"
Cohesion: 0.11
Nodes (24): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+16 more)

### Community 29 - "configs.py"
Cohesion: 0.23
Nodes (11): group_of(), needs_ios18(), spec_for(), test_summary_counts_tied_weight_once(), test_b3_placeholder_raises(), test_configs_resolve(), test_group_of_non_gated_and_decoder_embed(), test_group_of_tiny_t5() (+3 more)

### Community 30 - "test_fakequant.py"
Cohesion: 0.14
Nodes (18): apply(), _linear(), _palettize(), quantize_tensor(), test_a0_noop(), test_error_bound_and_idempotent(), test_group_selection(), test_int4_per_channel_exact() (+10 more)

### Community 31 - "json"
Cohesion: 0.28
Nodes (7): load_eval(), main(), prune(), read_rows(), reeval(), run_id(), test_read_rows_and_load_eval()

### Community 32 - "metrics.py"
Cohesion: 0.25
Nodes (3): Clause, Clauses, ClausesTests

### Community 37 - "main"
Cohesion: 0.17
Nodes (9): greedy_agrees(), load(), main(), validate(), test_load_plain_checkpoint(), test_load_pruned_remaps_tokenizer_over_its_full_vocab(), test_load_pruned_without_vocab_pruning_keeps_tokenizer(), test_main_writes_kept_ids_and_validates_in_model_id_space() (+1 more)

### Community 38 - "run_validate"
Cohesion: 0.29
Nodes (9): fake_model(), make_predictor(), run_validate(), test_validate_fails_when_logits_diverge(), test_validate_passes_when_core_ml_matches_pytorch(), test_validate_quant_fails_when_greedy_differs_from_fake_quant(), test_validate_quant_prints_diffs_and_passes_when_it_matches_fake_quant(), test_validate_skips_off_macos() (+1 more)

### Community 39 - "NoteBuilder"
Cohesion: 0.13
Nodes (6): Filler, NoteBuilder, .markdown, .paragraphs, Segment, NotesTests

### Community 43 - "quantize"
Cohesion: 0.18
Nodes (9): main(), _progress(), quantize(), target_linears(), test_factor_shapes_match_rank(), test_quantize_end_to_end(), test_quantize_on_cuda(), test_run_main() (+1 more)

### Community 50 - "optimization_plan"
Cohesion: 0.22
Nodes (7): to_ml(), coreml_group(), optimization_plan(), quantize(), test_coreml_group(), test_optimization_plan_gives_mixed_specs_per_group(), test_optimization_plan_is_empty_when_nothing_is_quantized()

### Community 53 - "steps"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "gptq.py"
Cohesion: 0.09
Nodes (18): _Batch, _Block, _buffers(), compress(), _Forward, _gptq_cfg(), main(), _pass() (+10 more)

### Community 55 - "test_audit.py"
Cohesion: 0.15
Nodes (18): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), fake_ct(), get() (+10 more)

### Community 58 - "t5.py"
Cohesion: 0.24
Nodes (6): collect_stats(), _online_hook(), _robust_tau(), shrink(), test_collect_stats_and_shrink(), test_online_hook_rescales_on_growing_clip()

### Community 59 - "test_distill.py"
Cohesion: 0.18
Nodes (7): distill_loss(), DistillTrainer, test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher(), test_trainer_step_maps_ids_for_a_vocab_pruned_student(), test_trainer_step_with_full_vocab_teacher(), train_rows()

### Community 60 - "test_nanoquant.py"
Cohesion: 0.17
Nodes (5): capture(), samples(), test_admm_init_beats_random_binary(), test_decoder_stream_gets_encoder_output(), weighted_err()

### Community 61 - "surgery.py"
Cohesion: 0.26
Nodes (10): env(), go(), read(), test_a0(), test_a_config(), test_b_needs_marker(), test_cuda_move(), test_none() (+2 more)

### Community 62 - "test_bits.py"
Cohesion: 0.24
Nodes (8): summary(), tensor_bits(), expected(), test_palettize(), test_per_block_ceil(), test_per_channel(), test_summary(), test_unquantized_and_threshold_edge()

### Community 63 - "factorize_and_replace"
Cohesion: 0.18
Nodes (7): factorize_and_replace(), _tune(), tune_fact(), tune_nonfact(), weighted_mse(), _quantize_block(), test_block_tuning_lowers_loss()

### Community 65 - "NanoQuantLinear"
Cohesion: 0.26
Nodes (3): binary_ste(), NanoQuantLinear, test_linear_ste_finalize_and_dense()

### Community 66 - "ContentView.swift"
Cohesion: 0.25
Nodes (4): LaTeXSwiftUI, MetatronApp, .body, SwiftUI

### Community 67 - "Working agreements"
Cohesion: 0.20
Nodes (9): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, What to run (+1 more)

### Community 68 - "recon.py"
Cohesion: 0.27
Nodes (5): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx(), test_admm_solve_falls_back_when_cholesky_fails()

### Community 71 - "properties"
Cohesion: 0.25
Nodes (8): path, properties, info, CFBundleDisplayName, NSMicrophoneUsageDescription, UIApplicationSceneManifest, UILaunchScreen, UIApplicationSupportsMultipleScenes

### Community 73 - "MetatronTests"
Cohesion: 0.29
Nodes (7): target, dependencies, deploymentTarget, platform, sources, type, MetatronTests

### Community 74 - "kd_tune_scales"
Cohesion: 0.33
Nodes (4): Upstream module -> role -> here, kd_tune_scales(), rank_for(), test_rank_for()

### Community 75 - "T5Translator"
Cohesion: 0.16
Nodes (8): CoreML, T5Translator, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput, Tokenizers

### Community 76 - "fixture"
Cohesion: 0.29
Nodes (5): gptq_ckpt(), main_with_quant(), run(), pruned(), recorded()

### Community 78 - "base"
Cohesion: 0.40
Nodes (4): name, options, bundleIdPrefix, targets

### Community 80 - "preBuildScripts"
Cohesion: 0.40
Nodes (5): sources, excludes, optional, path, type

### Community 84 - "vocab.py"
Cohesion: 0.22
Nodes (5): test_apply_prunes_model_and_returns_matching_tokenizer(), test_kept_ids_are_sorted_specials_plus_used_tokens(), test_remapped_requires_specials_first(), apply(), kept_ids()

### Community 86 - "nanoquant/bits.py"
Cohesion: 0.47
Nodes (3): matrix_bits(), summary(), test_bits_known_shapes()

### Community 87 - "base"
Cohesion: 0.40
Nodes (5): ASSETCATALOG_COMPILER_APPICON_NAME, PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 90 - "NanoQuant -> T5 port note"
Cohesion: 0.29
Nodes (6): Bits, Dependencies, Human smoke test (not run by the agent), NanoQuant -> T5 port note, R1 shape checks (3 heads, inner dim 192; d_model 512; FFN 256..1024), T5 adapter (`t5.py`)

### Community 512 - ".accepts"
Cohesion: 0.24
Nodes (3): MathDetector, Words, MathDetectorTests

## Knowledge Gaps
- **11 isolated node(s):** `Metatron`, `LaTeXSwiftUI`, `CoreML`, `Tokenizers`, `missingResource` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 406 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **55 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `group_of()` connect `configs.py` to `quantize`, `test_audit.py`, `gptq.py`, `nanoquant/bits.py`, `test_bits.py`, `NanoQuant -> T5 port note`, `test_fakequant.py`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **What connects `Metatron`, `LaTeXSwiftUI`, `CoreML` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05311871227364185 - nodes in this community are weakly interconnected._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1341991341991342 - nodes in this community are weakly interconnected._
- **Should `metrics.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07777777777777778 - nodes in this community are weakly interconnected._
- **Should `pytest` be split into smaller, more focused modules?**
  _Cohesion score 0.09206349206349207 - nodes in this community are weakly interconnected._
- **Should `nas.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._