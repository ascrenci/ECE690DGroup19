# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 135 files · ~43,886 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 14 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1182 nodes · 2218 edges · 105 communities (54 shown, 51 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 74 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f28801f3`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- Metrics
- Metatron
- pruning/tests/conftest.py
- model/tests/conftest.py
- pytest
- packages
- nas.py
- ContentView
- test_prepare_data.py
- train_t5.py
- steps
- report.py
- test_configs.py
- model/tests/conftest.py
- apply
- NoteBuilder
- test_coreml_eval.py
- json
- compare.py
- configs.py
- test_fakequant.py
- main
- json
- layers.py
- run_validate
- .split
- convert_t5.py
- Action
- Package.swift
- steps
- test_gptq.py
- test_audit.py
- t5.py
- DistillTrainer
- test_nanoquant.py
- test_bits.py
- quant/tests/conftest.py
- factorize_and_replace
- ContentView
- NanoQuantLinear
- ContentView.swift
- Working agreements
- recon.py
- Segment
- FakeTokenizer
- properties
- NotesKit
- MetatronTests
- kd_tune_scales
- T5Translator
- MetricsTab.swift
- Session
- base
- FakeModel
- preBuildScripts
- NanoQuant -> T5 port note
- FakeDataset
- Enc
- optimization_plan
- FakeTrainer
- nanoquant/bits.py
- base
- Remapped
- DecoderWrapper
- _Module
- _NoGrad
- big
- fixture
- EncoderWrapper
- _Arr
- _optimize
- .accepts

## God Nodes (most connected - your core abstractions)
1. `Metrics` - 23 edges
2. `Transcriber` - 17 edges
3. `NoteBuilder` - 16 edges
4. `main()` - 16 edges
5. `group_of()` - 16 edges
6. `ContentView` - 15 edges
7. `T5Translator` - 15 edges
8. `prune()` - 15 edges
9. `NanoQuantLinear` - 14 edges
10. `apply()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → Metatron/ContentView.swift
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → Metatron/Transcriber.swift
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → Metatron/T5Translator.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `.document` --references--> `NoteBuilder`  [INFERRED]
  Metatron/ContentView.swift → NotesKit/Sources/NotesKit/Notes.swift

## Import Cycles
- None detected.

## Communities (105 total, 51 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.06
Nodes (41): check_tokenizer(), decode(), encode(), normalize(), normalize_spoken(), roundtrip_ok(), roundtrip_ok_many(), token_ids() (+33 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.20
Nodes (7): convert(), test_convert_default_is_fp32_ios17_without_quant(), test_convert_fails_when_a_quantized_group_matches_no_const(), test_convert_fp16(), test_convert_int4_per_block(), test_convert_quantizes_between_convert_and_save(), test_convert_saves_encoder_and_decoder()

### Community 2 - "Metrics"
Cohesion: 0.16
Nodes (9): Duration, .seconds, Metrics, .meanMS, .medianMS, .p95MS, .report, .rows (+1 more)

### Community 3 - "Metatron"
Cohesion: 0.17
Nodes (12): package, product, dependencies, deploymentTarget, platform, preBuildScripts, scheme, type (+4 more)

### Community 4 - "pruning/tests/conftest.py"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.16
Nodes (4): coreml(), _fake_convert(), _MLModel, tok()

### Community 6 - "pytest"
Cohesion: 0.16
Nodes (11): distill_loss(), test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher(), test_trainer_step_maps_ids_for_a_vocab_pruned_student(), test_trainer_step_with_full_vocab_teacher(), train_rows(), test_apply_prunes_model_and_returns_matching_tokenizer(), test_kept_ids_are_sorted_specials_plus_used_tokens() (+3 more)

### Community 7 - "packages"
Cohesion: 0.17
Nodes (12): from, url, path, packages, LaTeXSwiftUI, NotesKit, swift-transformers, WhisperKit (+4 more)

### Community 8 - "nas.py"
Cohesion: 0.08
Nodes (23): runs-on, steps, env, GH_TOKEN, T5_QUANT, T5_RELEASE, jobs, build (+15 more)

### Community 9 - "ContentView"
Cohesion: 0.18
Nodes (4): Combine, .controls, Transcriber, WhisperKit

### Community 10 - "test_prepare_data.py"
Cohesion: 0.11
Nodes (23): jobs, pruning, python, quant, swift, name, on, pull_request (+15 more)

### Community 12 - "train_t5.py"
Cohesion: 0.09
Nodes (19): data_dir(), model(), run(), _run(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), evaluate(), fit() (+11 more)

### Community 24 - "apply"
Cohesion: 0.05
Nodes (51): Get the images (not in git), Get the results (tracked in git), Handover: pruning results, Reproduce a row, What the results say, apply(), ffn_importance(), head_importance() (+43 more)

### Community 25 - "NoteBuilder"
Cohesion: 0.16
Nodes (5): Foundation, Filler, NoteBuilder, .markdown, .paragraphs

### Community 26 - "test_coreml_eval.py"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - "json"
Cohesion: 0.06
Nodes (32): write(), cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move() (+24 more)

### Community 28 - "compare.py"
Cohesion: 0.11
Nodes (24): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+16 more)

### Community 29 - "configs.py"
Cohesion: 0.23
Nodes (11): group_of(), needs_ios18(), spec_for(), test_summary_counts_tied_weight_once(), test_b3_placeholder_raises(), test_configs_resolve(), test_group_of_non_gated_and_decoder_embed(), test_group_of_tiny_t5() (+3 more)

### Community 30 - "test_fakequant.py"
Cohesion: 0.14
Nodes (18): apply(), _linear(), _palettize(), quantize_tensor(), test_a0_noop(), test_error_bound_and_idempotent(), test_group_selection(), test_int4_per_channel_exact() (+10 more)

### Community 31 - "main"
Cohesion: 0.17
Nodes (9): greedy_agrees(), load(), main(), validate(), test_load_plain_checkpoint(), test_load_pruned_remaps_tokenizer_over_its_full_vocab(), test_load_pruned_without_vocab_pruning_keeps_tokenizer(), test_main_writes_kept_ids_and_validates_in_model_id_space() (+1 more)

### Community 32 - "json"
Cohesion: 0.32
Nodes (10): _key(), load(), sample(), save(), mk(), test_overlap_raises(), test_proxy_overlap_with_eval_is_ignored(), test_sample_all_rows_covers_pool_but_never_proxy() (+2 more)

### Community 37 - "layers.py"
Cohesion: 0.22
Nodes (5): choose(), influence(), batches(), test_choose_keeps_block_zero_and_the_highest_influence_others(), test_influence_gives_one_nonnegative_score_per_decoder_block()

### Community 38 - "run_validate"
Cohesion: 0.29
Nodes (9): fake_model(), make_predictor(), run_validate(), test_validate_fails_when_logits_diverge(), test_validate_passes_when_core_ml_matches_pytorch(), test_validate_quant_fails_when_greedy_differs_from_fake_quant(), test_validate_quant_prints_diffs_and_passes_when_it_matches_fake_quant(), test_validate_skips_off_macos() (+1 more)

### Community 39 - ".split"
Cohesion: 0.24
Nodes (3): Clause, Clauses, ClausesTests

### Community 43 - "convert_t5.py"
Cohesion: 0.16
Nodes (5): main(), record(), _Batch, _gptq_cfg(), _pass()

### Community 50 - "Action"
Cohesion: 0.15
Nodes (8): Action, finish, newDocument, pause, resume, start, .title, SessionTests

### Community 53 - "steps"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "test_gptq.py"
Cohesion: 0.10
Nodes (15): _Block, _buffers(), compress(), _Forward, main(), restore(), save(), big() (+7 more)

### Community 55 - "test_audit.py"
Cohesion: 0.15
Nodes (18): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), fake_ct(), get() (+10 more)

### Community 58 - "t5.py"
Cohesion: 0.15
Nodes (12): main(), collect_stats(), _online_hook(), _robust_tau(), shrink(), _progress(), quantize(), _quantize_block() (+4 more)

### Community 60 - "test_nanoquant.py"
Cohesion: 0.14
Nodes (8): samples(), test_admm_init_beats_random_binary(), test_admm_solve_falls_back_when_cholesky_fails(), test_factor_shapes_match_rank(), test_quantize_on_cuda(), test_run_main(), test_target_linears_only_attn_and_ffn(), weighted_err()

### Community 61 - "test_bits.py"
Cohesion: 0.24
Nodes (8): summary(), tensor_bits(), expected(), test_palettize(), test_per_block_ceil(), test_per_channel(), test_summary(), test_unquantized_and_threshold_edge()

### Community 62 - "quant/tests/conftest.py"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 63 - "factorize_and_replace"
Cohesion: 0.17
Nodes (7): _tune(), tune_fact(), tune_nonfact(), weighted_mse(), capture(), test_block_tuning_lowers_loss(), test_decoder_stream_gets_encoder_output()

### Community 64 - "ContentView"
Cohesion: 0.31
Nodes (7): ContentView, .body, .document, .live, LiveMetrics, MetricsTab, .body

### Community 65 - "NanoQuantLinear"
Cohesion: 0.26
Nodes (3): binary_ste(), NanoQuantLinear, test_linear_ste_finalize_and_dense()

### Community 66 - "ContentView.swift"
Cohesion: 0.25
Nodes (4): LaTeXSwiftUI, MetatronApp, .body, SwiftUI

### Community 67 - "Working agreements"
Cohesion: 0.18
Nodes (10): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, Project in one paragraph (+2 more)

### Community 68 - "recon.py"
Cohesion: 0.23
Nodes (5): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx(), factorize_and_replace()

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
Cohesion: 0.11
Nodes (10): CoreML, Metatron, T5Translator, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput (+2 more)

### Community 76 - "MetricsTab.swift"
Cohesion: 0.24
Nodes (3): DeviceProbe, Observation, UIKit

### Community 77 - "Session"
Cohesion: 0.25
Nodes (6): Session, .actions, finished, idle, paused, recording

### Community 78 - "base"
Cohesion: 0.40
Nodes (4): name, options, bundleIdPrefix, targets

### Community 80 - "preBuildScripts"
Cohesion: 0.40
Nodes (5): sources, excludes, optional, path, type

### Community 81 - "NanoQuant -> T5 port note"
Cohesion: 0.29
Nodes (6): Bits, Dependencies, Human smoke test (not run by the agent), NanoQuant -> T5 port note, R1 shape checks (3 heads, inner dim 192; d_model 512; FFN 256..1024), T5 adapter (`t5.py`)

### Community 84 - "optimization_plan"
Cohesion: 0.22
Nodes (7): to_ml(), coreml_group(), optimization_plan(), quantize(), test_coreml_group(), test_optimization_plan_gives_mixed_specs_per_group(), test_optimization_plan_is_empty_when_nothing_is_quantized()

### Community 86 - "nanoquant/bits.py"
Cohesion: 0.47
Nodes (3): matrix_bits(), summary(), test_bits_known_shapes()

### Community 87 - "base"
Cohesion: 0.40
Nodes (5): ASSETCATALOG_COMPILER_APPICON_NAME, PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 89 - "DecoderWrapper"
Cohesion: 0.25
Nodes (5): DecoderWrapper, test_convert_target_follows_the_config(), test_decoder_wrapper_selects_position_and_rescales_when_tied(), test_main_rejects_non_a_configs(), test_optimization_plan_groups_weights_by_kind()

### Community 94 - "fixture"
Cohesion: 0.29
Nodes (5): gptq_ckpt(), main_with_quant(), run(), pruned(), recorded()

### Community 512 - ".accepts"
Cohesion: 0.06
Nodes (10): Converter, LaTeXCleanup, MathDetector, Words, MathGuard, ConverterTests, Failed, LaTeXCleanupTests (+2 more)

## Knowledge Gaps
- **27 isolated node(s):** `LaTeXSwiftUI`, `Observation`, `.body`, `Combine`, `.meanMS` (+22 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 432 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **51 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Are the 6 inferred relationships involving `Metrics` (e.g. with `.perform()` and `LiveMetrics`) actually correct?**
  _`Metrics` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `LaTeXSwiftUI`, `Observation`, `.body` to the rest of the system?**
  _27 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05662862159789289 - nodes in this community are weakly interconnected._
- **Should `nas.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._
- **Should `test_prepare_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11 - nodes in this community are weakly interconnected._
- **Should `train_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0855614973262032 - nodes in this community are weakly interconnected._
- **Should `apply` be split into smaller, more focused modules?**
  _Cohesion score 0.054385964912280704 - nodes in this community are weakly interconnected._