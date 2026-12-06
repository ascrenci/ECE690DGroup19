# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 122 files · ~40,134 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 13 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1092 nodes · 2052 edges · 104 communities (49 shown, 55 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 52 edges (avg confidence: 0.84)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `06e0dfe0`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- test_prepare_data.py
- HelloWorld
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
- latex_chars.py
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
- torch
- test_nanoquant.py
- surgery.py
- DecoderWrapper
- factorize_and_replace
- Int
- NanoQuantLinear
- ContentView
- Working agreements
- main
- FakeModel
- FakeTokenizer
- properties
- NotesKit
- HelloWorldTests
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
- fake_fakequant
- EncoderWrapper
- nanoquant/bits.py
- base
- T5Translator.swift
- FakeTrainer
- capture
- preBuildScripts
- _Module
- _NoGrad
- _Arr
- _optimize
- .accepts

## God Nodes (most connected - your core abstractions)
1. `main()` - 16 edges
2. `group_of()` - 16 edges
3. `T5Translator` - 15 edges
4. `NoteBuilder` - 15 edges
5. `prune()` - 15 edges
6. `apply()` - 14 edges
7. `main()` - 14 edges
8. `factorize_admm_nanoquant()` - 14 edges
9. `NanoQuantLinear` - 14 edges
10. `quantize()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → HelloWorld/Transcriber.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → HelloWorld/ContentView.swift
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → HelloWorld/T5Translator.swift
- `ContentView` --calls--> `NoteBuilder`  [INFERRED]
  HelloWorld/ContentView.swift → NotesKit/Sources/NotesKit/Notes.swift

## Import Cycles
- None detected.

## Communities (104 total, 55 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.13
Nodes (14): check_tokenizer(), roundtrip_ok(), AllProducible, DropsSpaces, NoQuestionMark, NoX, test_check_tokenizer_accepts_t5_like_vocab(), test_check_tokenizer_notes_when_vocab_can_produce_unproducible() (+6 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.20
Nodes (7): convert(), test_convert_default_is_fp32_ios17_without_quant(), test_convert_fails_when_a_quantized_group_matches_no_const(), test_convert_fp16(), test_convert_int4_per_block(), test_convert_quantizes_between_convert_and_save(), test_convert_saves_encoder_and_decoder()

### Community 2 - "test_prepare_data.py"
Cohesion: 0.26
Nodes (13): args(), read(), row(), run(), Stream, test_any_batch_size_gives_the_same_rows_and_counts(), test_cap_stops_reading_a_stream_of_unusable_rows(), test_duplicates_are_caught_across_batches() (+5 more)

### Community 3 - "HelloWorld"
Cohesion: 0.22
Nodes (9): package, product, dependencies, deploymentTarget, platform, scheme, type, testTargets (+1 more)

### Community 4 - "pytest"
Cohesion: 0.09
Nodes (20): make_model(), model(), no_gpu(), rows(), tok(), _key(), load(), sample() (+12 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.16
Nodes (4): coreml(), _fake_convert(), _MLModel, tok()

### Community 6 - "T5Translator"
Cohesion: 0.12
Nodes (7): run_id(), args(), env(), go(), test_channel_only_prunes_just_one_part(), test_reeval_reproduces_a_saved_model_and_uses_extra_eval_rows(), test_run_id_covers_every_method_variant()

### Community 7 - "packages"
Cohesion: 0.17
Nodes (12): from, url, path, packages, LaTeXSwiftUI, NotesKit, swift-transformers, WhisperKit (+4 more)

### Community 8 - "nas.py"
Cohesion: 0.08
Nodes (23): runs-on, steps, env, GH_TOKEN, T5_QUANT, T5_RELEASE, jobs, build (+15 more)

### Community 9 - "Transcriber"
Cohesion: 0.22
Nodes (4): AVFoundation, .body, Transcriber, WhisperKit

### Community 10 - "test_prepare_data.py"
Cohesion: 0.11
Nodes (23): jobs, pruning, python, quant, swift, name, on, pull_request (+15 more)

### Community 24 - "apply"
Cohesion: 0.05
Nodes (51): Get the images (not in git), Get the results (tracked in git), Handover: pruning results, Reproduce a row, What the results say, apply(), ffn_importance(), head_importance() (+43 more)

### Community 25 - "test_train_t5.py"
Cohesion: 0.12
Nodes (9): data_dir(), model(), run(), _run(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), evaluate(), fit() (+1 more)

### Community 26 - "test_coreml_eval.py"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - ".swiftlint.yml"
Cohesion: 0.16
Nodes (18): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+10 more)

### Community 28 - "convert_t5.py"
Cohesion: 0.11
Nodes (24): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+16 more)

### Community 29 - "latex_chars.py"
Cohesion: 0.23
Nodes (8): decode(), encode(), normalize(), roundtrip_ok_many(), test_encode_and_decode_round_trip(), test_encode_rejects_unrepresentable(), test_normalize_strips_dollars_and_collapses_whitespace(), test_roundtrip_ok_many_empty()

### Community 30 - "test_fakequant.py"
Cohesion: 0.05
Nodes (44): summary(), tensor_bits(), group_of(), needs_ios18(), spec_for(), apply(), _linear(), _palettize() (+36 more)

### Community 31 - "json"
Cohesion: 0.21
Nodes (7): write(), load_eval(), main(), prune(), read_rows(), reeval(), test_read_rows_and_load_eval()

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
Cohesion: 0.14
Nodes (6): Filler, NoteBuilder, .markdown, .paragraphs, Segment, NotesTests

### Community 43 - "quantize"
Cohesion: 0.22
Nodes (8): main(), _progress(), quantize(), target_linears(), test_factor_shapes_match_rank(), test_quantize_end_to_end(), test_quantize_on_cuda(), test_target_linears_only_attn_and_ffn()

### Community 50 - "optimization_plan"
Cohesion: 0.22
Nodes (7): to_ml(), coreml_group(), optimization_plan(), quantize(), test_coreml_group(), test_optimization_plan_gives_mixed_specs_per_group(), test_optimization_plan_is_empty_when_nothing_is_quantized()

### Community 53 - "steps"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "gptq.py"
Cohesion: 0.11
Nodes (16): _Batch, _Block, _buffers(), compress(), _Forward, _gptq_cfg(), main(), _pass() (+8 more)

### Community 55 - "test_audit.py"
Cohesion: 0.15
Nodes (18): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), fake_ct(), get() (+10 more)

### Community 58 - "t5.py"
Cohesion: 0.24
Nodes (6): collect_stats(), _online_hook(), _robust_tau(), shrink(), test_collect_stats_and_shrink(), test_online_hook_rescales_on_growing_clip()

### Community 59 - "torch"
Cohesion: 0.06
Nodes (23): distill_loss(), DistillTrainer, choose(), influence(), batches(), test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher(), test_trainer_step_maps_ids_for_a_vocab_pruned_student() (+15 more)

### Community 60 - "test_nanoquant.py"
Cohesion: 0.20
Nodes (5): samples(), test_admm_init_beats_random_binary(), test_admm_solve_falls_back_when_cholesky_fails(), test_run_main(), weighted_err()

### Community 61 - "surgery.py"
Cohesion: 0.26
Nodes (10): env(), go(), read(), test_a0(), test_a_config(), test_b_needs_marker(), test_cuda_move(), test_none() (+2 more)

### Community 62 - "DecoderWrapper"
Cohesion: 0.25
Nodes (5): DecoderWrapper, test_convert_target_follows_the_config(), test_decoder_wrapper_selects_position_and_rescales_when_tied(), test_main_rejects_non_a_configs(), test_optimization_plan_groups_weights_by_kind()

### Community 63 - "factorize_and_replace"
Cohesion: 0.18
Nodes (7): factorize_and_replace(), _tune(), tune_fact(), tune_nonfact(), weighted_mse(), _quantize_block(), test_block_tuning_lowers_loss()

### Community 65 - "NanoQuantLinear"
Cohesion: 0.26
Nodes (3): binary_ste(), NanoQuantLinear, test_linear_ste_finalize_and_dense()

### Community 66 - "ContentView"
Cohesion: 0.25
Nodes (4): HelloWorldApp, .body, LaTeXSwiftUI, SwiftUI

### Community 67 - "Working agreements"
Cohesion: 0.20
Nodes (9): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, What to run (+1 more)

### Community 68 - "main"
Cohesion: 0.19
Nodes (6): normalize_spoken(), token_ids(), main(), screen(), test_normalize_spoken_keeps_case_and_drops_trailing_punctuation(), test_token_ids_empty_without_calling_the_tokenizer()

### Community 71 - "properties"
Cohesion: 0.25
Nodes (8): info, path, properties, CFBundleDisplayName, NSMicrophoneUsageDescription, UIApplicationSceneManifest, UILaunchScreen, UIApplicationSupportsMultipleScenes

### Community 73 - "HelloWorldTests"
Cohesion: 0.29
Nodes (7): target, dependencies, deploymentTarget, platform, sources, type, HelloWorldTests

### Community 74 - "kd_tune_scales"
Cohesion: 0.33
Nodes (4): Upstream module -> role -> here, kd_tune_scales(), rank_for(), test_rank_for()

### Community 75 - "T5Translator"
Cohesion: 0.16
Nodes (8): Project in one paragraph, ContentView, T5Translator, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput

### Community 76 - "fixture"
Cohesion: 0.29
Nodes (5): gptq_ckpt(), main_with_quant(), run(), pruned(), recorded()

### Community 78 - "base"
Cohesion: 0.40
Nodes (4): name, options, bundleIdPrefix, targets

### Community 80 - "preBuildScripts"
Cohesion: 0.40
Nodes (5): sources, excludes, optional, path, type

### Community 86 - "nanoquant/bits.py"
Cohesion: 0.47
Nodes (3): matrix_bits(), summary(), test_bits_known_shapes()

### Community 87 - "base"
Cohesion: 0.50
Nodes (4): PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 92 - "preBuildScripts"
Cohesion: 0.67
Nodes (3): preBuildScripts, name, script

### Community 512 - ".accepts"
Cohesion: 0.22
Nodes (3): MathDetector, Words, MathDetectorTests

## Knowledge Gaps
- **11 isolated node(s):** `HelloWorld`, `LaTeXSwiftUI`, `CoreML`, `Tokenizers`, `missingResource` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 405 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **55 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What connects `HelloWorld`, `LaTeXSwiftUI`, `CoreML` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12648221343873517 - nodes in this community are weakly interconnected._
- **Should `pytest` be split into smaller, more focused modules?**
  _Cohesion score 0.09206349206349207 - nodes in this community are weakly interconnected._
- **Should `T5Translator` be split into smaller, more focused modules?**
  _Cohesion score 0.11695906432748537 - nodes in this community are weakly interconnected._
- **Should `nas.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._
- **Should `test_prepare_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11 - nodes in this community are weakly interconnected._
- **Should `apply` be split into smaller, more focused modules?**
  _Cohesion score 0.054385964912280704 - nodes in this community are weakly interconnected._