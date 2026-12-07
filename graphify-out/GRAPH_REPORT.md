# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 128 files · ~41,000 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 13 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1125 nodes · 2106 edges · 101 communities (52 shown, 49 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 58 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `0a1268fa`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- metrics.py
- Metatron
- pruning/tests/conftest.py
- model/tests/conftest.py
- T5Translator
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
- .swiftlint.yml
- compare.py
- configs.py
- test_fakequant.py
- json
- json
- layers.py
- Handover: pruning results
- .split
- convert_t5.py
- Action
- Package.swift
- steps
- gptq.py
- test_audit.py
- t5.py
- DistillTrainer
- test_nanoquant.py
- test_bits.py
- test_gptq.py
- factorize_and_replace
- Int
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
- test_evaluate.py
- Session
- base
- FakeModel
- preBuildScripts
- NanoQuant -> T5 port note
- FakeDataset
- Enc
- _MLModel
- FakeTrainer
- nanoquant/bits.py
- base
- make_score
- capture
- _Module
- _NoGrad
- big
- .accepts

## God Nodes (most connected - your core abstractions)
1. `Transcriber` - 16 edges
2. `NoteBuilder` - 16 edges
3. `group_of()` - 16 edges
4. `main()` - 16 edges
5. `T5Translator` - 15 edges
6. `prune()` - 15 edges
7. `ContentView` - 14 edges
8. `NanoQuantLinear` - 14 edges
9. `apply()` - 14 edges
10. `main()` - 14 edges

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

## Communities (101 total, 49 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.06
Nodes (41): check_tokenizer(), decode(), encode(), normalize(), normalize_spoken(), roundtrip_ok(), roundtrip_ok_many(), token_ids() (+33 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.05
Nodes (42): convert(), to_ml(), coreml_group(), DecoderWrapper, EncoderWrapper, load(), main(), optimization_plan() (+34 more)

### Community 2 - "metrics.py"
Cohesion: 0.16
Nodes (11): Get the results (tracked in git), batches(), eval_loss(), latency_ms(), measure(), test_eval_loss_changes_when_model_is_pruned(), test_eval_loss_is_token_weighted_and_batch_size_independent(), test_latency_is_positive_and_leaves_model_alone() (+3 more)

### Community 3 - "Metatron"
Cohesion: 0.17
Nodes (12): package, product, dependencies, deploymentTarget, platform, preBuildScripts, scheme, type (+4 more)

### Community 4 - "pruning/tests/conftest.py"
Cohesion: 0.12
Nodes (10): make_model(), model(), no_gpu(), rows(), tok(), make_model(), model(), no_gpu() (+2 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.18
Nodes (4): _Arr, coreml(), _optimize(), tok()

### Community 6 - "T5Translator"
Cohesion: 0.11
Nodes (6): args(), env(), go(), test_channel_only_prunes_just_one_part(), test_reeval_reproduces_a_saved_model_and_uses_extra_eval_rows(), test_run_id_covers_every_method_variant()

### Community 7 - "packages"
Cohesion: 0.17
Nodes (12): from, url, path, packages, LaTeXSwiftUI, NotesKit, swift-transformers, WhisperKit (+4 more)

### Community 8 - "nas.py"
Cohesion: 0.08
Nodes (23): runs-on, steps, env, GH_TOKEN, T5_QUANT, T5_RELEASE, jobs, build (+15 more)

### Community 9 - "ContentView"
Cohesion: 0.15
Nodes (8): Combine, ContentView, .body, .controls, .document, .live, Transcriber, WhisperKit

### Community 10 - "test_prepare_data.py"
Cohesion: 0.11
Nodes (23): jobs, pruning, python, quant, swift, name, on, pull_request (+15 more)

### Community 12 - "train_t5.py"
Cohesion: 0.11
Nodes (9): data_dir(), model(), run(), _run(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), evaluate(), fit() (+1 more)

### Community 24 - "apply"
Cohesion: 0.05
Nodes (50): apply(), ffn_importance(), head_importance(), top(), uniform(), distill_loss(), param_counts(), attentions() (+42 more)

### Community 25 - "NoteBuilder"
Cohesion: 0.16
Nodes (5): Foundation, Filler, NoteBuilder, .markdown, .paragraphs

### Community 26 - "test_coreml_eval.py"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - ".swiftlint.yml"
Cohesion: 0.20
Nodes (15): cost(), fit_budget(), grid(), _knobs(), _move(), mutate(), random_candidate(), search() (+7 more)

### Community 28 - "compare.py"
Cohesion: 0.11
Nodes (24): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+16 more)

### Community 29 - "configs.py"
Cohesion: 0.23
Nodes (11): group_of(), needs_ios18(), spec_for(), test_summary_counts_tied_weight_once(), test_b3_placeholder_raises(), test_configs_resolve(), test_group_of_non_gated_and_decoder_embed(), test_group_of_tiny_t5() (+3 more)

### Community 30 - "test_fakequant.py"
Cohesion: 0.14
Nodes (18): apply(), _linear(), _palettize(), quantize_tensor(), test_a0_noop(), test_error_bound_and_idempotent(), test_group_selection(), test_int4_per_channel_exact() (+10 more)

### Community 31 - "json"
Cohesion: 0.23
Nodes (9): write(), load_eval(), main(), read_rows(), reeval(), run_id(), test_read_rows_and_load_eval(), main() (+1 more)

### Community 32 - "json"
Cohesion: 0.30
Nodes (10): _key(), load(), sample(), save(), mk(), test_overlap_raises(), test_proxy_overlap_with_eval_is_ignored(), test_sample_all_rows_covers_pool_but_never_proxy() (+2 more)

### Community 37 - "layers.py"
Cohesion: 0.24
Nodes (5): choose(), influence(), prune(), test_choose_keeps_block_zero_and_the_highest_influence_others(), test_influence_gives_one_nonnegative_score_per_decoder_block()

### Community 38 - "Handover: pruning results"
Cohesion: 0.40
Nodes (4): Get the images (not in git), Handover: pruning results, Reproduce a row, What the results say

### Community 39 - ".split"
Cohesion: 0.24
Nodes (3): Clause, Clauses, ClausesTests

### Community 43 - "convert_t5.py"
Cohesion: 0.19
Nodes (5): greedy_agrees(), validate(), main(), record(), test_record_real_measure()

### Community 50 - "Action"
Cohesion: 0.15
Nodes (8): Action, finish, newDocument, pause, resume, start, .title, SessionTests

### Community 53 - "steps"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "gptq.py"
Cohesion: 0.13
Nodes (10): _Batch, _Block, _buffers(), compress(), _Forward, _gptq_cfg(), main(), _pass() (+2 more)

### Community 55 - "test_audit.py"
Cohesion: 0.14
Nodes (18): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), fake_ct(), get() (+10 more)

### Community 58 - "t5.py"
Cohesion: 0.18
Nodes (11): collect_stats(), _online_hook(), _robust_tau(), shrink(), _progress(), quantize(), _quantize_block(), target_linears() (+3 more)

### Community 60 - "test_nanoquant.py"
Cohesion: 0.15
Nodes (7): samples(), test_admm_init_beats_random_binary(), test_admm_solve_falls_back_when_cholesky_fails(), test_factor_shapes_match_rank(), test_quantize_on_cuda(), test_target_linears_only_attn_and_ffn(), weighted_err()

### Community 61 - "test_bits.py"
Cohesion: 0.24
Nodes (8): summary(), tensor_bits(), expected(), test_palettize(), test_per_block_ceil(), test_per_channel(), test_summary(), test_unquantized_and_threshold_edge()

### Community 62 - "test_gptq.py"
Cohesion: 0.19
Nodes (8): restore(), big(), bufs(), fake_fakequant(), test_compress_quantizes_body_with_buffers_and_plain_model(), test_compress_rejects_non_gptq_and_unsupported_and_skipped(), test_main_wires_load_calib_compress_save(), test_save_load_restore_round_trip_keeps_scales()

### Community 63 - "factorize_and_replace"
Cohesion: 0.24
Nodes (5): _tune(), tune_fact(), tune_nonfact(), weighted_mse(), test_block_tuning_lowers_loss()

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
Cohesion: 0.22
Nodes (5): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx(), factorize_and_replace()

### Community 71 - "properties"
Cohesion: 0.25
Nodes (8): path, properties, info, CFBundleDisplayName, NSMicrophoneUsageDescription, UIApplicationSceneManifest, UILaunchScreen, UIApplicationSupportsMultipleScenes

### Community 72 - "NotesKit"
Cohesion: 0.31
Nodes (3): Metatron, NotesKit, XCTest

### Community 73 - "MetatronTests"
Cohesion: 0.29
Nodes (7): target, dependencies, deploymentTarget, platform, sources, type, MetatronTests

### Community 74 - "kd_tune_scales"
Cohesion: 0.33
Nodes (4): Upstream module -> role -> here, kd_tune_scales(), rank_for(), test_rank_for()

### Community 75 - "T5Translator"
Cohesion: 0.15
Nodes (8): CoreML, T5Translator, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput, Tokenizers

### Community 76 - "test_evaluate.py"
Cohesion: 0.29
Nodes (9): env(), go(), read(), test_a0(), test_a_config(), test_b_needs_marker(), test_cuda_move(), test_none() (+1 more)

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

### Community 86 - "nanoquant/bits.py"
Cohesion: 0.47
Nodes (3): matrix_bits(), summary(), test_bits_known_shapes()

### Community 87 - "base"
Cohesion: 0.40
Nodes (5): ASSETCATALOG_COMPILER_APPICON_NAME, PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 88 - "make_score"
Cohesion: 0.50
Nodes (3): make_score(), score(), score()

### Community 512 - ".accepts"
Cohesion: 0.08
Nodes (8): Converter, MathDetector, Words, MathGuard, ConverterTests, Failed, MathDetectorTests, MathGuardTests

## Knowledge Gaps
- **22 isolated node(s):** `LaTeXSwiftUI`, `Combine`, `.markdown`, `.paragraphs`, `finish` (+17 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 421 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **49 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FakeModel` connect `FakeModel` to `model/tests/conftest.py`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **What connects `LaTeXSwiftUI`, `Combine`, `.markdown` to the rest of the system?**
  _22 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05662862159789289 - nodes in this community are weakly interconnected._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.053410893707033315 - nodes in this community are weakly interconnected._
- **Should `pruning/tests/conftest.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12121212121212122 - nodes in this community are weakly interconnected._
- **Should `T5Translator` be split into smaller, more focused modules?**
  _Cohesion score 0.10952380952380952 - nodes in this community are weakly interconnected._
- **Should `nas.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._