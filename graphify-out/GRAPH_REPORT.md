# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 122 files · ~40,033 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 13 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1091 nodes · 2089 edges · 100 communities (53 shown, 47 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 56 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f3c5e2f9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- convert_t5.py
- HelloWorld
- pruning/run.py
- model/tests/conftest.py
- test_run.py
- FakeModel
- steps
- Transcriber
- steps
- convert_t5.py
- .swiftlint.yml
- CLAUDE.md
- build-and-download.sh
- download-latest.sh
- torch
- run.py
- Remapped
- nas.py
- Enc
- convert_t5.py
- test_fakequant.py
- pruning/run.py
- .split
- parametrize
- NoteBuilder
- quantize
- Package.swift
- swift-coverage.sh
- gptq.py
- test_audit.py
- stats.py
- factorize_admm_nanoquant
- test_nanoquant.py
- test_evaluate.py
- configs.py
- tune_nonfact
- T5Translator
- NanoQuantLinear
- ContentView.swift
- Working agreements
- main
- test_bits.py
- FakeTokenizer
- properties
- NotesKit
- HelloWorldTests
- kd_tune_scales
- T5Error
- json
- Handover: pruning results
- project.yml
- .accepts
- sources
- Foundation
- ConverterTests
- .add
- fake_fakequant
- NanoQuant -> T5 port note
- nanoquant/bits.py
- base
- T5Translator.swift
- big
- swift-coverage.sh
- preBuildScripts
- .hasMath

## God Nodes (most connected - your core abstractions)
1. `group_of()` - 16 edges
2. `main()` - 16 edges
3. `NoteBuilder` - 15 edges
4. `T5Translator` - 15 edges
5. `prune()` - 15 edges
6. `main()` - 15 edges
7. `NanoQuantLinear` - 14 edges
8. `apply()` - 14 edges
9. `factorize_admm_nanoquant()` - 14 edges
10. `quantize()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → HelloWorld/T5Translator.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → HelloWorld/ContentView.swift
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → HelloWorld/Transcriber.swift
- `T5 adapter (`t5.py`)` --references--> `group_of()`  [INFERRED]
  quant/nanoquant/PORT.md → quant/configs.py

## Import Cycles
- None detected.

## Communities (100 total, 47 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.13
Nodes (14): check_tokenizer(), roundtrip_ok(), AllProducible, DropsSpaces, NoQuestionMark, NoX, test_check_tokenizer_accepts_t5_like_vocab(), test_check_tokenizer_notes_when_vocab_can_produce_unproducible() (+6 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.05
Nodes (48): convert(), to_ml(), coreml_group(), DecoderWrapper, EncoderWrapper, greedy_agrees(), load(), main() (+40 more)

### Community 2 - "convert_t5.py"
Cohesion: 0.26
Nodes (13): args(), read(), row(), run(), Stream, test_any_batch_size_gives_the_same_rows_and_counts(), test_cap_stops_reading_a_stream_of_unusable_rows(), test_duplicates_are_caught_across_batches() (+5 more)

### Community 3 - "HelloWorld"
Cohesion: 0.22
Nodes (9): package, product, dependencies, deploymentTarget, platform, scheme, type, testTargets (+1 more)

### Community 4 - "pruning/run.py"
Cohesion: 0.06
Nodes (32): data_dir(), model(), run(), _run(), test_eval_only_does_not_train(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), test_train_uses_all_rows_without_cuda() (+24 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.05
Nodes (10): _Arr, coreml(), _fake_convert(), FakeDataset, FakeModel, FakeTrainer, _MLModel, _Module (+2 more)

### Community 6 - "test_run.py"
Cohesion: 0.18
Nodes (13): args(), env(), go(), test_baseline_measures_without_recovery_or_saving(), test_channel_only_prunes_just_one_part(), test_channel_prunes_recovers_measures_and_saves(), test_combined_uses_the_better_channel_or_nas_result(), test_layers_drops_decoder_blocks_by_influence() (+5 more)

### Community 7 - "FakeModel"
Cohesion: 0.17
Nodes (12): from, url, path, packages, LaTeXSwiftUI, NotesKit, swift-transformers, WhisperKit (+4 more)

### Community 8 - "steps"
Cohesion: 0.09
Nodes (22): runs-on, steps, env, GH_TOKEN, T5_RELEASE, jobs, build, name (+14 more)

### Community 9 - "Transcriber"
Cohesion: 0.18
Nodes (6): Project in one paragraph, AVFoundation, ContentView, .body, Transcriber, WhisperKit

### Community 10 - "steps"
Cohesion: 0.12
Nodes (22): jobs, pruning, python, quant, swift, name, on, pull_request (+14 more)

### Community 12 - "convert_t5.py"
Cohesion: 0.24
Nodes (4): main(), record(), _progress(), test_record_real_measure()

### Community 24 - "torch"
Cohesion: 0.06
Nodes (42): apply(), ffn_importance(), head_importance(), top(), uniform(), attentions(), blocks(), drop_layers() (+34 more)

### Community 25 - "run.py"
Cohesion: 0.15
Nodes (13): Get the results (tracked in git), eval_loss(), latency_ms(), measure(), param_counts(), write(), test_eval_loss_changes_when_model_is_pruned(), test_eval_loss_is_token_weighted_and_batch_size_independent() (+5 more)

### Community 26 - "Remapped"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - "nas.py"
Cohesion: 0.10
Nodes (24): choose(), influence(), batches(), cost(), fit_budget(), grid(), _knobs(), make_score() (+16 more)

### Community 28 - "Enc"
Cohesion: 0.11
Nodes (24): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+16 more)

### Community 29 - "convert_t5.py"
Cohesion: 0.15
Nodes (11): reference(), decode(), encode(), normalize(), roundtrip_ok_many(), token_ids(), test_encode_and_decode_round_trip(), test_encode_rejects_unrepresentable() (+3 more)

### Community 30 - "test_fakequant.py"
Cohesion: 0.14
Nodes (18): apply(), _linear(), _palettize(), quantize_tensor(), test_a0_noop(), test_error_bound_and_idempotent(), test_group_selection(), test_int4_per_channel_exact() (+10 more)

### Community 31 - "pruning/run.py"
Cohesion: 0.30
Nodes (7): load_eval(), main(), read_rows(), reeval(), run_id(), test_read_rows_and_load_eval(), main()

### Community 32 - ".split"
Cohesion: 0.21
Nodes (3): Clause, Clauses, ClausesTests

### Community 38 - "parametrize"
Cohesion: 0.21
Nodes (7): logits(), make_model(), model(), no_gpu(), rows(), tok(), env()

### Community 39 - "NoteBuilder"
Cohesion: 0.23
Nodes (5): Filler, NoteBuilder, .markdown, .paragraphs, Segment

### Community 43 - "quantize"
Cohesion: 0.25
Nodes (4): capture(), quantize(), test_decoder_stream_gets_encoder_output(), test_quantize_on_cuda()

### Community 53 - "swift-coverage.sh"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "gptq.py"
Cohesion: 0.10
Nodes (16): _Batch, _Block, _buffers(), compress(), _Forward, _gptq_cfg(), main(), _pass() (+8 more)

### Community 55 - "test_audit.py"
Cohesion: 0.15
Nodes (18): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), fake_ct(), get() (+10 more)

### Community 58 - "stats.py"
Cohesion: 0.24
Nodes (6): collect_stats(), _online_hook(), _robust_tau(), shrink(), test_collect_stats_and_shrink(), test_online_hook_rescales_on_growing_clip()

### Community 59 - "factorize_admm_nanoquant"
Cohesion: 0.33
Nodes (4): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx()

### Community 60 - "test_nanoquant.py"
Cohesion: 0.15
Nodes (9): target_linears(), samples(), test_admm_init_beats_random_binary(), test_admm_solve_falls_back_when_cholesky_fails(), test_factor_shapes_match_rank(), test_quantize_end_to_end(), test_run_main(), test_target_linears_only_attn_and_ffn() (+1 more)

### Community 61 - "test_evaluate.py"
Cohesion: 0.44
Nodes (8): go(), read(), test_a0(), test_a_config(), test_b_needs_marker(), test_cuda_move(), test_none(), test_row_guard()

### Community 62 - "configs.py"
Cohesion: 0.23
Nodes (11): group_of(), needs_ios18(), spec_for(), test_summary_counts_tied_weight_once(), test_b3_placeholder_raises(), test_configs_resolve(), test_group_of_non_gated_and_decoder_embed(), test_group_of_tiny_t5() (+3 more)

### Community 63 - "tune_nonfact"
Cohesion: 0.18
Nodes (7): factorize_and_replace(), _tune(), tune_fact(), tune_nonfact(), weighted_mse(), _quantize_block(), test_block_tuning_lowers_loss()

### Community 64 - "T5Translator"
Cohesion: 0.22
Nodes (3): Meta, T5Translator, VocabMappingTests

### Community 65 - "NanoQuantLinear"
Cohesion: 0.26
Nodes (3): binary_ste(), NanoQuantLinear, test_linear_ste_finalize_and_dense()

### Community 66 - "ContentView.swift"
Cohesion: 0.25
Nodes (4): HelloWorldApp, .body, LaTeXSwiftUI, SwiftUI

### Community 67 - "Working agreements"
Cohesion: 0.20
Nodes (9): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, What to run (+1 more)

### Community 68 - "main"
Cohesion: 0.27
Nodes (4): normalize_spoken(), main(), screen(), test_normalize_spoken_keeps_case_and_drops_trailing_punctuation()

### Community 69 - "test_bits.py"
Cohesion: 0.24
Nodes (8): summary(), tensor_bits(), expected(), test_palettize(), test_per_block_ceil(), test_per_channel(), test_summary(), test_unquantized_and_threshold_edge()

### Community 71 - "properties"
Cohesion: 0.25
Nodes (8): info, path, properties, CFBundleDisplayName, NSMicrophoneUsageDescription, UIApplicationSceneManifest, UILaunchScreen, UIApplicationSupportsMultipleScenes

### Community 72 - "NotesKit"
Cohesion: 0.33
Nodes (3): HelloWorld, NotesKit, XCTest

### Community 73 - "HelloWorldTests"
Cohesion: 0.29
Nodes (7): target, dependencies, deploymentTarget, platform, sources, type, HelloWorldTests

### Community 74 - "kd_tune_scales"
Cohesion: 0.33
Nodes (4): Upstream module -> role -> here, kd_tune_scales(), rank_for(), test_rank_for()

### Community 75 - "T5Error"
Cohesion: 0.33
Nodes (4): T5Error, .errorDescription, missingResource, unexpectedOutput

### Community 76 - "json"
Cohesion: 0.47
Nodes (3): _key(), load(), save()

### Community 77 - "Handover: pruning results"
Cohesion: 0.40
Nodes (4): Get the images (not in git), Handover: pruning results, Reproduce a row, What the results say

### Community 78 - "project.yml"
Cohesion: 0.40
Nodes (4): name, options, bundleIdPrefix, targets

### Community 80 - "sources"
Cohesion: 0.40
Nodes (5): sources, excludes, optional, path, type

### Community 85 - "NanoQuant -> T5 port note"
Cohesion: 0.29
Nodes (6): Bits, Dependencies, Human smoke test (not run by the agent), NanoQuant -> T5 port note, R1 shape checks (3 heads, inner dim 192; d_model 512; FFN 256..1024), T5 adapter (`t5.py`)

### Community 86 - "nanoquant/bits.py"
Cohesion: 0.47
Nodes (3): matrix_bits(), summary(), test_bits_known_shapes()

### Community 87 - "base"
Cohesion: 0.50
Nodes (4): PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 92 - "preBuildScripts"
Cohesion: 0.67
Nodes (3): preBuildScripts, name, script

### Community 512 - ".hasMath"
Cohesion: 0.24
Nodes (3): MathDetector, Words, MathDetectorTests

## Knowledge Gaps
- **11 isolated node(s):** `.markdown`, `.paragraphs`, `PackageDescription`, `CoreML`, `.errorDescription` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 388 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **47 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FakeTokenizer` connect `FakeTokenizer` to `test_latex_chars.py`, `test_convert_t5.py`, `model/tests/conftest.py`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **What connects `.markdown`, `.paragraphs`, `PackageDescription` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12648221343873517 - nodes in this community are weakly interconnected._
- **Why does `prune()` connect `nas.py` to `torch`, `json`, `pruning/run.py`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.052403846153846155 - nodes in this community are weakly interconnected._
- **Should `pruning/run.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06077694235588972 - nodes in this community are weakly interconnected._
- **Should `model/tests/conftest.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05128205128205128 - nodes in this community are weakly interconnected._