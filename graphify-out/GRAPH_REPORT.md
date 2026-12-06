# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 122 files · ~39,929 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 13 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1088 nodes · 2084 edges · 99 communities (55 shown, 44 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 56 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e4233f3c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- convert_t5.py
- HelloWorld
- test_train_t5.py
- model/tests/conftest.py
- T5Error
- FakeModel
- steps
- Transcriber
- steps
- convert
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
- pruning/tests/conftest.py
- .split
- DecoderWrapper
- parametrize
- NoteBuilder
- run.py
- _MLModel
- Package.swift
- swift-coverage.sh
- convert_t5.py
- test_audit.py
- stats.py
- factorize_admm_nanoquant
- test_nanoquant.py
- torch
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
- Handover: pruning results
- project.yml
- sources
- base
- .accepts
- vocab.py
- Foundation
- ConverterTests
- .add
- NanoQuant -> T5 port note
- nanoquant/bits.py
- dependencies
- factorize_and_replace
- big
- swift-coverage.sh
- .hasMath

## God Nodes (most connected - your core abstractions)
1. `main()` - 16 edges
2. `group_of()` - 16 edges
3. `T5Translator` - 15 edges
4. `NoteBuilder` - 15 edges
5. `prune()` - 15 edges
6. `main()` - 15 edges
7. `apply()` - 14 edges
8. `factorize_admm_nanoquant()` - 14 edges
9. `NanoQuantLinear` - 14 edges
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

## Communities (99 total, 44 thin omitted)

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
Nodes (9): deploymentTarget, platform, preBuildScripts, scheme, type, name, script, testTargets (+1 more)

### Community 4 - "test_train_t5.py"
Cohesion: 0.15
Nodes (12): data_dir(), model(), run(), _run(), test_eval_only_does_not_train(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), test_train_uses_all_rows_without_cuda() (+4 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.05
Nodes (11): _Arr, coreml(), Enc, _fake_convert(), FakeDataset, FakeModel, _MLModel, _Module (+3 more)

### Community 6 - "T5Error"
Cohesion: 0.33
Nodes (4): T5Error, .errorDescription, missingResource, unexpectedOutput

### Community 7 - "FakeModel"
Cohesion: 0.20
Nodes (10): from, url, packages, LaTeXSwiftUI, swift-transformers, WhisperKit, from, url (+2 more)

### Community 8 - "steps"
Cohesion: 0.09
Nodes (22): runs-on, steps, env, GH_TOKEN, T5_RELEASE, jobs, build, name (+14 more)

### Community 9 - "Transcriber"
Cohesion: 0.16
Nodes (8): Project in one paragraph, AVFoundation, ContentView, .body, Transcriber, path, NotesKit, WhisperKit

### Community 10 - "steps"
Cohesion: 0.12
Nodes (22): jobs, pruning, python, quant, swift, name, on, pull_request (+14 more)

### Community 12 - "convert"
Cohesion: 0.18
Nodes (13): args(), env(), go(), test_baseline_measures_without_recovery_or_saving(), test_channel_only_prunes_just_one_part(), test_channel_prunes_recovers_measures_and_saves(), test_combined_uses_the_better_channel_or_nas_result(), test_layers_drops_decoder_blocks_by_influence() (+5 more)

### Community 24 - "torch"
Cohesion: 0.12
Nodes (19): apply(), ffn_importance(), head_importance(), top(), uniform(), attentions(), blocks(), ffn_of() (+11 more)

### Community 25 - "run.py"
Cohesion: 0.14
Nodes (14): Get the results (tracked in git), batches(), eval_loss(), latency_ms(), measure(), param_counts(), write(), test_eval_loss_changes_when_model_is_pruned() (+6 more)

### Community 26 - "Remapped"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - "nas.py"
Cohesion: 0.17
Nodes (17): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+9 more)

### Community 28 - "Enc"
Cohesion: 0.09
Nodes (33): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+25 more)

### Community 29 - "convert_t5.py"
Cohesion: 0.16
Nodes (10): decode(), encode(), normalize(), roundtrip_ok_many(), token_ids(), test_encode_and_decode_round_trip(), test_encode_rejects_unrepresentable(), test_normalize_strips_dollars_and_collapses_whitespace() (+2 more)

### Community 30 - "test_fakequant.py"
Cohesion: 0.14
Nodes (18): apply(), _linear(), _palettize(), quantize_tensor(), test_a0_noop(), test_error_bound_and_idempotent(), test_group_selection(), test_int4_per_channel_exact() (+10 more)

### Community 31 - "pruning/tests/conftest.py"
Cohesion: 0.29
Nodes (6): logits(), make_model(), model(), no_gpu(), rows(), tok()

### Community 32 - ".split"
Cohesion: 0.24
Nodes (3): Clause, Clauses, ClausesTests

### Community 37 - "DecoderWrapper"
Cohesion: 0.15
Nodes (11): choose(), influence(), load_eval(), main(), prune(), read_rows(), reeval(), run_id() (+3 more)

### Community 38 - "parametrize"
Cohesion: 0.21
Nodes (7): logits(), make_model(), model(), no_gpu(), rows(), tok(), env()

### Community 39 - "NoteBuilder"
Cohesion: 0.20
Nodes (5): Filler, NoteBuilder, .markdown, .paragraphs, Segment

### Community 43 - "run.py"
Cohesion: 0.27
Nodes (3): test_remapped_maps_in_and_out(), test_remapped_requires_specials_first(), Remapped

### Community 50 - "_MLModel"
Cohesion: 0.17
Nodes (7): distill_loss(), DistillTrainer, test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher(), test_trainer_step_maps_ids_for_a_vocab_pruned_student(), test_trainer_step_with_full_vocab_teacher(), train_rows()

### Community 53 - "swift-coverage.sh"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "convert_t5.py"
Cohesion: 0.06
Nodes (33): FakeTrainer, main(), record(), _Batch, _Block, _buffers(), compress(), _Forward (+25 more)

### Community 55 - "test_audit.py"
Cohesion: 0.16
Nodes (18): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), fake_ct(), get() (+10 more)

### Community 58 - "stats.py"
Cohesion: 0.24
Nodes (6): collect_stats(), _online_hook(), _robust_tau(), shrink(), test_collect_stats_and_shrink(), test_online_hook_rescales_on_growing_clip()

### Community 59 - "factorize_admm_nanoquant"
Cohesion: 0.33
Nodes (4): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx()

### Community 60 - "test_nanoquant.py"
Cohesion: 0.14
Nodes (10): target_linears(), samples(), test_admm_init_beats_random_binary(), test_admm_solve_falls_back_when_cholesky_fails(), test_factor_shapes_match_rank(), test_quantize_end_to_end(), test_quantize_on_cuda(), test_run_main() (+2 more)

### Community 61 - "torch"
Cohesion: 0.18
Nodes (17): drop_layers(), _linear(), load(), prune_heads(), prune_vocab(), save(), spec_of(), keep_all() (+9 more)

### Community 62 - "configs.py"
Cohesion: 0.23
Nodes (11): group_of(), needs_ios18(), spec_for(), test_summary_counts_tied_weight_once(), test_b3_placeholder_raises(), test_configs_resolve(), test_group_of_non_gated_and_decoder_embed(), test_group_of_tiny_t5() (+3 more)

### Community 63 - "tune_nonfact"
Cohesion: 0.16
Nodes (8): _tune(), tune_fact(), tune_nonfact(), weighted_mse(), capture(), _quantize_block(), test_block_tuning_lowers_loss(), test_decoder_stream_gets_encoder_output()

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

### Community 75 - "Handover: pruning results"
Cohesion: 0.40
Nodes (4): Get the images (not in git), Handover: pruning results, Reproduce a row, What the results say

### Community 76 - "project.yml"
Cohesion: 0.40
Nodes (4): name, options, bundleIdPrefix, targets

### Community 77 - "sources"
Cohesion: 0.40
Nodes (5): sources, excludes, optional, path, type

### Community 78 - "base"
Cohesion: 0.50
Nodes (4): PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 80 - "vocab.py"
Cohesion: 0.24
Nodes (4): test_apply_prunes_model_and_returns_matching_tokenizer(), test_kept_ids_are_sorted_specials_plus_used_tokens(), apply(), kept_ids()

### Community 81 - "Foundation"
Cohesion: 0.20
Nodes (4): CoreML, Foundation, Converter, Tokenizers

### Community 85 - "NanoQuant -> T5 port note"
Cohesion: 0.29
Nodes (6): Bits, Dependencies, Human smoke test (not run by the agent), NanoQuant -> T5 port note, R1 shape checks (3 heads, inner dim 192; d_model 512; FFN 256..1024), T5 adapter (`t5.py`)

### Community 86 - "nanoquant/bits.py"
Cohesion: 0.47
Nodes (3): matrix_bits(), summary(), test_bits_known_shapes()

### Community 87 - "dependencies"
Cohesion: 0.67
Nodes (3): package, product, dependencies

### Community 512 - ".hasMath"
Cohesion: 0.24
Nodes (3): MathDetector, Words, MathDetectorTests

## Knowledge Gaps
- **11 isolated node(s):** `LaTeXSwiftUI`, `CoreML`, `Tokenizers`, `missingResource`, `unexpectedOutput` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 386 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **44 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `packages` connect `FakeModel` to `Transcriber`, `project.yml`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **What connects `LaTeXSwiftUI`, `CoreML`, `Tokenizers` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12648221343873517 - nodes in this community are weakly interconnected._
- **Why does `NotesKit` connect `Transcriber` to `FakeModel`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.051923076923076926 - nodes in this community are weakly interconnected._
- **Why does `NoteBuilder` connect `NoteBuilder` to `Foundation`, `Transcriber`, `.add`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **Should `model/tests/conftest.py` be split into smaller, more focused modules?**
  _Cohesion score 0.048726467331118496 - nodes in this community are weakly interconnected._