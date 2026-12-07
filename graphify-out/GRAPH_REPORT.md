# Graph Report - ECE690DGroup19  (2026-12-07)

## Corpus Check
- 135 files · ~43,959 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 14 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1184 nodes · 2260 edges · 102 communities (55 shown, 47 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 78 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `390af7cd`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- latex_chars.py
- test_convert_t5.py
- Metrics
- Metatron
- quant/tests/conftest.py
- model/tests/conftest.py
- prune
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
- apply
- test_run.py
- json
- test_prepare_data.py
- test_latex_chars.py
- .hasMath
- .accepts
- Package.swift
- swift-coverage.sh
- convert_t5.py
- test_audit.py
- stats.py
- pruning/run.py
- test_prepare_data.py
- test_evaluate.py
- .clean
- tune_nonfact
- T5Translator
- test_nanoquant.py
- ContentView.swift
- Working agreements
- main
- test_bits.py
- FakeTokenizer
- pruning/tests/conftest.py
- NotesKit
- Remapped
- kd_tune_scales
- Foundation
- main
- main
- ConverterTests
- Foundation
- XCTestCase
- Foundation
- ConverterTests
- quantize
- check_tokenizer
- Handover: pruning results
- nanoquant/bits.py
- base
- Remapped
- dependencies
- swift-coverage.sh
- big
- .clean

## God Nodes (most connected - your core abstractions)
1. `Metrics` - 23 edges
2. `Transcriber` - 17 edges
3. `NoteBuilder` - 16 edges
4. `main()` - 16 edges
5. `group_of()` - 16 edges
6. `ContentView` - 15 edges
7. `T5Translator` - 15 edges
8. `prune()` - 15 edges
9. `main()` - 15 edges
10. `apply()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → Metatron/T5Translator.swift
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → Metatron/Transcriber.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → Metatron/ContentView.swift
- `T5 adapter (`t5.py`)` --references--> `group_of()`  [INFERRED]
  quant/nanoquant/PORT.md → quant/configs.py

## Import Cycles
- None detected.

## Communities (102 total, 47 thin omitted)

### Community 0 - "latex_chars.py"
Cohesion: 0.15
Nodes (11): reference(), decode(), encode(), normalize(), roundtrip_ok_many(), token_ids(), test_encode_and_decode_round_trip(), test_encode_rejects_unrepresentable() (+3 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.06
Nodes (47): convert(), to_ml(), coreml_group(), DecoderWrapper, EncoderWrapper, load(), main(), optimization_plan() (+39 more)

### Community 2 - "Metrics"
Cohesion: 0.05
Nodes (26): Clause, Clauses, Duration, .seconds, Metrics, .meanMS, .medianMS, .p95MS (+18 more)

### Community 3 - "Metatron"
Cohesion: 0.22
Nodes (9): deploymentTarget, platform, preBuildScripts, scheme, type, name, script, testTargets (+1 more)

### Community 4 - "quant/tests/conftest.py"
Cohesion: 0.29
Nodes (6): logits(), make_model(), model(), no_gpu(), rows(), tok()

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.05
Nodes (11): _Arr, coreml(), Enc, _fake_convert(), FakeDataset, FakeModel, FakeTrainer, _MLModel (+3 more)

### Community 6 - "prune"
Cohesion: 0.12
Nodes (9): choose(), influence(), prune(), test_choose_keeps_block_zero_and_the_highest_influence_others(), test_influence_gives_one_nonnegative_score_per_decoder_block(), test_apply_prunes_model_and_returns_matching_tokenizer(), test_kept_ids_are_sorted_specials_plus_used_tokens(), apply() (+1 more)

### Community 7 - "FakeModel"
Cohesion: 0.20
Nodes (10): from, url, packages, LaTeXSwiftUI, swift-transformers, WhisperKit, from, url (+2 more)

### Community 8 - "steps"
Cohesion: 0.08
Nodes (23): runs-on, steps, env, GH_TOKEN, T5_QUANT, T5_RELEASE, jobs, build (+15 more)

### Community 9 - "Transcriber"
Cohesion: 0.16
Nodes (6): Combine, .controls, Transcriber, path, NotesKit, WhisperKit

### Community 10 - "steps"
Cohesion: 0.12
Nodes (22): jobs, pruning, python, quant, swift, name, on, pull_request (+14 more)

### Community 12 - "convert_t5.py"
Cohesion: 0.15
Nodes (12): data_dir(), model(), run(), _run(), test_eval_only_does_not_train(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), test_train_uses_all_rows_without_cuda() (+4 more)

### Community 24 - "torch"
Cohesion: 0.17
Nodes (18): attentions(), drop_layers(), _linear(), load(), prune_heads(), prune_vocab(), save(), spec_of() (+10 more)

### Community 25 - "run.py"
Cohesion: 0.17
Nodes (6): .document, Filler, NoteBuilder, .markdown, .paragraphs, Segment

### Community 26 - "Remapped"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - "nas.py"
Cohesion: 0.11
Nodes (28): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+20 more)

### Community 28 - "Enc"
Cohesion: 0.11
Nodes (24): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+16 more)

### Community 29 - "convert_t5.py"
Cohesion: 0.23
Nodes (11): group_of(), needs_ios18(), spec_for(), test_summary_counts_tied_weight_once(), test_b3_placeholder_raises(), test_configs_resolve(), test_group_of_non_gated_and_decoder_embed(), test_group_of_tiny_t5() (+3 more)

### Community 30 - "test_fakequant.py"
Cohesion: 0.14
Nodes (18): apply(), _linear(), _palettize(), quantize_tensor(), test_a0_noop(), test_error_bound_and_idempotent(), test_group_selection(), test_int4_per_channel_exact() (+10 more)

### Community 31 - "apply"
Cohesion: 0.15
Nodes (15): apply(), ffn_importance(), head_importance(), top(), uniform(), blocks(), ffn_of(), prune_ffn() (+7 more)

### Community 32 - "test_run.py"
Cohesion: 0.14
Nodes (18): load_eval(), main(), read_rows(), run_id(), args(), env(), go(), test_baseline_measures_without_recovery_or_saving() (+10 more)

### Community 37 - "json"
Cohesion: 0.11
Nodes (17): Get the results (tracked in git), batches(), eval_loss(), latency_ms(), measure(), param_counts(), write(), reeval() (+9 more)

### Community 38 - "test_prepare_data.py"
Cohesion: 0.26
Nodes (13): args(), read(), row(), run(), Stream, test_any_batch_size_gives_the_same_rows_and_counts(), test_cap_stops_reading_a_stream_of_unusable_rows(), test_duplicates_are_caught_across_batches() (+5 more)

### Community 39 - "test_latex_chars.py"
Cohesion: 0.18
Nodes (10): roundtrip_ok(), AllProducible, DropsSpaces, NoX, test_check_tokenizer_notes_when_vocab_can_produce_unproducible(), test_roundtrip_ok_false_on_unknown_token(), test_roundtrip_ok_false_when_decode_differs(), test_roundtrip_ok_false_when_encode_fails() (+2 more)

### Community 43 - ".hasMath"
Cohesion: 0.24
Nodes (3): MathDetector, Words, MathDetectorTests

### Community 53 - "swift-coverage.sh"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "convert_t5.py"
Cohesion: 0.06
Nodes (33): greedy_agrees(), validate(), main(), record(), _Batch, _Block, _buffers(), compress() (+25 more)

### Community 55 - "test_audit.py"
Cohesion: 0.15
Nodes (18): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), fake_ct(), get() (+10 more)

### Community 58 - "stats.py"
Cohesion: 0.24
Nodes (6): collect_stats(), _online_hook(), _robust_tau(), shrink(), test_collect_stats_and_shrink(), test_online_hook_rescales_on_growing_clip()

### Community 59 - "pruning/run.py"
Cohesion: 0.16
Nodes (7): distill_loss(), DistillTrainer, test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher(), test_trainer_step_maps_ids_for_a_vocab_pruned_student(), test_trainer_step_with_full_vocab_teacher(), train_rows()

### Community 60 - "test_prepare_data.py"
Cohesion: 0.16
Nodes (9): target_linears(), samples(), test_admm_init_beats_random_binary(), test_admm_solve_falls_back_when_cholesky_fails(), test_factor_shapes_match_rank(), test_quantize_end_to_end(), test_run_main(), test_target_linears_only_attn_and_ffn() (+1 more)

### Community 61 - "test_evaluate.py"
Cohesion: 0.24
Nodes (8): summary(), tensor_bits(), expected(), test_palettize(), test_per_block_ceil(), test_per_channel(), test_summary(), test_unquantized_and_threshold_edge()

### Community 62 - ".clean"
Cohesion: 0.21
Nodes (7): logits(), make_model(), model(), no_gpu(), rows(), tok(), env()

### Community 63 - "tune_nonfact"
Cohesion: 0.21
Nodes (7): factorize_and_replace(), _tune(), tune_fact(), tune_nonfact(), weighted_mse(), _quantize_block(), test_block_tuning_lowers_loss()

### Community 64 - "T5Translator"
Cohesion: 0.26
Nodes (8): Project in one paragraph, ContentView, .body, .live, LiveMetrics, MetricsTab, .body, Observation

### Community 65 - "test_nanoquant.py"
Cohesion: 0.26
Nodes (3): binary_ste(), NanoQuantLinear, test_linear_ste_finalize_and_dense()

### Community 66 - "ContentView.swift"
Cohesion: 0.25
Nodes (4): LaTeXSwiftUI, MetatronApp, .body, SwiftUI

### Community 67 - "Working agreements"
Cohesion: 0.20
Nodes (9): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, What to run (+1 more)

### Community 68 - "main"
Cohesion: 0.31
Nodes (4): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx()

### Community 71 - "pruning/tests/conftest.py"
Cohesion: 0.25
Nodes (8): path, properties, info, CFBundleDisplayName, NSMicrophoneUsageDescription, UIApplicationSceneManifest, UILaunchScreen, UIApplicationSupportsMultipleScenes

### Community 73 - "Remapped"
Cohesion: 0.29
Nodes (7): target, dependencies, deploymentTarget, platform, sources, type, MetatronTests

### Community 74 - "kd_tune_scales"
Cohesion: 0.33
Nodes (4): Upstream module -> role -> here, kd_tune_scales(), rank_for(), test_rank_for()

### Community 75 - "Foundation"
Cohesion: 0.14
Nodes (8): Metatron, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput, T5Translator, VocabMappingTests

### Community 77 - "main"
Cohesion: 0.27
Nodes (4): normalize_spoken(), main(), screen(), test_normalize_spoken_keeps_case_and_drops_trailing_punctuation()

### Community 78 - "ConverterTests"
Cohesion: 0.40
Nodes (4): name, options, bundleIdPrefix, targets

### Community 79 - "Foundation"
Cohesion: 0.20
Nodes (5): CoreML, Foundation, Converter, Tokenizers, UIKit

### Community 80 - "XCTestCase"
Cohesion: 0.40
Nodes (5): sources, excludes, optional, path, type

### Community 81 - "Foundation"
Cohesion: 0.29
Nodes (6): Bits, Dependencies, Human smoke test (not run by the agent), NanoQuant -> T5 port note, R1 shape checks (3 heads, inner dim 192; d_model 512; FFN 256..1024), T5 adapter (`t5.py`)

### Community 83 - "quantize"
Cohesion: 0.25
Nodes (4): capture(), quantize(), test_decoder_stream_gets_encoder_output(), test_quantize_on_cuda()

### Community 84 - "check_tokenizer"
Cohesion: 0.29
Nodes (4): check_tokenizer(), NoQuestionMark, test_check_tokenizer_accepts_t5_like_vocab(), test_check_tokenizer_raises_when_stand_in_is_unproducible()

### Community 85 - "Handover: pruning results"
Cohesion: 0.40
Nodes (4): Get the images (not in git), Handover: pruning results, Reproduce a row, What the results say

### Community 86 - "nanoquant/bits.py"
Cohesion: 0.47
Nodes (3): matrix_bits(), summary(), test_bits_known_shapes()

### Community 87 - "base"
Cohesion: 0.40
Nodes (5): ASSETCATALOG_COMPILER_APPICON_NAME, PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 88 - "Remapped"
Cohesion: 0.27
Nodes (3): test_remapped_maps_in_and_out(), test_remapped_requires_specials_first(), Remapped

### Community 90 - "dependencies"
Cohesion: 0.67
Nodes (3): package, product, dependencies

## Knowledge Gaps
- **27 isolated node(s):** `LaTeXSwiftUI`, `CoreML`, `Tokenizers`, `missingResource`, `unexpectedOutput` (+22 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 416 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **47 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `prune()` connect `prune` to `test_run.py`, `json`, `pruning/run.py`, `torch`, `nas.py`, `apply`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `Metrics` (e.g. with `.perform()` and `LiveMetrics`) actually correct?**
  _`Metrics` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `LaTeXSwiftUI`, `CoreML`, `Tokenizers` to the rest of the system?**
  _27 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.055299539170506916 - nodes in this community are weakly interconnected._
- **Why does `packages` connect `FakeModel` to `Transcriber`, `ConverterTests`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Should `Metrics` be split into smaller, more focused modules?**
  _Cohesion score 0.052214452214452214 - nodes in this community are weakly interconnected._
- **Why does `NoteBuilder` connect `run.py` to `T5Translator`, `Transcriber`, `Metrics`, `test_bits.py`?**
  _High betweenness centrality (0.016) - this node is a cross-community bridge._