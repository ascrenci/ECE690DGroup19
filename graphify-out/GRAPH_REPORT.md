# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 107 files · ~33,024 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 12 file(s) not represented in the graph (top: (none) 6, .ini 3, .csv 2)

## Summary
- 1081 nodes · 2027 edges · 88 communities (49 shown, 39 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 52 edges (avg confidence: 0.84)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `01afd18f`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- test_prepare_data.py
- HelloWorld
- test_convert_t5.py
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
- _Module
- test_coreml_eval.py
- .swiftlint.yml
- convert_t5.py
- latex_chars.py
- configs.py
- data/comparison.md
- metrics.py
- run.py
- quant/tests/conftest.py
- NoteBuilder
- Remapped
- pytest
- Package.swift
- steps
- gptq.py
- test_audit.py
- t5.py
- recon.py
- test_nanoquant.py
- surgery.py
- torch
- factorize_and_replace
- Int
- NanoQuantLinear
- ContentView
- Working agreements
- main
- channel.py
- FakeTokenizer
- properties
- NotesKit
- HelloWorldTests
- kd_tune_scales
- Handover: pruning results
- project.yml
- sources
- base
- env
- preBuildScripts
- .accepts

## God Nodes (most connected - your core abstractions)
1. `group_of()` - 16 edges
2. `main()` - 16 edges
3. `NoteBuilder` - 15 edges
4. `T5Translator` - 15 edges
5. `prune()` - 15 edges
6. `factorize_admm_nanoquant()` - 14 edges
7. `NanoQuantLinear` - 14 edges
8. `apply()` - 14 edges
9. `main()` - 14 edges
10. `FakeTokenizer` - 13 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → HelloWorld/T5Translator.swift
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → HelloWorld/Transcriber.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → HelloWorld/ContentView.swift
- `T5 adapter (`t5.py`)` --references--> `group_of()`  [INFERRED]
  quant/nanoquant/PORT.md → quant/configs.py

## Import Cycles
- None detected.

## Communities (88 total, 39 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.13
Nodes (14): check_tokenizer(), roundtrip_ok(), AllProducible, DropsSpaces, NoQuestionMark, NoX, test_check_tokenizer_accepts_t5_like_vocab(), test_check_tokenizer_notes_when_vocab_can_produce_unproducible() (+6 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.05
Nodes (41): convert(), to_ml(), coreml_group(), DecoderWrapper, EncoderWrapper, load(), main(), optimization_plan() (+33 more)

### Community 2 - "test_prepare_data.py"
Cohesion: 0.26
Nodes (13): args(), read(), row(), run(), Stream, test_any_batch_size_gives_the_same_rows_and_counts(), test_cap_stops_reading_a_stream_of_unusable_rows(), test_duplicates_are_caught_across_batches() (+5 more)

### Community 3 - "HelloWorld"
Cohesion: 0.22
Nodes (9): package, product, dependencies, deploymentTarget, platform, scheme, type, testTargets (+1 more)

### Community 4 - "test_convert_t5.py"
Cohesion: 0.15
Nodes (7): data_dir(), model(), run(), _run(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), fit(), main()

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.05
Nodes (12): _Arr, coreml(), Enc, _fake_convert(), FakeDataset, FakeModel, FakeTrainer, _MLModel (+4 more)

### Community 6 - "T5Translator"
Cohesion: 0.21
Nodes (6): T5Translator, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput

### Community 7 - "packages"
Cohesion: 0.17
Nodes (12): from, url, path, packages, LaTeXSwiftUI, NotesKit, swift-transformers, WhisperKit (+4 more)

### Community 8 - "nas.py"
Cohesion: 0.09
Nodes (22): runs-on, steps, env, GH_TOKEN, T5_RELEASE, jobs, build, name (+14 more)

### Community 9 - "Transcriber"
Cohesion: 0.19
Nodes (4): AVFoundation, .body, Transcriber, WhisperKit

### Community 10 - "test_prepare_data.py"
Cohesion: 0.11
Nodes (23): jobs, pruning, python, quant, swift, name, on, pull_request (+15 more)

### Community 12 - "test_run.py"
Cohesion: 0.16
Nodes (4): args(), test_channel_only_prunes_just_one_part(), test_reeval_reproduces_a_saved_model_and_uses_extra_eval_rows(), test_run_id_covers_every_method_variant()

### Community 24 - "apply"
Cohesion: 0.17
Nodes (14): apply(), ffn_importance(), head_importance(), attentions(), blocks(), ffn_of(), prunable_params(), prune_ffn() (+6 more)

### Community 25 - "_Module"
Cohesion: 0.14
Nodes (14): Get the results (tracked in git), batches(), eval_loss(), latency_ms(), measure(), param_counts(), write(), test_eval_loss_changes_when_model_is_pruned() (+6 more)

### Community 26 - "test_coreml_eval.py"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - ".swiftlint.yml"
Cohesion: 0.11
Nodes (27): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+19 more)

### Community 28 - "convert_t5.py"
Cohesion: 0.06
Nodes (36): greedy_agrees(), validate(), load(), main(), markdown(), rows(), to_csv(), record() (+28 more)

### Community 29 - "latex_chars.py"
Cohesion: 0.13
Nodes (12): decode(), encode(), normalize(), roundtrip_ok_many(), token_ids(), test_encode_and_decode_round_trip(), test_encode_rejects_unrepresentable(), test_normalize_strips_dollars_and_collapses_whitespace() (+4 more)

### Community 30 - "configs.py"
Cohesion: 0.05
Nodes (46): summary(), tensor_bits(), group_of(), needs_ios18(), spec_for(), apply(), _linear(), _palettize() (+38 more)

### Community 31 - "data/comparison.md"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 32 - "metrics.py"
Cohesion: 0.28
Nodes (4): choose(), influence(), test_choose_keeps_block_zero_and_the_highest_influence_others(), test_influence_gives_one_nonnegative_score_per_decoder_block()

### Community 37 - "run.py"
Cohesion: 0.17
Nodes (9): load_eval(), main(), prune(), read_rows(), reeval(), run_id(), test_read_rows_and_load_eval(), main() (+1 more)

### Community 38 - "quant/tests/conftest.py"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 39 - "NoteBuilder"
Cohesion: 0.09
Nodes (9): Clause, Clauses, Filler, NoteBuilder, .markdown, .paragraphs, Segment, ClausesTests (+1 more)

### Community 43 - "Remapped"
Cohesion: 0.14
Nodes (7): test_apply_prunes_model_and_returns_matching_tokenizer(), test_kept_ids_are_sorted_specials_plus_used_tokens(), test_remapped_maps_in_and_out(), test_remapped_requires_specials_first(), apply(), kept_ids(), Remapped

### Community 50 - "pytest"
Cohesion: 0.20
Nodes (7): distill_loss(), DistillTrainer, test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher(), test_trainer_step_maps_ids_for_a_vocab_pruned_student(), test_trainer_step_with_full_vocab_teacher(), train_rows()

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
Cohesion: 0.17
Nodes (9): collect_stats(), _online_hook(), _robust_tau(), shrink(), quantize(), target_linears(), test_collect_stats_and_shrink(), test_online_hook_rescales_on_growing_clip() (+1 more)

### Community 59 - "recon.py"
Cohesion: 0.24
Nodes (5): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx(), test_admm_solve_falls_back_when_cholesky_fails()

### Community 60 - "test_nanoquant.py"
Cohesion: 0.16
Nodes (8): capture(), samples(), test_admm_init_beats_random_binary(), test_block_tuning_lowers_loss(), test_decoder_stream_gets_encoder_output(), test_factor_shapes_match_rank(), test_quantize_end_to_end(), weighted_err()

### Community 61 - "surgery.py"
Cohesion: 0.27
Nodes (9): _linear(), load(), prune_heads(), prune_vocab(), save(), spec_of(), test_save_and_load_round_trip_with_dropped_layers(), test_save_without_kept_ids_loads_none() (+1 more)

### Community 62 - "torch"
Cohesion: 0.29
Nodes (8): drop_layers(), keep_all(), test_drop_layers_keeps_blocks_updates_config_and_still_generates(), test_drop_layers_requires_block_zero(), test_drop_layers_selects_the_listed_blocks(), test_full_keep_is_identity(), test_prune_heads_equals_zeroing_dropped_heads(), test_prune_vocab_matches_original_logits_on_kept_ids()

### Community 63 - "factorize_and_replace"
Cohesion: 0.20
Nodes (6): factorize_and_replace(), _tune(), tune_fact(), tune_nonfact(), weighted_mse(), _quantize_block()

### Community 65 - "NanoQuantLinear"
Cohesion: 0.26
Nodes (3): binary_ste(), NanoQuantLinear, test_linear_ste_finalize_and_dense()

### Community 66 - "ContentView"
Cohesion: 0.20
Nodes (6): Project in one paragraph, ContentView, HelloWorldApp, .body, LaTeXSwiftUI, SwiftUI

### Community 67 - "Working agreements"
Cohesion: 0.20
Nodes (9): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, What to run (+1 more)

### Community 68 - "main"
Cohesion: 0.27
Nodes (4): normalize_spoken(), main(), screen(), test_normalize_spoken_keeps_case_and_drops_trailing_punctuation()

### Community 69 - "channel.py"
Cohesion: 0.27
Nodes (5): top(), uniform(), test_top_returns_ascending_indices(), test_uniform_only_prunes_one_part(), test_uniform_scales_every_layer_and_keeps_at_least_one_head()

### Community 71 - "properties"
Cohesion: 0.25
Nodes (8): info, path, properties, CFBundleDisplayName, NSMicrophoneUsageDescription, UIApplicationSceneManifest, UILaunchScreen, UIApplicationSupportsMultipleScenes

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

### Community 80 - "preBuildScripts"
Cohesion: 0.67
Nodes (3): preBuildScripts, name, script

### Community 512 - ".accepts"
Cohesion: 0.07
Nodes (11): CoreML, Foundation, Converter, MathDetector, Words, MathGuard, ConverterTests, Failed (+3 more)

## Knowledge Gaps
- **11 isolated node(s):** `.markdown`, `.paragraphs`, `CoreML`, `Tokenizers`, `PackageDescription` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 400 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **39 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `group_of()` connect `configs.py` to `t5.py`, `gptq.py`, `test_audit.py`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **What connects `.markdown`, `.paragraphs`, `CoreML` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12648221343873517 - nodes in this community are weakly interconnected._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.053551912568306013 - nodes in this community are weakly interconnected._
- **Should `model/tests/conftest.py` be split into smaller, more focused modules?**
  _Cohesion score 0.04541062801932367 - nodes in this community are weakly interconnected._
- **Should `nas.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08695652173913043 - nodes in this community are weakly interconnected._
- **Should `test_prepare_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11 - nodes in this community are weakly interconnected._