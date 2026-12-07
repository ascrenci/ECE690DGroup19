# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 128 files · ~40,793 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 13 file(s) not represented in the graph (top: (none) 6, .csv 3, .ini 3)

## Summary
- 1122 nodes · 2099 edges · 85 communities (44 shown, 41 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 58 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `98673310`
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
- latex_chars.py
- steps
- report.py
- test_configs.py
- model/tests/conftest.py
- apply
- test_prepare_data.py
- test_coreml_eval.py
- .swiftlint.yml
- json
- quant/tests/conftest.py
- test_fakequant.py
- json
- main
- layers.py
- Handover: pruning results
- NoteBuilder
- t5.py
- Package.swift
- steps
- gptq.py
- test_audit.py
- t5.py
- DistillTrainer
- test_nanoquant.py
- factorize_and_replace
- Int
- NanoQuantLinear
- ContentView.swift
- Working agreements
- recon.py
- FakeTokenizer
- properties
- NotesKit
- MetatronTests
- kd_tune_scales
- T5Translator
- base
- preBuildScripts
- nanoquant/bits.py
- base
- env
- .accepts

## God Nodes (most connected - your core abstractions)
1. `NoteBuilder` - 16 edges
2. `main()` - 16 edges
3. `group_of()` - 16 edges
4. `T5Translator` - 15 edges
5. `prune()` - 15 edges
6. `ContentView` - 14 edges
7. `Transcriber` - 14 edges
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

## Communities (85 total, 41 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.13
Nodes (14): check_tokenizer(), roundtrip_ok(), AllProducible, DropsSpaces, NoQuestionMark, NoX, test_check_tokenizer_accepts_t5_like_vocab(), test_check_tokenizer_notes_when_vocab_can_produce_unproducible() (+6 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.05
Nodes (44): convert(), to_ml(), coreml_group(), DecoderWrapper, EncoderWrapper, greedy_agrees(), load(), main() (+36 more)

### Community 2 - "metrics.py"
Cohesion: 0.18
Nodes (10): Get the results (tracked in git), batches(), eval_loss(), latency_ms(), measure(), test_eval_loss_changes_when_model_is_pruned(), test_eval_loss_is_token_weighted_and_batch_size_independent(), test_latency_is_positive_and_leaves_model_alone() (+2 more)

### Community 3 - "Metatron"
Cohesion: 0.17
Nodes (12): package, product, dependencies, deploymentTarget, platform, preBuildScripts, scheme, type (+4 more)

### Community 4 - "pruning/tests/conftest.py"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.04
Nodes (12): _Arr, coreml(), Enc, _fake_convert(), FakeDataset, FakeModel, FakeTrainer, _MLModel (+4 more)

### Community 6 - "T5Translator"
Cohesion: 0.15
Nodes (5): run_id(), args(), test_channel_only_prunes_just_one_part(), test_reeval_reproduces_a_saved_model_and_uses_extra_eval_rows(), test_run_id_covers_every_method_variant()

### Community 7 - "packages"
Cohesion: 0.17
Nodes (12): from, url, path, packages, LaTeXSwiftUI, NotesKit, swift-transformers, WhisperKit (+4 more)

### Community 8 - "nas.py"
Cohesion: 0.08
Nodes (23): runs-on, steps, env, GH_TOKEN, T5_QUANT, T5_RELEASE, jobs, build (+15 more)

### Community 9 - "ContentView"
Cohesion: 0.16
Nodes (7): ContentView, .body, .controls, .document, .live, Transcriber, WhisperKit

### Community 10 - "test_prepare_data.py"
Cohesion: 0.11
Nodes (23): jobs, pruning, python, quant, swift, name, on, pull_request (+15 more)

### Community 12 - "latex_chars.py"
Cohesion: 0.16
Nodes (10): decode(), encode(), normalize(), roundtrip_ok_many(), token_ids(), test_encode_and_decode_round_trip(), test_encode_rejects_unrepresentable(), test_normalize_strips_dollars_and_collapses_whitespace() (+2 more)

### Community 24 - "apply"
Cohesion: 0.05
Nodes (50): apply(), ffn_importance(), head_importance(), top(), uniform(), distill_loss(), param_counts(), attentions() (+42 more)

### Community 25 - "test_prepare_data.py"
Cohesion: 0.26
Nodes (13): args(), read(), row(), run(), Stream, test_any_batch_size_gives_the_same_rows_and_counts(), test_cap_stops_reading_a_stream_of_unusable_rows(), test_duplicates_are_caught_across_batches() (+5 more)

### Community 26 - "test_coreml_eval.py"
Cohesion: 0.09
Nodes (27): encoder_ids(), load_models(), main(), package_bytes(), record(), run(), score(), to_latex() (+19 more)

### Community 27 - ".swiftlint.yml"
Cohesion: 0.15
Nodes (19): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+11 more)

### Community 28 - "json"
Cohesion: 0.05
Nodes (43): data_dir(), model(), run(), _run(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), evaluate(), fit() (+35 more)

### Community 29 - "quant/tests/conftest.py"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 30 - "test_fakequant.py"
Cohesion: 0.05
Nodes (44): summary(), tensor_bits(), group_of(), needs_ios18(), spec_for(), apply(), _linear(), _palettize() (+36 more)

### Community 31 - "json"
Cohesion: 0.22
Nodes (7): write(), load_eval(), main(), read_rows(), reeval(), test_write_creates_directories(), test_read_rows_and_load_eval()

### Community 32 - "main"
Cohesion: 0.27
Nodes (4): normalize_spoken(), main(), screen(), test_normalize_spoken_keeps_case_and_drops_trailing_punctuation()

### Community 37 - "layers.py"
Cohesion: 0.28
Nodes (4): choose(), influence(), test_choose_keeps_block_zero_and_the_highest_influence_others(), test_influence_gives_one_nonnegative_score_per_decoder_block()

### Community 38 - "Handover: pruning results"
Cohesion: 0.40
Nodes (4): Get the images (not in git), Handover: pruning results, Reproduce a row, What the results say

### Community 39 - "NoteBuilder"
Cohesion: 0.05
Nodes (23): Clause, Clauses, Filler, NoteBuilder, .markdown, .paragraphs, Segment, Session (+15 more)

### Community 43 - "t5.py"
Cohesion: 0.31
Nodes (3): main(), _progress(), quantize()

### Community 53 - "steps"
Cohesion: 0.05
Nodes (36): description, options, type, description, options, type, env, CHECKPOINT_ID (+28 more)

### Community 54 - "gptq.py"
Cohesion: 0.09
Nodes (18): _Batch, _Block, _buffers(), compress(), _Forward, _gptq_cfg(), main(), _pass() (+10 more)

### Community 55 - "test_audit.py"
Cohesion: 0.08
Nodes (30): audit(), coreml_report(), main(), merge(), package_report(), torch_report(), main(), record() (+22 more)

### Community 58 - "t5.py"
Cohesion: 0.24
Nodes (6): collect_stats(), _online_hook(), _robust_tau(), shrink(), test_collect_stats_and_shrink(), test_online_hook_rescales_on_growing_clip()

### Community 60 - "test_nanoquant.py"
Cohesion: 0.11
Nodes (12): capture(), target_linears(), samples(), test_admm_init_beats_random_binary(), test_block_tuning_lowers_loss(), test_decoder_stream_gets_encoder_output(), test_factor_shapes_match_rank(), test_quantize_end_to_end() (+4 more)

### Community 63 - "factorize_and_replace"
Cohesion: 0.28
Nodes (5): _tune(), tune_fact(), tune_nonfact(), weighted_mse(), _quantize_block()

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
Cohesion: 0.21
Nodes (6): _admm_solve_step(), factorize_admm_nanoquant(), power_iteration(), rank1_approx(), factorize_and_replace(), test_admm_solve_falls_back_when_cholesky_fails()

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
Nodes (6): T5Translator, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput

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
Cohesion: 0.40
Nodes (5): ASSETCATALOG_COMPILER_APPICON_NAME, PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, settings, base

### Community 512 - ".accepts"
Cohesion: 0.07
Nodes (11): CoreML, Foundation, Converter, MathDetector, Words, MathGuard, ConverterTests, Failed (+3 more)

## Knowledge Gaps
- **21 isolated node(s):** `LaTeXSwiftUI`, `.paragraphs`, `.markdown`, `idle`, `recording` (+16 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 420 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **41 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `prune()` connect `.swiftlint.yml` to `apply`, `json`, `layers.py`, `json`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **What connects `LaTeXSwiftUI`, `.paragraphs`, `.markdown` to the rest of the system?**
  _21 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12648221343873517 - nodes in this community are weakly interconnected._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.050724637681159424 - nodes in this community are weakly interconnected._
- **Should `model/tests/conftest.py` be split into smaller, more focused modules?**
  _Cohesion score 0.04440333024976873 - nodes in this community are weakly interconnected._
- **Should `nas.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._
- **Should `test_prepare_data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11 - nodes in this community are weakly interconnected._