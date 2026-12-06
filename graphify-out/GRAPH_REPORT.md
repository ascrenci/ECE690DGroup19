# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 80 files · ~21,186 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: (none) 4, .ini 3, .csv 2)

## Summary
- 728 nodes · 1260 edges · 62 communities (24 shown, 38 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 31 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2606ad15`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- T5Translator
- test_convert_t5.py
- test_prepare_data.py
- test_latex_chars.py
- test_convert_t5.py
- model/tests/conftest.py
- pytest
- HelloWorldTests
- nas.py
- train_t5.py
- test_prepare_data.py
- test_run.py
- steps
- report.py
- test_configs.py
- model/tests/conftest.py
- _MLModel
- _Module
- _NoGrad
- .swiftlint.yml
- report.py
- test_configs.py
- data/comparison.md
- metrics.py
- run.py
- quant/tests/conftest.py
- NoteBuilder
- torch
- DistillTrainer
- Package.swift
- .accepts

## God Nodes (most connected - your core abstractions)
1. `main()` - 16 edges
2. `T5Translator` - 15 edges
3. `NoteBuilder` - 15 edges
4. `prune()` - 15 edges
5. `apply()` - 14 edges
6. `main()` - 14 edges
7. `Transcriber` - 13 edges
8. `FakeTokenizer` - 13 edges
9. `spec_of()` - 13 edges
10. `Remapped` - 13 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → HelloWorld/T5Translator.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → HelloWorld/ContentView.swift
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → HelloWorld/Transcriber.swift
- `ContentView` --calls--> `NoteBuilder`  [INFERRED]
  HelloWorld/ContentView.swift → NotesKit/Sources/NotesKit/Notes.swift

## Import Cycles
- None detected.

## Communities (62 total, 38 thin omitted)

### Community 0 - "T5Translator"
Cohesion: 0.07
Nodes (25): check_tokenizer(), decode(), encode(), normalize(), roundtrip_ok(), roundtrip_ok_many(), token_ids(), FakeTokenizer (+17 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.08
Nodes (22): convert(), DecoderWrapper, EncoderWrapper, load(), main(), validate(), make_predictor(), pruned() (+14 more)

### Community 2 - "test_prepare_data.py"
Cohesion: 0.16
Nodes (17): normalize_spoken(), main(), screen(), test_normalize_spoken_keeps_case_and_drops_trailing_punctuation(), args(), read(), row(), run() (+9 more)

### Community 3 - "test_latex_chars.py"
Cohesion: 0.07
Nodes (29): PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, package, product, dependencies, deploymentTarget, info, platform (+21 more)

### Community 4 - "test_convert_t5.py"
Cohesion: 0.11
Nodes (9): data_dir(), model(), run(), _run(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), evaluate(), fit() (+1 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.05
Nodes (10): _Arr, coreml(), Enc, FakeDataset, FakeModel, FakeTrainer, _MLModel, _Module (+2 more)

### Community 6 - "pytest"
Cohesion: 0.13
Nodes (8): HelloWorld, T5Translator, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput, VocabMappingTests

### Community 7 - "HelloWorldTests"
Cohesion: 0.08
Nodes (23): target, dependencies, deploymentTarget, platform, sources, type, from, url (+15 more)

### Community 8 - "nas.py"
Cohesion: 0.09
Nodes (22): runs-on, steps, env, GH_TOKEN, T5_RELEASE, jobs, build, name (+14 more)

### Community 9 - "train_t5.py"
Cohesion: 0.07
Nodes (21): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, Project in one paragraph (+13 more)

### Community 10 - "test_prepare_data.py"
Cohesion: 0.11
Nodes (23): jobs, pruning, python, quant, swift, name, on, pull_request (+15 more)

### Community 12 - "test_run.py"
Cohesion: 0.12
Nodes (7): run_id(), args(), env(), go(), test_channel_only_prunes_just_one_part(), test_reeval_reproduces_a_saved_model_and_uses_extra_eval_rows(), test_run_id_covers_every_method_variant()

### Community 24 - "_MLModel"
Cohesion: 0.08
Nodes (35): apply(), ffn_importance(), head_importance(), top(), uniform(), attentions(), blocks(), drop_layers() (+27 more)

### Community 25 - "_Module"
Cohesion: 0.11
Nodes (16): Get the images (not in git), Get the results (tracked in git), Handover: pruning results, Reproduce a row, What the results say, eval_loss(), latency_ms(), measure() (+8 more)

### Community 27 - ".swiftlint.yml"
Cohesion: 0.16
Nodes (18): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+10 more)

### Community 28 - "report.py"
Cohesion: 0.24
Nodes (12): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+4 more)

### Community 30 - "test_configs.py"
Cohesion: 0.23
Nodes (10): group_of(), needs_ios18(), spec_for(), test_b3_placeholder_raises(), test_configs_resolve(), test_group_of_non_gated_and_decoder_embed(), test_group_of_tiny_t5(), test_needs_ios18() (+2 more)

### Community 31 - "data/comparison.md"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 32 - "metrics.py"
Cohesion: 0.16
Nodes (5): choose(), influence(), batches(), test_choose_keeps_block_zero_and_the_highest_influence_others(), test_influence_gives_one_nonnegative_score_per_decoder_block()

### Community 37 - "run.py"
Cohesion: 0.28
Nodes (7): write(), load_eval(), main(), prune(), read_rows(), reeval(), test_read_rows_and_load_eval()

### Community 38 - "quant/tests/conftest.py"
Cohesion: 0.25
Nodes (5): make_model(), model(), no_gpu(), rows(), tok()

### Community 39 - "NoteBuilder"
Cohesion: 0.09
Nodes (9): Clause, Clauses, Filler, NoteBuilder, .markdown, .paragraphs, Segment, ClausesTests (+1 more)

### Community 43 - "torch"
Cohesion: 0.16
Nodes (11): distill_loss(), test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher(), test_trainer_step_maps_ids_for_a_vocab_pruned_student(), test_trainer_step_with_full_vocab_teacher(), train_rows(), test_apply_prunes_model_and_returns_matching_tokenizer(), test_kept_ids_are_sorted_specials_plus_used_tokens() (+3 more)

### Community 512 - ".accepts"
Cohesion: 0.07
Nodes (11): CoreML, Foundation, Converter, MathDetector, Words, MathGuard, ConverterTests, Failed (+3 more)

## Knowledge Gaps
- **11 isolated node(s):** `HelloWorld`, `LaTeXSwiftUI`, `CoreML`, `Tokenizers`, `missingResource` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 287 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **38 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What connects `HelloWorld`, `LaTeXSwiftUI`, `CoreML` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `T5Translator` be split into smaller, more focused modules?**
  _Cohesion score 0.06763285024154589 - nodes in this community are weakly interconnected._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07957957957957958 - nodes in this community are weakly interconnected._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06896551724137931 - nodes in this community are weakly interconnected._
- **Should `test_convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11428571428571428 - nodes in this community are weakly interconnected._
- **Should `model/tests/conftest.py` be split into smaller, more focused modules?**
  _Cohesion score 0.046511627906976744 - nodes in this community are weakly interconnected._
- **Should `pytest` be split into smaller, more focused modules?**
  _Cohesion score 0.12923076923076923 - nodes in this community are weakly interconnected._