# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 65 files · ~17,464 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 3, .csv 2, .ini 2)

## Summary
- 619 nodes · 1044 edges · 78 communities (22 shown, 56 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 26 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `97aa0be8`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- convert_t5.py
- HelloWorld
- run.py
- model/tests/conftest.py
- T5Translator
- FakeModel
- steps
- Transcriber
- steps
- report.py
- .swiftlint.yml
- CLAUDE.md
- build-and-download.sh
- download-latest.sh
- torch
- run.py
- Remapped
- nas.py
- load
- convert_t5.py
- FakeDataset
- pruning/tests/conftest.py
- _Module
- DecoderWrapper
- train_t5.py
- HelloWorldTests
- tok

## God Nodes (most connected - your core abstractions)
1. `main()` - 16 edges
2. `T5Translator` - 15 edges
3. `prune()` - 15 edges
4. `main()` - 15 edges
5. `apply()` - 14 edges
6. `Remapped` - 13 edges
7. `FakeTokenizer` - 13 edges
8. `env()` - 13 edges
9. `spec_of()` - 13 edges
10. `blocks()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `Project in one paragraph` --references--> `T5Translator`  [INFERRED]
  AGENTS.md → HelloWorld/T5Translator.swift
- `Get the results (tracked in git)` --references--> `latency_ms()`  [INFERRED]
  HANDOVER.md → pruning/metrics.py
- `Project in one paragraph` --references--> `ContentView`  [INFERRED]
  AGENTS.md → HelloWorld/ContentView.swift
- `Project in one paragraph` --references--> `Transcriber`  [INFERRED]
  AGENTS.md → HelloWorld/Transcriber.swift
- `.body` --calls--> `ContentView`  [INFERRED]
  HelloWorld/HelloWorldApp.swift → HelloWorld/ContentView.swift

## Import Cycles
- None detected.

## Communities (78 total, 56 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.06
Nodes (28): check_tokenizer(), decode(), encode(), normalize(), normalize_spoken(), roundtrip_ok(), roundtrip_ok_many(), token_ids() (+20 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.31
Nodes (6): make_predictor(), run_validate(), test_validate_fails_when_logits_diverge(), test_validate_passes_when_core_ml_matches_pytorch(), test_validate_skips_off_macos(), test_validate_warns_when_greedy_outputs_differ()

### Community 2 - "convert_t5.py"
Cohesion: 0.17
Nodes (15): main(), screen(), args(), read(), row(), run(), Stream, test_any_batch_size_gives_the_same_rows_and_counts() (+7 more)

### Community 3 - "HelloWorld"
Cohesion: 0.07
Nodes (29): PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, package, product, dependencies, deploymentTarget, info, platform (+21 more)

### Community 4 - "run.py"
Cohesion: 0.18
Nodes (13): args(), env(), go(), test_baseline_measures_without_recovery_or_saving(), test_channel_only_prunes_just_one_part(), test_channel_prunes_recovers_measures_and_saves(), test_combined_uses_the_better_channel_or_nas_result(), test_layers_drops_decoder_blocks_by_influence() (+5 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.11
Nodes (4): _Arr, FakeTrainer, _MLModel, _NoGrad

### Community 6 - "T5Translator"
Cohesion: 0.11
Nodes (10): CoreML, HelloWorld, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput, T5Translator (+2 more)

### Community 8 - "steps"
Cohesion: 0.09
Nodes (22): runs-on, steps, env, GH_TOKEN, T5_RELEASE, jobs, build, name (+14 more)

### Community 9 - "Transcriber"
Cohesion: 0.07
Nodes (19): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, Project in one paragraph (+11 more)

### Community 10 - "steps"
Cohesion: 0.14
Nodes (16): jobs, pruning, python, name, on, pull_request, push, runs-on (+8 more)

### Community 12 - "report.py"
Cohesion: 0.24
Nodes (12): load(), main(), markdown(), rows(), to_csv(), record(), test_load_orders_baseline_first_then_known_then_other(), test_main_writes_md_and_csv() (+4 more)

### Community 24 - "torch"
Cohesion: 0.07
Nodes (42): apply(), ffn_importance(), head_importance(), top(), uniform(), param_counts(), attentions(), blocks() (+34 more)

### Community 25 - "run.py"
Cohesion: 0.07
Nodes (27): Get the images (not in git), Get the results (tracked in git), Handover: pruning results, Reproduce a row, What the results say, choose(), influence(), batches() (+19 more)

### Community 26 - "Remapped"
Cohesion: 0.27
Nodes (3): test_remapped_maps_in_and_out(), test_remapped_requires_specials_first(), Remapped

### Community 27 - "nas.py"
Cohesion: 0.17
Nodes (17): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+9 more)

### Community 28 - "load"
Cohesion: 0.40
Nodes (4): load(), test_load_plain_checkpoint(), test_load_pruned_remaps_tokenizer_over_its_full_vocab(), test_load_pruned_without_vocab_pruning_keeps_tokenizer()

### Community 29 - "convert_t5.py"
Cohesion: 0.15
Nodes (6): convert(), EncoderWrapper, main(), validate(), test_convert_saves_encoder_and_decoder(), test_encoder_wrapper_returns_hidden_states()

### Community 31 - "pruning/tests/conftest.py"
Cohesion: 0.29
Nodes (6): logits(), make_model(), model(), no_gpu(), rows(), tok()

### Community 37 - "DecoderWrapper"
Cohesion: 0.33
Nodes (3): DecoderWrapper, test_decoder_wrapper_selects_position_and_rescales_when_tied(), test_main_writes_tokenizer_meta_and_converts()

### Community 43 - "train_t5.py"
Cohesion: 0.08
Nodes (19): data_dir(), model(), run(), _run(), test_eval_only_does_not_train(), test_evaluate_scores_exact_match_and_similarity(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), test_train_uses_all_rows_without_cuda() (+11 more)

### Community 53 - "HelloWorldTests"
Cohesion: 0.09
Nodes (21): target, dependencies, deploymentTarget, platform, sources, type, from, url (+13 more)

### Community 122 - "tok"
Cohesion: 0.25
Nodes (5): coreml(), tok(), pruned(), recorded(), test_main_writes_kept_ids_and_validates_in_model_id_space()

## Knowledge Gaps
- **8 isolated node(s):** `CoreML`, `HelloWorld`, `Tokenizers`, `.errorDescription`, `missingResource` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 272 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **56 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `prune()` connect `run.py` to `torch`, `nas.py`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **What connects `CoreML`, `HelloWorld`, `Tokenizers` to the rest of the system?**
  _8 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05576441102756892 - nodes in this community are weakly interconnected._
- **Should `HelloWorld` be split into smaller, more focused modules?**
  _Cohesion score 0.06896551724137931 - nodes in this community are weakly interconnected._
- **Should `model/tests/conftest.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1111111111111111 - nodes in this community are weakly interconnected._
- **Should `T5Translator` be split into smaller, more focused modules?**
  _Cohesion score 0.11264367816091954 - nodes in this community are weakly interconnected._
- **Should `steps` be split into smaller, more focused modules?**
  _Cohesion score 0.08695652173913043 - nodes in this community are weakly interconnected._