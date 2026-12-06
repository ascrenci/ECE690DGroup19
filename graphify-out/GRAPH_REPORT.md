# Graph Report - ECE690DGroup19  (2026-12-06)

## Corpus Check
- 77 files · ~20,474 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 3, .csv 2, .ini 2)

## Summary
- 699 nodes · 1231 edges · 63 communities (20 shown, 43 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 33 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `d4a3456f`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_latex_chars.py
- test_convert_t5.py
- convert_t5.py
- HelloWorld
- test_train_t5.py
- model/tests/conftest.py
- T5Translator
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
- FakeDataset
- pruning/tests/conftest.py
- FakeTrainer
- DecoderWrapper
- NoteBuilder
- run.py
- _MLModel
- Package.swift
- swift-coverage.sh
- .accepts

## God Nodes (most connected - your core abstractions)
1. `main()` - 16 edges
2. `NoteBuilder` - 15 edges
3. `T5Translator` - 15 edges
4. `main()` - 15 edges
5. `prune()` - 15 edges
6. `apply()` - 14 edges
7. `Transcriber` - 13 edges
8. `FakeTokenizer` - 13 edges
9. `Remapped` - 13 edges
10. `env()` - 13 edges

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

## Communities (63 total, 43 thin omitted)

### Community 0 - "test_latex_chars.py"
Cohesion: 0.06
Nodes (29): check_tokenizer(), decode(), encode(), normalize(), normalize_spoken(), roundtrip_ok(), roundtrip_ok_many(), token_ids() (+21 more)

### Community 1 - "test_convert_t5.py"
Cohesion: 0.21
Nodes (8): make_predictor(), pruned(), recorded(), run_validate(), test_validate_fails_when_logits_diverge(), test_validate_passes_when_core_ml_matches_pytorch(), test_validate_skips_off_macos(), test_validate_warns_when_greedy_outputs_differ()

### Community 2 - "convert_t5.py"
Cohesion: 0.10
Nodes (27): main(), screen(), args(), read(), row(), run(), Stream, test_any_batch_size_gives_the_same_rows_and_counts() (+19 more)

### Community 3 - "HelloWorld"
Cohesion: 0.05
Nodes (40): PRODUCT_BUNDLE_IDENTIFIER, SWIFT_VERSION, package, product, target, dependencies, deploymentTarget, info (+32 more)

### Community 4 - "test_train_t5.py"
Cohesion: 0.17
Nodes (10): data_dir(), model(), run(), _run(), test_eval_only_does_not_train(), test_fit_passes_accumulation_and_extra_kwargs_to_a_custom_trainer(), test_train_uses_all_rows_without_cuda(), test_train_with_row_limit_resume_and_cuda() (+2 more)

### Community 5 - "model/tests/conftest.py"
Cohesion: 0.12
Nodes (6): _Arr, coreml(), _Module, _NoGrad, tok(), test_main_writes_kept_ids_and_validates_in_model_id_space()

### Community 6 - "T5Translator"
Cohesion: 0.12
Nodes (10): CoreML, HelloWorld, Meta, T5Error, .errorDescription, missingResource, unexpectedOutput, T5Translator (+2 more)

### Community 8 - "steps"
Cohesion: 0.09
Nodes (22): runs-on, steps, env, GH_TOKEN, T5_RELEASE, jobs, build, name (+14 more)

### Community 9 - "Transcriber"
Cohesion: 0.05
Nodes (31): 0. Pull first, 1. Understand before changing: use the graph, 2. Ask before deciding, 3. Tests: every line, 100% coverage, 4. Plan major changes first, 5. Parallelize, 6. Conventions, Project in one paragraph (+23 more)

### Community 10 - "steps"
Cohesion: 0.13
Nodes (19): jobs, pruning, python, swift, name, on, pull_request, push (+11 more)

### Community 12 - "convert"
Cohesion: 0.29
Nodes (4): convert(), EncoderWrapper, test_convert_saves_encoder_and_decoder(), test_encoder_wrapper_returns_hidden_states()

### Community 24 - "torch"
Cohesion: 0.09
Nodes (36): apply(), ffn_importance(), head_importance(), top(), uniform(), attentions(), blocks(), drop_layers() (+28 more)

### Community 25 - "run.py"
Cohesion: 0.07
Nodes (23): Get the images (not in git), Get the results (tracked in git), Handover: pruning results, Reproduce a row, What the results say, choose(), influence(), batches() (+15 more)

### Community 27 - "nas.py"
Cohesion: 0.16
Nodes (18): cost(), fit_budget(), grid(), _knobs(), make_score(), score(), _move(), mutate() (+10 more)

### Community 29 - "convert_t5.py"
Cohesion: 0.18
Nodes (6): load(), main(), validate(), test_load_plain_checkpoint(), test_load_pruned_remaps_tokenizer_over_its_full_vocab(), test_load_pruned_without_vocab_pruning_keeps_tokenizer()

### Community 31 - "pruning/tests/conftest.py"
Cohesion: 0.29
Nodes (6): logits(), make_model(), model(), no_gpu(), rows(), tok()

### Community 37 - "DecoderWrapper"
Cohesion: 0.33
Nodes (3): DecoderWrapper, test_decoder_wrapper_selects_position_and_rescales_when_tied(), test_main_writes_tokenizer_meta_and_converts()

### Community 39 - "NoteBuilder"
Cohesion: 0.08
Nodes (11): Foundation, Clause, Clauses, Converter, Filler, NoteBuilder, .markdown, .paragraphs (+3 more)

### Community 43 - "run.py"
Cohesion: 0.06
Nodes (30): distill_loss(), DistillTrainer, load_eval(), main(), read_rows(), run_id(), test_distill_loss_ignores_padding_and_grows_with_disagreement(), test_distill_loss_is_plain_ce_share_when_student_matches_teacher() (+22 more)

### Community 512 - ".accepts"
Cohesion: 0.08
Nodes (9): NotesKit, MathDetector, Words, MathGuard, ConverterTests, Failed, MathDetectorTests, MathGuardTests (+1 more)

## Knowledge Gaps
- **11 isolated node(s):** `LaTeXSwiftUI`, `AVFoundation`, `PackageDescription`, `.paragraphs`, `.markdown` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 271 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **43 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `packages` connect `Transcriber` to `HelloWorld`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `NoteBuilder` (e.g. with `ContentView` and `.body`) actually correct?**
  _`NoteBuilder` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `LaTeXSwiftUI`, `AVFoundation`, `PackageDescription` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_latex_chars.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05858585858585859 - nodes in this community are weakly interconnected._
- **Why does `Transcriber` connect `Transcriber` to `.accepts`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Should `convert_t5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10101010101010101 - nodes in this community are weakly interconnected._
- **Should `HelloWorld` be split into smaller, more focused modules?**
  _Cohesion score 0.04878048780487805 - nodes in this community are weakly interconnected._