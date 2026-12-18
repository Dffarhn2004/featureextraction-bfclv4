# Candidate feature specification (draft)

## Preconditions

All features come only from BFCL `question` and `function`, i.e. inputs available before routing. Task IDs, category and source filename are **audit metadata only**. Ground truth and evaluator outputs are prohibited.

## Structural

Implemented in `src/feature_extraction/core.py`:
- Instruction characters, Unicode word count, word-count token proxy, sentence count, numeric substrings, question marks, lexical diversity.
- Tool count, total/required/optional top-level parameters, average and maximum parameters per tool, unique top-level types, average/total tool description length.
- Maximum schema nesting depth, array/object/enum/string/integer/float/boolean type counts, serialized schema characters/token proxy, required parameter ratio.

Missing tool lists yield zero counts and ratios. The token proxy is **not** a model tokenizer. Types are normalized to lowercase; some BFCL types are nonstandard. Nested schema type counts do not yet include all nested subproperties.

## Semantic

Baseline: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Normalized instruction embedding.
- Normalized mean embedding over individual tool names/descriptions/schemas.
- Mean/max/std cosine similarity across instruction and individual available tool embeddings.
- Model ID is provenance metadata, not a predictive feature.

No tool yields null similarities and a zero-vector pooled tool embedding. This missingness is meaningful and must be handled consistently downstream.

## Outstanding methodology

Benchmark-source count validation, near-duplicate review, language profiling, model revision pinning, truncation audit, runtime/memory benchmarks, pairwise redundancy/correlation analysis, and full semantic execution are still outstanding. Do not classify final X as validated before these checks.
