# CARE Dataset X feature specification

## Scope

The final X matrix contains 3,641 BFCL v4 tasks and 39 feature fields. Features are computed only from each task's pre-execution `question` and available `function` schemas. The two embedding fields each hold a normalized 384-dimensional vector; the remaining fields are scalar structural and similarity measurements.

`feature_matrix.parquet` is the predictor matrix X. `combined_features.parquet` adds `task_id` only for row joins. Task ID, row index, category, source filename, and near-duplicate group ID are kept in separate audit/metadata outputs and are excluded from X. Ground truth, model answers, and post-execution fields are not loaded.

## Structural features

The structural fields describe prompt size and shape, tool availability, and tool-schema complexity:

- **Instruction size and form:** character count, word count, exact E5 content/input token counts, encoder chunk count, sentence count, numeric-value count, question-mark count, lexical diversity, and heuristically detected language.
- **Available tools and parameters:** tool count, total and required top-level parameter counts, maximum parameters per tool, unique parameter-type count, and counts by array, object, string, integer, number, boolean, and other/unknown types.
- **Descriptions:** total description character count, content-token count, and E5 input-token count.
- **Schemas:** maximum nesting depth, schema-node count, nested-property count, enum-definition count, composition count, serialized schema character count, content/input token counts, maximum single-tool input length, and chunk count.

Redundant derived aliases (for example, optional count, average parameters per tool, and required-parameter ratio) are excluded from X. Exact duplicate scalar features and constant features are audited; constants are excluded from X. The complete structural audit table remains available separately.

## Semantic features

- **Instruction embedding:** normalized 384-dimensional embedding of the task instruction.
- **Available-tool embedding:** normalized pooled 384-dimensional embedding of the available tool/function schemas. For tasks without tools this is a zero vector.
- **Instruction-to-tool similarity:** mean, maximum, and standard deviation of cosine similarities between the instruction embedding and individual available-tool embeddings. These three values are missing only when no tool is available.

The pinned embedding model is `intfloat/multilingual-e5-small`, revision `0a1c1d9ee03224db176563ffcfbc3bbc38f35266`. Instructions use the E5 `query:` prefix and tool schemas use `passage:`. Long inputs are split into overlapping token chunks; all input token IDs are covered, with no silent truncation.

## Near-duplicate and leakage audit

Exact duplicates are detected from canonical question/function content. Near-duplicate candidates are identified using character n-gram TF-IDF cosine similarity on the normalized prompt and on the full prompt-plus-tools input. Groups are retained as metadata for future split control; no tasks are removed. Similarity groups are candidates for review, not labels or proof of benchmark leakage.

## Baseline and limits

The source files and ordered task IDs match the v0.1 extraction baseline. The v0.1 embedding model revision was not recorded, so its truncation comparison is explicitly counterfactual and uses the baseline tokenizer revision resolved during this audit. Language detection is heuristic. Embeddings and structural measurements are candidate input features, not calibrated success probabilities.

No labels, supervised training, PCA, candidate-model execution, or routing optimization were performed. Any future fitted preprocessing must be learned on training data only.
