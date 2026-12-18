"""Independent serialized-artifact checks for CARE Phase 1 dataset X."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feature_extraction.pipeline import CATEGORIES, SOURCE_COMMIT, SOURCE_REPO

EXPECTED_TOTAL = 3641
EXPECTED_COUNTS = {
    "simple_python": 400, "simple_java": 100, "simple_javascript": 50,
    "multiple": 200, "parallel": 200, "parallel_multiple": 200,
    "live_simple": 258, "live_multiple": 1053, "live_parallel": 16,
    "live_parallel_multiple": 24, "irrelevance": 240,
    "live_irrelevance": 884, "live_relevance": 16,
}
SIMILARITY_COLUMNS = [
    "mean_instruction_tool_similarity", "max_instruction_tool_similarity",
    "std_instruction_tool_similarity",
]
FORBIDDEN_X_COLUMNS = {
    "task_id", "row_index", "category", "source_filename", "leakage_group_id",
    "label", "target", "answer", "ground_truth", "execution_result",
}
FORBIDDEN_KEYED_X_COLUMNS = FORBIDDEN_X_COLUMNS - {"task_id"}


def _require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def _vectors(values, dimension: int, name: str) -> np.ndarray:
    vectors = []
    for row_number, value in enumerate(values):
        vector = np.asarray(value, dtype=np.float64)
        _require(vector.shape == (dimension,), f"{name} row {row_number} has shape {vector.shape}")
        _require(np.isfinite(vector).all(), f"{name} row {row_number} is non-finite")
        vectors.append(vector)
    return np.stack(vectors)


def validate(root: Path, expected_rows: int = EXPECTED_TOTAL) -> dict:
    root = Path(root)
    processed = root / "datasets/processed"
    metadata_dir = root / "datasets/metadata"
    reports_dir = root / "reports"
    manifest_path = metadata_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    baseline = json.loads((root / "baselines/v01_baseline_profile.json").read_text(encoding="utf-8"))
    metadata = pd.read_parquet(processed / "task_metadata.parquet")
    structural = pd.read_parquet(processed / "structural_features.parquet")
    semantic = pd.read_parquet(processed / "semantic_features.parquet")
    combined = pd.read_parquet(processed / "combined_features.parquet")
    matrix = pd.read_parquet(processed / "feature_matrix.parquet")

    ids = metadata["task_id"].astype(str).tolist()
    _require(len(ids) == expected_rows, f"metadata rows: expected {expected_rows}, got {len(ids)}")
    _require(metadata["task_id"].is_unique, "task_metadata has duplicate task IDs")
    _require(metadata["row_index"].tolist() == list(range(expected_rows)), "row_index is not contiguous")
    _require(set(structural.task_id) == set(ids), "structural task IDs differ from metadata")
    _require(set(semantic.task_id) == set(ids), "semantic task IDs differ from metadata")
    _require(set(combined.task_id) == set(ids), "combined task IDs differ from metadata")
    _require(structural.task_id.astype(str).tolist() == ids, "structural row order differs from metadata")
    _require(semantic.task_id.astype(str).tolist() == ids, "semantic row order differs from metadata")
    _require(combined.task_id.astype(str).tolist() == ids, "combined row order differs from metadata")

    _require(manifest["source_repository"] == SOURCE_REPO, "source repository mismatch")
    _require(manifest["source_commit"] == SOURCE_COMMIT, "source commit mismatch")
    _require(manifest["task_count"] == expected_rows, "manifest task count mismatch")
    _require(manifest["unique_task_ids"] == expected_rows, "manifest unique ID count mismatch")
    if expected_rows == EXPECTED_TOTAL:
        _require(manifest["category_counts"] == EXPECTED_COUNTS, "source category distribution mismatch")
        _require(metadata.category.value_counts().to_dict() == EXPECTED_COUNTS, "metadata category counts mismatch")
        _require(manifest["baseline_v0_1"]["same_source_file_hashes"], "v0.1 source hashes were not verified")
        _require(manifest["baseline_v0_1"]["same_task_ids_and_order"], "v0.1 task identity was not verified")
        _require(manifest["baseline_v0_1"]["artifact_sha256"] == baseline["artifact"]["sha256"], "baseline artifact fingerprint mismatch")
        file_hashes = {item["filename"]: item["sha256"] for item in manifest["source_files"]}
        _require(file_hashes == baseline["source_files"], "final source file hashes differ from v0.1")
        ordered_hash = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
        _require(ordered_hash == baseline["ordered_task_id_sha256"], "final ordered IDs differ from v0.1")

    expected_features = manifest["predictive_feature_columns"]
    _require(matrix.columns.tolist() == expected_features, "X columns differ from manifest")
    _require(combined.columns.tolist() == ["task_id", *expected_features], "keyed X columns differ from manifest")
    _require(matrix.shape == (expected_rows, len(expected_features)), "X shape differs from manifest")
    _require(not (FORBIDDEN_X_COLUMNS & set(matrix.columns)), "X contains metadata, label, or target fields")
    _require(not (FORBIDDEN_KEYED_X_COLUMNS & set(combined.columns)), "keyed X contains metadata, label, or target fields")
    _require("instruction_language" in matrix.columns, "language feature missing")
    _require("instruction_embedding" in matrix.columns and "tool_embedding" in matrix.columns, "semantic vectors missing")
    for column in expected_features:
        if column in {"instruction_embedding", "tool_embedding"}:
            for left, right in zip(matrix[column], combined[column]):
                _require(np.array_equal(np.asarray(left), np.asarray(right)), f"X fusion mismatch in {column}")
        elif pd.api.types.is_numeric_dtype(matrix[column]):
            _require(np.allclose(matrix[column].to_numpy(dtype=float), combined[column].to_numpy(dtype=float), equal_nan=True), f"X fusion mismatch in {column}")
        else:
            _require(matrix[column].equals(combined[column]), f"X fusion mismatch in {column}")
    for left_index, left in enumerate(expected_features):
        if left in {"instruction_embedding", "tool_embedding"}:
            continue
        _require(matrix[left].nunique(dropna=False) > 1, f"X contains constant feature {left}")
        for right in expected_features[left_index + 1:]:
            if right not in {"instruction_embedding", "tool_embedding"}:
                _require(not matrix[left].equals(matrix[right]), f"X contains exact duplicate features {left}/{right}")

    numeric = matrix.select_dtypes(include="number")
    numeric_non_similarity = numeric.drop(columns=[column for column in SIMILARITY_COLUMNS if column in numeric.columns])
    _require(not numeric_non_similarity.isna().any().any(), "numeric feature matrix has unexpected missing values")
    _require(np.isfinite(numeric.fillna(0).to_numpy(dtype=np.float64)).all(), "X contains infinite numeric values")
    scalar_columns = [column for column in matrix.columns if column not in {"instruction_embedding", "tool_embedding"}]
    _require(all(matrix[column].nunique(dropna=False) > 1 for column in scalar_columns), "X contains a constant scalar feature")
    for i, left in enumerate(scalar_columns):
        for right in scalar_columns[i + 1:]:
            _require(not matrix[left].equals(matrix[right]), f"X contains exact duplicate scalar features: {left}/{right}")
    structural_numeric = structural.select_dtypes(include="number")
    _require(not structural_numeric.isna().any().any(), "structural table contains missing values")
    _require(np.isfinite(structural_numeric.to_numpy(dtype=np.float64)).all(), "structural table contains non-finite values")

    dimension = int(manifest["model"]["embedding_dimensions"])
    instruction_vectors = _vectors(matrix["instruction_embedding"], dimension, "instruction embedding")
    tool_vectors = _vectors(matrix["tool_embedding"], dimension, "tool embedding")
    instruction_norms = np.linalg.norm(instruction_vectors, axis=1)
    tool_norms = np.linalg.norm(tool_vectors, axis=1)
    _require(np.allclose(instruction_norms, 1.0, atol=1e-4), "instruction vectors are not unit normalized")
    available_tools = structural["available_tool_count"].to_numpy(dtype=np.int64)
    has_tools = available_tools > 0
    _require(np.allclose(tool_norms[has_tools], 1.0, atol=1e-4), "available-tool vectors are not unit normalized")
    _require(np.all(tool_norms[~has_tools] == 0), "no-tool rows must have zero pooled-tool vectors")

    metadata_ids = set(ids)
    zero_tool_ids = set(structural.loc[~has_tools, "task_id"].astype(str))
    for column in SIMILARITY_COLUMNS:
        _require(column in matrix.columns, f"missing similarity feature {column}")
        missing_ids = set(combined.loc[combined[column].isna(), "task_id"].astype(str))
        _require(missing_ids == zero_tool_ids, f"{column} missingness does not match no-tool rows")
    _require(int(matrix.isna().sum().sum()) == len(zero_tool_ids) * len(SIMILARITY_COLUMNS), "unexpected missing cells in X")

    baseline_duplicates = {
        tuple(sorted(group)) for group in baseline["exact_duplicate_task_groups"]
    }
    pairs_path = reports_dir / "near_duplicate_pairs.csv"
    groups_path = reports_dir / "leakage_groups.csv"
    pairs = pd.read_csv(pairs_path)
    groups = pd.read_csv(groups_path)
    duplicate_report = json.loads((reports_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    duplicate_summary = duplicate_report["near_duplicate_summary"]
    pair_task_ids = set(pairs.task_id_a.astype(str)) | set(pairs.task_id_b.astype(str))
    _require(pair_task_ids <= metadata_ids, "near-duplicate pair references unknown tasks")
    _require(set(groups.task_id.astype(str)) <= metadata_ids, "leakage group references unknown tasks")
    _require(groups.task_id.astype(str).is_unique, "leakage groups contain duplicate task IDs")
    exact_pairs = {
        tuple(sorted((str(row.task_id_a), str(row.task_id_b))))
        for row in pairs.itertuples()
        if bool(row.exact_question_function_match)
    }
    group_map = groups.set_index("task_id")["leakage_group_id"].to_dict() if not groups.empty else {}
    for left, right in exact_pairs:
        _require(left in group_map and right in group_map and group_map[left] == group_map[right], f"exact duplicates {left} and {right} are not grouped")
    for row in pairs.itertuples():
        left, right = str(row.task_id_a), str(row.task_id_b)
        _require(left in group_map and right in group_map and group_map[left] == group_map[right], f"candidate pair {left}/{right} is not kept in one leakage group")
        _require(
            bool(row.exact_question_function_match)
            or float(row.prompt_char_tfidf_cosine) >= duplicate_summary["prompt_similarity_threshold"]
            or float(row.full_input_char_tfidf_cosine) >= duplicate_summary["full_input_similarity_threshold"],
            "candidate pair is below configured similarity thresholds",
        )
    expected_exact_pairs = {
        pair for group in baseline_duplicates
        for pair in [(left, right) for index, left in enumerate(group) for right in sorted(group)[index + 1:]]
    }
    _require(exact_pairs == expected_exact_pairs, "exact duplicate pair audit differs from v0.1 baseline")
    _require(int(manifest["task_count"]) == expected_rows, "near-duplicate processing changed row count")
    _require(duplicate_summary["rows_removed"] == 0, "near-duplicate filtering removed rows")
    _require(duplicate_summary["candidate_pair_count"] == len(pairs), "near-duplicate report count mismatch")

    truncation = json.loads((reports_dir / "truncation_audit.json").read_text(encoding="utf-8"))
    _require(truncation["final_model_revision"] == manifest["model"]["revision"], "truncation audit model pin mismatch")
    _require(truncation["final_items_actually_truncated"] == 0, "final embedding inputs were truncated")
    _require(truncation["final_chunking_preserves_all_token_ids"], "token chunk coverage failed")
    _require(truncation["reference_tokenizer_revision_resolved_at_audit_time"], "baseline tokenizer revision missing")
    _require(manifest["model"]["revision"] == "0a1c1d9ee03224db176563ffcfbc3bbc38f35266", "final embedding model is not pinned to approved revision")
    for item in manifest["artifact_files"]:
        file_bytes = (root / item["path"]).read_bytes()
        _require(len(file_bytes) == item["size_bytes"], f"artifact size mismatch: {item['path']}")
        _require(hashlib.sha256(file_bytes).hexdigest() == item["sha256"], f"artifact checksum mismatch: {item['path']}")

    for flag in ("training_or_execution_labels_loaded", "candidate_model_execution_performed", "supervised_training_performed", "pca_performed", "routing_optimization_performed"):
        _require(manifest[flag] is False, f"prohibited Phase 1 action marked true: {flag}")
    _require(set(duplicate_report["raw_field_frequency"]) <= {"id", "question", "function"}, "input audit includes fields outside the pre-routing input schema")
    _require(not duplicate_report["post_execution_or_answer_fields_loaded"], "post-execution or answer fields were ingested")

    report = {
        "status": "passed",
        "validator": "scripts/validate_final_dataset.py (independent serialized-file pass)",
        "task_count": expected_rows,
        "feature_matrix_shape": list(matrix.shape),
        "same_ordered_task_ids_across_keyed_tables": True,
        "no_linkage_or_target_fields_in_X": True,
        "numeric_nonfinite_count": 0,
        "unexpected_missing_cells_in_X": 0,
        "zero_tool_tasks": len(zero_tool_ids),
        "expected_similarity_missing_cells": len(zero_tool_ids) * len(SIMILARITY_COLUMNS),
        "observed_similarity_missing_cells": int(matrix[SIMILARITY_COLUMNS].isna().sum().sum()),
        "instruction_embedding_dimension": dimension,
        "instruction_embedding_norm_range": [float(instruction_norms.min()), float(instruction_norms.max())],
        "available_tool_embedding_norm_range": [float(tool_norms[has_tools].min()), float(tool_norms[has_tools].max())],
        "exact_duplicate_pairs_verified": len(exact_pairs),
        "near_duplicate_candidate_pairs": len(pairs),
        "leakage_group_rows_retained": len(groups),
        "semantic_input_tokens_dropped": 0,
        "v0_1_sources_and_task_identity_match": True,
        "labels_training_pca_routing_optimization_used": False,
    }
    reports_dir.joinpath("matrix_validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest["acceptance_criteria"]["independent_matrix_validation"] = "passed"
    manifest["independent_validation_report"] = "reports/matrix_validation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(validate(args.root), indent=2, ensure_ascii=False))
