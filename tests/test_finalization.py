import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from finalize_dataset import (  # noqa: E402
    CATEGORIES,
    extract_structure,
    build_model_input_ids,
    load_dataset,
    near_duplicate_audit,
    plan_token_chunks,
)
from validate_final_dataset import (  # noqa: E402
    FORBIDDEN_KEYED_X_COLUMNS,
    FORBIDDEN_X_COLUMNS,
)


class WhitespaceTokenizer:
    model_max_length = 512

    @staticmethod
    def encode(text, add_special_tokens=False):
        return list(range(len(text.split())))


class SpecialTokenTokenizer:
    cls_token_id = 0
    sep_token_id = 2


def task(task_id, question, function=None, category="live_simple"):
    return {
        "task_id": task_id,
        "category": category,
        "task": {
            "id": task_id,
            "question": [[{"role": "user", "content": question}]],
            "function": function or [],
        },
    }


def test_chunk_plan_covers_every_token_and_respects_limit():
    tokens = list(range(37))
    chunks = plan_token_chunks(tokens, max_positions=12, special_tokens=2, overlap=3)
    assert all(len(chunk) + 2 <= 12 for chunk, _ in chunks)
    assert sum(weight for _, weight in chunks) == len(tokens)
    assert set(token for chunk, _ in chunks for token in chunk) == set(tokens)


def test_tokenizer_special_tokens_are_added_for_transformers_v5_backend():
    assert build_model_input_ids(SpecialTokenTokenizer(), [11, 12]) == [0, 11, 12, 2]


def test_task_id_is_allowed_only_as_a_keyed_join_column():
    assert "task_id" in FORBIDDEN_X_COLUMNS
    assert "task_id" not in FORBIDDEN_KEYED_X_COLUMNS
    assert {"category", "source_filename", "label"} <= FORBIDDEN_KEYED_X_COLUMNS


def test_structure_uses_exact_tokenizer_counts_and_chunk_count():
    row = task("t1", " ".join(["describe"] * 300), function=[{
        "name": "lookup", "description": "find a value",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "enum": [1, 2]},
        }, "required": ["query"]},
    }])
    features, instruction, schemas = extract_structure(
        row, WhitespaceTokenizer(), max_positions=128, special_tokens=2
    )
    assert features["instruction_encoder_content_token_count"] == len(instruction.split())
    assert features["instruction_encoder_input_token_count"] > features["instruction_encoder_content_token_count"]
    assert features["instruction_encoder_chunk_count"] > 1
    assert features["tool_schema_encoder_content_token_count"] > 0
    assert features["tool_encoder_chunk_count"] == len(schemas)
    assert features["required_top_level_parameter_count"] == 1
    assert features["schema_enum_definition_count"] == 1


def test_near_duplicate_audit_groups_but_does_not_drop_exact_duplicates(tmp_path):
    schema = [{"name": "weather", "description": "get weather", "parameters": {}}]
    rows = [
        task("a1", "Find the weather for Jakarta today, please.", schema),
        task("b1", "Find the weather for Jakarta today, please.", schema, "live_irrelevance"),
        task("c1", "Compute 381 times 922 and return the exact product.", []),
    ]
    summary, groups = near_duplicate_audit(rows, tmp_path)
    pairs = pd.read_csv(tmp_path / "near_duplicate_pairs.csv")
    assert summary["rows_removed"] == 0
    assert summary["exact_duplicate_group_count"] == 1
    assert len(pairs) >= 1
    assert set(groups.task_id) == {"a1", "b1"}
    assert groups.set_index("task_id").loc["a1", "leakage_group_id"] == groups.set_index("task_id").loc["b1", "leakage_group_id"]


def test_raw_loader_rejects_fields_outside_pre_execution_inputs(tmp_path):
    for category in CATEGORIES:
        records = []
        if category == "simple_python":
            records.append({
                "id": "safe1",
                "question": [[{"role": "user", "content": "hello"}]],
                "function": [],
            })
        if category == "simple_java":
            records.append({
                "id": "unsafe1",
                "question": [[{"role": "user", "content": "hello"}]],
                "function": [],
                "answer": "must never enter features",
            })
        (tmp_path / f"BFCL_v4_{category}.json").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
    rows, audit, _ = load_dataset(tmp_path)
    assert [row["task_id"] for row in rows] == ["safe1"]
    assert len(audit["issues"]) == 1
    assert "answer" not in rows[0]["task"]
