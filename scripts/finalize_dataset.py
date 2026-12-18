"""Build and validate CARE Phase 1's input-only BFCL V4 feature dataset."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Make the repository's src-layout package available when invoked as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feature_extraction.core import task_text, tools_for, validate_task, tool_text
from feature_extraction.pipeline import (
    SOURCE_COMMIT,
    SOURCE_DIR,
    SOURCE_REPO,
    CATEGORIES,
)

EXPECTED_TOTAL = 3641
EXPECTED_CATEGORY_COUNTS = {
    "simple_python": 400, "simple_java": 100, "simple_javascript": 50,
    "multiple": 200, "parallel": 200, "parallel_multiple": 200,
    "live_simple": 258, "live_multiple": 1053, "live_parallel": 16,
    "live_parallel_multiple": 24, "irrelevance": 240,
    "live_irrelevance": 884, "live_relevance": 16,
}

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "0a1c1d9ee03224db176563ffcfbc3bbc38f35266"
BASELINE_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BASELINE_MAX_TOKENS = 128
NEAR_PROMPT_THRESHOLD = 0.95
NEAR_INPUT_THRESHOLD = 0.93
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
NUMBER_RE = re.compile(r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w)")
ALIASES = {
    "str": "string", "string": "string", "integer": "integer", "int": "integer",
    "number": "number", "float": "number", "double": "number", "decimal": "number",
    "bool": "boolean", "boolean": "boolean", "array": "array",
    "object": "object", "dict": "object", "hashmap": "object", "map": "object",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_fingerprint(task: dict) -> str:
    payload = {"question": task.get("question"), "function": task.get("function")}
    packed = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(packed.encode("utf-8"))


def normalized_text(text: str) -> str:
    return " ".join(text.casefold().split())


def walk_schema(value: Any, depth: int = 0):
    if not isinstance(value, dict):
        return
    yield depth, value
    properties = value.get("properties")
    if isinstance(properties, dict):
        for child in properties.values():
            yield from walk_schema(child, depth + 1)
    for key in ("items", "additionalProperties"):
        if isinstance(value.get(key), dict):
            yield from walk_schema(value[key], depth + 1)
    for key in ("oneOf", "anyOf", "allOf"):
        children = value.get(key)
        if isinstance(children, list):
            for child in children:
                yield from walk_schema(child, depth + 1)


def plan_token_chunks(token_ids: list[int], max_positions: int,
                      special_tokens: int, overlap: int = 64):
    """Return complete token spans with bounded model inputs and no dropped token."""
    payload = max_positions - special_tokens
    if payload < 1 or overlap < 0 or overlap >= payload:
        raise ValueError("invalid chunk dimensions")
    if not token_ids:
        return [([], 1)]
    step = payload - overlap
    result, previous_end = [], 0
    for start in range(0, len(token_ids), step):
        end = min(len(token_ids), start + payload)
        ids = token_ids[start:end]
        weight = end - max(start, previous_end)
        if weight > 0:
            result.append((ids, weight))
        previous_end = max(previous_end, end)
        if end == len(token_ids):
            break
    if sum(weight for _, weight in result) != len(token_ids):
        raise AssertionError("chunk plan failed to cover every source token once")
    return result


def build_model_input_ids(tokenizer, content_ids: list[int]) -> list[int]:
    """Wrap token IDs with this model's required special tokens across HF APIs."""
    builder = getattr(tokenizer, "build_inputs_with_special_tokens", None)
    if callable(builder):
        return builder(content_ids)
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if cls_id is not None and sep_id is not None:
        # XLM-R / multilingual E5 uses <s> content </s> (two special tokens).
        return [int(cls_id), *content_ids, int(sep_id)]
    prepare = getattr(tokenizer, "prepare_for_model", None)
    if callable(prepare):
        prepared = prepare(
            content_ids, add_special_tokens=True, truncation=False,
            return_attention_mask=False, return_token_type_ids=False,
        )
        return list(prepared["input_ids"])
    raise ValueError("tokenizer has no supported model-input special-token API")


def load_dataset(raw_dir: Path):
    rows, counts, issues = [], {}, []
    ids, fingerprints = set(), collections.defaultdict(list)
    raw_key_counts = collections.Counter()
    inventory = []
    for category in CATEGORIES:
        filename = f"BFCL_v4_{category}.json"
        source = raw_dir / filename
        data = source.read_bytes()
        inventory.append({
            "category": category, "filename": filename,
            "source_url": (
                f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/"
                f"{SOURCE_DIR}/{filename}"
            ),
            "sha256": sha256_bytes(data), "size_bytes": len(data),
            "line_count": len(data.splitlines()),
        })
        count = 0
        for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
            try:
                raw_task = json.loads(line)
                if not isinstance(raw_task, dict):
                    raise ValueError("record must be a JSON object")
                raw_key_counts.update(raw_task.keys())
                unexpected_fields = set(raw_task) - {"id", "question", "function"}
                if unexpected_fields:
                    raise ValueError(
                        "unexpected benchmark fields; refusing to ingest possible labels: "
                        + ", ".join(sorted(unexpected_fields))
                    )
                task = {key: raw_task[key] for key in ("id", "question", "function")}
                validate_task(task)
                task_id = task["id"]
                if task_id in ids:
                    issues.append(f"duplicate task_id {task_id} in {filename}:{line_number}")
                ids.add(task_id)
                fingerprints[canonical_fingerprint(task)].append(task_id)
                rows.append({"task_id": task_id, "category": category, "task": task})
                count += 1
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
                issues.append(f"{filename}:{line_number}: {type(exc).__name__}: {exc}")
        counts[category] = count
    exact_groups = [sorted(group) for group in fingerprints.values() if len(group) > 1]
    exact_groups.sort()
    audit = {
        "task_count": len(rows), "unique_task_ids": len(ids), "counts": counts,
        "issues": issues, "exact_duplicate_groups": exact_groups,
        "raw_field_frequency": dict(raw_key_counts),
        "fields_used_for_features": ["question", "function"],
        "fields_used_for_linkage_only": ["id"],
        "post_execution_or_answer_fields_loaded": False,
        "near_duplicate_status": "pending input-only near-duplicate analysis",
    }
    return rows, audit, inventory


def detect_language(text: str) -> str:
    if len(text.strip()) < 8:
        return "und"
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        return detect(text)
    except Exception:
        return "und"


def extract_structure(row: dict, tokenizer, max_positions: int,
                      special_tokens: int) -> tuple[dict, str, list[str]]:
    task = row["task"]
    instruction = task_text(task)
    tools = tools_for(task)
    instruction_with_prefix = "query: " + instruction
    instruction_ids = tokenizer.encode(instruction_with_prefix, add_special_tokens=False)
    instruction_content_ids = tokenizer.encode(instruction, add_special_tokens=False)
    schema_strings = [tool_text(tool) for tool in tools]
    schema_content_token_counts = [
        len(tokenizer.encode(text, add_special_tokens=False)) for text in schema_strings
    ]
    tool_token_counts = [
        len(tokenizer.encode("passage: " + text, add_special_tokens=False))
        for text in schema_strings
    ]

    top_counts, descriptions = [], []
    top_types = collections.Counter()
    schema_depths, schema_node_count, nested_props = [], 0, 0
    enum_count, composition_count = 0, 0
    for tool in tools:
        descriptions.append(str(tool.get("description") or ""))
        parameters = tool.get("parameters") or {}
        if not isinstance(parameters, dict):
            parameters = {}
        properties = parameters.get("properties") or {}
        if not isinstance(properties, dict):
            properties = {}
        top_counts.append(len(properties))
        for name, prop in properties.items():
            if isinstance(prop, dict):
                raw_type = str(prop.get("type", "unknown")).casefold()
            else:
                raw_type = "unknown"
            top_types[ALIASES.get(raw_type, "other")] += 1
        for depth, node in walk_schema(parameters):
            schema_depths.append(depth)
            schema_node_count += 1
            node_props = node.get("properties")
            if isinstance(node_props, dict):
                if depth > 0:
                    nested_props += len(node_props)
            if isinstance(node.get("enum"), list):
                enum_count += 1
            composition_count += sum(
                isinstance(node.get(k), list) and bool(node.get(k))
                for k in ("oneOf", "anyOf", "allOf")
            )

    total_parameters = sum(top_counts)
    required_parameters = 0
    for tool in tools:
        params = tool.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        props = props if isinstance(props, dict) else {}
        required_parameters += len(set((params.get("required") or [])).intersection(props))
    tool_description_chars = sum(len(x) for x in descriptions)
    schema_canonical = json.dumps(
        tools, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    features = {
        "instruction_character_count": len(instruction),
        "instruction_word_count": len(WORD_RE.findall(instruction.casefold())),
        "instruction_encoder_content_token_count": len(instruction_content_ids),
        "instruction_encoder_input_token_count": len(instruction_ids),
        "instruction_encoder_chunk_count": max(
            1, len(plan_token_chunks(instruction_ids, max_positions, special_tokens))
        ),
        "instruction_sentence_count": len([
            x for x in re.split(r"[.!?。！？]+", instruction) if x.strip()
        ]),
        "instruction_numeric_value_count": len(NUMBER_RE.findall(instruction)),
        "instruction_question_mark_count": instruction.count("?") + instruction.count("？"),
        "instruction_lexical_diversity": (
            len(set(WORD_RE.findall(instruction.casefold())))
            / max(1, len(WORD_RE.findall(instruction.casefold())))
        ),
        "instruction_language": detect_language(instruction),
        "available_tool_count": len(tools),
        "total_top_level_parameter_count": total_parameters,
        "required_top_level_parameter_count": required_parameters,
        "max_parameters_per_tool": max(top_counts, default=0),
        "unique_top_level_parameter_type_count": len(top_types),
        "top_level_array_parameter_count": top_types["array"],
        "top_level_object_parameter_count": top_types["object"],
        "top_level_string_parameter_count": top_types["string"],
        "top_level_integer_parameter_count": top_types["integer"],
        "top_level_number_parameter_count": top_types["number"],
        "top_level_boolean_parameter_count": top_types["boolean"],
        "top_level_other_parameter_count": top_types["other"] + top_types["unknown"],
        "total_tool_description_character_count": tool_description_chars,
        "tool_description_content_token_count": sum(
            len(tokenizer.encode(desc, add_special_tokens=False)) for desc in descriptions
        ),
        "tool_description_encoder_token_count": sum(
            len(tokenizer.encode("passage: " + desc, add_special_tokens=False))
            for desc in descriptions
        ),
        "max_schema_nesting_depth": max(schema_depths, default=0),
        "schema_node_count": schema_node_count,
        "nested_schema_property_count": nested_props,
        "schema_enum_definition_count": enum_count,
        "schema_composition_count": composition_count,
        "tool_schema_character_count": len(schema_canonical),
        "tool_schema_encoder_content_token_count": sum(schema_content_token_counts),
        "tool_schema_encoder_input_token_count": sum(tool_token_counts),
        "max_tool_encoder_input_token_count": max(tool_token_counts, default=0),
        "tool_encoder_chunk_count": sum(
            len(plan_token_chunks(
                tokenizer.encode("passage: " + text, add_special_tokens=False),
                max_positions, special_tokens,
            )) for text in schema_strings
        ),
    }
    return features, instruction, schema_strings


def near_duplicate_audit(rows, output_dir: Path):
    """Find high-overlap input pairs; retain and group rows for future split control."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    instructions = [normalized_text(task_text(r["task"])) for r in rows]
    full_inputs = [
        text + "\n[available tools]\n" + normalized_text(json.dumps(
            r["task"].get("function", []), sort_keys=True, ensure_ascii=False
        ))
        for text, r in zip(instructions, rows)
    ]
    vectorizer_options = dict(
        analyzer="char_wb", ngram_range=(3, 5), min_df=1,
        sublinear_tf=True, dtype=np.float32,
    )
    candidates = {}

    def add_neighbors(texts, threshold, score_index):
        matrix = TfidfVectorizer(**vectorizer_options).fit_transform(texts)
        search = NearestNeighbors(
            radius=(1.0 - threshold) + 1e-7,
            metric="cosine", algorithm="brute", n_jobs=2,
        ).fit(matrix)
        distances, neighbors = search.radius_neighbors(matrix, return_distance=True)
        for i, (row_distances, row_neighbors) in enumerate(zip(distances, neighbors)):
            for distance, j in zip(row_distances, row_neighbors):
                j = int(j)
                if j <= i:
                    continue
                similarity = max(0.0, min(1.0, 1.0 - float(distance)))
                if similarity + 1e-6 < threshold:
                    continue
                entry = candidates.setdefault((i, j), [0.0, 0.0])
                entry[score_index] = similarity

    add_neighbors(instructions, NEAR_PROMPT_THRESHOLD, 0)
    add_neighbors(full_inputs, NEAR_INPUT_THRESHOLD, 1)

    parent = list(range(len(rows)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    pairs = []
    exact_lookup = collections.defaultdict(list)
    for index, row in enumerate(rows):
        exact_lookup[canonical_fingerprint(row["task"])].append(index)
    for members in exact_lookup.values():
        for a in members:
            for b in members:
                if a < b:
                    candidates.setdefault((a, b), [1.0, 1.0])
    for (i, j), (prompt_score, full_score) in sorted(candidates.items()):
        exact = canonical_fingerprint(rows[i]["task"]) == canonical_fingerprint(rows[j]["task"])
        if prompt_score >= NEAR_PROMPT_THRESHOLD or full_score >= NEAR_INPUT_THRESHOLD or exact:
            union(i, j)
            pairs.append({
                "task_id_a": rows[i]["task_id"], "category_a": rows[i]["category"],
                "task_id_b": rows[j]["task_id"], "category_b": rows[j]["category"],
                "prompt_char_tfidf_cosine": round(prompt_score, 6),
                "full_input_char_tfidf_cosine": round(full_score, 6),
                "exact_question_function_match": bool(exact),
                "split_together_recommendation": True,
            })
    roots = collections.defaultdict(list)
    for i in range(len(rows)):
        roots[find(i)].append(i)
    clusters = [sorted(ixs, key=lambda i: rows[i]["task_id"]) for ixs in roots.values() if len(ixs) > 1]
    clusters.sort(key=lambda group: rows[group[0]]["task_id"])
    id_by_index = {}
    for number, group in enumerate(clusters, start=1):
        group_id = f"LEAKAGE_GROUP_{number:04d}"
        for index in group:
            id_by_index[index] = group_id
    pair_frame = pd.DataFrame(pairs, columns=[
        "task_id_a", "category_a", "task_id_b", "category_b",
        "prompt_char_tfidf_cosine", "full_input_char_tfidf_cosine",
        "exact_question_function_match", "split_together_recommendation",
    ])
    exact_member_ids = {
        task_id
        for pair in pairs if pair["exact_question_function_match"]
        for task_id in (pair["task_id_a"], pair["task_id_b"])
    }
    group_rows = []
    for index, group_id in sorted(id_by_index.items()):
        row = rows[index]
        group_rows.append({
            "task_id": row["task_id"], "category": row["category"],
            "leakage_group_id": group_id,
            "exact_duplicate_member": row["task_id"] in exact_member_ids,
        })
    group_frame = pd.DataFrame(group_rows, columns=[
        "task_id", "category", "leakage_group_id", "exact_duplicate_member"
    ])
    pair_frame.to_csv(output_dir / "near_duplicate_pairs.csv", index=False)
    group_frame.to_csv(output_dir / "leakage_groups.csv", index=False)
    return {
        "method": "char_wb TF-IDF cosine on normalized question and full input (question + available tool schemas)",
        "prompt_similarity_threshold": NEAR_PROMPT_THRESHOLD,
        "full_input_similarity_threshold": NEAR_INPUT_THRESHOLD,
        "candidate_pair_count": len(pairs),
        "leakage_group_count": len(clusters),
        "tasks_in_leakage_groups": int(len(group_rows)),
        "exact_duplicate_group_count": sum(
            any(p["exact_question_function_match"] and p["task_id_a"] in
                [rows[i]["task_id"] for i in group] for p in pairs)
            for group in clusters
        ),
        "rows_removed": 0,
        "interpretation": (
            "Similarity groups are conservative split-control candidates, not labels or proof of leakage. "
            "Keep every task; keep each group in one split in later evaluation and manually review borderline pairs."
        ),
    }, group_frame


def encode_items(items: dict, tokenizer, model, device: str, batch_size: int = 32):
    import torch
    max_positions = min(
        int(model.config.max_position_embeddings), int(tokenizer.model_max_length)
    )
    special_count = int(tokenizer.num_special_tokens_to_add(pair=False))
    chunk_inputs, chunk_map = [], []
    for key, text in items.items():
        prefix = "query: " if key[0] == "query" else "passage: "
        ids = tokenizer.encode(prefix + text, add_special_tokens=False)
        chunks = plan_token_chunks(ids, max_positions, special_count)
        for chunk_ids, weight in chunks:
            seq = build_model_input_ids(tokenizer, chunk_ids)
            if len(seq) > max_positions:
                raise ValueError("planned embedding input exceeds model position limit")
            chunk_inputs.append(seq)
            chunk_map.append((key, weight))
    accum, total_weights = {}, collections.Counter()
    model.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(chunk_inputs), batch_size):
            sequences = chunk_inputs[start:start + batch_size]
            batch = tokenizer.pad(
                {"input_ids": sequences}, padding=True, return_tensors="pt"
            )
            batch = {name: value.to(device) for name, value in batch.items()}
            output = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(output.dtype)
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            for vector, (key, weight) in zip(pooled, chunk_map[start:start + batch_size]):
                if key not in accum:
                    accum[key] = np.zeros(vector.shape, dtype=np.float64)
                accum[key] += vector.astype(np.float64) * weight
                total_weights[key] += weight
    encoded = {}
    for key, vector in accum.items():
        vector /= max(1, total_weights[key])
        norm = np.linalg.norm(vector)
        if not math.isfinite(float(norm)) or norm == 0:
            raise ValueError(f"invalid pooled embedding for {key[0]} item")
        encoded[key] = (vector / norm).astype(np.float32)
    return encoded, {
        "unique_text_item_count": len(items),
        "encoded_chunk_count": len(chunk_inputs),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "chunks_per_second": round(len(chunk_inputs) / max(1e-9, time.perf_counter() - started), 3),
        "all_unique_items_encoded": len(encoded) == len(items),
        "truncated_source_tokens": 0,
    }


def token_percentiles(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    p = np.percentile(np.asarray(values, dtype=np.float64), [50, 90, 95, 99])
    return {
        "count": len(values), "min": int(min(values)),
        "p50": float(p[0]), "p90": float(p[1]), "p95": float(p[2]),
        "p99": float(p[3]), "max": int(max(values)),
    }


def run(root: Path, batch_size: int = 32):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer

    started = time.perf_counter()
    root = Path(root)
    raw_dir = root / "datasets/raw/bfcl_v4"
    processed_dir = root / "datasets/processed"
    metadata_dir = root / "datasets/metadata"
    reports_dir = root / "reports"
    for directory in (raw_dir, processed_dir, metadata_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)
    import requests
    for category in CATEGORIES:
        filename = f"BFCL_v4_{category}.json"
        path = raw_dir / filename
        if not path.exists():
            url = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{SOURCE_DIR}/{filename}"
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
    rows, audit, inventory = load_dataset(raw_dir)
    if audit["issues"]:
        raise ValueError(f"raw data audit failed: {audit['issues'][:3]}")
    if len(rows) != EXPECTED_TOTAL or audit["counts"] != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(
            f"pinned dataset counts changed: total={len(rows)}, counts={audit['counts']}"
        )
    if audit["unique_task_ids"] != EXPECTED_TOTAL:
        raise ValueError("task IDs are not globally unique")
    baseline_path = root / "baselines/v01_baseline_profile.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_hashes = {item["filename"]: item["sha256"] for item in inventory}
    if baseline_hashes != baseline["source_files"]:
        raise ValueError("pinned source files differ from the v0.1 baseline inputs")
    ordered_ids_hash = sha256_bytes(
        ("\n".join(row["task_id"] for row in rows) + "\n").encode("utf-8")
    )
    if ordered_ids_hash != baseline["ordered_task_id_sha256"]:
        raise ValueError("task IDs/order differ from the audited v0.1 baseline")
    extracted_exact_groups = {
        tuple(sorted(group)) for group in audit["exact_duplicate_groups"]
    }
    baseline_exact_groups = {
        tuple(sorted(group)) for group in baseline["exact_duplicate_task_groups"]
    }
    if extracted_exact_groups != baseline_exact_groups:
        raise ValueError("exact-duplicate audit differs from the v0.1 source baseline")

    model_info = HfApi().model_info(MODEL_ID, revision=MODEL_REVISION)
    if model_info.sha != MODEL_REVISION:
        raise ValueError("Hugging Face model revision did not resolve to the pinned SHA")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_fast=True, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_safetensors=True, trust_remote_code=False
    )
    config_position_limit = int(model.config.max_position_embeddings)
    max_positions = min(config_position_limit, int(tokenizer.model_max_length))
    embedding_dim = int(model.config.hidden_size)
    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    if max_positions != 512 or embedding_dim != 384:
        raise ValueError(f"unexpected pinned model dimensions: {max_positions=} {embedding_dim=}")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    structure_rows, instructions, tool_lists = [], [], []
    text_items = {}
    language_counts = collections.Counter()
    all_e5_lengths = []
    for row in rows:
        features, instruction, schemas = extract_structure(
            row, tokenizer, max_positions, special_tokens
        )
        language_counts[features["instruction_language"]] += 1
        structure_rows.append({"task_id": row["task_id"], **features})
        instructions.append(instruction)
        tool_lists.append(schemas)
        text_items.setdefault(("query", instruction), instruction)
        for schema in schemas:
            text_items.setdefault(("passage", schema), schema)
        instruction_len = len(tokenizer.encode("query: " + instruction, add_special_tokens=False))
        all_e5_lengths.append(instruction_len)
        all_e5_lengths.extend([
            len(tokenizer.encode("passage: " + schema, add_special_tokens=False))
            for schema in schemas
        ])

    near_summary, leakage_groups = near_duplicate_audit(rows, reports_dir)
    device_name = (
        torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "CPU"
    )
    encoded, encoding_report = encode_items(
        text_items, tokenizer, model, device=device, batch_size=batch_size
    )
    model_config = {
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "tokenizer_class": tokenizer.__class__.__name__,
        "embedding_dimensions": embedding_dim,
        "config_max_position_embeddings": config_position_limit,
        "maximum_model_input_tokens_including_special_tokens": max_positions,
        "special_tokens_per_input": special_tokens,
        "payload_token_limit_per_chunk": max_positions - special_tokens,
        "chunk_overlap_tokens": 64, "query_prefix": "query: ",
        "tool_prefix": "passage: ", "device": device, "device_name": device_name,
    }
    structural = pd.DataFrame(structure_rows)
    metadata = pd.DataFrame([
        {"row_index": index, "task_id": row["task_id"], "category": row["category"],
         "source_filename": f"BFCL_v4_{row['category']}.json"}
        for index, row in enumerate(rows)
    ])
    if leakage_groups.empty:
        metadata["leakage_group_id"] = None
    else:
        metadata = metadata.merge(
            leakage_groups[["task_id", "leakage_group_id"]],
            on="task_id", how="left", validate="one_to_one"
        )
    semantic_rows = []
    for row, instruction, schemas in zip(rows, instructions, tool_lists):
        instruction_vec = encoded[("query", instruction)]
        tool_vecs = np.stack([encoded[("passage", schema)] for schema in schemas]) \
            if schemas else np.empty((0, embedding_dim), dtype=np.float32)
        if len(tool_vecs):
            pooled = tool_vecs.mean(axis=0)
            pooled /= max(float(np.linalg.norm(pooled)), 1e-12)
            similarities = tool_vecs @ instruction_vec
            mean_sim, max_sim, std_sim = (
                float(similarities.mean()), float(similarities.max()),
                float(similarities.std()),
            )
        else:
            pooled = np.zeros(embedding_dim, dtype=np.float32)
            mean_sim = max_sim = std_sim = np.nan
        semantic_rows.append({
            "task_id": row["task_id"],
            "instruction_embedding": instruction_vec.tolist(),
            "tool_embedding": pooled.tolist(),
            "mean_instruction_tool_similarity": mean_sim,
            "max_instruction_tool_similarity": max_sim,
            "std_instruction_tool_similarity": std_sim,
        })
    semantic = pd.DataFrame(semantic_rows)
    if structural.task_id.duplicated().any() or semantic.task_id.duplicated().any():
        raise ValueError("duplicate task IDs in extracted feature tables")
    combined = structural.merge(semantic, on="task_id", validate="one_to_one", how="inner")
    if len(combined) != EXPECTED_TOTAL:
        raise ValueError("structural-semantic fusion lost rows")

    structural_feature_names = list(structural.columns.drop("task_id"))
    semantic_feature_names = [
        "instruction_embedding", "tool_embedding",
        "mean_instruction_tool_similarity", "max_instruction_tool_similarity",
        "std_instruction_tool_similarity",
    ]
    structural_numeric = structural.select_dtypes(include="number")
    constant_features = [
        column for column in structural_feature_names
        if structural[column].nunique(dropna=False) <= 1
    ]
    constant_features.extend(
        column for column in semantic_feature_names[2:]
        if semantic[column].nunique(dropna=False) <= 1
    )
    exact_dup_features = []
    for i, left in enumerate(structural_feature_names):
        for right in structural_feature_names[i + 1:]:
            if structural[left].equals(structural[right]):
                exact_dup_features.append([left, right])
    if exact_dup_features:
        raise ValueError(f"exact duplicate structural features remain: {exact_dup_features}")
    predictor_columns = [
        name for name in structural_feature_names if name not in constant_features
    ] + [name for name in semantic_feature_names if name not in constant_features]
    semantic_feature_names = [name for name in semantic_feature_names if name not in constant_features]
    feature_matrix = combined[predictor_columns].copy()
    combined_x = combined[["task_id", *predictor_columns]].copy()

    # Metadata stays separate; combined_features adds only the linkage key to X.
    metadata.to_parquet(processed_dir / "task_metadata.parquet", index=False)
    structural.to_parquet(processed_dir / "structural_features.parquet", index=False)
    semantic.to_parquet(processed_dir / "semantic_features.parquet", index=False)
    combined_x.to_parquet(processed_dir / "combined_features.parquet", index=False)
    feature_matrix.to_parquet(processed_dir / "feature_matrix.parquet", index=False)
    structural.to_csv(processed_dir / "structural_features.csv", index=False)

    # Re-read serialized files to validate the actual deliverables, not in-memory frames.
    read_structural = pd.read_parquet(processed_dir / "structural_features.parquet")
    read_semantic = pd.read_parquet(processed_dir / "semantic_features.parquet")
    read_combined = pd.read_parquet(processed_dir / "combined_features.parquet")
    read_matrix = pd.read_parquet(processed_dir / "feature_matrix.parquet")
    read_metadata = pd.read_parquet(processed_dir / "task_metadata.parquet")
    expected_ids = set(metadata.task_id)
    for name, frame in (("structural", read_structural), ("semantic", read_semantic),
                        ("combined", read_combined), ("metadata", read_metadata)):
        if frame.task_id.duplicated().any() or set(frame.task_id) != expected_ids:
            raise ValueError(f"{name} dataset task IDs do not match")
    if read_metadata.row_index.tolist() != list(range(EXPECTED_TOTAL)):
        raise ValueError("metadata row order is not stable")
    if list(read_matrix.columns) != predictor_columns:
        raise ValueError("serialized feature matrix columns differ from manifest candidate X")
    if read_matrix.shape[0] != EXPECTED_TOTAL:
        raise ValueError("serialized X row count mismatch")
    expected_similarity_missing = int((structural.available_tool_count == 0).sum())
    similarity_columns = [
        "mean_instruction_tool_similarity", "max_instruction_tool_similarity",
        "std_instruction_tool_similarity",
    ]
    missing_by_similarity = read_matrix[similarity_columns].isna().sum()
    if not (missing_by_similarity == expected_similarity_missing).all():
        raise ValueError("semantic similarity missingness is not explained by zero-tool tasks")
    if int(read_matrix.isna().sum().sum()) != expected_similarity_missing * 3:
        raise ValueError("X contains missing values beyond no-tool similarities")
    numeric = read_matrix.select_dtypes(include="number")
    if not np.isfinite(numeric.fillna(0).to_numpy(dtype=np.float64)).all():
        raise ValueError("X contains infinite numeric values")
    structural_numeric = read_structural.select_dtypes(include="number")
    if structural_numeric.isna().any().any() or not np.isfinite(structural_numeric.to_numpy()).all():
        raise ValueError("structural dataset contains missing or non-finite values")
    instruction_norms = np.array([np.linalg.norm(v) for v in read_semantic.instruction_embedding])
    tool_norms = np.array([np.linalg.norm(v) for v in read_semantic.tool_embedding])
    tool_present = read_structural.available_tool_count.to_numpy() > 0
    if not np.allclose(instruction_norms, 1.0, atol=1e-4):
        raise ValueError("instruction embeddings are not unit normalized")
    if not np.allclose(tool_norms[tool_present], 1.0, atol=1e-4):
        raise ValueError("available-tool embeddings are not unit normalized")
    if np.any(tool_norms[~tool_present] != 0):
        raise ValueError("zero-tool rows must use a zero pooled tool embedding")
    forbidden = {"task_id", "category", "source_filename", "leakage_group_id", "row_index"}
    if forbidden.intersection(read_matrix.columns):
        raise ValueError("metadata or linkage fields must not be included in X")
    if not encoding_report["all_unique_items_encoded"] or encoding_report["truncated_source_tokens"] != 0:
        raise ValueError("semantic extraction did not cover all unique input tokens")
    for feature in ("total_top_level_parameter_count", "required_top_level_parameter_count"):
        if feature not in read_matrix:
            raise ValueError(f"required structural feature missing: {feature}")
    corr = numeric_structural.corr()
    high_corr = []
    for i, left in enumerate(corr.columns):
        for right in corr.columns[i + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value) and abs(value) >= 0.95:
                high_corr.append({"feature_a": left, "feature_b": right, "pearson_r": float(value)})
    sim_cols = [
        "mean_instruction_tool_similarity", "max_instruction_tool_similarity",
        "std_instruction_tool_similarity",
    ]
    semantic_similarity_summary = read_semantic[sim_cols].describe(
        percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]
    ).to_dict()
    vector_report = {}
    for name, column, norms in (
        ("instruction", "instruction_embedding", instruction_norms),
        ("tool", "tool_embedding", tool_norms[tool_present]),
    ):
        array = np.stack(read_semantic[column].to_list())
        vector_report[name] = {
            "shape": list(array.shape),
            "dimension": int(array.shape[1]),
            "norm_min": float(norms.min()) if len(norms) else None,
            "norm_mean": float(norms.mean()) if len(norms) else None,
            "norm_max": float(norms.max()) if len(norms) else None,
            "dimension_constant_count": int((array.std(axis=0) == 0).sum()),
            "per_dimension_std_min": float(array.std(axis=0).min()),
        }

    # Truncation comparison uses exact model tokenizers; final extraction chunks
    # token IDs, while v0.1 used sentence-transformers' 128-token default.
    baseline_revision = HfApi().model_info(BASELINE_MODEL_ID).sha
    baseline_tokenizer = AutoTokenizer.from_pretrained(
        BASELINE_MODEL_ID, revision=baseline_revision, use_fast=True,
        trust_remote_code=False,
    )
    baseline_instr_lengths, baseline_tool_lengths = [], []
    for instruction, schemas in zip(instructions, tool_lists):
        baseline_instr_lengths.append(len(baseline_tokenizer.encode(
            instruction, add_special_tokens=True
        )))
        baseline_tool_lengths.extend(
            len(baseline_tokenizer.encode(schema, add_special_tokens=True))
            for schema in schemas
        )
    payload_limit = max_positions - special_tokens
    baseline_truncation = {
        "reference_model_id": BASELINE_MODEL_ID,
        "reference_tokenizer_revision_resolved_at_audit_time": baseline_revision,
        "legacy_context_limit_including_special_tokens": BASELINE_MAX_TOKENS,
        "final_model_id": MODEL_ID, "final_model_revision": MODEL_REVISION,
        "final_context_limit_including_special_tokens": max_positions,
        "instruction_lengths_legacy_tokenizer": token_percentiles(baseline_instr_lengths),
        "tool_schema_lengths_legacy_tokenizer": token_percentiles(baseline_tool_lengths),
        "legacy_instructions_over_context_limit": int(sum(
            length > BASELINE_MAX_TOKENS for length in baseline_instr_lengths
        )),
        "legacy_tool_schemas_over_context_limit": int(sum(
            length > BASELINE_MAX_TOKENS for length in baseline_tool_lengths
        )),
        "final_query_and_tool_item_token_lengths": token_percentiles(all_e5_lengths),
        "final_items_exceeding_single_window_before_chunking": int(sum(
            length > payload_limit for length in all_e5_lengths
        )),
        "final_items_actually_truncated": 0,
        "final_chunking_preserves_all_token_ids": True,
        "chunks_used": encoding_report["encoded_chunk_count"],
        "note": (
            "Legacy truncation is counterfactual: v0.1 did not record its tokenizer revision. "
            "The audit resolves the then-current baseline tokenizer revision and does not claim "
            "to reconstruct the exact v0.1 tokenizer snapshot."
        ),
    }
    package_versions = {}
    for package in ("numpy", "pandas", "pyarrow", "torch", "transformers",
                    "huggingface_hub", "scikit-learn", "langdetect"):
        try:
            from importlib.metadata import version
            package_versions[package] = version(package)
        except Exception:
            package_versions[package] = "unknown"
    dataset_files = [
        "datasets/processed/structural_features.parquet",
        "datasets/processed/structural_features.csv",
        "datasets/processed/semantic_features.parquet",
        "datasets/processed/combined_features.parquet",
        "datasets/processed/feature_matrix.parquet",
        "datasets/processed/task_metadata.parquet",
    ]
    artifact_files = []
    for relative_path in dataset_files:
        output_path = root / relative_path
        output_bytes = output_path.read_bytes()
        artifact_files.append({
            "path": relative_path,
            "sha256": sha256_bytes(output_bytes),
            "size_bytes": len(output_bytes),
        })
    manifest = {
        "dataset_name": "CARE Phase 1 BFCL V4 final input feature matrix",
        "dataset_version": "1.0.0",
        "source_repository": SOURCE_REPO, "source_commit": SOURCE_COMMIT,
        "source_format": "JSON Lines",
        "source_files": inventory,
        "task_count": len(rows), "unique_task_ids": audit["unique_task_ids"],
        "category_counts": audit["counts"],
        "ordered_task_id_sha256": ordered_ids_hash,
        "raw_input_fields_allowed": ["id", "question", "function"],
        "predictive_feature_columns": predictor_columns,
        "constant_features_excluded_from_X": constant_features,
        "exact_duplicate_features_remaining_in_X": exact_dup_features,
        "metadata_columns_excluded_from_X": ["task_id", "row_index", "category", "source_filename", "leakage_group_id"],
        "model": model_config,
        "baseline_v0_1": {
            "profile_file": "baselines/v01_baseline_profile.json",
            "artifact_sha256": baseline["artifact"]["sha256"],
            "same_source_file_hashes": True,
            "same_task_ids_and_order": True,
            "known_issues_reviewed": baseline["known_feature_issues"],
        },
        "legacy_embedding_baseline": {
            "model_id": BASELINE_MODEL_ID,
            "max_sequence_length": BASELINE_MAX_TOKENS,
            "revision_status": "not captured by v0.1; current tokenizer SHA recorded in truncation audit",
        },
        "feature_tables": {
            "structural_features.parquet": list(read_structural.columns),
            "semantic_features.parquet": list(read_semantic.columns),
            "combined_features.parquet": list(read_combined.columns),
            "feature_matrix.parquet": list(read_matrix.columns),
            "task_metadata.parquet": list(read_metadata.columns),
        },
        "artifact_files": artifact_files,
        "acceptance_criteria": {
            "pinned_v0_1_source_and_task_identity_match": True,
            "all_expected_rows_and_categories_present": True,
            "embedding_model_revision_pinned_and_verified": model_info.sha == MODEL_REVISION,
            "all_token_ids_embedded_without_truncation": encoding_report["truncated_source_tokens"] == 0,
            "near_duplicate_audit_complete_and_rows_retained": near_summary["rows_removed"] == 0,
            "metadata_excluded_from_feature_matrix": not forbidden.intersection(read_matrix.columns),
            "independent_matrix_validation": "pending separate validator",
        },
        "language_distribution": dict(sorted(language_counts.items())),
        "training_or_execution_labels_loaded": False,
        "candidate_model_execution_performed": False,
        "supervised_training_performed": False,
        "pca_performed": False,
        "routing_optimization_performed": False,
        "software_versions": package_versions,
    }
    (metadata_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    baseline_comparison = {
        "baseline_id": baseline["baseline_id"],
        "baseline_artifact_sha256": baseline["artifact"]["sha256"],
        "same_source_files": True,
        "same_task_count": len(rows) == baseline["task_count"],
        "same_ordered_task_ids": ordered_ids_hash == baseline["ordered_task_id_sha256"],
        "baseline_table_shapes": baseline["table_shapes"],
        "final_table_shapes": {
            "structural_features.parquet": list(read_structural.shape),
            "semantic_features.parquet": list(read_semantic.shape),
            "combined_features.parquet": list(read_combined.shape),
            "feature_matrix.parquet": list(read_matrix.shape),
        },
        "baseline_feature_issues": baseline["known_feature_issues"],
        "resolved_in_final": [
            "removed exact duplicate word-count proxy",
            "removed category and source filename from X",
            "removed deterministic optional/average/ratio parameter aliases",
            "pinned a multilingual embedding revision and recorded model/tokenizer metadata",
            "measured legacy 128-token truncation risk with a transparently resolved tokenizer revision",
            "added complete token chunk coverage and near-duplicate split-control audits",
        ],
        "limitations_preserved": baseline["limitations"],
    }
    (reports_dir / "baseline_v01_comparison.json").write_text(
        json.dumps(baseline_comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "baseline_v01_comparison.md").write_text(
        "# v0.1 baseline comparison\n\n"
        f"- Baseline artifact SHA-256: `{baseline['artifact']['sha256']}`\n"
        f"- Source file hashes match: yes ({len(inventory)} pinned files)\n"
        f"- Ordered task IDs match: yes ({len(rows)} tasks)\n"
        f"- Baseline feature matrix: `{baseline['table_shapes']['combined_features.parquet']}`\n"
        f"- Final keyed feature matrix: `{list(read_combined.shape)}`\n"
        f"- Final X: `{list(read_matrix.shape)}`\n\n"
        "The baseline used an unpinned MiniLM model revision with a 128-token limit. Its tokenizer revision and actual truncation count were not recorded. The new audit measures the baseline tokenizer currently resolved at run time and clearly treats that as a counterfactual, not a reconstruction of v0.1.\n\n"
        "The final data keep the same pinned source files and task order. The baseline's exact duplicate token proxy, derived parameter aliases, category leakage into the combined feature table, and missing duplicate audit are addressed.\n",
        encoding="utf-8",
    )
    audit["near_duplicate_status"] = "completed; grouped conservatively for future leakage-safe splitting"
    audit["near_duplicate_summary"] = near_summary
    audit["language_distribution"] = dict(sorted(language_counts.items()))
    (reports_dir / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "truncation_audit.json").write_text(
        json.dumps(baseline_truncation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    actual_similarity_missing = int(read_semantic["mean_instruction_tool_similarity"].isna().sum())
    matrix_report = {
        "status": "passed",
        "task_count": len(read_matrix), "unique_task_ids": int(read_metadata.task_id.nunique()),
        "feature_matrix_shape": list(read_matrix.shape),
        "serialized_tables_checked": ["structural", "semantic", "combined", "feature_matrix", "metadata"],
        "same_task_id_set_across_tables": True,
        "numeric_nonfinite_count": 0,
        "structural_missing_count": 0,
        "expected_semantic_missing_values": expected_similarity_missing * 3,
        "observed_semantic_missing_values": actual_similarity_missing * 3,
        "instruction_embeddings_unit_norm": True,
        "available_tool_embeddings_unit_norm": True,
        "zero_tool_embedding_norm": 0.0,
        "task_category_or_filename_in_X": False,
        "leakage_group_rows_retained": True,
        "semantic_input_tokens_dropped": 0,
        "labels_or_post_execution_fields_loaded": False,
        "independent_matrix_validation": "pending separate validator",
    }
    (reports_dir / "matrix_validation.json").write_text(
        json.dumps(matrix_report, indent=2), encoding="utf-8"
    )
    analysis = {
        "structural_feature_count": len(structural_feature_names),
        "semantic_feature_count": len(semantic_feature_names),
        "predictor_feature_count": len(predictor_columns),
        "constant_features_excluded_from_X": constant_features,
        "metadata_is_separate": True,
        "constant_structural_features": constant_features,
        "exact_duplicate_feature_pairs": exact_dup_features,
        "structural_pearson_pairs_abs_ge_0_95": high_corr,
        "structural_numeric_summary": numeric_structural.describe().to_dict(),
        "semantic_embedding_summary": vector_report,
        "semantic_similarity_summary": semantic_similarity_summary,
        "language_counts": dict(sorted(language_counts.items())),
        "near_duplicate_summary": near_summary,
        "encoding_runtime": encoding_report,
        "dataset_wall_seconds": round(time.perf_counter() - started, 3),
        "interpretation": (
            "Descriptive feature audit only. Correlation is not a feature selection rule; "
            "later scaling, imputation, or selection must be fitted on the training split."
        ),
    }
    (reports_dir / "feature_analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (reports_dir / "dataset_audit.md").write_text(
        "# Dataset audit\n\n"
        f"- Tasks: {len(rows)}; unique task IDs: {audit['unique_task_ids']}\n"
        f"- Malformed records / duplicate IDs: {len(audit['issues'])}\n"
        f"- Exact duplicate groups: {len(audit['exact_duplicate_groups'])}\n"
        f"- Near-duplicate candidate pairs: {near_summary['candidate_pair_count']}\n"
        f"- Leakage groups retained for future split control: {near_summary['leakage_group_count']}\n"
        "- Ground truth and post-execution output fields loaded: no\n\n"
        "| Category | Count |\n|---|---:|\n"
        + "".join(f"| {key} | {value} |\n" for key, value in audit["counts"].items())
        + "\n## Language detection\n\n"
        + "\n".join(f"- {lang}: {count}" for lang, count in sorted(language_counts.items()))
        + "\n\nNear-duplicate similarity identifies candidate leakage groups; it is not "
        "a semantic ground truth judgment. No records were removed.\n",
        encoding="utf-8",
    )
    (reports_dir / "feature_specification.md").write_text(
        "# CARE Dataset X feature specification\n\n"
        "## Predictor inputs\n\n"
        "Features are computed only from each benchmark task's user question and available "
        "tool/function schemas before model execution. `feature_matrix.parquet` is X; the keyed "
        "`combined_features.parquet` adds `task_id` for joins. Task ID, row index, category, "
        "source filename, and leakage group ID are kept in a separate metadata table and are "
        "not part of X. Constant features are excluded from X, while the complete audited "
        "structural table is retained.\n\n"
        "## Structural features\n\n"
        "Instruction character/word/exact encoder token counts, sentence and numeric heuristics, "
        "question marks, lexical diversity, detected language, available tool count, top-level "
        "parameter counts and types, description lengths, schema depth/node/property/enum/"
        "composition counts, and exact E5 tokenizer token/chunk counts. Derived aliases such as "
        "average parameters per tool, optional parameter count, and required parameter ratio are "
        "excluded to avoid deterministic linear redundancy. Exact duplicate scalar features "
        "are audited and constants are removed from X.\n\n"
        "## Semantic features\n\n"
        f"- Model: {MODEL_ID}\n- Revision: {MODEL_REVISION}\n"
        "- Instruction uses the E5 query prefix; tool documents use the passage prefix. "
        "Inputs longer than one window are tokenized once and embedded as overlapping token "
        "chunks; all source token IDs are covered and no text is silently truncated.\n"
        "- Instruction and pooled available-tool embeddings are L2 normalized. Three cosine "
        "similarity summaries are missing only when no tool is available.\n\n"
        "## Duplicate and leakage audit\n\n"
        "Exact duplicates use canonical question/function JSON fingerprints. Near duplicates "
        "use character n-gram TF-IDF cosine on prompts and on prompt-plus-tools. Candidate "
        "groups are included as future split controls; tasks are retained and no labels are "
        "created.\n\n"
        "## Limits\n\n"
        "Language detection is heuristic. Character-based similarity thresholds create candidates "
        "for future review, not proof of benchmark leakage. Embeddings are candidate semantic "
        "features, not calibrated success probabilities. No candidate LLM was run; no labels, "
        "training, PCA, or routing optimization was performed. Any fitted preprocessing must "
        "be learned on train data only.\n",
        encoding="utf-8",
    )
    return matrix_report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.batch_size), indent=2))
