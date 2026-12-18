"""Download and extract BFCL V4 single-turn pre-routing features."""
import collections, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from .core import extract_structural, task_text, tool_text, validate_task, fingerprint

SOURCE_REPO = "ShishirPatil/gorilla"
SOURCE_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
SOURCE_DIR = "berkeley-function-call-leaderboard/bfcl_eval/data"
CATEGORIES = ("simple_python", "simple_java", "simple_javascript",
              "multiple", "parallel", "parallel_multiple",
              "live_simple", "live_multiple", "live_parallel",
              "live_parallel_multiple", "irrelevance", "live_irrelevance", "live_relevance")

def download_dataset(raw):
    import requests
    raw.mkdir(parents=True, exist_ok=True)
    inventory = []
    for category in CATEGORIES:
        filename = f"BFCL_v4_{category}.json"
        url = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{SOURCE_DIR}/{filename}"
        path = raw / filename
        if not path.exists():
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        data = path.read_bytes()
        inventory.append({"category": category, "filename": filename, "source_url": url,
                          "sha256": hashlib.sha256(data).hexdigest(),
                          "size_bytes": len(data), "line_count": len(data.splitlines())})
    return inventory

def load_and_audit(raw):
    rows, counts, issues, ids = [], {}, [], set()
    duplicates = collections.defaultdict(list)
    for category in CATEGORIES:
        filename = f"BFCL_v4_{category}.json"
        count = 0
        for line_num, line in enumerate((raw/filename).read_text(encoding="utf-8").splitlines(), 1):
            try:
                task = json.loads(line)
                validate_task(task)
                task_id = task["id"]
                if task_id in ids:
                    issues.append(f"duplicate ID {task_id} in {filename}:{line_num}")
                ids.add(task_id)
                duplicates[fingerprint(task)].append(task_id)
                rows.append((category, task))
                count += 1
            except (ValueError, TypeError, KeyError) as exc:
                issues.append(f"malformed {filename}:{line_num}: {exc}")
        counts[category] = count
    return rows, {"task_count": len(rows), "unique_task_ids": len(ids),
                  "counts": counts, "issues": issues,
                  "exact_duplicate_groups": [v for v in duplicates.values() if len(v)>1],
                  "near_duplicate_status": "not assessed",
                  "ground_truth_accessed": False}

def extract_semantic(rows, model_id, batch_size):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_id, trust_remote_code=False)
    instructions = [task_text(task) for _, task in rows]
    tool_lists = [[tool_text(tool) for tool in task.get("function", [])] for _, task in rows]
    texts = list(dict.fromkeys(instructions + [s for group in tool_lists for s in group]))
    embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=True)
    mapping = dict(zip(texts, embeddings))
    output = []
    for (_, task), instruction, tool_docs in zip(rows, instructions, tool_lists):
        instruction_vector = mapping[instruction]
        tool_vectors = np.stack([mapping[t] for t in tool_docs]) if tool_docs else np.empty((0,len(instruction_vector)))
        pooled = tool_vectors.mean(axis=0) if len(tool_vectors) else np.zeros(len(instruction_vector))
        if len(tool_vectors):
            pooled /= np.linalg.norm(pooled) + 1e-12
        sims = tool_vectors @ instruction_vector if len(tool_vectors) else np.array([])
        output.append({
            "task_id": task["id"],
            "instruction_embedding": instruction_vector.tolist(),
            "tool_embedding": pooled.tolist(),
            "mean_instruction_tool_similarity": float(sims.mean()) if len(sims) else None,
            "max_instruction_tool_similarity": float(sims.max()) if len(sims) else None,
            "std_instruction_tool_similarity": float(sims.std()) if len(sims) else None,
            "embedding_model": model_id
        })
    return pd.DataFrame(output)

def run(root, model_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        batch_size=32, skip_semantic=False):
    root = Path(root)
    raw = root/"datasets/raw/bfcl_v4"
    processed = root/"datasets/processed"
    metadata = root/"datasets/metadata"
    reports = root/"reports"
    for directory in (processed, metadata, reports):
        directory.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    manifest = download_dataset(raw)
    rows, audit = load_and_audit(raw)
    (metadata/"dataset_manifest.json").write_text(json.dumps(
        {"source_repository": SOURCE_REPO, "source_commit": SOURCE_COMMIT,
         "format": "JSON Lines", "files": manifest, "task_count": len(rows)}, indent=2))
    (reports/"dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    (reports/"dataset_audit.md").write_text(
        "# Dataset audit\n\nPinned source commit: `" + SOURCE_COMMIT +
        "`\n\nTotal tasks: " + str(len(rows)) + "; unique task IDs: " +
        str(audit["unique_task_ids"]) + "\n\n| Category | Tasks |\n|---|---:|\n" +
        "".join(f"| {c} | {n} |\n" for c,n in audit["counts"].items()) +
        "\nAudit issues: " + str(len(audit["issues"])) +
        "; exact duplicate-content groups: " + str(len(audit["exact_duplicate_groups"])) +
        ". Near-duplicate detection not yet performed.\n")
    if audit["issues"]:
        raise ValueError(f"Dataset audit failed: {audit['issues'][:3]}")
    structural = pd.DataFrame([
        {"task_id": task["id"], "category": category,
         "source_filename": f"BFCL_v4_{category}.json", **extract_structural(task)}
        for category, task in rows
    ])
    structural.to_parquet(processed/"structural_features.parquet", index=False)
    structural.to_csv(processed/"structural_features.csv", index=False)
    if skip_semantic:
        (reports/"extraction_report.json").write_text(json.dumps(
            {"status": "structural_only", "semantic_status": "NOT RUN", "task_count": len(rows)}, indent=2))
        return audit
    semantic = extract_semantic(rows, model_id, batch_size)
    if semantic.task_id.duplicated().any():
        raise ValueError("duplicate semantic task ID")
    semantic.to_parquet(processed/"semantic_features.parquet", index=False)
    fused = structural.merge(semantic, on="task_id", validate="one_to_one", how="inner")
    if len(fused) != len(rows):
        raise ValueError("feature fusion task count mismatch")
    fused.to_parquet(processed/"combined_features.parquet", index=False)
    nums = structural.select_dtypes(include="number")
    summary = {"status": "complete", "task_count": len(rows), "embedding_model": model_id,
               "embedding_dimensions": len(semantic.instruction_embedding.iloc[0]),
               "constant_structural_features": [x for x in nums if nums[x].nunique() <= 1],
               "numeric_missing": int(nums.isna().sum().sum()),
               "wall_seconds": round(time.perf_counter()-begin, 2)}
    (reports/"extraction_report.json").write_text(json.dumps(summary, indent=2))
    (reports/"feature_analysis.md").write_text(
        "# Feature analysis\n\n" + json.dumps(summary, indent=2) +
        "\n\nStructural feature distribution:\n\n" + nums.describe().to_markdown())
    return audit
