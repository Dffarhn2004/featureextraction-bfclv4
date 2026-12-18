"""Deterministic features using only BFCL pre-routing inputs."""
import hashlib, json, re
from collections import Counter

WORD = re.compile(r"\b\w+\b", re.UNICODE)
NUM = re.compile(r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w)")

def task_text(task):
    parts = []
    question = task.get("question", [])
    if not isinstance(question, list):
        raise ValueError("question must be a list")
    for block in question:
        if not isinstance(block, list):
            raise ValueError("question block must be a list")
        for message in block:
            if not isinstance(message, dict):
                raise ValueError("question message must be an object")
            content = message.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for fragment in content:
                    if isinstance(fragment, dict) and fragment.get("type") == "text":
                        parts.append(str(fragment.get("text", "")))
            elif content is not None:
                parts.append(json.dumps(content, sort_keys=True, ensure_ascii=False))
    return "\n".join(parts)

def tools_for(task):
    tools = task.get("function", [])
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise ValueError("function must be a list of objects")
    return tools

def schema_nodes(schema, depth=0):
    if not isinstance(schema, dict):
        return
    yield depth, schema
    props = schema.get("properties", {})
    if isinstance(props, dict):
        for value in props.values():
            yield from schema_nodes(value, depth + 1)
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            yield from schema_nodes(schema[key], depth + 1)
    for key in ("oneOf", "anyOf", "allOf"):
        for value in schema.get(key) or []:
            if isinstance(value, dict):
                yield from schema_nodes(value, depth + 1)

def validate_task(task):
    if not isinstance(task, dict) or not isinstance(task.get("id"), str) or not task["id"]:
        raise ValueError("missing task ID")
    task_text(task)
    tools_for(task)

def fingerprint(task):
    return hashlib.sha256(json.dumps(
        {"question": task["question"], "function": task["function"]},
        sort_keys=True, ensure_ascii=False
    ).encode()).hexdigest()

def tool_text(tool):
    return "\n".join((str(tool.get("name", "")), str(tool.get("description", "")),
        json.dumps(tool.get("parameters") or {}, sort_keys=True, ensure_ascii=False)))

def extract_structural(task):
    text = task_text(task)
    words = WORD.findall(text.lower())
    tools = tools_for(task)
    param_counts, types, descriptions, depths = [], [], [], []
    required, enums = 0, 0
    for tool in tools:
        descriptions.append(str(tool.get("description") or ""))
        params = tool.get("parameters") or {}
        if not isinstance(params, dict):
            params = {}
        props = params.get("properties") or {}
        if not isinstance(props, dict):
            props = {}
        param_counts.append(len(props))
        required += len(set(params.get("required") or []).intersection(props))
        types.extend(str(p.get("type", "unknown")).lower() for p in props.values() if isinstance(p, dict))
        for depth, node in schema_nodes(params):
            depths.append(depth)
            if isinstance(node.get("enum"), list):
                enums += 1
    total = sum(param_counts)
    counts = Counter(types)
    schema_text = json.dumps(tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "instruction_character_count": len(text),
        "instruction_word_count": len(words),
        "instruction_token_count_proxy": len(words),
        "sentence_count": len([s for s in re.split(r"[.!?。！？]+", text) if s.strip()]),
        "numeric_value_count": len(NUM.findall(text)),
        "question_count": text.count("?") + text.count("？"),
        "instruction_lexical_diversity": len(set(words))/len(words) if words else 0.,
        "available_tool_count": len(tools),
        "total_parameter_count": total,
        "required_parameter_count": required,
        "optional_parameter_count": total-required,
        "avg_parameters_per_tool": total/len(tools) if tools else 0.,
        "max_parameters_per_tool": max(param_counts, default=0),
        "unique_parameter_type_count": len(counts),
        "avg_tool_description_length": sum(map(len, descriptions))/len(descriptions) if descriptions else 0.,
        "total_tool_description_length": sum(map(len, descriptions)),
        "max_schema_nesting_depth": max(depths, default=0),
        "array_parameter_count": counts["array"],
        "object_parameter_count": sum(counts[t] for t in ("object", "dict", "hashmap", "map")),
        "enum_parameter_count": enums,
        "string_parameter_count": sum(counts[t] for t in ("string", "str")),
        "integer_parameter_count": sum(counts[t] for t in ("integer", "int")),
        "number_parameter_count": sum(counts[t] for t in ("number", "float", "double")),
        "boolean_parameter_count": sum(counts[t] for t in ("boolean", "bool")),
        "tool_schema_character_count": len(schema_text),
        "tool_schema_token_count_proxy": len(WORD.findall(schema_text)),
        "required_parameter_ratio": required/total if total else 0.
    }
