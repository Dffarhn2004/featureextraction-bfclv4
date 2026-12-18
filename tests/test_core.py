import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from feature_extraction.core import extract_structural, task_text, validate_task

def test_simple():
    task = {"id":"simple_python_0",
            "question":[[{"role":"user","content":"Find the area of a triangle with a base of 10 units and height of 5 units."}]],
            "function":[{"name":"calculate_triangle_area","parameters":{"properties":{
                "base":{"type":"integer"},"height":{"type":"integer"},"unit":{"type":"string"}},
                "required":["base","height"]}}]}
    validate_task(task)
    f = extract_structural(task)
    assert f["available_tool_count"] == 1
    assert f["total_parameter_count"] == 3
    assert f["required_parameter_count"] == 2
    assert f["optional_parameter_count"] == 1
    assert f["instruction_word_count"] == 17

def test_no_tools():
    f = extract_structural({"id":"t1","question":[[{"role":"user","content":"Hello?"}]],"function":[]})
    assert f["available_tool_count"] == 0
    assert f["required_parameter_ratio"] == 0

def test_nested_schema():
    task = {"id":"t2","question":[[{"role":"user","content":"Create objects"}]],
            "function":[{"name":"foo","parameters":{"properties":{
                "x":{"type":"array","items":{"type":"object","properties":{"a":{"type":"string"}}}}},
                "required":["x"]}}]}
    assert extract_structural(task)["max_schema_nesting_depth"] >= 3

def test_multilingual():
    task = {"id":"t3","question":[[{"role":"user","content":"请问北京的当前天气状况如何？"}]],"function":[]}
    assert "北京" in task_text(task)
