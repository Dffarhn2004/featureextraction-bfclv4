from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path("datasets/processed")
frames = {k: pd.read_parquet(root / f"{k}_features.parquet") for k in ("structural", "semantic", "combined")}
report = {}
for name, df in frames.items():
    assert df.task_id.notna().all() and df.task_id.is_unique, name
    assert set(df.task_id) == set(frames["structural"].task_id), name
    numeric = df.select_dtypes(include="number")
    assert not np.isinf(numeric.to_numpy()).any(), name
    corr = numeric.corr()
    pairs = [(a,b,float(corr.loc[a,b])) for i,a in enumerate(corr) for b in corr.columns[i+1:] if abs(corr.loc[a,b]) >= .95]
    report[name] = {"shape": list(df.shape), "numeric_columns": list(numeric.columns), "missing": {k:int(v) for k,v in df.isna().sum().items() if v}, "constant": list(numeric.columns[numeric.nunique() <= 1]), "high_correlation": pairs}
combined = frames["combined"].set_index("task_id")
for name in ("structural", "semantic"):
    part = frames[name].set_index("task_id").sort_index()
    pd.testing.assert_frame_equal(combined.loc[part.index, part.columns], part, check_dtype=False)
report["status"] = "matrix_checks_passed_not_final_scientific_validation"
Path("reports").mkdir(exist_ok=True)
Path("reports/matrix_validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k: {"shape":v["shape"],"missing":v["missing"],"constant":v["constant"]} for k,v in report.items() if isinstance(v,dict)}))
