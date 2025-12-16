from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from house_prices.config import get_paths


ID_COL = "Id"


def main() -> int:
    paths = get_paths()

    if not paths.model_file.exists():
        raise FileNotFoundError(
            "未找到模型文件 artifacts/model.joblib。请先运行：python -m house_prices.train"
        )

    if not paths.test_csv.exists():
        raise FileNotFoundError(
            "未找到测试数据。请把 Kaggle 的 test.csv 放到 data/raw/test.csv"
        )

    model = joblib.load(paths.model_file)
    test_df = pd.read_csv(paths.test_csv)

    test_ids = test_df[ID_COL].to_numpy()
    preds_log = model.predict(test_df)
    preds = np.expm1(preds_log)

    submission = pd.DataFrame({ID_COL: test_ids, "SalePrice": preds})
    out_path = paths.project_root / "submission.csv"
    submission.to_csv(out_path, index=False)
    print(f"Wrote submission -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
