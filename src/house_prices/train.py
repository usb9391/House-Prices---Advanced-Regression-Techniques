from __future__ import annotations

import math

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from house_prices.config import get_paths
from house_prices.modeling import make_model
from house_prices.preprocess import build_preprocessor, infer_feature_spec


TARGET_COL = "SalePrice"
ID_COL = "Id"


def main() -> int:
    paths = get_paths()

    if not paths.train_csv.exists():
        raise FileNotFoundError(
            "未找到训练数据。请把 Kaggle 的 train.csv 放到 data/raw/train.csv"
        )

    df = pd.read_csv(paths.train_csv)

    y = np.log1p(df[TARGET_COL].to_numpy())
    spec = infer_feature_spec(df, target_col=TARGET_COL, id_col=ID_COL)
    preprocessor = build_preprocessor(spec)

    model = make_model(alpha=10.0)

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    X = df.drop(columns=[TARGET_COL])

    # 在 log 空间计算 RMSE == RMSLE
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    neg_mse_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )

    rmse_scores = [math.sqrt(-s) for s in neg_mse_scores]
    print(f"CV RMSLE (mean): {np.mean(rmse_scores):.5f}")
    print(f"CV RMSLE (std):  {np.std(rmse_scores):.5f}")

    pipeline.fit(X, y)

    paths.artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, paths.model_file)
    print(f"Saved model -> {paths.model_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
