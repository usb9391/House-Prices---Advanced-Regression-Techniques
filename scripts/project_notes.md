# 项目笔记

## 竞赛关键点
- 目标 `SalePrice` 长尾明显，`log1p` 通常是强基线。
- 缺失值多：数值用 median，类别用 most_frequent。
- 类别特征 One-Hot 后维度会膨胀，但线性模型（Ridge/Lasso）通常很稳。

## 下一步可以扩展
- 增加 `Lasso`、`ElasticNet`、`HistGradientBoostingRegressor` 对比。
- 做特征工程：例如总面积、房龄、翻新年等组合特征。
- 尝试 `xgboost`/`lightgbm` 并做更严格的 CV。
