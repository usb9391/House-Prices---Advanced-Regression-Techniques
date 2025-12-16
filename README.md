# House Prices (Kaggle) 课题项目

课题来源：Kaggle 竞赛 **House Prices - Advanced Regression Techniques**。

## 课题分析（你可以在开题报告里直接用的要点）
- **任务类型**：监督学习回归（Regression）。
- **目标变量**：`SalePrice`（房屋成交价）。
- **评价指标**：Kaggle 使用 **RMSLE**（对数均方根误差），本项目采用：
  - 训练：对 `SalePrice` 做 `log1p` 变换（缓解长尾分布）
  - 评估：使用 `neg_mean_squared_error` 在 log 空间计算，最后取 $\sqrt{MSE}$
- **数据特征**：数值 + 类别混合、缺失值较多、类别特征需要编码。
- **推荐基线**：`ColumnTransformer` + `SimpleImputer` + `OneHotEncoder` + `Ridge`。

## 项目结构
- `data/raw/`：放 Kaggle 下载的 `train.csv` / `test.csv` / `sample_submission.csv`
- `src/house_prices/`：可复用的特征处理、训练、预测代码
- `artifacts/`：训练产物（模型文件）

## 准备数据
1. 从 Kaggle 竞赛页面下载数据（需要登录）。
2. 解压后把以下文件放入 `data/raw/`：
   - `train.csv`
   - `test.csv`
   - `sample_submission.csv`

## 安装与运行（Windows PowerShell）
在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e .
```

### 训练 + 交叉验证
```powershell
python -m house_prices.train
```
输出会包含交叉验证的 RMSLE（越小越好），并在 `artifacts/model.joblib` 保存模型。

### 生成提交文件
```powershell
python -m house_prices.predict
```
会在项目根目录生成 `submission.csv`，可直接提交到 Kaggle。

## 常见问题
- 如果提示找不到 `train.csv/test.csv`：确认文件路径为 `data/raw/train.csv` 和 `data/raw/test.csv`。
- 如果你想做更强模型：可以在基线稳定后再引入 `xgboost` / `lightgbm`，并加上特征选择/目标编码等。
