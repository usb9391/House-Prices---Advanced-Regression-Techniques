# 基于 Kaggle House Prices 数据集的房价回归预测报告

- 课题名称：房价预测（回归）——House Prices: Advanced Regression Techniques
- 数据来源：Kaggle 竞赛（Ames Housing）
- 完成日期：2025-12-16
- 作者：__________（请填写）
- 指导教师：__________（请填写）

---

## 摘要
本课题以 Kaggle 竞赛 House Prices（Ames Housing）为研究对象，目标是根据房屋的结构、地段与装修等多维特征预测成交价格 `SalePrice`。针对目标值长尾分布与特征缺失较多的特点，采用对数变换（`log1p`）与统一的数值/类别特征预处理流程，并以 Ridge 回归建立可复现的基线模型。实验采用 5 折交叉验证评估 RMSLE，在本地交叉验证取得约 0.1466 的均值成绩；提交至 Kaggle 公榜得到 0.13366。结果表明：标准化的数据清洗与合理的目标变换能够显著提升回归任务稳定性，并为后续引入更强的集成模型（如 GBDT/LightGBM/XGBoost）提供了可靠基线。

关键词：房价预测；回归；RMSLE；缺失值处理；One-Hot 编码；Ridge

---

## 1. 研究背景与意义
房价是典型的结构化数据回归问题，具有如下特点：
- 特征维度多且异质（数值特征 + 类别特征），存在大量缺失值与稀疏类别；
- 目标值往往呈长尾分布，直接回归原始价格会导致模型更关注高价样本；
- 评价指标（RMSLE）强调相对误差，对低价样本的预测偏差更敏感。

本课题的意义在于：通过一个可复现的机器学习流水线，系统展示从数据读取、预处理、建模、交叉验证到提交文件生成的完整流程，并以竞赛分数作为客观指标评估方案有效性。

## 2. 数据集与评价指标
### 2.1 数据集简介
数据来自 Ames Housing，训练集提供特征与标签 `SalePrice`，测试集仅提供特征。特征包含：
- 数值类：面积、年份、房间数等
- 类别类：分区、街道类型、建筑类型、材质、质量等级等

字段解释详见项目根目录 `data_description.txt`。

### 2.2 评价指标：RMSLE
竞赛采用 RMSLE（Root Mean Squared Logarithmic Error），定义为：

$$
\text{RMSLE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (\log(1+\hat{y}_i) - \log(1+y_i))^2}
$$

本项目实现方式：
- 训练阶段对标签做 $y' = \log(1+y)$（即 `log1p`）；
- 在 $y'$ 空间用 RMSE 评估，其数值与 RMSLE 等价；
- 预测阶段做反变换 $\hat{y} = \exp(y')-1$（即 `expm1`）。

## 3. 方法与流程
### 3.1 总体流程
1) 读取训练集 `train.csv`，分离特征与标签 `SalePrice`
2) 对 `SalePrice` 做 `log1p` 变换
3) 自动识别数值/类别特征列
4) 构建预处理器：缺失值填补 + 编码 + 缩放
5) 训练 Ridge 回归模型
6) 用 5 折交叉验证评估 RMSLE
7) 在全量训练集上拟合并保存模型
8) 读取测试集 `test.csv` 进行预测，生成 `submission.csv`

### 3.2 特征预处理
采用 `ColumnTransformer` 将数值与类别列分开处理：
- 数值列：
  - 缺失值：`median` 填补
  - 缩放：`RobustScaler(with_centering=False)`（对异常值更稳健）
- 类别列：
  - 缺失值：`most_frequent` 填补
  - 编码：`OneHotEncoder(handle_unknown='ignore')`

该流程的优点：
- 统一处理缺失值，减少数据泄漏风险；
- One-Hot 编码避免人为制定类别映射；
- `handle_unknown='ignore'` 能适配训练/测试类别不一致。

### 3.3 基线模型
使用 Ridge 回归作为基线：
- 适合高维稀疏 One-Hot 特征；
- 通过 $L2$ 正则缓解过拟合；
- 训练速度快，便于快速迭代。

## 4. 实验设置
### 4.1 运行环境
- 操作系统：Windows
- Python：3.13.5
- 依赖版本：
  - numpy：2.3.5
  - pandas：2.3.3
  - scikit-learn：1.8.0
  - joblib：1.5.3

### 4.2 数据划分与验证
- 交叉验证：`KFold(n_splits=5, shuffle=True, random_state=42)`
- 评分：在对数空间使用 MSE，再开方得到 RMSE（等价 RMSLE）

## 5. 实验结果与分析
### 5.1 本地交叉验证结果
- 5 折 CV RMSLE（均值）：0.14655
- 5 折 CV RMSLE（标准差）：0.03891

分析：标准差相对偏大，说明不同折之间样本分布可能存在差异（例如少量极端高价房），后续可通过分层策略（对 `SalePrice` 分桶后做 Stratified KFold 的近似实现）或更强模型提升稳定性。

### 5.2 Kaggle 公榜成绩
- Public Score：0.13366

说明：该成绩优于常见的简单基线（如不做 log 变换或不做系统预处理），属于“进阶可用”的水平。与本地 CV 的差异可能来自：
- Kaggle 公榜仅使用测试集的一部分样本评估；
- 交叉验证划分策略与公榜数据分布不完全一致；
- 线性模型在非线性关系上存在表达能力上限。

## 6. 结论与展望
### 6.1 结论
- 采用 `log1p` 处理长尾目标值能显著改善训练稳定性，并与 RMSLE 指标天然对齐。
- 基于 `ColumnTransformer` 的统一预处理（缺失值 + One-Hot）可复用、可复现，适合作为结构化数据建模模板。
- Ridge 基线在稀疏高维场景表现稳定，能作为后续改进的可靠对照。

### 6.2 展望（可选扩展方向）
- 模型层面：ElasticNet、HistGradientBoostingRegressor、XGBoost/LightGBM
- 特征工程：总面积/房龄/翻新年等组合特征；稀有类别合并
- 验证层面：更稳健的划分策略与参数搜索（Grid/Random/Bayes）

## 7. 复现方式（项目使用说明）
### 7.1 数据放置
将 Kaggle 下载的以下文件放到 `data/raw/`：
- `train.csv`
- `test.csv`
- `sample_submission.csv`

### 7.2 训练与预测
- 训练 + 交叉验证：`python -m house_prices.train`
- 生成提交文件：`python -m house_prices.predict`

输出：
- 模型：`artifacts/model.joblib`
- 提交文件：项目根目录 `submission.csv`

---

## 附录A：建议插图（如需要我可以帮你自动生成）
> 如果你希望报告更“像论文/课程项目”，建议加入下列图片。你只需要告诉我“要做”，我会在代码里补充绘图脚本并生成到 `reports/figures/`。

1. 图1：`SalePrice` 与 `log1p(SalePrice)` 的分布对比（直方图/核密度）
2. 图2：缺失值统计（按列缺失比例排序的条形图）
3. 图3：交叉验证每折 RMSLE 的箱线图/柱状图
4. 图4（可选）：Ridge 重要系数（Top-N 绝对值最大的特征系数）

## 附录B：核心实现文件
- 训练脚本：`src/house_prices/train.py`
- 预测脚本：`src/house_prices/predict.py`
- 预处理逻辑：`src/house_prices/preprocess.py`
