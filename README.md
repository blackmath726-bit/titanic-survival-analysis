# 泰坦尼克号生存分析项目

## 数据集

Titanic 数据集来自 Kaggle：

https://www.kaggle.com/competitions/titanic

## 项目简介

本项目的目标是使用真实数据集练习完整的机器学习工作流。

本项目使用数据集完成以下任务：

- 数据清洗
- 探索性数据分析（EDA）
- 特征工程
- 机器学习建模
- 数据可视化

项目预测乘客是否幸存，并分析影响生存的关键因素。

## 技术栈

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## 项目结构

```text
TitanicProject/
├── data/
│   └── train.csv
├── images/
│   ├── roc_curve.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── modules/
│   ├── __init__.py
│   ├── analyzer.py
│   ├── cleaner.py
│   ├── feature_engineering.py
│   ├── loader.py
│   ├── model.py
│   └── visualizer.py
├── main.py
├── README.md
└── requirements.txt
```

## 功能特性

- 缺失值处理
- 年龄分组
- 独热编码
- 生存率分析
- 随机森林模型
- 特征重要性分析
- ROC 曲线
- 混淆矩阵

## 分析结果

### 性别与生存率

女性乘客的生存率远高于男性乘客。

### 船舱等级与生存率

头等舱乘客的生存率最高。

### 年龄与生存率

儿童的生存率较高，老年人的生存率最低。

### 重要特征

性别和船舱等级是影响生存预测最重要的两个特征。

## 运行项目

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行项目

```bash
python main.py
```

## 可视化结果

### ROC 曲线

![Roc Curve](images/roc_curve.png)

## 混淆矩阵

![Confusion matrix](images/confusion_matrix.png)

## 特征重要性

![Feature Importance](images/feature_importance.png)

## 模型性能

### 随机森林分类器

```text
准确率：0.7989
ROC-AUC：0.8692
```

## 未来改进

- 增加更多特征工程
- 对比多种机器学习模型
- 超参数调优
- 增加 XGBoost 模型
- 构建 Streamlit 网页应用

## 学习收获

通过本项目，我学到了：

- 使用 Pandas 进行数据清洗
- 特征工程方法
- 机器学习工作流
- 数据可视化技巧
- 模型评估方法
- Python 项目模块化
