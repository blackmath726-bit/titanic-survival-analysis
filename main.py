from modules.loader import load_data
from modules.cleaner import clean_data
from modules.feature_endineering import feature_engineer_data
from modules.visualizer import visualize_data
from modules.model import model_data
import pandas as pd
from modules.analyzer import (
    survived_analysis,
    gender_analysis,
    age_analysis,
    pclass_analysis,
    embarked_analysis
)
#数据读取
df = load_data("data/train.csv")


#数据清洗
df_clean = clean_data(df)

#特征化处理
df_feature = feature_engineer_data(df_clean)

pd.set_option("display.max_columns",None)
print("\n清洗后数据预览：")
print(df.head())

#数据分析
survived_analysis(df_clean)

gender_analysis(df_clean)

age_analysis(df_feature)

pclass_analysis(df_clean)

embarked_analysis(df_clean)

#模型评估
result = model_data(df_feature)

#可视化
visualize_data(df_clean,df_feature,result['dic_sorted'],result['cm'],result['fpr'],result['tpr'],result['roc_auc'])