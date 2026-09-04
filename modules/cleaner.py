import pandas as pd

def clean_data(df):
    #缺失值处理
    df_clean = df.copy()
    df_clean["Age"] = df_clean["Age"].fillna(df_clean["Age"].median())  #用了赋值就不要inplace = True
    df_clean["Embarked"] = df_clean['Embarked'].fillna(df_clean["Embarked"].mode()[0])  #取众数

    #删除无用列
    df_clean.drop(columns = ["Cabin"],inplace = True)


    return df_clean
