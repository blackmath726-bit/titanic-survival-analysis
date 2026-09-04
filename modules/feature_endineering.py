import pandas as pd

def feature_engineer_data(df_clean):
    # 特征值处理
    # df['Sex_Code'] = df["Sex"].map({'male':1,"female":0})

    # 分箱
    df_feature = df_clean.copy()
    df_feature["Age_Group"] = pd.cut(
        df_feature["Age"],
        bins=[0, 18, 40, 65, 100],
        labels=["child", "youth", "midlife", "old"],
        right=True
    )
    # Age_Group是字符串类别特征
    age_group_dummies = pd.get_dummies(
        df_feature["Age_Group"],
        prefix="Age"
    )

    sex_dummies = pd.get_dummies(
        df_feature['Sex'],
        prefix="Sex"
    )

    embarked_dummies = pd.get_dummies(
        df_feature["Embarked"],
        prefix="Embarked")
    df_feature = pd.concat([df_feature, age_group_dummies, sex_dummies, embarked_dummies], axis=1)

    # 删除原字符串列(One—Hot列可读性差不适合EDA，等分析完模型在删除)
    # df.drop(columns = ["Age_Group","Sex","Embarked"],inplace = True)

    return df_feature
