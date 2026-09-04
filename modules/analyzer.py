import pandas as pd

#总体生存率
def survived_analysis(df_clean):
    survived_rate = df_clean["Survived"].mean()

    print("\n总体生存率：")
    print(survived_rate)

    return survived_rate

#性别与生存率
def gender_analysis(df_clean):
    result = df_clean.groupby('Sex')['Survived'].mean()

    print("\n性别与生存率关系：")
    print(result)

    return result

#客舱等级与生存率
def pclass_analysis(df_clean):
    result =  df_clean.groupby("Pclass")["Survived"].mean()

    print("\n客舱等级与生存率关系：")
    print(result)

    return result

#年龄分布与生存率
def age_analysis(df_feature):
    result =  df_feature.groupby("Age_Group")["Survived"].mean()

    print("\n年龄分布与生存率关系：")
    print(result)

    return result

#登船港口与生存率
def embarked_analysis(df_clean):
    result =  df_clean.groupby("Embarked")["Survived"].mean()

    print("\n登船港口与生存率关系：")
    print(result)

    return result
