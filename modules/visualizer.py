import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def visualize_data(df_clean,df_feature,dic_sorted,cm,fpr,tpr,roc_auc):
    #全局样式
    plt.style.use("ggplot")
    plt.rcParams['figure.figsize'] = [10, 5]

    #性别与生存率
    plt.figure()

    sex_survived = df_clean.groupby("Sex")["Survived"].mean()
    plt.bar(sex_survived.index,sex_survived.values,color = "steelblue",edgecolor = "black")

    plt.title("Survived Rate by Sex")
    plt.xlabel("Sex")
    plt.ylabel("Survived Rate")

    #年龄分布与生存率
    plt.figure()

    age_group_survived = df_feature.groupby("Age_Group")['Survived'].mean()     #这里返回的是Categorical 类型
    plt.bar(age_group_survived.index.astype(str),age_group_survived.values,color = "steelblue",edgecolor = "black")

    plt.title("Survived Rate by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Survived Rate")

    #客舱等级与生存率
    plt.figure()

    pclass_survived = df_clean.groupby("Pclass")['Survived'].mean()   #groupby("Pclass")之后返回[1,2,3],而matplotlib 会认为plt.bar([1,2,3],……）是连续数值轴，所以要用astype变成["1",'2',''3],理解为分类标签
    plt.bar(pclass_survived.index.astype(str),pclass_survived.values,color = "steelblue",edgecolor = "black")

    plt.title("Survived Rate by Pclass")
    plt.xlabel("Pclass")
    plt.ylabel("Survived Rate")

    #登船港口与生存率
    plt.figure()

    embarked_survived = df_clean.groupby("Embarked")["Survived"].mean()
    plt.bar(embarked_survived.index,embarked_survived.values,color = "steelblue",edgecolor = "black")

    plt.title("Survived Rate by Embarked")
    plt.xlabel("Embarked")
    plt.ylabel("Survived Rate")

    #重要特征
    plt.figure()

    plt.barh(list(dic_sorted.keys()),list(dic_sorted.values()),color = "steelblue",edgecolor = "black")

    plt.title("Feature Importance")
    plt.xlabel("Import score")
    plt.ylabel("Feature")


    #特征重要性的混淆矩阵
    plt.figure()

    img = plt.imshow(cm,cmap = "Blues")
    cbar = plt.colorbar(img)
    cbar.set_label("Count")

    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i,j] > threshold:
                color = "white"
            else:
                color = "black"
            plt.text(j,i,cm[i,j],color = color,fontweight = "bold",ha = "center",va = "center")

    plt.title("Confusion Matrix")
    plt.xticks([0,1],["Dead","Survived"])
    plt.yticks([0,1],["Dead","Survived"])
    plt.xlabel("True Label")
    plt.ylabel("Predicted Label")


    #ROC观察模型稳定性
    plt.figure()

    plt.plot(fpr,tpr,label = f"AUC={roc_auc:.2f}")
    plt.plot([0,1],[0,1],linestyle = "--")

    plt.title("Roc Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()


    plt.show()