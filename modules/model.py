from sklearn import metrics
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve,auc




def model_data(df):
    df_model = df.copy()
    df_model.drop(columns = ["Age_Group","Sex","Embarked"],inplace = True)

    y = df['Survived']
    x = df[["Pclass","Sex_male","Sex_female","Age_child","Age_youth","Age_midlife","Age_old","Embarked_C","Embarked_Q","Embarked_S"]]

    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2,random_state = 42)
    #model = LogisticRegression()     #逻辑回归
    #model = DecisionTreeClassifier()   #决策树
    model = RandomForestClassifier()    #随机森林

    model.fit(x_train,y_train)
    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test,y_pred)
    print("精确率：",acc)

    #特征重要性
    importance = model.feature_importances_
    dic = {}
    for name, score in zip(x.columns, importance):
        dic[name] = score
        print(f"{name}:{score:.2f}")
    #重要性排序
    dic_sorted = dict(sorted(dic.items(),key = lambda x:x[1],reverse = False))

    #混淆矩阵
    cm = confusion_matrix(y_test,y_pred)

    #分类模型的详细评估报告
    cr = classification_report(y_test,y_pred)
    print(cr)

    #分类模型性能分类指标
    y_prob = model.predict_proba(x_test)[:,1]
    fpr,tpr,thresholds = roc_curve(y_test,y_prob)

    roc_auc = auc(fpr,tpr)
    print(f"ROC-AUC:{roc_auc}")




    return {
        "model": model,
        "y_test": y_test,
        "y_pred": y_pred,
        "importance": importance,
        "dic_sorted": dic_sorted,
        "cm": cm,
        "cr": cr,
        "fpr":fpr,
        "tpr": tpr,
        "roc_auc":roc_auc
    }






    

