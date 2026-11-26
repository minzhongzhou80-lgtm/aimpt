from AIpmt import AIpmt
# 导入包
import joblib
import pandas as pd

# 读取文件
df = pd.read_csv("data.csv")  # 使用pandas读取CSV文件
print(df)
X = df.iloc[:, :-1]  # 提取前41列为特征列
y = df.iloc[:, -1]  # 提取最后一列为标签列

from sklearn.model_selection import train_test_split

# 数据集拆分
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
# 创建AIpmt实例，输入训练数据
classfier = AIpmt(X_train, y_train)
# 绘制数据分布图
classfier.plot_density(X_train, y_train, out=False)
# 绘制数据聚类图
classfier.plot_cluster(X_train, y_train, cluster="TSNE", out=False)
# 绘制特征相关性图
classfier.plot_correlation(X_train, y_train, out=False)
# 特征工程（使用基于LR模型的增量特征筛选）
classfier.fit(ifs_method="LR")
# 输出增量特征筛选结果
selection_result = classfier.ifs_results
# 绘制增量特征筛选折线图
classfier.plot_lines(selection_result, out=False)
# 提取最优特征集
X_train_best = classfier.transform(X_train)
X_test_best = classfier.transform(X_test)
# 建立模型
model = classfier.train(X_train_best, y_train)
# 交叉验证
cv_result = classfier.cv_test(X_train_best, y_train, model)
# 绘制交叉验证混淆矩阵
classfier.plot_cm(cv_result['cm'], out=False)
# 绘制交叉验证ROC曲线
classfier.plot_roc(X_train_best, y_train, model, out=False)
# 绘制交叉验证PRC曲线
classfier.plot_prc(X_train_best, y_train, model, out=False)
# 独立测试集验证
y_pred, y_pred_proba = classfier.predict(X_test_best, model)
# 计算测试结果
it_result = classfier.calculate_metrics(y_test, y_pred)
# 绘制独立测试混淆矩阵
classfier.plot_cm(it_result[0], out=False)
# 保存增量特征筛选结果
selection_result.to_csv('IFS_Calculation_Results.csv', index=None)
# 保存独立测试结果
with open("Independent test.csv", "w") as file:
    file.write(f'ACC,SN,SP,MCC,F1\n{it_result[1]},{it_result[2]},{it_result[3]},{it_result[4]},{it_result[5]}')
# 保存预测结果
predict_results = pd.DataFrame(y_pred_proba, columns=['Class 0 Proba', 'Class 1 Proba'])
predict_results['Pred Class'] = list(y_pred)
predict_results['True Class'] = list(y_test)
predict_results.to_csv('Prediction_Results.csv')
# 保存预测模型
joblib.dump(model, 'Best_Model.mdl')