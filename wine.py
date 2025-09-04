from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
#load windataset
wine_dataset = load_wine()
feature = wine_dataset.data
target = wine_dataset.target
custom_names = ["ไวน์แดง", "ไวน์ขาว", "ไวน์พรีเมียม"]
#แบ่ง training set test set
feature_train,feature_test,target_train,target_test = train_test_split(feature,target,test_size=0.2,random_state=42)
#สร้างโมเดลแบบ LogisticRegression
model = LogisticRegression(max_iter=5000)
#train model ด้วย training set
model.fit(feature_train,target_train)
#predict
model_predicted = model.predict(feature_test)
#Accuracy
accuracy_model = accuracy_score(target_test,model_predicted)
#รายงานผล
print("Accuracy: ",accuracy_model)  
print("\nClassification Report:")
print(classification_report(target_test, model_predicted, target_names=custom_names))