from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import  LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

#load diabetes dataset
diabetes_dataset = load_diabetes()
#แยก feature กับ target
feature = diabetes_dataset.data
target = (diabetes_dataset.target > 140).astype(int) 
#แบ่งข้อมูลเป็น traning set และ test set
feature_train,feature_test,target_train,target_test = train_test_split(feature,target,test_size=0.2,random_state=42)
#สร้างโมเดล logisticRegression
model = LogisticRegression(max_iter=1000)
#ฝึกโมเดลจาก training set
model.fit(feature_train,target_train)
#predict ค่าจาก test set
model_predicted = model.predict(feature_test)
accuracy_model = accuracy_score(target_test,model_predicted)
print("Accuracy: ",accuracy_model)
print("\nClassification Report:")
print(classification_report(target_test, model_predicted, target_names=["ไม่เบาหวาน", "เบาหวาน"]))
