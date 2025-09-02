from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
# โหลด dataset ดอกไม้ Iris
iris_dataset = load_iris()

# แยก features (ข้อมูลอินพุต) และ target (ค่าที่ต้องการทำนาย)
features = iris_dataset.data
target = iris_dataset.target
# แบ่งข้อมูลออกเป็น train/test
features_train,features_test,target_train,target_test = train_test_split( features, target, test_size=0.2, random_state=42)
# สร้างโมเดล KNN โดยใช้เพื่อนบ้านใกล้สุด 3 ตัว
knn_model = KNeighborsClassifier(n_neighbors=3)
# ฝึกโมเดลด้วยชุด train
knn_model.fit(features_train,target_train)
# ทำนายผลจากชุด test
predicted_target = knn_model.predict(features_test)

# แปลง ค่า 0,1,2 ให้เป็นชื่อดอกไม้
target_names = iris_dataset.target_names
predicted_flower = [target_names[i] for i in predicted_target]
actual_flower = [target_names[i] for i in target_test]
# แสดงผลการทำนายเทียบกับค่าจริง
for predict, actual in zip(predicted_flower[:10], actual_flower[:10]):
    print(f"ทำนายว่า: {predict} | คำตอบจริง: {actual}")

# วัดความแม่นยำของโมเดล
accuracy = knn_model.score(features_test,target_test)
print('Accuracy ของโมเดล : ',accuracy)
#features_train,features_test,target_train,target_test = train_test_split()