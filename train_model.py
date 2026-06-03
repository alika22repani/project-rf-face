import os
import cv2
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from skimage.feature import hog

IMG_SIZE = 64

def extract_features(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # HOG features
    hog_features = hog(gray, orientations=8, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), visualize=False)
    
    # LBP-like texture features
    pixel_flat = cv2.resize(gray, (32, 32)).flatten() / 255.0
    
    return np.concatenate([hog_features, pixel_flat])

def load_images(folder, label):
    data = []
    labels = []
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        img = cv2.imread(filepath)
        if img is not None:
            features = extract_features(img)
            data.append(features)
            labels.append(label)
    return data, labels

print("Loading dataset...")
ai_data, ai_labels = load_images("dataset/ai_faces", label=0)
real_data, real_labels = load_images("dataset/real_faces", label=1)

X = np.array(ai_data + real_data)
y = np.array(ai_labels + real_labels)

print(f"Total gambar AI   : {len(ai_data)}")
print(f"Total gambar Real : {len(real_data)}")
print(f"Total keseluruhan : {len(X)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining model Random Forest...")
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"\nAkurasi: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred,
      target_names=["AI Generated", "Real Face"]))

with open("model/rf_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModel berhasil disimpan di model/rf_model.pkl ✅")