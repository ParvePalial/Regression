
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from PIL import Image   # <-- use Pillow instead of TensorFlow

# ---------------------
# 1. Load & Preprocess Data
# ---------------------
# Folder structure:
# dataset/
#   cat/
#   dog/
#   horse/

DATASET_DIR = "downloads"  # change this to your dataset folder
IMG_SIZE = (64, 64)       # resize all images to 64x64

X, y = [], []

for label in os.listdir(DATASET_DIR):
    folder = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(folder):
        continue
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")               # ensure 3 channels
                img = img.resize(IMG_SIZE)             # resize
                img_array = np.array(img) / 255.0      # normalize [0,1]
                X.append(img_array.flatten())          # flatten to 1D
                y.append(label)
        except Exception as e:
            print(f"Skipping {img_path}: {e}")

X = np.array(X)
y = np.array(y)

# Encode string labels -> numbers
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# ---------------------
# 2. Train-Test Split
# ---------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------
# 3. Train Logistic Regression
# ---------------------
clf = LogisticRegression(
    max_iter=2000, solver="lbfgs", multi_class="multinomial"
)
clf.fit(X_train, y_train)

# ---------------------
# 4. Evaluation
# ---------------------
y_pred = clf.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()

# Classification Report
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))



# ---------------------
# 5. Predict on a Single Image
# ---------------------
def predict_image(img_path, model, encoder, img_size=(64, 64)):
    """Load image, preprocess, and predict its class"""
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        img = img.resize(img_size)
        img_array = np.array(img) / 255.0
        img_flat = img_array.flatten().reshape(1, -1)
        pred = model.predict(img_flat)
        return encoder.inverse_transform(pred)[0]


# Example usage:
test_img = "man.jpg"  # change path to your test image
if os.path.exists(test_img):
    prediction = predict_image(test_img, clf, encoder)
    print(f"Prediction for {test_img}: {prediction}")
else:
    print(f"⚠️ Test image not found at {test_img}")
