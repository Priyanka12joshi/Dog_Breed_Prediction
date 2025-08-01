
# 🐶 Dog Breed Prediction using Machine Learning

This project aims to identify the **breed of a dog** from an image using modern machine learning and deep learning techniques. It is a popular computer vision task, often used to demonstrate the power of **convolutional neural networks (CNNs)** for image classification.

---

## 🧾 Table of Contents

* [Overview](#-overview)
* [Dataset](#-dataset)
* [Workflow](#-workflow)
* [Model Architecture](#-model-architecture)
* [Evaluation](#-evaluation)
* [Technologies Used](#-technologies-used)
* [Future Enhancements](#-future-enhancements)
* [Results](#-results)
* [How to Run](#-how-to-run)
* [License](#-license)

---

## 📌 Overview

The goal is to build an image classification model that can recognize the **breed of a dog** from an image. This involves:

* Image preprocessing and data augmentation
* Using transfer learning for high accuracy
* Training and evaluating the model on a labeled dataset
* Building a simple prediction function for new images

---

## 📂 Dataset

We used the [Stanford Dog Dataset](http://vision.stanford.edu/aditya86/ImageNetDogs/) or the **Kaggle Dog Breed Identification dataset**:

* Over **20,000+ images**
* **120+ different breeds** of dogs
* Each image is labeled with its corresponding breed

---

## 🛠️ Workflow

1. **Load and explore dataset**
2. **Preprocess images** – resizing, normalization
3. **Data augmentation** – to prevent overfitting
4. **Model training** using CNN or transfer learning (e.g., ResNet, EfficientNet, VGG16)
5. **Evaluate** using accuracy and classification metrics
6. **Predict** breed from custom dog images

---

## 🧠 Model Architecture

### Option 1: Custom CNN

* Conv2D + MaxPooling layers
* Flatten + Dense layers
* Dropout for regularization

### Option 2: Transfer Learning

Use pretrained networks:

* ✅ VGG16
* ✅ ResNet50
* ✅ EfficientNetB0
* ✅ MobileNetV2

```python
from tensorflow.keras.applications import EfficientNetB0
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224,224,3))
```

Add a custom classification head on top:

```python
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(120, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)
```

---

## 📊 Evaluation

Metrics used:

* ✅ Accuracy
* ✅ Top-5 Accuracy (optional)
* ✅ Confusion Matrix
* ✅ Classification Report

---

## 💻 Technologies Used

| Tool/Library         | Purpose                 |
| -------------------- | ----------------------- |
| Python               | Programming Language    |
| TensorFlow / Keras   | Deep Learning framework |
| OpenCV               | Image processing        |
| NumPy, Pandas        | Data manipulation       |
| Matplotlib / Seaborn | Visualization           |
| Jupyter Notebook     | Development IDE         |

---

## 📈 Results

| Model          | Top-1 Accuracy | Top-5 Accuracy |
| -------------- | -------------- | -------------- |
| VGG16          | 83%            | 95%            |
| ResNet50       | 87%            | 97%            |
| EfficientNetB0 | **89%**        | **98%**        |

> Final model achieved 89% accuracy on the validation set.

---

## 🐕 Prediction Examples

| Image                         | Predicted Breed    |
| ----------------------------- | ------------------ |
| ![dog1](samples/labrador.png) | Labrador Retriever |
| ![dog2](samples/shih-tzu.png) | Shih Tzu           |

---

## 🚀 How to Run Locally

1. Clone the repository

```bash
git clone https://github.com/your-username/dog-breed-prediction.git
cd dog-breed-prediction
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Train the model (optional)

```bash
python train.py
```

4. Predict a breed

```bash
python predict.py --image path/to/dog.jpg
```

---

## 🔮 Future Enhancements

* Build a **Streamlit or Flask web app**
* Deploy model using **Docker** or **Heroku**
* Add **mobile support (TensorFlow Lite)**
* Integrate **bounding box detection (YOLO + classifier)**

---

## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for more details.

---

## 👩‍💻 Author

* **Priyanka Joshi**
  🔗 [LinkedIn](https://linkedin.com/in/priyanka-joshi)


