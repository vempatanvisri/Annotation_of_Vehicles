# 🚗 Vehicle Detection and Scene Understanding

## 📌 Project Overview

This project focuses on detecting and classifying vehicles in images, videos, and real-time webcam streams using a YOLO (You Only Look Once) deep learning model. The system is capable of identifying multiple vehicle categories such as cars, bikes, buses, trucks, and autos with high accuracy.

The application includes an interactive user interface built using Streamlit, allowing users to upload images, videos, or use a webcam for real-time detection.

---

## 🎯 Features

* Image-based vehicle detection
* Video-based vehicle detection
* Real-time webcam detection
* User-friendly UI using Streamlit
* High-performance YOLO model

---

## 🧠 Model Details

* Model: YOLOv8 (Ultralytics)
* Training Images: ~2100
* Validation Images: ~900
* Classes:

  * Car
  * Bike
  * Bus
  * Truck
  * Auto
  * Vehicle

### 📊 Performance Metrics

* Precision: **0.93**
* Recall: **0.89**
* mAP@50: **0.95**
* mAP@50-95: **0.85**

---

📂 Dataset

The dataset used in this project was sourced from Kaggle and consists of annotated vehicle images. Initially, the dataset contained inconsistent file naming conventions, which can cause issues during training and data loading.

To resolve this, a preprocessing step was implemented using a custom script (rename_dataset.py). This script standardizes all image filenames into a consistent format:
image001.jpg
image002.jpg
         .
         .
         .
 This ensures:

Proper alignment between images and labels
Smooth training without file-matching errors
Better dataset organization and reproducibility

---

## 💻 Installation

Clone the repository:

```bash
https://github.com/nanduvad/Vehicle_Annotating_System_Using_YOLOv8.git
cd Vehicle_Annotating_System_Using_YOLOv8

```

Create virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---


---



🎥 Output Video

A sample output video demonstrating vehicle detection results is provided below:

👉 Output Video:https://drive.google.com/file/d/13EaobxMxEEEyTTae7Hy0aJnBZpnu1msJ/view?usp=sharing

The video showcases real-time detection of vehicles with bounding boxes and class labels.


## 🚀 Future Enhancements

* Deploy on cloud platforms
* Improve detection accuracy with larger dataset
* Add tracking for vehicles
* Integrate traffic analysis
* Mobile application support

---

## 📌 Conclusion

This project demonstrates an efficient approach to real-time vehicle detection using deep learning. It can be extended for smart traffic systems, surveillance, and autonomous driving applications.

---


