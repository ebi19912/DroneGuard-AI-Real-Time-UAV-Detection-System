# 🛸 DroneGuard AI: Real-Time UAV & Drone Detection System

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Open In Colab](https://img.shields.io/badge/Colab-Open%20Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ebi19912/AI/blob/main/YOLO_Drone_Detection.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

> **DroneGuard AI** is a computer vision and deep learning pipeline designed to detect Unmanned Aerial Vehicles (UAVs / Drones) in real time using a fine-tuned **YOLOv8 Nano** model trained on high-resolution aerial and ground-to-air imagery.

---

## 🌐 Table of Contents / فهرست مطالب
- [English Documentation](#-english-documentation)
  - [Overview](#-overview)
  - [Sample Detection Result](#-sample-detection-result)
  - [Key Features](#-key-features)
  - [Dataset Information](#-dataset-information)
  - [Training & Pipeline Configuration](#-training--pipeline-configuration)
  - [Model Performance & Evaluation](#-model-performance--evaluation)
  - [Getting Started & Usage](#-getting-started--usage)
  - [Project Structure](#-project-structure)
- [راهنمای فارسی (Persian Documentation)](#-راهنمای-فارسی-persian-documentation)
  - [معرفی پروژه](#-معرفی-پروژه)
  - [نمونه تصویر تشخیص پهپاد](#-نمونه-تصویر-تشخیص-پهپاد)
  - [ویژگی‌های کلیدی](#-ویژگیهای-کلیدی)
  - [مشخصات دیتاست](#-مشخصات-دیتاست)
  - [پیکربندی و مراحل آموزش](#-پیکربندی-و-مراحل-آموزش)
  - [معیارهای ارزیابی و نتایج مدل](#-معیارهای-ارزیابی-و-نتایج-مدل)
  - [راهنمای نصب و اجرا](#-راهنمای-نصب-و-اجرا)
  - [ساختار فایل‌های پروژه](#-ساختار-فایلهای-پروژه)

---

# 🇬🇧 English Documentation

## 📌 Overview
Unmanned Aerial Vehicles (UAVs) pose emerging security, privacy, and airspace surveillance challenges. This project provides an end-to-end pipeline to train, validate, and deploy a state-of-the-art **YOLOv8** object detector optimized for detecting drones under various environmental conditions (different lighting, altitudes, complex sky/canopy backgrounds, and varying distances).

---

## 🎯 Sample Detection Result

Below is an inference result demonstrating the model identifying a drone in flight against complex natural backgrounds:

<p align="center">
  <img src="assets/drone_detection_sample.png" alt="DroneGuard AI - UAV Detection Sample" width="850"/>
</p>
<p align="center"><em>Figure 1: UAV detection inference output with bounding box and confidence score (Confidence: 0.80).</em></p>

---

## ✨ Key Features
- **Real-Time Detection**: Ultra-fast inference (~7.7 ms per frame on GPU), making it suitable for edge devices, security systems, and live camera streams.
- **High-Resolution Processing**: Trained at `imgsz=1500` to maintain fine-grained spatial features for detecting small and distant UAVs.
- **Lightweight Architecture**: Based on YOLOv8n (Nano) with a model weight footprint of only **~6.5 MB**.
- **Robust Performance**: Achieves **86.8% mAP@50** and **85.0% Precision** on the validation benchmark.
- **Ready for Google Colab**: Includes automated Kaggle dataset fetching, data organization, model training, and interactive image prediction.

---

## 📊 Dataset Information
The model was trained and evaluated on the [Kaggle YOLO Drone Detection Dataset](https://www.kaggle.com/datasets/muki2003/yolo-drone-detection-dataset):

| Split | Number of Images | Number of Labels | Description |
| :--- | :---: | :---: | :--- |
| **Train Set** | 1,012 | 1,012 | High-resolution drone images with bounding box annotations |
| **Validation Set** | 347 | 347 | Diverse unseen test scenarios |
| **Total** | **1,359** | **1,359** | Single class: `drone` |

### Dataset Directory Structure
```text
drone_dataset/
├── train/
│   ├── images/   # 1,012 training images (.jpg, .png)
│   └── labels/   # 1,012 YOLO format annotations (.txt)
└── valid/
    ├── images/   # 347 validation images (.jpg, .png)
    └── labels/   # 347 YOLO format annotations (.txt)
```

---

## ⚙️ Training & Pipeline Configuration

### Training Parameters
- **Base Architecture**: `yolov8n.pt` (Pretrained on COCO)
- **Epochs**: `100`
- **Image Size (`imgsz`)**: `1500`
- **Hardware Acceleration**: CUDA GPU (Google Colab T4)
- **Framework**: `Ultralytics YOLOv8` & `PyTorch`

### YAML Configuration (`data.yaml`)
```yaml
train: /content/drone_dataset/drone_dataset/train/images
val: /content/drone_dataset/drone_dataset/valid/images

nc: 1
names: ['drone']
```

---

## 📈 Model Performance & Evaluation

The fine-tuned model achieved the following metrics across the validation dataset:

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Precision (P)** | **85.0%** (`0.850`) | High reliability with minimal false positives |
| **Recall (R)** | **81.0%** (`0.810`) | High detection rate across varying drone scales |
| **mAP@50** | **86.8%** (`0.868`) | Mean Average Precision at IoU threshold 0.50 |
| **mAP@50-95** | **39.0%** (`0.390`) | Strict Average Precision across IoU 0.50 to 0.95 |
| **Inference Time** | **~7.7 ms** | Per-image latency on CUDA GPU |
| **Preprocess Time** | **~0.7 ms** | Image scaling and normalization |
| **Postprocess Time** | **~2.1 ms** | Non-Maximum Suppression (NMS) |

---

## 🚀 Getting Started & Usage

### 1. Run in Google Colab (Recommended)
You can open and execute the entire pipeline with one click:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ebi19912/AI/blob/main/YOLO_Drone_Detection.ipynb)

1. Upload your `kaggle.json` API token when prompted to download the dataset.
2. The notebook will automatically partition the data, generate directories, and train YOLOv8.
3. Test custom images by running the interactive inference cell.

### 2. Local Environment Setup

#### Clone the repository:
```bash
git clone https://github.com/ebi19912/DroneGuard-AI-Real-Time-UAV-Detection-System.git
cd DroneGuard-AI-Real-Time-UAV-Detection-System
```

#### Install dependencies:
```bash
pip install ultralytics torch torchvision
```

#### Perform Inference on an image:
```python
from ultralytics import YOLO

# Load the trained model weights
model = YOLO('runs/detect/train4/weights/best.pt')

# Run inference
results = model('path/to/test_image.jpg')

# Show detection results
for r in results:
    r.show()
```

---

## 📁 Project Structure
```text
DroneGuard-AI-Real-Time-UAV-Detection-System/
├── assets/
│   ├── drone_detection_sample.png   # Sample output image included in README
│   ├── sample_detection_1.png       # Additional detection sample
│   └── sample_detection_2.png       # Detection sample output
├── YOLO_Drone_Detection.ipynb       # Complete Jupyter/Colab training notebook
└── README.md                        # Bilingual Project Documentation
```

---
---

# 🇮🇷 راهنمای فارسی (Persian Documentation)

## 📌 معرفی پروژه
سیستم **DroneGuard AI** یک سامانه مبتنی بر بینایی ماشین و یادگیری عمیق برای **شناسایی و ردیابی بلادرنگ (Real-Time) انواع ریزپرنده‌ها، پهپادها و کوادکوپترها (UAV/Drones)** است. در این پروژه، مدل پیشرفته **YOLOv8 Nano** با استفاده از تصاویر هوایی و زمینی با وضوح بالا آموزش دیده و بهینه‌سازی شده است تا بتواند در شرایط نوری و محیطی گوناگون پهپادها را با سرعت و دقت بسیار بالا شناسایی کند.

---

## 🎯 نمونه تصویر تشخیص پهپاد

در تصویر زیر، خروجی تشخیص مدل بر روی یک تصویر تست نمونه آورده شده است که در آن پهپاد در آسمان و در پس‌زمینه درختان با موفقیت شناسایی شده است:

<p align="center">
  <img src="assets/drone_detection_sample.png" alt="نمونه خروجی سیستم تشخیص پهپاد" width="850"/>
</p>
<p align="center"><em>تصویر ۱: نمونه خروجی مدل و رسم Bounding Box دور پهپاد به همراه درصد اطمینان (Confidence: 0.80).</em></p>

---

## ✨ ویژگی‌های کلیدی
- **سرعت استنتاج بالا (Real-Time)**: پردازش هر فریم در حدود **۷.۷ میلی‌ثانیه** روی پردازنده گرافیکی (GPU)، مناسب برای سامانه‌های پایش تصویری و سیستم‌های نظارتی بلادرنگ.
- **پردازش با کیفیت بالا (`imgsz=1500`)**: آموزش مدل بر روی ابعاد بزرگ تصاویر برای تشخیص دقیق پهپادهای دوردست و کوچک در آسمان.
- **مدل فوق‌العاده سبک و کم‌حجم**: وزن فایل نهایی مدل تنها **۶.۵ مگابایت** است که قابلیت پیاده‌سازی روی سیستم‌های تعبیه‌شده (Edge Devices / Raspberry Pi / Jetson) را فراهم می‌کند.
- **دقت و اتکاپذیری بالا**: کسب معیار **mAP@50 برابر با ۸۶.۸٪** و **دقت (Precision) برابر با ۸۵.۰٪**.
- **نوت‌بوک آماده اجرا**: شامل کلیه مراحل دانلود دیتاست، پیش‌پردازش، تفکیک داده‌ها، آموزش ۱۰۰ دوره‌ای و تست تعاملی تصاویر جدید.

---

## 📊 مشخصات دیتاست
برای آموزش این مدل از دیتاست [Kaggle YOLO Drone Detection Dataset](https://www.kaggle.com/datasets/muki2003/yolo-drone-detection-dataset) استفاده شده است:

| بخش داده | تعداد تصاویر | تعداد برچسب‌ها | توضیحات |
| :--- | :---: | :---: | :--- |
| **مجموعه آموزش (Train)** | ۱,۰۱۲ | ۱,۰۱۲ | تصاویر با کیفیت پهپاد به همراه مختصات Bounding Box |
| **مجموعه اعتبارسنجی (Valid)** | ۳۴۷ | ۳۴۷ | تصاویر تست برای بررسی تعمیم‌پذیری مدل |
| **مجموع** | **۱,۳۵۹** | **۱,۳۵۹** | کلاس تک‌گانه: `drone` |

---

## ⚙️ پیکربندی و مراحل آموزش

### پارامترهای آموزش (Training Parameters)
- **مدل پایه**: `yolov8n.pt` (پیش‌آموزش‌دیده روی داده‌های COCO)
- **تعداد دوره‌ها (Epochs)**: `100`
- **رزولوشن تصویر ورودی (`imgsz`)**: `1500`
- **محیط سخت‌افزاری**: پردازنده گرافیکی Nvidia T4 در محیط Google Colab
- **کتابخانه‌های اصلی**: `Ultralytics YOLO` و `PyTorch`

### فایل پیکربندی داده‌ها (`data.yaml`)
```yaml
train: /content/drone_dataset/drone_dataset/train/images
val: /content/drone_dataset/drone_dataset/valid/images

nc: 1
names: ['drone']
```

---

## 📈 معیارهای ارزیابی و نتایج مدل

نتایج به‌دست‌آمده بر روی داده‌های اعتبارسنجی پس از ۱۰۰ دوره آموزش به شرح زیر است:

| معیار ارزیابی (Metric) | مقدار | توضیحات |
| :--- | :---: | :--- |
| **دقت (Precision)** | **۸۵.۰٪** (`0.850`) | نرخ پایین هشدارهای کاذب (False Positives) |
| **فراخوانی (Recall)** | **۸۱.۰٪** (`0.810`) | قدرت بالا در یافتن پهپادها در فواصل مختلف |
| **mAP@50** | **۸۶.۸٪** (`0.868`) | میانگین دقت میانگین در آستانه تطابق ۵۰ درصد |
| **mAP@50-95** | **۳۹.۰٪** (`0.390`) | میانگین دقت در آستانه‌های مختلف IoU (از ۵۰ تا ۹۵ درصد) |
| **زمان استنتاج (Inference Time)** | **۷.۷ میلی‌ثانیه** | زمان پردازش هر فریم روی پردازنده گرافیکی |
| **زمان پیش‌پردازش (Pre-process)** | **۰.۷ میلی‌ثانیه** | تغییر ابعاد و نرمال‌سازی تصویر |
| **زمان پس‌پردازش (Post-process)** | **۲.۱ میلی‌ثانیه** | اعمال الگوریتم NMS و فیلتر خروجی‌ها |

---

## 🚀 راهنمای نصب و اجرا

### ۱. اجرا در گوگل کولب (Google Colab)
برای اجرای سریع و بدون نیاز به سخت‌افزار محلی، کافیست روی نشان زیر کلیک کنید:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ebi19912/AI/blob/main/YOLO_Drone_Detection.ipynb)

1. فایل `kaggle.json` خود را هنگام درخواست بارگذاری کنید تا دیتاست به صورت خودکار دانلود شود.
2. سلول‌ها را به ترتیب اجرا نمایید تا پوشه‌بندی و آموزش آغاز شود.
3. در سلول‌های انتهایی، تصاویر دلخواه خود را آپلود کرده و خروجی مدل را مشاهده نمایید.

### ۲. اجرای محلی (Local Environment)

#### کلون کردن مخزن:
```bash
git clone https://github.com/ebi19912/DroneGuard-AI-Real-Time-UAV-Detection-System.git
cd DroneGuard-AI-Real-Time-UAV-Detection-System
```

#### نصب پیش‌نیازها:
```bash
pip install ultralytics torch torchvision
```

#### اجرای تست روی تصویر با پایتون:
```python
from ultralytics import YOLO

# بارگذاری وزن‌های بهترین مدل آموزش دیده
model = YOLO('runs/detect/train4/weights/best.pt')

# اجرای تشخیص روی تصویر
results = model('path/to/your_drone_image.jpg')

# نمایش نتیجه
for r in results:
    r.show()
```

---

## 📁 ساختار فایل‌های پروژه
```text
DroneGuard-AI-Real-Time-UAV-Detection-System/
├── assets/
│   ├── drone_detection_sample.png   # تصویر نمونه خروجی استفاده‌شده در README
│   ├── sample_detection_1.png       # نمونه تصویر دیگر از خروجی مدل
│   └── sample_detection_2.png       # تصویر استخراج‌شده خروجی مدل
├── YOLO_Drone_Detection.ipynb       # نوت‌بوک کامل آموزش و تست مدل YOLOv8
└── README.md                        # راهنمای جامع پروژه به دو زبان انگلیسی و فارسی
```

---

## 📄 لایسنس (License)
این پروژه تحت مجوز **MIT** منتشر شده است و استفاده از آن برای اهداف آموزشی و پژوهشی آزاد است.
