# 🚀 Codec Technologies – AI Internship 2026

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![ML](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge&logo=scikitlearn)
![DL](https://img.shields.io/badge/Deep%20Learning-TensorFlow-red?style=for-the-badge&logo=tensorflow)
![Status](https://img.shields.io/badge/Internship-Artificial%20Intelligence-purple?style=for-the-badge&logo=openai)

---

## 👤 Intern Details

| Field | Details |
|---|---|
| **Name** | Sourav Hati |
| **College** | Rajdhani College, Bhubaneswar |
| **Program** | Artificial Intelligence Internship |
| **Organization** | Codec Technologies |
| **Duration** | 2 Months (2026) |

---

## 📁 Projects Completed

### 🌤️ Project 1 — Weather Data Analysis & Prediction

> Analyzes 5 years of historical weather data and predicts future temperature trends using Machine Learning.

**📂 Folder:** `project1_weather/`

**🛠️ Tech Stack:**
- Python, Pandas, NumPy
- Scikit-learn (Linear Regression)
- Matplotlib (Visualization)

**✨ Key Features:**
- 5 years of weather data (2020–2024) with temperature, humidity & rainfall
- Feature engineering: rolling averages, seasonal patterns
- Linear Regression model with **93.5% R² accuracy**
- 30-day future temperature forecast
- 3-panel visualization chart

**▶️ How to Run:**
```bash
cd project1_weather
pip install numpy pandas matplotlib scikit-learn
python weather_prediction.py
```

**📊 Output:**

![Weather Chart](project1_weather/weather_analysis_output.png)

---

### 🔢 Project 2 — Handwritten Digit Recognizer (MNIST)

> A Convolutional Neural Network (CNN) trained on the MNIST dataset to recognize handwritten digits 0–9.

**📂 Folder:** `project2_mnist/`

**🛠️ Tech Stack:**
- Python, NumPy
- TensorFlow / Keras (CNN)
- Scikit-learn (Evaluation)
- Matplotlib (Visualization)

**🧠 CNN Architecture:**
```
Input(28×28) → Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dropout(0.3) → Output(10)
```

**✨ Key Features:**
- Trained on 60,000 MNIST images
- ~99% test accuracy with CNN
- Auto-fallback to Random Forest if TensorFlow not available
- Sample predictions grid (correct = 🟢, wrong = 🔴)
- Confusion matrix heatmap
- Per-digit accuracy bar chart

**▶️ How to Run:**
```bash
cd project2_mnist
pip install tensorflow numpy matplotlib scikit-learn
python mnist_digit_recognizer.py
```

**📊 Output:**

![MNIST Chart](project2_mnist/mnist_output.png)

---

## 🗂️ Repository Structure

```
codec-technologies-internship-2026/
│
├── 📁 project1_weather/
│   ├── weather_prediction.py       # Main ML code
│   ├── README.md                   # Project description
│   └── weather_analysis_output.png # Output chart
│
├── 📁 project2_mnist/
│   ├── mnist_digit_recognizer.py   # CNN code
│   ├── README.md                   # Project description
│   └── mnist_output.png            # Output chart
│
└── README.md                       # This file
```

---

## 🧰 Installation (All at Once)

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
```

---

## 📬 Submitted To

**Codec Technologies**
📧 vaishali@codectechnologies.in

---

## 🌟 Also Check Out

[![India Space Lab](https://img.shields.io/badge/Also%20Interning%20At-India%20Space%20Lab-darkblue?style=for-the-badge&logo=rocket)](https://isl.ac.in)

> Currently also completing the **India Space Lab Summer Internship 2026** (Enrollment: ISL-869225) covering Drone Technology, Remote Sensing, GIS & Rocketry.

---

<p align="center">Made with ❤️ by Sourav Hati | Bhubaneswar, Odisha</p>
