# Industrial Image Anomaly Detection

## 📌 Overview
This project is a course assignment on **Computer Vision at Phenikaa University**, focusing on anomaly detection in industrial images.  
We explored and implemented two cutting-edge models:  
- **EfficientAD**: Student-Teacher architecture with Autoencoder for local/logical anomalies.  
- **SimpleNet**: Leveraging pre-trained ResNet features and Gaussian noise for anomaly generation.  

The goal is to apply these models in production lines (e.g., detecting cracked peanut shells) to ensure quality control, process optimization, and compliance with standards.  
The project covers **model analysis, dataset creation, training, and evaluation**.

---

## 🔑 Key Components

### 📖 Field Overview
- Anomaly detection tasks & methods: reconstruction-based, synthesizing-based, embedding-based.  
- Benchmark datasets: **MVTec AD, VisA, MVTec LOCO**.

### 🧠 Model Analysis
- **EfficientAD**  
  - Patch Descriptor Network (PDN), lightweight Student-Teacher, Autoencoder for logical anomalies.  
  - Achieved **99.8% AU-ROC** on MVTec AD with **2.2ms latency**.  

- **SimpleNet**  
  - Feature Extractor (ResNet backbone), Adaptor, Anomalous Feature Generator (Gaussian noise), Discriminator.  
  - Achieved **99.6% AU-ROC** on MVTec AD.  

- **Comparison**  
  - EfficientAD excels in logical anomalies & speed.  
  - SimpleNet offers simplicity & general accuracy improvements.

---

## 📷 Custom Dataset
- **Collection**: Filmed peanuts on a simulated conveyor belt (324 frames) extracted via OpenCV.  
- **Processing**: Binary thresholding for background removal, bounding boxes, resize to 256×256px.  
- **Structure**:  
  - Train: 1000 normal images  
  - Test: 30 normal + 30 anomalous  

---

## 🚀 Training & Results
- **EfficientAD** trained on custom data (50,000 epochs, QUADRO RTX 8000 GPU, ~20–25 mins).  
- **Outcomes**:  
  - Accurate detection of shell cracks, especially at boundaries (via local CNNs).  
  - Robust to uneven lighting/resolution.  

---

## ✅ Conclusion & Future Work
- Models approach **near-perfect accuracy**.  
- Future improvements:  
  - Better dataset quality (black conveyor, uniform lighting).  
  - Experiment with other anomaly detection models.  

---

## 🛠️ Technologies Used
- **Language**: Python  
- **Libraries**: PyTorch, OpenCV, NumPy, Pandas  
- **Environment**: GPU-enabled (QUADRO RTX 8000), pre-trained models supported  

---

## ⚡ Installation & Usage

```bash
# Clone the repository
git clone https://github.com/yourusername/industrial-anomaly-detection.git

# Install dependencies
pip install -r requirements.txt

# Train EfficientAD on dataset
python train_efficientad.py --data data/

# Test & visualize anomaly maps
python test.py --data data/
