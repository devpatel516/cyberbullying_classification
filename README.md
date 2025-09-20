# Cyberbullying Classification with PyTorch

A neural network implementation for detecting cyberbullying in text using PyTorch. This project demonstrates how to build, train, and evaluate a deep learning model for text classification tasks.

![PyTorch](https://img.shields.io/badge/PyTorch-%2523EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Machine Learning](https://img.shields.io/badge/Machine%2520Learning-%252300599C.svg?style=for-the-badge&logo=python&logoColor=white)

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Features](#-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Architecture](#-model-architecture)
- [Training Process](#-training-process)
- [Results](#-results)
- [Customization](#-customization)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

---

## 📖 Overview
This project implements a neural network classifier to detect cyberbullying in text messages.  
The model uses **TF-IDF features** for text representation and a **fully connected neural network** for classification.  
The implementation includes data preprocessing, model training, evaluation, and visualization of results.

---

## ✨ Features
- Text preprocessing and cleaning  
- TF-IDF feature extraction  
- Custom PyTorch neural network implementation  
- Training progress visualization  
- Model evaluation metrics  
- Confusion matrix visualization  
- Prediction function for new text  

---

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- PyTorch  
- Scikit-learn  
- Pandas  
- NumPy  
- Matplotlib  
- Seaborn  

### Install Dependencies
```bash
pip install torch sklearn pandas numpy matplotlib seaborn
```

---

## 🚀 Usage

### Basic Usage
Clone the repository:
```bash
git clone https://github.com/yourusername/cyberbullying-classification.git
cd cyberbullying-classification
```

Prepare your dataset in CSV format with **'text'** and **'label'** columns.

Run the main script:
```bash
python cyberbullying_classifier.py
```

### Custom Dataset
Replace the sample data with your own dataset:
```python
# Load your dataset
df = pd.read_csv('your_dataset.csv')
```

### Making Predictions
Use the trained model to classify new text:
```python
# After training
test_text = "You're completely useless and nobody likes you"
prediction, confidence = predict_cyberbullying(test_text)
print(f"Prediction: {prediction} (Confidence: {confidence:.2f})")
```

---

## 🧠 Model Architecture
The neural network consists of:

- **Input layer**: TF-IDF features (default: 5000)
- **Hidden layer**: 128 neurons with ReLU activation
- **Dropout layer**: 50% dropout for regularization
- **Output layer**: 2 neurons (binary classification) with softmax activation

```
Input (5000 features) → Hidden (128 neurons) → ReLU → Dropout(0.5) → Output (2 neurons)
```

---

## 📊 Training Process
The model is trained with:

- **Loss function**: CrossEntropyLoss  
- **Optimizer**: Adam (learning rate = 0.001)  
- **Batch size**: 2  
- **Epochs**: 50  

Training progress including **loss** and **accuracy** is tracked and visualized.

---

## 📈 Results
After training, the model provides:

- **Test accuracy**  
- **Classification report** (precision, recall, F1-score)  
- **Confusion matrix visualization**  
- **Training history plots**  

---

## 🎨 Customization

### Modify Model Architecture
Change the neural network structure in the `CyberbullyingNN` class:
```python
class CyberbullyingNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(CyberbullyingNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)  # Change dropout rate
        self.fc2 = nn.Linear(hidden_size, hidden_size//2)  # Additional layer
        self.fc3 = nn.Linear(hidden_size//2, num_classes)
    
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out
```

### Adjust Training Parameters
```python
# Change these values
hidden_size = 256
num_epochs = 100
learning_rate = 0.0005
batch_size = 4
```

---

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the project  
2. Create your feature branch: `git checkout -b feature/AmazingFeature`  
3. Commit your changes: `git commit -m 'Add some AmazingFeature'`  
4. Push to the branch: `git push origin feature/AmazingFeature`  
5. Open a Pull Request  

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments
- PyTorch team for the excellent deep learning framework  
- Scikit-learn for text processing utilities  
- The research community for cyberbullying detection methodologies  

---

<div align="center">
Made with ❤️ and PyTorch
</div>
