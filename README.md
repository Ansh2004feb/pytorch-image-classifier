# 🤖 PyTorch Image Classifier

AI-powered image classification web app using PyTorch and FastAPI.

## ✨ Features
- Upload any image, get AI predictions
- Top 5 results with confidence scores
- Pre-trained ResNet18 model (1000 categories)
- Beautiful responsive UI

## 🛠️ Tech Stack
- PyTorch, torchvision (AI)
- FastAPI, Uvicorn (Backend)
- HTML, CSS, JavaScript (Frontend)

## 🚀 Quick Start
```bash
# Setup
python -m venv venv
venv\Scripts\activate     # Windows
source venv/bin/activate  # Mac/Linux

# Install
pip install -r requirements.txt

# Run
uvicorn main:app --reload

# Open
http://localhost:8000
