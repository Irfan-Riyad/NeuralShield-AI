<div align="center">
  
# 🛡️ NeuralShield AI

**Enterprise AIOps Platform: Real-Time Anomaly Detection & Autonomous Remediation Engine**

[![Python Version](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E.svg?logo=scikit-learn)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00.svg?logo=tensorflow)](https://www.tensorflow.org/)
[![Gemini](https://img.shields.io/badge/Agentic_AI-Gemini_2.0-8E75B2.svg?logo=google)](https://ai.google.dev/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker)](https://www.docker.com/)

*An end-to-end Machine Learning pipeline demonstrating MLOps maturity, deep learning architectures, and Agentic LLM integration for automated IT Operations.*

</div>

---

## 📑 Table of Contents
- [About The Project & Its Value](#-about-the-project--its-value)
- [System Architecture & Workflow](#-system-architecture--workflow)
- [What's New: Agentic AI](#-whats-new-agentic-ai-integration)
- [Technology Stack](#-technology-stack)
- [Local Installation](#-local-installation)
- [API Usage Guide](#-api-usage-guide)
- [Docker & Render Cloud Deployment](#-docker--render-cloud-deployment)
- [CI/CD Pipeline](#-cicd-pipeline)

---

## 🧠 About The Project & Its Value

**NeuralShield AI** is a production-ready, highly scalable microservice designed to act as an intelligent guardian for enterprise systems. It ingests continuous time-series data streams (e.g., server telemetry, network traffic, IoT sensor metrics) and intelligently processes them. 

**Why is this project highly valuable?**
Most AI projects stop at a Jupyter Notebook. This project demonstrates full, enterprise-grade **MLOps (Machine Learning Operations)**. It proves expertise in:
1. **End-to-End System Design:** From data ingestion and complex ML models to a sleek, real-time frontend dashboard.
2. **Double-Layered Security AI:** Moving beyond basic algorithms by combining tree-based logic with deep learning to reduce false positives.
3. **Agentic AI:** Utilizing LLMs not just as chatbots, but as autonomous systems that solve real infrastructure problems by writing code.
4. **DevOps Maturity:** Featuring Docker containerization, GitHub Actions CI/CD pipelines, and 1-click cloud deployment.

---

## 🏗️ System Architecture & Workflow

The platform operates as a centralized API service, utilizing a robust asynchronous architecture. 

### How The Full Project Works:
1. **Data Ingestion:** The REST API safely ingests time-series payloads via Pydantic validation.
2. **Automated Feature Engineering:** A preprocessor automatically extracts complex temporal features (rolling statistics, z-scores, lag features).
3. **Double-Layered Ensemble Detection:** 
   - *Isolation Forest (Tree-based):* Rapidly identifies statistical outliers.
   - *LSTM Autoencoder (Deep Learning):* Analyzes sequential context and calculates reconstruction errors.
   - *Aggregation:* Scores are weighted (60% Forest / 40% Autoencoder) to produce a high-confidence severity score.
4. **Agentic AI Diagnostic Engine:** When an anomaly is detected, the event data is sent to the integrated `AIOpsAgent` (powered by **Gemini 2.0 Flash**). 
5. **XGBoost Forecaster:** Simultaneously predicts future metric trajectories.

### Architecture Diagram
```mermaid
graph TD
    Client[Enterprise Dashboard] -->|Telemetry JSON| API(FastAPI Microservice)
    API --> Preprocessor[Feature Engineering Pipeline]
    
    Preprocessor --> IF[Isolation Forest]
    Preprocessor --> LSTM[LSTM Autoencoder]
    Preprocessor --> XGB[XGBoost Forecaster]
    
    IF --> Ensemble{Ensemble Logic}
    LSTM --> Ensemble
    
    Ensemble --> |Anomaly Event| AIOps[Gemini AIOps Agent]
    
    AIOps --> |Diagnosis & Bash Script| API
    XGB --> |Forecasting Data| API
    
    API --> |Aggregated JSON Response| Client
```

---

## 🤖 What's New: Agentic AI Integration

Traditional anomaly detection systems only trigger an alert, leaving human engineers to figure out what went wrong. **NeuralShield AI** introduces an autonomous **Generative AI Diagnostics Agent** using the new Google GenAI SDK.

When a critical anomaly occurs, the system automatically feeds the data context (severity, metrics, trends) into **Gemini 2.0 Flash**. Gemini acts as an elite DevOps engineer, instantly returning:
1. A highly technical **root-cause diagnosis**.
2. A customized, secure **Bash remediation script** to immediately fix the issue (e.g., restarting services, blocking DDoS IP addresses, clearing memory).

---

## 🛠 Technology Stack

- **Backend & API:** Python 3.11, FastAPI, Uvicorn, Pydantic
- **Machine Learning:** Scikit-Learn, TensorFlow/Keras, XGBoost, Pandas, NumPy
- **Generative AI:** Google GenAI (Gemini 2.0 Flash)
- **Frontend UI:** HTML5, CSS3, JavaScript, Chart.js (Glassmorphism UI)
- **DevOps & MLOps:** Docker, Docker Compose, GitHub Actions, Render

---

## 🚀 Local Installation

### 1. Prerequisites
- Python 3.11+
- Git

### 2. Setup
Clone the repository and set up your virtual environment.
```bash
git clone https://github.com/yourusername/neuralshield-ai.git
cd neuralshield-ai
python -m venv venv
venv\Scripts\activate   # (Windows)
# source venv/bin/activate (macOS/Linux)
pip install -r requirements.txt
```

### 3. API Keys & Environment
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

### 4. Train Models & Start Server
```bash
python -m app.ml.train_pipeline
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Navigate to **http://127.0.0.1:8000** to view the live dashboard.

---

## 🔌 API Usage Guide

All API endpoints require authentication via the `X-API-Key` header. *(Default dev key: `neuralshield-dev-key-2024`)*

### 1. Anomaly Detection with Agentic Insights
Identify unusual patterns and receive AI-generated diagnoses.
```bash
curl -X POST http://localhost:8000/api/v1/detect \
  -H "Content-Type: application/json" \
  -H "X-API-Key: neuralshield-dev-key-2024" \
  -d '{
    "values": [50.1, 51.3, 49.8, 95.0, 50.5, 48.9, 51.7]
  }'
```

### 2. Time-Series Forecasting
Predict future system metrics.
```bash
curl -X POST http://localhost:8000/api/v1/forecast \
  -H "Content-Type: application/json" \
  -H "X-API-Key: neuralshield-dev-key-2024" \
  -d '{
    "values": [50.1, 51.3, 49.8, 52.1, 50.5, 48.9, 51.7],
    "horizon": 5
  }'
```

---

## 🐳 Docker & Render Cloud Deployment

The project is fully containerized and cloud-ready out of the box.

### Run with Docker Compose (Local)
```bash
docker-compose up --build
```

### 1-Click Cloud Deployment (Render.com)
This project includes a `render.yaml` Blueprint for instant deployment on [Render](https://render.com/).
1. Push this repository to your GitHub.
2. Log in to Render and select **New > Blueprint**.
3. Connect your repository. Render will automatically detect the config, build the Docker container, and deploy the high-performance API to the cloud.

---

## 🔄 CI/CD Pipeline

A comprehensive GitHub Actions workflow (`.github/workflows/ci-cd.yml`) is included. On every `push` or `pull_request` to the `main` branch, the pipeline executes:
1. **Linting:** Code quality checks using `flake8`.
2. **Testing:** Executes 29 automated tests using `pytest` with coverage reporting.
3. **Docker Build:** Builds the production image to ensure no build failures.
4. **Deploy:** Triggers a webhook to auto-deploy the latest version to the cloud server.

---

<p align="center">
  <b>Built with modern engineering principles to solve real-world reliability challenges.</b>
</p>
