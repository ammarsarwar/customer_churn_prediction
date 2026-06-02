# Customer Churn Prediction System

This repository contains a modular machine learning system designed to predict customer churn for a subscription-based service. The project utilizes both structured customer profile data and unstructured support ticket text to identify high-risk accounts.

## Project Architecture

The project is structured following clean-code practices for machine learning systems:

```text
customer_churn_prediction/
│
├── api/
│   └── app.py                 # FastAPI application for model serving
│
├── data/
│   ├── raw/                   # Generated raw CSV datasets (Git ignored)
│   └── processed/             # Processed NumPy arrays (Git ignored)
│
├── models/                    # Saved preprocessing assets and trained models (Git ignored)
│
├── src/
│   ├── generate_data.py       # Simulates synthetic raw data
│   ├── data_preprocessing.py  # Cleans, transforms, and splits data
│   ├── model_training.py      # Trains and tunes the classification model
│   └── monitoring.py          # Monitors data drift and triggers retraining
│
├── .gitignore
├── README.md
└── requirements.txt
System Workflow
Data Generation: Simulates realistic demographic data joined with unstructured text logs representing customer support requests.
Preprocessing Pipeline:
Cleans categorical values via One-Hot Encoding.
Scales continuous numerical features.
Converts unstructured text into numerical representations using TF-IDF.
Saves fitted transformation parameters separately to avoid data leakage.
Model Optimization: Trains a Random Forest Classifier and performs a hyperparameter search using GridSearchCV to optimize the F1-score.
Deployment: Exposes the trained model via a FastAPI endpoint for real-time predictions.
Monitoring: Performs statistical tests (Kolmogorov-Smirnov test) to detect data drift in production features and monitors model metrics, automatically initiating retraining if performance degrades.
Installation and Setup
1. Clone the Repository
code
Bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
2. Create and Activate Virtual Environment
code
Bash
# Create environment
python -m venv venv

# Activate on macOS/Linux
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
3. Install Dependencies
code
Bash
pip install -r requirements.txt
How to Run the Pipeline
Run the scripts in order from the project root directory:
Step 1: Generate Synthetic Data
code
Bash
python src/generate_data.py
Step 2: Run Data Preprocessing
code
Bash
python src/data_preprocessing.py
Step 3: Train and Optimize Model
code
Bash
python src/model_training.py
Step 4: Run Monitoring Simulation
code
Bash
python src/monitoring.py
Real-Time Inference (Model Serving)
To launch the web service API locally, execute:
code
Bash
uvicorn api.app:app --reload
Once running, navigate to http://127.0.0.1:8000/docs in your browser to access the interactive Swagger documentation, where you can submit test payloads and receive predictions.
code
Code
---

### Step 3: Pushing to GitHub

Now that your files are ready, here are the terminal commands to push your project to a new repository on GitHub:

1.  **Initialize Git in your folder:**
    ```bash
    git init
    ```
2.  **Stage all files (the `.gitignore` will ensure only the correct files are added):**
    ```bash
    git add .
    ```
3.  **Confirm which files are being tracked (you should not see any files inside `data/` or `models/` being added, only your script files):**
    ```bash
    git status
    ```
4.  **Create your first commit:**
    ```bash
    git commit -m "Initial commit: Modular machine learning system with preprocessing, training, API, and monitoring"
    ```
5.  **Rename your default branch to main:**
    ```bash
    git branch -M main
    ```
6.  **Link your local repository to your GitHub repository** (create a blank repository on GitHub first to get your specific URL):
    ```bash
    git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
    ```
7.  **Push your code:**
    ```bash
    git push -u origin main
    ```

Let me know if you encounter any errors while committing or pushing!