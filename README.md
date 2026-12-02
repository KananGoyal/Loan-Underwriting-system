# AI-Powered Loan Underwriting & Risk Analysis System

An end-to-end loan underwriting project. It predicts how likely an applicant is to default, compares the applicant with similar past borrowers stored in Google BigQuery, and uses Gemini to explain the risk in simple words. A React dashboard and a FastAPI backend tie everything together.

Built as a 2-person team project for the Google Cloud Gen AI Academy (APAC) hackathon.

---

## My Contribution

I worked on the data and cloud side of this project:

- Data cleaning and preprocessing of the Kaggle dataset (`clean_data.py`)
- Training the risk model (`train.py`) and the scoring service (`scoring_service.py`)
- Loading the data into Google BigQuery and writing the cohort query (`cloud_upload.py`)
- Using cuDF / RAPIDS for faster data loading and preprocessing, plus the CPU vs GPU benchmark script (`gpu_benchmark.py`)

My teammate worked on the Gemini explanation and decision logic and the first Streamlit dashboard. The React frontend and the FastAPI server were added later to connect everything.

---

## What It Does

1. **Risk score:** a Random Forest model gives a default probability between 0 and 1.
2. **Cohort check:** BigQuery is queried for past applicants with similar income and the same number of credit lines, to get their real default rate.
3. **Explanation:** Gemini writes a short, plain-language reason for the risk.
4. **Recommendation:** the system suggests Approve, Manual Review or Decline with a confidence level.

If BigQuery or Gemini is not reachable, the app does not crash. It falls back to a local cache / local CSV for the cohort rate and to a rule-based explanation.

---

## System Architecture

```mermaid
graph TD
    A[Raw Kaggle Data] -->|Cleaning| B(clean_data.csv)
    B -->|Training| C(Random Forest Model)
    B -->|Upload| D[(Google BigQuery)]
    C -->|Risk score| E[Scoring Service]
    D -->|Cohort default rate| E
    E --> F[Gemini: Risk Explanation]
    F --> G[Decision Engine]
    G --> H[FastAPI Backend]
    H --> I[React Dashboard]
    H --> J[Streamlit Dashboard]
```

---

## Results

| Item | Value |
|---|---|
| Dataset | Kaggle "Give Me Some Credit" (150,000 applicants, about 6.7% defaults) |
| Model | Random Forest (200 trees, max depth 12, min leaf size 50, balanced class weights) |
| Split | 80% train / 20% test, stratified, `random_state=42` |
| ROC-AUC on test set | **0.88** (all 10 features) |

Most important features: number of times 30-59 days late, number of times 90+ days late, revolving credit utilization, and number of times 60-89 days late.

**CPU vs GPU benchmark:** `gpu_benchmark.py` compares pandas and cuDF on feature engineering. The saved chart in `data/` only has the CPU (pandas) timings: 0.04 s for 150,000 rows, 0.79 s for 1.5 million rows and 8.05 s for 15 million rows. The GPU runs are not recorded in that chart yet, so I am not claiming any speed-up number. Run the script on a machine with an NVIDIA GPU and RAPIDS to fill it in.

---

## Tech Stack

- **ML and data:** Python, pandas, scikit-learn, joblib, cuDF / RAPIDS (optional)
- **Cloud:** Google BigQuery
- **Generative AI:** Gemini API (`gemini-2.5-flash-lite`)
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Frontend:** React, TypeScript, Vite, Tailwind CSS, and an alternative Streamlit app

---

## Project Structure

```
├── data/                       # Local data (not stored in the repo, see Getting the Data)
├── frontend/                   # React + Vite + TypeScript client
│   └── src/ (pages, components, services)
├── src/
│   ├── person_a/               # Data and ML side
│   │   ├── clean_data.py       # Cleaning and preprocessing
│   │   ├── train.py            # Model training
│   │   ├── cloud_upload.py     # Load data into BigQuery
│   │   ├── scoring_service.py  # Risk score + BigQuery cohort rate
│   │   └── gpu_benchmark.py    # pandas vs cuDF benchmark
│   ├── person_b/               # AI and app side
│   │   ├── explain_api.py      # Gemini risk explanation
│   │   ├── decision_engine.py  # Approve / Manual Review / Decline
│   │   └── app.py              # Streamlit dashboard
│   └── server.py               # FastAPI backend
├── tests/                      # Integration test
├── loan_underwriting_pipeline.ipynb
└── requirements.txt
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm
- A Google Cloud project with BigQuery enabled, and `gcloud` installed
- A Gemini API key

### 1. Getting the Data
The data files are not stored in this repo. Download `cs-training.csv` from the Kaggle competition [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) and put it in the `data/` folder.

### 2. Environment Setup
Create a `.env` file in the project root:

```ini
GEMINI_API_KEY=your_gemini_api_key
GCP_PROJECT_ID=your_gcp_project_id
```

Log in to Google Cloud:

```bash
gcloud auth application-default login
```

### 3. Install and Run the Data Pipeline

```bash
pip install -r requirements.txt

python src/person_a/clean_data.py     # creates data/clean_data.csv
python src/person_a/train.py          # trains the model, saves data/model.pkl
python src/person_a/cloud_upload.py   # loads the clean data into BigQuery
```

### 4. Start the Backend

```bash
python -m uvicorn src.server:app --host 127.0.0.1 --port 8000 --reload
```

API docs: http://127.0.0.1:8000/docs

### 5. Start the React Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5174

### 6. (Optional) Streamlit Dashboard

```bash
python -m streamlit run src/person_b/app.py
```

### 7. Run the Integration Test

```bash
python tests/test_full_chain.py
```

This test needs your Gemini key and Google Cloud login, and it can run slowly because of API rate limits.

---

## API

`POST /api/evaluate` takes the applicant details (income, debt ratio, credit lines, delinquencies, dependents) and returns the risk score, cohort default rate, explanation, recommendation and confidence.

`GET /api/health` is a simple health check.

---

## Known Limitations

I want to be clear about what this project is and is not:

- **It is a learning / hackathon project, not a real lending system.** The data is public Kaggle data.
- **The live API sends only 5 inputs to the model** (income, debt ratio, credit lines, delinquencies, dependents). The other model features, such as 30-59 and 60-89 days late and credit utilization, are filled with default values. Because of this, live predictions are less accurate than the 0.88 AUC on the test set. When I tested a model trained on only those 5 inputs, the AUC was about 0.68.
- **The recommendation is based on the text written by Gemini**, not directly on the risk score. A rule-based decision on the score would be safer.
- **The cohort default rate matches only on income and credit lines**, so it stays close to the average default rate (about 6%) and does not separate low-risk and high-risk applicants well.
- **Some fields in the dashboard are demo placeholders:** the history table, the similar-borrowers count, LTV and the confidence percentages. They are not calculated from real data.
- The Gemini explanation can be wrong, so it should only support a human underwriter, not replace one.

---

## Future Improvements

- Send all model features through the API so live scoring matches the test results
- Make the final decision from the risk score using clear rules, and use Gemini only for the explanation
- Compare Logistic Regression, XGBoost and LightGBM with the Random Forest
- Use parameterized BigQuery queries and restrict CORS to the frontend URL
- Add unit tests with pytest and a GitHub Actions workflow
- Add a Dockerfile and use a real database instead of the in-memory history
- Record the GPU benchmark results

---

## Dataset Credit

[Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit), Kaggle.