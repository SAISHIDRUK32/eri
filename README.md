# Intelligent Post-Attack Information Filtering and Attack Analysis System

ERI helps an investigator find relevant evidence when an incident is buried in SSH, firewall, and web server logs. It normalizes the logs, flags potential incidents with rules, then scores nearby events for relevance to a selected incident. The Streamlit dashboard brings the relevant events, their relationships, and a chronological account together for analyst review.

## Key features

- Ingest and normalize SSH, firewall, and web server logs into a common event schema.
- Detect SSH brute-force activity, port scans, and suspicious web requests with configurable rules.
- Extract 43 features per incident–event pair and score relevance with the bundled Random Forest classifier.
- Correlate related events with weighted evidence and build a directed attack graph.
- Reconstruct a chronological timeline with inferred stages, surface SHAP feature contributions, and produce a deterministic incident summary.

## System architecture

![ERI system architecture showing log ingestion, detection, investigation, database, API, and dashboard](Architecture_Diagrams/System_Architecture.svg)

The [architecture directory](Architecture_Diagrams/) contains the editable figure source and PNG variants.

## How it works

### Part 1 — Rule-based attack detection

FastAPI receives log files, dispatches lines to the appropriate parser, and persists normalized events through SQLAlchemy in SQLite. The detection engine groups repeated SSH failures and firewall activity across time windows, and checks web requests against configured signatures. Detected incidents and their associated evidence are available in the dashboard and API.

### Part 2 — Intelligent post-attack investigation

The system retrieves candidate events using the incident window and related attributes. It scores each incident–event pair on features such as timing, IP and port matches, event type, severity, and session indicators. The default relevance policy assigns scores of 0.70 or higher to high relevance, scores from 0.35 up to 0.70 to review, and lower scores to low relevance.

Weighted correlation uses IP, username, time, port, protocol, session or process, and event-sequence evidence to link events in an attack graph. The timeline orders events by timestamp and annotates inferred stages. SHAP shows which features contributed to relevance scores, and the deterministic summary reports observed activity, evidence gaps, and uncertainty.

## Technology stack

| Layer | Technologies |
| --- | --- |
| API and configuration | Python, FastAPI, Uvicorn, Pydantic, pydantic-settings |
| Dashboard | Streamlit, Streamlit Option Menu, Plotly, Requests |
| Persistence | SQLite, SQLAlchemy |
| Dataset and relevance model | pandas, NumPy, scikit-learn, XGBoost, Joblib |
| Investigation and testing | NetworkX, SHAP, pytest, HTTPX |

## Setup on Windows PowerShell

1. Clone the repository. Use Python 3.13 to match the verified environment.

   ```powershell
   git clone https://github.com/SAISHIDRUK32/eri.git
   Set-Location eri
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Start the backend from the repository root. On first startup it creates `data/processed/eri.db` and applies database migrations.

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

3. Open a second PowerShell terminal in the repository root and start the dashboard.

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
   ```

4. Open the [Streamlit dashboard](http://127.0.0.1:8501) or the [FastAPI documentation](http://127.0.0.1:8000/docs). In **Upload Logs**, select `data/sample/mixed_demo.log`. Run detection in **Analyze Logs**, then open an incident in **Investigation** to inspect relevance, the graph, the timeline, explanations, and the summary.

Defaults and tuning options live in `config.py`. Local environment variables or a local `.env` can override settings such as `BACKEND_PORT` and `DATABASE_URL`. If you change the backend port, set `BACKEND_PORT` in the dashboard terminal to the same value.

## Dataset and model evaluation

The [synthetic log fixtures](data/sample/) are separate from the labeled [relevance dataset](data/ml/). Each labeled row pairs one incident with one candidate event. The generator derives labels from controlled scenario metadata and keeps each scenario in one split. The [feature list](data/ml/features.md) and [label definitions](data/ml/labels.md) describe the dataset.

| Split | Scenarios | Pairs | Relevant | Irrelevant |
| --- | ---: | ---: | ---: | ---: |
| Training | 15 | 507 | 222 | 285 |
| Validation | 5 | 169 | 74 | 95 |
| Held-out test | 5 | 169 | 74 | 95 |
| Total | 25 | 845 | 370 | 475 |

The trainer compares Random Forest, XGBoost, and logistic regression, and reports a rule baseline. It ranks the learned models by validation F1, recall, and area under the precision–recall curve, with Random Forest preferred on a tie. The bundled artifact is a 200-tree Random Forest trained with scikit-learn 1.9.0. Installation pins that version to match the serialized model.

| Bundled model split | Accuracy | Precision | Recall | F1 | PR-AUC (average precision) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Held-out test | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Both splits have 95 true negatives, 74 true positives, and zero false positives or negatives at the evaluation cutoff of 0.50. These scores describe a small, synthetic benchmark. Real-world accuracy remains unmeasured.

To regenerate the fixtures and CSV splits from source, run the following from the repository root. These commands write over the corresponding sample files and splits.

```powershell
.\.venv\Scripts\python.exe data/generate_samples.py
.\.venv\Scripts\python.exe data/ml/generate_dataset.py
```

## Project structure

```text
eri/
├── Architecture_Diagrams/        # SVG, PNG variants, and figure source
├── backend/
│   ├── api/
│   ├── schemas/
│   ├── services/
│   └── main.py                   # FastAPI entry point
├── correlation/                  # Weighted event relationships and graph
├── dashboard/
│   ├── views/
│   ├── api_client.py
│   └── app.py                    # Streamlit entry point
├── data/
│   ├── ml/                       # Grouped splits, documentation, and generator
│   ├── sample/                   # Six synthetic log fixtures
│   └── generate_samples.py
├── database/                     # ORM models, queries, and migrations
├── detection/                    # Rule engine and incident detectors
├── explainability/               # SHAP integration
├── preprocessing/
│   ├── parsers/
│   ├── feature_extractor.py
│   └── normalizer.py
├── relevance/
│   ├── models/
│   │   └── relevance_model.joblib
│   ├── candidate_retriever.py
│   ├── dataset_builder.py
│   ├── feature_engineering.py
│   ├── predictor.py
│   └── trainer.py
├── summarization/
├── tests/
├── timeline/
├── .gitignore
├── README.md
├── config.py
├── pytest.ini
├── requirements.txt
└── run_integration.py
```

## Testing

Run the unit and in-process API tests first. Then run the live integration tests with the launcher, which starts a loopback API with a temporary SQLite database and stops it after pytest exits. The integration module also exercises the Streamlit app through Streamlit's testing API.

```powershell
.\.venv\Scripts\python.exe -m pytest --ignore=tests/test_integration.py
.\.venv\Scripts\python.exe run_integration.py
```

## Limitations and future scope

- The synthetic scenarios are small and structured. Evaluate relevance on sanitized, analyst-labeled incidents from different environments and measure where thresholds need recalibration.
- Parsing and detection cover the supported SSH, firewall, and web formats and the three implemented incident categories. Expand parser and detector coverage with representative formats and scenarios.
- Pairwise correlation can become expensive as candidate counts grow. Benchmark larger investigations and evaluate indexing and candidate-pruning strategies.
- Correlation and inferred timeline stages express associations and uncertainty. Analysts should review the supporting evidence before drawing conclusions.
- The current app is designed for local demonstrations and investigation. Shared deployments would need authentication, authorization, and stricter cross-origin and data-access controls.

## Contributors

| Role | Name |
| --- | --- |
| Team member | Sharad Shinde |
| Team member | Sai Shidruk |
| Team member | Om Thorat |
| Project guide | Prof. Pawan Wawage |

Vishwakarma Institute of Technology, Pune · Department of CSE IoT CSBT · Academic year 2026–27
