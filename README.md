# Audio Classification and Intelligent Monitoring System

End-to-end ML pipeline: a CNN classifies 5-second `.wav` clips (ESC-10 subset of ESC-50) from log-Mel spectrograms. It has a FastAPI backend, a Streamlit dashboard, retraining on uploaded data, Docker packaging, Azure deployment and Locust load testing.

## What does this project do?

This project classifies short audio recordings into one of 10 sound categories. Upload a `.wav` file through the dashboard to get a predicted class and confidence score. The dashboard also shows dataset visualizations and model metrics. Users can upload labelled audio for retraining; a candidate model is evaluated before replacing the current model, so a candidate that performs worse is rejected. The FastAPI backend serves predictions and retraining endpoints, and the application is packaged with Docker for cloud deployment.

- **Deployment URL:** http://172.198.141.104:8501 (dashboard; API on port 8000)
- **Deployed model:** version 2, trained 26 Nov 2026, 85% fold-4 validation accuracy. The local `models/` copy may differ, so the README's model metrics describe the local version 1 model (68.8%).
- **Demo video:** [Demo video](https://youtu.be/eCX2HWhN6rc)

## Project structure
```
notebook/   audio_model_analysis.ipynb (training, fit diagnostics, evaluation)
src/        preprocessing, model, training, evaluation, prediction, retraining, data download
api/        FastAPI app (api/main.py)
dashboard/  Streamlit app (dashboard/app.py)
data/       train/, test/, new_data/ (not committed)
models/     audio_model.h5, metadata.json
results/    evaluation plots and Locust output
```

## Run locally
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py     # ESC-50 (~600 MB) -> ESC-10 subset in data/
python src/train.py             # trains and saves models/audio_model.h5
uvicorn api.main:app --port 8000
streamlit run dashboard/app.py  # in a second terminal
```
API docs: http://localhost:8000/docs

## Run with Docker
```
docker compose up --build
```
API on port 8000, dashboard on port 8501. Train the model first so `models/` contains the model files.

## Retraining
Upload labelled `.wav` files in the dashboard's Retraining tab, then click Retrain. The candidate is selected using source-separated fold-4 validation accuracy; fold 5 is not used for retraining or model selection.

## Azure deployment
1. Create an Ubuntu VM and open ports 8000 and 8501 in its network security group.
2. Install Docker and Docker Compose, then clone this repo.
3. Copy `models/` to the VM, and `data/` too if you want the dashboard charts and Locust.
4. Run `docker compose up -d --build`.
5. Open the deployed Azure web app on port `8501`.

## Load testing (Locust)
```
locust -f locustfile.py --host http://<host>:8000 --users 50 --spawn-rate 5 --run-time 1m --headless --csv results/locust_results/test1
```
For API scaling tests, use the supplied Nginx-backed configuration:
`docker compose -f docker-compose.scale.yml up -d --build --scale api=2`.
The load balancer exposes port 8000 and the dashboard exposes 8501; use
`--scale api=1` for the single-container comparison. Stop the standard Compose
stack first to avoid port conflicts.

| Endpoint | Requests | Failures | Median (ms) | Average (ms) | p95 (ms) | Max (ms) | Req/s |
|---|---|---|---|---|---|---|---|
| `POST /predict` | 442 | 0 | 2700 | 2654 | 3900 | 16396 | 7.45 |
| `GET /health` | 82 | 0 | 6100 | 5564 | 7600 | 16296 | 1.38 |
| **Total** | **524** | **0** | **2800** | **3110** | **7200** | **16396** | **8.84** |

Test: Locust 2.47.0, 50 users, spawn rate 5 users/s, 1 minute, headless, against
the single-container `docker compose` stack on a local Docker Desktop
workstation. The raw CSVs are in [`results/locust_results/`](results/locust_results/)
(`test1_stats.csv`, `test1_stats_history.csv`, `test1_failures.csv`). This is one
run on one container with the version 1 model, so it is an exploratory result,
not a cloud capacity benchmark. A multi-container comparison was not repeated for
this submission.

## Model evaluation

The temporal 1D CNN uses ESC-50's source-separated folds: folds 1–3 for fitting
and fold 4 for validation. Cross-validation scores on folds 1–4 were 80.0%,
66.2%, 86.2%, and 68.8% respectively (75.3% mean). The saved CNN's fold-4
validation accuracy is 68.8%. These folds were also used to compare model
architectures, so the scores are development results rather than an unbiased
final performance estimate.

An SVM benchmark using per-Mel-band mean and standard deviation features,
standardization, and an RBF kernel scored 74.7% mean accuracy in nested
four-fold validation. The CNN remains the primary model to meet the project
requirement; the SVM is a benchmark, not the serving model.

The current CNN scored 65.0% accuracy on fold 5 (weighted precision 71.2%,
recall 65.0%, F1 65.3%). This is a development result only because fold 5 was
consulted during earlier CNN debugging.

The original random validation split was invalid: 19 source recordings had
segments on both sides. The official fold 5 test set was also used during
earlier model debugging, so its scores are development feedback, not an
unbiased final estimate. Collect fresh labelled recordings for a final
holdout before making performance claims or treating the model as
production-validated. Training and retraining select models on fold 4, not
fold 5. The confusion matrix and training history are saved under `results/`.

### Notebook fit diagnostics

[`notebook/audio_model_analysis.ipynb`](notebook/audio_model_analysis.ipynb) compares the baseline
CNN, spectrogram augmentation, and a mixup-regularized candidate on the fold-4
development split. Mixup reduced the fit-validation accuracy gap from 10.4 to
7.5 points while reaching 77.5% validation accuracy (weighted F1 0.773);
validation loss still exceeds fit loss, so this reduces but does not eliminate
the overfitting signs. The augmentation-only run has slightly higher validation
accuracy, with a larger gap. These experiments do not overwrite the saved
production model.

### External FSD50K pilot

The frozen CNN was evaluated once on a restricted set of 12 FSD50K evaluation
clips after excluding Freesound IDs in the full ESC-50 archive and retaining
only CC0/CC-BY clips. The weak-label mapping used FSD50K's `Sawing` ground-truth
label plus an exact `chainsaw` metadata tag for the `chainsaw` class, and
`Chicken_and_rooster` plus an exact `rooster` tag for `rooster`.

| Class | Support | Correct | Recall |
|---|---:|---:|---:|
| chainsaw | 3 | 1 | 33.3% |
| rooster | 9 | 5 | 55.6% |
| **Overall** | **12** | **6** | **50.0% accuracy** |

Weighted F1 was 63.6%. This is an exploratory pilot, not a representative or
clean benchmark: support is tiny and the class mapping depends partly on
user-contributed metadata tags. Per-clip predictions and confidence values are
saved in [`results/fsd50k_pilot.json`](results/fsd50k_pilot.json); the permitted
clips are staged under `data/FSD50K_eval_download/pilot_audio/` and are not
retraining data.
