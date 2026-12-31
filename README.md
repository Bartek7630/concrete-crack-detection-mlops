# Concrete Surface Crack Detection: End-to-End MLOps Pipeline

[![CI/CD Pipeline](https://github.com/Bartek7630/concrete-crack-detection-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Bartek7630/concrete-crack-detection-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![AWS](https://img.shields.io/badge/AWS-Lambda%20%7C%20ECR%20%7C%20S3%20%7C%20APIGW-232F3E?logo=amazonwebservices)
![Terraform](https://img.shields.io/badge/IaC-Terraform-7B42BC?logo=terraform)
![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

An image classifier that detects cracks in concrete, together with everything around the model: experiment tracking, orchestrated training, serverless deployment on AWS, drift monitoring and CI/CD.

## Problem

Inspecting concrete buildings, bridges and roads by eye is slow, and different inspectors judge the same surface differently. This project automates the first pass: given a photo of a concrete surface, the model says whether it contains a crack. The model is available through an HTTP API.

**Dataset:** [Surface Crack Detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection), 40,000 images of 227×227 px, half with cracks and half without. After removing exact duplicates I use a balanced sample of 30,000 images, split 70/15/15 into training, validation and test sets.

## Results

MobileNetV3-Small pretrained on ImageNet (about 1.5 million parameters), trained with early stopping on validation F1. Results of the registered `champion` model on the 4,500 test images:

| Accuracy | F1 | Recall (cracks) | Precision (cracks) |
|---|---|---|---|
| 99.87% | 99.87% | 99.82% | 99.91% |

That is 6 mistakes in 4,500 images: 4 missed cracks and 2 false alarms. Four complete training runs gave test accuracies between 99.87% and 99.89%.

**Read these numbers with care.** The dataset consists of small patches cut from [458 large photos](https://data.mendeley.com/datasets/5y9wdsg2zt) of buildings on one campus, and the split is random by patch. Patches from the same photo can therefore be in both the training and the test set, so expect lower accuracy on other buildings.

## Architecture

```text
┌─────────────────┐      ┌──────────────┐      ┌───────────────────┐
│   Kaggle data   │ ───▶ │ prepare_data │ ───▶ │  data/processed/  │
└─────────────────┘      │  (dedup,     │      │  train/val/test   │
                         │   balanced   │      │  + reference set  │
                         │   split)     │      └─────────┬─────────┘
                         └──────────────┘                │
                                                         ▼
┌──────────────────────────────────────────────────────────────────┐
│  training_flow.py (Prefect)                                      │
│  download → dedup → split → train.py (MobileNetV3, MLflow,       │
│  early stopping) → register best model in MLflow Model Registry  │
└───────────────────────────────┬──────────────────────────────────┘
                                │ model weights baked into image
                                ▼
┌──────────────┐   push   ┌───────────┐   pulls image   ┌────────────┐
│ Docker build │ ───────▶ │    ECR    │ ───────────────▶ │   Lambda   │
└──────────────┘          └───────────┘                  │ (container)│
                                                         └─────┬──────┘
                                                  API Gateway  │ logs prediction
                                                  (HTTP API)   │ + image stats
                                                       ▲       ▼
                                                       │   ┌────────┐
                                             client ───┘   │   S3   │
                                                            └───┬────┘
                                                                │
                                                                ▼
                                       ┌────────────────────────────────────┐
                                       │ monitoring_flow.py (Prefect)       │
                                       │ calculate_drift.py (Evidently):    │
                                       │ reference vs. production image     │
                                       │ stats → if drift_share ≥ threshold │
                                       │ → re-trigger training_flow()       │
                                       └────────────────────────────────────┘

```

The AWS resources (S3, ECR, IAM, Lambda, API Gateway) are defined in Terraform.

## Tech stack

| Area | Tools |
|---|---|
| Model | PyTorch, torchvision (MobileNetV3-Small, transfer learning) |
| Experiment tracking and model registry | MLflow |
| Orchestration | Prefect 3 |
| Deployment | Docker, AWS Lambda (container image), API Gateway, ECR, S3 |
| Infrastructure as code | Terraform |
| Drift monitoring | Evidently (`DataDriftPreset` on image statistics) |
| Tests | pytest, moto (mocked S3) |
| Code quality | Ruff, pre-commit |
| CI/CD | GitHub Actions: lint, tests, Docker build and push to ECR |

## Repository structure

```text
.
├── prepare_data.py           # download, deduplicate, balance and split the dataset
├── train.py                  # training loop, MLflow logging, model registry
├── training_flow.py          # Prefect flow: data preparation → training → registry
├── calculate_drift.py        # reference vs. current data with Evidently
├── monitoring_flow.py        # Prefect flow: drift check → retraining
├── requirements-train.txt    # packages for training and monitoring
├── requirements-dev.txt      # packages for linting and tests
├── lambda_model/
│   ├── lambda_function.py    # inference handler and logging to S3
│   ├── Dockerfile            # Lambda container image
│   ├── model_weights.pt      # model weights copied into the image
│   └── class_mapping.json    # class names
├── terraform/                # S3, ECR, IAM, Lambda, API Gateway
├── tests/                    # unit tests and a mocked-S3 integration test
├── .github/workflows/ci.yml  # CI/CD pipeline
├── Makefile                  # shortcuts: lint, test, build, push
└── .pre-commit-config.yaml   # local Git hooks
```

## Run it locally

### 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on Linux and macOS: source .venv/bin/activate
pip install -r lambda_model/requirements.txt
pip install -r requirements-train.txt
pip install -r requirements-dev.txt
pre-commit install
```

This installs the CPU version of PyTorch, the same as on Lambda. To train on a GPU, install a CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) instead.

### 2. Training

```bash
python training_flow.py
```

The flow downloads the data with `kagglehub`, removes exact duplicates (by MD5 hash), balances the classes, trains the model and registers it in MLflow under the alias `champion`. To browse the runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 3. Tests and code quality

```bash
make lint              # Ruff
make test              # all tests
make test-unit         # unit tests only
make test-integration  # Lambda handler with S3 mocked by moto
```

## Deploy to AWS

```bash
cd terraform
terraform init
terraform plan
terraform apply
```

Terraform prints the address of the API. The Lambda function needs an image in ECR, so on the first deployment create the ECR repository and push the image (`make docker-push`) before you create the function.

### Call the API

PowerShell:

```powershell
$bytes = [System.IO.File]::ReadAllBytes("$PWD\test_image.jpg")
$body = @{ image = [System.Convert]::ToBase64String($bytes) } | ConvertTo-Json
Invoke-RestMethod -Uri "https://<api_endpoint>/predict" -Method Post -ContentType "application/json" -Body $body
```

Linux:

```bash
IMG_B64=$(base64 -w 0 test_image.jpg)   # on macOS: base64 -i test_image.jpg
curl -X POST "https://<api_endpoint>/predict" \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$IMG_B64\"}"
```

Example response:

```json
{"prediction": "Positive", "confidence": 0.9998}
```

`Positive` means that the model found a crack.

## Drift monitoring

1. **Logging.** For every request the Lambda function saves a JSON file to S3 with the image size, file size, brightness (mean and standard deviation), mean of each colour channel, predicted class and confidence. The image itself is not stored.
2. **Drift check.** `calculate_drift.py` compares these values with a reference set of 1,000 training images using Evidently.
3. **Retraining.** `monitoring_flow.py` runs the check and starts `training_flow()` when at least half of the features have drifted. You can change the threshold with a parameter.

## Limitations

- The training and test sets probably share source photos (see Results), so the model still needs a test on photos from other buildings.
- Drift is measured on simple image statistics, so a new kind of crack in a similar-looking photo can go unnoticed.
- `monitoring_flow.py` has to be started by hand or by an external scheduler.
- Retraining uses the same public dataset again. Images from new requests are not used, because they are not stored or labelled.
- The API has no authentication or rate limit. Add both before real use.

## Author

Bartosz Purc, BSc student of Artificial Intelligence at KUL, Lublin. [GitHub](https://github.com/Bartek7630) · [LinkedIn](https://www.linkedin.com/in/bartosz-purc-524752332)
