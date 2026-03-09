# MLflow + DVC 실전 통합 가이드

> 조사일: 2026-03-05
> 주제: 실험 추적(MLflow)과 데이터 버전 관리(DVC)를 통합하여 재현 가능한 ML 워크플로우 구성

---

## 1. MLflow 실전 사용법

### 1.1 MLflow란?

MLflow는 머신러닝 라이프사이클 전체를 관리하는 오픈소스 플랫폼이다. 주요 컴포넌트는 다음과 같다:

- **MLflow Tracking**: 실험 파라미터, 메트릭, 아티팩트 기록
- **MLflow Model Registry**: 모델 버전 관리 및 스테이지 관리
- **MLflow Projects**: 재현 가능한 실행 환경 패키징
- **MLflow Models**: 다양한 프레임워크의 모델을 통일된 형식으로 관리

### 1.2 설치

```bash
# 기본 설치
pip install mlflow

# PostgreSQL + S3 연동 시 추가 패키지
pip install mlflow psycopg2 boto3

# 특정 프레임워크 지원
pip install mlflow[transformers]
```

### 1.3 로컬 서버 실행

```bash
# 가장 간단한 방식 (로컬 파일 시스템 + SQLite)
mlflow server --port 5000

# 결과: http://127.0.0.1:5000 에서 UI 접근 가능
```

### 1.4 Docker를 활용한 프로덕션 서버 구성

실제 팀 환경에서는 PostgreSQL(메타데이터 저장) + MinIO/S3(아티팩트 저장)를 사용한다.

**docker-compose.yml 예시:**

```yaml
version: '3.8'
services:
  postgres:
    image: postgres:14
    container_name: mlflow-postgres
    restart: always
    environment:
      POSTGRES_USER: mlflow
      POSTGRES_PASSWORD: mlflow
      POSTGRES_DB: mlflow
    volumes:
      - ./postgres:/var/lib/postgresql/data
    ports:
      - "5432:5432"

  minio:
    image: minio/minio
    container_name: mlflow-minio
    command: server /data --console-address ":9001"
    environment:
      MINIO_ROOT_USER: minio_user
      MINIO_ROOT_PASSWORD: minio_password
    volumes:
      - ./minio_data:/data
    ports:
      - "9000:9000"
      - "9001:9001"

  mlflow:
    build: .
    container_name: mlflow-server
    restart: always
    depends_on:
      - postgres
      - minio
    ports:
      - "5001:5000"
    environment:
      AWS_ACCESS_KEY_ID: minio_user
      AWS_SECRET_ACCESS_KEY: minio_password
      MLFLOW_S3_ENDPOINT_URL: http://minio:9000
    command: >
      mlflow server
      --backend-store-uri postgresql://mlflow:mlflow@postgres:5432/mlflow
      --artifacts-destination s3://mlflow-artifacts/
      --serve-artifacts
      --host 0.0.0.0
      --port 5000
```

**Dockerfile:**

```dockerfile
FROM python:3.11-slim
RUN pip install mlflow psycopg2-binary boto3
EXPOSE 5000
```

**서버 실행:**

```bash
docker-compose up -d --build

# 접근 가능한 서비스:
# - MLflow UI: http://localhost:5001
# - MinIO Console: http://localhost:9001
# - PostgreSQL: localhost:5432
```

### 1.5 실험 생성 및 런 기록

```python
import mlflow

# 1. Tracking URI 설정 (원격 서버 사용 시)
mlflow.set_tracking_uri("http://localhost:5001")

# 2. 실험 생성/선택
mlflow.set_experiment("my-llm-finetuning")

# 3. 런 시작 및 기록
with mlflow.start_run(run_name="baseline-v1"):
    # 파라미터 기록
    mlflow.log_param("model_name", "meta-llama/Llama-3.1-8B")
    mlflow.log_param("learning_rate", 2e-5)
    mlflow.log_param("batch_size", 4)
    mlflow.log_param("num_epochs", 3)
    mlflow.log_param("lora_r", 16)
    mlflow.log_param("lora_alpha", 32)

    # 여러 파라미터를 한번에
    mlflow.log_params({
        "optimizer": "adamw",
        "scheduler": "cosine",
        "warmup_steps": 100,
    })

    # 메트릭 기록 (step별)
    for epoch in range(3):
        train_loss = 2.5 - epoch * 0.5  # 예시
        eval_loss = 2.8 - epoch * 0.4
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("eval_loss", eval_loss, step=epoch)

    # 여러 메트릭을 한번에
    mlflow.log_metrics({
        "final_accuracy": 0.85,
        "final_f1": 0.82,
        "perplexity": 12.3,
    })

    # 태그 기록
    mlflow.set_tag("task", "text-classification")
    mlflow.set_tag("framework", "transformers")

    # 아티팩트 기록 (파일/폴더)
    mlflow.log_artifact("config.yaml")          # 단일 파일
    mlflow.log_artifacts("./outputs/", "model")  # 폴더 전체
```

### 1.6 Autologging

MLflow는 주요 ML 프레임워크에 대해 자동 로깅을 지원한다. 코드 한 줄로 파라미터, 메트릭, 모델을 자동 기록할 수 있다.

#### PyTorch (Lightning 기반)

```python
import mlflow

# PyTorch Lightning autologging 활성화
mlflow.pytorch.autolog()

# 이후 일반적인 PyTorch Lightning 코드 작성
# trainer.fit() 호출 시 자동으로 기록됨
trainer = pl.Trainer(max_epochs=10)
trainer.fit(model, train_loader, val_loader)
# -> 파라미터, 메트릭, 모델 체크포인트가 자동 기록
```

**주의사항**: PyTorch autologging은 현재 PyTorch Lightning을 통한 학습만 지원한다. 바닐라 PyTorch의 커스텀 학습 루프에서는 수동 로깅을 사용해야 한다.

#### Transformers (Hugging Face)

```python
import mlflow

# Transformers autologging 활성화
mlflow.transformers.autolog()

# HuggingFace Trainer 사용 시 자동 기록
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    logging_steps=10,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)

trainer.train()
# -> 수백 개의 파라미터(learning_rate, r, bnb_4bit_quant_type 등),
#    메트릭(train_loss 등), 모델 아티팩트가 자동 기록
```

#### 특정 라이브러리만 autolog 활성화/비활성화

```python
import mlflow

# 방법 1: 특정 라이브러리만 활성화
mlflow.pytorch.autolog()

# 방법 2: 특정 라이브러리 비활성화 후 나머지 활성화
mlflow.sklearn.autolog(disable=True)
mlflow.autolog()  # sklearn 제외 전체 활성화
```

### 1.7 아티팩트 관리

```python
with mlflow.start_run():
    # 단일 파일 아티팩트
    mlflow.log_artifact("training_config.yaml")
    mlflow.log_artifact("tokenizer_config.json")

    # 폴더 전체를 아티팩트로
    mlflow.log_artifacts("./checkpoints/", artifact_path="checkpoints")

    # 딕셔너리를 JSON 아티팩트로
    mlflow.log_dict(
        {"vocab_size": 32000, "max_length": 2048},
        "model_config.json"
    )

    # 텍스트 아티팩트
    mlflow.log_text("epoch=3, lr=2e-5, batch=4", "training_notes.txt")

    # 모델 아티팩트 (transformers)
    mlflow.transformers.log_model(
        transformers_model=pipeline,
        artifact_path="model",
        input_example="Translate: Hello world",
    )
```

### 1.8 MLflow UI 활용

MLflow UI(`http://localhost:5001`)에서 제공하는 주요 기능:

- **실험 목록**: 모든 실험과 런 조회
- **런 비교**: 여러 런의 파라미터/메트릭을 테이블/차트로 비교
- **메트릭 시각화**: loss curve, accuracy trend 등 시계열 그래프
- **아티팩트 브라우저**: 저장된 모델, 설정 파일 등 탐색/다운로드
- **검색 필터**: `metrics.accuracy > 0.9 AND params.model_name = 'llama'` 같은 쿼리로 런 필터링
- **차트 탭**: 다양한 유형의 그래프로 메트릭 시각화

---

## 2. MLflow Model Registry

### 2.1 개요

Model Registry는 모델의 전체 라이프사이클을 관리하는 중앙 저장소이다:

- **버전 관리**: 모델의 각 버전을 자동 추적
- **모델 계보(Lineage)**: 어떤 실험/런에서 만들어졌는지 추적 가능
- **스테이지 관리**: 개발 -> 스테이징 -> 프로덕션 워크플로우
- **별칭(Alias)**: `@champion`, `@challenger` 같은 태그 부여

### 2.2 모델 등록

```python
import mlflow
from mlflow.tracking import MlflowClient

# 방법 1: 런 내에서 직접 등록
with mlflow.start_run() as run:
    mlflow.sklearn.log_model(model, "model")
    # log_model 시 registered_model_name 지정
    mlflow.sklearn.log_model(
        model, "model",
        registered_model_name="My-Production-Model"
    )

# 방법 2: 기존 런의 모델을 등록
model_uri = f"runs:/{run_id}/model"
model_version = mlflow.register_model(model_uri, "My-Production-Model")
print(f"등록된 모델 버전: {model_version.version}")

# 방법 3: UI에서 수동 등록
# MLflow UI -> 런 상세 -> Artifacts -> "Register Model" 버튼
```

### 2.3 모델 스테이지 관리

MLflow는 모델의 배포 상태를 관리하기 위해 두 가지 방식을 제공한다:

#### 레거시 방식: Stage 기반 (Staging -> Production -> Archived)

```python
client = MlflowClient()

# 스테이지 전환: None -> Staging
client.transition_model_version_stage(
    name="My-Production-Model",
    version=1,
    stage="Staging"
)

# 스테이지 전환: Staging -> Production
client.transition_model_version_stage(
    name="My-Production-Model",
    version=1,
    stage="Production"
)

# 스테이지 전환: Production -> Archived
client.transition_model_version_stage(
    name="My-Production-Model",
    version=1,
    stage="Archived"
)
```

#### 권장 방식: Alias 기반 (MLflow 2.x+)

```python
client = MlflowClient()

# 별칭 할당
client.set_registered_model_alias(
    name="My-Production-Model",
    alias="champion",      # 현재 프로덕션 모델
    version=3
)

client.set_registered_model_alias(
    name="My-Production-Model",
    alias="challenger",     # 테스트 중인 후보 모델
    version=4
)

# 별칭으로 모델 로드
champion_model = mlflow.pyfunc.load_model("models:/My-Production-Model@champion")
```

#### 환경별 분리 (권장 패턴)

```python
# 환경별로 별도의 등록 모델 사용
# dev.ml_team.revenue_forecasting
# staging.ml_team.revenue_forecasting
# prod.ml_team.revenue_forecasting

# 환경 간 모델 복사
client.copy_model_version(
    src_model_uri="models:/dev.ml_team.revenue_forecasting/3",
    dst_name="staging.ml_team.revenue_forecasting"
)
```

### 2.4 모델 버전 비교

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 특정 모델의 모든 버전 조회
versions = client.search_model_versions("name='My-Production-Model'")
for v in versions:
    print(f"Version {v.version}: stage={v.current_stage}, "
          f"run_id={v.run_id}, status={v.status}")

# 두 버전의 메트릭 비교
run1 = client.get_run(versions[0].run_id)
run2 = client.get_run(versions[1].run_id)

print(f"V1 accuracy: {run1.data.metrics['accuracy']}")
print(f"V2 accuracy: {run2.data.metrics['accuracy']}")
```

### 2.5 모델 서빙

```bash
# Model Registry에서 직접 서빙
export MLFLOW_TRACKING_URI=http://localhost:5001

# alias 기반 서빙
mlflow models serve -m "models:/My-Production-Model@champion" --port 8000

# 버전 기반 서빙
mlflow models serve -m "models:/My-Production-Model/3" --port 8000

# 예측 요청
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"inputs": [[1.0, 2.0, 3.0, 4.0]]}'
```

---

## 3. DVC (Data Version Control) 실전

### 3.1 DVC란?

DVC는 대용량 데이터와 ML 파이프라인을 버전 관리하는 오픈소스 도구이다. Git과 함께 사용하여 코드 + 데이터 + 모델의 완전한 버전 관리를 구현한다.

**핵심 기능:**
- 대용량 데이터/모델 파일의 버전 관리 (Git에 해시만 저장)
- ML 파이프라인 정의 및 자동 재실행
- 원격 스토리지(S3, GCS, Azure 등) 연동
- 실험 관리 및 비교

### 3.2 설치 및 초기화

```bash
# 기본 설치
pip install dvc

# 스토리지 백엔드별 설치
pip install "dvc[s3]"     # AWS S3
pip install "dvc[gs]"     # Google Cloud Storage
pip install "dvc[azure]"  # Azure Blob Storage
pip install "dvc[ssh]"    # SSH/SFTP
pip install "dvc[all]"    # 모든 백엔드

# Git 저장소에서 DVC 초기화
cd my-ml-project
git init
dvc init

# 초기화 결과: .dvc/ 디렉토리 생성
# .dvc/.gitignore
# .dvc/config
# .dvcignore

# DVC 초기화 커밋
git add .dvc
git commit -m "Initialize DVC"
```

### 3.3 데이터 추적

```bash
# 데이터 파일/폴더 추적 시작
dvc add data/training_dataset.parquet
dvc add data/images/

# 결과: .dvc 파일이 생성됨
# data/training_dataset.parquet.dvc  <- Git으로 추적
# data/training_dataset.parquet      <- .gitignore에 추가됨

# Git에 변경사항 커밋
git add data/training_dataset.parquet.dvc data/.gitignore
git commit -m "Track training dataset with DVC"

# 데이터 업데이트 시
# 1. 데이터 파일 수정/교체
cp new_data.parquet data/training_dataset.parquet
# 2. DVC 추적 갱신
dvc add data/training_dataset.parquet
# 3. Git 커밋
git add data/training_dataset.parquet.dvc
git commit -m "Update training dataset v2"
```

**.dvc 파일 구조 예시:**

```yaml
outs:
  - md5: 22a1a2931c8370d3aeedd7183606fd7f
    size: 154683
    path: training_dataset.parquet
```

### 3.4 리모트 스토리지 설정

```bash
# === 로컬 스토리지 (테스트/개발용) ===
mkdir /tmp/dvc-storage
dvc remote add -d local-remote /tmp/dvc-storage

# === AWS S3 ===
dvc remote add -d s3-remote s3://my-bucket/dvc-storage
# 인증 설정 (방법 1: 직접 설정)
dvc remote modify --local s3-remote access_key_id 'YOUR_KEY'
dvc remote modify --local s3-remote secret_access_key 'YOUR_SECRET'
# 인증 설정 (방법 2: AWS 프로파일 - 권장)
dvc remote modify s3-remote profile my-aws-profile

# === Google Cloud Storage ===
dvc remote add -d gcs-remote gs://my-bucket/dvc-storage

# === S3 호환 (MinIO 등) ===
dvc remote add -d minio-remote s3://my-bucket/dvc-storage
dvc remote modify minio-remote endpointurl http://localhost:9000

# === SSH ===
dvc remote add -d ssh-remote ssh://user@server:/path/to/storage

# 원격 스토리지 설정 커밋
git add .dvc/config
git commit -m "Configure DVC remote storage"

# 데이터 업로드/다운로드
dvc push    # 로컬 캐시 -> 원격 스토리지
dvc pull    # 원격 스토리지 -> 로컬
dvc fetch   # 원격에서 캐시로만 가져옴 (작업 디렉토리에는 반영 안 함)
```

### 3.5 DVC 파이프라인 (dvc.yaml)

ML 워크플로우를 선언적으로 정의하여 자동 재실행과 캐싱을 구현한다.

**dvc.yaml 예시:**

```yaml
stages:
  prepare:
    cmd: python src/prepare.py --seed ${prepare.seed} --split ${prepare.split}
    deps:
      - src/prepare.py
      - data/raw/
    params:
      - prepare.seed
      - prepare.split
    outs:
      - data/processed/

  train:
    cmd: python src/train.py --data data/processed --model-out models/model.pkl
    deps:
      - src/train.py
      - data/processed/
    params:
      - training.epochs
      - training.learning_rate
      - training.batch_size
    outs:
      - models/model.pkl
    metrics:
      - results/metrics.json:
          cache: false    # Git에서 직접 추적 (작은 파일)
    plots:
      - results/plots/

  evaluate:
    cmd: python src/evaluate.py models/model.pkl data/processed
    deps:
      - src/evaluate.py
      - models/model.pkl
      - data/processed/
    outs:
      - eval/
```

**params.yaml 예시:**

```yaml
prepare:
  seed: 42
  split: 0.2

training:
  epochs: 10
  learning_rate: 0.001
  batch_size: 32
```

**파이프라인 실행:**

```bash
# 전체 파이프라인 실행 (변경된 스테이지만 재실행)
dvc repro

# 특정 스테이지만 실행
dvc repro train

# 파이프라인 시각화 (DAG)
dvc dag

# 메트릭 조회
dvc metrics show

# 메트릭 비교 (Git 브랜치/커밋 간)
dvc metrics diff

# 플롯 생성
dvc plots show    # HTML 파일 생성
dvc plots diff    # 두 버전 간 비교 플롯
```

### 3.6 데이터 버전 전환

```bash
# 이전 데이터 버전으로 전환
git checkout v1.0 -- data/training_dataset.parquet.dvc
dvc checkout

# 특정 커밋의 데이터로 전환
git checkout abc123 -- data/
dvc checkout

# 원래 버전으로 복원
git checkout main -- data/training_dataset.parquet.dvc
dvc checkout

# 전체 프로젝트를 특정 시점으로 복원
git checkout v1.0
dvc checkout
dvc pull    # 필요 시 원격에서 데이터 가져오기
```

---

## 4. MLflow + DVC 통합 워크플로우

### 4.1 통합의 핵심 원리

- **DVC**: 대용량 데이터와 모델 파일의 버전 관리
- **MLflow**: 실험 파라미터, 메트릭, 모델 레지스트리 관리
- **Git**: 코드와 설정 파일의 버전 관리

이 세 도구를 결합하면 **코드 + 데이터 + 실험 결과**를 모두 추적하는 완전한 재현성을 확보할 수 있다.

### 4.2 데이터셋 버전을 MLflow에 기록하는 방법

#### 방법 1: 수동 로깅

```python
import mlflow
import subprocess

with mlflow.start_run():
    # Git 커밋 해시 기록 (DVC 파일의 버전을 간접적으로 추적)
    git_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    ).decode().strip()
    mlflow.log_param("git_commit", git_hash)

    # DVC 파일의 해시값 직접 기록
    import yaml
    with open("data/training_dataset.parquet.dvc", "r") as f:
        dvc_meta = yaml.safe_load(f)
    data_hash = dvc_meta["outs"][0]["md5"]
    mlflow.log_param("data_version_hash", data_hash)

    # 데이터셋 크기 정보
    mlflow.log_param("dataset_size", dvc_meta["outs"][0].get("size", "unknown"))

    # 학습 실행...
```

#### 방법 2: 자동화된 데이터 버전 로깅 (권장)

```python
import mlflow
import subprocess
import yaml
import os
from pathlib import Path

def log_dvc_info(data_paths: list[str]):
    """DVC 추적 데이터의 버전 정보를 MLflow에 자동 기록"""
    # Git 커밋 해시
    git_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    ).decode().strip()
    mlflow.log_param("git_commit", git_hash)

    # Git 상태 확인 (uncommitted changes 체크)
    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"]
    ).decode().strip()
    mlflow.log_param("has_uncommitted_changes", bool(git_status))

    # 각 DVC 추적 데이터의 해시 기록
    for data_path in data_paths:
        dvc_file = f"{data_path}.dvc"
        if os.path.exists(dvc_file):
            with open(dvc_file, "r") as f:
                dvc_meta = yaml.safe_load(f)
            name = Path(data_path).stem
            mlflow.log_param(f"dvc_{name}_hash", dvc_meta["outs"][0]["md5"])
            mlflow.log_param(f"dvc_{name}_size", dvc_meta["outs"][0].get("size"))

    # .dvc 파일들을 아티팩트로 저장
    for data_path in data_paths:
        dvc_file = f"{data_path}.dvc"
        if os.path.exists(dvc_file):
            mlflow.log_artifact(dvc_file, "dvc_metadata")

# 사용 예시
with mlflow.start_run():
    log_dvc_info([
        "data/train.parquet",
        "data/eval.parquet",
        "models/base_model/"
    ])
    # 이후 학습 코드...
```

### 4.3 학습 파이프라인에서 두 도구 동시 사용

**train.py - 통합 학습 스크립트:**

```python
import mlflow
import subprocess
import yaml
import argparse

def get_git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    ).decode().strip()

def get_dvc_hash(path):
    dvc_file = f"{path}.dvc"
    with open(dvc_file) as f:
        meta = yaml.safe_load(f)
    return meta["outs"][0]["md5"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--model-out", default="models/model.pkl")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    mlflow.set_tracking_uri("http://localhost:5001")
    mlflow.set_experiment("my-ml-pipeline")

    with mlflow.start_run():
        # 1. 데이터 버전 기록
        mlflow.log_param("git_commit", get_git_commit())
        mlflow.log_param("data_hash", get_dvc_hash(args.data))

        # 2. 하이퍼파라미터 기록
        mlflow.log_params({
            "epochs": args.epochs,
            "learning_rate": args.lr,
        })

        # 3. 학습 실행
        for epoch in range(args.epochs):
            train_loss, val_loss = train_one_epoch(...)
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
            }, step=epoch)

        # 4. 모델 저장 + 등록
        mlflow.sklearn.log_model(
            model, "model",
            registered_model_name="My-Pipeline-Model"
        )

if __name__ == "__main__":
    main()
```

**dvc.yaml에서 통합:**

```yaml
stages:
  prepare:
    cmd: python src/prepare.py
    deps:
      - src/prepare.py
      - data/raw/
    outs:
      - data/processed/

  train:
    cmd: python src/train.py --data data/processed --epochs ${train.epochs} --lr ${train.lr}
    deps:
      - src/train.py
      - data/processed/
    params:
      - train.epochs
      - train.lr
    outs:
      - models/model.pkl
    metrics:
      - results/metrics.json:
          cache: false
```

```bash
# 파이프라인 실행: DVC가 의존성 변경 감지하여 필요한 스테이지만 재실행
# 동시에 MLflow에 실험 결과 자동 기록
dvc repro
```

### 4.4 재현 가능한 실험 환경 구성

**특정 실험을 재현하는 절차:**

```bash
# 1. MLflow UI에서 재현할 런의 git_commit 확인
# 예: git_commit = "abc123def456"

# 2. 해당 커밋으로 코드 체크아웃
git checkout abc123def456

# 3. DVC로 해당 시점의 데이터 복원
dvc checkout
dvc pull      # 원격 스토리지에서 데이터 다운로드

# 4. 동일 파라미터로 재실행
dvc repro     # 또는 직접 python src/train.py 실행

# 5. 새 런이 MLflow에 기록되어 결과 비교 가능
```

### 4.5 팀 협업 시나리오

```
팀원 A (데이터 준비):
  1. 새 학습 데이터 수집/전처리
  2. dvc add data/train_v3.parquet
  3. dvc push
  4. git add + git commit + git push

팀원 B (모델 학습):
  1. git pull
  2. dvc pull                    <- 팀원 A가 올린 데이터 다운로드
  3. dvc repro                   <- 파이프라인 실행 + MLflow 기록
  4. MLflow UI에서 결과 확인

팀원 C (모델 평가/배포):
  1. MLflow UI에서 최고 성능 모델 확인
  2. Model Registry에서 champion alias 할당
  3. mlflow models serve -m "models:/model@champion"
```

**프로젝트 구조 예시:**

```
my-ml-project/
├── .git/
├── .dvc/
│   └── config              <- DVC 리모트 설정
├── data/
│   ├── raw/                <- DVC 추적 (대용량)
│   ├── processed/          <- DVC 추적 (파이프라인 출력)
│   └── raw.dvc             <- Git 추적 (해시만)
├── src/
│   ├── prepare.py
│   ├── train.py            <- MLflow 로깅 포함
│   └── evaluate.py
├── models/                 <- DVC 추적
├── results/
│   └── metrics.json        <- Git 추적 (작은 파일)
├── dvc.yaml                <- 파이프라인 정의
├── dvc.lock                <- 파이프라인 상태 (자동 생성)
├── params.yaml             <- 하이퍼파라미터
└── requirements.txt
```

---

## 5. LLM 파인튜닝 특화 설정

### 5.1 대용량 모델 체크포인트 관리

LLM 파인튜닝에서는 체크포인트가 수 GB ~ 수십 GB에 달한다. DVC로 효율적으로 관리할 수 있다.

```bash
# 체크포인트 폴더를 DVC로 추적
dvc add checkpoints/

# 특정 체크포인트만 추적 (용량 절약)
dvc add checkpoints/checkpoint-best/
dvc add checkpoints/checkpoint-final/

# .dvcignore로 중간 체크포인트 제외
echo "checkpoints/checkpoint-*/global_step*" >> .dvcignore
```

**MLflow에서 체크포인트 관리:**

```python
import mlflow

with mlflow.start_run():
    # 최종/최고 체크포인트만 아티팩트로 기록
    mlflow.log_artifacts("checkpoints/checkpoint-best/", "best_checkpoint")

    # 체크포인트 경로와 DVC 해시를 파라미터로 기록
    mlflow.log_param("checkpoint_path", "checkpoints/checkpoint-best/")
    mlflow.log_param("checkpoint_dvc_hash", get_dvc_hash("checkpoints/"))
```

### 5.2 LoRA 어댑터 버전 관리

LoRA 어댑터는 수 MB ~ 수백 MB로 작아서 관리가 효율적이다.

```python
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import mlflow

# LoRA 설정
peft_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
)

with mlflow.start_run():
    # LoRA 설정 파라미터 기록
    mlflow.log_params({
        "lora_r": peft_config.r,
        "lora_alpha": peft_config.lora_alpha,
        "lora_dropout": peft_config.lora_dropout,
        "lora_target_modules": str(peft_config.target_modules),
        "peft_method": "LoRA",
    })

    # 학습 후 어댑터 저장
    model.save_pretrained("adapters/my-adapter-v1/")

    # MLflow 아티팩트로 기록
    mlflow.log_artifacts("adapters/my-adapter-v1/", "lora_adapter")

    # Model Registry에 등록
    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=my_pyfunc_wrapper,
        registered_model_name="LLM-LoRA-Adapter"
    )
```

**DVC로 어댑터 버전 관리:**

```bash
# 어댑터 폴더 추적
dvc add adapters/my-adapter-v1/

# Git 태그로 버전 표시
git add adapters/my-adapter-v1.dvc
git commit -m "LoRA adapter v1: r=32, alpha=64, task=classification"
git tag -a adapter-v1 -m "LoRA adapter v1 for classification task"

# 이전 어댑터로 전환
git checkout adapter-v1 -- adapters/
dvc checkout
```

### 5.3 학습 로그 (Loss Curve) 자동 기록

```python
import mlflow
from transformers import Trainer, TrainingArguments, TrainerCallback

class MLflowDetailedCallback(TrainerCallback):
    """학습 중 상세 메트릭을 MLflow에 자동 기록하는 콜백"""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            step = state.global_step
            for key, value in logs.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value, step=step)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            step = state.global_step
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"eval_{key}", value, step=step)

    def on_train_end(self, args, state, control, **kwargs):
        # 학습 완료 시 최종 메트릭 기록
        if state.best_metric is not None:
            mlflow.log_metric("best_eval_metric", state.best_metric)
        mlflow.log_param("total_steps", state.global_step)
        mlflow.log_param("best_step", state.best_model_checkpoint)

# Transformers autologging + 커스텀 콜백 조합
mlflow.transformers.autolog()

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=500,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=eval_data,
    callbacks=[MLflowDetailedCallback()],
)

with mlflow.start_run():
    trainer.train()
    # -> loss, learning_rate, epoch, eval_loss 등이 step별로 자동 기록
    # -> MLflow UI에서 loss curve 시각화 가능
```

### 5.4 GPU 메모리/전력 사용량 추적

MLflow는 시스템 메트릭(CPU, GPU, 메모리, 네트워크, 디스크) 자동 로깅을 지원한다.

```python
import mlflow

# 방법 1: 환경 변수로 전역 활성화
# export MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=true

# 방법 2: Python API로 전역 활성화
mlflow.enable_system_metrics_logging()

# 방법 3: 개별 런에서만 활성화
with mlflow.start_run(log_system_metrics=True):
    # GPU 메트릭이 자동으로 수집됨:
    # - system/gpu_0_memory_usage_percentage
    # - system/gpu_0_utilization_percentage
    # - system/gpu_0_power_usage_watts
    # - system/gpu_0_temperature_celsius
    # - system/cpu_utilization_percentage
    # - system/system_memory_usage_percentage
    # - system/disk_usage_percentage
    # - system/network_receive_bytes
    trainer.train()

# 샘플링 간격 설정 (기본: 10초)
mlflow.system_metrics.set_system_metrics_sampling_interval(5)  # 5초마다

# 로깅 전 샘플 수 설정
mlflow.system_metrics.set_system_metrics_samples_before_logging(1)

# 분산 학습 시 노드 ID 설정
mlflow.system_metrics.set_system_metrics_node_id("gpu-node-0")
```

**수집되는 GPU 메트릭:**
- `system/gpu_N_memory_usage_percentage`: GPU 메모리 사용률
- `system/gpu_N_utilization_percentage`: GPU 활용률
- `system/gpu_N_power_usage_watts`: GPU 전력 사용량 (W)
- `system/gpu_N_temperature_celsius`: GPU 온도

**커스텀 GPU 메트릭 추가 (더 세밀한 추적):**

```python
import mlflow
import subprocess
import time
import threading

def log_gpu_metrics_custom(interval=30):
    """nvidia-smi로 세밀한 GPU 메트릭 수집"""
    def _collect():
        step = 0
        while not stop_event.is_set():
            try:
                result = subprocess.check_output([
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits"
                ]).decode().strip()

                for gpu_id, line in enumerate(result.split("\n")):
                    mem_used, mem_total, gpu_util, power, temp = line.split(", ")
                    mlflow.log_metrics({
                        f"gpu_{gpu_id}_mem_used_mb": float(mem_used),
                        f"gpu_{gpu_id}_mem_total_mb": float(mem_total),
                        f"gpu_{gpu_id}_utilization": float(gpu_util),
                        f"gpu_{gpu_id}_power_w": float(power),
                        f"gpu_{gpu_id}_temp_c": float(temp),
                    }, step=step)
                step += 1
            except Exception:
                pass
            time.sleep(interval)

    stop_event = threading.Event()
    thread = threading.Thread(target=_collect, daemon=True)
    thread.start()
    return stop_event

# 사용
with mlflow.start_run():
    stop = log_gpu_metrics_custom(interval=30)
    trainer.train()
    stop.set()
```

### 5.5 벤치마크 결과 자동 비교

```python
import mlflow
from mlflow.tracking import MlflowClient

def compare_benchmark_results(experiment_name, metric_keys, top_n=5):
    """실험 내 최고 성능 런들을 자동 비교"""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    # 메트릭 기준으로 런 검색 (최고 성능 순)
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric_keys[0]} DESC"],
        max_results=top_n,
    )

    print(f"\n{'='*80}")
    print(f"Top {top_n} Runs for Experiment: {experiment_name}")
    print(f"{'='*80}")

    # 헤더
    header = f"{'Run Name':<25} | {'Run ID':<15}"
    for key in metric_keys:
        header += f" | {key:<15}"
    print(header)
    print("-" * len(header))

    # 결과
    for run in runs:
        row = f"{run.info.run_name:<25} | {run.info.run_id[:12]:<15}"
        for key in metric_keys:
            val = run.data.metrics.get(key, "N/A")
            if isinstance(val, float):
                row += f" | {val:<15.4f}"
            else:
                row += f" | {str(val):<15}"
        print(row)

    return runs

# 사용 예시
best_runs = compare_benchmark_results(
    experiment_name="llm-finetuning",
    metric_keys=["eval_loss", "eval_accuracy", "eval_f1", "perplexity"],
    top_n=10
)
```

**DVC에서 실험 비교 (params.yaml 기반):**

```bash
# DVC 실험 실행 (params.yaml 파라미터 변경)
dvc exp run --set-param train.lr=1e-4
dvc exp run --set-param train.lr=5e-5
dvc exp run --set-param train.lr=1e-5

# 실험 결과 비교
dvc exp show
# +----------------+-----------+---------+---------+
# | Experiment     | accuracy  | lr      | epochs  |
# +----------------+-----------+---------+---------+
# | exp-a1b2c3     | 0.92      | 1e-4    | 10      |
# | exp-d4e5f6     | 0.94      | 5e-5    | 10      |
# | exp-g7h8i9     | 0.91      | 1e-5    | 10      |
# +----------------+-----------+---------+---------+

# 두 실험 간 차이 비교
dvc exp diff exp-a1b2c3 exp-d4e5f6
```

---

## 6. 통합 워크플로우 요약: LLM 파인튜닝 프로젝트

### 6.1 전체 프로세스

```
[1단계: 환경 준비]
+-- Git + DVC 초기화
+-- MLflow 서버 구동 (Docker)
+-- 리모트 스토리지 설정 (S3/MinIO)
+-- 베이스 모델 DVC 추적

[2단계: 데이터 준비]
+-- 학습 데이터 수집/전처리
+-- dvc add -> dvc push -> git commit
+-- DVC 파이프라인 정의 (dvc.yaml)

[3단계: 파인튜닝 실행]
+-- mlflow.set_experiment()
+-- DVC 데이터 해시를 MLflow에 기록
+-- autologging 활성화
+-- 시스템 메트릭 (GPU) 수집
+-- LoRA 어댑터 저장 + DVC 추적
+-- MLflow Model Registry 등록

[4단계: 평가 및 비교]
+-- MLflow UI에서 런 비교
+-- DVC로 다른 데이터 버전 테스트
+-- 벤치마크 자동 비교 스크립트
+-- 최고 모델에 @champion alias

[5단계: 배포]
+-- mlflow models serve
+-- 모델 + 어댑터 버전 기록
+-- 프로덕션 모니터링
```

### 6.2 베스트 프랙티스

| 항목 | 권장 사항 |
|------|-----------|
| **코드** | Git으로 버전 관리, 브랜치 전략(GitFlow) 적용 |
| **데이터** | DVC로 추적, `.dvc` 파일은 Git에 커밋 |
| **모델** | MLflow Model Registry에 등록, alias 활용 |
| **실험** | MLflow Tracking으로 기록, autologging 활용 |
| **재현성** | 매 실험마다 git commit hash + DVC data hash 기록 |
| **체크포인트** | best/final만 DVC 추적, 중간 체크포인트는 제외 |
| **LoRA 어댑터** | MLflow 아티팩트 + DVC 추적 병행 |
| **GPU 메트릭** | `mlflow.enable_system_metrics_logging()` 활성화 |
| **팀 협업** | 중앙 MLflow 서버 + DVC 리모트 스토리지 공유 |
| **CI/CD** | `dvc repro` + MLflow 기록을 CI 파이프라인에 통합 |

---

## 참고 자료

### 공식 문서
- MLflow Tracking Quickstart: https://mlflow.org/docs/latest/ml/tracking/quickstart/
- MLflow Autologging: https://mlflow.org/docs/latest/ml/tracking/autolog/
- MLflow Model Registry: https://mlflow.org/docs/latest/ml/model-registry/
- MLflow PyTorch Integration: https://mlflow.org/docs/latest/ml/deep-learning/pytorch/
- MLflow Transformers PEFT Tutorial: https://mlflow.org/docs/latest/ml/deep-learning/transformers/tutorials/fine-tuning/transformers-peft/
- MLflow System Metrics: https://mlflow.org/docs/latest/python_api/mlflow.system_metrics.html
- MLflow Remote Server Tutorial: https://mlflow.org/docs/latest/ml/tracking/tutorials/remote-server/
- DVC User Guide: https://doc.dvc.org/user-guide
- DVC Remote Storage: https://doc.dvc.org/user-guide/data-management/remote-storage
- DVC Pipelines: https://doc.dvc.org/user-guide/pipelines
- DVC Get Started: https://doc.dvc.org/start

### 통합 가이드 및 튜토리얼
- Connecting Data Versions to Experiments (ApX ML): https://apxml.com/courses/data-versioning-experiment-tracking/chapter-4-integrating-dvc-mlflow/connecting-data-versions-experiments
- Reproducible ML Pipeline with DVC + MLflow on DagsHub: https://www.originsoftconsultancy.com/blog/from-csv-to-reproducible-ml-experiments/
- ML Done Right: Versioning with DVC & MLflow: https://dev.to/aws-builders/ml-done-right-versioning-datasets-and-models-with-dvc-mlflow-4p3f
- Reproducible ML with DVC + MLflow (SURF): https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/35586110
- Data Versioning and Reproducible ML (Databricks): https://www.classcentral.com/course/youtube-data-versioning-and-reproducible-ml-with-dvc-and-mlflow-135130

### MLflow 서버 설정
- Production-ready MLflow Setup (Docker): https://violincoding.substack.com/p/production-ready-mlflow-setup-in-your-local-machine
- MLflow Docker + PostgreSQL + S3: https://medium.com/@claudia.yao2012/setting-up-an-mlflow-tracking-server-for-machine-learning-experiments-part-i
- MLflow Model Registry (lakeFS): https://lakefs.io/blog/mlflow-model-registry/

### LLM 파인튜닝
- Efficient Fine-Tuning with LoRA (Databricks): https://www.databricks.com/blog/efficient-fine-tuning-lora-guide-llms
- MLOps Best Practices 2025: https://www.thirstysprout.com/post/mlops-best-practices
- DVC Practical Tutorial (RidgeRun): https://www.ridgerun.ai/post/a-practical-dvc-tutorial
