# MLOps 도구 조사: 실험 추적, 모델 레지스트리 & 자동화

> 조사일: 2026-03-05
> 대상: 가정용 GPU 파인튜닝 프로젝트 (소규모 팀/개인 사용자, 로컬 환경)

---

## 1. 실험 추적 (Experiment Tracking)

### 1.1 MLflow

**개요**: 오픈소스 ML 라이프사이클 관리 플랫폼. 로컬 설치가 간편하고, 실험 추적/모델 레지스트리/모델 서빙을 하나의 도구로 제공한다.

**로컬 설치 및 설정**:
```bash
pip install mlflow

# 로컬 트래킹 서버 시작 (SQLite 백엔드)
mlflow server --backend-store-uri sqlite:///mlruns.db --default-artifact-root ./mlruns
```
- 서버 없이도 사용 가능: `mlflow.set_tracking_uri("file:///path/to/mlruns")` 로 로컬 파일 시스템에 직접 기록
- 웹 UI는 `http://localhost:5000`에서 확인

**LLM 파인튜닝 실험 추적 방법**:
```python
import mlflow

mlflow.set_experiment("llm-finetuning")

with mlflow.start_run(run_name="lora-r16-lr2e-4"):
    # 하이퍼파라미터 로깅
    mlflow.log_params({
        "model": "meta-llama/Llama-3.1-8B",
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 2e-4,
        "batch_size": 4,
        "gradient_accumulation_steps": 8,
        "max_seq_length": 2048,
        "dataset": "my-sft-dataset-v1",
        "quantization": "4bit-bnb",
    })

    # 메트릭 로깅 (훈련 중 step별)
    for step, loss in enumerate(training_losses):
        mlflow.log_metric("train_loss", loss, step=step)

    # 아티팩트 로깅 (어댑터 파일, 설정 등)
    mlflow.log_artifacts("./output/checkpoint-final/", artifact_path="lora_adapter")
    mlflow.log_artifact("config.yaml")
```

**MLflow 3.x의 LLM 특화 기능**:
- `mlflow.transformers` 플레이버로 HuggingFace 모델 직접 로깅/로딩
- LLM 평가: `mlflow.evaluate()`로 perplexity, toxicity 등 자동 측정
- GenAI 트레이싱: LLM 프롬프트 입출력 추적

**장점**:
- 완전 무료 오픈소스, 로컬 설치 가능
- UI가 직관적, 실험 비교 용이
- 모델 레지스트리 내장
- HuggingFace Transformers와 네이티브 통합

**단점**:
- 초기 설정 필요 (서버 시작, DB 구성)
- 대규모 아티팩트 관리 시 스토리지 설계 필요
- W&B 대비 시각화 기능이 다소 기본적

---

### 1.2 Weights & Biases (W&B)

**개요**: 클라우드 기반 실험 추적 플랫폼. 강력한 시각화와 협업 기능이 특징이다.

**무료 플랜 범위 (2025-2026 기준)**:
- **개인 무료**: 무제한 추적 시간, 100GB 클라우드 스토리지
- **학술/교육**: Pro 기능 포함, 200GB 스토리지, Weave 데이터 수집 25GB/월, 최대 100시트
- 무료 플랜으로도 개인 파인튜닝 프로젝트에 충분

**HuggingFace Trainer 통합**:
```python
import wandb
import os

wandb.init(project="llm-finetuning")
os.environ["WANDB_LOG_MODEL"] = "checkpoint"  # 체크포인트 자동 저장

from transformers import TrainingArguments, Trainer
# 또는 TRL의 SFTTrainer

args = TrainingArguments(
    output_dir="./output",
    report_to="wandb",  # 이 한 줄로 W&B 통합 활성화
    # ... 기타 설정
)

trainer = Trainer(model=model, args=args, ...)
trainer.train()
```

**Unsloth 통합**:
- Unsloth는 내부적으로 HuggingFace Trainer를 사용하므로, `report_to="wandb"` 설정으로 동일하게 통합 가능
- Unsloth의 `FastLanguageModel`로 모델 로드 후 동일한 TrainingArguments 사용

**Axolotl 통합** (config.yml):
```yaml
wandb_project: llm-finetuning
wandb_log_model: checkpoint   # "checkpoint" 또는 "end"
wandb_entity: my-username      # 선택사항
wandb_run_id: custom-run-name  # 선택사항
```

**LLaMA-Factory 통합**:
- LLaMA-Factory도 HuggingFace Trainer 기반이므로 `report_to: wandb` 설정으로 통합

**장점**:
- 시각화 기능 최고 수준 (실시간 차트, 시스템 모니터링, GPU 사용률)
- HuggingFace/Unsloth/Axolotl 등 주요 프레임워크와 원클릭 통합
- Sweeps로 하이퍼파라미터 자동 탐색
- 협업 기능 우수 (리포트, 팀 공유)

**단점**:
- 클라우드 의존 (데이터가 외부 서버에 저장됨)
- 무료 플랜 스토리지 제한 (100GB)
- 오프라인 모드 존재하지만 제한적

---

### 1.3 TensorBoard

**개요**: TensorFlow 팀이 만든 시각화 도구. PyTorch에서도 사용 가능하며, HuggingFace Trainer에 기본 내장되어 있다.

**기본 설정 및 HuggingFace Trainer 통합**:
```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="./output",
    logging_dir="./logs",          # TensorBoard 로그 디렉토리
    logging_steps=10,
    report_to="tensorboard",       # 기본값 (별도 설정 불필요할 수 있음)
)
```

```bash
# TensorBoard 실행
pip install tensorboard
tensorboard --logdir ./logs --port 6006
# 브라우저에서 http://localhost:6006 접속
```

**HuggingFace Hub 통합**:
- HuggingFace Hub에 업로드된 모델 저장소에 TensorBoard 트레이스가 포함되어 있으면, Hub 페이지에서 직접 시각화 가능

**장점**:
- 추가 설치 최소 (HuggingFace Trainer에 기본 통합)
- 완전 로컬, 네트워크 불필요
- 가볍고 빠름

**단점**:
- 실험 비교 기능이 MLflow/W&B 대비 부족
- 하이퍼파라미터 로깅/검색 기능 제한적
- 모델 레지스트리 기능 없음
- 장기적 실험 관리에는 부적합

---

### 1.4 도구 비교 요약

| 항목 | MLflow | W&B | TensorBoard |
|------|--------|-----|-------------|
| **비용** | 무료 (오픈소스) | 무료 플랜 (100GB) | 무료 (오픈소스) |
| **설치 용이성** | 보통 (서버 설정) | 매우 쉬움 (pip + 계정) | 매우 쉬움 (pip) |
| **로컬 실행** | 완전 지원 | 클라우드 기반 (오프라인 모드 제한적) | 완전 지원 |
| **시각화** | 보통 | 최고 | 보통 |
| **실험 비교** | 좋음 | 최고 | 기본적 |
| **모델 레지스트리** | 내장 | 내장 (Artifacts) | 없음 |
| **HF Trainer 통합** | 지원 | 원클릭 | 기본 내장 |
| **하이퍼파라미터 튜닝** | Optuna 연동 | Sweeps 내장 | 없음 |
| **프라이버시** | 완전 로컬 가능 | 데이터 클라우드 전송 | 완전 로컬 |

**추천 조합 (개인 GPU 파인튜닝)**:
- **기본**: TensorBoard (이미 내장, 추가 설정 불필요) + MLflow (실험 비교, 모델 관리)
- **시각화 중시**: W&B 무료 플랜 (가장 편리한 통합, 뛰어난 시각화)
- **프라이버시 중시**: MLflow 로컬 서버 + TensorBoard

---

## 2. 데이터 버전 관리

### 2.1 DVC (Data Version Control)

**개요**: "Git for Data" - Git과 함께 사용하여 대용량 데이터 파일과 ML 모델을 버전 관리하는 오픈소스 도구.

**설치 및 초기화**:
```bash
pip install dvc

# Git 저장소 내에서 DVC 초기화
cd my-finetuning-project
git init
dvc init

# DVC가 생성하는 파일들을 Git에 커밋
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

**데이터셋 버전 관리 방법**:
```bash
# 1. 데이터 파일 추적
dvc add data/training_dataset.jsonl
# -> data/training_dataset.jsonl.dvc 메타파일 생성 (Git에 추가)
# -> 실제 데이터는 .dvc/cache에 저장

git add data/training_dataset.jsonl.dvc data/.gitignore
git commit -m "Add training dataset v1"

# 2. 데이터 변경 시
# (데이터 수정 후)
dvc add data/training_dataset.jsonl
git add data/training_dataset.jsonl.dvc
git commit -m "Update training dataset v2 - added 500 samples"

# 3. 이전 버전으로 복원
git checkout HEAD~1 -- data/training_dataset.jsonl.dvc
dvc checkout
```

**원격 스토리지 설정** (선택사항, 협업/백업용):
```bash
# 로컬 폴더를 리모트로 사용 (가정용 환경에 적합)
dvc remote add -d myremote /mnt/external-hdd/dvc-storage

# 또는 Google Drive
dvc remote add -d gdrive gdrive://folder-id

# 데이터 푸시/풀
dvc push
dvc pull
```

**DVC 파이프라인** (재현 가능한 훈련):
```yaml
# dvc.yaml
stages:
  prepare_data:
    cmd: python src/prepare_data.py
    deps:
      - src/prepare_data.py
      - data/raw/
    outs:
      - data/processed/train.jsonl
      - data/processed/eval.jsonl

  train:
    cmd: python src/train.py --config config.yaml
    deps:
      - src/train.py
      - config.yaml
      - data/processed/train.jsonl
    outs:
      - output/lora_adapter/
    metrics:
      - output/metrics.json:
          cache: false
    plots:
      - output/training_loss.csv:
          cache: false
```

```bash
# 파이프라인 실행
dvc repro

# 데이터/코드 변경 시 변경된 스테이지만 재실행
dvc repro
```

**장점**:
- Git과 자연스럽게 통합 (데이터 버전 = Git 커밋)
- 로컬/리모트 스토리지 유연한 선택
- 파이프라인 기능으로 재현 가능한 워크플로우 구축
- 대용량 파일 효율적 관리 (중복 제거, 캐싱)

**단점**:
- Git 지식 필수
- 초기 학습 곡선 존재
- 매우 큰 데이터셋(수십GB 이상)에서 성능 이슈 가능

---

### 2.2 HuggingFace Datasets Hub

**개요**: HuggingFace Hub에서 데이터셋을 관리하고 공유하는 플랫폼. 250,000개 이상의 공개 데이터셋 호스팅.

**데이터셋 업로드/관리**:
```python
from datasets import Dataset, load_dataset

# 로컬 데이터셋 생성
dataset = Dataset.from_json("data/training_data.jsonl")

# Hub에 업로드
dataset.push_to_hub("my-username/my-sft-dataset", private=True)

# 버전 관리: 커밋 메시지와 함께 업데이트
dataset.push_to_hub(
    "my-username/my-sft-dataset",
    commit_message="v2: Added 500 more samples"
)

# 특정 버전 로드
dataset = load_dataset("my-username/my-sft-dataset", revision="v1.0")
```

**데이터 카드**: `README.md`에 데이터셋 설명, 라이선스, 출처, 사용 방법 등을 문서화

**장점**:
- 간편한 업로드/다운로드 (`push_to_hub`, `load_dataset`)
- Git 기반 버전 관리 (내부적으로 Git LFS 사용)
- 데이터셋 뷰어로 웹에서 미리보기 가능
- 다른 HuggingFace 도구(Trainer, TRL)와 원활한 통합

**단점**:
- 대용량 비공개 데이터셋은 스토리지 비용 발생 가능
- 로컬 전용 관리에는 DVC가 더 적합
- 세밀한 데이터 파이프라인 관리 기능 부족

---

### 2.3 데이터 Lineage 추적 방법

파인튜닝 프로젝트에서 데이터 계보(lineage)를 추적하는 실용적 방법:

1. **MLflow와 데이터셋 연결**: `mlflow.log_input()`으로 훈련에 사용된 데이터셋 버전 기록
2. **DVC + Git**: 데이터 버전(.dvc 파일)과 코드 버전(Git 커밋)이 자동으로 연결
3. **메타데이터 파일**: 각 데이터셋에 `metadata.json`을 포함하여 원본, 가공 과정, 필터링 기준 기록
4. **명명 규칙**: `dataset-v{버전}-{날짜}-{설명}.jsonl` 형식으로 파일명 관리

---

## 3. 모델 레지스트리 & 버전 관리

### 3.1 MLflow Model Registry

**개요**: MLflow에 내장된 모델 관리 시스템. 모델 버전 관리, 스테이지 전환, 메타데이터 태깅을 지원한다.

**모델 등록 및 스테이지 관리**:
```python
import mlflow

# 실험 실행 중 모델 등록
with mlflow.start_run():
    mlflow.log_params({...})
    mlflow.log_metrics({...})

    # 모델 로깅 + 레지스트리 등록
    mlflow.transformers.log_model(
        transformers_model=model,
        artifact_path="lora-adapter",
        registered_model_name="my-llm-lora"
    )

# 또는 기존 실행에서 모델 등록
mlflow.register_model(
    model_uri="runs:/RUN_ID/lora-adapter",
    name="my-llm-lora"
)
```

**버전 및 별칭(Alias) 관리**:
```python
from mlflow import MlflowClient
client = MlflowClient()

# 모델 버전에 별칭 설정 (MLflow 2.x+)
client.set_registered_model_alias("my-llm-lora", "champion", version=3)
client.set_registered_model_alias("my-llm-lora", "challenger", version=5)

# 별칭으로 모델 로드
model = mlflow.transformers.load_model("models:/my-llm-lora@champion")

# 태그 추가
client.set_model_version_tag("my-llm-lora", version=3, key="eval_score", value="0.85")
client.set_model_version_tag("my-llm-lora", version=3, key="base_model", value="llama-3.1-8b")
```

**스테이징 워크플로우 (개인 프로젝트용 간소화)**:
- `@dev` → 훈련 직후 자동 등록
- `@staging` → 평가 통과 후 수동 전환
- `@champion` → 배포/서빙에 사용할 최종 모델

---

### 3.2 HuggingFace Hub

**개요**: 900,000개 이상의 모델을 호스팅하는 세계 최대의 ML 모델 저장소. Git LFS 기반 버전 관리.

**모델 업로드/다운로드**:
```python
from huggingface_hub import HfApi

api = HfApi()

# 모델 저장소 생성
api.create_repo("my-username/my-finetuned-llm", private=True)

# LoRA 어댑터 업로드
api.upload_folder(
    folder_path="./output/lora_adapter/",
    repo_id="my-username/my-finetuned-llm",
    commit_message="LoRA adapter v1 - trained on dataset v2"
)

# 또는 Trainer에서 직접 업로드
trainer.push_to_hub(commit_message="Fine-tuned model v1")

# 모델 다운로드
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("my-username/my-finetuned-llm")
```

**모델 카드 작성**:
```markdown
---
license: apache-2.0
base_model: meta-llama/Llama-3.1-8B
tags:
  - fine-tuned
  - lora
  - korean
datasets:
  - my-username/my-sft-dataset
---

# My Fine-tuned LLM

## 모델 설명
- 베이스 모델: Llama 3.1 8B
- 파인튜닝 방법: LoRA (r=16, alpha=32)
- 데이터셋: 한국어 SFT 데이터 10K 샘플

## 훈련 하이퍼파라미터
- Learning rate: 2e-4
- Batch size: 4 (gradient accumulation 8)
- Epochs: 3

## 평가 결과
| 벤치마크 | 점수 |
|---------|------|
| KoBEST | 0.82 |
```

---

### 3.3 모델 아티팩트 관리

**LoRA 어댑터 관리**:
```
output/
├── lora_adapter/
│   ├── adapter_config.json    # LoRA 설정 (r, alpha, target_modules)
│   ├── adapter_model.safetensors  # 어댑터 가중치 (보통 수십~수백MB)
│   └── tokenizer/             # 토크나이저 (변경된 경우)
```
- LoRA 어댑터는 크기가 작아 Git으로도 관리 가능하지만, Git LFS 사용 권장
- 베이스 모델 버전을 반드시 기록 (어댑터는 특정 베이스 모델에 종속)

**GGUF 파일 관리**:
- GGUF: llama.cpp에서 사용하는 양자화 모델 포맷
- 크기가 크므로 (수 GB) Git LFS 또는 HuggingFace Hub에 저장
- LoRA 어댑터도 GGUF로 변환 가능: `convert_lora_to_gguf.py` 사용
- llama.cpp에서 LoRA GGUF를 핫 로드 가능 (`--lora adapter.gguf`)

**Git LFS 활용**:
```bash
# Git LFS 설치
git lfs install

# 대용량 파일 패턴 추적 설정
git lfs track "*.safetensors"
git lfs track "*.gguf"
git lfs track "*.bin"
git lfs track "*.pt"

# .gitattributes 커밋
git add .gitattributes
git commit -m "Configure Git LFS for model files"

# 이후 일반 Git 명령으로 사용
git add output/model.safetensors
git commit -m "Add fine-tuned model v1"
git push
```

---

## 4. 자동화 & CI/CD for ML

### 4.1 GitHub Actions 기반 ML 파이프라인

**기본 구조** (`.github/workflows/ml-pipeline.yml`):
```yaml
name: ML Pipeline

on:
  push:
    branches: [main]
    paths:
      - 'data/**'        # 데이터 변경 시
      - 'config/**'       # 설정 변경 시
      - 'src/**'          # 코드 변경 시
  workflow_dispatch:       # 수동 실행

jobs:
  train:
    runs-on: ubuntu-latest   # GPU 필요 시 self-hosted runner 사용
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install dvc[s3]

      - name: Pull data with DVC
        run: dvc pull
        env:
          AWS_ACCESS_KEY_ID: ${{ secrets.AWS_ACCESS_KEY_ID }}
          AWS_SECRET_ACCESS_KEY: ${{ secrets.AWS_SECRET_ACCESS_KEY }}

      - name: Run training pipeline
        run: dvc repro

      - name: Upload metrics
        run: |
          echo "## Training Results" >> $GITHUB_STEP_SUMMARY
          cat output/metrics.json >> $GITHUB_STEP_SUMMARY
```

### 4.2 훈련 자동 트리거

**데이터 변경 감지**:
```yaml
on:
  push:
    paths:
      - 'data/**.jsonl'
      - 'data/**.dvc'      # DVC 메타파일 변경 = 데이터 업데이트
```

**스케줄 기반 재훈련**:
```yaml
on:
  schedule:
    - cron: '0 0 * * 0'   # 매주 일요일 자정
```

### 4.3 모델 자동 평가 및 배포 파이프라인

```yaml
  evaluate:
    needs: train
    runs-on: ubuntu-latest
    steps:
      - name: Run evaluation
        run: python src/evaluate.py --model output/lora_adapter/

      - name: Check quality gate
        run: |
          SCORE=$(cat output/eval_score.txt)
          if (( $(echo "$SCORE < 0.8" | bc -l) )); then
            echo "Quality gate failed: $SCORE < 0.8"
            exit 1
          fi

  deploy:
    needs: evaluate
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - name: Push to HuggingFace Hub
        run: |
          python -c "
          from huggingface_hub import HfApi
          api = HfApi()
          api.upload_folder(
              folder_path='./output/lora_adapter/',
              repo_id='my-username/my-model',
              token='${{ secrets.HF_TOKEN }}'
          )
          "

      - name: Update MLflow Registry
        run: |
          python -c "
          import mlflow
          client = mlflow.MlflowClient()
          client.set_registered_model_alias('my-model', 'champion', version=latest)
          "
```

### 4.4 DVC + GitHub Actions 통합 예시

```yaml
name: DVC Pipeline

on:
  push:
    branches: [main]

jobs:
  reproduce:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v4
        with:
          python-version: '3.11'

      - name: Install DVC
        run: pip install dvc dvc-gdrive  # 또는 dvc-s3

      - name: Configure DVC remote
        run: |
          dvc remote modify myremote gdrive_client_id ${{ secrets.GDRIVE_CLIENT_ID }}
          dvc remote modify myremote gdrive_client_secret ${{ secrets.GDRIVE_CLIENT_SECRET }}

      - name: Pull data
        run: dvc pull

      - name: Reproduce pipeline
        run: dvc repro

      - name: Push results
        run: |
          dvc push
          git add dvc.lock output/metrics.json
          git commit -m "Update pipeline results" || true
          git push
```

**주의: GPU 훈련과 GitHub Actions**:
- GitHub Actions의 기본 러너에는 GPU가 없음
- 가정용 환경에서는 **self-hosted runner**를 로컬 GPU 머신에 설치하여 사용
- 또는 GitHub Actions는 평가/배포만 담당하고, 훈련은 로컬에서 수행

```bash
# Self-hosted runner 설정 (로컬 GPU 머신에서)
# GitHub 저장소 Settings > Actions > Runners > New self-hosted runner
# 지시에 따라 설치 후:
./run.sh  # 러너 시작
```

```yaml
# 워크플로우에서 self-hosted 러너 사용
jobs:
  train:
    runs-on: self-hosted   # 로컬 GPU 머신에서 실행
    steps:
      - uses: actions/checkout@v4
      - run: python src/train.py
```

---

## 5. 설정 관리 & 재현성

### 5.1 Hydra (설정 관리 프레임워크)

**개요**: Meta(Facebook)가 개발한 Python 설정 관리 프레임워크. 계층적 YAML 설정을 Python 코드에서 간편하게 사용할 수 있다.

**구조 예시**:
```
my-project/
├── conf/
│   ├── config.yaml          # 메인 설정
│   ├── model/
│   │   ├── llama3-8b.yaml
│   │   └── qwen2.5-7b.yaml
│   ├── training/
│   │   ├── lora.yaml
│   │   └── full.yaml
│   └── dataset/
│       ├── korean-sft.yaml
│       └── english-sft.yaml
└── train.py
```

```yaml
# conf/config.yaml
defaults:
  - model: llama3-8b
  - training: lora
  - dataset: korean-sft

output_dir: ./output
seed: 42
```

```yaml
# conf/model/llama3-8b.yaml
name: meta-llama/Llama-3.1-8B
max_seq_length: 2048
quantization: 4bit
```

```yaml
# conf/training/lora.yaml
method: lora
r: 16
alpha: 32
target_modules: [q_proj, k_proj, v_proj, o_proj]
learning_rate: 2e-4
batch_size: 4
gradient_accumulation_steps: 8
epochs: 3
```

```python
# train.py
import hydra
from omegaconf import DictConfig

@hydra.main(version_base=None, config_path="conf", config_name="config")
def train(cfg: DictConfig):
    print(f"Model: {cfg.model.name}")
    print(f"LoRA r: {cfg.training.r}")
    print(f"Dataset: {cfg.dataset.name}")
    # 훈련 로직...

if __name__ == "__main__":
    train()
```

```bash
# 명령줄에서 설정 오버라이드
python train.py model=qwen2.5-7b training.learning_rate=1e-4

# 멀티런 (여러 설정 조합 실행)
python train.py --multirun training.r=8,16,32 training.learning_rate=1e-4,2e-4
```

**장점**:
- 설정 조합을 체계적으로 관리
- 커맨드라인 오버라이드로 실험 유연성
- 멀티런으로 하이퍼파라미터 스윕
- 실행 시 자동으로 설정 스냅샷 저장

---

### 5.2 YAML 기반 설정 (Axolotl / LLaMA-Factory 스타일)

대부분의 LLM 파인튜닝 프레임워크는 이미 YAML 기반 설정을 사용한다.

**Axolotl 설정 예시**:
```yaml
base_model: meta-llama/Llama-3.1-8B-Instruct
model_type: LlamaForCausalLM
load_in_4bit: true

adapter: lora
lora_r: 16
lora_alpha: 32
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj

dataset:
  - path: my-dataset.jsonl
    type: sharegpt

sequence_len: 2048
micro_batch_size: 4
gradient_accumulation_steps: 8
num_epochs: 3
learning_rate: 2e-4
optimizer: adamw_torch

seed: 42       # 재현성을 위한 시드 설정

# W&B 통합
wandb_project: my-finetuning
wandb_log_model: end
```

**LLaMA-Factory 설정 예시**:
```yaml
model_name_or_path: meta-llama/Llama-3.1-8B-Instruct
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: q_proj,k_proj,v_proj,o_proj

dataset: my_dataset
template: llama3

cutoff_len: 2048
per_device_train_batch_size: 4
gradient_accumulation_steps: 8
num_train_epochs: 3
learning_rate: 2.0e-4

output_dir: output/llama3-lora
report_to: wandb
```

**설정 버전 관리 팁**:
- 각 실험의 설정 파일을 `configs/` 디렉토리에 저장
- 파일명에 날짜/버전 포함: `config-v3-2026-03-05.yaml`
- Git으로 설정 변경 이력 추적
- MLflow에 설정 파일을 아티팩트로 함께 로깅

---

### 5.3 환경 재현성

**conda-lock** (Conda 환경 잠금):
```bash
pip install conda-lock

# 환경 파일에서 잠금 파일 생성
conda-lock -f environment.yml -p linux-64

# 잠금 파일로 환경 생성 (동일한 패키지 버전 보장)
conda-lock install conda-lock.yml
```

**pip-compile** (pip-tools):
```bash
pip install pip-tools

# requirements.in (직접 의존성만 기록)
# torch>=2.1
# transformers>=4.40
# peft>=0.10
# trl>=0.8

# 잠금 파일 생성
pip-compile requirements.in -o requirements.txt

# 설치
pip-sync requirements.txt
```

**Docker 기반 환경**:
```dockerfile
FROM nvidia/cuda:12.1-devel-ubuntu22.04

RUN pip install torch==2.4.0 \
    transformers==4.45.0 \
    peft==0.13.0 \
    trl==0.11.0 \
    bitsandbytes==0.44.0

COPY . /workspace
WORKDIR /workspace
CMD ["python", "train.py"]
```

**추천 조합**: `pip-compile` + Docker
- `pip-compile`로 정확한 패키지 버전 고정
- Docker로 OS/CUDA 환경까지 재현
- `requirements.txt`를 Git에 함께 커밋

---

### 5.4 시드 관리 및 결정적 훈련

**PyTorch 시드 설정**:
```python
import torch
import numpy as np
import random

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 결정적 동작 활성화 (성능 약간 저하 가능)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
```

**HuggingFace Trainer에서 시드**:
```python
from transformers import TrainingArguments

args = TrainingArguments(
    seed=42,           # 데이터 샘플링, 가중치 초기화 시드
    data_seed=42,      # 데이터셋 셔플링 시드
    # ...
)
```

**Axolotl에서 시드**:
```yaml
seed: 42
```

**주의사항**:
- GPU 연산의 완전한 결정적 동작은 보장하기 어려움 (부동소수점 연산 순서)
- `torch.use_deterministic_algorithms(True)` 사용 시 일부 연산에서 에러 발생 가능
- 실용적 접근: 시드를 고정하되, 완벽한 재현보다는 "유사한 결과"를 목표로 함
- 시드값을 실험 로그에 반드시 기록

---

## 6. 추천 도구 스택 (가정용 GPU 파인튜닝)

### 초보자 권장 스택

| 영역 | 도구 | 이유 |
|------|------|------|
| 실험 추적 | W&B (무료) 또는 MLflow | W&B는 설정 간편, MLflow는 완전 로컬 |
| 데이터 버전 관리 | DVC + Git | 가장 성숙한 오픈소스 솔루션 |
| 모델 레지스트리 | HuggingFace Hub | 커뮤니티 공유, LoRA/GGUF 관리 편리 |
| 설정 관리 | YAML (Axolotl/LLaMA-Factory 내장) | 별도 프레임워크 불필요 |
| 환경 재현성 | pip-compile + Docker | 간편하면서도 확실한 재현성 |
| CI/CD | GitHub Actions (선택사항) | 개인 프로젝트에서는 수동 워크플로우로 충분 |

### 중급자 권장 스택

| 영역 | 도구 | 이유 |
|------|------|------|
| 실험 추적 | MLflow (로컬 서버) | 모델 레지스트리 통합 관리 |
| 데이터 버전 관리 | DVC + Git | 파이프라인 기능 활용 |
| 모델 레지스트리 | MLflow + HuggingFace Hub | MLflow로 내부 관리, Hub로 공유 |
| 설정 관리 | Hydra + YAML | 체계적 실험 설정 관리 |
| 환경 재현성 | conda-lock + Docker | 완전한 환경 재현 |
| CI/CD | GitHub Actions + DVC | self-hosted runner로 GPU 훈련 자동화 |

---

## 참고 자료

- MLflow 공식 문서: https://mlflow.org/docs/latest/
- W&B LLM Fine-tuning 가이드: https://wandb.ai/site/solutions/llm-fine-tuning/
- DVC 공식 문서: https://dvc.org/doc
- HuggingFace Hub 문서: https://huggingface.co/docs/hub/
- Hydra 공식 문서: https://hydra.cc/docs/intro/
- Axolotl 설정 레퍼런스: https://docs.axolotl.ai/docs/config-reference.html
- GitHub Actions ML 파이프라인 예시: https://blog.4geeks.io/implementing-ci-cd-for-machine-learning-models-with-github-actions/
