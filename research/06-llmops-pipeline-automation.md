# LLMOps 파이프라인 자동화 & 엔드투엔드 워크플로우

> 조사일: 2026-03-05
> 목적: 가정용 GPU 환경에서 LLM 파인튜닝의 전체 라이프사이클을 자동화하는 LLMOps 파이프라인 설계를 위한 리서치

---

## 1. LLMOps 전체 라이프사이클

### 1.1 LLMOps vs MLOps 차이점

| 구분 | MLOps | LLMOps |
|------|-------|--------|
| **핵심 초점** | 모델 훈련/재훈련 파이프라인 | 프롬프트 관리, 출력 품질, API 비용 제어 |
| **모델 전제** | 처음부터 커스텀 모델 훈련 | 사전학습된 파운데이션 모델 활용 |
| **데이터** | 구조화된 데이터 (테이블, 이미지, 오디오) | 비구조화 텍스트, 프롬프트 |
| **반복 주기** | 느림 (재훈련 기반) | 빠름 (프롬프트/RAG/가드레일 반복) |
| **모니터링** | 데이터 드리프트, 모델 정확도 | 환각 감지, 독성, 토큰 비용, 인간 피드백 |
| **비용 구조** | 데이터 수집/모델 훈련 중심 | 추론/API 호출 중심 |
| **핵심 도구** | MLflow, Kubeflow, SageMaker | LangChain, LangSmith, Arize, Promptfoo |
| **평가 방식** | 정확도, F1, 혼동 행렬 | LLM-as-a-Judge, 인간 평가, 안전성 |

**파인튜닝 관점에서의 LLMOps**: 파인튜닝은 LLMOps에서 "최후의 수단"으로 취급된다. 프롬프트 엔지니어링과 RAG로 해결 불가능한 경우에만 파인튜닝을 고려하며, 이때 MLOps의 훈련 파이프라인 개념이 LLMOps에 통합된다.

> "프롬프트 엔지니어링으로 빠른 성과 → RAG로 정확성/근거 확보 → 파인튜닝으로 일관성/규모 확보" (업계 Rule of Thumb)

### 1.2 LLM 파인튜닝 라이프사이클 (7단계)

업계에서 표준화된 7단계 파인튜닝 파이프라인:

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌─────────────┐
│ 1. 데이터    │───▶│ 2. 모델      │───▶│ 3. 훈련      │───▶│ 4. 파인     │
│    준비      │    │    초기화    │    │    설정      │    │    튜닝     │
└─────────────┘    └──────────────┘    └──────────────┘    └─────────────┘
                                                                  │
┌─────────────┐    ┌──────────────┐    ┌──────────────┐          │
│ 7. 모니터링  │◀───│ 6. 배포      │◀───│ 5. 평가/     │◀─────────┘
│    & 유지    │    │              │    │    검증      │
└─────────────┘    └──────────────┘    └──────────────┘
```

각 단계별 자동화 포인트:

| 단계 | 자동화 포인트 | 도구/방법 |
|------|-------------|----------|
| 1. 데이터 준비 | 수집, 정제, 포맷팅, 분할 | 커스텀 스크립트, datasets 라이브러리 |
| 2. 모델 초기화 | 베이스 모델 선택/다운로드 | HuggingFace Hub, snapshot_download |
| 3. 훈련 설정 | 하이퍼파라미터, 환경 구성 | YAML 설정, Axolotl |
| 4. 파인튜닝 | 훈련 실행, 체크포인팅 | Unsloth, PEFT, DeepSpeed |
| 5. 평가/검증 | 벤치마크, 메트릭 측정 | lm-evaluation-harness, LLM-as-Judge |
| 6. 배포 | 양자화, 포맷 변환, 서빙 | llama.cpp, GGUF, Ollama |
| 7. 모니터링 | 성능 추적, 비용 관리 | W&B, TensorBoard, 커스텀 대시보드 |

### 1.3 2025-2026 베스트 프랙티스

- **PEFT 우선**: LoRA/QLoRA로 시작, 전체 파인튜닝은 ROI가 확실할 때만
- **데이터 품질 > 양**: 1,000개 고품질 예제가 10,000개 저품질보다 효과적
- **YAML 기반 설정**: Axolotl 등을 통한 선언적 훈련 설정
- **자동 체크포인팅**: 15-30분 간격으로 진행 상태 저장
- **실험 추적**: W&B 또는 MLflow로 모든 실험 기록
- **Docker 환경**: 재현성을 위한 컨테이너화

---

## 2. 데이터 파이프라인 자동화

### 2.1 데이터 수집 → 전처리 → 검증 → 포맷팅

```
[원시 데이터] → [수집] → [정제] → [검증] → [포맷팅] → [분할] → [토큰화]
     │            │         │         │          │         │         │
     ▼            ▼         ▼         ▼          ▼         ▼         ▼
  다양한       크롤링/    중복제거   품질검증   Alpaca/   80/10/10  토크나이저
  소스        API/HF     PII제거   유해필터   ShareGPT  Train/    적용
              datasets   오류수정   편향검사   JSONL     Val/Test
```

### 2.2 데이터 품질 검증 자동화

자동화 스크립트로 구현해야 할 검증 항목:

```python
# 데이터 품질 검증 파이프라인 구조
class DataValidator:
    def check_duplicates(self, dataset) -> Report
    def check_pii(self, dataset) -> Report          # 개인정보 탐지
    def check_toxic_content(self, dataset) -> Report # 유해 콘텐츠 필터
    def check_format_consistency(self, dataset) -> Report
    def check_label_balance(self, dataset) -> Report
    def check_length_distribution(self, dataset) -> Report
    def check_language(self, dataset) -> Report      # 언어 일관성
    def generate_report(self) -> QualityReport
```

**데이터 품질 체크리스트** (자동화 대상):
- 엣지 케이스를 커버하는 다양한 예제
- 카테고리별 균형 잡힌 분포
- 명확하고 일관된 포맷
- 편향과 오류 없음
- 프로덕션 데이터를 대표

### 2.3 토큰 길이 분포 분석 자동화

```python
# 토큰 길이 분석 자동화 예시
from transformers import AutoTokenizer
import matplotlib.pyplot as plt

def analyze_token_distribution(dataset, tokenizer_name):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    lengths = [len(tokenizer.encode(text)) for text in dataset]

    stats = {
        "mean": np.mean(lengths),
        "median": np.median(lengths),
        "max": np.max(lengths),
        "p95": np.percentile(lengths, 95),
        "p99": np.percentile(lengths, 99),
        "over_context": sum(1 for l in lengths if l > context_window)
    }

    # 히스토그램 자동 생성
    plt.hist(lengths, bins=50)
    plt.savefig("token_distribution.png")
    return stats
```

### 2.4 Alpaca/ShareGPT 형식 자동 변환

**Alpaca 형식:**
```json
{
  "instruction": "사용자 지시사항",
  "input": "추가 입력 (선택)",
  "output": "기대 출력"
}
```

**ShareGPT 형식:**
```json
{
  "conversations": [
    {"from": "human", "value": "질문"},
    {"from": "gpt", "value": "답변"},
    {"from": "human", "value": "후속 질문"},
    {"from": "gpt", "value": "후속 답변"}
  ]
}
```

**변환 자동화**: Axolotl은 YAML 설정에서 데이터셋 형식을 지정하면 자동 변환을 수행한다:
```yaml
datasets:
  - path: my_dataset.jsonl
    type: alpaca  # 또는 sharegpt, completion 등
```

---

## 3. 훈련 파이프라인 자동화

### 3.1 하이퍼파라미터 탐색 자동화

#### Optuna
- **방식**: Bayesian Optimization (TPE), CMA-ES, 다목적 최적화
- **특징**: define-by-run 스타일, 동적 탐색 공간 구성
- **v4.5+**: 제약 조건 기반 다목적 최적화 지원
- **OptunaHub**: 커뮤니티 사전 정의 샘플러 활용 가능
- **AutoSampler**: 자동으로 최적 샘플링 전략 선택

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    lora_r = trial.suggest_categorical("lora_r", [8, 16, 32, 64])
    lora_alpha = trial.suggest_categorical("lora_alpha", [16, 32, 64])
    batch_size = trial.suggest_categorical("batch_size", [4, 8, 16])

    # 훈련 실행 후 검증 loss 반환
    val_loss = train_model(lr, lora_r, lora_alpha, batch_size)
    return val_loss

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=20)
```

#### Ray Tune
- **방식**: ASHA (비동기 successive halving), PBT (Population Based Training)
- **특징**: 분산 실행, Optuna/HyperOpt 통합
- **활용**: 단일 GPU 환경에서도 순차적 trial 실행 가능

```python
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch

scheduler = ASHAScheduler(metric="loss", mode="min", grace_period=1)
optuna_search = OptunaSearch(metric="loss", mode="min")

tuner = tune.Tuner(
    train_model,
    param_space=search_space,
    tune_config=tune.TuneConfig(
        search_alg=optuna_search,
        scheduler=scheduler,
        num_samples=20
    )
)
tuner.fit()
```

#### 가정용 GPU에서의 전략
- **trial 수 제한**: 10-20회로 제한 (GPU 시간 절약)
- **ASHA 스케줄러**: 성능 낮은 trial 조기 종료
- **순차 실행**: 단일 GPU이므로 병렬 불가, 순차적으로 실행
- **이전 결과 활용**: Optuna의 `points_to_evaluate`로 이미 알려진 좋은 설정에서 시작

### 3.2 훈련 스케줄링 및 큐 관리

가정용 환경에서의 간단한 훈련 큐 관리:

```bash
# 간단한 훈련 큐 스크립트
#!/bin/bash
QUEUE_DIR="./training_queue"
LOG_DIR="./training_logs"

for config in $QUEUE_DIR/*.yaml; do
    echo "[$(date)] Starting: $config"
    python train.py --config "$config" 2>&1 | tee "$LOG_DIR/$(basename $config .yaml).log"

    if [ $? -ne 0 ]; then
        echo "[$(date)] FAILED: $config" >> "$LOG_DIR/failures.log"
        # 체크포인트에서 재시작 시도
        python train.py --config "$config" --resume_from_checkpoint 2>&1 | \
            tee -a "$LOG_DIR/$(basename $config .yaml).log"
    fi

    echo "[$(date)] Completed: $config"
done
```

### 3.3 체크포인트 자동 관리 및 조기 종료

#### 체크포인트 전략

| 전략 | 설명 | 적합 환경 |
|------|------|----------|
| Full Checkpointing | 전체 모델 상태를 단일 파일로 저장 | 소규모 모델 (7B 이하) |
| Sharded Checkpointing | 여러 파일로 분산 저장 | 대규모 모델, 다중 GPU |
| 증분 체크포인팅 | 변경된 부분만 저장 | 디스크 절약 필요 시 |

**체크포인트에 포함해야 할 항목:**
- 모델 가중치 (FP32 마스터 복사본)
- 옵티마이저 상태 (FP32)
- 학습률 스케줄러 상태
- AMP Loss Scaler (혼합 정밀도 사용 시)
- 현재 에포크/스텝 번호
- 랜덤 시드 상태

**조기 종료 자동화:**
```python
# Hugging Face Trainer에서의 조기 종료
from transformers import EarlyStoppingCallback

trainer = Trainer(
    model=model,
    args=training_args,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3,  # 3회 연속 개선 없으면 중단
            early_stopping_threshold=0.001
        )
    ]
)
```

**체크포인트 자동 정리:**
```yaml
# Axolotl YAML 설정 예시
save_strategy: steps
save_steps: 500
save_total_limit: 3          # 최근 3개만 유지
load_best_model_at_end: true
metric_for_best_model: eval_loss
greater_is_better: false
```

### 3.4 훈련 실패 자동 복구

```python
# 체크포인트에서 자동 재개 래퍼
import os
import sys
import subprocess
import time

def train_with_auto_resume(config_path, max_retries=3):
    checkpoint_dir = get_checkpoint_dir(config_path)

    for attempt in range(max_retries):
        cmd = ["python", "train.py", "--config", config_path]

        # 체크포인트가 있으면 재개
        latest_ckpt = find_latest_checkpoint(checkpoint_dir)
        if latest_ckpt:
            cmd.extend(["--resume_from_checkpoint", latest_ckpt])
            print(f"[Attempt {attempt+1}] Resuming from {latest_ckpt}")

        result = subprocess.run(cmd)

        if result.returncode == 0:
            print("Training completed successfully!")
            return True

        print(f"[Attempt {attempt+1}] Training failed. Waiting 30s...")
        time.sleep(30)  # GPU 쿨다운 대기

    print(f"Training failed after {max_retries} attempts")
    return False
```

**Ray를 활용한 장애 복구:**
- Ray는 노드 장애 시 자동으로 작업을 건강한 노드에 재분배
- 체크포인트 복구를 내장 기능으로 제공
- GPU 사용률 80% 이상 유지를 목표로 모니터링
- 가정용 단일 노드에서도 프로세스 장애 복구에 유용

---

## 4. 평가 → 배포 자동화

### 4.1 훈련 완료 후 자동 벤치마크 실행

**EleutherAI LM Evaluation Harness** (표준 벤치마크 프레임워크):
```bash
# 자동 벤치마크 실행 스크립트
lm_eval --model hf \
    --model_args pretrained=./output/merged-model \
    --tasks mmlu,hellaswag,arc_easy,arc_challenge,winogrande \
    --batch_size auto \
    --output_path ./eval_results/
```

**LLM-as-a-Judge 패턴:**
```python
# 자동 A/B 테스트 - 이전 버전 vs 새 버전
from llm_eval_framework import EvaluationRunner

providers = {
    "baseline": load_model("./models/v1.0"),
    "candidate": load_model("./models/v1.1"),
}

for name, model in providers.items():
    runner = EvaluationRunner(model_fn=model)
    results = runner.evaluate(test_cases)
    print(f"{name}: {runner.get_summary()['overall_score']:.2f}")
```

**Promptfoo를 활용한 프롬프트 회귀 테스트:**
- 새 모델 버전이 기존 프롬프트에서 성능 저하가 없는지 자동 검증
- 포맷, 톤, 정확성, 응답 구조 자동 체크

### 4.2 자동 GGUF 변환 파이프라인

```bash
#!/bin/bash
# 자동 GGUF 변환 스크립트
MODEL_DIR="./output/merged-model"
OUTPUT_DIR="./output/gguf"
LLAMA_CPP_DIR="./tools/llama.cpp"

# 1. HuggingFace → GGUF (FP16) 변환
python $LLAMA_CPP_DIR/convert_hf_to_gguf.py \
    $MODEL_DIR \
    --outfile $OUTPUT_DIR/model-f16.gguf \
    --outtype f16

# 2. 양자화 (여러 형식으로)
for QUANT in Q4_K_M Q5_K_M Q6_K Q8_0; do
    $LLAMA_CPP_DIR/build/bin/llama-quantize \
        $OUTPUT_DIR/model-f16.gguf \
        $OUTPUT_DIR/model-${QUANT}.gguf \
        $QUANT
    echo "Quantized to $QUANT: $(ls -lh $OUTPUT_DIR/model-${QUANT}.gguf)"
done
```

**양자화 형식 선택 가이드:**

| 형식 | 비트/가중치 | VRAM 사용 | 품질 | 용도 |
|------|-----------|----------|------|------|
| Q4_K_M | ~4.8 | 최소 | 양호 | 메모리 제한 환경 |
| Q5_K_M | ~5.7 | 중간 | 좋음 | 균형 잡힌 선택 |
| Q6_K | ~6.6 | 중상 | 매우 좋음 | 품질 우선 |
| Q8_0 | ~8.5 | 높음 | 최고 | FP16에 근접 |

### 4.3 자동 Ollama 등록 및 서빙

```bash
#!/bin/bash
# Ollama 자동 등록 스크립트
MODEL_NAME="my-finetuned-model"
VERSION="v1.1"
GGUF_PATH="./output/gguf/model-Q5_K_M.gguf"

# 1. Modelfile 생성
cat > Modelfile <<EOF
FROM $GGUF_PATH
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 4096

SYSTEM """당신은 도움이 되는 AI 어시스턴트입니다."""
EOF

# 2. Ollama에 모델 생성
ollama create ${MODEL_NAME}:${VERSION} -f Modelfile

# 3. 간단한 테스트
echo "Testing model..."
ollama run ${MODEL_NAME}:${VERSION} "Hello, how are you?" --verbose

# 4. 이전 버전 정리 (선택)
# ollama rm ${MODEL_NAME}:v1.0

echo "Model ${MODEL_NAME}:${VERSION} registered successfully!"
```

### 4.4 자동 비교 리포트 생성

```python
# 버전 간 자동 비교 리포트
def generate_comparison_report(baseline_results, candidate_results, output_path):
    report = {
        "date": datetime.now().isoformat(),
        "baseline_version": baseline_results["version"],
        "candidate_version": candidate_results["version"],
        "benchmarks": {},
        "recommendation": ""
    }

    improvements = 0
    regressions = 0

    for task in baseline_results["tasks"]:
        baseline_score = baseline_results["tasks"][task]
        candidate_score = candidate_results["tasks"][task]
        delta = candidate_score - baseline_score

        report["benchmarks"][task] = {
            "baseline": baseline_score,
            "candidate": candidate_score,
            "delta": delta,
            "status": "improved" if delta > 0 else "regressed"
        }

        if delta > 0: improvements += 1
        elif delta < 0: regressions += 1

    # 자동 배포 결정
    if regressions == 0 and improvements > 0:
        report["recommendation"] = "AUTO_DEPLOY"
    elif regressions > 0:
        report["recommendation"] = "MANUAL_REVIEW"
    else:
        report["recommendation"] = "NO_CHANGE"

    save_report(report, output_path)
    return report
```

### 4.5 엔드투엔드 배포 파이프라인

```
[훈련 완료] → [자동 평가] → [기준 충족?] → [GGUF 변환] → [Ollama 등록] → [서빙 시작]
                                │ No                                          │
                                ▼                                             ▼
                          [알림 발송]                                   [비교 리포트]
                          [수동 검토]                                   [버전 태깅]
```

---

## 5. 프로젝트 디렉토리 구조 설계

### 5.1 표준 디렉토리 구조

```
llm-finetune-project/
├── README.md                    # 프로젝트 개요
├── pyproject.toml               # Python 프로젝트 설정
├── Makefile                     # 자동화 명령어
├── Dockerfile                   # 훈련 환경 컨테이너
├── docker-compose.yml           # 서비스 구성
│
├── configs/                     # 설정 파일
│   ├── base.yaml               # 공통 설정
│   ├── models/                  # 모델별 설정
│   │   ├── llama3-8b-lora.yaml
│   │   └── mistral-7b-qlora.yaml
│   ├── data/                    # 데이터셋 설정
│   │   ├── alpaca-ko.yaml
│   │   └── sharegpt-custom.yaml
│   └── eval/                    # 평가 설정
│       └── benchmarks.yaml
│
├── data/                        # 데이터
│   ├── raw/                     # 원시 데이터
│   ├── processed/               # 전처리된 데이터
│   ├── validated/               # 검증 완료 데이터
│   └── splits/                  # 훈련/검증/테스트 분할
│       ├── train.jsonl
│       ├── val.jsonl
│       └── test.jsonl
│
├── scripts/                     # 자동화 스크립트
│   ├── data/                    # 데이터 관련
│   │   ├── prepare.py          # 데이터 전처리
│   │   ├── validate.py         # 데이터 검증
│   │   ├── convert_format.py   # 형식 변환
│   │   └── analyze_tokens.py   # 토큰 분석
│   ├── train/                   # 훈련 관련
│   │   ├── train.py            # 훈련 실행
│   │   ├── sweep.py            # 하이퍼파라미터 탐색
│   │   └── resume.py           # 체크포인트 재개
│   ├── eval/                    # 평가 관련
│   │   ├── benchmark.py        # 벤치마크 실행
│   │   ├── compare.py          # 버전 비교
│   │   └── report.py           # 리포트 생성
│   └── deploy/                  # 배포 관련
│       ├── merge_lora.py       # LoRA 어댑터 병합
│       ├── convert_gguf.sh     # GGUF 변환
│       ├── register_ollama.sh  # Ollama 등록
│       └── serve.sh            # 서빙 시작
│
├── src/                         # 소스 코드
│   ├── data/                    # 데이터 모듈
│   ├── training/                # 훈련 모듈
│   ├── evaluation/              # 평가 모듈
│   └── utils/                   # 유틸리티
│
├── experiments/                 # 실험 기록
│   ├── exp-001-baseline/
│   │   ├── config.yaml         # 실험 설정 스냅샷
│   │   ├── metrics.json        # 결과 메트릭
│   │   └── notes.md            # 실험 노트
│   └── exp-002-lora-r16/
│
├── models/                      # 모델 아티팩트
│   ├── adapters/                # LoRA 어댑터
│   ├── merged/                  # 병합된 모델
│   └── gguf/                    # GGUF 변환 모델
│
├── outputs/                     # 실행 출력
│   ├── checkpoints/             # 체크포인트
│   ├── logs/                    # 훈련 로그
│   ├── eval_results/            # 평가 결과
│   └── reports/                 # 비교 리포트
│
├── tools/                       # 외부 도구
│   └── llama.cpp/               # GGUF 변환용
│
├── tests/                       # 테스트
│   ├── test_data_pipeline.py
│   ├── test_training.py
│   └── test_evaluation.py
│
└── .github/                     # CI/CD (선택)
    └── workflows/
        └── validate-data.yml
```

### 5.2 YAML 기반 설정 관리

**base.yaml (공통 설정):**
```yaml
# 프로젝트 공통 설정
project:
  name: "my-finetune"
  version: "1.0.0"
  seed: 42

paths:
  data_dir: "./data"
  output_dir: "./outputs"
  model_dir: "./models"
  checkpoint_dir: "./outputs/checkpoints"

logging:
  wandb_project: "my-finetune"
  log_level: "INFO"
  save_strategy: "steps"
  save_steps: 500
  save_total_limit: 3
```

**models/llama3-8b-lora.yaml:**
```yaml
# Axolotl 호환 설정
base_model: meta-llama/Meta-Llama-3.1-8B-Instruct
model_type: LlamaForCausalLM
tokenizer_type: AutoTokenizer

load_in_4bit: true
adapter: lora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - v_proj
  - k_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

datasets:
  - path: ./data/splits/train.jsonl
    type: sharegpt

val_set_size: 0.1
sequence_len: 4096
micro_batch_size: 4
gradient_accumulation_steps: 4
num_epochs: 3
learning_rate: 2e-4
optimizer: adamw_torch
lr_scheduler: cosine
warmup_ratio: 0.1

bf16: auto
tf32: true
gradient_checkpointing: true
flash_attention: true

early_stopping_patience: 3
```

### 5.3 Makefile 자동화

```makefile
.PHONY: data train eval deploy all clean

# 데이터 파이프라인
data-prepare:
	python scripts/data/prepare.py --config configs/data/default.yaml

data-validate:
	python scripts/data/validate.py --input data/processed/

data-analyze:
	python scripts/data/analyze_tokens.py --input data/splits/train.jsonl

data: data-prepare data-validate data-analyze

# 훈련
train:
	python scripts/train/train.py --config configs/models/$(MODEL).yaml

train-resume:
	python scripts/train/resume.py --config configs/models/$(MODEL).yaml

sweep:
	python scripts/train/sweep.py --config configs/models/$(MODEL).yaml --n-trials 10

# 평가
eval:
	python scripts/eval/benchmark.py --model outputs/merged/

compare:
	python scripts/eval/compare.py --baseline models/v1.0 --candidate outputs/merged/

# 배포
merge:
	python scripts/deploy/merge_lora.py --config configs/models/$(MODEL).yaml

convert:
	bash scripts/deploy/convert_gguf.sh

register:
	bash scripts/deploy/register_ollama.sh

deploy: merge convert register

# 전체 파이프라인
all: data train eval deploy

# 정리
clean:
	rm -rf outputs/checkpoints/*
	rm -rf outputs/logs/*
```

---

## 6. 재현성 & 감사 추적

### 6.1 재현성 보장 방법

**시드 관리:**
```python
import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
```

### 6.2 환경 고정

**requirements.txt + pip-compile:**
```bash
# pip-tools로 정확한 버전 고정
pip install pip-tools
pip-compile requirements.in -o requirements.txt
# 또는
pip freeze > requirements.lock
```

**conda-lock:**
```bash
conda-lock --platform linux-64 -f environment.yml
```

### 6.3 Docker 기반 환경 격리

```dockerfile
# Dockerfile
FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

# 시스템 패키지
RUN apt-get update && apt-get install -y \
    python3.11 python3-pip git wget && \
    rm -rf /var/lib/apt/lists/*

# Python 의존성
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Axolotl 설치 (선택)
RUN pip install axolotl[all]

# 작업 디렉토리
WORKDIR /workspace
COPY . .

# 환경 변수
ENV PYTHONPATH=/workspace/src
ENV CUDA_VISIBLE_DEVICES=0

ENTRYPOINT ["python", "scripts/train/train.py"]
```

**docker-compose.yml:**
```yaml
version: '3.8'
services:
  train:
    build: .
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - WANDB_API_KEY=${WANDB_API_KEY}
    volumes:
      - ./data:/workspace/data
      - ./configs:/workspace/configs
      - ./outputs:/workspace/outputs
      - ./models:/workspace/models
      - huggingface_cache:/root/.cache/huggingface
    deploy:
      resources:
        reservations:
          devices:
            - capabilities: [gpu]

  ollama:
    image: ollama/ollama:latest
    runtime: nvidia
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
      - ./models/gguf:/models

volumes:
  huggingface_cache:
  ollama_data:
```

### 6.4 훈련 로그 및 메타데이터 자동 기록

```python
# 실험 메타데이터 자동 기록
import json
from datetime import datetime
import subprocess

def log_experiment_metadata(config, output_dir):
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "git_commit": subprocess.getoutput("git rev-parse HEAD"),
        "git_diff": subprocess.getoutput("git diff --stat"),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_info": {
            "name": torch.cuda.get_device_name(0),
            "memory_gb": torch.cuda.get_device_properties(0).total_mem / 1e9,
            "count": torch.cuda.device_count()
        },
        "pip_packages": subprocess.getoutput("pip freeze"),
        "hostname": os.uname().nodename
    }

    with open(f"{output_dir}/experiment_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata
```

**W&B 통합:**
```python
import wandb

wandb.init(
    project="my-finetune",
    config=training_config,
    tags=["qlora", "llama3-8b", "v1.1"],
    notes="실험 설명",
)

# 훈련 중 자동 로깅
# Trainer가 W&B에 loss, lr, GPU 메모리 등 자동 전송
```

---

## 7. 비용 최적화 자동화

### 7.1 GPU 사용률 모니터링 및 최적화

**nvidia-smi 기반 모니터링 스크립트:**
```bash
#!/bin/bash
# GPU 모니터링 (1분 간격, CSV 저장)
LOG_FILE="./outputs/logs/gpu_usage_$(date +%Y%m%d_%H%M%S).csv"
echo "timestamp,gpu_util,mem_util,mem_used_mb,temp,power_w" > $LOG_FILE

while true; do
    nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw \
        --format=csv,noheader,nounits | \
    while read line; do
        echo "$(date +%Y-%m-%d_%H:%M:%S),$line" >> $LOG_FILE
    done
    sleep 60
done
```

**GPU 사용률 최적화 포인트:**
- **배치 크기 최적화**: GPU 메모리가 허용하는 최대 배치 크기 사용
- **gradient accumulation**: 작은 배치를 누적하여 효과적 배치 크기 확대
- **데이터 로딩 최적화**: num_workers 조정으로 GPU 유휴 시간 최소화
- **혼합 정밀도 (bf16/fp16)**: 메모리 절약 + 속도 향상
- **Flash Attention**: 메모리 효율적 어텐션 계산
- **목표**: GPU 사용률 80% 이상 유지

### 7.2 훈련 시간 예측 모델

```python
def estimate_training_time(
    dataset_size: int,       # 학습 데이터 샘플 수
    seq_length: int,         # 시퀀스 길이
    batch_size: int,         # 배치 크기
    grad_accum: int,         # gradient accumulation 스텝
    num_epochs: int,         # 에포크 수
    tokens_per_second: float # GPU의 처리 속도 (사전 벤치마크)
):
    total_tokens = dataset_size * seq_length * num_epochs
    effective_batch = batch_size * grad_accum
    steps_per_epoch = dataset_size // effective_batch
    total_steps = steps_per_epoch * num_epochs

    # 토큰 처리량 기반 예측
    estimated_seconds = total_tokens / tokens_per_second

    # 오버헤드 (데이터 로딩, 체크포인팅 등) 20% 추가
    estimated_seconds *= 1.2

    return {
        "total_steps": total_steps,
        "estimated_hours": estimated_seconds / 3600,
        "total_tokens": total_tokens,
        "estimated_cost_kwh": estimate_power_cost(estimated_seconds)
    }
```

**소비자 GPU별 처리량 참고치 (QLoRA, 7B 모델 기준):**

| GPU | VRAM | 대략적 토큰/초 | 비고 |
|-----|------|--------------|------|
| RTX 3090 | 24GB | ~1,500-2,000 | bf16 가능 |
| RTX 4090 | 24GB | ~3,000-4,000 | 최고 성능 소비자 GPU |
| RTX 4070 Ti | 12GB | ~1,000-1,500 | 7B QLoRA 가능 |
| RTX 3060 12GB | 12GB | ~500-800 | 기본적 QLoRA 가능 |

### 7.3 클라우드 vs 로컬 자동 전환 로직

```python
def should_use_cloud(
    estimated_hours: float,
    local_gpu: str,
    cloud_cost_per_hour: float = 2.85,  # H100 2025 후반 가격
    local_power_cost_per_hour: float = 0.15,  # 전기요금 기반
    local_gpu_depreciation_per_hour: float = 0.10
):
    local_cost = estimated_hours * (local_power_cost_per_hour + local_gpu_depreciation_per_hour)
    cloud_cost = estimated_hours * cloud_cost_per_hour

    # 로컬이 더 저렴하면 로컬, 아니면 클라우드
    # 단, 스팟 인스턴스는 50-70% 할인 가능
    spot_cloud_cost = cloud_cost * 0.4  # 스팟 인스턴스 예상

    decision = {
        "local_cost": local_cost,
        "cloud_cost": cloud_cost,
        "spot_cloud_cost": spot_cloud_cost,
        "recommendation": "local" if local_cost < spot_cloud_cost else "cloud_spot"
    }

    # 로컬 GPU로 불가능한 경우 (VRAM 부족 등)
    if not can_run_locally(local_gpu):
        decision["recommendation"] = "cloud"
        decision["reason"] = "Insufficient local VRAM"

    return decision
```

### 7.4 전기요금 추적

```python
# 전기요금 추적 자동화
class PowerCostTracker:
    def __init__(self, electricity_rate_per_kwh=0.12):  # USD/kWh
        self.rate = electricity_rate_per_kwh
        self.sessions = []

    def start_session(self):
        self.current_session = {
            "start": datetime.now(),
            "power_readings": []  # (timestamp, watts)
        }

    def record_power(self):
        """nvidia-smi에서 전력 사용량 읽기"""
        import subprocess
        result = subprocess.getoutput(
            "nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits"
        )
        watts = float(result.strip())
        self.current_session["power_readings"].append(
            (datetime.now(), watts)
        )

    def end_session(self):
        session = self.current_session
        session["end"] = datetime.now()

        # 평균 전력 계산
        avg_watts = np.mean([w for _, w in session["power_readings"]])
        duration_hours = (session["end"] - session["start"]).total_seconds() / 3600
        kwh = avg_watts * duration_hours / 1000
        cost = kwh * self.rate

        session["summary"] = {
            "duration_hours": duration_hours,
            "avg_watts": avg_watts,
            "total_kwh": kwh,
            "cost_usd": cost
        }

        self.sessions.append(session)
        return session["summary"]
```

**GPU별 전력 소비 참고:**

| GPU | TDP | 실제 훈련 시 | 월간 24시간 (kWh) | 월 전기요금 (한국 기준) |
|-----|-----|-------------|-----------------|---------------------|
| RTX 4090 | 450W | 350-400W | ~280 kWh | ~40,000원 |
| RTX 3090 | 350W | 280-320W | ~225 kWh | ~32,000원 |
| RTX 4070 Ti | 285W | 200-240W | ~170 kWh | ~24,000원|

---

## 8. 엔드투엔드 파이프라인 통합

### 8.1 전체 파이프라인 자동화 흐름

```
┌──────────────────────────────────────────────────────────────────┐
│                    LLMOps 파이프라인 자동화                        │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  [1. 데이터 준비]                                                │
│   수집 → 전처리 → 검증 → 포맷팅 → 토큰 분석                       │
│       ↓                                                          │
│  [2. 설정 생성]                                                  │
│   YAML 설정 → 하이퍼파라미터 → 환경 검증                           │
│       ↓                                                          │
│  [3. 훈련]                                                       │
│   Axolotl/Unsloth → 체크포인팅 → 자동 복구 → W&B 로깅              │
│       ↓                                                          │
│  [4. 평가]                                                       │
│   벤치마크 → A/B 테스트 → 리포트 생성                               │
│       ↓                                                          │
│  [5. 배포]                                                       │
│   LoRA 병합 → GGUF 변환 → Ollama 등록 → 서빙                      │
│       ↓                                                          │
│  [6. 모니터링]                                                   │
│   GPU 사용률 → 비용 추적 → 버전 관리                                │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### 8.2 Makefile 기반 원커맨드 실행

```bash
# 전체 파이프라인 실행
make all MODEL=llama3-8b-lora

# 또는 단계별 실행
make data
make train MODEL=llama3-8b-lora
make eval
make deploy
```

### 8.3 핵심 도구 스택 요약

| 역할 | 도구 | 비고 |
|------|------|------|
| 훈련 프레임워크 | Axolotl, Unsloth | YAML 설정, QLoRA 최적화 |
| 하이퍼파라미터 탐색 | Optuna (+ Ray Tune) | Bayesian, ASHA |
| 실험 추적 | W&B, TensorBoard | 메트릭, 하이퍼파라미터 기록 |
| 평가 | lm-evaluation-harness | MMLU, HellaSwag 등 |
| 양자화/변환 | llama.cpp | GGUF 변환 + K-Quant |
| 로컬 서빙 | Ollama | REST API, 간편한 모델 관리 |
| 컨테이너 | Docker + NVIDIA Container | 환경 격리, 재현성 |
| 버전 관리 | Git + DVC (선택) | 코드 + 데이터 + 모델 |

---

## 참고 자료

- ZedTreeo, "LLMOps Explained: The Complete 2026 Guide" (https://zedtreeo.com/llmops-explained-guide-2026/)
- ZenML Blog, "MLOps vs LLMOps" (https://www.zenml.io/blog/mlops-vs-llmops)
- Daily Dose of Data Science, "DevOps vs MLOps vs LLMOps" (https://blog.dailydoseofds.com/p/devops-vs-mlops-vs-llmops)
- Medium, "The Complete Guide to Fine-Tuning LLMs in 2025" (https://medium.com/@nraman.n6/the-complete-guide-to-fine-tuning-llms-and-slms-in-2025-75087978fc6e)
- Label Your Data, "LLM Fine Tuning 2025 Guide" (https://labelyourdata.com/articles/llm-fine-tuning)
- Ray Tune Documentation (https://docs.ray.io/en/latest/tune/index.html)
- Optuna (https://optuna.org/)
- Axolotl GitHub (https://github.com/axolotl-ai-cloud/axolotl)
- ArXiv, "Fast and Low-Cost Recovery from Failures for Large-Scale Training" (https://arxiv.org/html/2509.03047v1)
- SimpliSmart, "Fine-Tuning LLMs in 2025" (https://simplismart.ai/blog/fine-tuning-llms-in-2025)
- Xenoss, "Fine-tuning LLMs at scale: Cost optimization strategies" (https://xenoss.io/blog/fine-tuning-llm-cost-optimization)
- Machine Learning Mastery, "Quantizing LLMs: Converting FP16 to GGUF" (https://machinelearningmastery.com/quantizing-llms-step-by-step-converting-fp16-models-to-gguf/)
- DecodesFuture, "Llama.cpp GGUF Quantization Guide 2026" (https://www.decodesfuture.com/articles/llama-cpp-gguf-quantization-guide-2026)
