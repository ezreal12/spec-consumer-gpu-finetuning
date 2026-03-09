# lm-evaluation-harness 의료 벤치마크 실전 실행 가이드

> 작성일: 2026-03-05
> 대상: 파인튜닝 전/후 모델을 실제로 평가하려는 초급~중급 개발자
> 기준 버전: lm-evaluation-harness v0.4.9.2+ (2025.12 CLI 리팩토링 반영)

---

## 목차

1. [설치 및 기본 사용법](#1-설치-및-기본-사용법)
2. [의료 벤치마크 실행](#2-의료-벤치마크-실행)
3. [PEFT/LoRA 어댑터 모델 평가](#3-peftlora-어댑터-모델-평가)
4. [한국어 벤치마크 실행](#4-한국어-벤치마크-실행)
5. [커스텀 도메인 벤치마크 만들기](#5-커스텀-도메인-벤치마크-만들기)
6. [평가 결과 비교 자동화](#6-평가-결과-비교-자동화)

---

## 1. 설치 및 기본 사용법

### 1.1 설치

v0.4.9.2(2025.12)부터 기본 패키지에 `transformers`/`torch`가 포함되지 않는다. 사용할 백엔드를 별도로 설치해야 한다.

```bash
# 방법 1: pip 설치 (HuggingFace 백엔드 포함)
pip install "lm_eval[hf]"

# 방법 2: 여러 백엔드를 한 번에 설치
pip install "lm_eval[hf,vllm,api]"

# 방법 3: 소스에서 설치 (최신 태스크 포함)
git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness
pip install -e ".[hf]"
```

**요구사항:**
- Python 3.10 이상
- CUDA 지원 GPU (로컬 모델 평가 시)
- 충분한 디스크 공간 (모델 + 데이터셋 다운로드)

### 1.2 CLI 구조 (2025.12 리팩토링)

v0.4.9.2부터 CLI가 서브커맨드 방식으로 변경되었다. 기존 방식도 하위 호환된다.

```bash
# 새로운 방식 (권장)
lm-eval run --model hf --tasks hellaswag       # 평가 실행
lm-eval ls tasks                                # 사용 가능한 태스크 목록
lm-eval validate --tasks hellaswag,arc_easy     # 태스크 설정 검증

# 기존 방식 (하위 호환)
lm-eval --model hf --tasks hellaswag

# YAML 설정 파일로 실행
lm-eval run --config my_eval_config.yaml
```

### 1.3 기본 실행 명령어 상세 설명

```bash
lm-eval run \
  --model hf \                                    # 모델 백엔드: hf(HuggingFace), vllm, openai 등
  --model_args pretrained=meta-llama/Llama-3.2-1B,dtype=float16,device_map=auto \
                                                   # 모델 로드 인자 (쉼표로 구분)
                                                   #   pretrained: HF 모델 ID 또는 로컬 경로
                                                   #   dtype: float16, bfloat16, float32
                                                   #   device_map: auto(자동 분배), cuda:0 등
  --tasks hellaswag,mmlu \                         # 실행할 태스크 (쉼표로 구분)
  --num_fewshot 5 \                                # few-shot 예제 수 (0=zero-shot)
  --batch_size auto \                              # 배치 크기 (auto: GPU 메모리에 맞게 자동 조절)
                                                   # auto:4 → 4번 재계산하며 최적 배치 크기 탐색
  --device cuda:0 \                                # 실행 디바이스
  --output_path ./results \                        # 결과 저장 경로
  --log_samples \                                  # 개별 샘플 로그 저장 (선택)
  --limit 100                                      # 평가 샘플 수 제한 (테스트용, 생략 시 전체)
```

### 1.4 결과 JSON 파일 구조

결과는 `--output_path`에 지정된 디렉토리에 저장된다.

```
results/
├── {모델명}/
│   ├── results_{timestamp}.json          # 메인 결과 파일
│   └── samples_{태스크명}_{timestamp}.jsonl  # 개별 샘플 로그 (--log_samples 시)
```

**results JSON 구조:**

```json
{
  "results": {
    "hellaswag": {
      "acc,none": 0.5432,           // 정확도 (원본)
      "acc_stderr,none": 0.0050,    // 표준 오차
      "acc_norm,none": 0.7123,      // 정규화 정확도 (길이 보정)
      "acc_norm_stderr,none": 0.0045,
      "alias": "hellaswag"
    },
    "medqa_4options": {
      "acc,none": 0.3845,
      "acc_stderr,none": 0.0134,
      "alias": "medqa_4options"
    }
  },
  "configs": { ... },              // 태스크별 설정 정보
  "versions": { ... },             // 태스크 버전
  "n-shot": { ... },               // few-shot 설정
  "higher_is_better": { ... },     // 높을수록 좋은지 여부
  "n-samples": { ... },            // 태스크별 샘플 수
  "config": {                      // 실행 시 사용된 전체 설정
    "model": "hf",
    "model_args": "pretrained=...",
    "batch_size": "auto",
    ...
  }
}
```

### 1.5 결과 해석 방법

| 메트릭 | 의미 | 사용 태스크 |
|--------|------|------------|
| `acc` | 정확도 (맞은 개수 / 전체) | 대부분의 객관식 태스크 |
| `acc_norm` | 길이 정규화 정확도 (선택지 길이 차이 보정) | HellaSwag, ARC 등 |
| `acc_stderr` | 표준 오차 (결과의 신뢰구간 추정) | 모든 태스크 |
| `exact_match` | 정답과 완전 일치 | 생성형 태스크 (GSM8K 등) |
| `f1` | F1 스코어 | QA 태스크 |

**해석 팁:**
- `acc_stderr`이 크면 (>0.02) 샘플 수가 적어 결과가 불안정할 수 있다
- 두 모델 비교 시, 차이가 `2 * stderr` 이상이면 통계적으로 의미 있을 가능성이 높다
- `acc_norm`이 제공되는 태스크에서는 `acc` 대신 `acc_norm`을 사용하는 것이 공정하다

---

## 2. 의료 벤치마크 실행

### 2.1 사용 가능한 태스크 확인

```bash
# 의료 관련 태스크 검색
lm-eval ls tasks | grep -i "med"

# 출력 예시:
#   medqa_4options
#   medmcqa
#   pubmedqa
#   kormedmcqa    (한국어 의료)
```

### 2.2 MedQA (4 Options) 실행

MedQA는 미국 의사 면허 시험(USMLE) 스타일의 4지선다 의료 문제이다. 총 약 1,273개 문제.

```bash
# Zero-shot 실행
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks medqa_4options \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/medqa-0shot \
  --log_samples

# 5-shot 실행 (문맥에 5개 예제 제공)
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks medqa_4options \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path ./results/medqa-5shot \
  --log_samples
```

**참고 점수 (GPT-4 기준):** 약 86% 정확도. 소형 오픈소스 모델은 30~50% 범위가 일반적이다.

### 2.3 PubMedQA 실행

PubMedQA는 생의학 논문 초록을 읽고 yes/no/maybe로 답하는 태스크이다.

```bash
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks pubmedqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/pubmedqa \
  --log_samples
```

### 2.4 MedMCQA 실행

MedMCQA는 인도 의학 입시(AIIMS/NEET) 기반 187K+ 4지선다 문제이다. 전체 데이터셋이 매우 크므로 `--limit`을 사용해 테스트할 수 있다.

```bash
# 전체 실행 (시간이 오래 걸림)
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks medmcqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/medmcqa

# 빠른 테스트 (500개 샘플만)
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks medmcqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/medmcqa-test \
  --limit 500
```

### 2.5 의료 벤치마크 한 번에 실행

```bash
# 세 가지 의료 벤치마크를 한 번에 실행
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks medqa_4options,pubmedqa,medmcqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/medical-all \
  --log_samples
```

### 2.6 Few-shot 설정 가이드

| 설정 | 장점 | 단점 | 권장 상황 |
|------|------|------|----------|
| 0-shot | 순수 모델 능력 측정 | 태스크 형식 이해 못할 수 있음 | 파인튜닝 효과 측정 |
| 3-shot | 형식 학습 + 적은 메모리 | 중간 | 일반적 비교 |
| 5-shot | 안정적 결과 | 더 많은 GPU 메모리 필요 | 공정한 벤치마크 비교 |

### 2.7 8GB GPU에서 배치 크기 최적화

```bash
# 방법 1: auto 사용 (가장 권장)
--batch_size auto

# 방법 2: auto에 재계산 횟수 지정 (메모리 효율 극대화)
--batch_size auto:4    # 4번 재계산하며 최적 배치 크기 탐색

# 방법 3: 수동 지정 (OOM 발생 시 줄여가며 테스트)
--batch_size 4         # 8GB GPU + 7B 모델에서 시작 추천
--batch_size 1         # 최후의 수단

# 4bit 양자화와 조합하면 8GB GPU에서도 7B 모델 평가 가능
--model_args pretrained=...,load_in_4bit=True
--batch_size auto
```

**8GB GPU 실전 팁:**
- 1B 모델: `batch_size auto` 그대로 사용 가능 (보통 8~16)
- 3B 모델: `batch_size auto` 또는 `batch_size 4`
- 7B 모델: `load_in_4bit=True` + `batch_size auto` 필수
- 13B+ 모델: 8GB GPU에서는 어려움. `load_in_4bit=True`로도 부족할 수 있음

---

## 3. PEFT/LoRA 어댑터 모델 평가

### 3.1 LoRA 어댑터 적용 모델 평가

파인튜닝한 LoRA 어댑터를 평가하려면 `--model_args`에 `peft=` 파라미터를 추가한다.

```bash
# 기본 구조: 베이스 모델 + LoRA 어댑터 경로
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B,peft=/path/to/my-lora-adapter \
  --tasks medqa_4options \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/lora-medqa

# HuggingFace Hub의 어댑터 사용
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B,peft=username/my-medical-lora \
  --tasks medqa_4options \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/lora-medqa
```

### 3.2 4bit 양자화 + LoRA 평가

QLoRA로 학습한 어댑터를 평가할 때는 베이스 모델을 4bit로 로드한다.

```bash
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B,\
peft=/path/to/my-qlora-adapter,\
load_in_4bit=True \
  --tasks medqa_4options,pubmedqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/qlora-medical
```

**4bit 양자화 평가 시 주의사항:**

1. **학습 시와 동일한 양자화 설정 사용**: QLoRA로 학습했다면 평가도 4bit로 해야 정확한 결과를 얻는다
2. **dtype 불일치 주의**: `load_in_4bit=True` 사용 시 `dtype` 인자를 별도로 지정하지 않는다
3. **ExLlama 백엔드 충돌**: GPTQ 모델에서 LoRA 사용 시 ExLlama 비활성화가 필요할 수 있다
4. **재현성**: 4bit 양자화는 하드웨어에 따라 미세한 차이가 발생할 수 있다

### 3.3 베이스 모델 vs 어댑터 모델 비교 평가 자동화

다음 스크립트로 베이스 모델과 LoRA 어댑터 모델을 연속 평가한 뒤 결과를 비교할 수 있다.

```bash
#!/bin/bash
# compare_base_vs_lora.sh
# 사용법: bash compare_base_vs_lora.sh

BASE_MODEL="meta-llama/Llama-3.2-1B"
LORA_PATH="/path/to/my-medical-lora"
TASKS="medqa_4options,pubmedqa,medmcqa"
NUM_FEWSHOT=0
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "===== 1단계: 베이스 모델 평가 ====="
lm-eval run \
  --model hf \
  --model_args pretrained=${BASE_MODEL},dtype=float16,device_map=auto \
  --tasks ${TASKS} \
  --num_fewshot ${NUM_FEWSHOT} \
  --batch_size auto \
  --output_path ./results/base-${TIMESTAMP} \
  --log_samples

echo "===== 2단계: LoRA 어댑터 모델 평가 ====="
lm-eval run \
  --model hf \
  --model_args pretrained=${BASE_MODEL},dtype=float16,device_map=auto,peft=${LORA_PATH} \
  --tasks ${TASKS} \
  --num_fewshot ${NUM_FEWSHOT} \
  --batch_size auto \
  --output_path ./results/lora-${TIMESTAMP} \
  --log_samples

echo "===== 3단계: 결과 비교 ====="
echo "베이스 모델 결과:"
cat ./results/base-${TIMESTAMP}/*/results_*.json | python3 -m json.tool | grep -E '"acc|"alias'
echo ""
echo "LoRA 모델 결과:"
cat ./results/lora-${TIMESTAMP}/*/results_*.json | python3 -m json.tool | grep -E '"acc|"alias'

echo "===== 완료 ====="
echo "상세 결과: ./results/base-${TIMESTAMP} vs ./results/lora-${TIMESTAMP}"
```

---

## 4. 한국어 벤치마크 실행

### 4.1 KMMLU 실행

KMMLU(Korean MMLU)는 한국어 MMLU 벤치마크로, v0.4.9.2에 공식 포함되어 있다. 57개 과목의 한국어 객관식 문제이다.

```bash
# KMMLU 전체 실행
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks kmmlu \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path ./results/kmmlu

# KMMLU 특정 과목만 실행
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks kmmlu_korean_history,kmmlu_computer_science \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path ./results/kmmlu-subset
```

**참고 점수:**
- GPT-5.1(medium): 약 83.65%
- Qwen3-32B(thinking): 약 69%
- Llama 3.3 70B Instruct: 약 56%

### 4.2 기타 한국어 벤치마크

v0.4.9.2 기준으로 공식 지원되는 한국어 관련 태스크:

| 태스크 | 설명 | 실행 명령 |
|--------|------|----------|
| `kmmlu` | 한국어 MMLU (57과목) | `--tasks kmmlu` |
| `kmmlu_direct` | KMMLU 객관식(다른 포맷) | `--tasks kmmlu_direct` |
| `click` | CLIcK 한국어 벤치마크 | `--tasks click` |
| `kormedmcqa` | 한국어 의료 MCQ | `--tasks kormedmcqa` |
| `kbl_2025` | KBL 2025 한국어 벤치마크 | `--tasks kbl_2025` |
| `hrm8k` | HRM8K 한국어/영어 수학 | `--tasks hrm8k` |

```bash
# 한국어 벤치마크 일괄 실행
lm-eval run \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-3B-Instruct,dtype=float16,device_map=auto \
  --tasks kmmlu,kormedmcqa \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path ./results/korean-benchmarks
```

### 4.3 Ko-ARC, Ko-HellaSwag 실행 가능 여부

- **Ko-ARC, Ko-HellaSwag**: Open Ko-LLM Leaderboard v1에서 사용되었으나, lm-evaluation-harness의 공식 태스크 목록에는 별도 등록되어 있지 않을 수 있다. 이 경우 `--include_path`로 커스텀 YAML을 로드하거나, 별도 리포지토리([evaluate-llm-on-korean-dataset](https://github.com/daekeun-ml/evaluate-llm-on-korean-dataset))를 참고한다.
- **Open Ko-LLM Leaderboard v2**에서는 Ko-GPQA 등 9개 벤치마크를 사용하며, 일부는 별도 설정이 필요하다.

```bash
# 태스크 존재 여부 확인
lm-eval ls tasks | grep -i "ko-"
lm-eval ls tasks | grep -i "korean"
```

### 4.4 한국어 벤치마크 결과 해석

한국어 벤치마크 결과를 해석할 때 주의할 점:

1. **토크나이저 효율**: 한국어를 잘 지원하지 않는 토크나이저는 같은 문장도 더 많은 토큰으로 분할하여 성능 저하 발생
2. **few-shot 효과**: 한국어 few-shot 예제가 잘 설계되어 있는지 확인 (영어 번역체가 아닌 자연스러운 한국어)
3. **KMMLU vs MMLU**: 단순 번역이 아닌 한국 고유 과목(한국사, 한국법률 등)이 포함되어 직접 비교 불가
4. **baseline 비교**: 랜덤 추측 기준(4지선다: 25%, yes/no/maybe: 33%)과 비교하여 모델이 실제 학습한 것인지 확인

---

## 5. 커스텀 도메인 벤치마크 만들기

### 5.1 데이터셋 준비

자체 의료 Q&A를 JSONL 형식으로 준비한다.

```jsonl
{"question": "폐렴의 가장 흔한 원인균은?", "options": ["Streptococcus pneumoniae", "Staphylococcus aureus", "Klebsiella pneumoniae", "Mycoplasma pneumoniae"], "answer": 0}
{"question": "제2형 당뇨병의 1차 치료제는?", "options": ["인슐린", "메트포르민", "글리메피리드", "시타글립틴"], "answer": 1}
{"question": "급성 심근경색의 가장 특징적인 심전도 소견은?", "options": ["T파 역전", "ST분절 상승", "PR간격 연장", "QT간격 연장"], "answer": 1}
```

### 5.2 커스텀 태스크 YAML 작성

```yaml
# my_medical_qa.yaml
task: my_medical_qa
dataset_path: json
dataset_name: null
dataset_kwargs:
  data_files: /path/to/my_medical_qa.jsonl    # JSONL 파일 절대 경로
output_type: multiple_choice
training_split: null
validation_split: train       # JSONL이 단일 파일이면 'train'으로 매핑됨
test_split: null

# 프롬프트 템플릿 (Jinja2 문법)
doc_to_text: "다음 의료 질문에 답하시오.\n\n질문: {{question}}\nA. {{options[0]}}\nB. {{options[1]}}\nC. {{options[2]}}\nD. {{options[3]}}\n정답:"
doc_to_target: "{{answer}}"

# 객관식 설정
doc_to_choice:
  - "{{options[0]}}"
  - "{{options[1]}}"
  - "{{options[2]}}"
  - "{{options[3]}}"

# 메트릭 설정
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true

# 메타데이터
metadata:
  version: 1.0
```

### 5.3 커스텀 태스크 등록 및 실행

```bash
# 방법 1: --include_path로 YAML 디렉토리 지정
mkdir -p ./custom_tasks
cp my_medical_qa.yaml ./custom_tasks/

lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks my_medical_qa \
  --include_path ./custom_tasks \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path ./results/custom-medical

# 방법 2: lm_eval/tasks/ 디렉토리에 직접 복사 (소스 설치 시)
cp my_medical_qa.yaml /path/to/lm-evaluation-harness/lm_eval/tasks/my_medical_qa/
```

### 5.4 전처리가 필요한 경우 (Python 함수 연동)

복잡한 데이터 변환이 필요하면 `utils.py`를 작성하고 YAML에서 참조한다.

```python
# custom_tasks/utils.py
def process_docs(dataset):
    """데이터셋 전처리 함수"""
    def _process_doc(doc):
        # answer가 텍스트인 경우 인덱스로 변환
        if isinstance(doc["answer"], str):
            answer_map = {opt: i for i, opt in enumerate(doc["options"])}
            doc["answer"] = answer_map.get(doc["answer"], 0)
        return doc
    return dataset.map(_process_doc)
```

```yaml
# YAML에 추가
process_docs: !function utils.process_docs
```

### 5.5 커스텀 메트릭 추가

기본 제공 메트릭 외에 커스텀 메트릭을 추가할 수 있다.

```yaml
# YAML의 metric_list에 추가 가능한 기본 메트릭들
metric_list:
  - metric: acc                # 정확도
    aggregation: mean
    higher_is_better: true
  - metric: acc_norm           # 정규화 정확도 (multiple_choice에서)
    aggregation: mean
    higher_is_better: true
  - metric: f1                 # F1 스코어
    aggregation: mean
    higher_is_better: true
  - metric: exact_match        # 완전 일치 (generate_until에서)
    aggregation: mean
    higher_is_better: true
```

커스텀 집계 함수를 작성하려면:

```python
# custom_tasks/utils.py
def weighted_accuracy(items):
    """난이도 가중 정확도"""
    correct = sum(1 for item in items if item["correct"])
    total = len(items)
    return correct / total if total > 0 else 0
```

```yaml
# YAML에서 참조
metric_list:
  - metric: acc
    aggregation: !function utils.weighted_accuracy
    higher_is_better: true
```

### 5.6 태스크 그룹 만들기

여러 커스텀 태스크를 하나의 그룹으로 묶을 수 있다.

```yaml
# custom_tasks/_medical_group.yaml
group: my_medical_benchmark
task:
  - my_medical_qa
  - medqa_4options
  - pubmedqa
```

```bash
# 그룹으로 한 번에 실행
lm-eval run \
  --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-1B-Instruct,dtype=float16,device_map=auto \
  --tasks my_medical_benchmark \
  --include_path ./custom_tasks \
  --batch_size auto \
  --output_path ./results/medical-group
```

---

## 6. 평가 결과 비교 자동화

### 6.1 두 모델의 결과 JSON 비교 Python 코드

```python
"""
compare_results.py
두 모델의 lm-evaluation-harness 결과를 비교하는 스크립트

사용법:
  python compare_results.py \
    --base results/base/model_name/results_*.json \
    --finetuned results/lora/model_name/results_*.json
"""

import json
import argparse
import glob
from pathlib import Path


def load_results(path_pattern: str) -> dict:
    """결과 JSON 파일을 로드한다."""
    files = glob.glob(path_pattern)
    if not files:
        raise FileNotFoundError(f"결과 파일을 찾을 수 없음: {path_pattern}")

    # 가장 최근 파일 사용
    latest_file = sorted(files)[-1]
    with open(latest_file, "r") as f:
        data = json.load(f)
    return data


def compare_results(base_data: dict, ft_data: dict) -> list[dict]:
    """두 결과를 비교하여 테이블 데이터를 반환한다."""
    base_results = base_data.get("results", {})
    ft_results = ft_data.get("results", {})

    all_tasks = sorted(set(base_results.keys()) | set(ft_results.keys()))

    comparison = []
    for task in all_tasks:
        base_task = base_results.get(task, {})
        ft_task = ft_results.get(task, {})

        # acc_norm이 있으면 우선 사용, 없으면 acc 사용
        if f"acc_norm,none" in base_task or f"acc_norm,none" in ft_task:
            metric_key = "acc_norm,none"
            metric_name = "acc_norm"
        else:
            metric_key = "acc,none"
            metric_name = "acc"

        base_score = base_task.get(metric_key, None)
        ft_score = ft_task.get(metric_key, None)
        base_stderr = base_task.get(metric_key.replace(",none", "_stderr,none"), None)
        ft_stderr = ft_task.get(metric_key.replace(",none", "_stderr,none"), None)

        diff = None
        if base_score is not None and ft_score is not None:
            diff = ft_score - base_score

        comparison.append({
            "task": task,
            "metric": metric_name,
            "base": base_score,
            "base_stderr": base_stderr,
            "finetuned": ft_score,
            "ft_stderr": ft_stderr,
            "diff": diff,
            "diff_pct": (diff / base_score * 100) if diff and base_score else None
        })

    return comparison


def print_comparison_table(comparison: list[dict]):
    """비교 결과를 테이블로 출력한다."""
    print(f"\n{'='*85}")
    print(f"{'태스크':<20} {'메트릭':<10} {'베이스':>10} {'파인튜닝':>10} {'차이':>10} {'변화율':>10}")
    print(f"{'-'*85}")

    for row in comparison:
        base_str = f"{row['base']:.4f}" if row['base'] is not None else "N/A"
        ft_str = f"{row['finetuned']:.4f}" if row['finetuned'] is not None else "N/A"
        diff_str = f"{row['diff']:+.4f}" if row['diff'] is not None else "N/A"
        pct_str = f"{row['diff_pct']:+.1f}%" if row['diff_pct'] is not None else "N/A"

        # 개선된 태스크에 표시
        marker = ""
        if row['diff'] is not None:
            if row['diff'] > 0.01:
                marker = " [UP]"
            elif row['diff'] < -0.01:
                marker = " [DOWN]"

        print(f"{row['task']:<20} {row['metric']:<10} {base_str:>10} {ft_str:>10} {diff_str:>10} {pct_str:>10}{marker}")

    print(f"{'='*85}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="lm-eval 결과 비교")
    parser.add_argument("--base", required=True, help="베이스 모델 결과 JSON 경로 (glob 패턴)")
    parser.add_argument("--finetuned", required=True, help="파인튜닝 모델 결과 JSON 경로 (glob 패턴)")
    args = parser.parse_args()

    base_data = load_results(args.base)
    ft_data = load_results(args.finetuned)

    comparison = compare_results(base_data, ft_data)
    print_comparison_table(comparison)

    # JSON으로도 저장
    output_file = "comparison_results.json"
    with open(output_file, "w") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"\n비교 결과가 {output_file}에 저장되었습니다.")
```

### 6.2 시각화 코드 (matplotlib 비교 차트)

```python
"""
visualize_comparison.py
두 모델의 벤치마크 결과를 막대 차트로 시각화하는 스크립트

사용법:
  python visualize_comparison.py \
    --base results/base/model_name/results_*.json \
    --finetuned results/lora/model_name/results_*.json \
    --output comparison_chart.png
"""

import json
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = ['DejaVu Sans']  # 한국어 필요 시 'NanumGothic' 등 설정


def load_results(path_pattern: str) -> dict:
    """결과 JSON 파일을 로드한다."""
    files = glob.glob(path_pattern)
    if not files:
        raise FileNotFoundError(f"파일 없음: {path_pattern}")
    latest_file = sorted(files)[-1]
    with open(latest_file, "r") as f:
        return json.load(f)


def extract_scores(data: dict) -> dict:
    """결과에서 태스크별 점수를 추출한다."""
    scores = {}
    for task, metrics in data.get("results", {}).items():
        # acc_norm 우선, 없으면 acc
        score = metrics.get("acc_norm,none", metrics.get("acc,none", None))
        stderr = metrics.get("acc_norm_stderr,none", metrics.get("acc_stderr,none", None))
        if score is not None:
            scores[task] = {"score": score, "stderr": stderr or 0}
    return scores


def plot_comparison(base_scores: dict, ft_scores: dict,
                    base_label: str = "Base Model",
                    ft_label: str = "Fine-tuned Model",
                    output_path: str = "comparison_chart.png"):
    """두 모델의 점수를 막대 차트로 비교한다."""

    # 공통 태스크만 추출
    common_tasks = sorted(set(base_scores.keys()) & set(ft_scores.keys()))
    if not common_tasks:
        print("공통 태스크가 없습니다.")
        return

    x = np.arange(len(common_tasks))
    width = 0.35

    base_vals = [base_scores[t]["score"] * 100 for t in common_tasks]
    ft_vals = [ft_scores[t]["score"] * 100 for t in common_tasks]
    base_errs = [base_scores[t]["stderr"] * 100 for t in common_tasks]
    ft_errs = [ft_scores[t]["stderr"] * 100 for t in common_tasks]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(10, len(common_tasks) * 2), 10),
                                     gridspec_kw={'height_ratios': [3, 1]})

    # 상단: 비교 막대 차트
    bars1 = ax1.bar(x - width/2, base_vals, width, label=base_label,
                     color='#4A90D9', yerr=base_errs, capsize=3, alpha=0.85)
    bars2 = ax1.bar(x + width/2, ft_vals, width, label=ft_label,
                     color='#E8614D', yerr=ft_errs, capsize=3, alpha=0.85)

    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Model Benchmark Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(common_tasks, rotation=45, ha='right', fontsize=10)
    ax1.legend(fontsize=11)
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3)

    # 점수 라벨 표시
    for bar, val in zip(bars1, base_vals):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    for bar, val in zip(bars2, ft_vals):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    # 하단: 차이 차트
    diffs = [ft - base for ft, base in zip(ft_vals, base_vals)]
    colors = ['#27AE60' if d >= 0 else '#C0392B' for d in diffs]
    ax2.bar(x, diffs, width=0.5, color=colors, alpha=0.85)
    ax2.set_ylabel('Difference (pp)', fontsize=12)
    ax2.set_title('Improvement (Fine-tuned - Base)', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(common_tasks, rotation=45, ha='right', fontsize=10)
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.grid(axis='y', alpha=0.3)

    # 차이 라벨
    for i, (xi, d) in enumerate(zip(x, diffs)):
        ax2.text(xi, d + (0.5 if d >= 0 else -1.5),
                f'{d:+.1f}', ha='center', va='bottom' if d >= 0 else 'top', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"차트가 {output_path}에 저장되었습니다.")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="lm-eval 결과 시각화")
    parser.add_argument("--base", required=True, help="베이스 모델 결과 JSON (glob)")
    parser.add_argument("--finetuned", required=True, help="파인튜닝 모델 결과 JSON (glob)")
    parser.add_argument("--base-label", default="Base Model")
    parser.add_argument("--ft-label", default="Fine-tuned Model")
    parser.add_argument("--output", default="comparison_chart.png")
    args = parser.parse_args()

    base_data = load_results(args.base)
    ft_data = load_results(args.finetuned)

    base_scores = extract_scores(base_data)
    ft_scores = extract_scores(ft_data)

    plot_comparison(base_scores, ft_scores, args.base_label, args.ft_label, args.output)
```

### 6.3 통계적 유의성 검증

```python
"""
statistical_test.py
두 모델의 벤치마크 결과에 대한 간단한 통계적 유의성 검증

McNemar 검정: 두 모델의 개별 문제 정답/오답 패턴이 유의미하게 다른지 확인
부트스트랩 신뢰구간: 결과의 신뢰구간 추정

사용법:
  python statistical_test.py \
    --base-samples results/base/model/samples_medqa_4options_*.jsonl \
    --ft-samples results/lora/model/samples_medqa_4options_*.jsonl
"""

import json
import glob
import argparse
import numpy as np
from scipy import stats


def load_samples(path_pattern: str) -> list[dict]:
    """샘플 JSONL 파일을 로드한다. (--log_samples로 생성된 파일)"""
    files = glob.glob(path_pattern)
    if not files:
        raise FileNotFoundError(f"샘플 파일 없음: {path_pattern}")

    samples = []
    with open(sorted(files)[-1], "r") as f:
        for line in f:
            samples.append(json.loads(line.strip()))
    return samples


def extract_correctness(samples: list[dict]) -> np.ndarray:
    """샘플에서 정답 여부 배열을 추출한다."""
    # lm-eval의 샘플 형식에 따라 키가 다를 수 있음
    correctness = []
    for s in samples:
        # 일반적인 키: 'acc' 또는 'exact_match' 또는 'correct'
        if "acc" in s:
            correctness.append(int(s["acc"]))
        elif "exact_match" in s:
            correctness.append(int(s["exact_match"]))
        elif "target" in s and "filtered_resps" in s:
            # multiple_choice 형식
            correctness.append(int(s.get("acc", 0)))
        else:
            # 기타 형식 - 건너뜀
            continue
    return np.array(correctness)


def mcnemar_test(base_correct: np.ndarray, ft_correct: np.ndarray):
    """
    McNemar 검정: 두 모델의 정답/오답 패턴이 유의미하게 다른지 검증

    | 　         | 모델B 정답 | 모델B 오답 |
    |------------|-----------|-----------|
    | 모델A 정답 |     a     |     b     |
    | 모델A 오답 |     c     |     d     |

    귀무가설: b = c (두 모델의 성능 차이 없음)
    """
    n = min(len(base_correct), len(ft_correct))
    base_correct = base_correct[:n]
    ft_correct = ft_correct[:n]

    # 2x2 분할표
    a = np.sum((base_correct == 1) & (ft_correct == 1))  # 둘 다 정답
    b = np.sum((base_correct == 1) & (ft_correct == 0))  # 베이스만 정답
    c = np.sum((base_correct == 0) & (ft_correct == 1))  # 파인튜닝만 정답
    d = np.sum((base_correct == 0) & (ft_correct == 0))  # 둘 다 오답

    print(f"\n[McNemar 검정 결과]")
    print(f"  둘 다 정답: {a}")
    print(f"  베이스만 정답: {b}")
    print(f"  파인튜닝만 정답: {c}")
    print(f"  둘 다 오답: {d}")

    if b + c < 25:
        # 소표본: 이항검정 사용
        p_value = stats.binom_test(min(b, c), b + c, 0.5)
        method = "exact binomial"
    else:
        # 대표본: 카이제곱 근사
        chi2 = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0
        p_value = 1 - stats.chi2.cdf(chi2, df=1)
        method = "chi-squared approximation"

    print(f"  방법: {method}")
    print(f"  p-value: {p_value:.6f}")

    if p_value < 0.05:
        print(f"  결론: 두 모델의 성능 차이가 통계적으로 유의합니다 (p < 0.05)")
    else:
        print(f"  결론: 통계적으로 유의한 차이가 없습니다 (p >= 0.05)")

    return p_value


def bootstrap_confidence_interval(scores: np.ndarray, n_bootstrap: int = 10000,
                                    confidence: float = 0.95) -> tuple:
    """부트스트랩으로 평균 점수의 신뢰구간을 계산한다."""
    boot_means = np.array([
        np.mean(np.random.choice(scores, size=len(scores), replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = (1 - confidence) / 2
    lower = np.percentile(boot_means, alpha * 100)
    upper = np.percentile(boot_means, (1 - alpha) * 100)

    return np.mean(scores), lower, upper


def compare_with_bootstrap(base_correct: np.ndarray, ft_correct: np.ndarray,
                            n_bootstrap: int = 10000):
    """부트스트랩으로 두 모델의 차이에 대한 신뢰구간을 계산한다."""
    n = min(len(base_correct), len(ft_correct))
    base_correct = base_correct[:n]
    ft_correct = ft_correct[:n]

    base_mean, base_lo, base_hi = bootstrap_confidence_interval(base_correct, n_bootstrap)
    ft_mean, ft_lo, ft_hi = bootstrap_confidence_interval(ft_correct, n_bootstrap)

    # 차이의 부트스트랩
    diff_boots = np.array([
        np.mean(np.random.choice(ft_correct, size=n, replace=True)) -
        np.mean(np.random.choice(base_correct, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])

    diff_mean = np.mean(diff_boots)
    diff_lo = np.percentile(diff_boots, 2.5)
    diff_hi = np.percentile(diff_boots, 97.5)

    print(f"\n[부트스트랩 신뢰구간 (95%)]")
    print(f"  베이스 모델:    {base_mean:.4f} [{base_lo:.4f}, {base_hi:.4f}]")
    print(f"  파인튜닝 모델:  {ft_mean:.4f} [{ft_lo:.4f}, {ft_hi:.4f}]")
    print(f"  차이:           {diff_mean:+.4f} [{diff_lo:+.4f}, {diff_hi:+.4f}]")

    if diff_lo > 0:
        print(f"  결론: 파인튜닝 모델이 유의하게 더 좋습니다 (95% CI가 0 위)")
    elif diff_hi < 0:
        print(f"  결론: 파인튜닝으로 성능이 유의하게 하락했습니다 (95% CI가 0 아래)")
    else:
        print(f"  결론: 95% 신뢰구간이 0을 포함하여, 유의한 차이를 확인할 수 없습니다")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="통계적 유의성 검증")
    parser.add_argument("--base-samples", required=True, help="베이스 모델 샘플 JSONL (glob)")
    parser.add_argument("--ft-samples", required=True, help="파인튜닝 모델 샘플 JSONL (glob)")
    args = parser.parse_args()

    base_samples = load_samples(args.base_samples)
    ft_samples = load_samples(args.ft_samples)

    base_correct = extract_correctness(base_samples)
    ft_correct = extract_correctness(ft_samples)

    print(f"베이스 모델: {len(base_correct)}개 샘플, 정확도 {np.mean(base_correct):.4f}")
    print(f"파인튜닝 모델: {len(ft_correct)}개 샘플, 정확도 {np.mean(ft_correct):.4f}")

    mcnemar_test(base_correct, ft_correct)
    compare_with_bootstrap(base_correct, ft_correct)
```

---

## 부록: 빠른 참조 명령어 모음

### 설치

```bash
pip install "lm_eval[hf]"                    # HuggingFace 백엔드
pip install "lm_eval[hf,vllm]"               # HF + vLLM
```

### 태스크 검색

```bash
lm-eval ls tasks                              # 전체 태스크 목록
lm-eval ls tasks | grep -i "med"              # 의료 태스크 검색
lm-eval ls tasks | grep -i "korean\|kmmlu"    # 한국어 태스크 검색
```

### 의료 벤치마크

```bash
# MedQA 0-shot
lm-eval run --model hf --model_args pretrained=MODEL --tasks medqa_4options --num_fewshot 0 --batch_size auto --output_path ./results

# PubMedQA
lm-eval run --model hf --model_args pretrained=MODEL --tasks pubmedqa --batch_size auto --output_path ./results

# MedMCQA (샘플 제한)
lm-eval run --model hf --model_args pretrained=MODEL --tasks medmcqa --limit 500 --batch_size auto --output_path ./results

# 전체 의료 벤치마크
lm-eval run --model hf --model_args pretrained=MODEL --tasks medqa_4options,pubmedqa,medmcqa --batch_size auto --output_path ./results
```

### LoRA 어댑터 평가

```bash
# LoRA 어댑터
lm-eval run --model hf --model_args pretrained=BASE_MODEL,peft=LORA_PATH --tasks medqa_4options --batch_size auto --output_path ./results

# QLoRA (4bit)
lm-eval run --model hf --model_args pretrained=BASE_MODEL,peft=LORA_PATH,load_in_4bit=True --tasks medqa_4options --batch_size auto --output_path ./results
```

### 한국어 벤치마크

```bash
# KMMLU
lm-eval run --model hf --model_args pretrained=MODEL --tasks kmmlu --num_fewshot 5 --batch_size auto --output_path ./results

# KorMedMCQA
lm-eval run --model hf --model_args pretrained=MODEL --tasks kormedmcqa --batch_size auto --output_path ./results
```

### 커스텀 태스크

```bash
lm-eval run --model hf --model_args pretrained=MODEL --tasks my_task --include_path ./custom_tasks --batch_size auto --output_path ./results
```

---

## 참고 자료

- lm-evaluation-harness GitHub: https://github.com/EleutherAI/lm-evaluation-harness
- 태스크 설정 가이드: https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md
- EleutherAI 평가 방법론: https://slyracoon23.github.io/blog/posts/2025-03-21_eleutherai-evaluation-methods.html
- HuggingFace Medical LLM Leaderboard: https://huggingface.co/blog/leaderboard-medicalllm
- KMMLU 논문: https://arxiv.org/abs/2507.08924
- 한국어 LLM 평가 데이터셋: https://github.com/daekeun-ml/evaluate-llm-on-korean-dataset
- 커스텀 벤치마크 통합 블로그: https://huggingface.co/blog/Neo111x/integrating-benchmarks-into-lm-evaluation-harness
