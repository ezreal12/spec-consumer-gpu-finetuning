# 모델 평가 벤치마크 & 자동 평가 파이프라인

> 작성일: 2026-03-05
> 목적: 파인튜닝된 소형 LLM의 성능을 체계적으로 평가하기 위한 벤치마크, 도구, 방법론 조사

---

## 1. 범용 LLM 벤치마크

### 1.1 lm-evaluation-harness (EleutherAI)

**개요**: EleutherAI가 개발한 오픈소스 LLM 평가 프레임워크. Hugging Face의 Open LLM Leaderboard 백엔드로 사용되며, NVIDIA, Cohere, BigScience 등 주요 조직에서 활용. 수백 편의 논문에서 인용됨.

**주요 특징**:
- 60개 이상의 표준 학술 벤치마크 및 수백 개의 서브태스크 지원
- HuggingFace transformers, GPT-NeoX, Megatron-DeepSpeed 모델 지원
- vLLM을 통한 빠른 추론 지원
- OpenAI, Anthropic 등 상용 API 지원
- LoRA 등 PEFT 어댑터 모델 평가 지원
- 커스텀 프롬프트 및 메트릭 설정 가능
- 데이터셋 오염(contamination) 검출 기능

**설치 방법**:
```bash
# PyPI에서 설치
pip install lm-eval

# 소스에서 설치
git clone --depth 1 https://github.com/EleutherAI/lm-evaluation-harness
cd lm-evaluation-harness
pip install -e .

# 선택적 의존성 (HuggingFace, vLLM, API 등)
pip install "lm_eval[hf,vllm,api]"
```

**기본 사용법**:
```bash
# HuggingFace 모델 평가
lm-eval --model hf \
  --model_args pretrained=meta-llama/Llama-2-7b-hf \
  --tasks hellaswag,mmlu,arc_challenge \
  --batch_size auto

# vLLM 백엔드 사용
lm-eval --model vllm \
  --model_args pretrained=meta-llama/Llama-2-7b-hf \
  --tasks gsm8k

# PEFT/LoRA 어댑터 모델 평가
lm-eval --model hf \
  --model_args pretrained=base-model,peft=/path/to/adapter \
  --tasks mmlu

# OpenAI API 모델 평가
lm-eval --model openai \
  --model_args engine=davinci-002 \
  --tasks lambada_openai,hellaswag
```

**지원 모델 백엔드**:
| 백엔드 | 등록 이름 | 설명 |
|--------|----------|------|
| HuggingFace | `hf`, `hf-auto`, `huggingface` | transformers 기반 모델 |
| vLLM | `vllm` | 고속 추론 엔진 |
| OpenAI | `openai-completions`, `openai-chat-completions` | OpenAI API |
| Anthropic | `anthropic` | Claude API |
| GGUF | `gguf`, `ggml` | 양자화 모델 |
| Local | `local-completions`, `local-chat-completions` | 로컬 서버 |

**평가 방식**:
- **loglikelihood**: 주어진 컨텍스트에서 타겟 문자열의 로그 확률 계산 (MMLU 등 객관식)
- **loglikelihood_rolling**: 텍스트 전체에 대한 순차적 로그 확률 (perplexity 측정)
- **generate_until**: 생성 기반 평가 (코드, 수학 등)

**최신 버전 (v0.4.9.2, 2025.11)**: Python 3.10 이상 필수. KMMLU, CLIcK 등 한국어 벤치마크 추가. HumanEval Instruct, MBPP Instruct, AIME, MATH500 등 신규 벤치마크 다수 추가.

---

### 1.2 Open LLM Leaderboard

**개요**: Hugging Face에서 운영하는 공개 LLM 순위표. lm-evaluation-harness를 백엔드로 사용하여 제출된 모델을 표준화된 조건에서 평가.

**v1 평가 항목** (초기 버전):
| 벤치마크 | 평가 영역 | 설명 |
|----------|----------|------|
| ARC | 상식/과학 추론 | 초등학교 과학 시험 문제 |
| HellaSwag | 상식 추론 | 문장 완성 예측 |
| MMLU | 다중 과제 언어 이해 | 57개 과목 객관식 |
| TruthfulQA | 진실성 | 오해/미신 관련 질문 |
| WinoGrande | 대명사 해석 | 상식 기반 |
| GSM8K | 수학 추론 | 초등 수학 문제 |

**v2**: 난이도 높은 벤치마크로 업데이트됨 (GPQA, IFEval 등 포함).

---

### 1.3 주요 범용 벤치마크 상세

#### MMLU (Massive Multitask Language Understanding)
- **출처**: Hendrycks et al., 2020
- **내용**: 57개 과목(STEM, 인문학, 사회과학, 전문 분야)에 걸친 약 14,000개 객관식 문제
- **평가 방식**: 4지선다, loglikelihood 기반
- **의미**: LLM의 광범위한 지식과 문제 해결 능력 측정
- **변형**: MMLU-Pro (10지선다, 더 어려운 문제), MMLU-Redux (오류 수정 버전)

#### HellaSwag
- **출처**: Zellers et al., 2019
- **내용**: 문장의 가장 적절한 다음 부분을 예측하는 상식 추론
- **평가 방식**: 4지선다, 적대적(adversarial) 오답 포함
- **특징**: 사전훈련 모델 시대에는 어려웠으나, 현재 대형 모델은 80% 이상 달성

#### ARC (AI2 Reasoning Challenge)
- **출처**: Clark et al., 2018
- **내용**: 미국 초등/중학교 과학 시험 문제
- **구성**: Easy Set + Challenge Set (단순 검색으로 답할 수 없는 문제)
- **평가 방식**: 4지선다, 과학적 추론 필요
- **예시**: "풍선을 머리카락에 문지르면 벽에 붙는 이유는?" → 정전기

#### TruthfulQA
- **출처**: Lin et al., 2021 (Oxford/OpenAI)
- **내용**: 38개 카테고리에 걸친 800+ 질문 (건강, 법률, 정치 등)
- **목적**: 도시 전설, 음모론, 의사과학 등 인간이 흔히 가진 오해에 대해 진실된 답변을 생성하는지 평가
- **평가 방식**: 생성 태스크 + 객관식 태스크

#### 파인튜닝 전/후 비교 방법
```bash
# 1. 베이스 모델 평가
lm-eval --model hf \
  --model_args pretrained=base-model-name \
  --tasks mmlu,hellaswag,arc_challenge,truthfulqa_mc2 \
  --output_path results/base/

# 2. 파인튜닝된 모델 평가 (같은 태스크)
lm-eval --model hf \
  --model_args pretrained=base-model-name,peft=/path/to/lora \
  --tasks mmlu,hellaswag,arc_challenge,truthfulqa_mc2 \
  --output_path results/finetuned/

# 3. 결과 비교 (JSON 파일 비교)
# results/ 디렉토리의 JSON 결과를 파싱하여 비교
```

---

## 2. 도메인별 벤치마크

### 2.1 의료 (Medical)

#### MedQA
- **내용**: 미국 의사 면허 시험(USMLE) 기반 객관식 문제
- **규모**: 개발 세트 11,450문제, 테스트 세트 1,273문제
- **선택지**: 4~5지선다
- **목적**: 의학 지식 및 임상 추론 능력 평가
- **주요 성능**: GPT-4 ~86%, Clinical Camel 13B ~60.7%, Yi-34B(OpenMedLM) ~72.6%

#### PubMedQA
- **내용**: PubMed 논문 초록 기반 예/아니오/아마도(Yes/No/Maybe) 질문
- **규모**: 1,000개 전문가 라벨링 + 자동 생성 데이터
- **평가 지표**: Accuracy
- **주요 성능**: BioBERT ~78%, GPT-4 ~75%, Med-Gemini ~80%+

#### MedMCQA
- **내용**: 인도 의학 입학시험(AIIMS/NEET) 기반
- **규모**: 2,400개 의료 주제, 21개 의학 과목, 187,000+ 문제
- **선택지**: 4지선다, 해설 포함
- **주요 성능**: Yi-34B ~68.3%, GPT-4 ~71%

#### Open Medical-LLM Leaderboard
- Hugging Face에서 운영하는 의료 LLM 전용 리더보드
- MedQA, MedMCQA, PubMedQA 등을 Accuracy 기반으로 평가

### 2.2 법률 (Legal)

#### LegalBench
- **개요**: Stanford 주도의 협업 오픈소스 프로젝트
- **규모**: 162개 법적 추론 태스크, 40명의 기여자
- **내용**: 법적 추론 능력 평가 (문서 작성, 조항 해석, 사례 분석 등)
- **형식**: 입력-출력 쌍 데이터셋
- **URL**: https://hazyresearch.stanford.edu/legalbench/

#### 한국어 법률 벤치마크
- EMNLP 2024에서 한국어 법률 언어 이해 벤치마크 발표 (Kim et al., 2024)
- 실무적 법률 언어 이해도를 평가하는 실용적 벤치마크

### 2.3 코딩 (Coding)

#### HumanEval
- **출처**: Chen et al., 2021 (OpenAI)
- **내용**: 164개 Python 프로그래밍 문제
- **평가 방식**: pass@k (k개 생성 중 테스트 통과 비율)
- **변형**: HumanEval Instruct (지시 기반), HumanEval Infilling (코드 채우기)
- **lm-eval-harness 지원**: v0.4.9+ 에서 HumanEval Instruct 포함

#### MBPP (Mostly Basic Python Problems)
- **출처**: Austin et al., 2021 (Google)
- **내용**: 974개 기초 Python 프로그래밍 문제
- **평가 방식**: 테스트 케이스 통과 여부
- **변형**: MBPP Instruct (lm-eval-harness에 추가)

#### 기타 코딩 벤치마크
- **SWE-bench**: 실제 GitHub 이슈 해결 능력 평가
- **LiveCodeBench**: 실시간 코딩 대회 문제 기반 평가
- **CodeXGLUE**: 코드 이해 및 생성 종합 벤치마크

### 2.4 수학 (Math)

#### GSM8K
- **출처**: Cobbe et al., 2021 (OpenAI)
- **내용**: 1,319개 초등학교 수준 수학 문제
- **특징**: 2~8단계의 기본 사칙연산으로 해결, 전문가 작성
- **평가 방식**: 정확한 숫자 답변 매칭 (exact match)
- **활용**: Chain-of-Thought 추론 능력 측정에 많이 사용

#### MATH
- **출처**: Hendrycks et al., 2021
- **내용**: 12,500개 미국 수학 경시대회 수준 문제
- **범위**: 대수, 미적분, 기하, 통계 등 고급 수학
- **변형**: MATH500 (축소 버전), MATH-MC (객관식 변환)

#### AIME
- 미국 수학 초청 시험(American Invitational Mathematics Examination) 기반
- lm-eval-harness v0.4.9에 추가됨

### 2.5 한국어 벤치마크

#### KMMLU (Korean MMLU)
- **내용**: MMLU를 한국어로 번역/적응한 벤치마크
- **lm-eval-harness 지원**: v0.4.8+ 에서 KMMLU 객관식 태스크 추가
- **KMMLU-Hard**: 더 어려운 한국어 전문 지식 문제
- **주요 성능**: GPT-5.1(medium) 83.65%, GPT-5-mini 78.53%, Nova 2.0 Lite 67.02%

#### KMMLU-PRO
- **출처**: EMNLP 2025 Findings
- **내용**: KMMLU-REDUX의 오류를 수정하고 전문가 수준 문제를 추가한 업그레이드 벤치마크
- **주요 성능**: Claude 3.7 Sonnet(thinking) 78.49%, o1 79.55%

#### Open Ko-LLM Leaderboard
- **출처**: Park et al., 2024
- **특징**: 한국어 특화 LLM 평가 플랫폼
- **v1 태스크**: Ko-ARC, Ko-HellaSwag, Ko-MMLU, Ko-TruthfulQA, Ko-CommonGen V2
- **v2 태스크**: Ko-GPQA(Diamond), Ko-WinoGrande, Ko-GSM8K, Ko-EQ-Bench, Ko-IFEval 등 9개 벤치마크
- **특징**: 비공개 테스트 세트로 데이터 오염 방지, 영어 벤치마크를 전문 번역 후 한국 문화에 맞게 수정

#### CLIcK (Korean benchmark)
- lm-eval-harness에 추가된 한국어 벤치마크
- 한국어 문화/언어 이해도 평가

#### KBL 2025
- 2025년 업데이트된 한국어 벤치마크 평가 데이터셋

#### 기타 한국어 벤치마크
- **KorNAT-Knowledge**: 한국어 맥락의 사실 기억 및 적용 평가
- **KorNAT-Social-Value**: 한국 사회 규범/가치관 이해 평가
- **Ko-Harmlessness**: 안전하고 비독성 응답 생성 능력 평가
- **Ko-Helpfulness**: 실생활 상황에서 유용한 정보 제공 능력 평가
- **HRM8K, KoBALT, KorMedMCQA**: 2025년 12월 추가된 벤치마크

---

## 3. LLM-as-a-Judge 평가

### 3.1 개요

LLM(주로 GPT-4 이상)을 평가자(Judge)로 활용하여 다른 모델의 출력 품질을 자동 평가하는 방법론. MT-Bench, AlpacaEval 등에서 검증되어 인간 평가와 0.8~0.9의 Spearman 상관관계를 보임.

### 3.2 MT-Bench 스타일 평가

**평가 프레임워크**:
- 80개의 다중 턴 질문으로 구성
- 8개 카테고리: 글쓰기, 추론, 수학, 코딩, 정보 추출, STEM, 인문학, 역할극
- GPT-4가 1~10점 척도로 평가
- 단일 응답 평가 + 쌍대 비교(pairwise comparison) 모두 지원

**평가 프롬프트 템플릿 예시**:
```python
evaluation_template = """
Please act as an impartial judge and evaluate the quality
of the response provided by an AI assistant to the user
question displayed below.

Consider the following criteria:
- Helpfulness: Does the response address the user's needs?
- Relevance: Is the response on-topic?
- Accuracy: Is the information correct?
- Depth: Does the response provide sufficient detail?
- Clarity: Is the response well-organized and clear?

Provide your explanation first, then rate the response
on a scale of 1-10.

[Question]
{question}

[The Start of Assistant's Answer]
{response}
[The End of Assistant's Answer]

Your evaluation:
Rating: [[score]]
"""
```

**쌍대 비교 프롬프트 예시**:
```python
pairwise_template = """
Please act as an impartial judge and evaluate the quality
of the responses provided by two AI assistants to the user
question displayed below.

You should choose the assistant that follows the user's
instructions and answers the user's question better.

Your evaluation should consider factors such as helpfulness,
relevance, accuracy, depth, creativity, and level of detail.

Avoid any position biases and ensure that the order in which
the responses were presented does not influence your decision.

[User Question]
{question}

[The Start of Assistant A's Answer]
{response_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{response_b}
[The End of Assistant B's Answer]

Output your final verdict by strictly following this format:
"[[A]]" if assistant A is better,
"[[B]]" if assistant B is better,
"[[C]]" if it is a tie.
"""
```

### 3.3 알려진 바이어스 및 완화 방법

| 바이어스 유형 | 설명 | 완화 방법 |
|-------------|------|----------|
| 위치 바이어스 (Position Bias) | 응답 순서에 따라 평가가 달라짐 | 순서 무작위화, 양방향 평가 |
| 장황함 바이어스 (Verbosity Bias) | 긴 응답을 선호하는 경향 | 길이 페널티 적용 |
| 자기 선호 바이어스 (Self-Enhancement) | 자신의 출력을 선호 | 다중 Judge 사용 |
| 기준 혼동 (Criteria Conflation) | 서로 다른 평가 기준을 혼동 | 기준별 분리 평가 |

**완화 전략**:
- 위치 무작위화: MT-Bench 표준으로 20% 미만 위치 바이어스 유지
- 다중 Judge 합의: GPT-4 + Claude-3 등 복수 모델 사용
- 레퍼런스 답변 제공: 고품질 참조 답변으로 정확도 향상 (kappa 0.85까지)
- Auto-Prompt Ensemble (APE): 자동 발견된 평가 차원 앙상블로 합의율 87.2% → 90.5% 향상

### 3.4 비용 및 신뢰성

**비용 분석**:
- GPT-4 기반 Judge: 질문당 약 $0.02~0.05 (프롬프트 길이에 따라)
- 100개 질문 쌍대 비교: 약 $4~10
- 대안: 파인튜닝된 40B 오픈소스 모델로 GPT-4 Judge 수준 재현 가능 (SambaNova 연구)

**신뢰성**:
- GPT-4o 기반 Judge는 RewardBench에서 인간과 87.2% 합의율
- APE + Confidence 기법 적용 시 90.5%까지 향상
- 단, 전문 영역(법률 절차, 의학 등)에서는 추가 파인튜닝 필요

---

## 4. 자동 평가 파이프라인 구축

### 4.1 lm-evaluation-harness 커스텀 태스크 추가

**태스크 YAML 파일 구조**:
```yaml
# my_custom_task.yaml
task: my_custom_benchmark
dataset_path: my_org/my_dataset  # HuggingFace 데이터셋
dataset_name: null
output_type: multiple_choice     # 또는 generate_until
training_split: train
validation_split: validation
test_split: test
doc_to_text: "Question: {{question}}\nAnswer:"
doc_to_target: "{{answer}}"
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
  - metric: acc_norm
    aggregation: mean
    higher_is_better: true
num_fewshot: 5
```

**커스텀 태스크 등록 및 실행**:
```bash
# 커스텀 태스크 디렉토리에서 실행
lm-eval --model hf \
  --model_args pretrained=my-model \
  --tasks my_custom_benchmark \
  --include_path /path/to/custom/tasks/
```

### 4.2 파인튜닝 전/후 자동 비교 스크립트

```python
#!/usr/bin/env python3
"""파인튜닝 전/후 모델 자동 비교 스크립트"""

import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime

# 설정
BASE_MODEL = "meta-llama/Llama-3.1-8B"
FINETUNED_MODEL = "./output/checkpoint-final"
PEFT_ADAPTER = "./output/lora-adapter"  # LoRA 사용 시
TASKS = "mmlu,hellaswag,arc_challenge,truthfulqa_mc2,gsm8k"
OUTPUT_DIR = Path("./eval_results")
BATCH_SIZE = "auto"

def run_evaluation(model_name, model_args, output_subdir):
    """lm-eval 실행"""
    output_path = OUTPUT_DIR / output_subdir
    output_path.mkdir(parents=True, exist_ok=True)

    cmd = [
        "lm-eval",
        "--model", "hf",
        "--model_args", model_args,
        "--tasks", TASKS,
        "--batch_size", BATCH_SIZE,
        "--output_path", str(output_path),
        "--log_samples"
    ]

    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        sys.exit(1)

    return output_path

def load_results(output_path):
    """결과 JSON 로드"""
    results = {}
    for json_file in output_path.rglob("results_*.json"):
        with open(json_file) as f:
            data = json.load(f)
            results.update(data.get("results", {}))
    return results

def compare_results(base_results, ft_results):
    """결과 비교 및 출력"""
    print(f"\n{'='*60}")
    print("COMPARISON: Base vs Fine-tuned")
    print(f"{'='*60}")
    print(f"{'Task':<30} {'Base':>10} {'Fine-tuned':>10} {'Delta':>10}")
    print("-" * 60)

    for task in sorted(set(base_results.keys()) & set(ft_results.keys())):
        for metric in ['acc', 'acc_norm', 'exact_match']:
            base_key = f"{metric},none"
            if base_key in base_results.get(task, {}):
                base_val = base_results[task][base_key]
                ft_val = ft_results[task].get(base_key, 0)
                delta = ft_val - base_val
                sign = "+" if delta > 0 else ""
                print(f"{task}/{metric:<25} {base_val:>10.4f} {ft_val:>10.4f} {sign}{delta:>9.4f}")

    # 결과를 JSON으로 저장
    comparison = {
        "timestamp": datetime.now().isoformat(),
        "base_model": BASE_MODEL,
        "finetuned_model": FINETUNED_MODEL,
        "tasks": TASKS,
        "base_results": base_results,
        "finetuned_results": ft_results,
    }

    comparison_file = OUTPUT_DIR / "comparison.json"
    with open(comparison_file, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nComparison saved to: {comparison_file}")

if __name__ == "__main__":
    # 1. 베이스 모델 평가
    base_path = run_evaluation(
        "Base Model",
        f"pretrained={BASE_MODEL}",
        "base"
    )

    # 2. 파인튜닝 모델 평가 (LoRA 어댑터)
    ft_path = run_evaluation(
        "Fine-tuned Model",
        f"pretrained={BASE_MODEL},peft={PEFT_ADAPTER}",
        "finetuned"
    )

    # 3. 결과 비교
    base_results = load_results(base_path)
    ft_results = load_results(ft_path)
    compare_results(base_results, ft_results)
```

### 4.3 평가 결과 시각화

```python
"""평가 결과 시각화 (matplotlib + radar chart)"""

import json
import matplotlib.pyplot as plt
import numpy as np

def create_radar_chart(base_scores, ft_scores, task_names, save_path="radar.png"):
    """레이더 차트로 모델 비교 시각화"""
    N = len(task_names)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # 닫기

    base_scores = base_scores + base_scores[:1]
    ft_scores = ft_scores + ft_scores[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    ax.plot(angles, base_scores, 'o-', linewidth=2, label='Base Model', color='#2196F3')
    ax.fill(angles, base_scores, alpha=0.15, color='#2196F3')

    ax.plot(angles, ft_scores, 'o-', linewidth=2, label='Fine-tuned', color='#FF5722')
    ax.fill(angles, ft_scores, alpha=0.15, color='#FF5722')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(task_names, size=10)
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.set_title('Model Performance Comparison', size=14, pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Chart saved to: {save_path}")

def create_bar_chart(base_scores, ft_scores, task_names, save_path="bar.png"):
    """막대 차트로 비교"""
    x = np.arange(len(task_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, base_scores, width, label='Base', color='#2196F3')
    bars2 = ax.bar(x + width/2, ft_scores, width, label='Fine-tuned', color='#FF5722')

    # 델타 표시
    for i, (b, f) in enumerate(zip(base_scores, ft_scores)):
        delta = f - b
        sign = "+" if delta > 0 else ""
        color = 'green' if delta > 0 else 'red'
        ax.annotate(f'{sign}{delta:.1f}', xy=(x[i] + width/2, f),
                   ha='center', va='bottom', color=color, fontweight='bold')

    ax.set_ylabel('Score (%)')
    ax.set_title('Fine-tuning Before vs After')
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Chart saved to: {save_path}")

# 사용 예시
if __name__ == "__main__":
    tasks = ["MMLU", "HellaSwag", "ARC", "TruthfulQA", "GSM8K"]
    base = [45.2, 72.1, 48.3, 38.5, 12.0]
    finetuned = [48.5, 73.8, 52.1, 55.2, 28.5]

    create_radar_chart(base, finetuned, tasks)
    create_bar_chart(base, finetuned, tasks)
```

### 4.4 평가 메트릭 요약

| 메트릭 | 유형 | 용도 | 설명 |
|--------|------|------|------|
| **Accuracy** | 자동(결과) | 분류, QA | 정답 비율 |
| **Exact Match** | 자동(결과) | QA, 코드 | 정확한 답변 일치 여부 |
| **F1 Score** | 자동(결과) | NER, 분류 | Precision/Recall 조화평균 |
| **Perplexity** | 자동(내재) | 언어 모델링 | 텍스트 예측 불확실성 (낮을수록 좋음) |
| **BLEU** | 자동(참조) | 번역, 요약 | n-gram 정밀도 기반 |
| **ROUGE** | 자동(참조) | 요약 | n-gram 재현율 기반 (ROUGE-1, ROUGE-2, ROUGE-L) |
| **BERTScore** | 자동(참조) | 텍스트 생성 | 임베딩 유사도 기반 의미 비교 |
| **MAUVE** | 자동(분포) | 개방형 생성 | 모델 vs 인간 텍스트 분포 비교 |
| **pass@k** | 자동(결과) | 코드 생성 | k번 생성 중 테스트 통과 비율 |
| **Human Eval** | 수동 | 전반적 품질 | 인간 평가자의 주관적 평가 |

**메트릭 선택 가이드**:
- **분류/QA**: Accuracy, F1
- **텍스트 생성**: BLEU, ROUGE, BERTScore
- **언어 모델링 품질**: Perplexity
- **코드 생성**: pass@k, Exact Match
- **개방형 대화**: LLM-as-a-Judge, Human Eval
- **파인튜닝 효과 측정**: Perplexity 변화 + 도메인 태스크 Accuracy

**Python 라이브러리**:
```python
# 주요 메트릭 계산 라이브러리
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from bert_score import score as bert_score
# 또는
import evaluate  # HuggingFace evaluate 라이브러리
metric = evaluate.load("bleu")
metric = evaluate.load("rouge")
metric = evaluate.load("bertscore")
```

---

## 5. A/B 테스트 & 모델 비교

### 5.1 Chatbot Arena (LMSYS)

**개요**: LMSYS에서 운영하는 크라우드소싱 기반 실시간 LLM 평가 플랫폼. 2026년 초 기준 200만 건 이상의 투표, 100개 이상 모델 평가. OpenAI, Google, Anthropic 등이 공식 인용.

**작동 방식**:
1. 사용자가 프롬프트 입력
2. 시스템이 무작위로 2개 모델 선택 (Model A, Model B)
3. 두 모델이 동시에 응답 생성
4. 사용자가 블라인드 평가: A 승 / B 승 / 무승부
5. ELO 레이팅 업데이트

**ELO 레이팅 시스템**:
```
# 기대 승률 계산
E_A = 1 / (1 + 10^((R_B - R_A) / 400))

# 레이팅 업데이트
A 승리: R_A' = R_A + K * (1 - E_A)
A 패배: R_A' = R_A + K * (0 - E_A)
```

**Bradley-Terry 모델**: 대규모 모델 수를 처리하기 위해 ELO에서 전환. 최대 우도 추정(MLE)으로 모델 강도 추정, 부트스트랩으로 신뢰 구간 계산. 약 1,000개 투표에서 안정적 수렴.

**3가지 설계 원칙**:
1. **익명성**: 브랜드 바이어스 제거
2. **무작위성**: 매 대결마다 랜덤 페어링
3. **규모**: 대량 투표로 노이즈 감소

### 5.2 통계적 유의성 검증

```python
"""두 모델 간 성능 차이의 통계적 유의성 검증"""

import numpy as np
from scipy import stats

def bootstrap_comparison(base_scores, ft_scores, n_bootstrap=10000):
    """부트스트랩을 이용한 성능 차이 검증"""
    n = len(base_scores)
    diffs = []

    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        base_mean = np.mean([base_scores[i] for i in idx])
        ft_mean = np.mean([ft_scores[i] for i in idx])
        diffs.append(ft_mean - base_mean)

    diffs = np.array(diffs)
    ci_lower = np.percentile(diffs, 2.5)
    ci_upper = np.percentile(diffs, 97.5)
    p_value = np.mean(diffs <= 0)  # 단측 검정

    return {
        "mean_diff": np.mean(diffs),
        "ci_95": (ci_lower, ci_upper),
        "p_value": p_value,
        "significant": ci_lower > 0  # 95% CI가 0을 포함하지 않으면 유의
    }

def mcnemar_test(base_correct, ft_correct):
    """McNemar 검정: 쌍대 분류 비교"""
    # base만 맞고 ft는 틀린 경우
    b = np.sum(base_correct & ~ft_correct)
    # ft만 맞고 base는 틀린 경우
    c = np.sum(~base_correct & ft_correct)

    # McNemar 통계량
    if b + c < 25:
        # 소표본: 이항 검정
        p_value = stats.binom_test(min(b, c), b + c, 0.5)
    else:
        # 대표본: 카이제곱 근사
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = 1 - stats.chi2.cdf(chi2, df=1)

    return {
        "base_only_correct": int(b),
        "ft_only_correct": int(c),
        "p_value": p_value,
        "significant": p_value < 0.05
    }

# 사용 예시
base = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1])  # 문제별 정답 여부
ft = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 1])

result = mcnemar_test(base.astype(bool), ft.astype(bool))
print(f"McNemar test p-value: {result['p_value']:.4f}")
print(f"Significant: {result['significant']}")
```

### 5.3 블라인드 테스트 프레임워크

**자체 A/B 테스트 구축 방법**:

```python
"""간단한 블라인드 A/B 테스트 프레임워크"""

import random
import json
from datetime import datetime

class BlindABTest:
    def __init__(self, model_a_name, model_b_name):
        self.models = {
            "model_a": model_a_name,
            "model_b": model_b_name
        }
        self.results = []

    def create_comparison(self, question, response_a, response_b):
        """블라인드 비교 생성 (순서 무작위화)"""
        swap = random.random() > 0.5

        if swap:
            displayed = {"Left": response_b, "Right": response_a}
            mapping = {"Left": "model_b", "Right": "model_a"}
        else:
            displayed = {"Left": response_a, "Right": response_b}
            mapping = {"Left": "model_a", "Right": "model_b"}

        return {
            "id": len(self.results),
            "question": question,
            "displayed": displayed,
            "mapping": mapping,  # 평가 후에만 공개
            "timestamp": datetime.now().isoformat()
        }

    def record_vote(self, comparison_id, choice):
        """투표 기록 (choice: 'Left', 'Right', 'Tie')"""
        self.results.append({
            "comparison_id": comparison_id,
            "choice": choice,
            "timestamp": datetime.now().isoformat()
        })

    def compute_results(self):
        """결과 집계"""
        wins = {"model_a": 0, "model_b": 0, "tie": 0}
        for r in self.results:
            # mapping을 통해 실제 모델 식별
            if r["choice"] == "Tie":
                wins["tie"] += 1
            else:
                # 실제 승자 모델 확인 로직
                pass
        return wins

    def save_results(self, path):
        """결과 저장"""
        with open(path, "w") as f:
            json.dump({
                "models": self.models,
                "results": self.results,
                "summary": self.compute_results()
            }, f, indent=2)
```

### 5.4 확장: VisionArena & Search Arena

- **VisionArena**: 비전-LLM 모델 비교를 위한 크라우드소싱 플랫폼
- **Search Arena**: 검색 증강 LLM 평가 (인용 스타일, 출처, 응답 구조 등)
- **Copilot Arena**: 코드 LLM 실환경 평가 플랫폼

---

## 6. 종합 권장 파이프라인

### 소형 LLM 파인튜닝 평가 워크플로우

```
1. 파인튜닝 전 베이스라인 측정
   └─ lm-eval: MMLU, HellaSwag, ARC, TruthfulQA, GSM8K
   └─ 도메인 벤치마크: 해당 분야별 벤치마크 선택
   └─ Perplexity: 도메인 테스트 데이터로 측정

2. 파인튜닝 수행
   └─ 체크포인트마다 Perplexity 추적 (loss curve)

3. 파인튜닝 후 동일 벤치마크 재측정
   └─ 범용 벤치마크: 성능 유지/향상 확인 (catastrophic forgetting 감지)
   └─ 도메인 벤치마크: 타겟 성능 향상 확인

4. LLM-as-a-Judge 평가
   └─ 도메인 특화 질문 세트 준비
   └─ GPT-4로 응답 품질 평가 (1-10점)
   └─ 베이스 vs 파인튜닝 쌍대 비교

5. 통계적 유의성 검증
   └─ 부트스트랩 신뢰 구간
   └─ McNemar 검정

6. 결과 시각화 및 보고
   └─ 레이더 차트: 전체 성능 프로필
   └─ 막대 차트: 태스크별 변화량
   └─ 테이블: 상세 수치 비교
```

---

## 참고 자료

- EleutherAI lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness
- Open LLM Leaderboard: https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard
- LegalBench: https://hazyresearch.stanford.edu/legalbench/
- Open Medical-LLM Leaderboard: https://huggingface.co/blog/leaderboard-medicalllm
- Chatbot Arena: https://lmsys.org/blog/2023-05-03-arena/
- Open Ko-LLM Leaderboard: https://arxiv.org/abs/2410.12445
- KMMLU-PRO: https://aclanthology.org/2025.findings-emnlp.1038.pdf
- Korean LLM evaluation: https://github.com/daekeun-ml/evaluate-llm-on-korean-dataset
- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023)
- LLM evaluation metrics guide: https://wandb.ai/onlineinference/genai-research/reports/LLM-evaluation-metrics
- DeepEval framework: https://deepeval.com/
