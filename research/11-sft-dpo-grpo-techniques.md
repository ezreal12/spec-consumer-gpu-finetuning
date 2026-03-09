# SFT/DPO/GRPO 학습 기법의 원리와 실전

> 조사일: 2026-03-05
> 주제: LLM 파인튜닝의 3대 학습 기법 - SFT, DPO, GRPO의 원리, 비교, 실전 적용

---

## 목차

1. [SFT (Supervised Fine-Tuning)](#1-sft-supervised-fine-tuning)
2. [DPO (Direct Preference Optimization)](#2-dpo-direct-preference-optimization)
3. [GRPO (Group Relative Policy Optimization)](#3-grpo-group-relative-policy-optimization)
4. [3단계 학습 파이프라인](#4-3단계-학습-파이프라인)
5. [실전 코드 예제](#5-실전-코드-예제)

---

## 1. SFT (Supervised Fine-Tuning)

### 1.1 원리: 지도학습 기반 모델 적응

SFT(Supervised Fine-Tuning)는 사전 학습된(pre-trained) LLM을 특정 작업에 맞게 조정하는 가장 기본적이고 널리 사용되는 기법이다. "지도학습(Supervised Learning)"이라는 이름처럼, **레이블이 붙은 데이터**(instruction-response 쌍)를 사용하여 모델의 가중치를 업데이트한다.

**핵심 개념:**
- 사전 학습 모델은 웹 텍스트에서 "다음 토큰 예측"을 학습한 상태
- SFT는 이 모델에게 "사용자 질문에 유용하게 답변하는 방법"을 가르침
- InstructGPT에서 약 13,000개의 SFT 데이터로 시작, Stanford Alpaca는 52,000개 GPT-3.5 생성 데이터 사용

**비유:** 사전 학습이 "백과사전을 모두 읽은 학생"이라면, SFT는 "선생님이 질문-답변 예시를 보여주며 답변하는 법을 가르치는 과정"이다.

### 1.2 Instruction Tuning의 개념

Instruction Tuning은 SFT의 대표적 형태로, 모델에게 다양한 형식의 지시(instruction)를 이해하고 따르도록 학습시키는 것이다.

**학습 과정:**
1. 다양한 지시문(instruction)과 그에 대한 이상적인 응답(response)을 준비
2. 모델이 지시문을 입력으로 받아 응답을 생성하도록 학습
3. 학습 후 모델은 새로운 지시문에 대해서도 적절한 응답 생성 가능

**주요 Instruction Tuning 데이터셋:**
- **Stanford Alpaca**: 52K 예제, GPT-3.5로 생성
- **Vicuna**: 70K 예제, ShareGPT 대화 데이터 기반
- **LIMA**: 단 1K 고품질 예제로 65B 모델 학습 (품질 > 양)
- **UltraChat**: 대규모 멀티턴 대화 데이터
- **OpenOrca**: FLAN 기반 다양한 태스크

### 1.3 데이터 포맷: Alpaca, ShareGPT, ChatML 비교

#### Alpaca 포맷 (Instruction-Input-Output Triplet)

Stanford Alpaca가 대중화한 형식으로, 거의 모든 주요 파인튜닝 프레임워크(Axolotl, LLaMA-Factory, TRL 등)가 기본 지원한다.

```json
{
  "instruction": "다음 문장을 영어로 번역하세요.",
  "input": "오늘 날씨가 좋습니다.",
  "output": "The weather is nice today."
}
```

**구조:**
- `instruction`: 수행할 작업 설명
- `input`: (선택사항) 추가 입력 컨텍스트
- `output`: 기대하는 이상적인 응답

**장점:** 단순하고 직관적, 단일턴(single-turn) 작업에 적합
**단점:** 멀티턴 대화 표현이 어려움

#### ShareGPT 포맷 (Multi-turn Conversation)

멀티턴 대화를 `from`/`value` 구조로 표현한다.

```json
{
  "conversations": [
    {"from": "system", "value": "당신은 유용한 AI 비서입니다."},
    {"from": "human", "value": "파이썬이 뭐야?"},
    {"from": "gpt", "value": "파이썬은 1991년에 만들어진 프로그래밍 언어입니다..."},
    {"from": "human", "value": "어떤 분야에서 많이 쓰여?"},
    {"from": "gpt", "value": "웹 개발, 데이터 과학, AI/ML 등에서 널리 사용됩니다..."}
  ]
}
```

**장점:** 멀티턴 대화를 자연스럽게 표현, 역할(role) 구분 명확
**단점:** Alpaca보다 복잡한 구조

#### ChatML 포맷 (OpenAI Chat Format)

OpenAI가 도입한 `role`/`content` 구조로, 현재 가장 널리 사용되는 표준 형식이다.

```json
{
  "messages": [
    {"role": "system", "content": "당신은 유용한 AI 비서입니다."},
    {"role": "user", "content": "파이썬이 뭐야?"},
    {"role": "assistant", "content": "파이썬은 1991년에 만들어진 프로그래밍 언어입니다..."}
  ]
}
```

**장점:** 업계 표준, 대부분의 프레임워크/API와 호환
**단점:** 포맷 변환 시 토크나이저별 특수 토큰 처리 필요

#### 포맷 비교 요약

| 특성 | Alpaca | ShareGPT | ChatML |
|------|--------|----------|--------|
| 대화 유형 | 단일턴 | 멀티턴 | 멀티턴 |
| 역할 표현 | instruction/input/output | from/value | role/content |
| 시스템 프롬프트 | 미지원 (별도 처리) | 지원 | 지원 |
| 업계 호환성 | 레거시 | 중간 | 표준 |
| 적합한 용도 | 단순 지시 따르기 | 대화형 모델 학습 | 범용 |

> ShareGPT과 ChatML은 의미적으로 동등(semantically equivalent)하며, 사용하는 파인튜닝 프레임워크에 따라 선택한다.

### 1.4 Cross-Entropy Loss와 학습 과정

SFT의 학습은 표준 언어 모델링과 동일한 **Cross-Entropy Loss(교차 엔트로피 손실)**를 사용한다.

**수식:**

```
L_SFT(θ) = -E_(x,y)~D [ Σ_t log π_θ(y_t | x, y_<t) ]
```

**직관적 설명:**
- 모델이 정답 토큰에 부여하는 확률의 로그값을 최대화
- 정답 토큰에 높은 확률을 부여할수록 loss가 감소
- 모든 토큰 위치에 대해 합산

**학습 과정:**
1. **입력 준비**: instruction + input을 프롬프트로 구성
2. **순전파(Forward)**: 모델이 각 위치에서 다음 토큰의 확률 분포 계산
3. **Loss 계산**: 정답(output) 토큰과의 cross-entropy 계산
4. **역전파(Backward)**: 그래디언트 계산 및 가중치 업데이트
5. **반복**: 전체 데이터셋에 대해 여러 에폭(epoch) 반복

**중요 포인트:**
- 일반적으로 instruction 부분의 토큰에 대한 loss는 마스킹(masking)하고, response 부분만 학습 대상으로 삼음
- 이를 "completion-only" 학습이라 함 (TRL의 `DataCollatorForCompletionOnlyLM`)

### 1.5 과적합 방지: Early Stopping, Validation Set

SFT에서 과적합(overfitting)은 매우 흔한 문제이다. 학습 데이터를 "외우는" 현상이 발생하면, 새로운 질문에 대한 일반화 능력이 떨어진다.

#### Early Stopping (조기 종료)

- Validation loss를 모니터링하여, loss가 더 이상 감소하지 않거나 증가하기 시작하면 학습 중단
- 일반적으로 1~3 에폭이 적절 (데이터셋 크기와 품질에 따라 다름)
- Patience 파라미터로 몇 번의 연속 악화를 허용할지 설정

#### Validation Set (검증 세트)

- 전체 데이터의 10~20%를 검증용으로 분리
- 학습 중 주기적으로 validation loss 측정
- Train loss는 계속 감소하지만 validation loss가 증가하면 과적합 신호

#### 기타 과적합 방지 기법

| 기법 | 설명 | 권장값 |
|------|------|--------|
| **Weight Decay** | L2 정규화, 가중치 크기 제한 | 0.01 ~ 0.1 |
| **Dropout** | 학습 중 랜덤으로 뉴런 비활성화 | 0.05 ~ 0.1 |
| **Learning Rate Scheduling** | 학습률을 점진적으로 감소 | Cosine 또는 Linear decay |
| **Warmup Steps** | 학습 초기 낮은 학습률에서 시작 | 전체 스텝의 3~10% |
| **LoRA/QLoRA** | 소수 파라미터만 업데이트 | rank 8~64 |
| **데이터 증강** | 데이터 다양성 확보 | 패러프레이징, 번역 등 |

**LIMA 논문의 교훈:** 단 1,000개의 고품질 데이터로도 65B 모델의 SFT가 가능했다. 이는 데이터의 **양보다 품질**이 중요함을 시사한다.

---

## 2. DPO (Direct Preference Optimization)

### 2.1 RLHF의 한계와 DPO의 등장 배경

#### RLHF (Reinforcement Learning from Human Feedback) 방식

InstructGPT(2022)에서 확립된 전통적인 정렬(alignment) 파이프라인:

1. **SFT 단계**: 지도학습으로 기본 응답 능력 학습
2. **Reward Model 학습**: 인간 선호 데이터로 보상 모델 훈련
3. **PPO 최적화**: 보상 모델을 사용해 강화학습(PPO)으로 정책 최적화

#### RLHF의 한계

| 한계 | 설명 |
|------|------|
| **복잡성** | 3단계 파이프라인(SFT → RM → PPO), 각각 별도 학습 필요 |
| **불안정성** | PPO 학습이 불안정하고, 하이퍼파라미터에 매우 민감 |
| **계산 비용** | Policy Model + Reference Model + Reward Model + Value Model = 4개 모델 동시 운용 |
| **Reward Hacking** | 보상 모델의 약점을 악용하여 비정상적 출력 생성 |
| **재현성** | 여러 구성요소의 상호작용으로 결과 재현이 어려움 |

#### DPO의 등장

2023년, Rafailov et al.의 논문 "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"에서 제안되었다.

**핵심 아이디어:** RLHF의 보상 최대화 문제에는 **해석적 해(closed-form solution)**가 존재하며, 이를 활용하면 보상 모델과 PPO 없이도 직접 선호도를 최적화할 수 있다.

### 2.2 DPO 수학적 원리 (직관적 설명)

#### Step 1: RLHF의 목표 함수

RLHF는 다음을 최대화하려 한다:

```
max_π E_x~D, y~π(y|x) [ r(x,y) ] - β * D_KL[ π(y|x) || π_ref(y|x) ]
```

**직관:** 보상(r)을 최대화하되, 원래 모델(π_ref)에서 너무 벗어나지 않도록(KL 제약) 한다.

#### Step 2: 최적 정책의 해석적 해

위 문제의 최적 해(optimal policy)는 다음과 같다:

```
π*(y|x) = (1/Z(x)) * π_ref(y|x) * exp(r(x,y) / β)
```

**직관:** 최적 정책은 기존 모델의 확률 분포에 보상을 지수적으로 반영한 것이다.

#### Step 3: 보상 함수의 역변환 (DPO의 핵심 통찰)

위 식을 r에 대해 풀면:

```
r(x,y) = β * log(π*(y|x) / π_ref(y|x)) + β * log Z(x)
```

**핵심 통찰:** 보상 함수를 **별도로 학습하지 않아도**, 정책 모델과 참조 모델의 확률 비율로 보상을 표현할 수 있다!

#### Step 4: Bradley-Terry 모델과 DPO Loss

인간의 선호를 Bradley-Terry 모델로 표현하고, 위의 보상 재매개변수화를 대입하면:

```
L_DPO(π_θ; π_ref) = -E_(x, y_w, y_l)~D [ log σ(β * log(π_θ(y_w|x)/π_ref(y_w|x)) - β * log(π_θ(y_l|x)/π_ref(y_l|x))) ]
```

여기서:
- `y_w`: 선호(chosen) 응답
- `y_l`: 비선호(rejected) 응답
- `σ`: 시그모이드 함수
- `β`: KL 패널티 강도

**직관적 설명:**
- DPO는 **분류 문제**처럼 작동한다
- 모델이 chosen 응답에 높은 확률을, rejected 응답에 낮은 확률을 부여하도록 학습
- 참조 모델 대비 상대적 확률 변화를 기준으로 판단

### 2.3 Reference Model과 Policy Model

#### Reference Model (참조 모델, π_ref)

- 일반적으로 **SFT 완료된 모델**을 사용
- 학습 중 가중치가 고정(frozen)됨
- 역할: "앵커(anchor)" - 정책 모델이 너무 먼 곳으로 이탈하지 않도록 제약
- 메모리에 별도 로드해야 하므로 GPU 메모리 사용량 증가

#### Policy Model (정책 모델, π_θ)

- 실제로 학습되는 모델
- Reference Model의 복사본에서 시작
- 학습이 진행되면서 선호 응답의 확률 증가, 비선호 응답의 확률 감소

**CPO(Contrastive Preference Optimization)의 등장:** Reference model 없이 학습하는 방법도 제안됨. Reference model을 생략하면 메모리 효율이 크게 향상되지만, 학습 안정성에서 트레이드오프가 있다.

### 2.4 Beta (β) 파라미터의 역할

β는 DPO에서 가장 중요한 하이퍼파라미터이다.

**역할:** KL divergence 패널티의 강도를 조절

| β 값 | 효과 | 적합한 상황 |
|-------|------|------------|
| **높음 (0.3~0.5)** | Reference model에 가깝게 유지, 보수적 업데이트 | 이미 잘 학습된 모델의 미세 조정 |
| **중간 (0.1~0.3)** | 균형잡힌 학습 | 일반적인 DPO 학습 (권장) |
| **낮음 (0.01~0.1)** | 큰 변화 허용, 공격적 업데이트 | 원본 모델에서 크게 벗어나야 할 때 |

**실전 권장:**
- 시작값: **β = 0.1** (Alignment Handbook 기준)
- Learning Rate: SFT 대비 **10~100배 작게** 설정 (예: SFT 2e-4 → DPO 5e-6)
- DPO는 불안정할 수 있으므로 validation loss를 면밀히 모니터링

### 2.5 DPO 데이터셋 구성 (Chosen/Rejected Pairs)

DPO 데이터는 **선호 쌍(preference pairs)** 형태로 구성된다.

#### 기본 구조

```json
{
  "prompt": "머신러닝과 딥러닝의 차이점을 설명해주세요.",
  "chosen": "머신러닝은 데이터에서 패턴을 학습하는 AI의 하위 분야이며, 딥러닝은 그 중에서도 심층 신경망을 사용하는 방법입니다...(상세하고 정확한 답변)",
  "rejected": "머신러닝과 딥러닝은 비슷합니다...(부정확하거나 불충분한 답변)"
}
```

#### 선호 쌍 생성 방법

| 방법 | 설명 | 예시 |
|------|------|------|
| **인간 평가** | 사람이 직접 두 응답 비교 후 선호 선택 | Chatbot Arena, HH-RLHF |
| **AI 생성 (강-약 모델)** | 강한 모델(GPT-4)의 응답=chosen, 약한 모델(Llama-70B)의 응답=rejected | Orca DPO dataset |
| **AI 점수 기반** | 여러 모델의 응답을 AI가 점수 매겨 상위/하위 선택 | UltraFeedback |
| **자체 생성** | 같은 모델에서 여러 응답 생성 후 품질 순위 | Self-play 방식 |

#### 멀티턴 대화에서의 주의사항

멀티턴 대화의 경우, **마지막 턴만 chosen/rejected가 달라야** 한다. 이전 턴은 동일해야 한다.

```
DPOTrainer 입력 형식: (prompt, chosen, rejected) 트리플릿
- prompt: N-1턴의 대화 히스토리
- chosen: 마지막 턴의 선호 응답
- rejected: 마지막 턴의 비선호 응답
```

### 2.6 UltraFeedback 데이터셋 활용법

UltraFeedback은 DPO 학습에 가장 널리 사용되는 대규모 선호 데이터셋이다.

**개요:**
- 약 64,000개의 프롬프트
- 각 프롬프트에 대해 4개 모델(GPT-4, Claude, Llama 등)의 응답 수집
- GPT-4가 각 응답에 대해 세분화된 점수 부여
- 최고점/최저점 응답으로 chosen/rejected 쌍 구성

**주요 버전:**
- **UltraFeedback (Overall)**: 전체 점수 기준 chosen/rejected 선정 (~60,908개)
- **UltraFeedback (Fine-grained)**: 세분화 점수 평균 기준 (성능이 더 좋은 경향)
- **argilla/ultrafeedback-binarized-preferences-cleaned**: Argilla가 정제한 버전 (가장 많이 사용)

**활용 코드 (TRL):**

```python
from datasets import load_dataset

# 정제된 버전 로드
dataset = load_dataset("argilla/ultrafeedback-binarized-preferences-cleaned")

# 데이터 분할
train_dataset = dataset["train"].select(range(11000))
eval_dataset = dataset["train"].select(range(11000, 13750))

# chat_template 적용
def format_example(example):
    # chosen과 rejected에 대해 chat template 적용
    example["chosen"] = tokenizer.apply_chat_template(example["chosen"], tokenize=False)
    example["rejected"] = tokenizer.apply_chat_template(example["rejected"], tokenize=False)
    return example
```

**성능 참고:** Tulu-2 13B 모델 기준, UltraFeedback(Fine-grained)으로 DPO 학습 시 평균 61.0%의 성능을 달성하며, 이는 다른 선호 데이터셋(HH-RLHF 58.1%, Nectar 59.2%) 대비 우수하다.

---

## 3. GRPO (Group Relative Policy Optimization)

### 3.1 DeepSeek에서 제안한 배경

GRPO는 **DeepSeek** 연구팀이 DeepSeekMath 논문(2024년 2월)에서 최초 제안했으며, 이후 **DeepSeek-R1**(2025년 1월)에서 대규모로 활용되어 큰 주목을 받았다.

**등장 배경:**
- PPO는 강력하지만, **4개의 모델**(Policy, Reference, Reward, Value)을 동시에 운용해야 함
- 특히 **Value Model(Critic)**이 Policy Model과 같은 크기여야 하므로 메모리 부담이 매우 큼
- DPO는 보상 모델 없이 작동하지만, **오프라인(offline)** 방식이라 탐색이 제한적
- GRPO는 PPO에서 **Value Model을 제거**하고, **Group sampling**으로 대체하여 효율성을 크게 개선

**DeepSeek의 공식 설명:**
> "We introduce the Group Relative Policy Optimization (GRPO), a variant of PPO. GRPO foregoes the critic model, instead estimating the baseline from group scores, significantly reducing training resources."

### 3.2 Reward Model 없는 강화학습의 원리

GRPO의 핵심 혁신은 **Value Network(가치 네트워크)를 제거**한 것이다.

#### 전통적 PPO의 Advantage 계산

PPO에서는 Value Model V(s)를 학습하여 각 상태의 기대 보상을 추정하고, Advantage를 계산한다:

```
A(s,a) = R(s,a) - V(s)  (실제 보상 - 기대 보상)
```

이 Value Model은 Policy Model과 같은 크기의 대형 모델이 필요하므로 메모리 비용이 2배가 된다.

#### GRPO의 Monte Carlo Advantage 추정

GRPO는 Value Model 대신, **같은 프롬프트에 대해 여러 개의 응답을 샘플링**하고, 그 보상의 통계적 정규화로 Advantage를 추정한다:

```
A_i = (r_i - mean(r)) / std(r)
```

여기서:
- `r_i`: i번째 샘플의 보상
- `mean(r)`: 그룹 내 보상의 평균
- `std(r)`: 그룹 내 보상의 표준편차

**직관적 설명:**
- 같은 질문에 대해 G개의 답변을 생성 (예: G=16)
- 각 답변에 보상(점수)을 부여
- 평균 이상의 답변은 양의 advantage → 확률 증가
- 평균 이하의 답변은 음의 advantage → 확률 감소
- "절대적인 기준" 대신 "그룹 내 상대적 비교"를 사용

### 3.3 Group Sampling과 상대적 보상

#### Group Sampling 과정

1. **프롬프트 배치 선택**: 학습 데이터에서 프롬프트 배치 추출
2. **그룹 샘플링**: 각 프롬프트에 대해 G개의 응답 생성 (`G`는 그룹 크기, 보통 4~64)
3. **보상 계산**: 각 응답에 대해 보상 함수로 점수 부여
4. **정규화**: 그룹 내 Z-score 정규화로 상대적 advantage 계산
5. **정책 업데이트**: PPO와 유사한 clipped surrogate objective로 업데이트

#### 보상 함수의 종류

GRPO의 큰 장점은 **다양한 보상 함수**를 유연하게 사용할 수 있다는 것이다:

| 보상 유형 | 설명 | 적합한 작업 |
|-----------|------|------------|
| **규칙 기반 (Rule-based)** | 정답 여부를 규칙으로 판정 | 수학, 코딩 (정답 검증 가능) |
| **보상 모델 기반** | 학습된 보상 모델로 점수 부여 | 일반 대화, 창의적 작업 |
| **LLM-as-Judge** | 강한 LLM이 품질 판정 | 범용 (DeepSeek-R1에서 사용) |
| **혼합 보상** | 여러 보상 함수 조합 | 다목적 학습 |

#### GRPO 목적 함수

```
L_GRPO(θ) = -(1/G) Σ_i (1/|o_i|) Σ_t min(ratio_t * A_i, clip(ratio_t, 1-ε, 1+ε) * A_i) - β * D_KL(π_θ || π_ref)
```

- `ratio_t = π_θ(a_t|s_t) / π_old(a_t|s_t)`: 중요도 샘플링 비율
- `clip(·, 1-ε, 1+ε)`: PPO의 클리핑 메커니즘 (보수적 업데이트)
- `β * D_KL`: Reference model과의 KL divergence 패널티

### 3.4 GRPO vs DPO vs PPO 비교

| 특성 | SFT | DPO | PPO | GRPO |
|------|-----|-----|-----|------|
| **학습 유형** | 지도학습 | 오프라인 선호 최적화 | 온라인 RL | 온라인 RL |
| **필요 모델 수** | 1개 | 2개 (Policy+Reference) | 4개 (Policy+Reference+Reward+Value) | 2~3개 (Policy+Reference, ±Reward) |
| **보상 모델** | 불필요 | 불필요 (암시적) | 필수 | 선택적 |
| **Value Model** | 불필요 | 불필요 | 필수 | 불필요 |
| **데이터 형태** | instruction-response | chosen/rejected 쌍 | 프롬프트 (온라인 생성) | 프롬프트 (온라인 생성) |
| **탐색 능력** | 없음 | 제한적 (오프라인) | 강함 (온라인) | 강함 (온라인) |
| **학습 안정성** | 매우 안정 | 안정 | 불안정 | 안정적 |
| **계산 비용** | 낮음 | 중간 | 매우 높음 | 높음 (PPO보다 낮음) |
| **구현 난이도** | 쉬움 | 중간 | 어려움 | 중간 |
| **주요 활용** | 기본 능력 학습 | 선호도 정렬 | 범용 정렬 | 추론 능력 강화 |
| **대표 사례** | Alpaca, Vicuna | Zephyr, Tulu | InstructGPT, ChatGPT | DeepSeek-R1, DeepSeekMath |

#### DPO의 알려진 한계

- **오프라인 학습**: 고정된 데이터셋에서만 학습하므로, 데이터 분포 외(OOD) 응답에 취약
- **Chosen 확률 감소 현상**: 학습이 진행될수록 rejected 확률을 낮추는 데 집중하고, chosen 확률도 함께 감소하는 경향
- **추론 작업에서의 한계**: DPO는 정답의 논리적 과정보다 "결과의 차이"에 집중하므로, 수학적 추론 강화에 부적합

#### GRPO의 장점

- **메모리 효율**: Value Model 제거로 PPO 대비 메모리 절약
- **규칙 기반 보상과의 호환**: 수학, 코딩 등 정답 검증이 가능한 작업에서 강력
- **온라인 탐색**: 모델이 새로운 응답을 생성하고 피드백을 받으므로, DPO보다 탐색 능력 우수
- **확장성**: DeepSeek-R1에서 대규모 모델(671B MoE)에도 성공적으로 적용

### 3.5 실전 사용 시나리오

#### 시나리오 1: 수학 추론 강화

- DeepSeekMath에서 최초 활용
- 규칙 기반 보상: 수학 문제의 최종 답 정오 판정
- math-verify 등의 검증 도구 활용

#### 시나리오 2: 코딩 능력 강화

- 코드 실행 결과로 보상 판정 (테스트 케이스 통과 여부)
- 컴파일 성공/실패, 결과 정확성 등 다중 보상

#### 시나리오 3: 범용 추론 (DeepSeek-R1)

- SFT 후 GRPO로 추론 능력 강화
- DeepSeek-V3를 생성적 보상 모델(judge)로 활용
- 600K 추론 예제 + 200K 범용 예제

#### 시나리오 4: 소형 모델 학습

- Qwen2.5-0.5B~7B 등 소형 모델에서도 효과적
- 컨슈머 GPU에서도 GRPO 학습 가능 (vLLM 활용)

---

## 4. 3단계 학습 파이프라인

### 4.1 파이프라인 개요

현대 LLM의 post-training은 일반적으로 다음 3단계를 따른다:

```
[Pre-trained Model]
       ↓
   Stage 1: SFT (기본 능력 학습)
       ↓
   Stage 2: DPO (선호도 정렬)
       ↓
   Stage 3: GRPO (추론 능력 강화)
       ↓
[최종 모델]
```

각 단계는 이전 단계의 모델을 기반으로 하며, 점진적으로 모델의 능력을 향상시킨다.

### 4.2 Stage 1: SFT로 기본 능력 학습

**목적:** 사전 학습된 모델을 "지시를 따르는" 유용한 챗봇으로 변환

**데이터셋 예시:**
- Alpaca (52K), UltraChat (200K+), ShareGPT 데이터
- 또는 자체 도메인 데이터 (의료, 법률, 코딩 등)
- 품질 > 양: LIMA 논문에서 1K 고품질 데이터도 충분함을 입증

**권장 하이퍼파라미터:**

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| Learning Rate | 1e-5 ~ 2e-4 | LoRA 사용 시 더 높게 가능 |
| Epochs | 1~3 | 과적합 주의 |
| Batch Size | 4~32 | GPU 메모리에 따라 조정 |
| Max Seq Length | 2048~4096 | 작업에 따라 조정 |
| Weight Decay | 0.01~0.1 | 과적합 방지 |
| Warmup Ratio | 0.03~0.1 | 전체 스텝의 3~10% |
| LoRA Rank | 8~64 | 컨슈머 GPU: 16~32 권장 |
| LoRA Alpha | 16~128 | 일반적으로 Rank의 2배 |
| Precision | BF16 | FP16보다 안정적 |

**핵심 포인트:**
- SFT는 "스타일"을 학습하는 것이지, "새로운 지식"을 주입하는 것이 아님
- 고품질 데이터로 짧게 학습하는 것이 대량 데이터로 길게 학습하는 것보다 나은 경우가 많음
- Validation loss 모니터링으로 과적합 방지 필수

### 4.3 Stage 2: DPO로 선호도 정렬

**목적:** SFT 모델의 응답 품질을 인간/AI 선호도에 맞게 정렬

**데이터셋 예시:**
- UltraFeedback Binarized (~60K)
- HH-RLHF (158K)
- 자체 생성: SFT 모델로 여러 응답 생성 → GPT-4로 비교 평가

**권장 하이퍼파라미터:**

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| Learning Rate | 5e-7 ~ 5e-6 | SFT의 1/10 ~ 1/100 |
| Beta (β) | 0.1~0.5 | 높을수록 보수적 |
| Epochs | 1~3 | 보통 1~2가 최적 |
| Batch Size | 4~16 | 메모리 제약 (2개 모델 로드) |
| Max Length | 1024~2048 | chosen+rejected 포함 |
| Max Prompt Length | 512~1024 | 프롬프트 길이 제한 |
| Weight Decay | 0.01 | - |
| Warmup Ratio | 0.1 | - |

**주의사항:**
- Reference model을 별도로 메모리에 로드해야 하므로 GPU 메모리 사용량이 SFT의 약 2배
- LoRA 사용 시 base model이 reference model 역할을 하므로 추가 메모리 불필요
- Learning rate가 너무 높으면 모델이 붕괴(collapse)할 수 있음
- DPO 학습 중 chosen 응답의 확률 감소 현상 주의 (NLL loss 추가로 완화 가능)

### 4.4 Stage 3: GRPO로 추론 능력 강화

**목적:** 모델의 추론(reasoning) 능력을 온라인 RL로 강화

**데이터셋 예시:**
- 수학: GSM8K, MATH, DeepScaleR
- 코딩: HumanEval, MBPP, CodeContests
- 범용: 자체 프롬프트 세트 + rule-based/LLM-based 보상

**권장 하이퍼파라미터:**

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| Learning Rate | 1e-6 ~ 5e-6 | DPO와 유사하거나 약간 높게 |
| Group Size (G) | 4~64 | 높을수록 안정적이지만 계산 비용 증가 |
| KL Coefficient (β) | 0.01~0.05 | Reference model과의 거리 제어 |
| Clip Epsilon (ε) | 0.1~0.2 | PPO 클리핑 범위 |
| Temperature | 0.7~1.0 | 샘플링 다양성 (높을수록 다양) |
| Max Context Length | 2048~8192 | 추론 과정이 길 수 있음 |
| Num Iterations | 1~3 | 같은 배치에서의 반복 업데이트 |

**보상 함수 설계:**
```python
# 수학 문제 보상 함수 예시
def math_reward_func(completions, answer):
    rewards = []
    for completion in completions:
        predicted = extract_answer(completion)
        if predicted == answer:
            rewards.append(1.0)  # 정답
        else:
            rewards.append(0.0)  # 오답
    return rewards

# 형식 보상 (추론 과정의 구조)
def format_reward_func(completions):
    rewards = []
    for completion in completions:
        if "<think>" in completion and "</think>" in completion:
            rewards.append(0.5)  # 추론 형식 준수
        else:
            rewards.append(0.0)
    return rewards
```

### 4.5 단계 간 전이 방법

#### SFT → DPO 전이

1. SFT 학습 완료 후 최적 체크포인트 선택 (validation loss 기준)
2. SFT 모델을 DPO의 초기 모델(policy) 및 참조 모델(reference)로 사용
3. LoRA 사용 시: SFT LoRA 어댑터를 base model에 머지한 후 DPO 진행

```python
# SFT → DPO 전이 (LoRA 머지)
from peft import PeftModel

# SFT 모델 로드 및 LoRA 머지
model = AutoModelForCausalLM.from_pretrained("base-model")
model = PeftModel.from_pretrained(model, "sft-lora-adapter")
model = model.merge_and_unload()  # LoRA를 base에 병합

# DPO용으로 새 LoRA 적용
model = prepare_model_for_dpo(model)  # 새 LoRA adapter 추가
```

#### DPO → GRPO 전이

1. DPO 학습 완료 후 최적 체크포인트 선택
2. DPO 모델을 GRPO의 초기 정책 모델로 사용
3. Reference model은 SFT 모델 또는 DPO 모델 사용 가능

```python
# DPO → GRPO 전이
# DPO 완료된 모델을 GRPO 초기 정책으로 사용
model = AutoModelForCausalLM.from_pretrained("dpo-trained-model")

# GRPO 학습 설정
grpo_config = GRPOConfig(
    model_name_or_path="dpo-trained-model",
    ref_model_name_or_path="sft-model",  # 또는 dpo-model
    ...
)
```

#### 전이 시 주의사항

- 각 단계의 Learning Rate를 점진적으로 낮추는 것이 안정적
  - SFT: 2e-4 → DPO: 5e-6 → GRPO: 1e-6
- LoRA 머지 후 재학습 시 정밀도(precision) 유지 주의 (BF16 권장)
- 단계 간 평가(evaluation)로 성능 향상 확인 필수
- 모든 단계를 반드시 거칠 필요는 없음: 목적에 따라 SFT만, 또는 SFT+DPO만으로도 충분

---

## 5. 실전 코드 예제

### 5.1 공통 설정: Unsloth + TRL 환경 구성

```bash
# 패키지 설치
pip install unsloth
pip install trl transformers datasets peft accelerate bitsandbytes
```

```python
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset

# 모델 로드 (4-bit 양자화)
max_seq_length = 2048
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B",     # 또는 unsloth/Llama-3.1-8B
    max_seq_length=max_seq_length,
    dtype=None,                            # 자동 감지
    load_in_4bit=True,                     # 4-bit 양자화 (메모리 절약)
)

# LoRA 어댑터 추가
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                    # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,           # Alpha (보통 rank의 2배)
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",  # 메모리 절약
)
```

### 5.2 Stage 1: SFT 학습

```python
from trl import SFTTrainer, SFTConfig

# 데이터 로드 및 포맷팅
dataset = load_dataset("mlabonne/FineTome-100k", split="train")

def format_chat(example):
    """ChatML 형식으로 변환"""
    return {
        "text": tokenizer.apply_chat_template(
            example["conversations"],
            tokenize=False,
            add_generation_prompt=False
        )
    }

formatted_dataset = dataset.map(format_chat)

# SFT Trainer 설정
sft_config = SFTConfig(
    output_dir="./sft-output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    bf16=True,
    logging_steps=10,
    save_strategy="steps",
    save_steps=500,
    eval_strategy="steps",
    eval_steps=500,
    max_seq_length=max_seq_length,
    dataset_text_field="text",
    packing=True,             # 효율적인 시퀀스 패킹
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=formatted_dataset,
    args=sft_config,
)

# 학습 실행
trainer.train()

# 모델 저장
model.save_pretrained("./sft-model-lora")
tokenizer.save_pretrained("./sft-model-lora")
```

### 5.3 Stage 2: DPO 학습

```python
from unsloth import FastLanguageModel, PatchDPOTrainer
PatchDPOTrainer()  # Unsloth DPO 최적화 적용

from trl import DPOTrainer, DPOConfig

# SFT 완료 모델 로드 (DPO용)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./sft-model-lora",        # SFT 완료 모델
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
)

# LoRA 재적용 (DPO용 새 어댑터)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

# DPO 데이터셋 로드
dpo_dataset = load_dataset(
    "argilla/ultrafeedback-binarized-preferences-cleaned",
    split="train"
)

def format_dpo_example(example):
    """DPO용 chosen/rejected 포맷팅"""
    prompt = tokenizer.apply_chat_template(
        example["chosen"][:-1],  # 마지막 턴 제외 = 프롬프트
        tokenize=False,
        add_generation_prompt=True
    )
    chosen = example["chosen"][-1]["content"]   # 마지막 턴 (chosen)
    rejected = example["rejected"][-1]["content"]  # 마지막 턴 (rejected)
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}

dpo_formatted = dpo_dataset.map(format_dpo_example)
train_dpo = dpo_formatted.select(range(11000))
eval_dpo = dpo_formatted.select(range(11000, 13000))

# DPO Trainer 설정
dpo_config = DPOConfig(
    output_dir="./dpo-output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=5e-6,          # SFT의 1/40
    beta=0.1,                     # KL 패널티 강도
    lr_scheduler_type="linear",
    warmup_ratio=0.1,
    weight_decay=0.01,
    bf16=True,
    logging_steps=10,
    save_strategy="steps",
    save_steps=500,
    eval_strategy="steps",
    eval_steps=500,
    max_length=1024,
    max_prompt_length=512,
)

dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,               # LoRA 사용 시 자동으로 base model이 reference
    tokenizer=tokenizer,
    train_dataset=train_dpo,
    eval_dataset=eval_dpo,
    args=dpo_config,
)

# 학습 실행
dpo_trainer.train()

# 모델 저장
model.save_pretrained("./dpo-model-lora")
tokenizer.save_pretrained("./dpo-model-lora")
```

### 5.4 Stage 3: GRPO 학습

```python
from trl import GRPOTrainer, GRPOConfig
import re

# DPO 완료 모델 로드 (또는 SFT 완료 모델)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./dpo-model-lora",
    max_seq_length=4096,           # 추론 과정이 길 수 있음
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

# 수학 데이터셋 로드
math_dataset = load_dataset("openai/gsm8k", "main", split="train")

def format_grpo_prompt(example):
    """GRPO용 프롬프트 포맷팅"""
    return {
        "prompt": [
            {"role": "user", "content": example["question"]}
        ],
        "answer": example["answer"].split("####")[-1].strip()
    }

grpo_dataset = math_dataset.map(format_grpo_prompt)

# 보상 함수 정의
def extract_answer(text):
    """모델 출력에서 최종 답 추출"""
    # <answer>태그 또는 #### 뒤의 숫자 추출
    patterns = [
        r"<answer>(.*?)</answer>",
        r"####\s*([\-\d,.]+)",
        r"The answer is\s*([\-\d,.]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip().replace(",", "")
    return None

def correctness_reward(completions, answer, **kwargs):
    """정답 여부 보상 (0 또는 1)"""
    rewards = []
    for completion in completions:
        pred = extract_answer(completion[0]["content"] if isinstance(completion, list) else completion)
        if pred and pred == answer:
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards

def format_reward(completions, **kwargs):
    """추론 형식 보상 (<think> 태그 사용 여부)"""
    rewards = []
    for completion in completions:
        text = completion[0]["content"] if isinstance(completion, list) else completion
        if "<think>" in text and "</think>" in text:
            rewards.append(0.3)
        else:
            rewards.append(0.0)
    return rewards

# GRPO Trainer 설정
grpo_config = GRPOConfig(
    output_dir="./grpo-output",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    num_train_epochs=1,
    learning_rate=1e-6,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    bf16=True,
    logging_steps=5,
    save_strategy="steps",
    save_steps=200,
    num_generations=8,            # 그룹 크기 (G)
    max_completion_length=2048,
    temperature=0.8,
    # KL 패널티
    beta=0.02,
)

grpo_trainer = GRPOTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=grpo_dataset,
    reward_funcs=[correctness_reward, format_reward],  # 다중 보상 함수
    args=grpo_config,
)

# 학습 실행
grpo_trainer.train()

# 최종 모델 저장
model.save_pretrained("./grpo-final-lora")
tokenizer.save_pretrained("./grpo-final-lora")
```

### 5.5 평가 및 비교

```python
from transformers import pipeline
import json

def evaluate_model(model_path, test_prompts, model_name="Model"):
    """모델 평가 함수"""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)  # 추론 모드

    results = []
    for prompt_data in test_prompts:
        messages = [{"role": "user", "content": prompt_data["question"]}]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=512,
                temperature=0.1,       # 평가 시 낮은 temperature
                do_sample=True,
            )

        response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
        pred_answer = extract_answer(response)
        is_correct = (pred_answer == prompt_data.get("answer"))

        results.append({
            "question": prompt_data["question"],
            "expected": prompt_data.get("answer"),
            "predicted": pred_answer,
            "correct": is_correct,
            "response": response[:200]  # 첫 200자만
        })

    accuracy = sum(1 for r in results if r["correct"]) / len(results)
    print(f"\n{'='*50}")
    print(f"{model_name} 정확도: {accuracy:.2%} ({sum(1 for r in results if r['correct'])}/{len(results)})")
    print(f"{'='*50}")
    return results, accuracy

# 테스트 데이터
test_data = load_dataset("openai/gsm8k", "main", split="test").select(range(100))
test_prompts = [
    {"question": ex["question"], "answer": ex["answer"].split("####")[-1].strip()}
    for ex in test_data
]

# 각 단계별 모델 비교 평가
models_to_eval = [
    ("./sft-model-lora", "SFT Model"),
    ("./dpo-model-lora", "SFT + DPO Model"),
    ("./grpo-final-lora", "SFT + DPO + GRPO Model"),
]

all_results = {}
for model_path, model_name in models_to_eval:
    results, accuracy = evaluate_model(model_path, test_prompts, model_name)
    all_results[model_name] = {"accuracy": accuracy, "results": results}

# 결과 요약
print("\n" + "="*60)
print("단계별 성능 비교 요약")
print("="*60)
for name, data in all_results.items():
    print(f"  {name}: {data['accuracy']:.2%}")
```

### 5.6 모델 내보내기 (GGUF/Merge)

```python
# LoRA 어댑터를 base model에 머지
merged_model = model.merge_and_unload()

# 머지된 모델 저장 (BF16)
merged_model.save_pretrained("./final-merged-bf16")
tokenizer.save_pretrained("./final-merged-bf16")

# GGUF 변환 (Ollama, llama.cpp 등에서 사용)
# Unsloth 내장 기능 사용
model.save_pretrained_gguf(
    "./final-gguf",
    tokenizer,
    quantization_method="q4_k_m"  # 또는 q8_0, q5_k_m 등
)

# vLLM용 저장
model.save_pretrained_merged(
    "./final-merged-vllm",
    tokenizer,
    save_method="merged_16bit",
)
```

---

## 참고 자료 및 출처

### 핵심 논문
1. **SFT/InstructGPT**: Ouyang et al., "Training language models to follow instructions with human feedback" (2022)
2. **DPO**: Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023)
3. **GRPO/DeepSeekMath**: Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (2024)
4. **DeepSeek-R1**: Guo et al., "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025)
5. **LIMA**: Zhou et al., "LIMA: Less Is More for Alignment" (2023)
6. **UltraFeedback**: Cui et al., "UltraFeedback: Boosting Language Models with Scaled AI Feedback" (2024)

### 실전 가이드
- Hugging Face TRL Documentation: https://huggingface.co/docs/trl
- Unsloth AI Documentation: https://unsloth.ai/docs
- Hugging Face Alignment Handbook: https://github.com/huggingface/alignment-handbook
- Phil Schmid, "How to align open LLMs in 2025 with DPO & synthetic data": https://www.philschmid.de/rl-with-llms-in-2025-dpo
- Cameron R. Wolfe, "Group Relative Policy Optimization (GRPO)": https://cameronrwolfe.substack.com/p/grpo

### 주요 데이터셋
- UltraFeedback Binarized: `argilla/ultrafeedback-binarized-preferences-cleaned`
- GSM8K (수학): `openai/gsm8k`
- UltraChat: `HuggingFaceH4/ultrachat_200k`
- Alpaca: `tatsu-lab/alpaca`
- ShareGPT: 다양한 커뮤니티 버전
