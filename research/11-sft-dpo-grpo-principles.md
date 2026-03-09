# SFT -> DPO -> GRPO 단계별 훈련 기법 — 초급자용 원리 설명

> 조사일: 2026-03-05
> 목적: 초급 개발자가 "왜 SFT만으로는 부족하고, DPO나 GRPO가 필요한지"를 이해할 수 있도록 각 기법의 원리와 실전 코드를 정리

---

## 목차

1. [SFT (Supervised Fine-Tuning) 상세](#1-sft-supervised-fine-tuning-상세)
2. [DPO (Direct Preference Optimization) 상세](#2-dpo-direct-preference-optimization-상세)
3. [GRPO (Group Relative Policy Optimization) 상세](#3-grpo-group-relative-policy-optimization-상세)
4. [ORPO, KTO, SimPO 간략 비교](#4-orpo-kto-simpo-간략-비교)
5. [권장 파이프라인](#5-권장-파이프라인)
6. [초급자용 비유 모음](#6-초급자용-비유-모음)

---

## 1. SFT (Supervised Fine-Tuning) 상세

### 1.1 SFT란? — "정답 예시를 보여주고 따라하게 하는 것"

SFT(Supervised Fine-Tuning, 지도 미세조정)는 LLM 정렬(alignment) 과정의 **첫 번째 단계**이다. 사전 학습(pre-training)을 마친 범용 모델에게 **"이렇게 대답하면 돼"라는 모범 답안(demonstration)**을 보여주고, 모델이 그 스타일과 형식을 따라하도록 가르치는 과정이다.

비유하자면, **교과서를 읽고 모범 답안을 외우는 것**과 같다. 학생(모델)에게 "질문-정답" 쌍을 반복적으로 보여주면, 학생은 비슷한 질문이 나왔을 때 비슷한 형식과 스타일로 답변하는 법을 배운다.

**핵심 특징:**
- 사람이 검수한(labeled) 데이터를 사용하는 **지도 학습(supervised learning)**
- 입력(instruction/prompt)과 출력(response) 쌍으로 구성된 데이터셋
- 모델은 "좋은 답변이 어떻게 생겼는지"를 학습

### 1.2 SFT의 학습 과정 (Cross-Entropy Loss 직관적 설명)

SFT의 학습 목표는 간단하다: **모범 답안의 각 토큰을 정확히 예측하도록** 모델의 가중치를 조정하는 것이다.

**수학적 표현 (직관적 설명):**

```
L_SFT(θ) = -E[(x,y)~D] [ Σ log p_θ(y_t | x, y_<t) ]
```

이것을 쉽게 풀어 쓰면:

1. 입력 `x`(질문)와 정답 `y`(모범 답안)가 주어진다
2. 모델은 정답의 각 토큰 `y_t`를 하나씩 예측한다
3. 예측이 정답과 가까우면 **손실(loss)이 줄어든다** (잘하고 있다!)
4. 예측이 정답과 멀면 **손실이 커진다** (더 공부해야 한다!)
5. 이 과정을 반복하면 모델이 점점 정답에 가까운 답변을 생성하게 된다

**Cross-Entropy Loss의 직관:**
- "모델이 정답 토큰에 얼마나 높은 확률을 부여했는가?"를 측정
- 정답 토큰에 100% 확률을 부여하면 loss = 0 (완벽!)
- 정답 토큰에 낮은 확률을 부여하면 loss가 커짐 (더 학습 필요!)
- **토큰 단위(token-level)**의 밀집(dense) 학습 신호를 제공하므로 데이터 효율이 높음

### 1.3 SFT의 한계 (정답만 학습, "좋은 답 vs 나쁜 답" 구분 불가)

SFT는 강력하지만, 근본적인 한계가 있다:

| 한계 | 설명 |
|------|------|
| **정답만 학습** | "이것이 좋은 답이다"만 배우고, "이것은 나쁜 답이다"는 배우지 못함 |
| **스타일 학습 편향** | 사실적 지식보다 **대화 스타일**을 주로 학습하는 경향 |
| **품질 구분 불가** | "괜찮은 답"과 "훌륭한 답"의 차이를 구분하지 못함 |
| **과적합 위험** | 모범 답안을 너무 외워서 새로운 질문에 일반화가 어려울 수 있음 |
| **수확 체감** | 데이터를 1K~10K개 정도 사용하면 충분하고, 그 이상은 효과가 줄어듦 |

**비유:** SFT는 교과서의 모범 답안만 외우는 학생과 같다. 시험에서 비슷한 문제가 나오면 잘 풀지만, "왜 이 답이 더 좋은지", "나쁜 답은 어떤 것인지"를 판단하는 능력이 부족하다.

### 1.4 SFT 데이터 형식: instruction-output 쌍

SFT 데이터는 일반적으로 다음 형식을 따른다:

**Alpaca 형식 (기본):**
```json
{
  "instruction": "파이썬에서 리스트를 정렬하는 방법을 설명해주세요.",
  "input": "",
  "output": "파이썬에서 리스트를 정렬하는 방법은 크게 두 가지가 있습니다:\n1. sort() 메서드: 원본 리스트를 직접 정렬합니다.\n2. sorted() 함수: 새로운 정렬된 리스트를 반환합니다.\n\n예시:\nmy_list = [3, 1, 4, 1, 5]\nmy_list.sort()  # 원본 변경: [1, 1, 3, 4, 5]\nnew_list = sorted([3, 1, 4])  # 새 리스트: [1, 3, 4]"
}
```

**ChatML/messages 형식 (최신 권장):**
```json
{
  "messages": [
    {"role": "system", "content": "당신은 친절한 파이썬 튜터입니다."},
    {"role": "user", "content": "리스트 정렬 방법을 알려주세요."},
    {"role": "assistant", "content": "파이썬에서 리스트를 정렬하는 방법은..."}
  ]
}
```

### 1.5 TRL의 SFTTrainer 실전 코드 (Unsloth 통합)

```python
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# 1. 모델 로드 (4bit 양자화로 메모리 절약)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B-Instruct",  # 또는 원하는 모델
    max_seq_length=2048,
    dtype=None,          # 자동 감지
    load_in_4bit=True,   # 4bit 양자화 (VRAM 절약)
)

# 2. LoRA 어댑터 추가 (효율적 학습을 위해)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                # LoRA rank (클수록 표현력 높음, 메모리 더 사용)
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,       # 스케일링 팩터
    lora_dropout=0,      # Unsloth에서는 0이 최적
    bias="none",
    use_gradient_checkpointing="unsloth",  # 메모리 60% 절약
)

# 3. 데이터셋 로드
dataset = load_dataset("your-dataset", split="train")

# 4. SFTTrainer 설정 및 학습
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,    # 유효 배치 크기 = 2 * 4 = 8
        warmup_steps=5,
        num_train_epochs=1,               # SFT는 1~3 에폭이면 충분
        learning_rate=2e-4,               # LoRA에 적합한 학습률
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        output_dir="outputs",
        optim="adamw_8bit",               # 8bit 옵티마이저로 메모리 절약
    ),
)

trainer.train()
```

**주요 하이퍼파라미터 가이드:**
| 파라미터 | 권장값 | 설명 |
|---------|--------|------|
| `learning_rate` | 2e-4 ~ 5e-5 | LoRA는 2e-4, 풀 파인튜닝은 1e-5 |
| `num_train_epochs` | 1~3 | 데이터 양이 적으면 2~3, 많으면 1 |
| `lora_r` | 8~64 | 8: 가벼움, 16: 균형, 64: 최대 표현력 |
| `per_device_train_batch_size` | 1~4 | VRAM에 맞춰 조절 |
| `max_seq_length` | 512~4096 | 데이터 길이에 맞춰 설정 |

---

## 2. DPO (Direct Preference Optimization) 상세

### 2.1 DPO란? — "두 응답 중 더 좋은 것을 선택하는 법을 배우는 것"

DPO(Direct Preference Optimization, 직접 선호도 최적화)는 모델에게 **"A 답변과 B 답변 중 A가 더 낫다"**라는 선호도 데이터를 보여주고, 좋은 답변을 선호하도록 직접 학습시키는 방법이다.

SFT가 "정답을 따라 쓰는 것"이라면, DPO는 **"두 답안 중 더 나은 것을 고르는 안목"**을 기르는 것이다.

**왜 DPO가 필요한가?**
- SFT로는 "이 답변이 저 답변보다 왜 더 좋은지"를 가르칠 수 없음
- 톤, 안전성, 유용성 등 **주관적 품질**을 학습시키려면 비교 학습이 필요
- DPO는 이런 세밀한 품질 차이를 모델에게 직접 가르침

### 2.2 DPO vs RLHF 비교 (왜 DPO가 더 간단한지)

RLHF(Reinforcement Learning from Human Feedback)는 원래 LLM 정렬의 표준 방법이었다. 하지만 DPO는 같은 목표를 **훨씬 간단하게** 달성한다.

| 비교 항목 | RLHF | DPO |
|-----------|------|-----|
| **학습 단계** | 3단계: SFT -> 보상 모델 학습 -> PPO 강화학습 | 1단계: 선호도 데이터로 직접 학습 |
| **필요한 모델** | 3개: 정책(policy), 보상(reward), 참조(reference) | 2개: 정책(policy), 참조(reference) |
| **보상 모델** | 별도 학습 필요 | 불필요 (암묵적으로 학습됨) |
| **강화학습(RL)** | PPO 알고리즘 필요 (복잡, 불안정) | 불필요 (일반 경사하강법으로 학습) |
| **구현 난이도** | 높음 (하이퍼파라미터 민감) | 낮음 (SFT처럼 간단) |
| **계산 비용** | 높음 | 낮음 |
| **성능** | 우수 | RLHF와 동등하거나 우수 (reward/KL 트레이드오프에서 PPO보다 효율적) |

**DPO의 핵심 통찰:** RLHF의 최적 정책(optimal policy)을 수학적으로 분석하면, 보상 함수를 정책 자체로부터 역으로 도출할 수 있다. 즉, **보상 모델을 따로 학습할 필요 없이**, 선호도 데이터에서 직접 정책을 최적화할 수 있다. "Your Language Model is Secretly a Reward Model" (DPO 논문 부제)

### 2.3 DPO의 학습 과정 (chosen vs rejected 직관적 설명)

DPO의 손실 함수를 직관적으로 이해하면:

```
L_DPO = -E [ log σ( β * (log π_θ(y_w|x)/π_ref(y_w|x) - log π_θ(y_l|x)/π_ref(y_l|x)) ) ]
```

**쉽게 풀어 쓰면:**

1. 같은 프롬프트 `x`에 대해 **선호(chosen) 답변 y_w**과 **비선호(rejected) 답변 y_l**이 주어짐
2. 모델은 참조 모델(reference) 대비 **chosen 답변의 확률은 높이고**
3. **rejected 답변의 확률은 낮추도록** 학습
4. `β` (베타)는 참조 모델에서 얼마나 벗어날 수 있는지를 조절하는 온도 파라미터
5. 시그모이드 `σ`는 이 차이를 0~1 사이 확률로 변환

**비유:** 선생님이 학생에게 두 답안지를 보여주며 "A가 B보다 낫다"고 알려주면, 학생은 A 같은 답을 더 많이 쓰고 B 같은 답은 피하게 된다.

### 2.4 DPO 데이터 형식: (prompt, chosen, rejected) 쌍

```json
{
  "prompt": "머신러닝이란 무엇인가요?",
  "chosen": "머신러닝은 컴퓨터가 명시적인 프로그래밍 없이 데이터로부터 패턴을 학습하는 인공지능의 한 분야입니다. 예를 들어, 수천 장의 고양이 사진을 보여주면 새로운 사진에서 고양이를 인식할 수 있게 됩니다.",
  "rejected": "머신러닝은 기계가 학습하는 것입니다. 컴퓨터가 똑똑해지는 기술이에요."
}
```

또는 **messages 형식:**
```json
{
  "prompt": [
    {"role": "user", "content": "머신러닝이란 무엇인가요?"}
  ],
  "chosen": [
    {"role": "assistant", "content": "머신러닝은 컴퓨터가 명시적인 프로그래밍 없이..."}
  ],
  "rejected": [
    {"role": "assistant", "content": "머신러닝은 기계가 학습하는 것입니다..."}
  ]
}
```

### 2.5 언제 DPO를 사용해야 하는가?

| 사용 케이스 | 설명 |
|------------|------|
| **주관적 품질 개선** | "더 자연스러운 답변", "더 친절한 톤"처럼 정답이 하나가 아닌 경우 |
| **톤/스타일 조절** | 공식적 vs 캐주얼, 간결한 vs 상세한 답변 스타일 학습 |
| **안전성 강화** | 유해한 답변을 rejected로, 안전한 답변을 chosen으로 학습 |
| **환각(hallucination) 감소** | 사실에 기반한 답변을 선호하도록 학습 |
| **인간 선호도 정렬** | 사용자 피드백/평가 데이터가 있을 때 |

**DPO가 부적합한 경우:**
- 수학 문제처럼 **정답이 명확한** 경우 (GRPO가 더 적합)
- 선호도 데이터 수집이 어려운 경우
- SFT만으로도 충분한 간단한 태스크

### 2.6 Unsloth에서 DPO 훈련 코드 (PatchDPOTrainer 사용)

```python
from unsloth import FastLanguageModel, PatchDPOTrainer
from unsloth import is_bfloat16_supported

# 중요! DPO 트레이너 패치를 먼저 호출해야 함
PatchDPOTrainer()

import torch
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset

# 1. SFT로 먼저 학습된 모델 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/zephyr-sft-bnb-4bit",  # SFT 완료된 모델
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# 2. LoRA 어댑터 추가
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

# 3. 선호도 데이터셋 로드
# 형식: {"prompt": "...", "chosen": "...", "rejected": "..."}
dataset = load_dataset("your-preference-dataset", split="train")

# 4. DPO 트레이너 설정 및 학습
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,       # Unsloth에서는 None으로 설정 (자동 처리)
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=DPOConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_ratio=0.1,
        num_train_epochs=3,
        learning_rate=5e-6,           # DPO는 SFT보다 낮은 학습률 권장
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        output_dir="outputs-dpo",
        beta=0.1,                     # KL 페널티 강도 (핵심 파라미터)
    ),
)

dpo_trainer.train()
```

### 2.7 DPO 하이퍼파라미터 가이드

| 파라미터 | 권장값 | 설명 |
|---------|--------|------|
| `beta` | 0.1 ~ 0.5 | **가장 중요한 파라미터.** 낮을수록 선호 학습 강하게, 높을수록 참조 모델에 가까이 유지. 기본값 0.1 |
| `learning_rate` | 1e-6 ~ 5e-6 | SFT보다 10~100배 낮게 설정. 너무 크면 모델이 불안정해짐 |
| `num_train_epochs` | 1~3 | 선호도 데이터가 적으면 더 많이, 많으면 1 에폭 |
| `max_length` | 512~1024 | 프롬프트 + 응답 합친 최대 길이 |
| `max_prompt_length` | 256~512 | 프롬프트만의 최대 길이 |

**beta 튜닝 가이드:**
- `beta = 0.05`: 공격적 학습, 참조 모델에서 많이 벗어남 (과적합 주의)
- `beta = 0.1`: 기본값, 대부분의 경우 적합
- `beta = 0.5`: 보수적 학습, 참조 모델에 가깝게 유지 (변화가 적을 수 있음)

---

## 3. GRPO (Group Relative Policy Optimization) 상세

### 3.1 GRPO란? — "여러 답변을 생성하고 그룹 내에서 상대 평가하는 것"

GRPO(Group Relative Policy Optimization, 그룹 상대 정책 최적화)는 **DeepSeekMath** 논문(2024)에서 처음 소개되고, **DeepSeek-R1**(2025)에서 대규모로 적용된 강화학습 기법이다.

핵심 아이디어: 하나의 질문에 대해 **여러 개의 답변(그룹)을 생성**한 뒤, 각 답변에 **보상 함수(reward function)**로 점수를 매기고, **그룹 내에서 상대적으로 비교**하여 좋은 전략을 강화하고 나쁜 전략을 약화시킨다.

**기존 PPO와의 핵심 차이:** PPO는 별도의 **가치 네트워크(critic/value network)**를 학습해야 하는데, GRPO는 이를 **그룹 내 평균/표준편차**로 대체하여 훨씬 효율적이다.

### 3.2 DeepSeek-R1에서 GRPO가 어떻게 사용되었는지

DeepSeek-R1의 학습 파이프라인은 4단계로 구성된다:

1. **사전 학습(Pre-training)**: DeepSeek-V3 기반 대규모 사전 학습
2. **Cold Start SFT**: 소량의 고품질 Chain-of-Thought 데이터로 초기 SFT
3. **추론 RL (GRPO)**: 수학/코딩 등 추론 데이터에 규칙 기반 보상으로 GRPO 학습
4. **최종 RL (RLVR + RLHF)**: 규칙 기반 보상(추론) + 신경 보상 모델(일반) 조합

**R1-Zero**: SFT 없이 순수 GRPO만으로도 추론 능력의 "aha moment"(자발적 사고 연쇄 생성)가 관찰됨. 이는 GRPO가 추론 능력을 유도하는 데 매우 효과적임을 보여줌.

### 3.3 GRPO와 DPO의 차이 (보상 함수 vs 선호도 데이터)

| 비교 항목 | DPO | GRPO |
|-----------|-----|------|
| **학습 데이터** | 선호도 쌍 (chosen vs rejected) | 프롬프트 + 보상 함수 |
| **데이터 수집** | 사람이 비교/선택 필요 (비용 높음) | 보상 함수만 설계하면 됨 (자동화 가능) |
| **적합한 태스크** | 주관적 품질 (톤, 스타일, 안전성) | 객관적 검증 가능한 태스크 (수학, 코딩) |
| **학습 방식** | 오프라인 (고정 데이터셋) | 온라인 (모델이 직접 생성하며 학습) |
| **보상 출처** | 암묵적 (선호도에서 유도) | 명시적 (보상 함수에서 직접 계산) |
| **강화학습 여부** | 아님 (경사하강법) | 맞음 (PPO 변형) |
| **추론 능력 강화** | 제한적 | 매우 효과적 |

### 3.4 보상 함수 설계 방법

GRPO의 핵심은 **보상 함수(reward function)** 설계이다. 태스크에 맞는 보상 함수를 작성해야 한다.

**수학 문제용 보상 함수 예시:**
```python
def correctness_reward(prompts, completions, answer, **kwargs):
    """정답 검증 보상: 정답이면 +5.0, 틀리면 0.0"""
    responses = [c["content"] for c in completions]
    extracted = [extract_answer(r) for r in responses]
    return [5.0 if guess == true_ans else 0.0
            for guess, true_ans in zip(extracted, answer)]

def format_reward(completions, **kwargs):
    """형식 보상: 올바른 XML 형식이면 +2.0"""
    scores = []
    for c in completions:
        response = c["content"]
        score = 0.0
        if "<think>" in response and "</think>" in response:
            score += 0.5
        if "<SOLUTION>" in response and "</SOLUTION>" in response:
            score += 0.5
        if response.count("<think>") == 1 and response.count("</think>") == 1:
            score += 0.5
        if response.count("<SOLUTION>") == 1 and response.count("</SOLUTION>") == 1:
            score += 0.5
        scores.append(score)
    return scores
```

**코드 문제용 보상 함수 예시:**
```python
def code_execution_reward(prompts, completions, test_cases, **kwargs):
    """코드 실행 테스트 보상"""
    scores = []
    for completion, tests in zip(completions, test_cases):
        code = extract_code(completion["content"])
        passed = 0
        for test in tests:
            try:
                exec(code + "\n" + test)  # 테스트 실행
                passed += 1
            except:
                pass
        scores.append(passed / len(tests) * 5.0)  # 통과 비율에 비례
    return scores
```

**보상 함수 설계 팁:**
- 보상은 **여러 기준의 합산**으로 구성 (정답 + 형식 + 길이 등)
- 긍정 보상(+)과 부정 보상(-)을 모두 활용
- 부분 점수(partial credit)를 주면 학습이 더 안정적
- 보상 차이가 충분히 커야 그룹 내 변별력 확보

### 3.5 GRPO의 학습 알고리즘 (직관적 설명)

GRPO 학습 과정을 단계별로 설명하면:

```
1. 질문 q를 하나 선택
2. 현재 모델(정책)로 G개의 답변을 생성 (예: G=8)
   → o_1, o_2, ..., o_8
3. 각 답변에 보상 함수를 적용하여 점수 부여
   → r_1, r_2, ..., r_8
4. 그룹 내 정규화로 어드밴티지(advantage) 계산
   → A_i = (r_i - mean(r)) / std(r)
   (평균보다 좋으면 양수, 나쁘면 음수)
5. 어드밴티지가 양수인 답변: 확률 높이기 (강화)
   어드밴티지가 음수인 답변: 확률 낮추기 (약화)
6. KL 페널티로 참조 모델에서 너무 멀어지지 않도록 제한
7. 반복!
```

**예시로 이해하기:**

| 답변 | 보상 | 평균=1.0일 때 어드밴티지 | 학습 방향 |
|------|------|----------------------|-----------|
| 답변 A: 정답+정확한 형식 | +4.0 | 높은 양수 | 강하게 강화! |
| 답변 B: 정답+부분 형식 | +1.0 | 0 근처 | 약간 강화 |
| 답변 C: 오답+잘못된 형식 | -2.0 | 높은 음수 | 강하게 약화! |

### 3.6 Unsloth에서 GRPO 훈련 코드

```python
from unsloth import FastLanguageModel
import re, torch

# 1. 모델 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-3B-Instruct",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# 2. LoRA 어댑터 추가
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

# 3. 시스템 프롬프트 & 데이터 준비
system_prompt = """You are a helpful assistant. For each question:
1. Think step by step inside <think>...</think> tags.
2. Give your final answer inside <SOLUTION>...</SOLUTION> tags."""

from datasets import load_dataset
dataset = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train")
dataset = dataset.map(lambda x: {
    "prompt": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": x["prompt"]},
    ],
    "answer": x["solution"],
})

# 4. 보상 함수 정의
match_format = re.compile(r"<SOLUTION>(.*?)</SOLUTION>", re.DOTALL)

def correctness_reward(prompts, completions, answer, **kwargs):
    responses = [c["content"] for c in completions]
    extracted = [
        m.group(1) if (m := match_format.search(r)) else None
        for r in responses
    ]
    return [5.0 if g and g.strip() == a.strip() else 0.0
            for g, a in zip(extracted, answer)]

def format_reward(completions, **kwargs):
    responses = [c["content"] for c in completions]
    scores = []
    for r in responses:
        score = 0.0
        score += 1.0 if "<think>" in r and "</think>" in r else -1.0
        score += 1.0 if "<SOLUTION>" in r and "</SOLUTION>" in r else -1.0
        scores.append(score)
    return scores

# 5. GRPO 트레이너 설정 및 학습
from trl import GRPOTrainer, GRPOConfig

trainer = GRPOTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    reward_funcs=[correctness_reward, format_reward],
    args=GRPOConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=8,          # 그룹 크기: 질문당 8개 답변 생성
        max_completion_length=512,  # 생성 최대 길이
        num_train_epochs=1,
        learning_rate=5e-6,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        output_dir="outputs-grpo",
        # GRPO 전용 파라미터
        beta=0.04,              # KL 페널티 계수
        loss_type="grpo",       # 또는 "dr_grpo", "dapo", "bnpo"
    ),
)

trainer.train()
model.save_lora("grpo_saved_lora")
```

### 3.7 GRPO의 장점 (추론 능력 강화, 수학/코딩에 적합)

| 장점 | 설명 |
|------|------|
| **추론 능력 강화** | Chain-of-Thought 추론을 자발적으로 학습 (DeepSeek-R1의 "aha moment") |
| **가치 네트워크 불필요** | PPO와 달리 별도 critic 모델 없이 그룹 통계로 대체 → 메모리/계산 절약 |
| **선호도 데이터 불필요** | 보상 함수만 설계하면 되므로 데이터 수집 비용이 낮음 |
| **검증 가능한 태스크에 최적** | 정답 확인이 가능한 수학, 코딩, 논리 문제에 특히 효과적 |
| **자동화 가능** | 코드 실행, 정답 비교 등으로 보상을 자동 생성 |
| **QLoRA 호환** | Unsloth 덕분에 소비자 GPU(5GB VRAM)에서도 가능 |

---

## 4. ORPO, KTO, SimPO 간략 비교

### 4.1 각 기법의 핵심 차이

| 기법 | 핵심 아이디어 | 참조 모델 필요? | 데이터 형식 |
|------|-------------|----------------|------------|
| **ORPO** (Odds Ratio Preference Optimization) | SFT와 선호도 학습을 **하나의 목적함수로 통합**. 확률 비(odds ratio)로 선호도를 직접 최적화 | 불필요 | (prompt, chosen, rejected) |
| **KTO** (Kahneman-Tversky Optimization) | **쌍이 아닌 개별 데이터**로 학습 가능. "이 답변은 좋다/나쁘다" 라벨만 있으면 됨 | 필요 | (prompt, response, good/bad) |
| **SimPO** (Simple Preference Optimization) | DPO에서 참조 모델을 제거하고, **길이 정규화 보상**과 **마진 타겟 보상**을 도입 | 불필요 | (prompt, chosen, rejected) |

### 4.2 언제 어떤 기법을 선택해야 하는지

| 상황 | 추천 기법 | 이유 |
|------|----------|------|
| 선호도 쌍 데이터가 있고, 안정적 학습 원할 때 | **DPO** | 가장 검증된 방법, 하이퍼파라미터 덜 민감 |
| SFT + 선호도를 한 번에 하고 싶을 때 | **ORPO** | 학습 단계 단축, 참조 모델 메모리 절약 |
| 쌍 데이터 수집이 어려운 경우 (좋다/나쁘다만 있을 때) | **KTO** | 비쌍(unpaired) 데이터 활용 가능 |
| DPO보다 빠르고 참조 모델 없이 학습하고 싶을 때 | **SimPO** | DPO보다 훈련 빠르고, 참조 모델 불필요로 메모리 절약 |
| 정답 검증이 가능한 추론 태스크 | **GRPO** | 수학/코딩 등에서 압도적 성능 |

---

## 5. 권장 파이프라인

### 5.1 도메인별 추천 조합

#### 의료/전문 도메인: SFT -> (DPO 선택)
```
SFT (의료 Q&A 데이터)
  ↓
[선택] DPO (더 안전하고 정확한 답변 선호도 학습)
```
- **이유**: 의료 분야는 정확성과 안전성이 핵심. SFT로 의료 지식을 주입하고, DPO로 안전하고 신뢰할 수 있는 답변 스타일을 학습
- **DPO가 필요한 경우**: "환자에게 직접 진단하지 않고 의사 상담을 권유하는" 등의 안전한 답변 패턴 학습

#### 코딩/수학: SFT -> GRPO
```
SFT (코드 생성 Q&A 데이터)
  ↓
GRPO (코드 실행 테스트 / 정답 검증 보상)
```
- **이유**: 코드는 실행해서 맞는지 틀린지 자동 검증 가능. GRPO의 보상 함수로 자동화된 평가가 가능
- **보상 함수**: 코드 컴파일 성공(+1), 테스트 통과(+3), 올바른 출력(+5)

#### 고객 지원/FAQ: SFT만으로 충분
```
SFT (고객 Q&A 데이터)
```
- **이유**: 답변 패턴이 비교적 정형화되어 있고, SFT만으로 충분한 품질 달성 가능
- **데이터가 충분하면(1K~10K)** SFT만으로 대부분의 고객 문의에 적절히 응답

### 5.2 각 단계의 데이터 요구량

| 단계 | 최소 데이터량 | 권장 데이터량 | 데이터 특징 |
|------|-------------|-------------|------------|
| **SFT** | 500~1,000개 | 1,000~10,000개 | instruction-output 쌍. 1K~10K이면 대부분 충분하며, 그 이상은 수확 체감 |
| **DPO** | 1,000개 | 5,000~50,000개 | (prompt, chosen, rejected) 쌍. 선호도 라벨링에 인간 비용 발생 |
| **GRPO** | 1,000~5,000개 | 10,000~100,000개 | 프롬프트만 있으면 됨 (답변은 모델이 생성). 보상 함수 설계가 핵심 |

### 5.3 각 단계의 예상 훈련 시간

**기준: 7B 모델, 4bit 양자화(QLoRA), A100 80GB GPU 1대**

| 단계 | 데이터 1K개 | 데이터 10K개 | 비고 |
|------|-----------|------------|------|
| **SFT** | 10~30분 | 1~3시간 | 단순한 순전파+역전파, 가장 빠름 |
| **DPO** | 20~40분 | 2~5시간 | 참조 모델 순전파가 추가되어 SFT보다 느림 |
| **GRPO** | 1~3시간 | 5~15시간 | 질문당 G개(8~16) 답변 생성이 필요하여 가장 느림 |

**소비자 GPU (RTX 3090/4090, 24GB)에서:**
- Unsloth 4bit 최적화 사용 시 위 시간의 약 1.5~2배
- GRPO는 `num_generations`을 4~8로 줄이면 시간/VRAM 절약

**Unsloth 최적화 효과:**
- 기존 대비 VRAM 최대 90% 절감 (예: 510GB → 54GB)
- QLoRA + LoRA 지원으로 소비자 GPU에서도 GRPO 가능
- 5GB VRAM에서도 GRPO 학습 가능 (소형 모델)

---

## 6. 초급자용 비유 모음

### SFT = "교과서 읽기"
> 학생에게 모범 답안이 담긴 교과서를 주고 "이렇게 답하면 돼"라고 알려주는 것.
> 학생은 정답의 패턴과 스타일을 익히지만, "왜 이 답이 좋은지"는 깊이 이해하지 못한다.

### DPO = "선생님이 A와 B 답안 중 A가 더 낫다고 알려주는 것"
> 시험이 끝나고 선생님이 학생에게 두 답안을 보여주며 "A가 B보다 낫다"고 설명해주는 것.
> 학생은 반복적으로 비교를 통해 "좋은 답변의 기준"을 체화한다.
> 하지만 새로운 답변을 직접 써보고 평가하는 경험은 부족하다.

### GRPO = "스스로 여러 답을 써보고 채점하여 좋은 전략을 찾는 것"
> 학생이 같은 문제에 대해 여러 답안을 직접 작성하고, 채점표(보상 함수)로 각 답안의 점수를 확인한 뒤,
> 높은 점수를 받은 답안의 전략을 강화하고 낮은 점수의 전략은 줄이는 것.
> 가장 능동적인 학습 방법이며, 특히 "정답이 명확한" 문제에서 효과적이다.

### 전체 파이프라인 비유

```
1단계 (SFT):    교과서 공부     → "이렇게 답하는 거야" (기본기 습득)
2단계 (DPO):    비교 학습       → "이 답이 저 답보다 나아" (안목 기르기)
3단계 (GRPO):   자기주도 연습   → "직접 풀어보고 채점하자" (실력 향상)
```

---

## 출처

- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023)
- Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (2024)
- DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025)
- Hong et al., "ORPO: Monolithic Preference Optimization without Reference Model" (2024)
- Ethayarajh et al., "KTO: Model Alignment as Prospect Theoretic Optimization" (2024)
- Meng et al., "SimPO: Simple Preference Optimization with a Reference-Free Reward" (2024)
- Unsloth AI 공식 문서: https://unsloth.ai/docs/
- HuggingFace TRL 문서: https://huggingface.co/docs/trl/
- Cameron R. Wolfe, "Direct Preference Optimization (DPO)" (2025): https://cameronrwolfe.substack.com/p/direct-preference-optimization
- Cameron R. Wolfe, "Group Relative Policy Optimization (GRPO)" (2025): https://cameronrwolfe.substack.com/p/grpo
- DataCamp, "What is GRPO?" (2025): https://www.datacamp.com/blog/what-is-grpo-group-relative-policy-optimization
- Tyler Romero, "Direct Preference Optimization Explained In-depth" (2024): https://www.tylerromero.com/posts/2024-04-dpo/
