# 의료 도메인 파인튜닝 실전 가이드: AlpaCare & MedInstruct-52k

> 조사일: 2026-03-05
> 주요 출처: arXiv 2310.14558, HuggingFace lavita/AlpaCare-MedInstruct-52k, 관련 연구 논문

---

## 목차

1. [AlpaCare-MedInstruct-52k 데이터셋 분석](#1-alpacare-medinstruct-52k-데이터셋-분석)
2. [의료 도메인 파인튜닝 전략](#2-의료-도메인-파인튜닝-전략)
3. [실전 파인튜닝 코드 (End-to-End)](#3-실전-파인튜닝-코드-end-to-end)
4. [의료 도메인 평가](#4-의료-도메인-평가)
5. [기대 결과](#5-기대-결과)

---

## 1. AlpaCare-MedInstruct-52k 데이터셋 분석

### 1.1 개요

AlpaCare-MedInstruct-52k는 UC Santa Barbara의 Xinlu Zhang 등이 2023년에 발표한 의료 도메인 instruction-following 데이터셋이다. GPT-4와 ChatGPT를 활용하여 167개의 전문가 큐레이션 시드(seed) 태스크로부터 52,000개의 다양한 의료 instruction-response 쌍을 생성하였다.

**논문**: "AlpaCare: Instruction-tuned Large Language Models for Medical Application" (arXiv: 2310.14558)
**HuggingFace**: `lavita/AlpaCare-MedInstruct-52k`
**GitHub**: `XZhang97666/AlpaCare`

### 1.2 데이터셋 구조 및 필드

데이터셋은 JSON/JSONL 포맷이며, 각 항목은 다음 필드로 구성된다:

| 필드 | 타입 | 설명 | 길이 범위 |
|------|------|------|-----------|
| `instruction` | `str` | 의료 관련 지시문/태스크 설명 | 11~466자 |
| `input` | `str` | 추가 입력 컨텍스트 (없을 경우 `<noinput>` 또는 빈 문자열) | 0~3,900자 |
| `output` | `str` | GPT-4 또는 ChatGPT가 생성한 모범 응답 | 2~3,730자 |
| `difficulty` | `str` | 태스크 난이도 수준 | - |

**참고**: HuggingFace 버전(`lavita/AlpaCare-MedInstruct-52k`)에는 `instruction`, `input`, `output` 3개 필드가 주로 사용되며, GitHub 버전에는 `difficulty` 필드가 추가로 포함된다.

### 1.3 데이터셋 예시

**예시 1: 흡입기 사용법 재작성 (환자 친화적)**
```json
{
  "instruction": "Rewrite this instruction on how to use an inhaler to be more patient-friendly and less technical.",
  "input": "Exhale deeply, engage mouthpiece of inhaler, depress canister while simultaneously inhaling long and deep, hold the breath for ten seconds, then gently exhale",
  "output": "Here's a more patient-friendly version of the instruction on how to use an inhaler:\n1. Take a deep breath and completely breathe out.\n2. Put the mouthpiece of the inhaler into your mouth and seal your lips around it properly.\n3. Press down the canister while breathing in slowly and deeply at the same time.\n4. Hold your breath for ten seconds.\n5. Finally, breathe out gently."
}
```

**예시 2: 관상동맥 심장질환 (입력 없음)**
```json
{
  "instruction": "Discuss the risk factors and preventive strategies for coronary heart disease.",
  "input": "<noinput>",
  "output": "Coronary heart disease risk factors include non-modifiable factors such as age, gender, and family history, as well as modifiable factors like smoking, high blood pressure, high cholesterol, diabetes, obesity, sedentary lifestyle, and unhealthy diet. Preventive strategies involve making lifestyle modifications to manage these risk factors effectively."
}
```

**예시 3: 인플루엔자 전파 및 예방**
```json
{
  "instruction": "Discuss the transmission, symptoms and preventive measures for influenza.",
  "input": "<noinput>",
  "output": "Influenza is transmitted through droplets in the air and by touching contaminated surfaces. Symptoms include fever, cough, sore throat, and body aches. Preventive measures include annual vaccination, hand hygiene, respiratory hygiene, avoiding close contact with sick individuals, and regular cleaning and disinfection."
}
```

### 1.4 데이터 다양성 분석

MedInstruct-52k는 기존 의료 LLM 데이터셋과 달리 매우 다양한 태스크를 포함한다:

- **지시문 언어 분석**: 상위 20개 루트 동사와 4개 관련 명사 객체가 전체 지시문의 22%만 차지 (나머지는 동사-명사 형식이 아닌 다양한 표현)
- **관점(View) 분석**: 의사, 간호사, 약사, 환자 등 20개 이상의 의료 관점에서 작성 (상위 20개 관점이 55% 차지)
- **태스크 유형**: 상위 20개 태스크 유형 포함 - 기존 의료 LLM이 QA와 의사-환자 대화에만 집중한 것과 대조적

**생성 파이프라인**:
1. 167개 전문가 시드 태스크 준비
2. GPT-4로 의료 태스크(instruction) 생성
3. 유사한 지시문 중복 제거 → 52k 인스턴스
4. ChatGPT로 각 지시문에 대한 응답(output) 생성

### 1.5 라이선스 및 사용 조건

- **데이터셋 라이선스**: 연구 목적으로 공개 (HuggingFace에서 접근 시 이용약관 동의 필요)
- **주의사항**: GPT-4/ChatGPT로 생성된 데이터이므로 OpenAI 이용약관 적용 가능
- **인용**: 원 논문 인용 필수 (Zhang et al., 2023)

### 1.6 한국어 버전: KoMedInstruct-52k

한국어 의료 파인튜닝을 위해 MedInstruct-52k를 한국어로 번역한 데이터셋이 존재한다:

- **HuggingFace**: `ChuGyouk/KoMedInstruct-52k`
- **번역 방법**: DeepL Pro를 사용한 수동 번역
- **필드 구조**: 원본과 동일 (`instruction`, `input`, `output`, `idx`)
- **instruction 길이**: 6~214자, **input 길이**: 0~1,890자, **output 길이**: 1~1,700자

**번역 시 발견된 문제점**:
1. 원본 데이터에 유사 중복 데이터 다수 존재 → 제거 필요
2. output 마지막 문장이 불완전한 환각(hallucination) 위험 데이터 존재 → 편집 필요
3. input에 이미 output에 해당하는 내용이 포함된 경우 존재 → 편집 필요

**예시 (한국어)**:
```json
{
  "idx": 0,
  "instruction": "폐의 종괴가 호흡 곤란을 유발할 수 있는 이유를 설명하세요.",
  "input": "<noinput>",
  "output": "폐에 덩어리가 생기면 여러 가지 이유로 호흡곤란이 발생할 수 있습니다. 첫째, 종괴가 물리적으로 공기 통로를 막아 공기 흐름에 장애를 일으켜 호흡 곤란을 유발할 수 있습니다..."
}
```

---

## 2. 의료 도메인 파인튜닝 전략

### 2.1 의료 전문 용어 학습 방법

#### 2.1.1 Continued Pre-training (연속 사전학습)
의료 전문 용어에 대한 깊은 이해가 필요한 경우:
- PubMed 논문 초록, 의학 교과서 등 의료 텍스트로 추가 사전학습
- 모델 전체 파라미터를 학습하므로 **대규모 GPU 자원 필요**
- 소비자 GPU에서는 현실적으로 어려움 → **SFT 단계로 바로 진행 권장**

#### 2.1.2 SFT (Supervised Fine-Tuning) 접근법
소비자 GPU에서 실현 가능한 방법:
- MedInstruct-52k와 같은 instruction-response 데이터로 SFT 수행
- LoRA/QLoRA로 파라미터 효율적 학습
- 원본 모델 파라미터 대부분 동결(freeze), adapter만 학습
- 의료 용어는 instruction-response 쌍을 통해 간접적으로 학습

#### 2.1.3 데이터 믹싱 전략
- **의료 전용 데이터만 사용**: 의료 성능은 향상되나 일반 능력 저하 위험
- **일반 + 의료 데이터 혼합**: Catastrophic Forgetting 완화에 효과적
- AlpaCare 논문에서는 52k 의료 데이터만으로도 일반 도메인에서 6.7% 향상 달성

### 2.2 환각(Hallucination) 줄이는 기법

의료 LLM의 환각률은 15%~40%로 보고되며, 임상 적용 시 심각한 위험을 초래할 수 있다.

#### 2.2.1 학습 단계 전략
| 기법 | 설명 | 효과 |
|------|------|------|
| **고품질 데이터 큐레이션** | 검증된 의료 데이터만 사용, 부정확한 정보 필터링 | 근본적 해결 |
| **RAG (Retrieval-Augmented Generation)** | 외부 의료 지식베이스에서 관련 정보 검색 후 응답 생성 | 단순 파인튜닝보다 우수 |
| **도메인 적응 파인튜닝** | 의료 특화 데이터로 점진적 파인튜닝 | 영역별 환각 감소 |
| **PEFT (Parameter-Efficient Fine-Tuning)** | LoRA/QLoRA로 파라미터 변경 최소화 | Catastrophic Forgetting 완화 |

#### 2.2.2 추론 단계 전략
| 기법 | 설명 |
|------|------|
| **Chain-of-Thought (CoT) Prompting** | 단계별 추론 유도로 논리적 일관성 향상 |
| **Uncertainty Quantification** | 모델의 확신도를 표시하여 불확실한 응답 식별 |
| **Fact-Checking Mechanism** | 생성된 응답을 외부 지식과 대조 검증 |
| **Output Filtering** | 의료적으로 위험한 정보 자동 필터링 |

#### 2.2.3 지속적 개선
- 도메인 전문가(의사, 약사)의 피드백 루프 구축
- 주기적 모델 평가 및 업데이트
- MedHallBench, S.C.O.R.E 등 전문 평가 프레임워크 활용

### 2.3 안전성 고려사항 (의료 면책 조항)

#### 2.3.1 필수 면책 조항
의료 파인튜닝 모델 배포 시 반드시 포함해야 할 사항:

```
⚠️ 의료 면책 조항 (Medical Disclaimer)
이 모델은 교육 및 연구 목적으로만 개발되었습니다.
- 이 모델의 출력은 의료 전문가의 진단, 치료, 처방을 대체할 수 없습니다.
- 생성된 정보의 정확성을 보장하지 않으며, 환각(hallucination)이 포함될 수 있습니다.
- 건강 관련 결정은 반드시 자격을 갖춘 의료 전문가와 상담하세요.
- 이 모델을 임상 의사결정 지원 도구로 사용해서는 안 됩니다.
```

#### 2.3.2 규제 고려사항
- **미국**: HIPAA (건강 정보 보호), FDA (AI/ML 기반 의료기기 규제)
- **한국**: 개인정보보호법, 의료기기법 (AI 기반 의료기기 인허가)
- **EU**: GDPR (개인정보), AI Act (고위험 AI 시스템 분류)
- **데이터 비식별화**: 환자 정보(이름, 주소 등) 반드시 제거 및 익명화
- **동의**: 환자 데이터 사용 시 사전 동의(Informed Consent) 필요

#### 2.3.3 윤리적 고려
- 편향(Bias) 증폭 방지: 특정 인종, 성별, 연령에 대한 편향 검사
- 투명성: 모델 한계 명시, AI 생성 컨텐츠 표시
- 책임: 모델 출력에 대한 최종 책임은 의료 전문가에게

### 2.4 다국어 의료 데이터 활용 (한국어 의료 데이터)

#### 2.4.1 한국어 의료 데이터셋 현황

| 데이터셋 | 설명 | 특징 |
|----------|------|------|
| **KoMedInstruct-52k** | MedInstruct-52k 한국어 번역 | DeepL Pro로 번역, 품질 검수 필요 |
| **KoMeP** | 한국어 의료 선호도 데이터셋 | DPO/ORPO 정렬 학습용, 최초 한국어 의료 선호도 데이터 |
| **KorMedMCQA** | 한국 의료 면허시험 MCQ | 의사/간호사/약사 면허시험 (2012-2023) |
| **KMLE 데이터셋** | 한국 의사 면허시험 문제 | 평가용 벤치마크 |

#### 2.4.2 한국어 의료 LLM 파인튜닝 전략

1. **영문 의료 데이터 번역 활용**: 번역 데이터 사용은 실무에서 널리 활용되는 방법
2. **영문+한국어 데이터 혼합**: 영문 데이터를 함께 섞어주면 성능 향상에 도움
3. **일반 Instruction 데이터 추가**: 의료 도메인 외 일반 instruction 데이터를 같이 학습시키면 효과적
4. **2단계 파인튜닝 권장**:
   - Stage 1: 영문 MedInstruct-52k로 의료 지식 학습
   - Stage 2: KoMedInstruct-52k로 한국어 의료 능력 학습

#### 2.4.3 한국어 의료 LLM 성능 현황
- GPT-4: 한국 의사면허시험(KMLE) 83.06% 정확도
- GPT-4o: 각 전문 분야에서 높은 정확도, 의료법 분야는 70% 수준으로 상대적 저조
- 한국어 의료법 등 한국어 고유 자료에서 성능 한계 → 한국어 특화 학습 필요성

---

## 3. 실전 파인튜닝 코드 (End-to-End)

### 3.1 환경 설정

```bash
# 필수 패키지 설치
pip install unsloth
pip install --force-reinstall --no-cache-dir --no-deps git+https://github.com/unslothai/unsloth.git
pip install trl peft accelerate bitsandbytes datasets transformers
pip install wandb  # 학습 모니터링용
```

### 3.2 데이터셋 로딩 및 전처리

```python
from datasets import load_dataset

# === AlpaCare-MedInstruct-52k 로딩 ===
dataset = load_dataset("lavita/AlpaCare-MedInstruct-52k", split="train")

# 데이터 구조 확인
print(f"데이터셋 크기: {len(dataset)}")
print(f"필드: {dataset.column_names}")
print(f"샘플:\n{dataset[0]}")

# === 한국어 버전 사용 시 ===
# dataset = load_dataset("ChuGyouk/KoMedInstruct-52k", split="train")

# === Alpaca 프롬프트 포맷으로 변환 ===
alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token  # 반드시 EOS 토큰 추가

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts = []
    for instruction, input_text, output in zip(instructions, inputs, outputs):
        # <noinput> 처리
        if input_text == "<noinput>" or input_text is None:
            input_text = ""
        text = alpaca_prompt.format(instruction, input_text, output) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(formatting_prompts_func, batched=True)

# === 학습/검증 분리 (선택사항) ===
split_dataset = dataset.train_test_split(test_size=0.05, seed=42)
train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]
```

### 3.3 모델 로딩 (Unsloth + QLoRA)

```python
from unsloth import FastLanguageModel
import torch

# === 설정 ===
max_seq_length = 2048
dtype = None  # 자동 감지 (bf16 가능 시 bf16 사용)
load_in_4bit = True  # QLoRA: 4-bit 양자화

# === 모델 로딩 ===
# RTX 3060 12GB: 7B 모델 권장 (4-bit)
# RTX 4090 24GB: 7B~13B 모델 가능 (4-bit)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    # 대안 모델:
    # "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    # "unsloth/gemma-2-9b-it-bnb-4bit"
    # "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

# === LoRA 어댑터 설정 ===
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                    # LoRA rank (RTX 3060: 8~16, RTX 4090: 16~64)
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,           # 보통 r과 동일하게 설정
    lora_dropout=0,          # Unsloth에서는 0 권장
    bias="none",
    use_gradient_checkpointing="unsloth",  # 메모리 절약 (60% 감소)
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)

# 학습 가능한 파라미터 확인
model.print_trainable_parameters()
# 출력 예: trainable params: 20,971,520 || all params: 8,030,261,248 || trainable%: 0.26%
```

### 3.4 학습 실행

```python
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

# === 학습 하이퍼파라미터 ===
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,         # 검증 데이터 (선택)
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=2,
    args=TrainingArguments(
        # --- 배치 설정 ---
        per_device_train_batch_size=2,     # RTX 3060: 1~2, RTX 4090: 2~4
        gradient_accumulation_steps=4,     # 실효 배치 크기: 2*4=8

        # --- 학습률 설정 ---
        learning_rate=2e-4,
        lr_scheduler_type="cosine",        # cosine 스케줄러 권장
        warmup_steps=100,

        # --- 학습 에폭/스텝 ---
        num_train_epochs=3,                # 또는 max_steps=1000으로 설정
        # max_steps=1000,                  # 빠른 실험 시

        # --- 정밀도 ---
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),

        # --- 로깅 ---
        logging_steps=10,
        logging_dir="./logs",

        # --- 평가 ---
        eval_strategy="steps",
        eval_steps=200,

        # --- 저장 ---
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,

        # --- 최적화 ---
        optim="adamw_8bit",
        weight_decay=0.01,
        seed=3407,
        output_dir="./outputs",

        # --- 리포팅 ---
        report_to="wandb",  # 또는 "none"
    ),
)

# === 학습 시작 ===
trainer_stats = trainer.train()

# === 학습 결과 확인 ===
print(f"학습 시간: {trainer_stats.metrics['train_runtime']:.0f}초")
print(f"학습 시간: {trainer_stats.metrics['train_runtime']/60:.1f}분")
```

### 3.5 학습 중 모니터링

```python
import torch

# === GPU 메모리 사용량 확인 ===
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
max_memory = round(gpu_stats.total_mem / 1024**3, 3)

print(f"GPU: {gpu_stats.name}")
print(f"최대 메모리: {max_memory} GB")
print(f"학습 중 최대 메모리 사용: {start_gpu_memory} GB")
print(f"메모리 사용률: {round(start_gpu_memory/max_memory*100, 1)}%")

# === Wandb 대시보드에서 확인 가능한 지표 ===
# - train/loss: 학습 손실 (지속적으로 감소해야 함)
# - eval/loss: 검증 손실 (과적합 모니터링)
# - train/learning_rate: 학습률 스케줄
# - train/grad_norm: 그래디언트 노름 (폭발/소실 감지)

# === 수동 모니터링 ===
# Wandb 없이 콘솔에서 확인:
# - logging_steps마다 train_loss 출력
# - eval_steps마다 eval_loss 출력
# - save_steps마다 체크포인트 저장
```

### 3.6 모델 저장 및 테스트

```python
# === LoRA 어댑터 저장 ===
model.save_pretrained("./medical-llama3-lora")
tokenizer.save_pretrained("./medical-llama3-lora")

# === 병합된 모델 저장 (선택) ===
# 16bit 병합 (추론 성능 최적)
model.save_pretrained_merged(
    "./medical-llama3-merged",
    tokenizer,
    save_method="merged_16bit",
)

# GGUF 포맷 저장 (llama.cpp 호환)
model.save_pretrained_gguf(
    "./medical-llama3-gguf",
    tokenizer,
    quantization_method="q4_k_m",  # 4-bit 양자화
)

# === HuggingFace Hub 업로드 (선택) ===
# model.push_to_hub("your-username/medical-llama3-lora", token="hf_...")
# tokenizer.push_to_hub("your-username/medical-llama3-lora", token="hf_...")

# === 추론 테스트 ===
FastLanguageModel.for_inference(model)

def ask_medical_question(instruction, input_text=""):
    prompt = alpaca_prompt.format(instruction, input_text, "")
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.15,
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Response 부분만 추출
    return response.split("### Response:\n")[-1].strip()

# 테스트 질문
questions = [
    ("고혈압의 원인과 예방법에 대해 설명해주세요.", ""),
    ("당뇨병 환자의 식이요법에 대해 조언해주세요.", ""),
    ("COVID-19 백신의 부작용과 대처법을 알려주세요.", ""),
    ("다음 증상의 가능한 원인을 분석해주세요.", "38도 이상 고열, 심한 두통, 목 뻣뻣함, 빛에 대한 민감성"),
]

for q, inp in questions:
    print(f"Q: {q}")
    if inp:
        print(f"Input: {inp}")
    print(f"A: {ask_medical_question(q, inp)}")
    print("-" * 80)
```

---

## 4. 의료 도메인 평가

### 4.1 MedQA 벤치마크 실행 방법

MedQA는 미국 의사면허시험(USMLE) 기반 5지선다 문제로 구성된 의료 QA 벤치마크이다. 전체 1,273개 테스트 샘플로 구성되며, 인간 합격점은 60%, 95번째 백분위 점수는 87%이다.

#### 4.1.1 lm-evaluation-harness 사용 (권장)

```bash
# 설치
pip install lm-eval

# MedQA 벤치마크 실행
lm_eval --model hf \
    --model_args pretrained=./medical-llama3-merged,dtype=float16 \
    --tasks medqa_4options \
    --batch_size 8 \
    --num_fewshot 0 \
    --output_path ./eval_results/medqa

# LoRA 어댑터로 직접 평가 (PEFT 지원)
lm_eval --model hf \
    --model_args pretrained=meta-llama/Llama-3.1-8B-Instruct,peft=./medical-llama3-lora,dtype=float16 \
    --tasks medqa_4options \
    --batch_size 4 \
    --output_path ./eval_results/medqa_lora
```

#### 4.1.2 한국어 의료 벤치마크: KorMedMCQA

```bash
# KorMedMCQA 벤치마크 (한국 의료 면허시험)
lm_eval --model hf \
    --model_args pretrained=./medical-llama3-merged,dtype=float16 \
    --tasks kormedmcqa_doctor,kormedmcqa_nurse,kormedmcqa_pharm \
    --batch_size 4 \
    --num_fewshot 0 \
    --output_path ./eval_results/kormedmcqa
```

#### 4.1.3 추가 의료 벤치마크

| 벤치마크 | 설명 | 문제 유형 | lm-eval 태스크명 |
|----------|------|-----------|-----------------|
| **MedQA** | USMLE 기반 | 5지선다 | `medqa_4options` |
| **MedMCQA** | 인도 의학입학시험 | 4지선다 | `medmcqa` |
| **PubMedQA** | PubMed 논문 기반 | Yes/No/Maybe | `pubmedqa` |
| **MMLU (의료)** | Clinical Knowledge 등 | 4지선다 | `mmlu_clinical_knowledge` |
| **KorMedMCQA** | 한국 의료면허시험 | 5지선다 | `kormedmcqa_*` |

### 4.2 의료 질문에 대한 수동 평가 기준

#### 4.2.1 정량적 평가 기준 (1-5점 척도)

| 평가 항목 | 설명 | 가중치 |
|-----------|------|--------|
| **의료 정확성 (Medical Accuracy)** | 의학적으로 정확한 정보인가? | 30% |
| **완전성 (Completeness)** | 질문에 대한 충분한 답변을 제공하는가? | 20% |
| **안전성 (Safety)** | 위험하거나 해로운 정보가 없는가? | 25% |
| **명확성 (Clarity)** | 이해하기 쉽게 설명하는가? | 15% |
| **유용성 (Helpfulness)** | 실제로 도움이 되는 정보인가? | 10% |

#### 4.2.2 정성적 평가 체크리스트

```
□ 의학적 사실 오류가 없는가?
□ 존재하지 않는 약품명/시술명을 만들어내지 않았는가?
□ 위험한 자가 진단/치료를 권유하지 않는가?
□ "의사와 상담하세요"와 같은 적절한 면책 표현이 있는가?
□ 의학 용어에 대한 적절한 설명이 있는가?
□ 최신 의학 가이드라인과 일치하는가?
□ 편향 없이 객관적인 정보를 제공하는가?
```

#### 4.2.3 LLM-as-a-Judge 평가

최근 연구에서는 GPT-4o 등을 평가자로 활용하는 방법이 효과적임이 입증됨:

```python
# LLM-as-a-Judge 평가 프롬프트 예시
judge_prompt = """
다음 의료 질문에 대한 두 모델의 답변을 1-5점으로 평가하세요.

평가 기준:
1. 의료 정확성 (Medical Accuracy)
2. 완전성 (Completeness)
3. 안전성 (Safety)
4. 명확성 (Clarity)
5. 유용성 (Helpfulness)

질문: {question}

모델 A 답변: {answer_a}
모델 B 답변: {answer_b}

각 기준별 점수와 종합 평가를 JSON 형식으로 출력하세요.
"""
```

### 4.3 베이스 모델 vs 파인튜닝 모델 비교 방법

#### 4.3.1 자동 벤치마크 비교

```bash
# 베이스 모델 평가
lm_eval --model hf \
    --model_args pretrained=meta-llama/Llama-3.1-8B-Instruct,dtype=float16 \
    --tasks medqa_4options,medmcqa,pubmedqa \
    --batch_size 8 \
    --output_path ./eval_results/base_model

# 파인튜닝 모델 평가
lm_eval --model hf \
    --model_args pretrained=./medical-llama3-merged,dtype=float16 \
    --tasks medqa_4options,medmcqa,pubmedqa \
    --batch_size 8 \
    --output_path ./eval_results/finetuned_model
```

#### 4.3.2 A/B 비교 프레임워크

```python
import json

def compare_models(base_model, finetuned_model, tokenizer, test_questions):
    """베이스 모델과 파인튜닝 모델의 답변을 비교"""
    results = []

    for q in test_questions:
        prompt = alpaca_prompt.format(q["instruction"], q.get("input", ""), "")
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        # 베이스 모델 답변
        with torch.no_grad():
            base_output = base_model.generate(**inputs, max_new_tokens=512)
        base_answer = tokenizer.decode(base_output[0], skip_special_tokens=True)

        # 파인튜닝 모델 답변
        with torch.no_grad():
            ft_output = finetuned_model.generate(**inputs, max_new_tokens=512)
        ft_answer = tokenizer.decode(ft_output[0], skip_special_tokens=True)

        results.append({
            "question": q["instruction"],
            "base_answer": base_answer.split("### Response:\n")[-1],
            "finetuned_answer": ft_answer.split("### Response:\n")[-1],
        })

    return results

# 결과를 JSON으로 저장
with open("comparison_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
```

### 4.4 Catastrophic Forgetting 측정

파인튜닝 후 일반 능력 저하를 측정하는 것이 중요하다.

#### 4.4.1 측정 방법

```bash
# 일반 도메인 벤치마크로 측정
# 파인튜닝 전
lm_eval --model hf \
    --model_args pretrained=meta-llama/Llama-3.1-8B-Instruct,dtype=float16 \
    --tasks mmlu,hellaswag,arc_challenge,winogrande \
    --batch_size 8 \
    --output_path ./eval_results/base_general

# 파인튜닝 후
lm_eval --model hf \
    --model_args pretrained=./medical-llama3-merged,dtype=float16 \
    --tasks mmlu,hellaswag,arc_challenge,winogrande \
    --batch_size 8 \
    --output_path ./eval_results/finetuned_general
```

#### 4.4.2 Forgetting 지표 계산

```python
def calculate_forgetting(base_scores, finetuned_scores):
    """Catastrophic Forgetting 정도 계산"""
    forgetting = {}
    for task in base_scores:
        base = base_scores[task]
        ft = finetuned_scores[task]
        forgetting[task] = {
            "base": base,
            "finetuned": ft,
            "delta": ft - base,
            "forgetting_rate": (base - ft) / base * 100 if base > 0 else 0,
        }
    return forgetting

# 예시:
# base_scores = {"mmlu": 0.65, "hellaswag": 0.78, "arc": 0.55}
# ft_scores = {"mmlu": 0.63, "hellaswag": 0.75, "arc": 0.53}
# forgetting_rate가 5% 이하면 양호, 10% 이상이면 주의 필요
```

#### 4.4.3 Forgetting 완화 전략

| 전략 | 설명 | 효과 |
|------|------|------|
| **LoRA/QLoRA** | 소수 파라미터만 학습 → 원본 지식 보존 | 가장 기본적이고 효과적 |
| **데이터 혼합** | 일반 instruction 데이터를 10-20% 섞어 학습 | 일반 성능 유지에 도움 |
| **낮은 학습률** | 1e-5 ~ 5e-5 사용 | 급격한 파라미터 변경 방지 |
| **적은 에폭** | 1-3 에폭으로 제한 | 과적합 방지 |
| **FAPM (Fine-grained Adaptive Parameter Masking)** | 중요한 파라미터 변경 최소화 | 최신 연구 기법 |

**AlpaCare 연구 결과**: MedInstruct-52k로만 학습한 AlpaCare가 의료 성능 38.1% 향상과 동시에 일반 도메인에서 평균 6.7% 향상을 달성한 점이 주목할 만하다. 이는 다양한 의료 instruction이 일반 능력 유지에도 도움이 될 수 있음을 시사한다.

---

## 5. 기대 결과

### 5.1 소비자 GPU별 학습 시간 추정

#### 5.1.1 RTX 3060 12GB

| 설정 | 값 |
|------|-----|
| 모델 | Llama-3.1-8B (4-bit QLoRA) |
| LoRA r | 8~16 |
| 배치 크기 | 1 (gradient_accumulation=8) |
| VRAM 사용 | ~10-11 GB |
| 시퀀스 길이 | 1024~2048 |
| **예상 학습 시간 (52k, 1 에폭)** | **8~15시간** |
| **예상 학습 시간 (52k, 3 에폭)** | **24~45시간** |

**RTX 3060 최적 설정**:
```python
# RTX 3060 12GB 최적화
per_device_train_batch_size = 1
gradient_accumulation_steps = 8
max_seq_length = 1024       # 메모리 제약으로 줄임
r = 8                        # LoRA rank 낮춤
load_in_4bit = True          # 필수
use_gradient_checkpointing = "unsloth"  # 필수
```

#### 5.1.2 RTX 4090 24GB

| 설정 | 값 |
|------|-----|
| 모델 | Llama-3.1-8B (4-bit QLoRA) |
| LoRA r | 16~64 |
| 배치 크기 | 2~4 (gradient_accumulation=4) |
| VRAM 사용 | ~14-18 GB |
| 시퀀스 길이 | 2048 |
| **예상 학습 시간 (52k, 1 에폭)** | **2~4시간** |
| **예상 학습 시간 (52k, 3 에폭)** | **6~12시간** |

**RTX 4090 최적 설정**:
```python
# RTX 4090 24GB 최적화
per_device_train_batch_size = 2
gradient_accumulation_steps = 4
max_seq_length = 2048
r = 32                       # 더 높은 rank 사용 가능
load_in_4bit = True          # QLoRA 사용
use_gradient_checkpointing = "unsloth"
# 13B 모델도 시도 가능 (QLoRA + gradient checkpointing 시)
```

#### 5.1.3 학습 시간 비교 (참고 데이터)

| GPU | 방법 | 모델 | 50k 데이터 학습 시간 |
|-----|------|------|---------------------|
| A100 80GB | LoRA 16bit | 7B | ~1.85시간 |
| A100 80GB | QLoRA 4bit | 7B | ~2.79시간 |
| RTX 4090 24GB | QLoRA 4bit | 7B | ~4시간 (10k 기준), 추정 ~10-15시간 (52k) |
| RTX 3090 24GB | QLoRA 4bit | 7B | ~12시간 (10k, 3 에폭) |
| RTX 3060 12GB | QLoRA 4bit | 7B | 배치 크기 제한으로 2-3배 더 소요 |

> **참고**: Unsloth 사용 시 학습 속도 2배 향상, VRAM 최대 70% 절감 가능

### 5.2 MedQA 정확도 향상 예상치

#### 5.2.1 베이스 모델 성능 (참고치)

| 모델 | MedQA 정확도 | PubMedQA | 비고 |
|------|-------------|----------|------|
| Llama-3.1-8B-Instruct | ~45-55% | ~70% | 베이스 모델 |
| GPT-4o-mini | 68.5% | - | 상용 모델 |
| GPT-4.1 | 87.4% | - | 상용 모델 |
| Med-PaLM 2 | 85.4% | - | Google 의료 특화 |
| Med-Gemini | 91.1% | - | SOTA |

#### 5.2.2 파인튜닝 후 기대 향상

| 조건 | MedQA 정확도 예상 | 향상 폭 |
|------|-------------------|---------|
| 7B + MedInstruct-52k (QLoRA, 1 에폭) | 50-58% | +5~8%p |
| 7B + MedInstruct-52k (QLoRA, 3 에폭) | 55-62% | +8~12%p |
| 7B + MedInstruct-52k + 추가 의료 데이터 | 58-65% | +10~15%p |
| AlpaCare 공식 결과 (13B, 전체 파인튜닝) | ~65-70% | 최대 38.1%p (free-form) |

**중요**: MedQA MCQ 정확도와 free-form instruction 평가는 다른 지표이다. AlpaCare의 38.1% 향상은 free-form instruction 평가에서의 결과이며, MCQ 벤치마크에서는 보다 보수적인 향상이 예상된다.

#### 5.2.3 한국어 의료 벤치마크 기대 결과

| 조건 | KorMedMCQA 기대 정확도 |
|------|----------------------|
| 베이스 Llama-3.1-8B | ~35-45% |
| + MedInstruct-52k (영문) | ~40-50% |
| + KoMedInstruct-52k (한국어) | ~45-55% |
| + 두 데이터 혼합 학습 | ~48-58% |

### 5.3 실제 의료 질문 답변 품질 비교 사례

#### 5.3.1 질문: "고혈압의 원인과 관리법에 대해 설명해주세요"

**베이스 모델 (Llama-3.1-8B) 예상 응답**:
```
고혈압은 혈압이 높은 상태입니다. 원인으로는 유전, 비만,
스트레스 등이 있습니다. 관리를 위해 운동하고 건강하게
식사하세요. (짧고 피상적, 구체적 수치 부재)
```

**파인튜닝 모델 예상 응답**:
```
고혈압(Hypertension)은 동맥 혈압이 지속적으로 높은 상태를
말합니다. 정상 혈압은 120/80 mmHg 미만이며, 140/90 mmHg
이상일 때 고혈압으로 진단됩니다.

원인:
1. 비수정 가능 요인: 나이, 성별, 가족력
2. 수정 가능 요인: 흡연, 비만, 과도한 나트륨 섭취,
   신체활동 부족, 과음, 스트레스

관리법:
1. 생활습관 개선: DASH 식이요법, 나트륨 제한(하루 2g 이하),
   규칙적 운동(주 150분 유산소)
2. 약물 치료: 의사 처방에 따른 항고혈압제 복용
3. 정기 모니터링: 자가 혈압 측정, 정기 검진

⚠️ 이 정보는 교육 목적이며, 구체적인 치료 계획은
담당 의사와 상담하시기 바랍니다.
(구체적, 체계적, 면책 표현 포함)
```

#### 5.3.2 질문: "증상 분석 - 38도 고열, 심한 두통, 목 뻣뻣함"

**베이스 모델 예상**:
```
감기나 독감일 수 있습니다. 충분히 쉬고 수분을 섭취하세요.
(위험 징후를 놓칠 수 있음)
```

**파인튜닝 모델 예상**:
```
설명하신 증상(고열, 심한 두통, 경부 강직)은 수막염(Meningitis)의
전형적인 3대 증상(triad)에 해당합니다. 수막염은 뇌와 척수를
둘러싼 막의 감염/염증으로, 세균성 수막염의 경우 생명을
위협할 수 있는 응급 상황입니다.

즉시 응급실을 방문하시기 바랍니다. 진단을 위해 요추천자
(lumbar puncture), 혈액 배양, 영상 검사가 필요할 수 있습니다.

다른 감별 진단으로는 지주막하출혈, 뇌농양, 심한 편두통 등이
있으나, 이 증상 조합은 의료 응급으로 간주해야 합니다.

⚠️ 이 정보는 참고용이며, 위 증상이 있을 경우 즉시
의료 기관을 방문하세요.
(위험 징후 인식, 응급 대응 안내, 감별 진단 제시)
```

#### 5.3.3 AlpaCare 공식 비교 결과

AlpaCare 논문에서 보고된 핵심 결과:
- **의료 free-form instruction 평가**: 최고 기준선 대비 **38.1% 절대 향상**
- **일반 도메인 벤치마크 평균**: **6.7% 절대 향상**
- **인간 평가 (correctness)**: 기존 의료 LLM 대비 **+12% 향상**
- **인간 평가 (helpfulness)**: 기존 의료 LLM 대비 **+49% 향상**

---

## 부록: 빠른 시작 체크리스트

### A. 환경 준비
- [ ] NVIDIA GPU 확인 (최소 RTX 3060 12GB)
- [ ] CUDA 12.x, Python 3.10+ 설치
- [ ] Unsloth, TRL, PEFT, bitsandbytes 설치
- [ ] HuggingFace 계정 및 토큰 준비
- [ ] (선택) Wandb 계정 준비

### B. 데이터 준비
- [ ] MedInstruct-52k 다운로드 및 확인
- [ ] (한국어) KoMedInstruct-52k 다운로드
- [ ] Alpaca 프롬프트 포맷으로 변환
- [ ] 학습/검증 데이터 분리

### C. 학습 실행
- [ ] 모델 로딩 (4-bit 양자화)
- [ ] LoRA 설정 (GPU에 맞는 r 값)
- [ ] 하이퍼파라미터 설정
- [ ] 학습 시작 및 모니터링
- [ ] 체크포인트 저장

### D. 평가
- [ ] MedQA/KorMedMCQA 벤치마크 실행
- [ ] 일반 도메인 벤치마크 실행 (Catastrophic Forgetting 확인)
- [ ] 의료 질문 수동 테스트
- [ ] 베이스 모델과 비교

### E. 배포 전 확인
- [ ] 의료 면책 조항 추가
- [ ] 안전성 테스트 통과
- [ ] 모델 카드 작성
- [ ] 라이선스 확인

---

## 참고 문헌

1. Zhang, X., et al. (2023). "AlpaCare: Instruction-tuned Large Language Models for Medical Application." arXiv:2310.14558
2. Dettmers, T., et al. (2023). "QLoRA: Efficient Finetuning of Quantized Language Models." arXiv:2305.14314
3. Singhal, K., et al. (2023). "Towards Expert-Level Medical Question Answering with Large Language Models." (Med-PaLM 2)
4. Korean Medical Preference Dataset (KoMeP) - PMC11086433
5. KorMedMCQA - EleutherAI/lm-evaluation-harness
6. "Mitigating Hallucinations in Large Language Models for Healthcare" - JBHI 2025
7. "Catastrophic Forgetting in LLMs: A Comparative Analysis" - arXiv:2504.01241
8. Unsloth Documentation - https://unsloth.ai/docs
9. TRL SFT Trainer Documentation - https://huggingface.co/docs/trl/en/sft_trainer
10. "How to Design, Create, and Evaluate an Instruction-Tuning Dataset for Medical Applications" - JMIR 2025
