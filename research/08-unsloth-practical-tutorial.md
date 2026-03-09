# Unsloth 2026 실전 Step-by-Step 튜토리얼

> 조사일: 2026-03-05
> 조사 도구: tavily MCP
> 대상: 초급~중급 개발자
> 목표: Unsloth를 활용한 LLM 파인튜닝의 전 과정을 단계별로 안내

---

## 1. Unsloth 소개 및 설치

### 1.1 Unsloth이란?

Unsloth는 대규모 언어 모델(LLM) 파인튜닝을 **2~5배 빠르게**, **VRAM 사용량 70~80% 절감**하여 수행할 수 있게 해주는 고성능 Python 라이브러리이다. 일반 Hugging Face 기반 파인튜닝 대비 메모리 효율과 속도 모두 크게 향상된다.

**핵심 원리:**
- **커스텀 CUDA 커널**: 어텐션, 행렬 곱 등 핵심 연산에 최적화된 Triton 커널 사용
- **지능형 메모리 관리**: 불필요한 텐서 복사 제거, 페이지드 옵티마이저, 그래디언트 체크포인팅 내장
- **네이티브 4-bit/8-bit 양자화**: BitsAndBytes를 통한 QLoRA를 기본 지원
- **RoPE Scaling 자동 지원**: 긴 컨텍스트 학습 시 별도 설정 불필요

**성능 벤치마크 (공식):**

| 모델 | VRAM | Unsloth 속도 | VRAM 절감 | 컨텍스트 길이 증가 |
|------|------|-------------|----------|-----------------|
| Llama 3.3 (70B) | 80GB | 2x | >75% | 13x longer |
| Llama 3.1 (8B) | 80GB | 2x | >70% | 12x longer |
| Phi-4 (14B) | - | 2x | 70% less | - |
| Gemma 2 (9B) | - | 2x | 70% less | - |
| Qwen 2.5 (7B) | - | 2x | 70% less | - |
| Mistral v0.3 (7B) | - | 2.2x | 75% less | - |

**Llama 3.1 (8B) 최대 컨텍스트 길이 비교 (4bit QLoRA, rank=32):**

| GPU VRAM | Unsloth 컨텍스트 | HuggingFace + FA2 |
|----------|----------------|------------------|
| 8 GB | 2,972 | OOM |
| 12 GB | 21,848 | 932 |
| 16 GB | 40,724 | 2,551 |
| 24 GB | 78,475 | 5,789 |
| 40 GB | 153,977 | 12,264 |
| 48 GB | 191,728 | 15,502 |
| 80 GB | 342,733 | 28,454 |

### 1.2 설치 방법

#### Pip 설치 (권장)

```bash
# 기본 설치
pip install unsloth

# 또는 uv 사용
uv pip install unsloth

# 업데이트
pip install --upgrade unsloth

# 강제 재설치 (문제 발생 시)
pip install --upgrade --force-reinstall --no-cache-dir --no-deps unsloth unsloth_zoo
```

**요구사항:**
- Python 3.10, 3.11, 3.12, 3.13 지원
- PyTorch >= 2.1, CUDA 12+ 권장
- `torch`, `triton`, `xformers`, `bitsandbytes` 자동 설치

#### Conda 설치

```bash
# Conda 환경 생성
conda create --name unsloth_env python=3.11 -y
conda activate unsloth_env

# Unsloth 설치
pip install unsloth
```

> 주의: Conda가 이미 설치되어 있을 때만 사용. 없으면 Pip 사용 권장.

#### Docker 설치

```bash
# 공식 Docker 이미지
docker pull unsloth/unsloth

# 모델 직접 실행
docker model pull hf.co/unsloth/gpt-oss-20b-GGUF
```

#### Windows 설치

1. Miniconda 또는 Anaconda 설치
2. Anaconda PowerShell Prompt 열기
3. 환경 생성: `conda create --name unsloth_env python=3.12 -y`
4. `nvidia-smi`로 GPU 및 CUDA 버전 확인
5. PyTorch 설치 후 `pip install unsloth`

### 1.3 지원 모델 목록 (2026년 기준)

Unsloth는 광범위한 모델을 지원한다:

**Llama 계열:**
- Llama 4 (Scout 17B-16E, Maverick 17B-128E)
- Llama 3.3 (70B)
- Llama 3.2 (1B, 3B, 11B Vision, 90B Vision)
- Llama 3.1 (8B, 70B, 405B)
- Llama 3 (8B, 70B), Llama 2 (7B, 13B)

**Qwen 계열:**
- Qwen 3 (0.6B, 1.7B, 4B, 8B, 14B, 30B-A3B, 32B, 235B-A22B)
- Qwen 3-Coder, Qwen 3-2507
- Qwen 2.5 (1.5B~72B), Qwen 2.5 Omni (3B, 7B)

**Gemma 계열:**
- Gemma 3n (E2B, E4B)
- Gemma 3 (1B, 4B, 12B, 27B)
- Gemma 2 (2B, 9B, 27B)

**Mistral 계열:**
- Mistral Small 3.2 24B (2506)
- Mistral Small 3.1 24B (2503)
- Mistral Small 3.0 24B (2501)
- Magistral Small (2506)

**DeepSeek 계열:**
- DeepSeek-V3 (V3-0324, V3)
- DeepSeek-R1 (R1-0528, R1), R1 Zero
- 다양한 Distill 모델 (Llama 3 8B, Qwen 2.5 1.5B~32B)

**기타:**
- gpt-oss (20B, 120B) - 신규
- Phi-4 (Reasoning, Reasoning-plus)
- GLM-4.7-Flash, GLM-5
- Kimi K2.5, MiniMax-2.5
- Orpheus-3B, Hunyuan-A13B

### 1.4 GPU 요구사항 및 호환성

**QLoRA 4-bit VRAM 요구사항:**

| 모델 크기 | QLoRA 4-bit VRAM | LoRA 16-bit VRAM |
|----------|-----------------|-----------------|
| 3B | 3.5 GB | 8 GB |
| 7B | 5 GB | 19 GB |
| 8B | 6 GB | 22 GB |
| 9B | 6.5 GB | 24 GB |
| 11B | 7.5 GB | 29 GB |
| 14B | 8.5 GB | 33 GB |
| 27B | 22 GB | 64 GB |
| 32B | 26 GB | 76 GB |
| 70B | 41 GB | 164 GB |

**GPU 호환성:**
- NVIDIA GPU: GTX 1070/1080 이상 (느릴 수 있음), RTX 30/40/50 시리즈 권장
- RTX 50 시리즈 및 Blackwell GPU 공식 지원
- AMD GPU: 별도 가이드 따라 사용 가능
- Intel GPU: 별도 가이드 따라 사용 가능
- Apple Silicon/MLX: 개발 중

**시스템 요구사항:**
- `xformers`, `torch`, `BitsAndBytes`, `triton` 지원 필수
- Linux, Windows 모두 지원
- Google Colab 지원 (무료 T4 GPU로도 가능)

---

## 2. Unsloth FastLanguageModel API 상세

### 2.1 from_pretrained() 파라미터 상세

`FastLanguageModel.from_pretrained()`은 모델과 토크나이저를 동시에 로드하는 핵심 함수이다.

```python
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen3-8B",       # 모델 이름 또는 경로
    max_seq_length = 2048,                   # 최대 시퀀스 길이 (RoPE Scaling 자동)
    dtype = None,                            # None=자동감지, torch.float16 (T4/V100), torch.bfloat16 (Ampere+)
    load_in_4bit = True,                     # True: QLoRA 4-bit (VRAM 절약), False: LoRA 16-bit
    # token = "hf_...",                      # gated 모델(meta-llama 등) 사용 시 HF 토큰
    # trust_remote_code = True,              # 커스텀 모델 코드 허용
)
```

**파라미터 상세:**

| 파라미터 | 타입 | 기본값 | 설명 |
|---------|------|-------|------|
| `model_name` | str | 필수 | HuggingFace 모델 ID 또는 로컬 경로. `unsloth/` 접두사 모델은 4-bit 프리퀀타이즈 버전 |
| `max_seq_length` | int | 필수 | 학습 시 최대 시퀀스 길이. RoPE Scaling이 내부적으로 자동 적용되므로 자유롭게 설정 가능 |
| `dtype` | torch.dtype | None | `None`이면 GPU에 따라 자동 선택. Tesla T4/V100은 float16, Ampere 이상은 bfloat16 |
| `load_in_4bit` | bool | True | 4-bit 양자화 로드 여부. True면 QLoRA, False면 LoRA 16-bit |
| `token` | str | None | Hugging Face 토큰. `meta-llama/` 등 gated 모델 접근 시 필요 |
| `trust_remote_code` | bool | False | 원격 코드 실행 허용 여부 |

**GRPO/vLLM 사용 시 추가 파라미터:**

```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/DeepSeek-R1-0528-Qwen3-8B",
    max_seq_length = 1024,
    load_in_4bit = True,
    fast_inference = True,          # vLLM 빠른 추론 활성화
    max_lora_rank = 32,             # LoRA rank 최대값
    gpu_memory_utilization = 0.7,   # GPU 메모리 사용 비율 (OOM 시 낮추기)
    float8_kv_cache = True,         # FP8 KV 캐시 (RTX 3090, A100 이상)
)
```

**사전 양자화 모델 사용 (권장):**
`unsloth/` 접두사가 붙은 모델은 이미 4-bit로 양자화되어 있어 로딩이 빠르다:
- `unsloth/Qwen3-8B` - 16-bit 버전
- `unsloth/Qwen3-8B-bnb-4bit` - 4-bit 프리퀀타이즈 버전

### 2.2 get_peft_model() 설정 (LoRA Config)

`FastLanguageModel.get_peft_model()`은 모델에 LoRA 어댑터를 부착하여 효율적 파인튜닝을 준비하는 함수이다.

```python
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,                          # LoRA rank (8, 16, 32, 64, 128 권장)
    target_modules = [               # LoRA를 적용할 모듈
        "q_proj", "k_proj", "v_proj", "o_proj",    # 어텐션 모듈
        "gate_proj", "up_proj", "down_proj",        # FFN 모듈
    ],
    lora_alpha = 16,                 # LoRA 스케일링 계수
    lora_dropout = 0,                # 드롭아웃 (0이 최적화됨)
    bias = "none",                   # 바이어스 학습 ("none"이 최적화됨)
    use_gradient_checkpointing = "unsloth",  # 그래디언트 체크포인팅 (True/"unsloth")
    random_state = 3407,             # 랜덤 시드
    use_rslora = False,              # Rank Stabilized LoRA 사용 여부
    loftq_config = None,             # LoftQ 설정
    max_seq_length = 2048,           # 최대 시퀀스 길이
)
```

**파라미터 상세:**

| 파라미터 | 타입 | 기본값 | 설명 |
|---------|------|-------|------|
| `r` | int | 필수 | LoRA rank. 높을수록 더 많은 파라미터 학습. 8(빠른 실험)~128(복잡한 태스크) |
| `target_modules` | list | 필수 | LoRA를 적용할 선형 레이어 목록. VRAM 부족 시 QKVO 제거 |
| `lora_alpha` | int | r값 | LoRA 스케일링. 보통 r과 동일하게 설정 |
| `lora_dropout` | float | 0 | 드롭아웃 비율. 0이 Unsloth에서 최적화됨 |
| `bias` | str | "none" | 바이어스 학습. "none"이 Unsloth에서 최적화됨 |
| `use_gradient_checkpointing` | str/bool | "unsloth" | `"unsloth"`는 30% 더 적은 VRAM 사용, 2x 큰 배치 가능 |
| `use_rslora` | bool | False | Rank Stabilized LoRA. 높은 rank에서 안정성 향상 |
| `loftq_config` | dict | None | LoftQ 양자화 설정 |

**LoRA rank 선택 가이드:**
- **r=8**: 빠른 프로토타이핑, 간단한 태스크
- **r=16**: 일반적인 파인튜닝 (가장 많이 사용)
- **r=32**: 복잡한 태스크, GRPO 학습
- **r=64~128**: 대규모 데이터셋, 고품질 필요 시

**학습 파라미터 수 예시:**
r=16으로 8B 모델의 모든 선형 레이어에 LoRA 적용 시, 약 4,200만 개 파라미터만 학습 (전체의 약 0.5%).

### 2.3 4-bit/8-bit 양자화 옵션

**QLoRA 4-bit (기본 권장):**
```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.1-8B-bnb-4bit",  # 프리퀀타이즈 모델
    load_in_4bit = True,
)
```
- BitsAndBytes NF4 양자화 사용
- VRAM 대폭 절감 (7B 모델 약 5GB)
- 정확도 손실 최소화

**LoRA 16-bit:**
```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.1-8B",
    load_in_4bit = False,  # 16-bit 로드
)
```
- 더 높은 정확도
- VRAM 약 4배 더 필요
- 24GB+ GPU 권장

**Unsloth Dynamic 2.0 양자화 (GGUF 내보내기 시):**
- 레이어별 감도 분석 후 차등 양자화 적용
- 300K~1.5M 토큰의 보정 데이터셋 사용
- 모든 모델 아키텍처 지원 (LLaMA, Mistral, Gemma, MoE 등)
- 지원 포맷: Q4_K_M, Q4_K_S, Q4_NL, Q5_0, Q5_1, Q6_K, Q8_0, IQ4_NL 등

### 2.4 Chat Template 설정 및 사용법

Chat Template은 모델이 대화를 처리하는 형식을 정의한다.

**지원 Chat Template 목록:**
```python
['unsloth', 'zephyr', 'chatml', 'mistral', 'llama', 'vicuna', 'vicuna_old',
 'alpaca', 'gemma', 'gemma_chatml', 'gemma2', 'gemma2_chatml', 'llama-3',
 'llama3', 'phi-3', 'phi-35', 'phi-3.5', 'llama-3.1', 'llama-31',
 'llama-3.2', 'llama-3.3', 'llama-32', 'llama-33', 'qwen-2.5', 'qwen-25',
 'qwen25', 'qwen2.5', 'phi-4', 'gemma-3', 'gemma3']
```

**Chat Template 적용:**
```python
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3.1",  # 모델에 맞는 템플릿 선택
)
```

**ChatML 포맷 예시 (가장 많이 사용):**
```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
4<|im_end|>
```

**커스텀 토큰 추가:**
```python
from unsloth import add_new_tokens

# 반드시 get_peft_model() 호출 전에 실행!
add_new_tokens(model, tokenizer, new_tokens=["<custom>", "</custom>", "<special>"])
model = FastLanguageModel.get_peft_model(...)
```

> 주의: `add_new_tokens`는 반드시 `get_peft_model()` 호출 전에 실행해야 한다.

---

## 3. SFT (Supervised Fine-Tuning) with Unsloth

### 3.1 데이터셋 포맷 준비

Unsloth는 세 가지 주요 데이터셋 포맷을 지원한다:

#### Alpaca 포맷 (단일 턴 Instruction)

```json
{
  "instruction": "아래 텍스트를 요약해주세요.",
  "input": "인공지능은 컴퓨터 과학의 한 분야로...",
  "output": "인공지능은 기계가 인간처럼 학습하고 추론하는 기술입니다."
}
```

적합한 용도: 단일 명령-응답 태스크, 번역, 요약 등

#### ShareGPT 포맷 (다중 턴 대화)

```json
{
  "conversations": [
    {"from": "human", "value": "안녕하세요!"},
    {"from": "gpt", "value": "안녕하세요! 무엇을 도와드릴까요?"},
    {"from": "human", "value": "2+2는 뭐예요?"},
    {"from": "gpt", "value": "2+2는 4입니다."}
  ]
}
```

적합한 용도: 챗봇, 멀티턴 대화, ChatGPT 스타일 모델

#### ChatML/OpenAI 포맷 (다중 턴 대화)

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"}
  ]
}
```

적합한 용도: OpenAI API 호환, Hugging Face 기본 포맷

#### 데이터셋 변환 및 적용

```python
from unsloth.chat_templates import get_chat_template, standardize_sharegpt
from datasets import load_dataset

# 토크나이저에 Chat Template 적용
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "chatml",  # ChatML 포맷 사용
)

# 데이터셋 로드
dataset = load_dataset("mlabonne/FineTome-100k", split="train")

# ShareGPT 포맷 표준화
dataset = standardize_sharegpt(dataset)

# 포맷팅 함수 정의
def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(
        convo, tokenize=False, add_generation_prompt=False
    ) for convo in convos]
    return {"text": texts}

dataset = dataset.map(formatting_prompts_func, batched=True)
```

**conversation_extension 파라미터:**
단일 턴 데이터셋(Alpaca)을 멀티턴으로 확장하는 기능. 예를 들어 conversation_extension=3 설정 시 랜덤으로 3개 행을 선택하여 1개 대화로 병합한다. 너무 길게 설정하면 학습이 느려지지만, 챗봇 품질이 향상될 수 있다.

### 3.2 SFTTrainer 설정 (전체 파라미터 설명)

```python
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from unsloth import is_bfloat16_supported

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",          # 텍스트 컬럼명
    max_seq_length = 2048,                # 최대 시퀀스 길이
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer),
    dataset_num_proc = 2,                 # 데이터 전처리 프로세스 수
    packing = False,                      # 시퀀스 패킹 (짧은 시퀀스에 유용)
    args = TrainingArguments(
        # === 배치 및 에폭 ===
        per_device_train_batch_size = 2,      # GPU당 배치 크기
        gradient_accumulation_steps = 4,       # 그래디언트 누적 (실효 배치 = 2*4=8)
        num_train_epochs = 3,                  # 학습 에폭 수
        # max_steps = -1,                      # 최대 스텝 (-1이면 에폭 기준)

        # === 학습률 ===
        learning_rate = 2e-4,                  # 학습률 (LoRA는 2e-4~5e-5 권장)
        warmup_steps = 5,                      # 워밍업 스텝
        # warmup_ratio = 0.05,                 # 워밍업 비율 (steps 대신 사용 가능)
        lr_scheduler_type = "cosine",          # 스케줄러: linear, cosine, constant

        # === 정밀도 ===
        fp16 = not is_bfloat16_supported(),    # FP16 (T4, V100)
        bf16 = is_bfloat16_supported(),        # BF16 (Ampere+, 권장)

        # === 옵티마이저 ===
        optim = "adamw_8bit",                  # 8-bit AdamW (메모리 절약)
        weight_decay = 0.01,                   # 가중치 감쇠
        # optim = "paged_adamw_8bit",          # 페이지드 옵티마이저 (더 큰 모델용)

        # === 로깅 및 저장 ===
        logging_steps = 10,                    # 로깅 간격
        save_strategy = "epoch",               # 저장 전략: steps, epoch
        save_steps = 100,                      # save_strategy="steps" 시 저장 간격
        save_total_limit = 3,                  # 최대 체크포인트 수
        output_dir = "outputs",                # 출력 디렉토리

        # === 기타 ===
        seed = 3407,                           # 랜덤 시드
        report_to = "none",                    # 로깅: "wandb", "tensorboard", "none"
    ),
)
```

**주요 파라미터 설명:**

| 파라미터 | 권장값 | 설명 |
|---------|-------|------|
| `per_device_train_batch_size` | 2~4 | VRAM에 따라 조절. OOM 시 줄이기 |
| `gradient_accumulation_steps` | 4~8 | 실효 배치 크기 = batch_size * accum_steps |
| `learning_rate` | 2e-4 | QLoRA 기준. Full LoRA는 5e-5 |
| `num_train_epochs` | 1~3 | 데이터 크기에 따라. 큰 데이터는 1 에폭도 충분 |
| `optim` | "adamw_8bit" | 메모리 효율적. "paged_adamw_8bit"도 가능 |
| `packing` | False | 짧은 시퀀스 다수일 때 True로 속도 향상 |

### 3.3 학습 실행 및 모니터링

```python
# 학습 시작
trainer_stats = trainer.train()

# 학습 통계 확인
print(f"학습 시간: {trainer_stats.metrics['train_runtime']:.2f}초")
print(f"학습 손실: {trainer_stats.metrics['train_loss']:.4f}")
```

**모니터링 도구:**
- **WandB**: `report_to="wandb"` 설정
- **TensorBoard**: `report_to="tensorboard"` 설정
- **내장 로깅**: `logging_steps`마다 loss 출력
- **GRPO 내장 트래킹**: Unsloth는 GRPO 학습 시 자체 보상 함수 로깅 내장 (wandb 불필요)

**학습 중 추론 테스트:**
```python
# 추론 모드 전환
FastLanguageModel.for_inference(model)

messages = [{"role": "user", "content": "안녕하세요!"}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_tensors="pt"
).to("cuda")

outputs = model.generate(input_ids=inputs, max_new_tokens=128, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 3.4 체크포인트 저장 및 재개

**자동 체크포인트:**
```python
args = TrainingArguments(
    save_strategy = "steps",
    save_steps = 100,           # 100 스텝마다 저장
    save_total_limit = 3,       # 최근 3개만 유지
    output_dir = "outputs",
)
```

**학습 재개:**
```python
# 최신 체크포인트에서 재개
trainer.train(resume_from_checkpoint=True)

# 특정 체크포인트에서 재개
trainer.train(resume_from_checkpoint="outputs/checkpoint-500")
```

**수동 모델 저장:**
```python
# LoRA 어댑터 저장
trainer.model.save_pretrained("my-lora-model")
tokenizer.save_pretrained("my-lora-model")
```

---

## 4. DPO/GRPO Training with Unsloth

### 4.1 DPO (Direct Preference Optimization)

DPO는 별도의 보상 모델 없이 인간 선호도 데이터만으로 직접 모델을 최적화하는 방법이다.

#### DPO 데이터셋 포맷 (chosen/rejected)

```json
{
  "prompt": "파이썬에서 리스트를 정렬하는 방법은?",
  "chosen": "파이썬에서 리스트를 정렬하려면 sorted() 함수나 .sort() 메서드를 사용합니다...",
  "rejected": "음, 정렬? 그냥 for문 써서 해..."
}
```

#### DPOTrainer 설정

```python
from trl import DPOTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

# 반드시 SFT 완료 후 수행
dpo_trainer = DPOTrainer(
    model = model,
    ref_model = None,              # None이면 내부적으로 참조 모델 자동 생성
    args = TrainingArguments(
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 8,
        warmup_ratio = 0.1,
        num_train_epochs = 3,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        learning_rate = 5e-6,        # DPO는 SFT보다 낮은 학습률
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        logging_steps = 1,
        output_dir = "dpo_outputs",
        seed = 3407,
    ),
    train_dataset = dpo_dataset,
    tokenizer = tokenizer,
    max_length = 1024,               # 전체 시퀀스 최대 길이
    max_prompt_length = 512,         # 프롬프트 최대 길이
)

dpo_trainer.train()
```

**Unsloth 지원 선호 최적화 방법:**
- **DPO** (Direct Preference Optimization)
- **ORPO** (Odds Ratio Preference Optimization)
- **KTO** (Kahneman-Tversky Optimization)
- **SimPO** (Simple Preference Optimization)

### 4.2 GRPO (Group Relative Policy Optimization)

GRPO는 DeepSeek이 R1 추론 모델 훈련을 위해 개발한 강화학습 방법이다. PPO 대비 메모리 효율적이며, 별도의 가치 모델(Value Model) 없이 그룹 기반 장점 추정을 사용한다.

**GRPO의 핵심 차이점:**
1. PPO의 Value Model을 제거하고, 다수의 응답 생성 후 그룹 통계로 대체
2. Reward Model을 제거하고 커스텀 보상 함수로 대체 (RLVR 가능)
3. 메모리 효율 극대화 (Unsloth 기준 90% 절감)

**GRPO VRAM 비교 (Llama 3.1 8B, 20K 컨텍스트):**

| 지표 | Unsloth | Standard + FA2 |
|------|---------|----------------|
| 학습 메모리 | 42GB | 414GB |
| GRPO 메모리 | 9.8GB | 78.3GB |
| 추론 비용 | 0GB | 16GB |
| KV 캐시 | 2.5GB | 2.5GB |
| **총 사용량** | **54.3GB (90% less)** | **510.8GB** |

#### GRPO 전체 코드 예시

```python
from unsloth import FastLanguageModel
import torch

max_seq_length = 1024  # 추론 트레이스 길이에 따라 증가 가능
lora_rank = 32         # 높을수록 정확하지만 느림

# 1. 모델 로드 (vLLM 활성화)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen3-4B",
    max_seq_length = max_seq_length,
    load_in_4bit = True,
    fast_inference = True,          # vLLM 빠른 추론 활성화
    max_lora_rank = lora_rank,
    gpu_memory_utilization = 0.6,   # OOM 시 낮추기
)

# 2. LoRA 어댑터 부착
model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = lora_rank,
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)
```

#### 보상 함수 설계

```python
import re

# 정답 검증 보상 함수
def correctness_reward(prompts, completions, answer, **kwargs):
    """정답이 포함되어 있으면 +2, 아니면 0"""
    responses = [c[0]["content"] for c in completions]
    rewards = []
    for r, a in zip(responses, answer):
        if str(a).lower() in r.lower():
            rewards.append(2.0)
        else:
            rewards.append(0.0)
    return rewards

# 포맷 검증 보상 함수 (추론 태그 사용 여부)
def format_reward(prompts, completions, **kwargs):
    """<think>...</think> 태그가 있으면 +1"""
    responses = [c[0]["content"] for c in completions]
    rewards = []
    for r in responses:
        if "<think>" in r and "</think>" in r:
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards

# 길이 제한 보상 함수
def length_reward(prompts, completions, **kwargs):
    """응답이 너무 길면 -1"""
    responses = [c[0]["content"] for c in completions]
    return [-1.0 if len(r) > 2000 else 0.0 for r in responses]
```

#### GRPOTrainer 설정 및 학습

```python
from trl import GRPOConfig, GRPOTrainer
from unsloth import is_bfloat16_supported

training_args = GRPOConfig(
    # === 기본 학습 파라미터 ===
    learning_rate = 5e-6,
    adam_beta1 = 0.9,
    adam_beta2 = 0.99,
    weight_decay = 0.1,
    warmup_ratio = 0.1,
    lr_scheduler_type = "cosine",
    optim = "paged_adamw_8bit",

    # === GRPO 특화 파라미터 ===
    num_generations = 8,               # 프롬프트당 응답 생성 수
    max_prompt_length = 256,           # 프롬프트 최대 길이
    max_completion_length = 200,       # 완성 최대 길이
    # loss_type = "grpo",              # 또는 "dapo", "dr_grpo", "bnpo"

    # === 배치 설정 ===
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 1,
    num_train_epochs = 1,
    max_steps = 300,                   # 최소 300 스텝 권장

    # === 로깅 ===
    logging_steps = 1,
    output_dir = "grpo_outputs",
    report_to = "none",
    seed = 3407,

    # === 정밀도 ===
    bf16 = is_bfloat16_supported(),
    fp16 = not is_bfloat16_supported(),
)

trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [
        correctness_reward,
        format_reward,
        length_reward,
    ],
    args = training_args,
    train_dataset = dataset,
)

trainer.train()
```

**GRPO Loss Type 옵션:**

| Loss Type | 설명 |
|-----------|------|
| `grpo` | 기본 GRPO |
| `dapo` | Dynamic Advantage PPO (기본값) |
| `dr_grpo` | Dynamic-Range GRPO |
| `bnpo` | Bounded NPO |
| `cispo` | CISPO |
| `sapo` | SAPO |
| `luspo` | LUSPO |

**vLLM 샘플링 파라미터 커스터마이즈:**
```python
from unsloth import vLLMSamplingParams

vllm_sampling_params = vLLMSamplingParams(
    min_p = 0.1,
    temperature = 0.8,
    top_p = 0.95,
)
```

**GRPO 학습 팁:**
- 최소 300 스텝 이상 학습 권장 (약 30분)
- 보상 값이 시간에 따라 증가하는지 모니터링
- VRAM 요구량 일반 규칙: 모델 파라미터 수(B) = 필요 VRAM(GB)
- `fast_inference=True`로 vLLM 사용 시 추론 속도 대폭 향상
- base 모델 사용 시 반드시 chat template 적용 필요
- FP8 정밀도 RL 지원 (2025년 11월부터)
- Ultra long context RL 지원: gpt-oss 380K 컨텍스트 학습 가능 (2026년 1월부터)
- 연속 파인튜닝 가능: GRPO를 백그라운드에서 계속 실행 가능
- GSM8K 데이터셋이 R1-스타일 학습에서 가장 많이 사용됨

**GRPO 이후 모델 저장:**
```python
# LoRA 저장
model.save_lora("grpo_saved_lora")
```

### 4.3 보상 모델 없는 선호 학습

GRPO의 핵심 장점은 별도의 보상 모델(Reward Model) 없이 커스텀 보상 함수만으로 학습이 가능하다는 점이다:

1. **규칙 기반 보상**: 정답 포함 여부, 포맷 검증, 길이 제한 등
2. **LLM-as-Judge**: 다른 LLM이 생성물 평가 (예: "너무 로봇 같으면 -3점")
3. **코드 실행 검증**: Python 코드 실행으로 논리/구문 검증
4. **근사 점수**: 수치 응답의 근접도에 따른 차등 보상

**실제 사례 - 이메일 자동화 보상 함수:**
- 필수 키워드 포함 시 +1
- 이상적 응답과 정확히 일치 시 +1
- 응답이 너무 길면 -1
- 수신자 이름 포함 시 +1
- 서명 블록(전화, 이메일, 주소) 포함 시 +1

**GRPO 사전 파인튜닝 전략:**
- GRPO는 기본적으로 포맷만 학습하는 경향이 있음
- 사전 SFT를 먼저 수행하여 기본 태스크 이해도를 높인 후 GRPO 적용 권장
- 정규식 기반 매칭으로 평가 정확도 향상
- 커스텀 GRPO 템플릿 사용 가능 (예: `<start_working_out></end_working_out>`)

---

## 5. 모델 저장 및 내보내기

### 5.1 LoRA 어댑터 저장

LoRA 어댑터만 저장하면 용량이 매우 작다 (수십~수백 MB).

```python
# 로컬 저장
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")

# GRPO 학습 후
model.save_lora("grpo_saved_lora")

# Hugging Face Hub 업로드
model.push_to_hub("your-username/my-lora-model", token="hf_...")
tokenizer.push_to_hub("your-username/my-lora-model", token="hf_...")
```

**LoRA 어댑터 로드:**
```python
# 기존 모델에 LoRA 어댑터 로드
model.load_adapter("lora_model")

# 또는 from_pretrained으로 직접 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "lora_model",
    max_seq_length = 2048,
    load_in_4bit = True,
)
```

### 5.2 모델 병합 (merge_and_unload)

LoRA 어댑터를 기본 모델에 병합하여 독립적인 전체 모델로 만든다.

#### Unsloth 전용 메서드 (권장)

```python
# 16-bit 병합 저장 (로컬)
model.save_pretrained_merged(
    "merged_model",
    tokenizer,
    save_method = "merged_16bit",  # 16-bit 병합
)

# Hugging Face Hub에 병합 업로드
model.push_to_hub_merged(
    "your-username/my-merged-model",
    tokenizer,
    save_method = "merged_16bit",
    token = "hf_...",
)
```

**save_method 옵션:**

| 옵션 | 설명 | 용도 |
|------|------|------|
| `"merged_16bit"` | 16-bit로 병합 | vLLM 서빙, 추가 학습 |
| `"merged_4bit"` | 4-bit로 병합 | 메모리 제한 환경 |
| `"lora"` | LoRA 어댑터만 저장 | 경량 배포, 어댑터 스왑 |

#### PEFT 표준 메서드

```python
# PEFT의 merge_and_unload 사용
merged_model = model.merge_and_unload()
merged_model.save_pretrained("merged_output")
tokenizer.save_pretrained("merged_output")
```

> 주의: 4-bit 양자화 모델을 merge_and_unload하면 반올림 오류로 인해 성능 차이가 발생할 수 있다. Unsloth의 `save_pretrained_merged`를 사용하는 것이 더 안전하다.

### 5.3 GGUF 변환 (다양한 양자화 레벨)

GGUF는 llama.cpp, Ollama, Jan AI, Open WebUI 등에서 사용하는 모델 포맷이다.

#### Unsloth 내장 GGUF 변환

```python
# 로컬 GGUF 저장
model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method="q4_k_m")
model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method="q8_0")
model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method="f16")

# Hugging Face Hub에 GGUF 업로드
model.push_to_hub_gguf(
    "your-username/my-model-GGUF",
    tokenizer,
    quantization_method = "q4_k_m",
    token = "hf_...",
)
```

#### 지원되는 양자화 방법

| 양자화 | 설명 | 크기 (7B 기준) | 품질 |
|--------|------|---------------|------|
| `f16` | Float 16-bit | ~14GB | 최고 |
| `q8_0` | 8-bit 양자화 | ~7GB | 매우 높음 |
| `q6_k` | 6-bit K-양자화 | ~5.5GB | 높음 |
| `q5_1` | 5-bit 양자화 | ~5GB | 좋음 |
| `q5_0` | 5-bit 양자화 | ~4.5GB | 좋음 |
| `q4_k_m` | 4-bit K-양자화 (medium) | ~4GB | 권장 (균형) |
| `q4_k_s` | 4-bit K-양자화 (small) | ~3.7GB | 괜찮음 |
| `q3_k_m` | 3-bit K-양자화 (medium) | ~3GB | 보통 |
| `q2_k` | 2-bit K-양자화 | ~2.5GB | 낮음 |

> 일반적으로 `q4_k_m`이 크기와 품질의 최적 균형점으로 가장 많이 사용된다.

#### 수동 GGUF 변환 (llama.cpp 사용)

```bash
# 먼저 16-bit로 병합 저장
# model.save_pretrained_merged("merged_model", tokenizer, save_method="merged_16bit")

# llama.cpp 설치
apt-get update
apt-get install pciutils build-essential cmake curl libcurl4-openssl-dev -y
git clone https://github.com/ggml-org/llama.cpp
cmake llama.cpp -B llama.cpp/build \
    -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DLLAMA_CURL=ON
cmake --build llama.cpp/build --config Release -j --clean-first \
    --target llama-cli llama-mtmd-cli llama-server llama-gguf-split
cp llama.cpp/build/bin/llama-* llama.cpp

# HF -> GGUF 변환
python llama.cpp/convert-hf-to-gguf.py merged_model \
    --outfile model.gguf --outtype f16

# 양자화 적용
./llama.cpp/llama-quantize model.gguf model-q4_k_m.gguf q4_k_m
```

**Unsloth Dynamic 2.0 양자화:**
- 레이어별 감도를 분석하여 차등 양자화 적용
- 기존 정적 양자화보다 높은 정확도 유지
- 모든 모델 아키텍처 지원 (LLaMA, Mistral, Gemma, MoE 포함)
- 고품질 보정 데이터셋 사용 (채팅 품질 및 명령어 따르기 기준, 단순 loss 지표가 아님)

### 5.4 Hugging Face Hub 업로드

```python
# LoRA 어댑터 업로드
model.push_to_hub("your-username/model-lora", token="hf_...")
tokenizer.push_to_hub("your-username/model-lora", token="hf_...")

# 병합 모델 업로드
model.push_to_hub_merged(
    "your-username/model-merged",
    tokenizer,
    save_method = "merged_16bit",
    token = "hf_...",
)

# GGUF 업로드
model.push_to_hub_gguf(
    "your-username/model-GGUF",
    tokenizer,
    quantization_method = "q4_k_m",
    token = "hf_...",
)
```

**Ollama에서 실행:**
GGUF로 변환한 모델은 Ollama에서 바로 사용할 수 있다:
```bash
# Modelfile 작성
echo 'FROM ./model-q4_k_m.gguf' > Modelfile
ollama create my-model -f Modelfile
ollama run my-model
```

---

## 부록: 전체 워크플로우 요약

### A. SFT 파인튜닝 전체 코드

```python
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_dataset
from unsloth import is_bfloat16_supported
import torch

# 1. 모델 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.1-8B-Instruct",
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)

# 2. LoRA 어댑터 부착
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# 3. Chat Template 적용
tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

# 4. 데이터셋 준비
dataset = load_dataset("your-dataset", split="train")

def formatting_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
             for c in convos]
    return {"text": texts}

dataset = dataset.map(formatting_func, batched=True)

# 5. 학습
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    packing=False,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="epoch",
        output_dir="outputs",
        seed=3407,
    ),
)

trainer.train()

# 6. 저장
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")

# 7. GGUF 변환
model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method="q4_k_m")
```

### B. 트러블슈팅 가이드

| 문제 | 해결 방법 |
|------|----------|
| OOM (Out of Memory) | `per_device_train_batch_size` 줄이기, `gradient_accumulation_steps` 늘리기, `max_seq_length` 줄이기 |
| 학습 후 추론 품질 저하 | `save_pretrained_merged` 사용, 올바른 chat template 확인 |
| GGUF 변환 후 이상한 출력 | chat template이 올바르게 적용되었는지 확인 |
| Ollama에서 무한 생성 | 올바른 EOS 토큰 설정 확인 |
| 느린 학습 속도 | `use_gradient_checkpointing="unsloth"` 확인, `packing=True` 시도 |
| CUDA 오류 | `pip install --upgrade unsloth` 실행, CUDA 버전 호환성 확인 |
| GRPO 이후 추론에서 추론(reasoning) 없음 | 더 많은 스텝 학습, 보상 함수 최적화 필요 |
| 4-bit 병합 시 성능 차이 | `save_pretrained_merged` 사용 (merge_and_unload 대신) |

### C. Unsloth 사용 시기 판단

**Unsloth 사용이 적합한 경우:**
- LLaMA, Mistral, Qwen 등 지원 모델 파인튜닝
- GPU VRAM 24GB 이하 환경
- 빠른 실험 반복이 필요한 경우
- 비용 최소화가 중요한 경우
- LoRA/QLoRA 기반 파인튜닝

**Unsloth가 적합하지 않은 경우:**
- 전체 파라미터 파인튜닝(Full Fine-Tuning) 필요 시
- 모델을 처음부터 사전학습(Pre-training)하는 경우
- 지원되지 않는 커스텀 아키텍처 사용 시

---

## 출처

- Unsloth 공식 문서: https://unsloth.ai/docs
- Unsloth GitHub: https://github.com/unslothai/unsloth
- PyPI: https://pypi.org/project/unsloth/
- Unsloth 모델 카탈로그: https://unsloth.ai/docs/get-started/unsloth-model-catalog
- TRL DPO Trainer 문서: https://huggingface.co/docs/trl/en/dpo_trainer
- TRL GRPO Trainer 문서: https://huggingface.co/docs/trl/en/grpo_trainer
- Unsloth RL 가이드: https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide
- Unsloth GRPO 튜토리얼: https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo
- Unsloth GGUF 저장 가이드: https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf
- Unsloth Chat Templates: https://unsloth.ai/docs/basics/chat-templates
- Unsloth Dataset Guide: https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide
- Unsloth DPO/ORPO/KTO 가이드: https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/preference-dpo-orpo-and-kto
- Unsloth 2026 Edition 블로그: https://medium.com/@dewasheesh.rana/unsloth-explained-2026-edition-c2678f23cca3
- LearnOpenCV Unsloth 가이드: https://learnopencv.com/unsloth-guide-efficient-llm-fine-tuning/
- HuggingFace Unsloth+TRL 블로그: https://huggingface.co/blog/unsloth-trl
- GRPO 심층 분석: https://cameronrwolfe.substack.com/p/grpo
- Unsloth Long-context GRPO 블로그: https://unsloth.ai/blog/grpo
- Unsloth Requirements: https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements
