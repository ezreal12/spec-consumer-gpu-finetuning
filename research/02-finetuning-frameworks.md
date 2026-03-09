# 파인튜닝 프레임워크 비교 및 Unsloth 실전 사용법

> 조사일: 2026-03-05
> 주요 출처: Unsloth 공식 문서, GitHub, Hyperbolic 블로그, Modal 블로그, W&B 벤치마크

---

## 1. Unsloth 고급 기능 (2025~2026 최신)

### 1.1 최신 버전 핵심 기능 요약

Unsloth는 2025~2026년 동안 급속히 발전하며 다음 주요 기능들을 추가했다:

| 기능 | 설명 |
|------|------|
| **FP8 강화학습** | FP8 정밀도로 GRPO 훈련 가능. RTX 40/50 시리즈 소비자 GPU에서 동작 (2025.11) |
| **Dynamic 4-bit 양자화** | 특정 레이어의 양자화를 선택적으로 건너뛰어 정확도 향상. BnB 4bit 대비 VRAM <10% 추가 사용 |
| **Dynamic 2.0 GGUF** | 모든 모델(MoE/non-MoE)에 적용 가능한 모델별 맞춤 양자화. 5-shot MMLU, KL Divergence 신기록 달성 (2025.04) |
| **Dynamic 1-bit GGUF** | DeepSeek-R1 715GB 모델을 185GB로 축소(-75%) |
| **12x 빠른 MoE 훈련** | Triton/수학 커널로 MoE 35% VRAM 절감, 6x 긴 컨텍스트 (2026.02) |
| **Ultra Long Context RL** | ~7x 이상 긴 컨텍스트 RL 훈련. gpt-oss QLoRA 380K 컨텍스트를 단일 B200 GPU에서 훈련 |
| **임베딩 모델 2x 빠른 훈련** | HuggingFace 협업으로 BERT/임베딩/분류 모델 1.8-3.3x 빠른 훈련 |
| **TTS 파인튜닝** | Sesame-CSM, Whisper 등 TTS 모델 로컬 훈련 (1.5x 빠름, -50% VRAM) |
| **네이티브 Tool Calling** | DeepSeek-Qwen3 BFCL 93.25% 달성, llama.cpp/transformers/vLLM 호환 |
| **비전 모델 RL** | Qwen2.5-VL, Gemma3 Vision 등 멀티모달 GRPO 지원 |
| **합성 데이터 생성** | Meta 파트너십으로 PDF/웹/동영상에서 QA 쌍 자동 생성 |

### 1.2 Chat Template 처리 방법

Unsloth는 다양한 chat template을 지원하며, 데이터셋 준비 과정을 단순화한다:

```python
from unsloth.chat_templates import get_chat_template, standardize_sharegpt
from datasets import load_dataset

# 1. 지원 템플릿 확인
# chatml, llama-3, mistral, gemma, alpaca 등 다수 지원

# 2. 토크나이저에 chat template 적용
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "chatml",  # 또는 "llama-3", "mistral" 등
)

# 3. 포맷팅 함수 정의
def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(
        convo, tokenize=False, add_generation_prompt=False
    ) for convo in convos]
    return {"text": texts}

# 4. 데이터셋 로드 및 변환
dataset = load_dataset("mlabonne/FineTome-100k", split="train")
dataset = standardize_sharegpt(dataset)  # ShareGPT -> ChatML 변환
dataset = dataset.map(formatting_prompts_func, batched=True)
```

**주요 포인트:**
- `standardize_sharegpt()`: "from"/"value" 형식을 "role"/"content" 형식으로 자동 변환
- Alpaca 형식의 경우 multi-column을 단일 instruction 컬럼으로 병합 가능
- Self-Healing Tokenizer: 깨진 토크나이저 자동 복구 (Starling, CodeLlama 등)

### 1.3 DPO/GRPO 훈련 방법

#### GRPO (Group Relative Policy Optimization) - 추론 모델 훈련

```python
from unsloth import FastLanguageModel
import torch

max_seq_length = 1024
lora_rank = 32

# 모델 로드 (vLLM 빠른 추론 포함)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/DeepSeek-R1-0528-Qwen3-8B",
    max_seq_length = max_seq_length,
    load_in_4bit = True,
    fast_inference = True,       # vLLM 빠른 추론 활성화
    max_lora_rank = lora_rank,
    gpu_memory_utilization = 0.7,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    lora_alpha = lora_rank,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",  # 30% VRAM 절감
    random_state = 3407,
)

# GRPO 설정 (다양한 loss_type 지원)
# loss_type: 'grpo', 'dr_grpo', 'dapo', 'bnpo'
# epsilon=0.2, epsilon_high=0.28 (one-sided)
# delta=1.5 (two-sided)

# 보상 함수에는 proximity scoring, 코드 실행 검증 등 사용 가능
# 훈련 로스 추적이 Unsloth에 내장 (wandb 불필요)
```

**GRPO 핵심 정보:**
- Unsloth의 Efficient GRPO 알고리즘: TRL+FA2 대비 90% VRAM 절감
  - Llama 3.1 8B, 20K 컨텍스트: TRL+FA2 510.8GB vs Unsloth 54.3GB
- 최소 5GB VRAM으로 1.5B 모델 추론 모델 훈련 가능
- 지원 loss types: GRPO, DR-GRPO, DAPO, BNPO, GSPO
- 비전/멀티모달 모델 RL도 지원

#### DPO (Direct Preference Optimization)

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from unsloth import FastLanguageModel, PatchDPOTrainer
from unsloth import is_bfloat16_supported
PatchDPOTrainer()  # DPO 트레이너 패치 필수

import torch
from transformers import TrainingArguments

# 모델 로드 후 LoRA 설정 (SFT와 동일)
# ...

# DPO 트레이너 설정
dpo_trainer = DPOTrainer(
    model = model,
    ref_model = None,          # LoRA 사용 시 None으로 설정
    args = training_args,
    train_dataset = dataset,
    tokenizer = tokenizer,
    max_length = 1024,
    max_prompt_length = 512,
)
dpo_trainer.train()
```

**지원 선호 최적화 기법:** DPO, ORPO, KTO, SimPO, PPO

### 1.4 멀티 GPU 지원 현황 (DDP)

2026년 기준 Unsloth는 멀티 GPU를 다음 방식으로 지원한다:

**1. DDP (Distributed Data Parallel)**
```bash
# CLI 사용
torchrun --nproc_per_node=2 unsloth-cli.py \
  --model_name=Qwen/Qwen3-8B \
  --dataset=yahma/alpaca-cleaned \
  --learning_rate=2e-5 \
  --max_seq_length=2048

# 또는 accelerate
accelerate launch train.py
```

**2. 파이프라인/모델 분할**
```python
model, tokenizer = FastLanguageModel.from_pretrained(
    "unsloth/Llama-3.3-70B-Instruct",
    load_in_4bit = True,
    device_map = "balanced",  # 여러 GPU에 모델 자동 분할
)
```

**현재 상황:**
- DDP와 Accelerate/DeepSpeed를 통한 멀티 GPU 지원 가능
- FSDP도 지원
- 공식 멀티 GPU 지원 발표 예정 (더 간단한 사용법)
- 단, 현재까지 Unsloth의 핵심 강점은 **단일 GPU 최적화**에 있음

### 1.5 커스텀 데이터셋 로딩

```python
from datasets import load_dataset

# HuggingFace 허브에서 로드
dataset = load_dataset("your-username/your-dataset", split="train")

# 로컬 파일에서 로드
dataset = load_dataset("json", data_files="data.jsonl", split="train")

# ShareGPT 형식 변환
from unsloth.chat_templates import standardize_sharegpt
dataset = standardize_sharegpt(dataset)

# Alpaca 형식: multi-column 병합
# instruction, input, output 컬럼을 단일 컬럼으로 병합 가능
# output_column_name 지정으로 예측 컬럼 설정
```

**데이터셋 형식:**
- **ChatML/OpenAI**: `role`/`content` 키 (가장 일반적)
- **ShareGPT**: `from`/`value` 키 (`standardize_sharegpt`로 변환)
- **Alpaca**: instruction/input/output 컬럼

### 1.6 모델 병합 및 GGUF 변환

```python
# 16bit 병합 저장
model.save_pretrained_merged("output_dir", tokenizer)

# GGUF 변환 (다양한 양자화 방식)
model.save_pretrained_gguf(
    "output_dir",
    tokenizer = tokenizer,
    quantization_method = "q4_k_m",      # 양자화 방식
    maximum_memory_usage = 0.7,           # 메모리 사용 제한
)

# HuggingFace 허브에 GGUF 직접 업로드
model.push_to_hub_gguf(
    "your-username/model-name",
    tokenizer = tokenizer,
    quantization_method = "q4_k_m",
)
```

**지원 양자화 방식:**
- `f16`, `bf16`: 16비트 (무손실)
- `q8_0`: 8비트 양자화
- `q4_k_m`: 4비트 양자화 (품질/크기 균형, 가장 권장)
- `q4_k_s`: 4비트 작은 크기
- `q5_k_m`, `q5_k_s`: 5비트 양자화
- `q4_0`, `q4_1`, `q5_0`, `q5_1`: 표준 양자화
- `q4_nl`: Apple Silicon/ARM 최적화
- Dynamic 2.0: 모델별 맞춤 레이어 양자화 (Unsloth 자체 기술)

**주의사항:** 4bit 모델을 병합할 때 반올림 오류로 인해 약간 다른 출력이 발생할 수 있음. llama.cpp의 버전과 호환성 문제가 간헐적으로 발생할 수 있으므로, Unsloth가 자동 다운로드하는 llama.cpp를 사용하는 것을 권장.

### 1.7 Gradient Checkpointing "unsloth" 모드

Unsloth의 gradient checkpointing은 표준 방식과 크게 다르다:

**표준 gradient checkpointing:**
- 순전파 중 일부 활성화만 저장, 역전파 시 나머지 재계산
- GPU VRAM만 사용
- 2 forward pass + 1 backward pass

**Unsloth gradient checkpointing:**
- 중간 활성화를 시스템 RAM(CPU)으로 비동기 오프로드
- CUDA Streams 활용으로 오프로드 오버헤드 0.1%로 감소 (이전 1~3%)
- 4x 더 긴 컨텍스트 윈도우 지원
  - RTX 4090 24GB: 56K 토큰 (HF+FA2: 14K)
  - H100 80GB: 228K 토큰 (HF+FA2: 48K)
- 30% 추가 VRAM 절감

```python
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    use_gradient_checkpointing = "unsloth",  # "unsloth" 모드 활성화
    # True = 표준 gradient checkpointing
    # "unsloth" = CPU 오프로드 포함 최적화 버전
)
```

**추가 최적화 (2026):**
- **Tiled MLP**: `unsloth_tiled_mlp = True`로 MLP를 타일링하여 추가 VRAM 절감
  - 3 forward + 1 backward로 작동
  - 컨텍스트 길이 > hidden dimension일 때 효과적
- **자동 청킹**: GPU VRAM에 따라 자동으로 청크 크기 조절
  - VRAM 여유 시: 큰 청크 -> 빠른 실행
  - VRAM 부족 시: 작은 청크 -> 메모리 절약
- **Chunked Cross-Entropy Loss**: 손실 계산의 VRAM 사용 최소화

---

## 2. 파인튜닝 프레임워크 비교

### 2.1 종합 비교표

| 항목 | Unsloth | Axolotl | Torchtune | LLaMA-Factory | AutoTrain |
|------|---------|---------|-----------|---------------|-----------|
| **설정 방식** | Python 스크립트 | YAML 설정 | YAML + CLI (`tune`) | WebUI + YAML | 노코드 WebUI |
| **단일 GPU 성능** | 최고 (2-5x 빠름) | 보통 | 좋음 | 좋음 | 보통 |
| **VRAM 효율** | 최고 (70-80% 절감) | 좋음 | 좋음 | 좋음 | 보통 |
| **멀티 GPU** | DDP 지원 (개선중) | FSDP, DeepSpeed | FSDP (우수) | DeepSpeed 지원 | 제한적 |
| **모델 지원** | 100+ | 100+ | 주요 모델 중심 | 100+ | 주요 모델 |
| **훈련 기법** | SFT, LoRA, QLoRA, DPO, GRPO | SFT, LoRA, QLoRA, DPO, RLHF 등 | SFT, LoRA, QLoRA, Full FT | SFT, LoRA, DPO, PPO, GRPO | SFT, LoRA |
| **사용 난이도** | 쉬움 | 중간 | 중간~어려움 | 매우 쉬움 | 가장 쉬움 |
| **확장성** | 단일 GPU 최적화 | 대규모 클러스터 | 대규모 클러스터 | 중간 규모 | 제한적 |
| **커뮤니티** | 50K+ GitHub 스타 | 활발 | PyTorch 공식 | 매우 활발 | HuggingFace |
| **GGUF 변환** | 내장 (Dynamic 2.0) | 외부 도구 | 외부 도구 | 내장 | 미지원 |

### 2.2 프레임워크별 상세 분석

#### Unsloth

**장점:**
- 수작업 역전파 미분 + 커스텀 Triton 커널로 2-5x 속도 향상
- 70-80% VRAM 절감 (정확도 손실 없음)
- 무료 Google Colab Tesla T4에서도 7B 모델 파인튜닝 가능
- Dynamic 양자화 (4-bit, 2.0 GGUF)가 업계 최고 수준
- vLLM 통합으로 빠른 추론 내장
- 활발한 개발 (월 1회 이상 주요 업데이트)

**단점:**
- 핵심 강점이 단일 GPU 시나리오에 집중 (멀티 GPU 개선 중)
- 프로덕션 환경 배포 기능 제한적
- 디버깅이 다소 복잡할 수 있음
- 지원 모델이 주요 아키텍처에 한정 (지속 확대 중)

**벤치마크 (W&B 측정):**
- RTX 4090: torchtune+torch.compile 대비 23.4% 빠름, 17.7% VRAM 절감
- RTX 3090: torchtune+torch.compile 대비 27.1% 빠름, 16.9% VRAM 절감
- GRPO: TRL+FA2 대비 90% VRAM 절감 (Llama 3.1 8B 기준)

#### Axolotl

**장점:**
- YAML 기반 설정으로 실험 재현성 우수
- 다양한 훈련 기법 지원 (SFT, DPO, RLHF, Reward Modeling 등)
- 멀티 GPU 지원 우수 (FSDP, DeepSpeed ZeRO)
- Ring FlashAttention으로 시퀀스 병렬화 (초긴 컨텍스트 분산 처리)
- Llama 4 멀티모달 지원 (v0.8.x)
- 커뮤니티 기반 기본값으로 빠른 시작

**단점:**
- HuggingFace Transformers 래핑으로 인한 약간의 성능 오버헤드
- 빈번한 업데이트로 가끔 불안정
- 설정이 복잡해질 수 있음
- DeepSpeed/FlashAttention 고급 최적화에 인프라 지식 필요

**적합한 경우:** 멀티 GPU 환경, 다양한 훈련 기법이 필요한 연구, 재현 가능한 실험

#### Torchtune

**장점:**
- PyTorch 공식 라이브러리 (PyTorch Foundation)
- 추상화 없는 순수 PyTorch 코드 (레시피당 600줄 미만)
- `torch.compile` 지원으로 추가 성능 향상
- FSDP를 통한 깨끗한 멀티 노드 확장
- 모듈식 설계로 커스터마이징 용이
- 소비자 GPU (24GB) 테스트 완료
- AMD Ascend 등 다양한 하드웨어 백엔드 지원

**단점:**
- 지원 모델 수가 상대적으로 적음
- Unsloth 대비 단일 GPU에서 20-25% 느림
- 커뮤니티 규모가 상대적으로 작음
- 초보자에게 진입 장벽 있음

**적합한 경우:** PyTorch 네이티브 경험을 원하는 연구자, 멀티 노드 대규모 훈련, 커스텀 훈련 루프

#### LLaMA-Factory

**장점:**
- WebUI로 노코드 파인튜닝 (가장 쉬운 진입)
- 100+ 모델 지원 (Qwen3.5 포함, 2026.03 기준)
- Unsloth를 백엔드로 사용 가능 (양쪽 장점 결합)
- KTransformers SFT 백엔드 지원
- dataset_info.json으로 간단한 커스텀 데이터셋 추가
- 모델 병합/내보내기 기능 내장
- vLLM 배포 지원
- NVIDIA, Amazon 등 대기업에서 사용

**단점:**
- 고급 커스터마이징에 제약
- 복잡한 훈련 파이프라인에는 부적합
- 대규모 클러스터 환경에서의 확장성 제한

**적합한 경우:** 빠른 프로토타이핑, 비기술 전문가, 다양한 모델 실험

#### AutoTrain (HuggingFace)

**장점:**
- 완전한 노코드/로코드 접근
- HuggingFace 생태계 통합
- 자동 하이퍼파라미터 튜닝
- 클라우드 기반 훈련 가능

**단점:**
- 세밀한 제어 불가
- 비용 발생 (HuggingFace 인프라)
- 고급 훈련 기법 제한
- 로컬 GPU 활용 제한적

**적합한 경우:** ML 전문 지식 없이 빠르게 모델 파인튜닝, HuggingFace 에코시스템 활용

### 2.3 프레임워크 선택 가이드

```
단일 GPU + 최대 성능? → Unsloth
멀티 GPU + 다양한 기법? → Axolotl
PyTorch 네이티브 + 연구? → Torchtune
노코드 + 빠른 시작? → LLaMA-Factory
완전 자동화? → AutoTrain
LLaMA-Factory + 속도? → LLaMA-Factory (Unsloth 백엔드)
```

---

## 3. 실전 팁 & 트러블슈팅

### 3.1 흔한 문제와 해결법

#### OOM (Out of Memory) 오류
```
해결법:
1. use_gradient_checkpointing = "unsloth" 활성화
2. load_in_4bit = True 사용
3. max_seq_length 줄이기
4. per_device_train_batch_size = 1로 감소
5. gradient_accumulation_steps 증가 (배치 효과 유지)
6. unsloth_tiled_mlp = True 시도
7. gpu_memory_utilization 값 낮추기 (GRPO의 경우)
```

#### 과적합 (Overfitting)
```
해결법:
1. 학습률 낮추기 (2e-5 -> 1e-5)
2. 에포크 수 줄이기 (보통 1-3 에포크 권장)
3. weight_decay 추가 (0.01-0.1)
4. 데이터셋 다양성 확보
5. 검증 손실 모니터링으로 조기 중단
6. LoRA rank 줄이기 (64 -> 16)
```

#### Catastrophic Forgetting (치명적 망각)
```
해결법:
1. LoRA/QLoRA 사용 (전체 파라미터 업데이트 방지)
2. 낮은 학습률 사용
3. 원본 데이터 일부를 훈련에 포함
4. Spectrum 기법: SNR 기반 레이어 선택적 동결
```

#### 4bit 모델 GGUF 변환 실패
```
해결법:
1. Unsloth가 자동 다운로드하는 llama.cpp 사용
2. 기존 llama.cpp 삭제 후 재설치
3. q4_k_m 실패 시 f16으로 우선 변환 후 양자화
4. maximum_memory_usage 값 조절
```

#### 훈련 손실이 감소하지 않음
```
해결법:
1. 학습률 확인 (너무 낮거나 높지 않은지)
2. 데이터셋 형식 확인 (chat template 올바른지)
3. LoRA target_modules 확인
4. gradient_accumulation_steps 조절
5. 데이터셋 품질 확인 (중복, 노이즈 제거)
```

### 3.2 최적의 학습률 스케줄링 전략

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    # 학습률 설정
    learning_rate = 2e-4,          # QLoRA 일반적 시작점
    # learning_rate = 5e-5,        # DPO/GRPO용
    # learning_rate = 2e-5,        # 풀 파인튜닝용

    # 스케줄러
    lr_scheduler_type = "cosine",  # 권장: cosine decay
    # "linear", "cosine", "cosine_with_restarts", "constant_with_warmup"

    # 워밍업
    warmup_steps = 5,              # 또는 warmup_ratio = 0.03
    # 총 스텝의 3-10% 워밍업 권장

    # 에포크/스텝
    num_train_epochs = 1,          # 소규모 데이터: 3, 대규모: 1
    # max_steps = 1000,            # 스텝 기반 제어

    # 배치 크기
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 4,  # 유효 배치 = 2 * 4 = 8
)
```

**학습률 가이드라인:**
| 방법 | 권장 학습률 | 비고 |
|------|------------|------|
| QLoRA SFT | 1e-4 ~ 3e-4 | rank 16-64 |
| LoRA SFT | 1e-4 ~ 2e-4 | |
| Full Fine-tuning | 1e-5 ~ 5e-5 | 주의: 과적합 위험 |
| DPO | 1e-5 ~ 5e-5 | 낮은 LR 필수 |
| GRPO | 5e-6 ~ 5e-5 | 최소 300 스텝 권장 |

### 3.3 체크포인트 관리 및 훈련 재개

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir = "outputs",

    # 체크포인트 저장
    save_strategy = "steps",       # "steps", "epoch", "no"
    save_steps = 100,              # N 스텝마다 저장
    save_total_limit = 3,          # 최대 체크포인트 수 (디스크 절약)

    # 최적 모델 저장
    load_best_model_at_end = True,
    metric_for_best_model = "eval_loss",

    # 평가
    eval_strategy = "steps",
    eval_steps = 100,

    # 로깅
    logging_steps = 10,
    report_to = "none",            # "wandb", "tensorboard"
)

# 체크포인트에서 훈련 재개
trainer.train(resume_from_checkpoint = "outputs/checkpoint-500")

# 또는 최신 체크포인트에서 자동 재개
trainer.train(resume_from_checkpoint = True)
```

### 3.4 훈련 중 메모리 프로파일링

```python
import torch

# 기본 VRAM 확인
print(f"할당된 VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
print(f"예약된 VRAM: {torch.cuda.memory_reserved()/1024**3:.2f} GB")
print(f"최대 할당 VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

# 상세 메모리 요약
print(torch.cuda.memory_summary())

# torch.profiler 사용 (상세 분석)
from torch.profiler import profile, record_function, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    # 훈련 스텝 1회 실행
    outputs = model(**batch)
    loss = outputs.loss
    loss.backward()

print(prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=10))
```

**모니터링 핵심 지표:**
- Training Loss: 꾸준히 감소해야 함
- Validation Loss: 과적합 감지 (train loss는 내려가는데 val loss가 올라가면 과적합)
- Gradient Norms: 폭발/소실 감지 (일반적으로 1.0 이하 유지)
- Learning Rate: 스케줄러에 따라 변화 확인
- DPO/GRPO 특수 지표:
  - KL Divergence: 토큰당 0.1-0.2 이하 유지
  - Reward Scores: 시간에 따라 증가해야 함
  - GRPO 보상 함수별 개별 로깅 (Unsloth 내장)

---

## 4. 참고 자료

### 공식 문서
- Unsloth 문서: https://unsloth.ai/docs
- Unsloth GitHub: https://github.com/unslothai/unsloth
- Axolotl GitHub: https://github.com/axolotl-ai-cloud/axolotl
- Torchtune: https://pytorch.org/torchtune
- LLaMA-Factory: https://github.com/hiyouga/LlamaFactory

### 주요 참고 블로그/아티클
- Hyperbolic 프레임워크 비교: https://www.hyperbolic.ai/blog/comparing-finetuning-frameworks
- Modal 프레임워크 비교: https://modal.com/blog/fine-tuning-llms
- W&B 벤치마크: https://wandb.ai/augmxnt/train-bench/reports/Trainer-performance-comparison
- Unsloth Dynamic 2.0 GGUFs: https://unsloth.ai/blog/dynamic-v2
- Unsloth GRPO 가이드: https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide
- Unsloth 500K 컨텍스트 파인튜닝: https://unsloth.ai/docs/blog/500k-context-length-fine-tuning
