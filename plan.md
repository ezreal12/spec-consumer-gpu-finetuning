# 프로젝트 명세: 가정용 GPU 소형 LLM 도메인 특화 파인튜닝

**작성일:** 2026-03-04
**버전:** 1.0
**분류:** 기술 프로젝트 명세

---

## 프로젝트 개요

### 목적

가정용 소비자 GPU(RTX 3060~4090)를 활용하여 소형 LLM(7B~13B 파라미터)을 특정 도메인에 특화 파인튜닝함으로써, 범용 대형 API 모델(GPT-4, Claude)에 의존하지 않고 독립적이고 비용 효율적인 도메인 전문 AI를 구축한다.

### 목표

1. 가정용 GPU 환경에서 QLoRA 기반 파인튜닝 파이프라인을 완전 구축한다.
2. 특정 도메인(의료, 법률, 코딩, 고객지원 등)에서 GPT-4 수준의 성능을 달성한다.
3. 훈련된 모델을 GGUF 형식으로 변환하여 Ollama 또는 llama.cpp로 로컬 배포한다.
4. 클라우드 GPU 의존도를 최소화하고 민감한 도메인 데이터를 로컬에서 보호한다.

### 기대 성과

| 성과 항목 | 목표치 |
|----------|------|
| 도메인 특화 정확도 | 파인튜닝 전 대비 30% 이상 향상 |
| 클라우드 API 비용 절감 | 추론 비용 90% 절감 (자체 서빙 시) |
| 모델 크기 | 7B~13B (실용적 성능과 자원 소모의 균형) |
| 응답 속도 | RTX 4060 기준 40+ tokens/sec (GGUF Q4_K_M 추론) |
| 데이터 프라이버시 | 100% 로컬 처리 |

**벤치마크 참고:**
- 의료 도메인: John Snow Labs 8B 모델이 GPT-4o/4.5 대비 임상 관련성 2.5배 선호도 달성 (2025)
- 의료 코딩: Llama 파인튜닝 후 ICD 정확도 0.01% → 98.83% 달성 (2025)
- 고객지원: 진단 정확도 35% 향상, 사용자 만족도 72% → 91% 상승 (Llama-2 사례)

---

## 최소 하드웨어 사양

> 기준: "무난하게 수행 가능한 최소 사양" — 실험적으로 가능한 절대 최소가 아닌, 안정적 파인튜닝이 가능한 현실적 최소 기준.

### 7B 모델 파인튜닝 기준 (QLoRA 4bit)

| 구성 요소 | 최소 사양 | 권장 모델 |
|---------|---------|---------|
| **GPU** | VRAM 8GB | NVIDIA RTX 4060 8GB |
| **CPU** | 8코어, 3.0 GHz 이상 | Intel Core i7-12700 / Ryzen 7 5800X |
| **RAM** | 32GB DDR4 | 32GB DDR4-3200 |
| **저장공간** | NVMe SSD 500GB 이상 | 1TB NVMe SSD |

**GPU VRAM 사용량 실측 (Unsloth 공식, QLoRA 4bit):**

- 7B 모델: 최소 5 GB VRAM, 피크 사용량 약 7 GB (batch=2, seq_len=2048, fp16, PagedAdamW)
- RTX 4060 8GB 기준: 배치 크기 1~2, 시퀀스 길이 2048, fp16 precision 사용 시 VRAM 피크 8.1 GB
- 처리량: 최대 628 tokens/sec (훈련 중)

**주의사항:**
- 8GB GPU에서는 반드시 fp16 사용 (bf16은 동일 하드웨어에서 43% 처리량 감소)
- `use_gradient_checkpointing = "unsloth"` 필수 설정
- max_seq_length는 2048 이하로 제한 (더 길면 OOM 위험)

### 13B 모델 파인튜닝 기준 (QLoRA 4bit)

| 구성 요소 | 최소 사양 | 권장 모델 |
|---------|---------|---------|
| **GPU** | VRAM 12GB | NVIDIA RTX 3060 12GB 또는 RTX 4070 12GB |
| **CPU** | 8코어, 3.2 GHz 이상 | Intel Core i7-13700 / Ryzen 7 7700X |
| **RAM** | 32GB DDR4/DDR5 | 64GB DDR5 |
| **저장공간** | NVMe SSD 1TB | 2TB NVMe SSD |

**GPU VRAM 사용량 실측 (QLoRA 4bit):**

- 13B 모델: 최소 8.5~10 GB VRAM
- RTX 3060 12GB 기준: 배치 크기 2, 시퀀스 길이 2048 설정 시 여유 있게 가능

### 비고: GPU별 파인튜닝 가능 최대 모델 크기

| GPU | VRAM | QLoRA 최대 모델 | LoRA 16bit 최대 |
|-----|------|----------------|----------------|
| RTX 3060 | 8 GB | 7B~8B | 불가 (VRAM 부족) |
| RTX 3060 | 12 GB | 13B | 7B |
| RTX 3070 | 8 GB | 7B~8B | 불가 |
| RTX 4060 | 8 GB | 7B~8B | 불가 |
| RTX 4060 Ti | 16 GB | 13B~14B | 7B |
| RTX 4070 | 12 GB | 13B | 7B |
| RTX 3090 | 24 GB | 27B~32B | 13B |
| RTX 4090 | 24 GB | 27B~32B | 13B |

---

## GPU 등급별 파인튜닝 가능 모델 가이드

### 8GB VRAM (RTX 3060 8GB / RTX 4060 8GB)

**파인튜닝 가능 모델:**

| 모델 크기 | QLoRA 4bit VRAM 사용량 | 가능 여부 |
|----------|----------------------|---------|
| 1.7B~3B | 3~4 GB | 쉽게 가능 |
| 7B~8B | 5~7 GB | 가능 (batch=1~2) |
| 9B~11B | 7~8.5 GB | 가능 (gradient checkpointing 필수) |
| 14B | 8.5 GB | 제한적 가능 (최소 설정만) |
| 27B+ | 22 GB+ | 불가 |

**Unsloth 공식 VRAM 요구량 (QLoRA 4bit):**
- 3B: 3.5 GB / 7B: 5 GB / 8B: 6 GB / 9B: 6.5 GB / 11B: 7.5 GB / 14B: 8.5 GB

**권장 설정:**
```
max_seq_length = 2048
per_device_train_batch_size = 1~2
gradient_accumulation_steps = 4~8
fp16 = True  (bf16 사용 금지)
optim = "paged_adamw_8bit"
```

**권장 작업:** 3B~7B 모델 도메인 특화 (고객지원, 간단한 Q&A)

---

### 12GB VRAM (RTX 3060 12GB / RTX 4070 12GB)

**파인튜닝 가능 모델:**

| 모델 크기 | 방법 | VRAM 사용량 | 비고 |
|----------|------|-----------|------|
| 7B~8B | QLoRA 4bit | 5~7 GB | 여유 있음 |
| 13B | QLoRA 4bit | 10~11 GB | 가능 |
| 14B~27B | QLoRA 4bit | 11~22 GB | 제한적 |
| 7B | LoRA 16bit | ~10 GB | 가능 |

**권장 설정:**
```
max_seq_length = 4096
per_device_train_batch_size = 2~4
gradient_accumulation_steps = 4
optim = "paged_adamw_8bit"
```

**Unsloth 컨텍스트 길이 (12GB):** 21,848 토큰 (Hugging Face + FA2의 22배)

**권장 작업:** 7B~13B 모델 파인튜닝 (의료, 법률, 코딩 도메인)

---

### 16GB VRAM (RTX 4060 Ti 16GB / RTX 4080 16GB)

**파인튜닝 가능 모델:**

| 모델 크기 | 방법 | 비고 |
|----------|------|------|
| 7B~14B | QLoRA 4bit | 여유 있게 가능 |
| 7B~14B | LoRA 16bit | 가능 |
| 27B | QLoRA 4bit | 가능 |

**권장 설정:**
```
max_seq_length = 4096~8192
per_device_train_batch_size = 4
gradient_accumulation_steps = 4
```

**Unsloth 컨텍스트 길이 (16GB):** 40,724 토큰 (Hugging Face + FA2의 15배)

**권장 작업:** 14B~27B QLoRA 파인튜닝, 긴 컨텍스트 도메인 (법률 문서, 기술 매뉴얼)

---

### 24GB VRAM (RTX 3090 / RTX 4090)

**파인튜닝 가능 모델:**

| 모델 크기 | 방법 | 배치 크기 | 비고 |
|----------|------|---------|------|
| 7B~13B | LoRA 16bit | 4~8 | 넉넉하게 가능 |
| 27B~32B | QLoRA 4bit | 4~8 | 가능 |
| 70B | QLoRA 4bit | 1 | 멀티 GPU 권장 (단일 GPU 한계) |

**처리량 (RTX 4090 기준):**
- 8B 모델 Q4_K_M 추론: 128 tokens/sec
- 훈련 처리량: RTX 4060 대비 약 2배

**Unsloth 컨텍스트 길이 (24GB):** 78,475 토큰

**권장 작업:** 모든 소형 LLM 파인튜닝, 27B~32B 모델 도메인 특화

---

## 소프트웨어 스택

### 운영체제 및 드라이버

| 구성 요소 | 권장 버전 | 비고 |
|---------|---------|------|
| **OS** | Ubuntu 22.04 LTS 또는 24.04 LTS | Windows WSL2 대안 가능 |
| **NVIDIA 드라이버** | 550+ (CUDA 12.4+ 지원) | `nvidia-smi` 확인 |
| **CUDA** | 12.1 또는 12.4 | Unsloth 공식 지원 버전 |
| **cuDNN** | 9.x (CUDA 12.x 대응) | 자동 설치 권장 |

### Python 환경

| 라이브러리 | 버전 | 용도 |
|---------|-----|------|
| **Python** | 3.10 또는 3.11 | 런타임 |
| **PyTorch** | 2.4+ | 딥러닝 프레임워크 |
| **CUDA Toolkit** | 12.1 또는 12.4 | GPU 컴퓨팅 |

### 핵심 파인튜닝 라이브러리

| 라이브러리 | 버전 | 용도 |
|---------|-----|------|
| **Unsloth** | 최신 (2025.11+) | 파인튜닝 엔진 (속도 2~5x, VRAM 70% 절감) |
| **Transformers** | 4.45+ | 모델 로딩/추론 |
| **PEFT** | 0.13+ | LoRA/QLoRA 구현 |
| **TRL** | 0.12+ | SFTTrainer, DPO, GRPO |
| **bitsandbytes** | 0.44+ | 4/8비트 양자화 (QLoRA 필수) |
| **accelerate** | 0.34+ | 멀티 GPU, Mixed Precision |
| **datasets** | 3.x | 데이터셋 로딩/처리 |
| **einops** | 최신 | 텐서 연산 |
| **xformers** | 최신 (선택) | FlashAttention 대안 |

### 설치 명령

```bash
# Conda 환경 생성 (권장)
conda create -n finetuning python=3.11 -y
conda activate finetuning

# PyTorch + CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Unsloth (RTX 30xx Ampere 이상, CUDA 12.1)
pip install unsloth[cu121-ampere]

# 핵심 라이브러리
pip install transformers accelerate datasets trl peft bitsandbytes einops

# 배포 도구
pip install llama-cpp-python  # GGUF 변환/추론
```

### 배포 스택

| 도구 | 용도 |
|-----|------|
| **llama.cpp** | GGUF 모델 CPU/GPU 혼합 추론 |
| **Ollama** | 로컬 LLM 서버 (가장 간편) |
| **vLLM** | 고성능 배치 서빙 (RTX 3090/4090) |
| **Open-WebUI** | 웹 인터페이스 (Ollama 연동) |

---

## 파인튜닝 기법 선택 가이드

### QLoRA vs LoRA vs 풀 파인튜닝 비교

| 항목 | 풀 파인튜닝 | LoRA (16bit) | QLoRA (4bit) |
|-----|-----------|-------------|-------------|
| **VRAM 요구량 (7B)** | 52 GB+ | ~8 GB | ~5~6 GB |
| **훈련 속도** | 가장 빠름 | 보통 | 약간 느림 |
| **성능 (도메인 특화)** | 최고 | 우수 | 거의 동일 |
| **기반 지식 보존** | 낮음 (CF 위험) | 높음 | 높음 |
| **가정용 GPU 적합성** | 불가 | 12GB+ | 8GB+ |
| **권장 상황** | 서버급 GPU | RTX 3090/4090 | 모든 가정용 GPU |

**결론:** 가정용 GPU에서는 QLoRA가 유일한 현실적 선택.
- 7B 풀 파인튜닝: 40~60 GB VRAM 필요 → 가정용 GPU 절대 불가
- QLoRA는 정확도 손실 0%로 풀 파인튜닝 성능의 95% 이상 달성 가능 (Unsloth 검증)

---

### LoRA Rank/Alpha 선택 기준

| 파라미터 | 권장값 | 설명 |
|---------|------|------|
| `r` (rank) | **16** (기본 시작) | 학습 가능 파라미터 수 제어 |
| `lora_alpha` | r과 동일 또는 2배 | 스케일링 계수 (alpha/rank = 1~2 유지) |
| `lora_dropout` | **0** | 오버피팅 위험 없으면 0이 최적 |
| `target_modules` | 모든 선형 레이어 | q, k, v, o, gate, up, down proj 전부 포함 |
| `use_rslora` | True (선택) | sqrt(r) 스케일링 → 더 안정적 학습 |

**rank 선택 상세 가이드:**

| rank 범위 | 적합한 상황 |
|---------|-----------|
| r = 4~8 | 단순 스타일 조정, 사전 학습과 유사한 작업 |
| r = 16~32 | 대부분의 도메인 특화 파인튜닝 (기본값으로 시작 권장) |
| r = 64~128 | 복잡한 도메인 적응, 다양하고 대규모의 데이터셋 |

**NeurIPS 2025 연구 (AuroRA):** 낮은 rank의 병목을 비선형 매핑으로 극복 시, LoRA 파라미터의 6.18~25%만으로 전체 파인튜닝 성능 달성 또는 초과 가능.

---

### 옵티마이저 선택

| 옵티마이저 | VRAM 효율 | 권장 상황 |
|----------|---------|---------|
| `paged_adamw_8bit` | 매우 좋음 ★★★★★ | **8GB GPU 필수** — AdamW 대비 25% 처리량 향상 |
| `adamw_bnb_8bit` | 좋음 ★★★★ | 일반적 사용, 12GB+ |
| `adamw_torch` | 보통 ★★★ | VRAM 여유 있을 때 (24GB) |
| `sgd` | 약간 좋음 ★★★ | LoRA 낮은 rank에서 차이 미미 |

---

### SFT vs DPO vs GRPO 선택 기준

| 기법 | 원리 | 데이터 형식 | 권장 상황 |
|-----|------|-----------|---------|
| **SFT** (Supervised Fine-Tuning) | 정답 예시 직접 학습 | instruction-output 쌍 | 도메인 지식 주입 첫 번째 단계, 항상 필요 |
| **DPO** (Direct Preference Optimization) | 좋은/나쁜 응답 비교 학습 | (prompt, chosen, rejected) 쌍 | SFT 이후 응답 품질 정렬, 보상 모델 불필요 |
| **GRPO** (Group Relative Policy Optimization) | 그룹 기반 이점 추정 | 검증 가능한 보상 함수 | 수학/추론 능력 향상, DeepSeek R1 방식 |

**권장 파이프라인:**
1. **SFT 먼저** → 도메인 지식 및 응답 형식 학습
2. **DPO 추가 (선택)** → 창작/고객지원처럼 주관적 품질이 중요한 경우
3. **GRPO 추가 (선택)** → 수학/추론/코딩처럼 정답이 명확한 경우

**도메인별 권장 기법:**

| 도메인 | 권장 기법 | 이유 |
|------|---------|------|
| 고객 지원 | SFT + QLoRA | 작은 모델에 적합, 단순 패턴 학습 |
| 의료/법률 | SFT + QLoRA (7B~13B) | 정확한 사실 기반 응답 필요 |
| 코드 생성 | SFT + LoRA (Qwen, Llama) | 코드 특화 모델과 시너지 |
| 창작/글쓰기 | SFT + DPO | 선호도 기반 품질 향상 |
| 수학/추론 | SFT + GRPO/RLVR | 검증 가능한 보상 함수 활용 |

---

## 데이터 준비 가이드

### 최소 데이터량 (도메인별)

| 도메인 | 최소 | 권장 | 풍부 |
|------|-----|------|-----|
| 단순 스타일 조정 | 100건 | 500건 | 1,000건+ |
| 고객 지원 | 100~1,000건 | 2,000~5,000건 | 10,000건+ |
| 코드 생성 | 500건 | 2,000건 | 5,000건+ |
| 창작/글쓰기 | 500~2,000건 | 3,000건 | 5,000건+ |
| 의료/법률 (복잡) | 1,000~5,000건 | 10,000건 | 50,000건+ |
| 수학/추론 | 1,000건 | 5,000건 | 10,000건+ |

**핵심 원칙:** 고품질 1,000건 > 저품질 10,000건. 30B 파라미터 + 탁월한 도메인 데이터 > 500B 범용 모델 (해당 도메인에서).

### 데이터 형식

**Alpaca 형식 (단순, 권장):**
```json
{
  "instruction": "다음 의학 질문에 답하시오:",
  "input": "고혈압에 좋은 음식은 무엇인가요?",
  "output": "고혈압 환자에게 권장되는 음식으로는 칼륨이 풍부한 바나나, 아보카도, 저염식품, 오메가-3 지방산이 풍부한 연어 등이 있습니다..."
}
```

**ShareGPT 형식 (멀티턴 대화, 권장):**
```json
{
  "conversations": [
    {"from": "human", "value": "고혈압에 좋은 음식은?"},
    {"from": "gpt", "value": "칼륨이 풍부한 식품이 좋습니다..."},
    {"from": "human", "value": "구체적인 식단 계획을 알려주세요"},
    {"from": "gpt", "value": "하루 식단 예시: 아침은..."}
  ]
}
```

### 데이터 품질 기준

**필수 체크리스트:**
1. 도메인 전문가 검토 데이터 수집 (또는 GPT-4 생성 후 전문가 검증)
2. 형식 일관성 확인 (입력/출력 구조 통일)
3. 데이터 증강 (패러프레이징, 합성 데이터 생성 — 합성 데이터가 지식 구성 능력 교육에 효과적)
4. 훈련/검증 세트 분리 (9:1 또는 8:2)
5. 토큰 길이 분포 확인 (`max_seq_length` 설정에 활용)
6. 중복 제거, 저품질 필터링 (단답형, 오류 데이터 제거)
7. 편향 및 유해 콘텐츠 스크리닝

**합성 데이터 활용:**
- 큐레이션된 데이터셋: 토크나이제이션 비용 70% 절감, 에너지 80% 절감 (2025 연구)
- GPT-4/Claude로 생성한 합성 데이터 + 전문가 검토 = 실용적 대안

---

## 베이스 모델 선택 가이드

### 도메인별 추천 베이스 모델

| 모델 | 크기 | 특화 분야 | 라이선스 | 추천 이유 |
|-----|-----|---------|---------|---------|
| **Llama 3.1 8B Instruct** | 8B | 범용, 고객지원, 의료 | Meta Llama 3 | 강력한 범용 성능, 풍부한 파인튜닝 사례 |
| **Llama 3.2 3B Instruct** | 3B | 모바일/엣지, 고객지원 | Meta Llama 3 | 8GB VRAM에서도 여유, 빠른 추론 |
| **Qwen3 8B** | 8B | 수학, 코딩, 추론 | Apache 2.0 | 수학/코드 특화 우수, 상업적 이용 자유 |
| **Mistral 7B Instruct** | 7B | 유럽어, 범용 | Apache 2.0 | 상업적 이용 자유, 다국어 강점 |
| **Phi-3.5 Mini** | 3.8B | 추론, 수학 | MIT | 소형 대비 강력한 추론, 완전 자유 라이선스 |
| **Gemma 3 9B** | 9B | Google 생태계, 범용 | Gemma | Google 지원, 안전성 우수 |
| **DeepSeek-R1 7B** | 7B | 추론, 단계별 사고 | MIT | Chain-of-Thought 특화, MIT 라이선스 |

### 도메인별 1순위 추천

| 도메인 | 1순위 모델 | 이유 |
|------|---------|------|
| 의료/법률 | Llama 3.1 8B | 사실 기반 응답 강점, 대규모 사례 축적 |
| 코드 생성 | Qwen3 8B | 코드/수학 특화 설계, Apache 2.0 |
| 고객 지원 | Llama 3.2 3B | 가볍고 빠름, 8GB GPU에서 여유 |
| 수학/추론 | DeepSeek-R1 7B | Chain-of-Thought 내재화, MIT |
| 창작/글쓰기 | Mistral 7B | 다양한 문체, 자유 라이선스 |

### 라이선스 고려사항

| 라이선스 | 상업적 이용 | 재배포 | 주의사항 |
|---------|----------|------|---------|
| **Apache 2.0** | 자유 | 자유 | 가장 이상적 (Qwen3, Mistral 7B) |
| **MIT** | 자유 | 자유 | 가장 자유로움 (Phi-3.5, DeepSeek-R1) |
| **Meta Llama 3** | 조건부 | 조건부 | 월 활성 사용자 7억 이상 시 별도 라이선스 필요 |
| **Gemma** | 조건부 | 조건부 | Google ToS 준수 필요 |

---

## 구현 단계 (Phase별)

### Phase 1: 환경 설정 (예상 소요 시간: 2~4시간)

**1.1 시스템 준비**
```bash
# NVIDIA 드라이버 확인
nvidia-smi

# CUDA 버전 확인
nvcc --version

# Ubuntu 22.04 기준 CUDA 12.1 설치
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-12-1
```

**1.2 Python 환경 구성**
```bash
# Miniconda 설치 (없을 경우)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 파인튜닝 전용 환경 생성
conda create -n finetuning python=3.11 -y
conda activate finetuning

# PyTorch + CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Unsloth + 핵심 라이브러리
pip install unsloth[cu121-ampere]
pip install transformers accelerate datasets trl peft bitsandbytes einops
```

**1.3 환경 검증**
```python
import torch
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

import unsloth
print(f"Unsloth 버전: {unsloth.__version__}")
```

---

### Phase 2: 데이터 준비 (예상 소요 시간: 수일~수주)

**2.1 데이터 수집 전략**

옵션 A — 직접 수집:
```
- 도메인 전문가 인터뷰/Q&A 수집
- 기존 문서/매뉴얼에서 instruction-output 쌍 생성
- 공개 도메인 데이터셋 활용 (Hugging Face Hub)
```

옵션 B — 합성 데이터 생성:
```python
# GPT-4/Claude API로 합성 데이터 생성 예시
import openai

def generate_synthetic_data(topic, num_samples=100):
    samples = []
    for _ in range(num_samples):
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": f"{topic} 도메인의 Q&A 쌍 1개를 JSON 형식으로 생성하세요. "
                           f'{{"instruction": "...", "input": "...", "output": "..."}}'
            }]
        )
        samples.append(response.choices[0].message.content)
    return samples
```

**2.2 데이터 전처리**
```python
from datasets import Dataset
import json

# Alpaca 형식으로 데이터 로드
def load_alpaca_dataset(file_path):
    with open(file_path) as f:
        data = json.load(f)

    def format_prompt(example):
        if example["input"]:
            return f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
        return f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"

    dataset = Dataset.from_list(data)
    dataset = dataset.map(lambda x: {"text": format_prompt(x)})
    return dataset.train_test_split(test_size=0.1)
```

---

### Phase 3: 파인튜닝 실행 — Unsloth QLoRA 기반 (예상 소요 시간: 1~24시간)

상세 코드는 [핵심 구현 코드] 섹션 참조.

**훈련 시간 예상 (7B 모델, 1,000건 데이터, 3 에포크 기준):**

| GPU | 예상 훈련 시간 |
|-----|------------|
| RTX 4060 (8GB) | 1~3시간 |
| RTX 3060 12GB | 2~4시간 |
| RTX 4090 (24GB) | 30분~1시간 |

---

### Phase 4: 평가 및 검증

**4.1 정량적 평가**
```python
from unsloth import FastLanguageModel

# 추론 모드 전환 (Unsloth 2x 빠른 추론)
FastLanguageModel.for_inference(model)

# 테스트 세트 평가
test_prompts = load_test_set()
results = []
for prompt in test_prompts:
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.1)
    results.append(tokenizer.decode(outputs[0], skip_special_tokens=True))

# 도메인 정확도 측정
accuracy = evaluate_domain_accuracy(results, ground_truth)
print(f"도메인 정확도: {accuracy:.2%}")
```

**4.2 정성적 평가 방법:**
- **Human Eval:** 도메인 전문가가 직접 응답 품질 평가 (1~5점)
- **LLM-as-a-Judge:** GPT-4로 파인튜닝 전/후 응답 비교 평가
- **도메인 벤치마크:** 분야별 표준 테스트 세트 (의료: MedQA, 코딩: HumanEval)
- **BLEU/ROUGE:** 텍스트 생성 태스크 자동 평가

---

### Phase 5: 모델 병합 및 배포 — GGUF 변환 포함

**5.1 LoRA 어댑터 병합**
```python
# LoRA 어댑터를 기반 모델에 병합 (배포용)
model.save_pretrained_merged(
    "merged_model",
    tokenizer,
    save_method="merged_16bit"  # 또는 "merged_4bit_forced"
)
```

**5.2 GGUF 변환 (Ollama/llama.cpp 배포용)**
```python
# GGUF 변환 (Unsloth 내장 기능 활용)
model.save_pretrained_gguf(
    "model_gguf",
    tokenizer,
    quantization_method="q4_k_m"  # 권장: 품질과 크기의 균형
)
# 다른 양자화 옵션: "q2_k" (최소 크기), "q5_k_m" (높은 품질), "q8_0" (거의 손실 없음)
```

**5.3 Ollama 배포**
```bash
# Modelfile 생성
cat > Modelfile << 'EOF'
FROM ./model_gguf/model-Q4_K_M.gguf
SYSTEM "당신은 [도메인] 전문 AI 어시스턴트입니다. 정확하고 전문적인 답변을 제공합니다."
PARAMETER temperature 0.1
PARAMETER top_p 0.9
EOF

# Ollama 모델 등록 및 실행
ollama create my-domain-model -f Modelfile
ollama run my-domain-model
```

**5.4 llama.cpp 서버 배포**
```bash
# llama-server 실행 (OpenAI 호환 API)
./llama-server \
  -m model_gguf/model-Q4_K_M.gguf \
  --port 8080 \
  --n-gpu-layers 35 \
  --ctx-size 4096
```

---

## 핵심 구현 코드

### Unsloth QLoRA 전체 파이프라인 예시

```python
# ============================================================
# 가정용 GPU 도메인 특화 파인튜닝 — 전체 파이프라인
# 대상: RTX 4060 8GB 기준 (7B QLoRA 파인튜닝)
# ============================================================

from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
import torch

# ----------------------------------------------------------
# 1. 모델 로드 (4bit 양자화 — QLoRA 핵심)
# ----------------------------------------------------------
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.1-8B-Instruct",  # 또는 "unsloth/Qwen3-8B"
    max_seq_length = 2048,          # 8GB GPU: 2048 권장 (더 길면 OOM 위험)
    dtype = None,                   # None = 자동 선택 (fp16으로 설정됨)
    load_in_4bit = True,            # QLoRA 필수 설정
)

# ----------------------------------------------------------
# 2. LoRA 어댑터 구성
# ----------------------------------------------------------
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,                         # LoRA rank (기본값으로 시작)
    target_modules = [              # 모든 선형 레이어 대상 (성능 최적)
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_alpha = 16,                # alpha = rank와 동일 (alpha/rank = 1)
    lora_dropout = 0,               # 0이 최적 (Unsloth 공식 권장)
    bias = "none",
    use_gradient_checkpointing = "unsloth",  # 긴 컨텍스트/메모리 절약 필수
    random_state = 42,
    use_rslora = False,             # True로 하면 sqrt(r) 스케일링 → 더 안정적
)

# ----------------------------------------------------------
# 3. 데이터셋 로드 및 전처리
# ----------------------------------------------------------
dataset = load_dataset("json", data_files="domain_data.json", split="train")

# Alpaca 프롬프트 포맷 적용
def format_alpaca_prompt(example):
    if example.get("input"):
        return {
            "text": f"### Instruction:\n{example['instruction']}\n\n"
                    f"### Input:\n{example['input']}\n\n"
                    f"### Response:\n{example['output']}"
        }
    return {
        "text": f"### Instruction:\n{example['instruction']}\n\n"
                f"### Response:\n{example['output']}"
    }

dataset = dataset.map(format_alpaca_prompt)

# ----------------------------------------------------------
# 4. 훈련 설정 (8GB GPU 최적화)
# ----------------------------------------------------------
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    dataset_num_proc = 2,
    args = TrainingArguments(
        per_device_train_batch_size = 2,        # 8GB GPU: 1~2
        gradient_accumulation_steps = 4,         # 유효 배치 크기 = 2×4 = 8
        warmup_steps = 5,                        # 전체 steps의 5~10%
        num_train_epochs = 3,                    # 1~3 에포크 (오버피팅 방지)
        learning_rate = 2e-4,                    # QLoRA 표준 학습률
        fp16 = True,                             # 8GB GPU: fp16 필수 (bf16 비권장)
        bf16 = False,                            # RTX 4060에서 43% 처리량 감소
        logging_steps = 1,
        optim = "paged_adamw_8bit",              # 8GB GPU: 필수 (25% 처리량 향상)
        weight_decay = 0.01,
        lr_scheduler_type = "cosine",            # cosine 또는 linear
        seed = 42,
        output_dir = "outputs",
        save_strategy = "epoch",
        evaluation_strategy = "no",             # 검증 세트 있으면 "epoch"으로 변경
    ),
)

# ----------------------------------------------------------
# 5. 훈련 실행
# ----------------------------------------------------------
trainer_stats = trainer.train()
print(f"훈련 완료: {trainer_stats.metrics}")

# ----------------------------------------------------------
# 6. 모델 저장
# ----------------------------------------------------------
# LoRA 어댑터만 저장 (재훈련용, 경량)
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")

# 병합 후 저장 (배포용 — 추론 레이턴시 0)
model.save_pretrained_merged("merged_model", tokenizer, save_method="merged_16bit")

# GGUF 변환 (Ollama/llama.cpp 배포용)
model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method="q4_k_m")

print("파인튜닝 완료! 모델 저장됨: ./model_gguf/model-Q4_K_M.gguf")
```

### 하이퍼파라미터 설정 상세

| GPU | batch | grad_accum | seq_len | 유효 배치 | fp16/bf16 | 옵티마이저 |
|-----|-------|-----------|--------|---------|-----------|---------|
| 8GB | 1~2 | 4~8 | 2048 | 8~16 | fp16 필수 | paged_adamw_8bit |
| 12GB | 2~4 | 4 | 4096 | 8~16 | fp16 또는 bf16 | paged_adamw_8bit |
| 16GB | 4 | 4 | 4096~8192 | 16 | bf16 가능 | adamw_bnb_8bit |
| 24GB | 4~8 | 4 | 8192+ | 16~32 | bf16 권장 | adamw_torch |

### GGUF 변환 및 Ollama 배포 코드

```python
# GGUF 양자화 옵션 비교
quantization_options = {
    "q2_k":     "최소 파일 크기, 품질 손실 큼 (비권장)",
    "q4_k_m":   "권장 — 크기/품질 최적 균형 (7B → ~4.1GB)",
    "q5_k_m":   "높은 품질, q4_k_m보다 30% 큰 파일",
    "q8_0":     "거의 손실 없음, 파일 크기 큼 (7B → ~7.7GB)",
    "f16":      "완전 fp16, 병합 모델과 동일 품질"
}

# 여러 양자화 형식으로 동시 저장 (선택)
model.save_pretrained_gguf(
    "model_gguf",
    tokenizer,
    quantization_method=["q4_k_m", "q8_0"]  # 리스트로 여러 형식
)
```

```bash
#!/bin/bash
# Ollama 배포 자동화 스크립트

MODEL_NAME="my-domain-model"
GGUF_PATH="./model_gguf/model-Q4_K_M.gguf"
SYSTEM_PROMPT="당신은 [도메인] 전문 AI 어시스턴트입니다."

# Modelfile 생성
cat > Modelfile << EOF
FROM ${GGUF_PATH}
SYSTEM "${SYSTEM_PROMPT}"
PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
EOF

# Ollama 등록 및 테스트
ollama create ${MODEL_NAME} -f Modelfile
echo "배포 완료. 테스트 중..."
ollama run ${MODEL_NAME} "도메인 관련 질문을 입력하세요:"
```

---

## 성능 목표 (KPI)

### 도메인 벤치마크 목표

| KPI 항목 | 목표값 | 측정 방법 |
|---------|------|---------|
| 도메인 정확도 향상 | 파인튜닝 전 대비 +30% 이상 | 도메인 전용 테스트 세트 |
| Human Eval 점수 | 4.0/5.0 이상 | 전문가 평가 (5점 척도) |
| 할루시네이션 감소 | 파인튜닝 전 대비 -50% | 사실 검증 테스트 |
| 형식 준수율 | 95% 이상 | 출력 형식 자동 검증 |

**참고 벤치마크 사례:**
- 의료: John Snow Labs 8B → GPT-4o 대비 2.5배 선호도 (2025)
- 의료 코딩: Llama 파인튜닝 → ICD 정확도 0.01% → 98.83%
- 고객지원: 사용자 만족도 72% → 91%

### 훈련 속도 목표 (tokens/sec)

| GPU | 훈련 처리량 | 추론 속도 (GGUF Q4) |
|-----|-----------|-------------------|
| RTX 4060 8GB | 400~628 tok/s | 41~50 tok/s |
| RTX 3060 12GB | 300~500 tok/s | 35~45 tok/s |
| RTX 4070 12GB | 500~700 tok/s | 50~65 tok/s |
| RTX 4090 24GB | 800~1,200 tok/s | 128+ tok/s |

*훈련 처리량: arXiv 2509.12229 실측 (RTX 4060, 7B QLoRA 4bit, fp16, batch=2)*

### VRAM 사용량 목표

| 모델 | GPU | 목표 VRAM | 여유 |
|-----|-----|---------|-----|
| 7B QLoRA | RTX 4060 8GB | ≤ 8.0 GB | ≥ 100 MB |
| 7B QLoRA | RTX 3060 12GB | ≤ 8.0 GB | ≥ 4 GB |
| 13B QLoRA | RTX 3060 12GB | ≤ 11.0 GB | ≥ 1 GB |

---

## 비용 분석

### 가정용 GPU vs 클라우드 비교

**초기 투자 비용 (2025년 기준):**

| GPU 모델 | 가격 | VRAM | 용도 |
|---------|-----|------|------|
| RTX 3060 8GB (신품) | $300~350 | 8GB | 7B QLoRA 입문 |
| RTX 3060 12GB | $350~400 | 12GB | 13B QLoRA 권장 |
| RTX 4060 Ti 16GB | ~$499 | 16GB | 가격 대비 최우수 |
| RTX 3090 (중고) | $800~900 | 24GB | 27B QLoRA 가능 |
| RTX 4090 | ~$1,600 | 24GB | 최상위 소비자 |

**클라우드 GPU 시간당 비용:**

| 서비스 | GPU | 시간당 비용 |
|------|-----|----------|
| Thunder Compute | RTX A6000 | $0.27 |
| RunPod | RTX 4090 | $0.40~0.80 |
| Lambda Labs | A100 80GB | $1.50~2.50 |
| Google Cloud | H100 80GB | $2.50~4.00 |

### 손익분기점 계산

**예시: RTX 4060 Ti 16GB ($499) vs RunPod RTX 4090 ($0.60/시간)**

```
가정용 GPU 구입비: $499
RunPod 시간당 비용: $0.60

손익분기점: $499 ÷ $0.60 = 832시간 ≈ 5개월 (주 40시간 사용 기준)
```

**결론:**
- **단기 실험 (1개월 이내):** Google Colab 무료 (T4 16GB, 세션 제한 12시간) 또는 Kaggle (무료 주 30시간)
- **중기 프로젝트 (1~3개월):** RunPod ($0.40~0.80/시간) — 7B 모델 1,000건 3 에포크 = $0.50~1.00
- **장기 반복 훈련 (3개월+):** 가정용 GPU 구입이 경제적 (전기요금만 추가)
- **민감 도메인 데이터:** 가정용 GPU 필수 (의료/법률/금융 등 보안 요구)

**훈련 비용 예시 (전기요금 제외):**

| 시나리오 | 방법 | 예상 비용 |
|--------|-----|---------|
| 7B, 1,000건, 3 에포크 | 가정용 RTX 4060 | 전기요금만 (~$0.50) |
| 7B, 10,000건, 3 에포크 | RunPod RTX 4090 | $3~8 |
| 13B, 50,000건 | RunPod A100 | $50~200 |

---

## 트러블슈팅 가이드

### OOM (Out of Memory) 대처

**증상:** `CUDA out of memory` 오류 발생

**해결 순서 (효과 높은 순):**

1. `max_seq_length` 줄이기 (4096 → 2048 → 1024)
2. `per_device_train_batch_size` 줄이기 (2 → 1)
3. `gradient_accumulation_steps` 늘리기 (유효 배치 크기 유지)
4. `use_gradient_checkpointing = "unsloth"` 확인
5. `optim = "paged_adamw_8bit"` 사용 확인
6. `load_in_4bit = True` 확인 (QLoRA 필수)
7. GPU 캐시 비우기: `torch.cuda.empty_cache()`
8. 훈련 전 다른 GPU 프로세스 종료 (`nvidia-smi` 확인)

```python
# OOM 방지 체크리스트 코드
import torch

# GPU 캐시 초기화
torch.cuda.empty_cache()

# 현재 VRAM 사용량 확인
print(f"사용 중 VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print(f"예약된 VRAM: {torch.cuda.memory_reserved()/1e9:.2f} GB")

# 최대 메모리 설정 (OOM 전 경고를 위해)
# torch.cuda.set_per_process_memory_fraction(0.9)
```

**Unsloth 자동 최적화:** Unsloth의 `gradient_checkpointing="unsloth"` 설정 시 표준 방식 대비 VRAM 30% 추가 절약 가능.

---

### 학습 불안정 대처

**증상:** Loss가 NaN, 발산, 또는 전혀 감소하지 않음

| 증상 | 원인 | 해결책 |
|-----|-----|------|
| Loss NaN | 학습률 너무 높음 | `learning_rate` 절반으로 줄임 (2e-4 → 1e-4) |
| Loss 발산 | 그래디언트 폭발 | `max_grad_norm = 0.3` 추가 설정 |
| Loss 감소 없음 | 학습률 너무 낮음 | `learning_rate` 높임 또는 `warmup_steps` 줄임 |
| 학습 불규칙 | 배치 크기 작음 | `gradient_accumulation_steps` 늘려 유효 배치 확대 |
| Loss 초기부터 0 | 데이터 형식 오류 | EOS 토큰 확인, 프롬프트 형식 검증 |

```python
# 안정적 학습을 위한 추가 설정
TrainingArguments(
    ...
    max_grad_norm = 0.3,        # 그래디언트 클리핑
    warmup_ratio = 0.05,        # 전체의 5% warmup
    lr_scheduler_type = "cosine",
    seed = 42,
    dataloader_num_workers = 0,  # 데이터 로딩 문제 시 0으로
)
```

---

### Catastrophic Forgetting (치명적 망각) 방지

**문제:** 도메인 특화 후 일반 언어 능력이 저하되는 현상

**원인:** 파인튜닝이 기존 가중치를 과도하게 덮어씀

**방지 전략:**

| 전략 | 설명 | 구현 |
|-----|-----|-----|
| **LoRA/QLoRA 사용** | 기본 가중치 동결, 어댑터만 학습 → CF 자연 방지 | `load_in_4bit=True` + LoRA |
| **낮은 학습률** | 기존 지식을 천천히 덮어씀 | `learning_rate ≤ 2e-4` |
| **적은 에포크** | 오버피팅 및 망각 방지 | `num_train_epochs ≤ 3` |
| **데이터 혼합** | 도메인 데이터 + 일반 데이터 혼합 (10:1 비율) | 데이터셋 concat |
| **낮은 LoRA rank** | r 낮을수록 기존 지식 보존 | r = 8~16 (기본값) |
| **RL 기반 훈련** | SFT보다 CF를 자연적으로 완화 (2025 NeurIPS) | GRPO/DPO 추가 |

```python
# 데이터 혼합으로 Catastrophic Forgetting 방지
from datasets import concatenate_datasets

# 도메인 특화 데이터와 일반 데이터 혼합 (9:1 비율)
domain_dataset = load_dataset("json", data_files="domain_data.json")["train"]
general_dataset = load_dataset("tatsu-lab/alpaca")["train"].select(range(len(domain_dataset) // 9))

mixed_dataset = concatenate_datasets([domain_dataset, general_dataset]).shuffle(seed=42)
```

**NeurIPS 2025 최신 기법:**
- SVD 기반 분해: 고랭크(이전 지식) 보존, 저랭크에서만 학습
- 저복잡도 토큰 학습: 고복잡도 토큰 마스킹으로 도메인 외 성능 보존
- RL 훈련이 SFT보다 자연적으로 forgetting 완화

---

## 참고 자료

### 공식 문서

1. **Unsloth 공식 문서 (VRAM 요구사항 및 파인튜닝 가이드)**
   - URL: https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements
   - URL: https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide

2. **NVIDIA 블로그: RTX GPU에서 Unsloth로 LLM 파인튜닝**
   - URL: https://blogs.nvidia.com/blog/rtx-ai-garage-fine-tuning-unsloth-dgx-spark/
   - 게재일: 2025년 12월 15일

3. **NVIDIA Developer: Blackwell + Unsloth 훈련 가이드**
   - URL: https://developer.nvidia.com/blog/train-an-llm-on-an-nvidia-blackwell-desktop-with-unsloth-and-scale-it/

4. **Unsloth 11월 업데이트 (FP8 RL 등 신기능)**
   - URL: https://unslothai.substack.com/p/unsloth-november-update
   - 게재일: 2025년 11월 25일

### 연구 논문

5. **arXiv 2509.12229: 소비자 GPU에서 LoRA/QLoRA 효율 프로파일링**
   - URL: https://arxiv.org/html/2509.12229v1
   - 핵심: RTX 4060에서 최대 628 tokens/sec 실측

6. **NeurIPS 2025: Catastrophic Forgetting 방지 기법**
   - URL: https://neurips.cc/virtual/2025/poster/120200

7. **NeurIPS 2025 AuroRA: LoRA 파라미터 6.18~25%로 전체 파인튜닝 성능 달성**
   - 관련 자료: LoRA Without Regret (Thinking Machines, 2025)
   - URL: https://thinkingmachines.ai/blog/lora/

### 도메인 특화 성공 사례

8. **John Snow Labs 의료 LLM 벤치마크 (GPT-4 초과)**
   - URL: https://www.johnsnowlabs.com/gpt-4-5-versus-john-snow-labs-medical-llm-which-one-is-better-for-healthcare-applications/

9. **Frontiers in AI: LLM 파인튜닝 전략 2026 리뷰**
   - URL: https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1665992/full

### 비용 및 인프라

10. **Thunder Compute: Colab 대안 비교 (2025년 12월)**
    - URL: https://www.thundercompute.com/blog/colab-alternatives-for-cheap-deep-learning-in-2025

11. **Kaitchup: 2026년 로컬 LLM 최고 가성비 GPU 가이드**
    - URL: https://kaitchup.substack.com/p/best-gpus-under-1500-for-ai-should

12. **MarkTechPost: Unsloth QLoRA 파이프라인 구축 방법 (2026-03-03)**
    - URL: https://www.marktechpost.com/2026/03/03/how-to-build-a-stable-and-efficient-qlora-fine-tuning-pipeline-using-unsloth-for-large-language-models/

### 프레임워크 비교

13. **파인튜닝 프레임워크 비교: Axolotl vs Unsloth vs Torchtune (2025)**
    - URL: https://blog.spheron.network/comparing-llm-fine-tuning-frameworks-axolotl-unsloth-and-torchtune-in-2025

14. **Unsloth 멀티 GPU DDP 공식 문서**
    - URL: https://unsloth.ai/docs/basics/multi-gpu-training-with-unsloth/ddp

15. **Introl: LoRA, QLoRA, PEFT 스케일 파인튜닝 인프라 가이드 (2025년 12월)**
    - URL: https://introl.com/blog/fine-tuning-infrastructure-lora-qlora-peft-scale-guide-2025

---

*본 명세서는 2026-03-04 기준으로 작성되었습니다. LLM 파인튜닝 도구는 빠르게 발전 중이므로 최신 Unsloth 문서 및 NVIDIA 공식 가이드를 병행 참조하시기 바랍니다.*
