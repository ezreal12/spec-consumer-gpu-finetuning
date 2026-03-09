# GGUF 양자화 + Ollama/Open-WebUI 배포 가이드 - 리서치 결과

> 연구일: 2026-03-05
> 검색 도구: tavily MCP
> 주제: 모델 양자화(GGUF)부터 로컬 서빙(Ollama + Open-WebUI)까지 전체 파이프라인

---

## 1. GGUF 포맷 이해

### 1.1 GGUF란?

GGUF(GPT-Generated Unified Format)는 llama.cpp 팀이 개발한 대규모 언어 모델(LLM) 배포용 바이너리 파일 포맷이다. 2023년 8월 21일에 이전 포맷인 GGML의 후속으로 도입되었다.

**GGML에서 GGUF로의 진화:**

| 항목 | GGML (구 포맷) | GGUF (신 포맷) |
|------|---------------|---------------|
| 메타데이터 | 제한적, 별도 설정 필요 | 모든 메타데이터 파일 내 포함 |
| 확장성 | 새 기능 추가 시 호환성 깨짐 | 하위 호환성 유지하며 확장 가능 |
| 모델 지원 | LLaMA 계열만 | 다양한 아키텍처 지원 |
| 설정 관리 | rope-freq-base, gqa 등 수동 지정 | 자동 감지 및 적용 |
| 프롬프트 포맷 | 수동 설정 | 자동 설정 가능 |
| 상태 | 지원 중단 (deprecated) | 현재 표준 |

**GGUF의 핵심 장점:**
- 단일 파일에 모델 가중치 + 토크나이저 + 설정 + 메타데이터를 모두 포함
- CPU, GPU, Apple Silicon Metal, Vulkan 등 다양한 하드웨어에서 동작
- Ollama, llama.cpp, Jan AI, Open-WebUI 등 주요 도구와 호환
- 양자화를 통해 소비자급 하드웨어에서도 LLM 실행 가능

> 출처: https://medium.com/@sandyeep70/ggml-to-gguf-a-leap-in-language-model-file-formats-cd5d3a6058f9
> 출처: https://www.ibm.com/think/topics/gguf-versus-ggml

### 1.2 양자화(Quantization) 기본 원리

양자화는 모델 가중치의 숫자 정밀도를 줄여 모델 크기를 압축하는 기술이다. FP32(32비트) 또는 FP16(16비트)으로 저장된 가중치를 8비트, 5비트, 4비트 등으로 변환한다.

**핵심 원리:**
- FP16에서 하나의 가중치 = 16비트(2바이트) 메모리 사용
- Q4 양자화 = 4비트(0.5바이트)로 압축 -> 약 75% 메모리 절감
- 신경망은 수십억 개 연산의 평균으로 작동하므로, 개별 가중치의 작은 오차는 최종 출력에 큰 영향을 주지 않음
- "이미지 압축이 파일 크기를 줄이면서 보이는 화질은 유지하는 것"과 유사

### 1.3 양자화 유형별 상세 비교

#### GGUF 이름 규칙 해석

```
Q4_K_M -> Q(양자화) + 4(비트 수) + K(K-블록 방식) + M(중간 정확도)
```

| 구성요소 | 의미 |
|----------|------|
| Q + 숫자 | 양자화 비트 수 (Q4=4비트, Q5=5비트, Q8=8비트) |
| K | K-블록 양자화 방식 (이상치 처리 개선) |
| S / M / L | Small(빠르고 덜 정확) / Medium(균형) / Large(느리고 더 정확) |
| 0 (Q8_0) | 구 방식(legacy), 단순한 양자화 |

#### 주요 양자화 유형 비교 (7B 모델 기준)

| 양자화 | 파일 크기 | bpw | PPL 증가 | VRAM (추론) | 특성 |
|--------|----------|-----|----------|------------|------|
| **FP16** | ~13.0 GB | 16.0 | 기준 (0) | ~14 GB | 원본 정밀도, 품질 손실 없음 |
| **Q8_0** | ~6.7 GB | 8.0 | +0.0004 | ~7 GB | 원본에 극히 가까운 품질, 큰 파일 |
| **Q6_K** | ~5.15 GB | 6.6 | +0.0044 | ~6 GB | 매우 높은 품질, 품질 손실 극소 |
| **Q5_K_M** | ~4.45 GB | 5.5 | +0.0142 | ~5 GB | 높은 품질, 매우 낮은 품질 손실 (추천) |
| **Q5_K_S** | ~4.33 GB | 5.3 | +0.0353 | ~5 GB | Q5_K_M보다 약간 작고 낮은 품질 |
| **Q4_K_M** | ~3.80 GB | 4.9 | +0.0535 | ~4 GB | 균형잡힌 품질 (가장 많이 추천) |
| **Q4_K_S** | ~3.56 GB | 4.5 | +0.1149 | ~4 GB | Q4_K_M보다 작지만 품질 저하 큼 |
| **Q4_0** | ~3.35 GB | 4.0 | +0.1803 | ~4 GB | 구 방식, 상당한 품질 손실 |

> PPL(Perplexity) 증가: 숫자가 낮을수록 원본에 가까운 품질
> bpw(bits per weight): 가중치당 비트 수

> 출처: https://github.com/ggml-org/llama.cpp/discussions/2094
> 출처: https://iotbyhvm.ooo/gguf-quantization-explained-what-q4_k_m-q5_k_s-and-q8_0-really-mean/

#### K-Quant vs Legacy Quant

K-블록 양자화(K-Quant)는 이상치(outlier) 가중치를 더 잘 처리하는 개선된 방식이다:
- **Q4_0 (Legacy)**: 단순한 4비트 양자화. 모든 가중치를 동일하게 처리
- **Q4_K_M (K-Quant)**: attention.wv와 feed_forward.w2 텐서의 절반을 Q6_K로, 나머지를 Q4_K로 처리하는 혼합 정밀도 방식
- **Q5_K_M**: attention.wv와 feed_forward.w2 텐서의 절반을 Q6_K로, 나머지를 Q5_K로 처리

현대 GGUF 모델은 거의 항상 K-Quant를 사용한다.

#### IQ(Importance Quantization) 변형

최신 llama.cpp는 IQ 양자화도 지원한다:
- **IQ4_XS**: Q4_K_M보다 작은 크기(~4.46 bpw vs ~4.89 bpw)로 더 공격적 압축
- imatrix(중요도 행렬) 품질에 민감
- 더 큰 모델을 제한된 VRAM에 맞출 때 유용

### 1.4 양자화 선택 가이드 (GPU VRAM별)

#### 모델 크기별 VRAM 요구량 (대략적 추정)

| 모델 크기 | FP16 | Q8_0 | Q5_K_M | Q4_K_M |
|-----------|------|------|--------|--------|
| 1.5B | ~3 GB | ~1.5 GB | ~1.2 GB | ~1 GB |
| 3B | ~6 GB | ~3 GB | ~2.5 GB | ~2 GB |
| 7-8B | ~14 GB | ~7 GB | ~5 GB | ~4 GB |
| 12-14B | ~24 GB | ~12 GB | ~9 GB | ~7 GB |
| 70B | ~140 GB | ~70 GB | ~45 GB | ~40 GB |

> 참고: 실제 VRAM은 KV 캐시, 컨텍스트 길이에 따라 추가 메모리 필요

#### GPU별 추천 양자화

| GPU (VRAM) | 추천 양자화 | 추천 모델 크기 |
|------------|-----------|--------------|
| **8 GB** (RTX 3060/4060) | Q4_K_M | 7-8B |
| **12 GB** (RTX 3060 12GB/4070) | Q5_K_M ~ Q6_K | 7-8B, Q4_K_M으로 12-14B |
| **16 GB** (RTX 4080/4070 Ti Super) | Q6_K ~ Q8_0 | 7-8B, Q5_K_M으로 12-14B |
| **24 GB** (RTX 3090/4090) | Q8_0 | 7-8B, Q6_K로 12-14B |
| **48 GB** (2x RTX 4090 등) | Q6_K ~ Q8_0 | 70B (Q4_K_M) |
| **Apple M-series 16 GB** | Q4_K_M ~ Q5_K_M | 7B |
| **Apple M-series 32+ GB** | Q5_K_M ~ Q8_0 | 7-13B |

#### 작업 유형별 추천

| 작업 유형 | 추천 양자화 | 이유 |
|-----------|-----------|------|
| 일상 대화, Q&A | Q4_K_M | 빠르고 충분한 품질 |
| 코딩 지원 | Q5_K_M ~ Q6_K | 코드 정확도에 더 높은 정밀도 필요 |
| 추론/사고 모델 | Q6_K ~ Q8_0 | 긴 추론 체인이 오차를 증폭 |
| 분류/라우팅 | Q4_K_M | 단순 작업은 낮은 정밀도 허용 |
| RAG 임베딩 | Q8_0 | 임베딩 품질에 정밀도 중요 |

> 출처: https://siquick.com/blog/model-quantization-fine-tuning-pick-right-gguf
> 출처: https://localllm.in/blog/ollama-vram-requirements-for-local-llms
> 출처: https://enclaveai.app/blog/2025/11/12/practical-quantization-guide-iphone-mac-gguf/

---

## 2. GGUF 변환 실전

### 2.1 llama.cpp를 이용한 변환

llama.cpp는 GGUF 변환의 표준 도구이다. 2단계 과정으로 진행된다:
1. HuggingFace 모델 -> FP16 GGUF 변환
2. FP16 GGUF -> 양자화된 GGUF 변환

#### 환경 설정

```bash
# 1. llama.cpp 클론 및 빌드
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp

# Python 의존성 설치
pip install -r requirements/requirements-convert_hf_to_gguf.txt

# C++ 빌드 (CUDA 지원)
mkdir build && cd build
cmake .. -DGGML_CUDA=ON
cmake --build . --config Release -j$(nproc)
```

#### Step 1: HuggingFace -> FP16 GGUF 변환

```bash
# convert_hf_to_gguf.py 사용법 확인
python convert_hf_to_gguf.py -h

# 기본 변환 (FP16)
python convert_hf_to_gguf.py /path/to/huggingface-model \
    --outdir ./output \
    --outtype f16

# 또는 출력 파일 직접 지정
python convert_hf_to_gguf.py /path/to/huggingface-model \
    --outfile ./output/model-f16.gguf \
    --outtype f16
```

**주요 파라미터:**
- `--outtype`: 출력 정밀도 (`f32`, `f16`, `bf16`, `q8_0`, `auto`)
- `--outdir`: 출력 디렉토리
- `--outfile`: 출력 파일 경로 (outdir과 택일)
- `--vocab-only`: 어휘(vocabulary)만 변환
- `--bigendian`: 빅엔디안 출력

#### Step 2: 양자화 (llama-quantize)

```bash
# 양자화 실행
./build/bin/llama-quantize \
    ./output/model-f16.gguf \
    ./output/model-q4_k_m.gguf \
    Q4_K_M

# 사용 가능한 양자화 타입 확인
./build/bin/llama-quantize --help
```

**양자화 타입 목록 (주요):**
```
Q4_0      - 4비트, legacy 방식
Q4_K_S    - 4비트, K-quant small
Q4_K_M    - 4비트, K-quant medium (추천)
Q5_K_S    - 5비트, K-quant small
Q5_K_M    - 5비트, K-quant medium (추천)
Q6_K      - 6비트, K-quant
Q8_0      - 8비트, legacy 방식
F16       - 16비트 부동소수점
F32       - 32비트 부동소수점
IQ4_XS    - 4비트, importance quant
```

#### 변환 결과 검증

```bash
# 파일 크기 확인
ls -lh ./output/*.gguf

# GGUF 매직 바이트 확인
hexdump -C ./output/model-q4_k_m.gguf | head

# 간단한 추론 테스트
./build/bin/llama-cli -m ./output/model-q4_k_m.gguf \
    -p "Hello, how are you?" \
    -n 50
```

> 출처: https://medium.com/@manyi.yim/a-guide-to-quantizing-llms-with-llama-cpp-83d667b5b343
> 출처: https://app.readytensor.ai/publications/llamacpp-guide-for-creating-ggufs-hcDn2L4uNtfz
> 출처: https://atalupadhyay.wordpress.com/2025/08/24/gguf-quantization-from-theory-to-practice/

### 2.2 Unsloth 내장 GGUF 변환

Unsloth는 파인튜닝 후 바로 GGUF로 변환할 수 있는 편리한 내장 함수를 제공한다. 내부적으로 llama.cpp를 자동으로 다운로드하여 사용한다.

#### 기본 사용법

```python
from unsloth import FastLanguageModel

# 모델 로드 (파인튜닝 후 또는 기존 모델)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-8B-unsloth-bnb-4bit",
    dtype=None,
    load_in_4bit=True,
)

# 로컬에 GGUF 저장
model.save_pretrained_gguf(
    "output_directory",
    tokenizer,
    quantization_method="q4_k_m"
)

# HuggingFace Hub에 푸시
model.push_to_hub_gguf(
    "hf_username/model-name",
    tokenizer,
    quantization_method="q4_k_m",
    token="hf_xxx"
)
```

#### 지원되는 양자화 옵션

```python
# 주요 양자화 옵션
quantization_methods = {
    # 편의 옵션 (Unsloth 전용)
    "not_quantized": "빠른 변환. 느린 추론, 큰 파일",
    "fast_quantized": "빠른 변환. 적절한 추론/파일 크기",
    "quantized":      "느린 변환. 빠른 추론, 작은 파일",

    # 표준 옵션
    "f32":     "100% 정확도 유지. 매우 느리고 메모리 많이 사용",
    "f16":     "가장 빠른 변환 + 100% 정확도. 느리고 메모리 많이 사용",
    "q8_0":    "빠른 변환. 높은 자원 사용, 대체로 허용 가능한 품질",
    "q4_k_m":  "추천. attention.wv/ff.w2 절반은 Q6_K, 나머지 Q4_K",
    "q5_k_m":  "추천. attention.wv/ff.w2 절반은 Q6_K, 나머지 Q5_K",
    "q4_k_s":  "Q4_K 전체 텐서",
    "q5_k_s":  "Q5_K 전체 텐서",
    "q6_k":    "Q8_K 전체 텐서",

    # 고급 IQ 양자화
    "iq2_xxs": "2.06 bpw",
    "iq2_xs":  "2.31 bpw",
    "iq3_xxs": "3.06 bpw",
    "q3_k_xs": "3비트 extra small",
}
```

#### 변환 과정 내부 동작

Unsloth의 GGUF 변환은 내부적으로 다음 과정을 거친다:
1. llama.cpp 자동 설치 (최초 실행 시 약 3분)
2. HuggingFace 포맷 -> FP16 GGUF 변환 (약 3분)
3. FP16 GGUF -> 지정된 양자화 적용 (양자화 방법당 약 10분)

```
총 예상 시간: 최소 16분 (Q4_K_M 단일 양자화 기준)
```

#### Dynamic 2.0 GGUF (Unsloth 고급 기능)

Unsloth는 2025년 4월에 Dynamic 2.0 GGUF를 발표했다:
- 1.5M+ 토큰 캘리브레이션 데이터셋 사용
- 모델별 맞춤 양자화로 업계 최고 벤치마크 달성
- Dynamic 1-bit: DeepSeek-R1 715GB -> 185GB로 극단적 압축
- HuggingFace Hub에서 Unsloth, Bartowski 등이 주요 모델의 다양한 GGUF 버전을 제공

> 출처: https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf
> 출처: https://unsloth.ai/blog/dynamic-v2

### 2.3 변환 후 품질 검증

#### Perplexity 측정

```bash
# llama.cpp의 perplexity 측정 도구
./build/bin/llama-perplexity \
    -m ./output/model-q4_k_m.gguf \
    -f ./test_data.txt \
    --ctx-size 2048
```

#### 실용적 검증 방법

1. **동일 프롬프트 비교**: FP16과 양자화 모델에 같은 프롬프트를 주고 출력 비교
2. **작업별 벤치마크**: 코딩, 수학, 추론 등 특정 작업에서의 정확도 테스트
3. **토큰 생성 속도 측정**: tokens/second 비교
4. **VRAM 사용량 모니터링**: `nvidia-smi` 또는 `ollama ps`로 확인

---

## 3. Ollama 설치 및 사용

### 3.1 Ollama 설치

Ollama는 LLM을 로컬에서 쉽게 실행할 수 있게 해주는 도구이다. GGUF 포맷 네이티브 지원, OpenAI 호환 API, 간단한 CLI를 제공한다.

#### Linux 설치

```bash
# 원라인 설치 (공식 추천)
curl -fsSL https://ollama.com/install.sh | sh

# 설치 확인
ollama --version

# 서비스 상태 확인
systemctl status ollama
```

#### macOS 설치

```bash
# 공식 웹사이트에서 .dmg 다운로드
# https://ollama.com/download

# 또는 Homebrew
brew install ollama
```

#### Windows 설치

- https://ollama.com/download 에서 Windows 설치 프로그램 다운로드
- 설치 후 자동으로 시스템 트레이에 상주

#### Docker 설치 (GPU 지원)

```bash
# NVIDIA GPU 지원
docker run -d \
    --name ollama \
    --gpus all \
    -p 11434:11434 \
    -v ollama_data:/root/.ollama \
    --restart unless-stopped \
    ollama/ollama

# GPU 확인
docker exec ollama nvidia-smi
```

### 3.2 기본 사용법

```bash
# 모델 다운로드 및 실행
ollama pull llama3.2
ollama run llama3.2

# 실행 중인 모델 확인
ollama ps

# 설치된 모델 목록
ollama list

# 모델 삭제
ollama rm llama3.2

# 모델 상세 정보
ollama show llama3.2
```

### 3.3 Modelfile 작성법

Modelfile은 Ollama에서 커스텀 모델을 정의하는 설정 파일이다. Dockerfile과 유사한 개념이다.

#### Modelfile 구조

```dockerfile
# Modelfile 기본 구조

# 1. FROM: 베이스 모델 지정 (필수)
#    - Ollama 라이브러리의 모델명
#    - 또는 로컬 GGUF 파일 경로
FROM llama3.2
# 또는: FROM ./my-model.gguf

# 2. PARAMETER: 모델 동작 파라미터
PARAMETER temperature 0.7
PARAMETER num_ctx 4096
PARAMETER top_k 40
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
PARAMETER stop "<|end|>"
PARAMETER stop "<|user|>"
PARAMETER seed 42
PARAMETER num_predict 256

# 3. SYSTEM: 시스템 프롬프트
SYSTEM """
당신은 한국어를 잘하는 친절한 AI 어시스턴트입니다.
항상 정확하고 도움이 되는 답변을 제공합니다.
"""

# 4. TEMPLATE: 대화 포맷 템플릿 (Go 템플릿 문법)
TEMPLATE """{{ if .System }}<|start_header_id|>system<|end_header_id|>
{{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>
{{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>
{{ .Response }}<|eot_id|>
"""

# 5. ADAPTER: LoRA 어댑터 파일 경로 (선택)
# ADAPTER ./my-lora-adapter.gguf

# 6. LICENSE: 라이선스 정보 (선택)
# LICENSE "MIT"

# 7. MESSAGE: 대화 히스토리 사전 설정 (선택)
MESSAGE user "안녕하세요!"
MESSAGE assistant "안녕하세요! 무엇을 도와드릴까요?"
```

#### 주요 PARAMETER 옵션

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| `temperature` | 0.8 | 창의성 (높을수록 창의적, 낮을수록 일관적) |
| `num_ctx` | 2048 | 컨텍스트 윈도우 크기 (토큰 수) |
| `top_k` | 40 | 다음 토큰 후보 수 제한 |
| `top_p` | 0.9 | 누적 확률 기반 토큰 선택 |
| `repeat_penalty` | 1.1 | 반복 방지 패널티 |
| `seed` | 0 | 난수 시드 (재현성) |
| `num_predict` | -1 | 최대 생성 토큰 수 (-1=무제한) |
| `stop` | - | 생성 중단 시퀀스 (여러 개 설정 가능) |
| `num_gpu` | -1 | GPU에 올릴 레이어 수 (-1=전부) |

#### TEMPLATE 변수

| 변수 | 설명 |
|------|------|
| `{{ .System }}` | 시스템 프롬프트 |
| `{{ .Prompt }}` | 사용자 입력 |
| `{{ .Response }}` | 모델 응답 |
| `{{ .First }}` | 첫 번째 턴 여부 (boolean) |

> 출처: https://docs.ollama.com/modelfile
> 출처: https://oneuptime.com/blog/post/2026-02-02-ollama-custom-modelfiles/view

### 3.4 커스텀 모델 등록 (ollama create)

```bash
# 1. Modelfile 작성
cat > Modelfile << 'EOF'
FROM ./my-finetuned-model-q4_k_m.gguf

PARAMETER temperature 0.7
PARAMETER num_ctx 8192
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.05

SYSTEM """당신은 전문적인 한국어 코딩 어시스턴트입니다."""

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
{{ .Response }}<|im_end|>
"""

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
EOF

# 2. 모델 생성
ollama create my-custom-model -f ./Modelfile

# 3. 모델 실행
ollama run my-custom-model

# 4. 모델 확인
ollama list
ollama show my-custom-model
```

### 3.5 GPU 설정 및 메모리 관리

#### 환경 변수

```bash
# GPU 관련 환경 변수
export OLLAMA_NUM_GPU=99          # GPU에 올릴 최대 레이어 수
export CUDA_VISIBLE_DEVICES=0     # 사용할 GPU 지정
export OLLAMA_MAX_LOADED_MODELS=2 # 동시에 메모리에 올릴 최대 모델 수
export OLLAMA_HOST=0.0.0.0        # 바인딩 주소 (외부 접근 허용)
export OLLAMA_KEEP_ALIVE=5m       # 모델 언로드 전 대기 시간
export OLLAMA_FLASH_ATTENTION=1   # Flash Attention 활성화
```

#### systemd 서비스 설정 (Linux)

```bash
# /etc/systemd/system/ollama.service 편집
sudo systemctl edit ollama

# 환경 변수 추가
# [Service]
# Environment="OLLAMA_HOST=0.0.0.0"
# Environment="OLLAMA_NUM_GPU=99"
# Environment="CUDA_VISIBLE_DEVICES=0"

sudo systemctl daemon-reload
sudo systemctl restart ollama
```

#### 메모리 관리 팁

1. **컨텍스트 길이 조절**: `num_ctx`를 줄이면 KV 캐시 메모리 절감 (8K->4K: 0.2-0.4GB 절약)
2. **모델 언로드**: `OLLAMA_KEEP_ALIVE=0`으로 즉시 언로드 또는 API에서 `keep_alive: 0` 전달
3. **부분 GPU 오프로드**: `num_gpu` 파라미터로 일부 레이어만 GPU에 올리기
4. **동시 모델 제한**: `OLLAMA_MAX_LOADED_MODELS`로 메모리 과사용 방지

#### 지원 GPU

| NVIDIA Compute Capability | 대표 GPU |
|--------------------------|----------|
| 6.1 | GTX 1060, 1070, 1080, TITAN X |
| 7.0 | TITAN V, V100 |
| 7.5 | RTX 2060~2080 Ti, T4, TITAN RTX |
| 8.0 | A100, A30 |
| 8.6 | RTX 3060~3090, A40, RTX A6000 |
| 8.9 | RTX 4060~4090, L4, L40 |
| 9.0 | H100, H200 |

AMD ROCm, Apple Metal, Vulkan도 지원한다.

> 출처: https://docs.ollama.com/gpu

### 3.6 Ollama API 사용법

Ollama는 REST API를 제공하며, 기본 포트는 11434이다.

#### 주요 API 엔드포인트

| 메서드 | 엔드포인트 | 설명 |
|--------|-----------|------|
| POST | `/api/generate` | 단일 프롬프트로 텍스트 생성 |
| POST | `/api/chat` | 대화형 메시지 생성 |
| POST | `/api/embed` | 임베딩 벡터 생성 |
| GET | `/api/tags` | 설치된 모델 목록 |
| GET | `/api/ps` | 실행 중인 모델 목록 |
| POST | `/api/show` | 모델 상세 정보 |
| POST | `/api/create` | 모델 생성 |
| POST | `/api/pull` | 모델 다운로드 |
| POST | `/api/push` | 모델 업로드 |
| DELETE | `/api/delete` | 모델 삭제 |

#### /api/generate 사용 예시

```bash
# 기본 생성
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.2",
  "prompt": "왜 하늘은 파란색인가요?",
  "stream": false
}'

# 스트리밍 (기본값: true)
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.2",
  "prompt": "Python으로 퀵소트를 구현해주세요.",
  "options": {
    "temperature": 0.7,
    "num_ctx": 4096,
    "top_p": 0.9
  }
}'
```

#### /api/chat 사용 예시

```bash
# 대화형 채팅
curl http://localhost:11434/api/chat -d '{
  "model": "llama3.2",
  "messages": [
    {"role": "system", "content": "당신은 한국어 코딩 도우미입니다."},
    {"role": "user", "content": "Docker Compose 파일 작성법을 알려주세요."}
  ],
  "stream": false
}'
```

#### /api/embed 사용 예시

```bash
# 임베딩 생성
curl http://localhost:11434/api/embed -d '{
  "model": "nomic-embed-text",
  "input": "이 텍스트의 임베딩을 생성합니다."
}'
```

#### Python에서 사용

```python
import requests
import json

# 기본 사용
response = requests.post('http://localhost:11434/api/generate', json={
    'model': 'llama3.2',
    'prompt': '안녕하세요!',
    'stream': False
})
print(response.json()['response'])

# 대화형 사용
response = requests.post('http://localhost:11434/api/chat', json={
    'model': 'llama3.2',
    'messages': [
        {'role': 'user', 'content': 'Docker란 무엇인가요?'}
    ],
    'stream': False
})
print(response.json()['message']['content'])

# 스트리밍 사용
response = requests.post('http://localhost:11434/api/chat', json={
    'model': 'llama3.2',
    'messages': [
        {'role': 'user', 'content': 'Python 데코레이터를 설명해주세요.'}
    ],
    'stream': True
}, stream=True)

for line in response.iter_lines():
    if line:
        data = json.loads(line)
        print(data['message']['content'], end='', flush=True)
```

#### OpenAI 호환 API

Ollama는 OpenAI API 호환 엔드포인트도 제공한다:

```bash
# OpenAI 호환 chat completions
curl http://localhost:11434/v1/chat/completions -d '{
  "model": "llama3.2",
  "messages": [
    {"role": "user", "content": "Hello!"}
  ]
}'
```

```python
# Python (openai 라이브러리 사용)
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # 아무 값이나 가능
)

response = client.chat.completions.create(
    model="llama3.2",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

> 출처: https://docs.ollama.com/api/introduction
> 출처: https://docs.ollama.com/api/generate
> 출처: https://docs.ollama.com/api/chat
> 출처: https://docs.ollama.com/api/embed

---

## 4. Open-WebUI 연동

### 4.1 Open-WebUI란?

Open-WebUI는 Ollama 및 OpenAI 호환 서버와 연동되는 자체 호스팅 웹 UI이다. ChatGPT와 유사한 인터페이스로 로컬 LLM과 상호작용할 수 있다. GitHub 스타 50K+ 이상의 활발한 프로젝트이다.

**주요 특징:**
- Ollama/OpenAI API 호환 백엔드 연결
- RAG(Retrieval Augmented Generation) 내장
- 다중 사용자/인증 지원
- 모델 관리 (다운로드, 삭제, Modelfile 생성)
- MCP 지원
- Arena(모델 비교/A-B 테스트) 기능
- 도구(Tools)/함수/파이프라인 확장
- 웹 검색 통합

### 4.2 Open-WebUI 설치 (Docker)

#### 기본 설치 (Ollama가 같은 호스트에 있는 경우)

```bash
docker run -d \
    -p 3000:8080 \
    --add-host=host.docker.internal:host-gateway \
    -v open-webui:/app/backend/data \
    --name open-webui \
    --restart always \
    ghcr.io/open-webui/open-webui:main
```

#### GPU 지원 설치

```bash
docker run -d \
    -p 3000:8080 \
    --gpus all \
    -v open-webui:/app/backend/data \
    --name open-webui \
    --restart always \
    ghcr.io/open-webui/open-webui:cuda
```

#### 외부 Ollama 서버 연결

```bash
docker run -d \
    -p 3000:8080 \
    -e OLLAMA_BASE_URL=http://192.168.1.100:11434 \
    -v open-webui:/app/backend/data \
    --name open-webui \
    --restart always \
    ghcr.io/open-webui/open-webui:main
```

#### 단일 사용자 모드 (로그인 비활성화)

```bash
docker run -d \
    -p 3000:8080 \
    -e WEBUI_AUTH=False \
    -v open-webui:/app/backend/data \
    --name open-webui \
    --restart always \
    ghcr.io/open-webui/open-webui:main
```

설치 후 `http://localhost:3000`으로 접속한다.

> 출처: https://docs.openwebui.com/getting-started/quick-start/

### 4.3 RAG (Retrieval Augmented Generation) 기능

Open-WebUI는 강력한 내장 RAG 파이프라인을 제공한다.

#### RAG 설정

Admin Panel > Settings > Documents 에서 설정:

1. **임베딩 모델 엔진**: Ollama 또는 OpenAI 선택
2. **임베딩 모델**: `nomic-embed-text-v1.5` (Ollama) 추천
3. **벡터 DB**: ChromaDB(기본), PostgreSQL+PGVector, Qdrant, Milvus, Elasticsearch, OpenSearch, Pinecone, S3Vector, Oracle 23ai 중 선택

#### RAG 기능 상세

| 기능 | 설명 |
|------|------|
| 문서 업로드 | PDF, TXT, DOCX 등 다양한 문서 포맷 지원 |
| 하이브리드 검색 | BM25 + 벡터 검색 조합 (토글 가능) |
| 재랭킹 | CrossEncoder 기반 결과 재순위 |
| 인용 표시 | RAG 응답에 출처 문서 인용 자동 추가 |
| Knowledge 기능 | 문서를 "지식" 세트로 그룹화하여 모델에 연결 |
| 웹 검색 통합 | 웹 검색 결과를 RAG 소스로 활용 |
| 관련도 임계값 | 검색 결과의 최소 관련도 점수 설정 가능 |

#### 문서 업로드 사용법

1. 채팅 입력창의 첨부 아이콘 클릭
2. 문서 업로드 (자동으로 청크 분할 + 임베딩 생성)
3. 대화 시 업로드된 문서 내용을 참조하여 답변

### 4.4 모델 비교 (Arena) 기능

Open-WebUI의 Arena 기능은 여러 모델의 응답을 비교할 수 있다:
- 동일 프롬프트를 여러 모델에 동시에 전달
- 블라인드 비교(어떤 모델인지 숨김) 가능
- 사용자 투표/평가로 모델 품질 판단
- ELO 레이팅 시스템으로 모델 순위화

### 4.5 주요 환경 변수

| 환경 변수 | 설명 | 예시 |
|----------|------|------|
| `OLLAMA_BASE_URL` | Ollama 서버 주소 | `http://ollama:11434` |
| `OLLAMA_BASE_URLS` | 다중 Ollama 서버 | `http://ollama1:11434;http://ollama2:11434` |
| `WEBUI_AUTH` | 인증 활성화 | `True` / `False` |
| `WEBUI_SECRET_KEY` | JWT 시크릿 키 | `your-secret-key` |
| `WEBUI_NAME` | UI 이름 | `My AI Chat` |
| `DATA_DIR` | 데이터 저장 경로 | `/app/backend/data` |
| `RAG_EMBEDDING_ENGINE` | RAG 임베딩 엔진 | `ollama` |
| `RAG_EMBEDDING_MODEL` | RAG 임베딩 모델 | `nomic-embed-text-v1.5` |
| `VECTOR_DB` | 벡터 DB 종류 | `chroma` / `milvus` / `qdrant` |

> 출처: https://docs.openwebui.com/features/
> 출처: https://sider.ai/blog/ai-tools/open-webui-review-the-most-capable-self-hosted-ai-chat-interface-in-2025

---

## 5. End-to-End 파이프라인

### 5.1 전체 흐름: 파인튜닝 -> GGUF -> Ollama -> Open-WebUI

```
+----------------+    +----------------+    +----------------+    +----------------+
|  Fine-tuned    |    |    GGUF        |    |   Ollama       |    |  Open-WebUI    |
|    Model       |--->|  Conversion    |--->|  Register      |--->|   Serving      |
| (HuggingFace)  |    | (Quantized)    |    | (Modelfile)    |    |  (Web UI)      |
+----------------+    +----------------+    +----------------+    +----------------+
   Unsloth/           llama.cpp/          ollama create       Docker +
   LoRA/QLoRA         Unsloth built-in    custom model        GPU support
```

#### Step 1: 파인튜닝된 모델을 GGUF로 변환

```python
# 방법 A: Unsloth 내장 함수 (파인튜닝 직후)
model.save_pretrained_gguf(
    "my-model-gguf",
    tokenizer,
    quantization_method="q4_k_m"
)

# 방법 B: llama.cpp (HuggingFace 모델에서)
# Step 1: HF -> FP16 GGUF
# python convert_hf_to_gguf.py ./my-model --outfile ./my-model-f16.gguf --outtype f16
# Step 2: FP16 -> Q4_K_M
# ./llama-quantize ./my-model-f16.gguf ./my-model-q4_k_m.gguf Q4_K_M
```

#### Step 2: Ollama에 모델 등록

```bash
# Modelfile 작성
cat > Modelfile << 'EOF'
FROM ./my-model-gguf/unsloth.Q4_K_M.gguf

PARAMETER temperature 0.7
PARAMETER num_ctx 8192
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.05
PARAMETER stop "<|im_end|>"

SYSTEM """당신은 [도메인] 전문 어시스턴트입니다."""

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
{{ .Response }}<|im_end|>
"""
EOF

# 모델 생성
ollama create my-custom-model -f ./Modelfile

# 테스트
ollama run my-custom-model "안녕하세요, 테스트입니다."
```

#### Step 3: Open-WebUI에서 사용

Open-WebUI에서 `http://localhost:3000` 접속 -> 모델 드롭다운에서 `my-custom-model` 선택 -> 대화 시작

### 5.2 Docker Compose로 전체 스택 구성

```yaml
# docker-compose.yml - Ollama + Open-WebUI 전체 스택
version: '3.9'

services:
  # ============================================
  # Ollama - LLM 서빙 엔진
  # ============================================
  ollama:
    image: ollama/ollama:latest
    container_name: ollama
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
      - ./models:/models  # 커스텀 GGUF 모델 마운트
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    environment:
      - OLLAMA_HOST=0.0.0.0
      - OLLAMA_KEEP_ALIVE=5m
      - NVIDIA_VISIBLE_DEVICES=all
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:11434/api/tags"]
      interval: 30s
      timeout: 10s
      retries: 3

  # ============================================
  # Open-WebUI - 웹 인터페이스
  # ============================================
  open-webui:
    image: ghcr.io/open-webui/open-webui:cuda
    container_name: open-webui
    ports:
      - "3000:8080"
    volumes:
      - open-webui_data:/app/backend/data
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434
      - WEBUI_SECRET_KEY=your-secret-key-here
      - WEBUI_NAME=My AI Lab
      - RAG_EMBEDDING_ENGINE=ollama
      - RAG_EMBEDDING_MODEL=nomic-embed-text
    depends_on:
      ollama:
        condition: service_healthy
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    restart: unless-stopped

volumes:
  ollama_data:
  open-webui_data:
```

#### Docker Compose + ChromaDB (RAG 강화)

```yaml
# docker-compose-with-rag.yml
version: '3.9'

services:
  ollama:
    image: ollama/ollama:latest
    container_name: ollama
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    environment:
      - OLLAMA_HOST=0.0.0.0
    restart: unless-stopped

  chromadb:
    image: chromadb/chroma:latest
    container_name: chromadb
    ports:
      - "8000:8000"
    volumes:
      - chroma_data:/chroma/chroma
    environment:
      - IS_PERSISTENT=TRUE
      - ANONYMIZED_TELEMETRY=FALSE
    restart: unless-stopped

  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: open-webui
    ports:
      - "3000:8080"
    volumes:
      - open-webui_data:/app/backend/data
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434
      - VECTOR_DB=chroma
      - CHROMA_HTTP_HOST=chromadb
      - CHROMA_HTTP_PORT=8000
      - CHROMA_TENANT=default_tenant
      - RAG_EMBEDDING_ENGINE=ollama
      - RAG_EMBEDDING_MODEL=nomic-embed-text
      - WEBUI_NAME=AI Lab with RAG
    depends_on:
      - ollama
      - chromadb
    restart: unless-stopped

volumes:
  ollama_data:
  open-webui_data:
  chroma_data:
```

#### 실행 및 모델 설정

```bash
# 1. 스택 시작
docker compose up -d

# 2. 로그 확인
docker compose logs -f ollama

# 3. 모델 다운로드
docker exec ollama ollama pull llama3.2
docker exec ollama ollama pull nomic-embed-text  # RAG 임베딩용

# 4. 커스텀 모델 등록 (GGUF 파일이 ./models/ 에 있는 경우)
docker exec ollama bash -c 'cat > /tmp/Modelfile << EOF
FROM /models/my-model-q4_k_m.gguf
PARAMETER temperature 0.7
PARAMETER num_ctx 8192
SYSTEM "당신은 전문 어시스턴트입니다."
EOF
ollama create my-model -f /tmp/Modelfile'

# 5. 웹 UI 접속
# http://localhost:3000
```

#### NVIDIA Container Toolkit 사전 설정

Docker에서 GPU를 사용하려면 NVIDIA Container Toolkit이 필요하다:

```bash
# 1. NVIDIA Container Toolkit 설치
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 2. Docker 런타임 설정
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 3. GPU 접근 테스트
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi
```

> 출처: https://gist.github.com/usrbinkat/de44facc683f954bf0cca6c87e2f9f88
> 출처: https://oneuptime.com/blog/post/2026-01-27-ollama-docker/view
> 출처: https://geshan.com.np/blog/2025/02/ollama-docker-compose/

### 5.3 성능 최적화 팁

#### 양자화 선택 최적화

| 시나리오 | 추천 |
|---------|------|
| 빠른 응답 우선 | Q4_K_M (가장 빠른 추론) |
| 품질 우선 (VRAM 여유) | Q5_K_M ~ Q6_K |
| 최대 품질 (24GB+ GPU) | Q8_0 |
| 큰 모델 맞추기 (14B+) | Q4_K_M으로 VRAM에 맞추기 |

#### Ollama 성능 튜닝

```bash
# Flash Attention 활성화 (성능 향상)
export OLLAMA_FLASH_ATTENTION=1

# 컨텍스트 길이 최적화 (필요한 만큼만)
# Modelfile에서: PARAMETER num_ctx 4096

# 동시 요청 제한 (메모리 관리)
export OLLAMA_MAX_LOADED_MODELS=1  # 메모리가 부족하면 1개만

# 모델 프리로드 (첫 응답 지연 방지)
export OLLAMA_KEEP_ALIVE=30m  # 30분간 메모리에 유지
```

#### 모니터링

```bash
# GPU 사용량 실시간 모니터링
watch -n 1 nvidia-smi

# Ollama 실행 중인 모델 상태
curl http://localhost:11434/api/ps | python -m json.tool

# Docker 컨테이너 리소스 사용량
docker stats
```

#### 성능 비교 참고 수치

| 프레임워크 | 처리량 (tok/s) | 용도 |
|-----------|--------------|------|
| vLLM | ~8,033 | 프로덕션 (높은 동시성) |
| Ollama | ~484 | 개발/소규모 서빙 |
| llama.cpp (CPU) | ~8-15 | CPU 전용 추론 |

Ollama는 개발 및 소규모 서빙에 최적화되어 있다. 높은 동시 요청이 필요한 프로덕션에는 vLLM이나 TGI를 고려해야 한다.

---

## 6. 트러블슈팅 가이드

### 일반적인 문제와 해결

| 문제 | 원인 | 해결 |
|------|------|------|
| GGUF 변환 실패 | 지원되지 않는 모델 아키텍처 | llama.cpp 최신 버전 확인, `convert_hf_to_gguf.py -h`로 지원 모델 확인 |
| Ollama GPU 미감지 | NVIDIA 드라이버/CUDA 문제 | `nvidia-smi` 확인, NVIDIA Container Toolkit 재설치 |
| Open-WebUI에서 Ollama 연결 실패 | 네트워크 설정 오류 | `OLLAMA_BASE_URL` 확인, Docker 네트워크 확인, `OLLAMA_HOST=0.0.0.0` 설정 |
| 모델 로딩 시 OOM | VRAM 부족 | 더 작은 양자화 사용, `num_ctx` 줄이기, `num_gpu` 조절 |
| Unsloth GGUF 변환 에러 | llama.cpp 버전 충돌 | llama.cpp 캐시 삭제 후 재시도, 다른 양자화 방법 시도 |
| TEMPLATE 적용 안됨 | 잘못된 Go 템플릿 문법 | `ollama show --modelfile` 로 기존 모델 참고 |

### 검증 체크리스트

- [ ] GGUF 파일 생성 확인 (`ls -lh *.gguf`)
- [ ] Ollama 모델 등록 확인 (`ollama list`)
- [ ] GPU 사용 확인 (`ollama ps` -> GPU 열)
- [ ] API 응답 확인 (`curl http://localhost:11434/api/generate`)
- [ ] Open-WebUI 연결 확인 (웹 브라우저에서 모델 목록)
- [ ] 생성 품질 확인 (테스트 프롬프트로 검증)

---

## 7. 참고 출처 모음

### GGUF / 양자화
- GGML to GGUF 역사: https://medium.com/@sandyeep70/ggml-to-gguf-a-leap-in-language-model-file-formats-cd5d3a6058f9
- IBM GGUF vs GGML: https://www.ibm.com/think/topics/gguf-versus-ggml
- GGUF 양자화 설명: https://iotbyhvm.ooo/gguf-quantization-explained-what-q4_k_m-q5_k_s-and-q8_0-really-mean/
- llama.cpp 양자화 비교: https://github.com/ggml-org/llama.cpp/discussions/2094
- 양자화 가이드 (Apple): https://enclaveai.app/blog/2025/11/12/practical-quantization-guide-iphone-mac-gguf/
- 양자화 선택 가이드: https://siquick.com/blog/model-quantization-fine-tuning-pick-right-gguf
- VRAM 요구량 가이드: https://localllm.in/blog/ollama-vram-requirements-for-local-llms
- llama.cpp GGUF 가이드 2026: https://www.decodesfuture.com/articles/llama-cpp-gguf-quantization-guide-2026

### llama.cpp 변환
- 양자화 실습 가이드: https://medium.com/@manyi.yim/a-guide-to-quantizing-llms-with-llama-cpp-83d667b5b343
- llama.cpp GitHub: https://github.com/ggml-org/llama.cpp
- HF->GGUF 변환 튜토리얼: https://github.com/ggml-org/llama.cpp/discussions/2948
- Ready Tensor GGUF 가이드: https://app.readytensor.ai/publications/llamacpp-guide-for-creating-ggufs-hcDn2L4uNtfz
- GGUF 양자화 실습: https://atalupadhyay.wordpress.com/2025/08/24/gguf-quantization-from-theory-to-practice/

### Unsloth GGUF 변환
- Unsloth GGUF 저장 공식 문서: https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf
- Unsloth Dynamic 2.0: https://unsloth.ai/blog/dynamic-v2

### Ollama
- Ollama 공식 문서: https://docs.ollama.com
- Modelfile 레퍼런스: https://docs.ollama.com/modelfile
- Ollama API: https://docs.ollama.com/api/introduction
- GPU 지원: https://docs.ollama.com/gpu
- 커스텀 Modelfile 가이드: https://oneuptime.com/blog/post/2026-02-02-ollama-custom-modelfiles/view
- Ollama Docker 가이드: https://oneuptime.com/blog/post/2026-01-27-ollama-docker/view

### Open-WebUI
- 공식 빠른 시작: https://docs.openwebui.com/getting-started/quick-start/
- 기능 목록: https://docs.openwebui.com/features/
- 리뷰 (2025): https://sider.ai/blog/ai-tools/open-webui-review-the-most-capable-self-hosted-ai-chat-interface-in-2025

### Docker Compose 예제
- Ollama + Open-WebUI GPU 스택: https://gist.github.com/usrbinkat/de44facc683f954bf0cca6c87e2f9f88
- Ollama Docker Compose 튜토리얼: https://geshan.com.np/blog/2025/02/ollama-docker-compose/
- Ollama Docker 레포지토리: https://github.com/mythrantic/ollama-docker

### 서빙 프레임워크 비교
- vLLM vs Ollama vs llama.cpp: https://particula.tech/blog/ollama-vs-vllm-comparison
- Docker Model Runner vs Ollama: https://www.glukhov.org/llm-hosting/comparisons/docker-model-runner-vs-ollama-comparison/
