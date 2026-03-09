# Docker GPU 환경 + vLLM 프로덕션 서빙 스택 연구 보고서

> 작성일: 2026-03-05
> 주제: 컨테이너 기반 GPU 서빙 환경 구축 및 vLLM 프로덕션 운영 전체 가이드

---

## 목차

1. [NVIDIA Container Toolkit 설정](#1-nvidia-container-toolkit-설정)
2. [vLLM 프로덕션 서빙](#2-vllm-프로덕션-서빙)
3. [Docker Compose 전체 스택](#3-docker-compose-전체-스택)
4. [Prometheus + Grafana 모니터링](#4-prometheus--grafana-모니터링)
5. [프로덕션 운영](#5-프로덕션-운영)

---

## 1. NVIDIA Container Toolkit 설정

### 1.1 개요

NVIDIA Container Toolkit은 Docker 컨테이너 내에서 GPU를 사용할 수 있게 해주는 도구 모음이다. 핵심 구성 요소는 다음과 같다:

- **libnvidia-container**: GPU 격리를 위한 라이브러리
- **nvidia-container-toolkit**: 컨테이너 런타임 hook
- **nvidia-container-runtime**: OCI 호환 런타임 래퍼
- **nvidia-ctk**: CLI 설정 도구

아키텍처 흐름:
```
Docker Engine → nvidia-container-runtime → libnvidia-container → Host GPU Driver → GPU Hardware
```

### 1.2 사전 요구사항

| 항목 | 요구 사항 |
|------|----------|
| Linux 커널 | 3.10 이상 |
| NVIDIA GPU | Kepler 아키텍처 이상 (Compute Capability 3.0+) |
| NVIDIA 드라이버 | 418.81.07 이상 (최신 권장) |
| Docker | 19.03 이상 (최신 권장) |

NVIDIA 드라이버 확인:
```bash
# 호스트에서 GPU 및 드라이버 확인
nvidia-smi

# 출력 예시:
# +-----------------------------------------------------------------------------+
# | NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 12.4     |
# | GPU  Name        Persistence-M | Bus-Id        Disp.A | Volatile Uncorr. ECC |
# | Fan  Temp   Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M.  |
# |   0  NVIDIA A100-SXM4...  On   | 00000000:00:04.0 Off |                    0  |
# | N/A   32C    P0    52W / 400W  |      0MiB / 40960MiB |      0%      Default  |
# +-----------------------------------------------------------------------------+
```

### 1.3 설치 방법 (Ubuntu 22.04/24.04)

#### Step 1: NVIDIA 드라이버 설치

```bash
# 방법 1: ubuntu-drivers 자동 설치 (권장)
sudo apt update
sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers autoinstall
sudo reboot

# 방법 2: NVIDIA 공식 저장소에서 설치
# CUDA keyring 추가
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# 드라이버 설치 (예: 550 버전)
sudo apt install -y nvidia-driver-550
sudo reboot
```

#### Step 2: Docker 설치

```bash
# Docker 공식 저장소 설정
sudo apt update
sudo apt install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# 현재 사용자를 docker 그룹에 추가 (재로그인 필요)
sudo usermod -aG docker $USER
```

#### Step 3: NVIDIA Container Toolkit 설치

```bash
# NVIDIA Container Toolkit 저장소 설정
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
sudo apt install -y nvidia-container-toolkit
```

#### Step 4: Docker GPU 런타임 설정

```bash
# Docker 런타임에 NVIDIA 런타임 등록
sudo nvidia-ctk runtime configure --runtime=docker

# 위 명령은 /etc/docker/daemon.json에 다음 내용을 자동 추가:
# {
#   "runtimes": {
#     "nvidia": {
#       "args": [],
#       "path": "nvidia-container-runtime"
#     }
#   }
# }

# Docker 재시작
sudo systemctl restart docker
```

#### Step 5: 설치 검증

```bash
# GPU 접근 테스트
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi

# 특정 GPU만 사용
docker run --rm --gpus '"device=0"' nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi

# 여러 GPU 지정
docker run --rm --gpus '"device=0,1"' nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

### 1.4 설치 방법 (CentOS/RHEL 8/9)

```bash
# NVIDIA Container Toolkit 저장소 설정
curl -s -L https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo | \
  sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo

# 설치
sudo dnf install -y nvidia-container-toolkit

# Docker 런타임 설정
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 1.5 GPU 메모리 제한 및 공유

#### Docker에서 GPU 할당 제어

```bash
# 전체 GPU 할당
docker run --gpus all ...

# 특정 GPU만 할당 (GPU ID로 지정)
docker run --gpus '"device=0"' ...
docker run --gpus '"device=0,2"' ...

# GPU UUID로 지정
docker run --gpus '"device=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"' ...
```

#### GPU 메모리 제한 (CUDA MPS 또는 애플리케이션 레벨)

Docker 자체는 GPU 메모리를 직접 제한하는 옵션을 제공하지 않는다. 대신 다음 방법을 사용한다:

```bash
# 방법 1: 환경 변수로 CUDA 메모리 제한
docker run --gpus all \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e CUDA_MEM_LIMIT=8589934592 \  # 8GB in bytes
  my-gpu-app

# 방법 2: NVIDIA MPS (Multi-Process Service) 사용
# - 여러 컨테이너가 하나의 GPU를 공유할 때 유용
# - CUDA 컨텍스트 오버헤드 감소
nvidia-cuda-mps-control -d  # MPS 데몬 시작

# 방법 3: vLLM의 --gpu-memory-utilization 옵션 (애플리케이션 레벨)
# vLLM 서빙 시 GPU 메모리 사용률을 0.0~1.0 사이로 설정
docker run --gpus all vllm/vllm-openai \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --gpu-memory-utilization 0.85
```

#### nvidia-smi 컨테이너 내 접근

```bash
# 컨테이너 내부에서 nvidia-smi 실행
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi

# docker-compose에서 GPU 설정
# deploy.resources.reservations.devices로 GPU 할당
```

### 1.6 기본 Docker GPU 런타임 설정 (선택)

모든 컨테이너에 기본적으로 GPU를 사용하려면:

```json
// /etc/docker/daemon.json
{
  "default-runtime": "nvidia",
  "runtimes": {
    "nvidia": {
      "args": [],
      "path": "nvidia-container-runtime"
    }
  }
}
```

> **주의**: `default-runtime`을 nvidia로 설정하면 모든 컨테이너가 GPU 런타임을 사용한다. 프로덕션에서는 필요한 컨테이너에만 `--gpus` 플래그를 사용하는 것을 권장한다.

---

## 2. vLLM 프로덕션 서빙

### 2.1 vLLM 개요

vLLM(Very Large Language Model)은 UC Berkeley Sky Computing Lab에서 개발한 오픈소스 LLM 추론 및 서빙 엔진이다. 2023년 출시 이후 Meta, Stripe, Mistral AI, Cohere, IBM 등에서 프로덕션 워크로드에 사용하고 있다.

**핵심 특징:**
- **PagedAttention**: OS 가상 메모리 개념을 KV 캐시에 적용, 메모리 낭비 60-80% 감소
- **Continuous Batching**: 동적 배치로 처리량 8-24배 향상
- **OpenAI 호환 API**: 기존 OpenAI SDK 코드와 호환
- **Tensor Parallelism**: 멀티 GPU 지원
- **CUDA Graph 최적화**: 추론 속도 향상
- **양자화 지원**: AWQ, GPTQ, FP8 등

**성능 수치 (벤치마크 기준):**

| 프레임워크 | 처리량 (tok/s) | 128 동시 요청 성공률 | TTFT | 적합 용도 |
|-----------|---------------|-------------------|------|----------|
| vLLM | 8,033 | 100% | 10.7ms | 프로덕션 서빙, 고부하 |
| TGI | ~4,000 | 95%+ | ~15ms | HuggingFace 생태계 |
| Ollama | 484 | 동시 요청 시 급락 | ~50ms | 개발/로컬 테스트 |
| llama.cpp | 8-15 (CPU) | N/A | N/A | CPU/엣지 |

### 2.2 PagedAttention 원리 (초보자 설명)

**비유: 도서관 좌석 배정 시스템**

전통적인 LLM 추론 = "좌석 전체 예약 시스템":
- 학생이 도서관에 오면, 최대 체류 시간(예: 8시간)에 해당하는 좌석을 미리 전부 예약
- 실제로 2시간만 있다가 가도 나머지 6시간분 좌석은 비어있지만 다른 학생 사용 불가
- 결과: 좌석(GPU 메모리)의 60-80%가 낭비

PagedAttention = "페이지 단위 유동 좌석 시스템":
- 좌석을 16석씩 "페이지"로 나눔
- 학생이 오면 1페이지(16석)만 우선 배정
- 필요할 때마다 1페이지씩 추가 배정 (비연속 위치 가능)
- 학생이 떠나면 즉시 페이지 반환 → 다른 학생 사용 가능
- 같은 수업을 듣는 학생들은 공통 자료 페이지를 공유

**기술적으로:**
```
전통 방식: [요청1: ████████________] [요청2: ██████__________]
                      ^낭비                    ^낭비

PagedAttention: [P1][P2][P3]...[Pn] - 비연속 페이지들이 필요한 만큼만 할당
                각 페이지 = 16 토큰의 KV 캐시
```

**핵심 이점:**
1. **비연속 저장**: KV 캐시가 GPU 메모리 어디에나 분산 저장 가능 → 단편화 해소
2. **동적 할당**: 토큰 생성에 따라 필요한 만큼만 메모리 할당
3. **메모리 공유**: 동일 프롬프트 프리픽스의 KV 캐시를 여러 요청이 공유 (최대 90% 절감)
4. **거의 0% 낭비**: 내부 단편화 제거

### 2.3 설치 및 설정

#### 방법 1: pip 설치

```bash
# 기본 설치 (CUDA 12.1 지원)
pip install vllm

# 소스에서 최신 버전 설치
pip install git+https://github.com/vllm-project/vllm.git

# FlashAttention 최적화 설치
pip install flash-attn

# GPU 확인
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"
```

#### 방법 2: Docker 설치 (프로덕션 권장)

```bash
# 공식 이미지 Pull
docker pull vllm/vllm-openai:latest

# 기본 실행 (단일 GPU)
docker run --runtime nvidia --gpus all \
  --name vllm-server \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 \
  --ipc=host \
  --env "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}" \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --trust-remote-code

# --ipc=host: 공유 메모리 제한 해제 (PyTorch 멀티프로세싱에 필요)
```

### 2.4 OpenAI 호환 API 서버 실행

#### 기본 서버 실행

```bash
# Python 모듈로 실행
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --port 8000 \
  --host 0.0.0.0

# Docker로 실행
docker run --runtime nvidia --gpus all \
  -p 8000:8000 \
  --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HUGGING_FACE_HUB_TOKEN=${HF_TOKEN} \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --host 0.0.0.0 \
  --port 8000
```

#### API 호출 테스트

```bash
# Chat Completions API (OpenAI 호환)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Docker란 무엇인가요?"}
    ],
    "max_tokens": 512,
    "temperature": 0.7
  }'

# Completions API
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "prompt": "Explain containerization in one paragraph:",
    "max_tokens": 200,
    "temperature": 0.7
  }'

# 모델 목록 확인
curl http://localhost:8000/v1/models

# 헬스체크
curl http://localhost:8000/health
```

#### Python SDK로 사용

```python
from openai import OpenAI

# vLLM 서버에 연결 (OpenAI SDK 그대로 사용)
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"  # vLLM은 기본적으로 API 키 검증 없음
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Docker에 대해 설명해주세요."}
    ],
    max_tokens=512,
    temperature=0.7
)
print(response.choices[0].message.content)
```

### 2.5 모델 로딩 설정

#### 양자화 (Quantization)

```bash
# AWQ 양자화 모델 서빙
docker run --runtime nvidia --gpus all \
  -p 8000:8000 --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model TheBloke/Llama-2-7B-Chat-AWQ \
  --quantization awq

# GPTQ 양자화
docker run --runtime nvidia --gpus all \
  -p 8000:8000 --ipc=host \
  vllm/vllm-openai:latest \
  --model TheBloke/Llama-2-7B-Chat-GPTQ \
  --quantization gptq

# FP8 양자화 (H100/Ada Lovelace GPU에서 최적)
docker run --runtime nvidia --gpus all \
  -p 8000:8000 --ipc=host \
  vllm/vllm-openai:latest \
  --model neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 \
  --quantization fp8
```

**양자화 방식 비교:**

| 방식 | 정밀도 | VRAM 절감 | 품질 손실 | 속도 | 적합 GPU |
|------|--------|----------|----------|------|---------|
| FP16 (기본) | 16비트 | 기준 | 없음 | 기준 | 모든 GPU |
| AWQ | 4비트 | ~75% | 매우 적음 | 빠름 | 모든 GPU |
| GPTQ | 4비트 | ~75% | 적음 | 보통 | 모든 GPU |
| FP8 | 8비트 | ~50% | 거의 없음 | 매우 빠름 | H100, L40S, RTX 4090 |

#### Tensor Parallelism (멀티 GPU)

```bash
# 2개 GPU로 70B 모델 서빙
docker run --runtime nvidia --gpus all \
  --name vllm-70b \
  -p 8000:8000 --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HUGGING_FACE_HUB_TOKEN=${HF_TOKEN} \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --tensor-parallel-size 2 \
  --trust-remote-code \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90

# 4개 GPU로 분산
# --tensor-parallel-size 4

# 8개 GPU (예: 8x A100으로 405B 모델)
# --tensor-parallel-size 8
```

**Tensor Parallelism 가이드:**

| 모델 크기 | 최소 GPU (FP16) | 최소 GPU (AWQ 4bit) | 권장 TP 크기 |
|----------|----------------|-------------------|------------|
| 7-8B | 1x 16GB | 1x 8GB | 1 |
| 13B | 1x 24GB | 1x 16GB | 1 |
| 34B | 2x 24GB | 1x 24GB | 1-2 |
| 70B | 4x 24GB or 2x 48GB | 2x 24GB | 2-4 |
| 405B | 8x 80GB | 4x 80GB | 4-8 |

### 2.6 성능 튜닝

#### 핵심 파라미터

```bash
docker run --runtime nvidia --gpus all \
  -p 8000:8000 --ipc=host \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct \
  \
  # === 메모리 관련 === #
  --gpu-memory-utilization 0.90 \    # GPU 메모리 사용률 (0.0~1.0, 기본: 0.90)
                                      # 높을수록 더 많은 요청 동시 처리 가능
                                      # 0.95 이상은 OOM 위험
  --max-model-len 4096 \             # 최대 시퀀스 길이 (입력+출력 합계)
                                      # 모델 기본값보다 줄이면 메모리 절약
  --kv-cache-dtype auto \            # KV 캐시 데이터 타입 (auto/fp8)
  \
  # === 배치/처리량 관련 === #
  --max-num-batched-tokens 32768 \   # 배치당 최대 토큰 수
  --max-num-seqs 256 \               # 최대 동시 시퀀스 수
  --enable-chunked-prefill \         # 큰 프리필을 청크로 분할 (안정성 향상)
  \
  # === 성능 최적화 === #
  --enforce-eager \                  # CUDA 그래프 비활성화 (디버깅용)
  # --enforce-eager 제거 시 CUDA 그래프 활성화 (기본, 더 빠름)
  --enable-prefix-caching \          # 프리픽스 캐싱 (반복 프롬프트 최적화)
  --swap-space 4 \                   # CPU 스왑 공간 (GB)
  \
  # === 서버 관련 === #
  --host 0.0.0.0 \
  --port 8000 \
  --api-key "your-secret-key" \      # API 키 설정
  --served-model-name "my-model"     # API에서 사용할 모델 이름
```

#### 성능 튜닝 가이드

| 파라미터 | 기본값 | 프로덕션 권장 | 설명 |
|---------|-------|------------|------|
| `--gpu-memory-utilization` | 0.90 | 0.85-0.92 | 너무 높으면 OOM, 너무 낮으면 낭비 |
| `--max-model-len` | 모델 기본 | 실제 필요 길이 | 불필요하게 크면 메모리 낭비 |
| `--max-num-seqs` | 256 | 워크로드에 따라 | 동시 요청 수 제한 |
| `--enable-prefix-caching` | off | on (반복 프롬프트) | 시스템 프롬프트 공유 시 큰 효과 |
| `--enable-chunked-prefill` | off | on (긴 프롬프트) | 긴 프롬프트의 안정적 처리 |

#### 메모리 부족 시 대응

```bash
# 1. max-model-len 줄이기
--max-model-len 2048  # 4096 → 2048

# 2. gpu-memory-utilization 높이기 (주의)
--gpu-memory-utilization 0.95

# 3. 양자화 적용
--quantization awq

# 4. KV 캐시를 FP8로 (H100 등)
--kv-cache-dtype fp8

# 5. enforce-eager 사용 (CUDA 그래프 메모리 절약, 속도는 감소)
--enforce-eager
```

### 2.7 vLLM vs Ollama vs TGI 상세 비교

| 특성 | vLLM | Ollama | TGI |
|------|------|--------|-----|
| **핵심 기술** | PagedAttention + Continuous Batching | llama.cpp 래퍼 | Continuous Batching + FlashAttention |
| **처리량** | 8,033 tok/s | 484 tok/s | ~4,000 tok/s |
| **동시 요청** | 128+ 동시 처리 | 1-4개 권장 | 64+ 동시 처리 |
| **메모리 효율** | 매우 높음 (PagedAttention) | 보통 (GGUF 양자화) | 높음 |
| **설치 난이도** | 보통 (GPU 런타임 필요) | 매우 쉬움 (1줄 설치) | 보통 |
| **API 호환성** | OpenAI 완전 호환 | OpenAI 호환 | OpenAI 호환 |
| **모델 형식** | HuggingFace (safetensors) | GGUF | HuggingFace |
| **멀티 GPU** | Tensor Parallelism | 제한적 | Tensor Parallelism |
| **양자화** | AWQ, GPTQ, FP8 | GGUF 양자화 (Q4, Q5, Q8) | AWQ, GPTQ, EETQ |
| **모니터링** | Prometheus 내장 (/metrics) | 제한적 | Prometheus 내장 |
| **프로덕션 적합성** | 최적 | 개발/데모용 | 적합 (HF 생태계) |
| **사용 기업** | Meta, Stripe, Mistral | 개인/소규모 팀 | HuggingFace, Bloomberg |
| **라이선스** | Apache 2.0 | MIT | Apache 2.0 |

**선택 기준:**
- **프로덕션 고부하 서빙** → vLLM (최고 처리량, 최적 메모리 효율)
- **빠른 개발/프로토타이핑** → Ollama (설치 1분, 간편한 모델 관리)
- **HuggingFace 생태계 통합** → TGI (HF Hub 직접 연동, 엔터프라이즈 기능)
- **CPU/엣지 배포** → llama.cpp 또는 Ollama

---

## 3. Docker Compose 전체 스택

### 3.1 전체 아키텍처

```
                    ┌─────────────────────────────────────────┐
                    │              Docker Network              │
                    │            (vllm-network)                │
                    │                                          │
    User ───────►  │  ┌──────────┐    ┌───────────────────┐  │
    (브라우저)      │  │ Open-WebUI│◄──►│  vLLM Server      │  │
    :3000          │  │  :8080    │    │  :8000             │  │
                    │  └──────────┘    │  (GPU: nvidia)     │  │
                    │                  │  /metrics           │  │
                    │                  └────────┬────────────┘  │
                    │                           │               │
                    │  ┌──────────┐    ┌────────▼────────────┐ │
                    │  │ Grafana  │◄──►│  Prometheus         │ │
                    │  │  :3001   │    │  :9090              │ │
                    │  └──────────┘    │  scrape /metrics    │ │
                    │                  └─────────────────────┘ │
                    │                                          │
                    │  ┌──────────────────────────────┐       │
                    │  │  모델 볼륨                     │       │
                    │  │  /models (읽기 전용)           │       │
                    │  └──────────────────────────────┘       │
                    └─────────────────────────────────────────┘
```

### 3.2 전체 docker-compose.yml

```yaml
# docker-compose.yml
# vLLM + Open-WebUI + Prometheus + Grafana 프로덕션 스택

version: "3.8"

networks:
  vllm-network:
    driver: bridge

volumes:
  vllm-models:        # 모델 파일 저장
  prometheus-data:     # Prometheus 시계열 데이터
  grafana-data:        # Grafana 대시보드/설정
  open-webui-data:     # Open-WebUI 사용자 데이터

services:
  # ===========================
  # 1. vLLM 추론 서버
  # ===========================
  vllm:
    image: vllm/vllm-openai:latest
    container_name: vllm-server
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all          # 전체 GPU 사용 (또는 count: 1)
              capabilities: [gpu]
    ports:
      - "8000:8000"
    volumes:
      - ${MODEL_PATH:-~/.cache/huggingface}:/root/.cache/huggingface
      - ./models:/models:ro       # 로컬 모델 파일 (읽기 전용)
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
      - VLLM_HOST_IP=0.0.0.0
    command: >
      --model ${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}
      --host 0.0.0.0
      --port 8000
      --max-model-len ${MAX_MODEL_LEN:-4096}
      --gpu-memory-utilization ${GPU_MEM_UTIL:-0.90}
      --tensor-parallel-size ${TP_SIZE:-1}
      --trust-remote-code
      --enable-prefix-caching
      --api-key ${VLLM_API_KEY:-}
      --served-model-name ${SERVED_MODEL_NAME:-default}
    ipc: host                      # PyTorch 공유 메모리
    networks:
      - vllm-network
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 120s           # 모델 로딩 시간 고려
    restart: unless-stopped
    logging:
      driver: "json-file"
      options:
        max-size: "100m"
        max-file: "5"

  # ===========================
  # 2. Open-WebUI (채팅 인터페이스)
  # ===========================
  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: open-webui
    ports:
      - "3000:8080"
    volumes:
      - open-webui-data:/app/backend/data
    environment:
      - OPENAI_API_BASE_URL=http://vllm:8000/v1
      - OPENAI_API_KEY=${VLLM_API_KEY:-dummy}
      - WEBUI_AUTH=true
      - WEBUI_NAME=LLM Service
      - DEFAULT_MODELS=${SERVED_MODEL_NAME:-default}
    networks:
      - vllm-network
    depends_on:
      vllm:
        condition: service_healthy
    restart: unless-stopped

  # ===========================
  # 3. Prometheus (메트릭 수집)
  # ===========================
  prometheus:
    image: prom/prometheus:latest
    container_name: prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - ./prometheus/alert-rules.yml:/etc/prometheus/alert-rules.yml:ro
      - prometheus-data:/prometheus
    command:
      - "--config.file=/etc/prometheus/prometheus.yml"
      - "--storage.tsdb.path=/prometheus"
      - "--storage.tsdb.retention.time=30d"
      - "--web.enable-lifecycle"           # 설정 리로드 API 활성화
      - "--web.console.libraries=/usr/share/prometheus/console_libraries"
      - "--web.console.templates=/usr/share/prometheus/consoles"
    networks:
      - vllm-network
    restart: unless-stopped

  # ===========================
  # 4. Grafana (시각화)
  # ===========================
  grafana:
    image: grafana/grafana:latest
    container_name: grafana
    ports:
      - "3001:3000"
    volumes:
      - grafana-data:/var/lib/grafana
      - ./grafana/provisioning/datasources:/etc/grafana/provisioning/datasources:ro
      - ./grafana/provisioning/dashboards:/etc/grafana/provisioning/dashboards:ro
      - ./grafana/dashboards:/var/lib/grafana/dashboards:ro
    environment:
      - GF_SECURITY_ADMIN_USER=${GRAFANA_USER:-admin}
      - GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_PASS:-admin}
      - GF_SERVER_ROOT_URL=http://localhost:3001
      - GF_INSTALL_PLUGINS=grafana-clock-panel
    networks:
      - vllm-network
    depends_on:
      - prometheus
    restart: unless-stopped

  # ===========================
  # 5. Alertmanager (알림, 선택사항)
  # ===========================
  alertmanager:
    image: prom/alertmanager:latest
    container_name: alertmanager
    ports:
      - "9093:9093"
    volumes:
      - ./alertmanager/alertmanager.yml:/etc/alertmanager/alertmanager.yml:ro
    command:
      - "--config.file=/etc/alertmanager/alertmanager.yml"
    networks:
      - vllm-network
    restart: unless-stopped
```

### 3.3 환경 변수 파일 (.env)

```bash
# .env 파일

# === 모델 설정 ===
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
SERVED_MODEL_NAME=llama-3.1-8b
MODEL_PATH=~/.cache/huggingface
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxx

# === vLLM 성능 설정 ===
MAX_MODEL_LEN=4096
GPU_MEM_UTIL=0.90
TP_SIZE=1

# === 보안 ===
VLLM_API_KEY=your-secure-api-key-here

# === Grafana ===
GRAFANA_USER=admin
GRAFANA_PASS=your-grafana-password
```

### 3.4 네트워크 설정 (서비스 간 통신)

Docker Compose의 `vllm-network` 브리지 네트워크에서 서비스 간 통신은 **서비스 이름**으로 이루어진다:

| 출발 서비스 | 도착 서비스 | 주소 | 용도 |
|-----------|-----------|------|------|
| Open-WebUI | vLLM | `http://vllm:8000/v1` | API 호출 |
| Prometheus | vLLM | `http://vllm:8000/metrics` | 메트릭 스크래핑 |
| Grafana | Prometheus | `http://prometheus:9090` | 데이터소스 |
| Prometheus | Alertmanager | `http://alertmanager:9093` | 알림 전송 |

> **핵심**: Docker Compose 네트워크에서 서비스 이름이 자동으로 DNS 이름으로 등록된다. `localhost` 대신 서비스 이름(예: `vllm`, `prometheus`)을 사용해야 한다.

### 3.5 볼륨 마운트 상세

```yaml
# 모델 파일 볼륨 (가장 중요)
volumes:
  - ${MODEL_PATH}:/root/.cache/huggingface    # HuggingFace 캐시
  - ./models:/models:ro                        # 로컬 모델 (읽기 전용)

# :ro = Read-Only 마운트 (보안 권장)
# 모델 파일은 컨테이너에서 수정할 필요 없으므로 ro 권장
```

**볼륨 마운트 정리:**

| 서비스 | 호스트 경로 | 컨테이너 경로 | 용도 | 모드 |
|--------|-----------|-------------|------|------|
| vLLM | `~/.cache/huggingface` | `/root/.cache/huggingface` | 모델 캐시 | rw |
| vLLM | `./models` | `/models` | 로컬 모델 | ro |
| Prometheus | `./prometheus/prometheus.yml` | `/etc/prometheus/prometheus.yml` | 설정 | ro |
| Grafana | `grafana-data` (named volume) | `/var/lib/grafana` | 대시보드/데이터 | rw |
| Open-WebUI | `open-webui-data` (named volume) | `/app/backend/data` | 사용자 데이터 | rw |

### 3.6 헬스체크 설정

```yaml
# vLLM 헬스체크 (모델 로딩에 시간이 걸리므로 start_period 넉넉히)
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 30s       # 30초마다 체크
  timeout: 10s        # 10초 내 응답 없으면 실패
  retries: 5          # 5회 연속 실패 시 unhealthy
  start_period: 120s  # 시작 후 2분간은 실패해도 무시 (모델 로딩 대기)

# 70B 모델 등 큰 모델은 start_period를 300s~600s로 늘려야 함
```

### 3.7 스택 실행

```bash
# 디렉토리 구조 준비
mkdir -p prometheus grafana/provisioning/datasources grafana/provisioning/dashboards grafana/dashboards alertmanager

# 설정 파일 생성 (아래 섹션 4 참고)

# 스택 시작
docker compose up -d

# 상태 확인
docker compose ps

# 로그 확인
docker compose logs -f vllm           # vLLM 로그
docker compose logs -f --tail 100     # 전체 로그 (최근 100줄)

# 스택 중지
docker compose down

# 볼륨 포함 완전 삭제
docker compose down -v
```

---

## 4. Prometheus + Grafana 모니터링

### 4.1 vLLM 메트릭 개요

vLLM은 `/metrics` 엔드포인트에서 Prometheus 형식 메트릭을 자동 노출한다 (별도 설정 불필요).

**핵심 메트릭 목록:**

| 메트릭 이름 | 타입 | 설명 |
|------------|------|------|
| `vllm:e2e_request_latency_seconds` | Histogram | 요청 전체 레이턴시 (초) |
| `vllm:time_to_first_token_seconds` | Histogram | 첫 번째 토큰까지 시간 (TTFT) |
| `vllm:time_per_output_token_seconds` | Histogram | 토큰 간 레이턴시 (TPOT) |
| `vllm:num_requests_running` | Gauge | 현재 실행 중인 요청 수 |
| `vllm:num_requests_waiting` | Gauge | 대기 중인 요청 수 |
| `vllm:num_requests_swapped` | Gauge | 스왑된 요청 수 |
| `vllm:kv_cache_usage_perc` | Gauge | KV 캐시 사용률 (0~1) |
| `vllm:gpu_prefix_cache_hit_rate` | Gauge | 프리픽스 캐시 히트율 |
| `vllm:prompt_tokens_total` | Counter | 총 프롬프트 토큰 수 |
| `vllm:generation_tokens_total` | Counter | 총 생성 토큰 수 |
| `vllm:request_success_total` | Counter | 완료된 요청 수 (finish reason별) |
| `vllm:request_prompt_tokens` | Histogram | 요청별 프롬프트 토큰 수 분포 |
| `vllm:request_generation_tokens` | Histogram | 요청별 생성 토큰 수 분포 |
| `vllm:request_queue_time_seconds` | Histogram | 큐 대기 시간 |
| `vllm:request_inference_time_seconds` | Histogram | 추론 시간 |
| `vllm:request_prefill_time_seconds` | Histogram | 프리필 시간 |

### 4.2 Prometheus 설정 (prometheus.yml)

```yaml
# prometheus/prometheus.yml

global:
  scrape_interval: 15s          # 15초마다 메트릭 수집
  evaluation_interval: 15s      # 15초마다 알림 규칙 평가
  scrape_timeout: 10s

# 알림 매니저 연결
alerting:
  alertmanagers:
    - static_configs:
        - targets:
            - alertmanager:9093

# 알림 규칙 파일
rule_files:
  - "alert-rules.yml"

# 스크래핑 대상 설정
scrape_configs:
  # Prometheus 자체 메트릭
  - job_name: "prometheus"
    static_configs:
      - targets: ["localhost:9090"]

  # vLLM 서버 메트릭
  - job_name: "vllm"
    scrape_interval: 5s          # vLLM은 더 자주 수집 (5초)
    metrics_path: "/metrics"
    static_configs:
      - targets: ["vllm:8000"]
        labels:
          service: "vllm-inference"
          model: "llama-3.1-8b"

  # Node Exporter (호스트 시스템 메트릭, 선택사항)
  # - job_name: "node"
  #   static_configs:
  #     - targets: ["node-exporter:9100"]

  # NVIDIA DCGM Exporter (GPU 하드웨어 메트릭, 선택사항)
  # - job_name: "dcgm"
  #   scrape_interval: 5s
  #   static_configs:
  #     - targets: ["dcgm-exporter:9400"]
```

### 4.3 알림 규칙 (alert-rules.yml)

```yaml
# prometheus/alert-rules.yml

groups:
  - name: vllm_alerts
    rules:
      # vLLM 서버 다운
      - alert: VLLMServerDown
        expr: up{job="vllm"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "vLLM 서버가 다운되었습니다"
          description: "vLLM 서버가 1분 이상 응답하지 않습니다."

      # 높은 요청 레이턴시 (P99 > 30초)
      - alert: VLLMHighLatency
        expr: histogram_quantile(0.99, sum(rate(vllm:e2e_request_latency_seconds_bucket[5m])) by (le)) > 30
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "vLLM P99 레이턴시가 30초를 초과합니다"
          description: "최근 5분간 P99 레이턴시: {{ $value }}초"

      # KV 캐시 사용률 높음 (>95%)
      - alert: VLLMHighKVCacheUsage
        expr: vllm:kv_cache_usage_perc > 0.95
        for: 2m
        labels:
          severity: warning
        annotations:
          summary: "vLLM KV 캐시 사용률이 95%를 초과합니다"
          description: "현재 KV 캐시 사용률: {{ $value | humanizePercentage }}"

      # 대기 요청이 많음 (>50)
      - alert: VLLMHighQueueDepth
        expr: vllm:num_requests_waiting > 50
        for: 3m
        labels:
          severity: warning
        annotations:
          summary: "vLLM 대기 큐가 깊어지고 있습니다"
          description: "현재 대기 중인 요청: {{ $value }}개"

      # 에러율 높음 (>5%)
      - alert: VLLMHighErrorRate
        expr: |
          rate(vllm:request_success_total{finished_reason="error"}[5m])
          / rate(vllm:request_success_total[5m]) > 0.05
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "vLLM 에러율이 5%를 초과합니다"
```

### 4.4 Alertmanager 설정

```yaml
# alertmanager/alertmanager.yml

global:
  resolve_timeout: 5m

route:
  group_by: ["alertname", "severity"]
  group_wait: 10s
  group_interval: 10s
  repeat_interval: 1h
  receiver: "default"
  routes:
    - match:
        severity: critical
      receiver: "slack-critical"
    - match:
        severity: warning
      receiver: "slack-warning"

receivers:
  - name: "default"
    webhook_configs: []

  - name: "slack-critical"
    slack_configs:
      - api_url: "${SLACK_WEBHOOK_URL}"
        channel: "#alerts-critical"
        title: '{{ .GroupLabels.alertname }}'
        text: '{{ range .Alerts }}{{ .Annotations.description }}{{ end }}'
        send_resolved: true

  - name: "slack-warning"
    slack_configs:
      - api_url: "${SLACK_WEBHOOK_URL}"
        channel: "#alerts-warning"
        title: '{{ .GroupLabels.alertname }}'
        text: '{{ range .Alerts }}{{ .Annotations.description }}{{ end }}'
        send_resolved: true
```

### 4.5 Grafana 자동 프로비저닝

#### 데이터소스 설정

```yaml
# grafana/provisioning/datasources/datasource.yml

apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
    editable: false
```

#### 대시보드 프로비저닝 설정

```yaml
# grafana/provisioning/dashboards/dashboard.yml

apiVersion: 1

providers:
  - name: "vLLM Dashboards"
    orgId: 1
    folder: "vLLM"
    type: file
    disableDeletion: false
    editable: true
    options:
      path: /var/lib/grafana/dashboards
      foldersFromFilesStructure: true
```

### 4.6 Grafana 대시보드 구성 가이드

vLLM 공식 Grafana 대시보드 JSON을 기반으로 구성하거나, 다음 패널들을 수동으로 구성한다:

**권장 대시보드 패널:**

| 패널 이름 | 메트릭/쿼리 | 타입 | 설명 |
|----------|-----------|------|------|
| 요청 레이턴시 P99/P95/P50 | `histogram_quantile(0.99, sum(rate(vllm:e2e_request_latency_seconds_bucket[$__rate_interval])) by (le))` | Time Series | 레이턴시 추이 |
| TTFT (첫 토큰 시간) | `histogram_quantile(0.95, sum(rate(vllm:time_to_first_token_seconds_bucket[$__rate_interval])) by (le))` | Time Series | 응답 시작 시간 |
| TPOT (토큰 간 시간) | `histogram_quantile(0.95, sum(rate(vllm:time_per_output_token_seconds_bucket[$__rate_interval])) by (le))` | Time Series | 스트리밍 속도 |
| 처리량 (토큰/초) | `rate(vllm:generation_tokens_total[$__rate_interval])` | Time Series | 초당 생성 토큰 |
| 요청 수 (실행/대기/스왑) | `vllm:num_requests_running`, `..waiting`, `..swapped` | Time Series | 요청 상태 분포 |
| KV 캐시 사용률 | `vllm:kv_cache_usage_perc` | Gauge | 메모리 압박 지표 |
| 프리픽스 캐시 히트율 | `vllm:gpu_prefix_cache_hit_rate` | Gauge | 캐시 효율성 |
| 총 요청 수 | `sum(rate(vllm:request_success_total[$__rate_interval]))` | Stat | 초당 처리 요청 |
| 프롬프트 토큰 분포 | `histogram_quantile(0.50, sum(rate(vllm:request_prompt_tokens_bucket[$__rate_interval])) by (le))` | Time Series | 입력 길이 분포 |

**GPU 하드웨어 메트릭 (DCGM Exporter 추가 시):**

| 메트릭 | 쿼리 | 설명 |
|--------|------|------|
| GPU 사용률 | `DCGM_FI_DEV_GPU_UTIL` | GPU 코어 사용률 % |
| GPU 메모리 사용 | `DCGM_FI_DEV_FB_USED` | 프레임버퍼 사용량 |
| GPU 온도 | `DCGM_FI_DEV_GPU_TEMP` | GPU 온도 |
| 전력 소비 | `DCGM_FI_DEV_POWER_USAGE` | 현재 전력 사용 |

#### DCGM Exporter 추가 (선택사항)

```yaml
# docker-compose.yml에 추가
  dcgm-exporter:
    image: nvcr.io/nvidia/k8s/dcgm-exporter:3.3.5-3.4.0-ubuntu22.04
    container_name: dcgm-exporter
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ports:
      - "9400:9400"
    networks:
      - vllm-network
    restart: unless-stopped
```

Prometheus에 스크래핑 추가:
```yaml
  - job_name: "dcgm"
    scrape_interval: 5s
    static_configs:
      - targets: ["dcgm-exporter:9400"]
```

---

## 5. 프로덕션 운영

### 5.1 로드 밸런싱 (여러 모델 서빙)

#### 방법 1: 여러 vLLM 인스턴스 + Nginx

```yaml
# docker-compose.yml에 Nginx 로드밸런서 추가
  nginx:
    image: nginx:latest
    container_name: nginx-lb
    ports:
      - "80:80"
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf:ro
    networks:
      - vllm-network
    depends_on:
      - vllm-1
      - vllm-2
    restart: unless-stopped

  vllm-1:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["0"]
              capabilities: [gpu]
    command: >
      --model meta-llama/Llama-3.1-8B-Instruct
      --host 0.0.0.0 --port 8000
      --served-model-name llama-8b
    # ...

  vllm-2:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["1"]
              capabilities: [gpu]
    command: >
      --model mistralai/Mistral-7B-Instruct-v0.3
      --host 0.0.0.0 --port 8000
      --served-model-name mistral-7b
    # ...
```

```nginx
# nginx/nginx.conf
upstream vllm_backend {
    # 라운드 로빈 (기본)
    server vllm-1:8000;
    server vllm-2:8000;

    # 또는 least_conn (최소 연결 수 기반)
    # least_conn;
}

server {
    listen 80;

    location /v1/ {
        proxy_pass http://vllm_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 300s;   # LLM 응답은 오래 걸릴 수 있음
        proxy_send_timeout 300s;
    }

    # 스트리밍 지원
    location /v1/chat/completions {
        proxy_pass http://vllm_backend;
        proxy_set_header Host $host;
        proxy_buffering off;        # 스트리밍을 위해 버퍼링 비활성화
        proxy_read_timeout 300s;
    }
}
```

#### 방법 2: LiteLLM Proxy (LLM 전용 게이트웨이)

```yaml
  litellm:
    image: ghcr.io/berriai/litellm:main-latest
    container_name: litellm-proxy
    ports:
      - "4000:4000"
    volumes:
      - ./litellm/config.yaml:/app/config.yaml
    command: --config /app/config.yaml
    networks:
      - vllm-network
```

```yaml
# litellm/config.yaml
model_list:
  - model_name: "gpt-4"           # API에서 사용할 이름
    litellm_params:
      model: "openai/llama-8b"
      api_base: "http://vllm-1:8000/v1"
      api_key: "dummy"

  - model_name: "gpt-3.5-turbo"
    litellm_params:
      model: "openai/mistral-7b"
      api_base: "http://vllm-2:8000/v1"
      api_key: "dummy"

# 폴백 및 로드밸런싱
  - model_name: "default"
    litellm_params:
      model: "openai/llama-8b"
      api_base: "http://vllm-1:8000/v1"
    metadata:
      weight: 0.7                  # 70% 트래픽
  - model_name: "default"
    litellm_params:
      model: "openai/llama-8b"
      api_base: "http://vllm-3:8000/v1"
    metadata:
      weight: 0.3                  # 30% 트래픽
```

### 5.2 모델 핫 스왑 (다운타임 없는 모델 교체)

vLLM 자체는 런타임 모델 교체를 지원하지 않으므로, 블루-그린 배포 전략을 사용한다.

#### 블루-그린 배포 절차

```bash
# Step 1: 새 모델로 "그린" 인스턴스 시작
docker compose -f docker-compose.yml up -d vllm-green

# Step 2: 그린 인스턴스 헬스체크 대기
until curl -sf http://localhost:8001/health; do
  echo "Waiting for green instance..."
  sleep 10
done

# Step 3: 로드밸런서를 그린으로 전환
# nginx/nginx.conf에서 upstream 변경 후:
docker exec nginx-lb nginx -s reload

# Step 4: 블루 인스턴스 종료
docker compose stop vllm-blue
docker compose rm -f vllm-blue

# Step 5: 그린을 블루로 이름 변경 (다음 배포 준비)
```

#### 자동화 스크립트

```bash
#!/bin/bash
# deploy-model.sh - 다운타임 없는 모델 교체 스크립트

NEW_MODEL=$1
NEW_CONTAINER="vllm-green"
OLD_CONTAINER="vllm-blue"
HEALTH_URL="http://localhost:8001/health"
MAX_WAIT=600  # 최대 10분 대기

echo "=== 새 모델 배포: ${NEW_MODEL} ==="

# 1. 새 인스턴스 시작
MODEL_NAME=${NEW_MODEL} docker compose up -d ${NEW_CONTAINER}

# 2. 헬스체크 대기
elapsed=0
while ! curl -sf ${HEALTH_URL} > /dev/null 2>&1; do
  if [ $elapsed -ge $MAX_WAIT ]; then
    echo "ERROR: 헬스체크 타임아웃"
    docker compose stop ${NEW_CONTAINER}
    exit 1
  fi
  echo "대기 중... (${elapsed}s/${MAX_WAIT}s)"
  sleep 10
  elapsed=$((elapsed + 10))
done

echo "그린 인스턴스 준비 완료"

# 3. 트래픽 전환
# (Nginx 설정 변경 또는 DNS 전환)
docker exec nginx-lb nginx -s reload

# 4. 기존 인스턴스의 진행 중 요청 완료 대기
sleep 30

# 5. 기존 인스턴스 종료
docker compose stop ${OLD_CONTAINER}

echo "=== 배포 완료: ${NEW_MODEL} ==="
```

### 5.3 로그 관리 및 디버깅

#### Docker 로그 설정

```yaml
# docker-compose.yml의 각 서비스에 로그 설정 추가
    logging:
      driver: "json-file"
      options:
        max-size: "100m"    # 파일당 최대 100MB
        max-file: "5"       # 최대 5개 파일 (총 500MB)
```

#### 로그 확인 명령어

```bash
# vLLM 서버 로그 실시간 확인
docker compose logs -f vllm

# 최근 100줄만 확인
docker compose logs --tail 100 vllm

# 타임스탬프 포함
docker compose logs -f -t vllm

# 특정 시간 이후 로그
docker compose logs --since 2026-03-05T10:00:00 vllm

# 에러만 필터링
docker compose logs vllm 2>&1 | grep -i "error\|exception\|OOM"
```

#### vLLM 디버깅

```bash
# 상세 로깅 활성화
docker run --runtime nvidia --gpus all \
  -e VLLM_LOGGING_LEVEL=DEBUG \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct

# GPU 메모리 상태 확인 (컨테이너 내부)
docker exec vllm-server nvidia-smi

# vLLM 메트릭 직접 확인
curl http://localhost:8000/metrics | grep vllm

# 모델 정보 확인
curl http://localhost:8000/v1/models | python3 -m json.tool

# 컨테이너 리소스 사용 확인
docker stats vllm-server
```

#### 흔한 문제 및 해결

| 문제 | 원인 | 해결 |
|------|------|------|
| `CUDA out of memory` | GPU 메모리 부족 | `--gpu-memory-utilization` 낮추기 또는 `--max-model-len` 줄이기 |
| `torch.cuda.OutOfMemoryError` | 모델이 GPU에 안 들어감 | 양자화 적용 또는 tensor parallelism 사용 |
| 컨테이너 즉시 종료 | NVIDIA 런타임 미설정 | `nvidia-ctk runtime configure --runtime=docker` |
| 느린 첫 요청 | CUDA 그래프 워밍업 | 정상 동작 (첫 요청 후 빨라짐) |
| `/metrics` 빈 응답 | 모델 미로딩 | `start_period` 충분히 설정, 로그 확인 |

### 5.4 보안 설정

#### API 키 설정

```bash
# vLLM API 키 설정
docker run --runtime nvidia --gpus all \
  -p 8000:8000 \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --api-key "your-secure-api-key"

# 클라이언트에서 API 키 사용
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer your-secure-api-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "...", "messages": [...]}'
```

#### 네트워크 격리

```yaml
# docker-compose.yml - 내부/외부 네트워크 분리
networks:
  frontend:       # 외부 접근 가능
    driver: bridge
  backend:        # 내부 서비스 전용
    driver: bridge
    internal: true  # 외부 접근 차단

services:
  nginx:
    networks:
      - frontend
      - backend    # 두 네트워크 모두 연결

  vllm:
    networks:
      - backend    # 내부 네트워크만 (외부 직접 접근 불가)

  prometheus:
    networks:
      - backend

  grafana:
    networks:
      - frontend    # 대시보드 외부 접근
      - backend     # Prometheus 연결
```

#### vLLM 보안 권장사항 (공식 문서 기반)

1. **개발 모드 비활성화**: 프로덕션에서 `VLLM_SERVER_DEV_MODE=1` 절대 사용 금지
2. **리버스 프록시 배포**: vLLM을 직접 노출하지 말고 Nginx/Traefik 뒤에 배치
3. **네트워크 격리**: vLLM 노드를 전용 격리 네트워크에 배치
4. **VLLM_HOST_IP 설정**: 기본값 대신 특정 IP 주소 지정
5. **방화벽 설정**: API 서버 포트만 외부 노출, 내부 통신 포트는 차단
6. **미디어 URL 도메인 제한**: `--allowed-media-domains`로 SSRF 공격 방지
7. **토크나이저 정보 엔드포인트**: `--enable-tokenizer-info-endpoint`는 필요 시에만 활성화

### 5.5 백업 및 복구 전략

#### 백업 대상

| 대상 | 경로 | 빈도 | 방법 |
|------|------|------|------|
| 모델 파일 | `~/.cache/huggingface` | 변경 시 | rsync / 오브젝트 스토리지 |
| Prometheus 데이터 | `prometheus-data` 볼륨 | 일간 | 스냅샷 API |
| Grafana 대시보드 | `grafana-data` 볼륨 | 변경 시 | JSON 내보내기 |
| 설정 파일 | `./prometheus/`, `./grafana/`, `.env` | 변경 시 | Git |
| Open-WebUI 데이터 | `open-webui-data` 볼륨 | 일간 | 볼륨 백업 |

#### 백업 스크립트

```bash
#!/bin/bash
# backup.sh - 주요 데이터 백업

BACKUP_DIR="/backup/vllm-stack/$(date +%Y%m%d)"
mkdir -p ${BACKUP_DIR}

# 1. 설정 파일 백업 (Git으로 관리 권장)
tar czf ${BACKUP_DIR}/configs.tar.gz \
  docker-compose.yml .env \
  prometheus/ grafana/ alertmanager/ nginx/

# 2. Prometheus 스냅샷 (API 사용)
curl -X POST http://localhost:9090/api/v1/admin/tsdb/snapshot
# 스냅샷 파일을 백업 디렉토리로 복사

# 3. Grafana 대시보드 내보내기
# Grafana API로 대시보드 JSON 내보내기
curl -s "http://admin:${GRAFANA_PASS}@localhost:3001/api/dashboards/db/vllm-monitoring" \
  > ${BACKUP_DIR}/grafana-dashboard.json

# 4. Docker 볼륨 백업
docker run --rm \
  -v open-webui-data:/data \
  -v ${BACKUP_DIR}:/backup \
  alpine tar czf /backup/open-webui-data.tar.gz -C /data .

echo "백업 완료: ${BACKUP_DIR}"
```

#### 복구 절차

```bash
# 1. 설정 파일 복구
tar xzf configs.tar.gz

# 2. Docker 볼륨 복구
docker volume create open-webui-data
docker run --rm \
  -v open-webui-data:/data \
  -v /backup/vllm-stack/20260305:/backup \
  alpine tar xzf /backup/open-webui-data.tar.gz -C /data

# 3. 스택 재시작
docker compose up -d

# 4. Grafana 대시보드 복원
curl -X POST "http://admin:${GRAFANA_PASS}@localhost:3001/api/dashboards/db" \
  -H "Content-Type: application/json" \
  -d @grafana-dashboard.json
```

---

## 부록: 빠른 시작 체크리스트

### 최소 구성 (단일 GPU + vLLM + Open-WebUI)

```bash
# 1. NVIDIA Container Toolkit 설치 (Ubuntu)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 2. GPU 확인
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi

# 3. vLLM 서버 시작
docker run -d --runtime nvidia --gpus all \
  --name vllm -p 8000:8000 --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HUGGING_FACE_HUB_TOKEN=${HF_TOKEN} \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --gpu-memory-utilization 0.90

# 4. API 테스트
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"Hello!"}]}'
```

---

## 출처

### NVIDIA Container Toolkit
- NVIDIA Container Toolkit 공식 설치 가이드: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
- NVIDIA Container Toolkit GitHub: https://github.com/NVIDIA/nvidia-container-toolkit
- AWS re:Post - NVIDIA 드라이버/CUDA/Container Toolkit 설치: https://repost.aws/articles/ARWGxLArMBQ4y1MKoSHTq3gQ
- NVIDIA AI Enterprise Docker 설정: https://docs.nvidia.com/ai-enterprise/deployment/vmware/latest/docker.html
- A Beginner's Guide to NVIDIA Container Toolkit on Docker (Medium): https://medium.com/@u.mele.coding/a-beginners-guide-to-nvidia-container-toolkit-on-docker-92b645f92006

### vLLM
- vLLM 공식 사이트: https://vllm.ai/
- vLLM Docker Deployment Guide (inference.net): https://inference.net/content/vllm-docker-deployment
- vLLM Production Deployment (Introl Blog): https://introl.com/blog/vllm-production-deployment-inference-serving-architecture
- vLLM Production Guide 2025 (Christian Taillon): https://christiant.io/vLLM
- vLLM LLM Serving 설정 (OneUptime): https://oneuptime.com/blog/post/2026-01-25-vllm-llm-serving/view
- vLLM Tutorial (TechTide): https://techtidesolutions.com/blog/vllm-tutorial/
- vLLM 보안 가이드: https://docs.vllm.ai/en/stable/usage/security/
- vLLM 메트릭 문서: https://docs.vllm.ai/en/stable/design/metrics/

### 모니터링
- vLLM Prometheus + Grafana 공식 예제: https://docs.vllm.ai/en/v0.8.2/getting_started/examples/prometheus_grafana.html
- Prometheus with Docker Compose (Last9): https://last9.io/blog/prometheus-with-docker-compose/
- Docker-based Monitoring with Prometheus and Grafana (Dev.to): https://dev.to/yagyandatta/building-a-docker-based-monitoring-system-with-prometheus-and-grafana
- vLLM Observability with OpenTelemetry (Parseable): https://www.parseable.com/blog/vllm-inference-metrics-otel
- vLLM Monitoring Grafana Dashboard: https://grafana.com/grafana/dashboards/24755-vllm-monitoring-v1/
- Multiple NVIDIA GPU Metrics Dashboard: https://grafana.com/grafana/dashboards/23136-multiple-nvidia-gpu-metrics/

### 서빙 프레임워크 비교
- vLLM vs Ollama vs llama.cpp vs TGI 비교: https://itecsonline.com/post/vllm-vs-ollama-vs-llama.cpp-vs-tgi-vs-tensort
- Ollama vs vLLM 비교 (Particula): https://particula.tech/blog/ollama-vs-vllm-comparison
- llama.cpp vs Ollama vs vLLM 가이드: https://www.decodesfuture.com/articles/llama-cpp-vs-ollama-vs-vllm-local-llm-stack-guide

### 프로덕션 운영
- Deploying LLMs in Production (Medium): https://medium.com/@adnanmasood/deploying-llms-in-production-lessons-from-the-trenches
- vLLM Production Stack (K8S): https://blog.vllm.ai/2025/01/27/vllm-production-stack.html
- EaseCloud vLLM Throughput Guide: https://blog.easecloud.io/en/ai-cloud/increase-throughput-with-vllm-serving/
