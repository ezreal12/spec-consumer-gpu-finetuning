# Docker GPU 환경 + vLLM 프로덕션 서빙 스택 실전 가이드

> 조사일: 2026-03-05
> 목적: 초급 개발자가 Docker 환경에서 파인튜닝 모델을 프로덕션 서빙하는 전체 스택 구축 실전 가이드

---

## 1. NVIDIA Container Toolkit 설치 실전

### 1.1 Ubuntu 22.04 Step-by-Step 설치

#### 사전 요구사항
- Ubuntu 22.04 LTS
- NVIDIA GPU 드라이버가 설치되어 있어야 함 (nvidia-driver-550 이상 권장)
- Docker Engine이 설치되어 있어야 함

#### Step 1: 기본 의존성 설치
```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
```

#### Step 2: NVIDIA Container Toolkit 저장소 추가
```bash
# GPG 키 등록
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

# 저장소 추가
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
```

#### Step 3: 패키지 설치
```bash
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
```

특정 버전 고정 설치 (안정성을 위해 권장):
```bash
export NVIDIA_CONTAINER_TOOLKIT_VERSION=1.17.8-1
sudo apt-get install -y \
  nvidia-container-toolkit=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  nvidia-container-toolkit-base=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container-tools=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container1=${NVIDIA_CONTAINER_TOOLKIT_VERSION}
```

#### Step 4: Docker 런타임 설정
```bash
# Docker에 NVIDIA 런타임 등록
sudo nvidia-ctk runtime configure --runtime=docker

# Docker 데몬 재시작
sudo systemctl restart docker
```

이 명령은 `/etc/docker/daemon.json`에 NVIDIA 런타임을 자동으로 추가한다. 설정 확인:
```json
{
  "runtimes": {
    "nvidia": {
      "path": "nvidia-container-runtime",
      "runtimeArgs": []
    }
  }
}
```

#### Step 5: 검증
```bash
# GPU가 Docker 컨테이너에서 인식되는지 확인
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

성공 시 GPU 정보(모델명, 메모리, 드라이버 버전 등)가 출력된다.

```bash
# GPU 목록만 간단히 확인
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi --list-gpus
```

### 1.2 WSL2에서 GPU Docker 설정 (Windows 사용자용)

#### 사전 요구사항
- Windows 10/11 (최신 업데이트)
- NVIDIA Windows 드라이버 R495 이상 (WSL2 CUDA 지원 포함)
- WSL2 설치 및 Ubuntu 22.04 배포판

#### 핵심 차이점
WSL2에서는 **Windows 호스트에 설치된 NVIDIA 드라이버가 자동으로 WSL2에 전달**된다. WSL2 내부에 별도의 NVIDIA 드라이버를 설치하면 안 된다.

#### 설치 순서
1. **Windows 측**: 최신 NVIDIA 드라이버 설치 (GeForce Experience 또는 NVIDIA 웹사이트)
2. **WSL2 업데이트**: `wsl --update` (PowerShell에서 실행)
3. **WSL2 내부**: Docker Engine + NVIDIA Container Toolkit 설치 (위 Ubuntu 설치와 동일)

#### Docker Desktop 사용 시
Docker Desktop을 사용하는 경우 WSL2 백엔드가 활성화되어 있으면 GPU 지원이 자동으로 동작한다:
```bash
# 검증
docker run --rm -it --gpus=all nvcr.io/nvidia/k8s/cuda-sample:nbody nbody -gpu -benchmark
```

#### WSL2 주의사항
- `nvidia-smi`가 WSL2에서는 제한된 기능만 제공 (일부 메트릭 미지원)
- GPU 메모리 사용률 설정 시 0.75 이하로 시작하는 것이 안전 (WSL2 오버헤드 고려)
- Legacy CUDA IPC API는 R510 이상 드라이버에서만 지원

### 1.3 흔한 설치 오류와 해결법

| 오류 | 원인 | 해결법 |
|------|------|--------|
| `nvidia-container-cli: initialization error` | 드라이버 미설치 또는 버전 불일치 | `nvidia-smi`로 드라이버 확인, 최신 드라이버 재설치 |
| `could not select device driver "nvidia"` | nvidia-container-toolkit 미설치 또는 Docker 재시작 미수행 | `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| Signed-By 옵션 충돌 | 기존 저장소 설정 충돌 | `/etc/apt/sources.list.d/nvidia-container-toolkit.list` 삭제 후 재등록 |
| `docker: Error response from daemon: could not select device driver` | Docker 데몬에 런타임 미등록 | `daemon.json` 확인 후 Docker 재시작 |

---

## 2. vLLM 서빙 실전

### 2.1 pip 설치 vs Docker 이미지 비교

| 항목 | pip 설치 | Docker 이미지 |
|------|----------|--------------|
| 설치 방법 | `pip install vllm` | `docker pull vllm/vllm-openai:latest` |
| 환경 의존성 | CUDA, PyTorch 직접 관리 | 모든 의존성 포함 |
| 재현성 | 환경별 차이 발생 가능 | 동일한 환경 보장 |
| 업데이트 | `pip install --upgrade vllm` | 이미지 태그 변경 |
| 프로덕션 권장 | 비추 | **추천** |
| 디버깅 | 쉬움 (로컬 환경) | 로그 확인 필요 (`docker logs`) |

프로덕션 환경에서는 **Docker 이미지 사용을 강력히 권장**한다. 환경 재현성과 배포 일관성이 보장된다.

### 2.2 vLLM 서버 시작 명령어 상세

#### 기본 Docker 실행
```bash
docker run -d \
  --name vllm-server \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}" \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --dtype auto
```

#### 주요 플래그 상세 설명

| 플래그 | 기본값 | 설명 |
|--------|--------|------|
| `--model` | 필수 | HuggingFace 모델 ID 또는 로컬 경로 |
| `--max-model-len` | 모델 설정값 | 최대 컨텍스트 길이. KV 캐시 크기에 직접 영향. 메모리 부족 시 줄여야 함 |
| `--gpu-memory-utilization` | 0.9 | GPU 메모리 사용 비율 (0~1). 0.9 = 90% 사용 |
| `--dtype` | auto | 데이터 타입. auto/float16/bfloat16/float32. auto 권장 |
| `--tensor-parallel-size` | 1 | 텐서 병렬화 GPU 수. 70B 모델은 4GPU 이상 필요 |
| `--max-num-batched-tokens` | 자동 | 배치당 최대 토큰 수. 처리량 조절 |
| `--max-num-seqs` | 256 | 동시 처리 최대 시퀀스 수 |
| `--block-size` | 자동 | KV 캐시 블록 크기 (1/8/16/32). CUDA에서 32 이하 |
| `--swap-space` | 4 | CPU swap 공간 (GiB) |
| `--enforce-eager` | False | CUDA 그래프 비활성화. 메모리 절약에 유용 |
| `--enable-prefix-caching` | False | Prefix 캐싱 활성화. 반복 프롬프트 시 성능 향상 |
| `--host` | 0.0.0.0 | 바인드 호스트 |
| `--port` | 8000 | 서버 포트 |
| `--api-key` | None | API 키 인증 설정 |
| `--load-format` | auto | 모델 포맷: auto/pt/safetensors/gguf/bitsandbytes 등 |
| `--quantization` | None | 양자화 방식: awq/gptq/bitsandbytes 등 |
| `--kv-cache-dtype` | auto | KV 캐시 데이터 타입. fp8 지원 (CUDA 11.8+) |

### 2.3 파인튜닝 모델 (SafeTensors) 서빙 방법

파인튜닝한 모델이 SafeTensors 형식으로 저장되어 있는 경우:

```bash
# 로컬 모델 디렉토리 구조 예시:
# /path/to/my-finetuned-model/
#   ├── config.json
#   ├── tokenizer.json
#   ├── tokenizer_config.json
#   ├── special_tokens_map.json
#   ├── model-00001-of-00002.safetensors
#   └── model-00002-of-00002.safetensors

docker run -d \
  --name vllm-finetuned \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v /path/to/my-finetuned-model:/model \
  vllm/vllm-openai:latest \
  --model /model \
  --load-format safetensors \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --dtype auto
```

**핵심 포인트**:
- `--load-format safetensors`를 명시적으로 지정하면 안전한 로딩 보장
- 모델 디렉토리에 `config.json`과 토크나이저 파일이 반드시 포함되어야 함
- HuggingFace에서 다운로드: `huggingface-cli download <model-name> --local-dir /path/to/model`

### 2.4 GGUF 모델 서빙 방법

#### 2026년 현재 vLLM GGUF 지원 현황
- vLLM은 GGUF 형식을 공식 지원하지만, **아직 완전히 안정적이지는 않다**
- 2026년 2월 GGUF 패키지 v0.18.0이 출시되어 MXFP4 등 새 양자화 타입 지원이 개선됨
- 일부 모델/양자화 조합에서 dtype 불일치 오류가 발생할 수 있음
- ROCm (AMD GPU)에서도 GGUF 지원이 진행 중

#### GGUF 서빙 명령
```bash
# GGUF 모델 서빙
docker run -d \
  --name vllm-gguf \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v /path/to/models:/models \
  vllm/vllm-openai:latest \
  --model /models/my-model-q4_k_m.gguf \
  --tokenizer <original-model-id> \
  --load-format gguf \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85
```

**주의사항**:
- GGUF 파일은 별도 `--tokenizer` 지정이 필요 (원본 모델의 HuggingFace ID)
- `--load-format gguf` 명시 필수
- 안정성 문제가 있으면 최신 vLLM 이미지 사용 권장
- 프로덕션에서는 SafeTensors + AWQ/GPTQ 양자화 조합이 더 안정적

### 2.5 LoRA 어댑터 핫로딩 방법

vLLM은 LoRA 어댑터의 동적 로딩/언로딩을 지원한다.

#### 서버 시작 시 LoRA 지정
```bash
docker run -d \
  --name vllm-lora \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v /path/to/lora-adapters:/lora \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --enable-lora \
  --lora-modules my-lora=/lora/my-adapter \
  --max-lora-rank 64
```

#### 런타임 동적 LoRA 로딩
환경 변수 설정 필요:
```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
```

API를 통한 LoRA 동적 추가:
```bash
# LoRA 어댑터 로딩
curl -X POST http://localhost:8000/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{
    "lora_name": "customer-support-lora",
    "lora_path": "/lora/customer-support"
  }'

# LoRA 어댑터 언로딩
curl -X POST http://localhost:8000/v1/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{
    "lora_name": "customer-support-lora"
  }'
```

#### Multi-LoRA 프로덕션 패턴
하나의 베이스 모델에 여러 LoRA 어댑터를 동시에 서빙할 수 있다:
```bash
--enable-lora \
--lora-modules \
  support-lora=/lora/support \
  legal-lora=/lora/legal \
  code-lora=/lora/code \
--max-loras 3
```

요청 시 `model` 필드에 LoRA 이름을 지정:
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "support-lora",
    "messages": [{"role": "user", "content": "주문 취소 방법을 알려주세요"}]
  }'
```

### 2.6 `--gpu-memory-utilization` 설정 가이드

| GPU VRAM | 모델 크기 | 권장 설정 | 비고 |
|----------|----------|----------|------|
| 4GB | 0.5B-1.5B | 0.70-0.75 | WSL2면 더 낮게 |
| 8GB | 1.5B-3B | 0.80-0.85 | `--max-model-len` 축소 필수 |
| 16GB | 7B (양자화) | 0.85-0.90 | float16 사용 |
| 24GB | 7B-8B | 0.90 | 기본값 적절 |
| 48GB | 13B-14B | 0.90-0.92 | 여유 있음 |
| 80GB (A100) | 70B (TP=4) | 0.90-0.95 | 프로덕션 기본 |

**원칙**:
- 기본값 0.9에서 시작
- OOM 발생 시 0.05씩 낮추며 테스트
- WSL2나 저사양에서는 0.75에서 시작
- `--enforce-eager` 추가 시 CUDA 그래프 메모리 절약 가능
- 다른 GPU 프로세스가 동시 실행 중이면 더 낮게 설정

### 2.7 API 엔드포인트 사용법

vLLM은 OpenAI 호환 API를 제공한다.

#### Chat Completions
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Docker란 무엇인가요?"}
    ],
    "max_tokens": 512,
    "temperature": 0.7,
    "stream": false
  }'
```

#### 스트리밍 응답
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

#### Completions (레거시)
```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "prompt": "Docker 컨테이너의 장점은",
    "max_tokens": 200,
    "temperature": 0.7
  }'
```

#### 헬스 체크
```bash
# 서버 상태 확인
curl http://localhost:8000/health

# 모델 목록 확인
curl http://localhost:8000/v1/models

# Prometheus 메트릭 확인
curl http://localhost:8000/metrics
```

---

## 3. Prometheus + Grafana 모니터링 실전

### 3.1 vLLM `/metrics` 엔드포인트

vLLM은 기본적으로 Prometheus 형식의 메트릭을 `/metrics` 엔드포인트로 노출한다. 별도 설정 불필요.

#### 주요 메트릭 목록

| 메트릭 | 타입 | 설명 |
|--------|------|------|
| `vllm:num_requests_running` | Gauge | 현재 실행 중인 요청 수 |
| `vllm:num_requests_waiting` | Gauge | 대기 중인 요청 수 |
| `vllm:num_requests_swapped` | Gauge | 스왑된 요청 수 |
| `vllm:gpu_cache_usage_perc` | Gauge | GPU KV 캐시 사용률 (%) |
| `vllm:prompt_tokens_total` | Counter | 누적 프롬프트 토큰 수 |
| `vllm:generation_tokens_total` | Counter | 누적 생성 토큰 수 |
| `vllm:time_to_first_token_seconds` | Histogram | TTFT (첫 토큰까지 시간) |
| `vllm:time_per_output_token_seconds` | Histogram | TPOT (출력 토큰당 시간) |
| `vllm:e2e_request_latency_seconds` | Histogram | 전체 요청 지연시간 |
| `vllm:request_prompt_tokens` | Histogram | 요청별 프롬프트 토큰 수 |
| `vllm:request_generation_tokens` | Histogram | 요청별 생성 토큰 수 |
| `vllm:request_success_total` | Counter | 성공한 요청 수 (finish reason별) |

확인 방법:
```bash
curl http://localhost:8000/metrics | head -50
```

### 3.2 Prometheus 설정 파일 작성

`prometheus.yml`:
```yaml
global:
  scrape_interval: 15s        # 15초마다 메트릭 수집
  evaluation_interval: 15s    # 15초마다 알림 규칙 평가

scrape_configs:
  # vLLM 서버 메트릭
  - job_name: 'vllm'
    static_configs:
      - targets: ['vllm:8000']  # Docker Compose 서비스명 사용
    metrics_path: /metrics

  # DCGM GPU 메트릭
  - job_name: 'dcgm-exporter'
    static_configs:
      - targets: ['dcgm-exporter:9400']

# 알림 규칙 파일 경로
rule_files:
  - '/etc/prometheus/alert_rules.yml'
```

### 3.3 Grafana 대시보드 구성

#### 데이터 소스 추가
1. Grafana 접속: `http://localhost:3000` (기본 로그인: admin/admin)
2. Settings > Data Sources > Add data source > Prometheus
3. URL: `http://prometheus:9090` (Docker Compose 내 서비스명)
4. "Save & Test" 클릭

#### 권장 패널 배치

**Row 1: 개요**
- 현재 실행 중 요청 수 (`vllm:num_requests_running`)
- 대기 중 요청 수 (`vllm:num_requests_waiting`)
- GPU 캐시 사용률 (`vllm:gpu_cache_usage_perc`)

**Row 2: 성능 메트릭**
- TTFT (Time to First Token) - Histogram
- TPOT (Time Per Output Token) - Histogram
- 초당 처리 토큰 수 (`rate(vllm:generation_tokens_total[5m])`)

**Row 3: GPU 메트릭 (DCGM)**
- GPU 사용률 (`DCGM_FI_DEV_GPU_UTIL`)
- GPU 온도 (`DCGM_FI_DEV_GPU_TEMP`)
- GPU 메모리 사용량 (`DCGM_FI_DEV_FB_USED`)
- GPU 전력 소비 (`DCGM_FI_DEV_POWER_USAGE`)

**Row 4: 요청 통계**
- 요청 성공/실패 비율
- 평균 요청 지연시간
- 프롬프트/생성 토큰 처리량

vLLM 프로젝트에서 제공하는 `grafana.json` 대시보드 파일을 import하면 기본 대시보드를 빠르게 구성할 수 있다.

### 3.4 DCGM Exporter로 GPU 메트릭 수집

#### Docker로 DCGM Exporter 실행
```bash
docker run -d \
  --gpus all \
  --cap-add SYS_ADMIN \
  --name dcgm-exporter \
  -p 9400:9400 \
  --restart unless-stopped \
  nvcr.io/nvidia/k8s/dcgm-exporter:3.3.5-3.4.0-ubuntu22.04
```

**플래그 설명**:
- `--gpus all`: 모든 GPU 접근 허용
- `--cap-add SYS_ADMIN`: DCGM이 GPU 메트릭을 쿼리하는 데 필요
- 포트 9400: Prometheus 형식 메트릭 노출

#### 메트릭 확인
```bash
# 10초 대기 후 확인 (초기화 시간 필요)
curl localhost:9400/metrics | head -20
```

주요 DCGM 메트릭:

| 메트릭 | 설명 |
|--------|------|
| `DCGM_FI_DEV_GPU_UTIL` | GPU 사용률 (%) |
| `DCGM_FI_DEV_GPU_TEMP` | GPU 온도 (C) |
| `DCGM_FI_DEV_SM_CLOCK` | SM 클럭 주파수 (MHz) |
| `DCGM_FI_DEV_MEM_CLOCK` | 메모리 클럭 (MHz) |
| `DCGM_FI_DEV_POWER_USAGE` | 전력 사용량 (W) |
| `DCGM_FI_DEV_FB_USED` | 사용 중 프레임버퍼 메모리 (MiB) |
| `DCGM_FI_DEV_FB_FREE` | 여유 프레임버퍼 메모리 (MiB) |
| `DCGM_FI_DEV_PCIE_TX_THROUGHPUT` | PCIe 전송 처리량 |
| `DCGM_FI_DEV_PCIE_RX_THROUGHPUT` | PCIe 수신 처리량 |

### 3.5 알림 규칙 설정

`alert_rules.yml`:
```yaml
groups:
  - name: gpu_alerts
    rules:
      # GPU 사용률 95% 초과 시 알림
      - alert: GPUHighUtilization
        expr: DCGM_FI_DEV_GPU_UTIL > 95
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "GPU 사용률 과다 ({{ $labels.gpu }})"
          description: "GPU {{ $labels.gpu }}의 사용률이 5분 이상 95%를 초과합니다. 현재: {{ $value }}%"

      # GPU 온도 85도 초과 시 알림
      - alert: GPUHighTemperature
        expr: DCGM_FI_DEV_GPU_TEMP > 85
        for: 3m
        labels:
          severity: critical
        annotations:
          summary: "GPU 온도 과열 ({{ $labels.gpu }})"
          description: "GPU {{ $labels.gpu }}의 온도가 85도를 초과합니다. 현재: {{ $value }}C"

      # vLLM 대기 요청 과다
      - alert: VLLMHighQueueDepth
        expr: vllm:num_requests_waiting > 50
        for: 2m
        labels:
          severity: warning
        annotations:
          summary: "vLLM 대기 요청 과다"
          description: "대기 중인 요청이 50개를 초과합니다. 현재: {{ $value }}"

      # GPU 캐시 사용률 95% 초과
      - alert: VLLMCacheNearFull
        expr: vllm:gpu_cache_usage_perc > 0.95
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "vLLM KV 캐시 거의 가득 참"
          description: "GPU KV 캐시 사용률이 95%를 초과합니다. 현재: {{ $value }}"

      # GPU 메모리 부족
      - alert: GPUMemoryLow
        expr: DCGM_FI_DEV_FB_FREE < 1024
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "GPU 메모리 부족 ({{ $labels.gpu }})"
          description: "GPU {{ $labels.gpu }}의 여유 메모리가 1GB 미만입니다."
```

---

## 4. Docker Compose 전체 스택 실전

### 4.1 최소 구성: vLLM + Open-WebUI

```yaml
# docker-compose.minimal.yml
services:
  vllm:
    image: vllm/vllm-openai:latest
    container_name: vllm
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ipc: host
    ports:
      - "8000:8000"
    volumes:
      - ${MODEL_DIR:-~/.cache/huggingface}:/root/.cache/huggingface
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
    command:
      - "--model"
      - "${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
      - "--host"
      - "0.0.0.0"
      - "--port"
      - "8000"
      - "--max-model-len"
      - "${MAX_MODEL_LEN:-4096}"
      - "--gpu-memory-utilization"
      - "${GPU_MEM_UTIL:-0.9}"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 120s  # 모델 로딩 시간 고려
    restart: unless-stopped

  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: open-webui
    ports:
      - "3000:8080"
    volumes:
      - open-webui-data:/app/backend/data
    environment:
      - OPENAI_API_BASE_URL=http://vllm:8000/v1
      - WEBUI_AUTH=false  # 개발 환경에서만. 프로덕션에서는 true
    depends_on:
      vllm:
        condition: service_healthy
    restart: unless-stopped

volumes:
  open-webui-data:
```

### 4.2 전체 구성: vLLM + Open-WebUI + Prometheus + Grafana + DCGM

```yaml
# docker-compose.full.yml
services:
  # ===== 추론 엔진 =====
  vllm:
    image: vllm/vllm-openai:latest
    container_name: vllm
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ipc: host
    ports:
      - "8000:8000"
    volumes:
      - ${MODEL_DIR:-~/.cache/huggingface}:/root/.cache/huggingface
      - ./logs/vllm:/logs
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
    command:
      - "--model"
      - "${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
      - "--host"
      - "0.0.0.0"
      - "--port"
      - "8000"
      - "--max-model-len"
      - "${MAX_MODEL_LEN:-4096}"
      - "--gpu-memory-utilization"
      - "${GPU_MEM_UTIL:-0.9}"
      - "--dtype"
      - "auto"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 180s
    restart: unless-stopped
    networks:
      - llm-network

  # ===== 웹 UI =====
  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: open-webui
    ports:
      - "3000:8080"
    volumes:
      - open-webui-data:/app/backend/data
    environment:
      - OPENAI_API_BASE_URL=http://vllm:8000/v1
    depends_on:
      vllm:
        condition: service_healthy
    restart: unless-stopped
    networks:
      - llm-network

  # ===== GPU 메트릭 수집 =====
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
    cap_add:
      - SYS_ADMIN
    ports:
      - "9400:9400"
    restart: unless-stopped
    networks:
      - llm-network

  # ===== 메트릭 수집/저장 =====
  prometheus:
    image: prom/prometheus:v3.4.1
    container_name: prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - ./prometheus/alert_rules.yml:/etc/prometheus/alert_rules.yml:ro
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.retention.time=30d'
      - '--web.enable-lifecycle'
    restart: unless-stopped
    networks:
      - llm-network

  # ===== 시각화 =====
  grafana:
    image: grafana/grafana:12.0.1
    container_name: grafana
    ports:
      - "3001:3000"
    volumes:
      - grafana-data:/var/lib/grafana
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_PASSWORD:-admin}
      - GF_USERS_ALLOW_SIGN_UP=false
    depends_on:
      - prometheus
    restart: unless-stopped
    networks:
      - llm-network

volumes:
  open-webui-data:
  prometheus-data:
  grafana-data:

networks:
  llm-network:
    driver: bridge
```

### 4.3 환경 변수 파일 (.env) 관리

`.env` 파일:
```bash
# === 모델 설정 ===
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
MODEL_DIR=/data/models
MAX_MODEL_LEN=4096
GPU_MEM_UTIL=0.9

# === 인증 ===
HF_TOKEN=hf_your_token_here

# === 모니터링 ===
GRAFANA_PASSWORD=your_secure_password

# === 서버 설정 ===
VLLM_PORT=8000
WEBUI_PORT=3000
```

**보안 주의**:
- `.env` 파일은 `.gitignore`에 반드시 추가
- `.env.example` 파일을 만들어 템플릿 제공
- 프로덕션에서는 Docker Secrets 또는 Vault 사용 권장

### 4.4 볼륨 마운트 전략

| 마운트 경로 | 용도 | 타입 | 비고 |
|------------|------|------|------|
| `/root/.cache/huggingface` | 모델 파일 캐시 | Bind mount | 호스트의 실제 경로 사용 |
| `/app/backend/data` | Open-WebUI 데이터 | Named volume | 채팅 기록, 설정 |
| `/prometheus` | Prometheus TSDB | Named volume | 시계열 데이터 |
| `/var/lib/grafana` | Grafana 데이터 | Named volume | 대시보드, 데이터소스 |
| `/logs` | vLLM 로그 | Bind mount | 디버깅용 |

**모델 파일 관리**:
```bash
# 모델을 미리 다운로드하여 공유 볼륨에 저장
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct \
  --local-dir /data/models/Llama-3.1-8B-Instruct
```

### 4.5 헬스체크 설정

vLLM의 모델 로딩에는 시간이 걸리므로 `start_period`를 충분히 설정해야 한다:

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 30s      # 30초마다 체크
  timeout: 10s       # 10초 내 응답 없으면 실패
  retries: 5         # 5회 연속 실패 시 unhealthy
  start_period: 180s # 시작 후 3분간은 실패 허용 (모델 로딩 시간)
```

큰 모델(70B+)은 `start_period`를 300s 이상으로 늘려야 한다.

### 4.6 실행 및 확인 절차

```bash
# 1. 디렉토리 구조 준비
mkdir -p prometheus logs/vllm

# 2. prometheus.yml 배치 (위 3.2 참고)
# 3. alert_rules.yml 배치 (위 3.5 참고)
# 4. .env 파일 생성

# 5. 스택 시작
docker compose -f docker-compose.full.yml up -d

# 6. 상태 확인
docker compose -f docker-compose.full.yml ps

# 7. vLLM 로그 확인 (모델 로딩 진행 상황)
docker logs -f vllm

# 8. 모든 서비스 정상 확인 후 테스트
curl http://localhost:8000/health             # vLLM 헬스
curl http://localhost:8000/v1/models          # 모델 목록
curl http://localhost:9400/metrics | head -5  # DCGM 메트릭
curl http://localhost:9090/-/healthy          # Prometheus
# Grafana: http://localhost:3001 (admin/admin)
# Open-WebUI: http://localhost:3000

# 9. API 테스트
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [{"role": "user", "content": "안녕하세요"}],
    "max_tokens": 100
  }'
```

---

## 5. 서빙 성능 테스트

### 5.1 핵심 성능 지표

| 지표 | 설명 | 계산 방법 |
|------|------|----------|
| **TTFT** (Time to First Token) | 첫 번째 토큰이 생성되기까지의 시간 | 요청 전송 ~ 첫 토큰 수신 |
| **TPOT** (Time Per Output Token) | 출력 토큰당 평균 생성 시간 | 생성 시간 / 총 출력 토큰 수 |
| **ITL** (Inter-Token Latency) | 토큰 간 지연시간 | 연속 토큰 수신 간격 |
| **Throughput** | 초당 생성 토큰 수 | 총 토큰 / 총 시간 (tok/s) |
| **E2E Latency** | 전체 요청 처리 시간 | TTFT + 생성 시간 |

### 5.2 vLLM 내장 벤치마크 도구

vLLM은 자체 벤치마크 스크립트를 제공한다:

```bash
# vLLM 벤치마크 도구 사용
python -m vllm.entrypoints.openai.api_server &  # 서버 시작

# 벤치마크 실행 (vLLM 저장소 클론 필요)
python benchmarks/benchmark_serving.py \
  --backend vllm \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --num-prompts 200 \
  --request-rate 10 \
  --endpoint /v1/chat/completions
```

출력 예시:
```
============ Serving Benchmark Result ============
Successful requests:                     200
Failed requests:                         0
Request throughput (req/s):              8.51
Total Token throughput (tok/s):          102.42
---------------Time to First Token----------------
Mean TTFT (ms):                          560.60
Median TTFT (ms):                        610.39
P99 TTFT (ms):                           614.28
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          46.24
Median TPOT (ms):                        45.83
P99 TPOT (ms):                           49.86
```

### 5.3 외부 벤치마크 도구

#### hey (HTTP 벤치마크)
```bash
# 설치
go install github.com/rakyll/hey@latest

# 동시 10 사용자, 총 100 요청
hey -n 100 -c 10 \
  -m POST \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"Say hello"}],"max_tokens":50}' \
  http://localhost:8000/v1/chat/completions
```

#### wrk (고성능 HTTP 벤치마크)
```bash
# Lua 스크립트 작성 (post.lua)
wrk.method = "POST"
wrk.headers["Content-Type"] = "application/json"
wrk.body = '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"Hello"}],"max_tokens":50}'

# 실행: 4 스레드, 10 동시 연결, 30초
wrk -t4 -c10 -d30s -s post.lua http://localhost:8000/v1/chat/completions
```

### 5.4 tokens/sec 측정 방법

#### 방법 1: Prometheus 메트릭 활용
```
# PromQL: 최근 5분간 초당 생성 토큰 수
rate(vllm:generation_tokens_total[5m])
```

#### 방법 2: 스트리밍 응답 직접 측정
```python
import time
import requests

start = time.time()
first_token_time = None
token_count = 0

response = requests.post(
    "http://localhost:8000/v1/chat/completions",
    json={
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "messages": [{"role": "user", "content": "Write a long essay about AI"}],
        "max_tokens": 500,
        "stream": True
    },
    stream=True
)

for line in response.iter_lines():
    if line:
        if first_token_time is None:
            first_token_time = time.time()
        token_count += 1

end = time.time()
ttft = first_token_time - start
total_time = end - start
tokens_per_sec = token_count / (end - first_token_time)

print(f"TTFT: {ttft:.3f}s")
print(f"Tokens/sec: {tokens_per_sec:.1f}")
print(f"Total tokens: {token_count}")
print(f"Total time: {total_time:.3f}s")
```

### 5.5 동시 요청 테스트

동시 사용자 수를 늘려가며 성능 변화를 관찰:

```bash
# 동시 1/5/10/20/50 사용자 순차 테스트
for c in 1 5 10 20 50; do
  echo "=== Concurrent users: $c ==="
  hey -n $((c * 10)) -c $c \
    -m POST \
    -H "Content-Type: application/json" \
    -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"Say hello"}],"max_tokens":50}' \
    http://localhost:8000/v1/chat/completions
  echo ""
done
```

관찰할 포인트:
- 동시 사용자 증가 시 TTFT 변화
- 처리량(req/s) 변화 추이
- P99 지연시간 급증 지점
- GPU 캐시 사용률과의 상관관계

---

## 6. 트러블슈팅

### 6.1 "CUDA out of memory" 서빙 시 해결법

#### 증상
```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate XX GiB
```

#### 해결 단계

**1단계: 다른 GPU 프로세스 확인**
```bash
nvidia-smi
# 다른 프로세스가 GPU 메모리를 사용 중이면 종료
kill -9 <PID>
```

**2단계: gpu-memory-utilization 낮추기**
```bash
--gpu-memory-utilization 0.80  # 기본 0.9에서 낮춤
```

**3단계: max-model-len 줄이기**
```bash
--max-model-len 2048  # 기본값(보통 32768)에서 크게 줄임
```

**4단계: enforce-eager 모드 사용**
```bash
--enforce-eager  # CUDA 그래프 비활성화로 메모리 절약
```

**5단계: 배치 크기 제한**
```bash
--max-num-seqs 1        # 동시 시퀀스 수 최소화
--max-num-batched-tokens 2048  # 배치 토큰 제한
```

**6단계: 양자화 사용**
```bash
--quantization awq      # AWQ 양자화 (모델이 AWQ 포맷인 경우)
--quantization gptq     # GPTQ 양자화
```

**7단계: 모델을 더 작은 것으로 변경**
- 7B -> 3B 모델로 축소
- 또는 양자화된 모델 사용 (Q4, Q8 등)

### 6.2 vLLM 시작 시 모델 로딩 실패

#### 오류 1: SafeTensors 키 오류
```
KeyError: 'layers.26.mlp.down_proj.weight.absmax'
```
**해결**: BitsAndBytes 양자화 모델인 경우:
```bash
--quantization bitsandbytes --load-format bitsandbytes
```

#### 오류 2: GGUF 로딩 실패
```
AttributeError: '_OpNamespace' '_C' object has no attribute 'ggml_dequantize'
```
**해결**: 최신 vLLM 이미지 사용, `--load-format gguf` 명시

#### 오류 3: 토크나이저 오류
```
Error retrieving safetensors: Repo id must be in the form 'repo_name' or 'namespace/repo_name'
```
**해결**: GGUF 파일을 직접 지정할 때는 `--tokenizer` 플래그로 원본 모델 지정

#### 오류 4: 모델을 찾을 수 없음
**해결**:
- HuggingFace 토큰이 올바르게 설정되었는지 확인
- 게이트된 모델은 HuggingFace 웹사이트에서 액세스 요청 필요
- 볼륨 마운트 경로가 정확한지 확인

### 6.3 Docker에서 GPU 인식 안 될 때

#### 증상
```
docker: Error response from daemon: could not select device driver "nvidia" with capabilities: [[gpu]]
```

#### 체크리스트
```bash
# 1. 호스트에서 GPU 확인
nvidia-smi

# 2. NVIDIA Container Toolkit 설치 확인
nvidia-ctk --version

# 3. Docker 런타임 설정 확인
cat /etc/docker/daemon.json

# 4. 설정이 없으면 재설정
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 5. Docker 데몬 재시작
sudo systemctl restart docker

# 6. 테스트
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

#### WSL2 특수 상황
- Windows 호스트의 NVIDIA 드라이버가 최신인지 확인
- WSL2 내부에 NVIDIA 드라이버를 별도로 설치하지 않았는지 확인 (설치하면 충돌)
- `wsl --update`로 WSL2 커널 업데이트
- Docker Desktop 사용 시 WSL2 백엔드 활성화 확인

### 6.4 Open-WebUI에서 모델 연결 실패

#### 증상
- Open-WebUI에서 모델 목록이 표시되지 않음
- "Failed to fetch models" 오류

#### 해결 단계

**1단계: vLLM 서버 상태 확인**
```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

**2단계: 네트워크 연결 확인**
Docker Compose 환경에서는 서비스명으로 접근해야 한다:
```yaml
# Open-WebUI 환경변수 (올바른 설정)
environment:
  - OPENAI_API_BASE_URL=http://vllm:8000/v1  # 서비스명 사용
```

**잘못된 설정 예시**:
```yaml
# 이렇게 하면 안 됨 (컨테이너 내부에서 localhost는 자기 자신)
- OPENAI_API_BASE_URL=http://localhost:8000/v1
```

**3단계: Docker 네트워크 확인**
```bash
# 같은 네트워크에 있는지 확인
docker network ls
docker network inspect <network-name>
```

**4단계: vLLM이 완전히 로딩되었는지 확인**
```bash
docker logs vllm | tail -20
# "Uvicorn running on http://0.0.0.0:8000" 메시지 확인
```

**5단계: Open-WebUI 컨테이너에서 직접 테스트**
```bash
docker exec open-webui curl http://vllm:8000/v1/models
```

**6단계: network_mode 충돌 확인**
`network_mode: host`를 사용하면 Docker DNS가 동작하지 않으므로, 같은 Docker Compose 네트워크 사용을 권장한다.

---

## 참고 자료

### 공식 문서
- NVIDIA Container Toolkit 설치 가이드: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html
- vLLM 공식 문서: https://docs.vllm.ai
- vLLM 서버 인수 목록: https://docs.vllm.ai/en/stable/cli/serve/
- vLLM LoRA 문서: https://docs.vllm.ai/en/latest/features/lora/
- vLLM Prometheus/Grafana 예제: https://docs.vllm.ai/en/v0.8.2/getting_started/examples/prometheus_grafana.html
- vLLM + Open-WebUI 연동: https://docs.vllm.ai/en/latest/deployment/frameworks/open-webui/
- DCGM Exporter: https://github.com/NVIDIA/dcgm-exporter
- Open-WebUI 공식 문서: https://docs.openwebui.com
- CUDA on WSL2: https://docs.nvidia.com/cuda/wsl-user-guide/index.html

### 커뮤니티/블로그
- vLLM 프로덕션 배포 가이드 (Introl, 2025.12): https://introl.com/blog/vllm-production-deployment-inference-serving-architecture
- vLLM Docker 배포 가이드 (inference.net, 2026): https://inference.net/content/vllm-docker-deployment
- DCGM Exporter 시각화 (DEV Community, 2025.06): https://dev.to/murajo/visualizing-gpu-metrics-with-dcgm-exporter-1268
- vLLM 성능 벤치마크 방법 (Medium, 2025.05): https://medium.com/@kimdoil1211/benchmarking-vllm-inference-performance
- vLLM + OpenWebUI Docker Compose (GitHub): https://github.com/marib00/vllm-openwebui-nginx-compose
- vLLM Production Stack Deep Dive (YouTube, 2025.03): https://www.youtube.com/watch?v=0ZVu0A4wWQg
- Multi-LoRA in Production (Medium, 2025.12): https://antonrgordon.medium.com/multi-lora-in-production-designing-for-vllm-and-eks
- WSL2에서 NVIDIA Container Toolkit 설치 (GitHub Gist): https://gist.github.com/atinfinity/f9568aa9564371f573138712070f5bad
- Docker Desktop GPU 지원: https://docs.docker.com/desktop/features/gpu/

### vLLM 프로젝트 현황 (2026년 기준)
- vLLM v0.11.0: V0 엔진 완전 제거, V1 엔진만 사용
- vLLM Q1 2026 로드맵: https://github.com/vllm-project/vllm/issues/32455
- vLLM Production Stack Q2 2025 로드맵: https://github.com/vllm-project/production-stack/issues/300
- GitHub Stars: 40,000+ (2025년 기준)
- 주요 사용 기업: Stripe, Meta, Mistral AI, Cohere, IBM
