# 프로덕션 모델 서빙 & 모니터링 리서치

> 조사일: 2026-03-05

---

## 1. 로컬 모델 서빙 프레임워크 비교

### 1.1 Ollama

**개요**: llama.cpp를 기반으로 한 Go 바이너리로, Docker 스타일의 간편한 모델 관리를 제공한다. 개발/프로토타이핑 용도에 최적화되어 있다.

**설치**:
```bash
# Linux/macOS
curl -fsSL https://ollama.ai/install.sh | sh

# Docker
docker run -d --gpus all -v ollama:/root/.ollama -p 11434:11434 ollama/ollama
```

**Modelfile 작성** (파인튜닝 모델 등록):
```dockerfile
FROM ./my-finetuned-model.gguf
PARAMETER temperature 0.7
PARAMETER num_ctx 4096
SYSTEM "당신은 한국어 전문 어시스턴트입니다."
```
```bash
ollama create my-model -f Modelfile
ollama run my-model
```

**API 사용법** (OpenAI 호환):
```bash
curl http://localhost:11434/v1/chat/completions \
  -d '{"model": "my-model", "messages": [{"role": "user", "content": "안녕"}]}'
```

**특징**:
- 모델 포맷: GGUF 전용 (SafeTensors 직접 지원 안 함)
- API 호환성: OpenAI 호환 `/v1/chat/completions` 엔드포인트 제공
- GPU 메모리: 모델이 단일 GPU에 맞으면 자동 로드, 초과 시 레이어 오프로딩 (텐서 병렬 아님)
- 추론 속도: 단일 요청 시 양호하나, 동시 요청 시 성능 급락 (484 tokens/sec, vLLM 대비 1/16)
- 동시 요청: PagedAttention, continuous batching 미지원으로 고동시성에 부적합
- 적합 시나리오: 로컬 개발, 프로토타이핑, 단일 사용자 환경

---

### 1.2 llama.cpp / llama-server

**개요**: C/C++로 작성된 고성능 LLM 추론 엔진. CPU/GPU 모두 지원하며, 엣지 배포와 리소스 효율성에 최적화되어 있다.

**빌드**:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON   # NVIDIA GPU 지원
cmake --build build --config Release -j
```

**서버 실행** (OpenAI 호환 API):
```bash
./build/bin/llama-server \
  -m models/my-model.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 \          # GPU 레이어 수
  -c 4096 \          # 컨텍스트 크기
  --parallel 4       # 동시 슬롯 수
```

**특징**:
- 모델 포맷: GGUF 전용 (양자화 모델에 특화)
- API 호환성: OpenAI 호환 `/v1/chat/completions` 엔드포인트
- GPU 메모리: `-ngl` 옵션으로 GPU 오프로딩 레이어 수 제어
- 추론 속도 (CPU, 13B 4-bit): ~8-15 tokens/sec (단일 요청)
- 추론 속도 (GPU): 단일 요청 latency는 우수하나, 동시 처리 throughput은 vLLM/TGI에 뒤처짐
- 동시 요청: `--parallel` 옵션으로 제한적 동시 처리, 고동시성에는 부족
- 적합 시나리오: CPU 환경, 엣지 디바이스, 리소스 제한 환경, Apple Silicon (Metal 지원)

---

### 1.3 vLLM

**개요**: UC Berkeley에서 개발한 고성능 LLM 서빙 엔진. PagedAttention과 continuous batching으로 동시 요청 처리에 최적화되어 있다. 2026년 현재 프로덕션 서빙의 사실상 표준.

**설치 및 실행**:
```bash
pip install vllm

# 서버 시작
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 2 \    # 멀티 GPU 텐서 병렬
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9
```

**Docker 배포**:
```bash
docker run --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3.1-8B-Instruct
```

**특징**:
- 모델 포맷: SafeTensors (HuggingFace 네이티브), GGUF 지원 추가됨
- API 호환성: OpenAI 호환 API 완벽 지원
- 핵심 기술:
  - **PagedAttention**: KV 캐시를 고정 크기 블록으로 분할하여 메모리 단편화 제거
  - **Continuous Batching**: 매 생성 스텝마다 새 요청을 배치에 삽입
  - **Tensor Parallelism**: 멀티 GPU 분산 처리
- GPU 메모리: `--gpu-memory-utilization`으로 사용률 제어 (기본 0.9)
- 추론 속도: 8,033 tokens/sec (Ollama 대비 16.6배)
- TTFT: 10.7ms (Ollama 65.0ms 대비 6.1배 빠름)
- 동시 요청: 128 동시 요청에서도 100% 성공률
- Prometheus 메트릭 내장: `/metrics` 엔드포인트 제공
- 적합 시나리오: 프로덕션 SaaS, 고동시성 서비스, 멀티 GPU 클러스터

---

### 1.4 TGI (Text Generation Inference)

**개요**: HuggingFace 공식 추론 서버. Rust + Python 기반으로 엔터프라이즈 기능(모니터링, 감사 추적)이 강점.

**Docker 배포**:
```bash
docker run --gpus all --shm-size 1g \
  -p 8080:80 \
  -v $PWD/data:/data \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --quantize bitsandbytes-nf4 \
  --max-concurrent-requests 128
```

**특징**:
- 모델 포맷: SafeTensors (HuggingFace 네이티브), GPTQ/AWQ/bitsandbytes 양자화 지원
- API 호환성: OpenAI 호환 API + HuggingFace 전용 API
- 핵심 기능: Flash Attention, continuous batching, tensor parallelism
- 모니터링: Prometheus 메트릭 내장, 구조화된 로깅
- 엔터프라이즈: 감사 추적, 거버넌스 기능
- 적합 시나리오: HuggingFace 에코시스템 사용 조직, 엔터프라이즈 환경, 규정 준수 필요 시
- 참고: 2025년 이후 SGLang이 TGI의 대안으로 부상 중

---

### 1.5 LocalAI

**개요**: OpenAI API의 드롭인 대체제. 다양한 모델 아키텍처를 지원하며, LLM 외에 이미지/오디오 생성도 가능.

**설치**:
```bash
# GPU 지원 Docker
docker run -ti --name local-ai -p 8080:8080 \
  --gpus all localai/localai:latest-gpu-nvidia-cuda-12

# 또는 Docker Compose
docker compose up -d
```

**특징**:
- 모델 포맷: GGUF, ONNX, PyTorch, SafeTensors 모두 지원
- API 호환성: OpenAI API 완벽 호환 + Anthropic API 지원 (v3.10+)
- 멀티모달: LLM, 이미지 생성, 오디오(TTS/STT), 비디오 생성 통합
- MCP (Model Context Protocol) 지원으로 에이전틱 워크플로 가능
- 백엔드 자동 관리: 모델에 따라 필요한 백엔드 자동 다운로드
- LocalAGI: 셀프호스팅 AI 에이전트 플랫폼 통합
- 적합 시나리오: OpenAI API 마이그레이션, 멀티모달 로컬 서빙, 에이전틱 워크플로

---

### 1.6 프레임워크 비교 요약표

| 항목 | Ollama | llama.cpp | vLLM | TGI | LocalAI |
|------|--------|-----------|------|-----|---------|
| **설치 난이도** | 매우 쉬움 | 중간 (빌드 필요) | 쉬움 (pip) | 쉬움 (Docker) | 쉬움 (Docker) |
| **GGUF 지원** | O | O | O (추가됨) | X | O |
| **SafeTensors** | X | X | O (네이티브) | O (네이티브) | O |
| **OpenAI API** | O | O | O | O | O |
| **Throughput** | 낮음 | 중간 | 매우 높음 | 높음 | 중간 |
| **동시 처리** | 약함 | 제한적 | 매우 강함 | 강함 | 중간 |
| **멀티 GPU** | 레이어 오프로딩 | 레이어 오프로딩 | 텐서 병렬 | 텐서 병렬 | 자동 분배 |
| **Prometheus** | X | X | O (내장) | O (내장) | X |
| **적합 용도** | 개발/테스트 | 엣지/CPU | 프로덕션 | 엔터프라이즈 | API 대체 |

### 1.7 추천 하이브리드 전략 (2026 베스트 프랙티스)

1. **프로토타이핑**: Ollama로 빠른 테스트 및 프롬프트 엔지니어링
2. **프로덕션 스케일링**: vLLM 클러스터로 GPU 효율 극대화 + 멀티유저 동시 처리
3. **엣지 임베딩**: llama.cpp로 오프라인/엣지 디바이스 배포

---

## 2. 프로덕션 모니터링

### 2.1 응답 품질 모니터링

**할루시네이션 감지**:
- LLM-as-Judge: 별도 LLM으로 응답의 사실 정확성 평가
- RAG 기반 검증: 응답이 검색된 문서와 일치하는지 확인
- 자동화 메트릭: BLEU, ROUGE, METEOR, F1 스코어로 품질 기준선 설정
- 사용자 피드백 루프: 좋아요/싫어요, 신고 기능으로 실시간 품질 추적

**응답 길이 추적**:
- 토큰 수 히스토그램으로 비정상적 응답 감지
- 입력 대비 출력 토큰 비율 모니터링
- 빈 응답 또는 과도하게 긴 응답 알림 설정

### 2.2 성능 모니터링 핵심 메트릭

| 메트릭 | 설명 | 권장 임계값 |
|--------|------|------------|
| **TTFT** (Time to First Token) | 첫 토큰 생성까지 시간 | < 500ms |
| **TPOT** (Time per Output Token) | 토큰당 생성 시간 | < 50ms |
| **Throughput** | 초당 생성 토큰 수 | 워크로드 의존 |
| **Request Latency** (P50/P95/P99) | 요청 전체 응답 시간 | P99 < 10s |
| **GPU Utilization** | GPU 연산 사용률 | 70-90% |
| **GPU Memory** | VRAM 사용량 | < 95% |
| **KV Cache Utilization** | KV 캐시 메모리 사용률 | < 90% |
| **Queue Depth** | 대기 중인 요청 수 | 모니터링 |
| **Error Rate** | 실패 요청 비율 | < 1% |

### 2.3 Prometheus + Grafana 설정

**vLLM Prometheus 메트릭 수집**:
vLLM은 `/metrics` 엔드포인트에서 자동으로 Prometheus 메트릭을 노출한다.

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'vllm'
    scrape_interval: 15s
    static_configs:
      - targets: ['vllm-server:8000']

  - job_name: 'nvidia-gpu'
    scrape_interval: 15s
    static_configs:
      - targets: ['dcgm-exporter:9400']
```

**주요 vLLM 메트릭**:
- `vllm:num_requests_running` - 실행 중인 요청 수
- `vllm:num_requests_waiting` - 대기 중인 요청 수
- `vllm:gpu_cache_usage_perc` - GPU KV 캐시 사용률
- `vllm:avg_generation_throughput_toks_per_s` - 평균 생성 처리량
- `vllm:request_latency_seconds` - 요청 지연 시간

**Grafana 대시보드 구성**:
- Ray Serve LLM 전용 대시보드 (사전 구축됨)
- 패널 구성: 요청 처리량, 토큰 메트릭, TTFT/TPOT, GPU 캐시 사용률
- 알림 규칙: GPU 사용률 > 95%, 에러율 > 5%, TTFT > 2초 시 알림

**GPU 모니터링 (DCGM Exporter)**:
```bash
docker run -d --gpus all --rm \
  -p 9400:9400 \
  nvcr.io/nvidia/k8s/dcgm-exporter:latest
```

### 2.4 로그 관리

**구조화된 로깅 전략**:
```python
# 요청/응답 로깅 예시
import logging
import json
from datetime import datetime

logger = logging.getLogger("llm_audit")

def log_request(request_id, model, prompt, response, latency_ms, tokens_in, tokens_out):
    logger.info(json.dumps({
        "timestamp": datetime.utcnow().isoformat(),
        "request_id": request_id,
        "model": model,
        "prompt_length": len(prompt),
        "response_length": len(response),
        "latency_ms": latency_ms,
        "tokens_input": tokens_in,
        "tokens_output": tokens_out,
        "status": "success"
    }))
```

**로그 수집 스택**:
- **Loki + Grafana**: 경량 로그 수집 및 시각화
- **ELK Stack**: Elasticsearch + Logstash + Kibana (대규모 환경)
- 민감 데이터 마스킹 필수 (PII 감지 및 삭제)

---

## 3. 모델 드리프트 & 품질 관리

### 3.1 입력 데이터 분포 변화 감지

**모니터링 방법**:
- 입력 프롬프트의 토큰 분포 변화 추적
- 임베딩 공간에서 입력 벡터의 통계적 변화 감지 (코사인 유사도 추적)
- 새로운 용어/패턴 등장 빈도 모니터링
- 입력 길이 분포 변화 알림

**도구**:
- Evidently AI: 데이터 드리프트 대시보드
- WhyLabs: 실시간 데이터 프로파일링
- 커스텀 Prometheus 메트릭으로 분포 추적

### 3.2 응답 품질 저하 자동 감지

**감지 방법**:
1. **골든 데이터셋 정기 평가**: 미리 준비한 질문-정답 쌍으로 주기적 테스트
2. **자동 품질 스코어링**: LLM-as-Judge로 응답 품질 자동 평가 (관련성, 정확성, 완전성)
3. **사용자 피드백 트렌드**: 부정 피드백 비율의 이동 평균 추적
4. **통계적 이상 탐지**: 응답 길이, 응답 시간, 토큰 분포의 급격한 변화 감지
5. **시맨틱 드리프트**: 동일 프롬프트에 대한 응답의 임베딩 변화 추적

**알림 기준**:
- 골든 데이터셋 정확도 5% 이상 하락
- 부정 피드백 비율 2배 이상 증가
- 평균 응답 길이 30% 이상 변화

### 3.3 모델 롤백 전략

**버전 관리**:
```
models/
├── v1.0/  ← 현재 프로덕션
├── v1.1/  ← 스테이징 (검증 중)
└── v0.9/  ← 이전 버전 (롤백 대기)
```

**롤백 프로세스**:
1. 모델 아티팩트를 버전별로 저장 (HuggingFace Hub, S3, 로컬)
2. 블루-그린 배포: 새 모델을 별도 인스턴스에 배포 후 트래픽 전환
3. 카나리 배포: 트래픽의 5-10%만 새 모델로 라우팅, 품질 확인 후 전체 전환
4. 자동 롤백 트리거: 에러율 > 5% 또는 품질 스코어 임계값 이하 시

**Docker 기반 롤백**:
```bash
# 현재 버전 태그
docker tag my-model:latest my-model:v1.0-stable

# 문제 발생 시 롤백
docker stop model-server
docker run -d --name model-server my-model:v1.0-stable
```

### 3.4 주기적 재평가 파이프라인

```
[주간 평가] → [골든 데이터셋 테스트] → [품질 리포트 생성]
                                          ↓
                                    [임계값 이하?]
                                     ↓ Yes    ↓ No
                              [알림 + 조사]  [정상 유지]
                                     ↓
                              [재학습 또는 롤백]
```

**자동화 예시** (cron + Python):
```python
# 주간 평가 스크립트
def weekly_evaluation():
    results = evaluate_golden_dataset(model, golden_set)
    metrics = {
        "accuracy": results.accuracy,
        "hallucination_rate": results.hallucination_rate,
        "avg_latency": results.avg_latency
    }

    if metrics["accuracy"] < THRESHOLD:
        send_alert("Model quality degraded", metrics)
        trigger_retraining_pipeline()

    save_report(metrics)
```

---

## 4. 웹 인터페이스 & 통합

### 4.1 Open-WebUI

**개요**: Ollama 및 OpenAI 호환 API와 연동되는 셀프호스팅 웹 채팅 UI.

**Docker Compose 설정**:
```yaml
services:
  ollama:
    image: ollama/ollama:latest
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
    restart: always

  open-webui:
    image: ghcr.io/open-webui/open-webui:latest
    ports:
      - "3000:8080"
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434
      - WEBUI_SECRET_KEY=your-secret-key
    volumes:
      - webui_data:/app/backend/data
    depends_on:
      - ollama
    restart: always

volumes:
  ollama_data:
  webui_data:
```

**주요 기능**: 다중 모델 관리, 대화 기록, 사용자 인증, RAG 파이프라인 내장, 플러그인 시스템

### 4.2 Chatbot UI 대안

| 프로젝트 | 특징 | 적합 사례 |
|----------|------|----------|
| **Open-WebUI** | 가장 완성도 높은 UI, Ollama 네이티브 | 범용 |
| **Lobe Chat** | 모던 UI, 플러그인 생태계 | 개인/팀 사용 |
| **Jan** | 완전 오프라인, Cortex 엔진 | 프라이버시 중시 |
| **text-generation-webui** | 다양한 백엔드 지원, 파라미터 제어 | 연구/실험 |

### 4.3 LangChain / LlamaIndex RAG 통합

**LangChain**: 복잡한 LLM 워크플로 오케스트레이션에 최적화
- 체인/에이전트로 다단계 작업 자동화
- 도구 통합, 메모리 관리, 외부 API 연동
- LangGraph로 상태 기반 에이전트 워크플로

**LlamaIndex**: 데이터 검색 및 RAG에 특화
- 문서 인덱싱, 노드/인덱스 추상화
- 쿼리 엔진, 라우터, 퓨저 등 RAG 전용 도구
- 다양한 데이터 소스 커넥터

**2026 베스트 프랙티스**: LlamaIndex로 검색 + LangChain으로 오케스트레이션 조합

**vLLM과 LangChain 연동 예시**:
```python
from langchain_openai import ChatOpenAI

# vLLM 서버를 OpenAI 호환 API로 연결
llm = ChatOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",
    model="meta-llama/Llama-3.1-8B-Instruct"
)
```

### 4.4 API Gateway

**필수 기능**:
- **인증**: API 키, JWT, OAuth 2.0
- **속도 제한**: 사용자/티어별 RPM/TPM 제한
- **로드 밸런싱**: 라운드 로빈, 가중치 기반, 최소 연결
- **요청 라우팅**: 모델별, 사용자별 라우팅

**추천 솔루션**:
| 솔루션 | 특징 |
|--------|------|
| **Kong** | 플러그인 기반, LLM 전용 플러그인 존재 |
| **Nginx + Lua** | 경량, 커스텀 가능 |
| **LiteLLM Proxy** | LLM 전용, 다중 모델 라우팅, 비용 추적 |
| **Traefik** | Docker 네이티브, 자동 서비스 발견 |

**LiteLLM Proxy 예시**:
```yaml
# litellm_config.yaml
model_list:
  - model_name: "gpt-4-local"
    litellm_params:
      model: "openai/meta-llama/Llama-3.1-8B-Instruct"
      api_base: "http://vllm-server:8000/v1"
      api_key: "not-needed"
      rpm: 100  # 분당 요청 제한
```

---

## 5. Docker 기반 배포

### 5.1 전체 서빙 스택 Docker Compose

```yaml
version: "3.8"

services:
  # ============ 모델 서버 ============
  vllm:
    image: vllm/vllm-openai:latest
    command: >
      --model /models/my-finetuned-model
      --max-model-len 8192
      --gpu-memory-utilization 0.9
    ports:
      - "8000:8000"
    volumes:
      - ./models:/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  # ============ 웹 UI ============
  open-webui:
    image: ghcr.io/open-webui/open-webui:latest
    ports:
      - "3000:8080"
    environment:
      - OPENAI_API_BASE_URL=http://vllm:8000/v1
      - OPENAI_API_KEY=not-needed
      - WEBUI_SECRET_KEY=${WEBUI_SECRET_KEY}
    volumes:
      - webui_data:/app/backend/data
    depends_on:
      vllm:
        condition: service_healthy
    restart: unless-stopped

  # ============ 모니터링 ============
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus/prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.retention.time=30d'
    restart: unless-stopped

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3001:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_PASSWORD}
    volumes:
      - grafana_data:/var/lib/grafana
      - ./grafana/dashboards:/etc/grafana/provisioning/dashboards
    depends_on:
      - prometheus
    restart: unless-stopped

  dcgm-exporter:
    image: nvcr.io/nvidia/k8s/dcgm-exporter:latest
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ports:
      - "9400:9400"
    restart: unless-stopped

volumes:
  webui_data:
  prometheus_data:
  grafana_data:
```

### 5.2 GPU 컨테이너 설정 (NVIDIA Container Toolkit)

**설치 (Ubuntu)**:
```bash
# 1. NVIDIA 드라이버 설치 (아직 설치 안 된 경우)
sudo apt install nvidia-driver-560

# 2. NVIDIA Container Toolkit 설치
sudo wget -qO /etc/apt/keyrings/nvidia-container-toolkit.asc \
  https://nvidia.github.io/libnvidia-container/gpgkey

echo "deb [signed-by=/etc/apt/keyrings/nvidia-container-toolkit.asc] \
  https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /" \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 3. Docker 런타임 구성
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 4. 검증
docker run --rm --gpus all nvidia/cuda:12.0-base-ubuntu22.04 nvidia-smi
```

**Docker Compose GPU 설정**:
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1          # GPU 수 (또는 "all")
          capabilities: [gpu]
```

### 5.3 볼륨 마운트 모델 관리

```yaml
volumes:
  # 모델 파일 (호스트에서 관리)
  - /data/models:/models:ro          # 읽기 전용 마운트

  # HuggingFace 캐시 (다운로드 모델 공유)
  - /data/hf-cache:/root/.cache/huggingface

  # Ollama 모델 저장소
  - /data/ollama:/root/.ollama
```

**모델 파일 구조 권장**:
```
/data/models/
├── llama-3.1-8b-instruct/       # SafeTensors 포맷
│   ├── config.json
│   ├── tokenizer.json
│   └── model-00001-of-00002.safetensors
├── my-finetuned-model/          # 파인튜닝 모델
│   ├── config.json
│   ├── adapter_config.json      # LoRA 어댑터
│   └── adapter_model.safetensors
└── gguf/                        # GGUF 포맷
    ├── llama-3.1-8b-q4_k_m.gguf
    └── my-model-q8_0.gguf
```

---

## 참고 출처

- vLLM vs Ollama vs llama.cpp vs TGI 2025 비교: https://itecsonline.com/post/vllm-vs-ollama-vs-llama.cpp-vs-tgi-vs-tensort
- Ollama vs vLLM 실측 비교 (2026): https://particula.tech/blog/ollama-vs-vllm-comparison
- Ollama vs llama.cpp vs vLLM 벤치마크 (2026): https://www.decodesfuture.com/articles/llama-cpp-vs-ollama-vs-vllm-local-llm-stack-guide
- LLM Observability Tools 2025: https://www.iguazio.com/blog/llm-observability-tools-in-2025/
- Ray Serve LLM 모니터링: https://docs.ray.io/en/latest/serve/llm/user-guides/observability.html
- LLM Drift Detection: https://insightfinder.com/blog/hidden-cost-llm-drift-detection/
- Model/Data Drift in LLMs: https://orq.ai/blog/model-vs-data-drift
- LocalAI GitHub: https://github.com/mudler/LocalAI
- Open-WebUI 공식 문서: https://docs.openwebui.com/getting-started/quick-start/
- LangChain vs LlamaIndex 2025: https://www.databasemart.com/blog/langchain-vs-llamaindex
- LLM Inference Battle (vLLM vs Ollama): https://blog.worldline.tech/2026/01/29/llm-inference-battle.html
- Ollama + Open-WebUI Docker Compose: https://gist.github.com/usrbinkat/de44facc683f954bf0cca6c87e2f9f88
