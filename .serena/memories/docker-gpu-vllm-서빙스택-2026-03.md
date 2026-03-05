# Docker GPU + vLLM 프로덕션 서빙 스택 리서치 요약

> 검색일: 2026-03-05
> 검색 쿼리:
> 1. "NVIDIA Container Toolkit install Ubuntu Docker GPU runtime setup nvidia-smi container GPU memory limit"
> 2. "vLLM production serving setup Docker OpenAI compatible API PagedAttention quantization tensor parallelism gpu_memory_utilization"
> 3. "Docker Compose vLLM Prometheus Grafana Open-WebUI GPU monitoring stack docker-compose.yml"
> 4. "vLLM production load balancing multiple models hot swap security API key network isolation"
> 5. "vLLM metrics prometheus list TTFT TPOT throughput GPU utilization KV cache grafana dashboard"

## 핵심 요약

### 1. NVIDIA Container Toolkit
- 설치: nvidia-container-toolkit 패키지 + `nvidia-ctk runtime configure --runtime=docker`
- 지원: Ubuntu 18.04/20.04/22.04/24.04, CentOS 7/8, RHEL 8/9, Debian
- 요구사항: NVIDIA 드라이버 >= 418.81.07, Docker >= 19.03, Kepler+ GPU
- GPU 할당: `--gpus all`, `--gpus '"device=0,1"'`, UUID 지정 가능
- GPU 메모리 제한: Docker 자체는 미지원, 애플리케이션 레벨(vLLM --gpu-memory-utilization) 또는 CUDA MPS 사용
- daemon.json에 nvidia runtime 등록, default-runtime 설정 가능

### 2. vLLM 프로덕션 서빙
- 공식 Docker 이미지: vllm/vllm-openai:latest
- PagedAttention: KV 캐시를 16토큰 페이지 단위로 비연속 할당, 메모리 낭비 60-80% 감소
- 성능: 8,033 tok/s (Ollama 484 tok/s의 16.6x), 128 동시 요청 100% 성공
- OpenAI 호환 API: /v1/chat/completions, /v1/completions, /v1/models
- 양자화: AWQ(4bit, 75% VRAM 절감), GPTQ(4bit), FP8(8bit, H100 최적)
- Tensor Parallelism: --tensor-parallel-size N으로 멀티GPU 분산
- 핵심 튜닝: --gpu-memory-utilization 0.85-0.92, --max-model-len, --enable-prefix-caching, --enable-chunked-prefill
- 반드시 --ipc=host 사용 (PyTorch 공유 메모리)

### 3. Docker Compose 전체 스택
- vLLM + Open-WebUI + Prometheus + Grafana + Alertmanager
- 네트워크: bridge 네트워크에서 서비스 이름으로 통신 (vllm:8000, prometheus:9090)
- 볼륨: 모델 캐시(rw), 설정(ro), Prometheus/Grafana 데이터(named volume)
- 헬스체크: /health 엔드포인트, start_period 120-600s (모델 크기에 따라)
- 환경변수: .env 파일로 모델, API키, GPU 설정 관리

### 4. Prometheus + Grafana 모니터링
- vLLM /metrics 엔드포인트: Prometheus 형식 자동 노출 (별도 설정 불필요)
- 핵심 메트릭: vllm:e2e_request_latency_seconds, vllm:time_to_first_token_seconds, vllm:time_per_output_token_seconds, vllm:kv_cache_usage_perc, vllm:num_requests_running/waiting/swapped, vllm:request_success_total
- GPU 하드웨어 메트릭: DCGM Exporter 추가 (nvcr.io/nvidia/k8s/dcgm-exporter)
- Grafana 프로비저닝: datasources/dashboards 자동 설정
- 알림: Alertmanager + Slack 연동, 서버 다운/고레이턴시/KV캐시 높음/큐 깊음

### 5. 프로덕션 운영
- 로드밸런싱: Nginx upstream 또는 LiteLLM Proxy (LLM 전용 게이트웨이)
- 모델 핫 스왑: 블루-그린 배포 (새 인스턴스 시작 → 헬스체크 → 트래픽 전환 → 기존 종료)
- 보안: --api-key, 리버스 프록시 뒤 배치, internal: true 네트워크 격리, VLLM_HOST_IP 설정, 개발모드 비활성화
- 로그: json-file 드라이버 (max-size 100m, max-file 5), VLLM_LOGGING_LEVEL=DEBUG
- 백업: 설정(Git), Prometheus 스냅샷 API, Grafana JSON 내보내기, 볼륨 tar 백업

## 주요 출처
- https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
- https://inference.net/content/vllm-docker-deployment
- https://introl.com/blog/vllm-production-deployment-inference-serving-architecture
- https://docs.vllm.ai/en/v0.8.2/getting_started/examples/prometheus_grafana.html
- https://docs.vllm.ai/en/stable/usage/security/
- https://docs.vllm.ai/en/stable/design/metrics/
- https://last9.io/blog/prometheus-with-docker-compose/
- https://grafana.com/grafana/dashboards/24755-vllm-monitoring-v1/
