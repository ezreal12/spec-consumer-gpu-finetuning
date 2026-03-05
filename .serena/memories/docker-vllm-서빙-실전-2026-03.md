# Docker GPU 환경 + vLLM 프로덕션 서빙 스택 리서치 결과

> 검색일: 2026-03-05
> 검색 도구: tavily MCP
> 주제: NVIDIA Container Toolkit, vLLM 서빙, Prometheus/Grafana 모니터링, Docker Compose 스택, 성능 테스트, 트러블슈팅

---

## 핵심 요약

### 1. NVIDIA Container Toolkit 설치
- Ubuntu 22.04에서 GPG 키 등록 -> 저장소 추가 -> `nvidia-container-toolkit` 패키지 설치 -> `nvidia-ctk runtime configure --runtime=docker` -> Docker 재시작
- 특정 버전 고정 설치 권장 (1.17.8-1 등)
- 검증: `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`
- WSL2: Windows 드라이버가 자동 전달됨, WSL2 내부에 별도 드라이버 설치 금지
- 출처: https://sleeplessbeastie.eu/2025/11/27/how-to-use-nvidia-container-toolkit-with-docker/, https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html

### 2. vLLM 서빙
- Docker 이미지: `vllm/vllm-openai:latest` (프로덕션 권장)
- 주요 플래그: --model, --max-model-len, --gpu-memory-utilization(기본0.9), --dtype, --tensor-parallel-size, --enforce-eager
- load-format 옵션: auto/pt/safetensors/gguf/bitsandbytes 등
- SafeTensors 파인튜닝 모델: `-v /path/to/model:/model --model /model --load-format safetensors`
- GGUF: 지원하지만 불안정할 수 있음. 2026.02 GGUF 패키지 v0.18.0 출시. `--tokenizer` 별도 지정 필요
- LoRA 핫로딩: `--enable-lora`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` 환경변수로 런타임 동적 로딩
- Multi-LoRA: 하나의 베이스 모델에 여러 어댑터 동시 서빙 가능
- vLLM v0.11.0에서 V0 엔진 완전 제거
- 출처: https://docs.vllm.ai/en/stable/cli/serve/, https://docs.vllm.ai/en/latest/features/lora/, https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.0/html-single/vllm_server_arguments/index

### 3. Prometheus + Grafana 모니터링
- vLLM은 `/metrics` 엔드포인트로 Prometheus 메트릭 자동 노출 (별도 설정 불필요)
- 주요 메트릭: vllm:num_requests_running, vllm:gpu_cache_usage_perc, vllm:time_to_first_token_seconds, vllm:time_per_output_token_seconds, vllm:generation_tokens_total
- DCGM Exporter: `nvcr.io/nvidia/k8s/dcgm-exporter:3.3.5-3.4.0-ubuntu22.04`, 포트 9400, --cap-add SYS_ADMIN 필요
- DCGM 메트릭: DCGM_FI_DEV_GPU_UTIL, DCGM_FI_DEV_GPU_TEMP, DCGM_FI_DEV_FB_USED 등
- Prometheus scrape_config에 vllm:8000과 dcgm-exporter:9400 타겟 설정
- Grafana에서 vLLM 공식 grafana.json 대시보드 import 가능
- 출처: https://docs.vllm.ai/en/v0.8.2/getting_started/examples/prometheus_grafana.html, https://dev.to/murajo/visualizing-gpu-metrics-with-dcgm-exporter-1268

### 4. Docker Compose 스택
- 최소 구성: vLLM + Open-WebUI (OPENAI_API_BASE_URL=http://vllm:8000/v1)
- 전체 구성: vLLM + Open-WebUI + DCGM Exporter + Prometheus + Grafana
- 헬스체크: start_period 120-180초 (모델 로딩 시간 고려), curl -f http://localhost:8000/health
- Open-WebUI 연동 시 환경변수: OPENAI_API_BASE_URL (localhost가 아닌 서비스명 사용)
- 출처: https://github.com/marib00/vllm-openwebui-nginx-compose, https://docs.openwebui.com, https://docs.vllm.ai/en/latest/deployment/frameworks/open-webui/

### 5. 성능 테스트
- 핵심 지표: TTFT, TPOT, ITL, Throughput (tok/s)
- vLLM 내장 벤치마크: python benchmarks/benchmark_serving.py
- 외부 도구: hey, wrk
- Prometheus PromQL로 실시간 측정: rate(vllm:generation_tokens_total[5m])
- 출처: https://medium.com/@kimdoil1211/benchmarking-vllm-inference-performance, https://blog.vllm.ai/2024/09/05/perf-update.html

### 6. 트러블슈팅
- CUDA OOM: gpu-memory-utilization 낮추기, max-model-len 줄이기, enforce-eager, 양자화
- GPU 미인식: nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
- Open-WebUI 연결 실패: Docker 네트워크 서비스명 사용, localhost 대신 vllm 사용
- 출처: https://discuss.vllm.ai/t/torch-outofmemoryerror-cuda-out-of-memory/2420, https://discuss.vllm.ai/t/cuda-failure-out-of-memory/524

### vLLM 프로젝트 현황 (2026년)
- Stars: 40,000+
- v0.11.0: V0 엔진 제거
- Q1 2026 로드맵: 모델 지원 자동화, Multi-Modality, Wide EP 최적화
- 주요 사용: Stripe(73% 추론 비용 절감), Meta, Mistral AI, Cohere, IBM
- Production Stack: Kubernetes 네이티브, LoRA CRD, prefix-aware routing
