# GGUF 양자화 + Ollama/Open-WebUI 배포 리서치 요약
> 검색일: 2026-03-05
> 검색 도구: tavily MCP
> 전체 리서치 파일: /workspace/spec-consumer-gpu-finetuning/research/12-gguf-ollama-deployment.md

## 검색 쿼리 목록
1. "GGUF format quantization types Q4_K_M Q5_K_M Q8_0 comparison size speed quality 2025 2026"
2. "llama.cpp convert_hf_to_gguf.py usage guide quantization parameters 2025"
3. "Ollama Modelfile FROM PARAMETER SYSTEM TEMPLATE custom model create guide 2025"
4. "Open-WebUI Docker setup Ollama connection RAG features model comparison 2025 2026"
5. "GGUF quantization VRAM requirements GPU memory guide Q4 Q5 Q8 FP16 model size"
6. "Ollama API endpoints generate chat embeddings GPU configuration environment variables 2025"
7. "Docker Compose Ollama Open-WebUI full stack deployment GPU docker-compose.yml example 2025"
8. "Unsloth save_pretrained_gguf GGUF conversion methods quantization_method example 2025"
9. "GGUF format history GGML evolution llama.cpp metadata advantages over GGML 2025"

## 핵심 요약

### GGUF 포맷
- GGML 후속 포맷 (2023-08-21 도입), llama.cpp 팀 개발
- 단일 파일에 가중치+토크나이저+설정+메타데이터 포함
- 하위 호환성 유지, 다양한 아키텍처 지원
- CPU/GPU/Apple Metal/Vulkan 동작

### 양자화 비교 (7B 기준)
- FP16: 13GB, PPL 기준
- Q8_0: 6.7GB, PPL +0.0004 (거의 무손실)
- Q6_K: 5.15GB, PPL +0.0044
- Q5_K_M: 4.45GB, PPL +0.0142 (추천)
- Q4_K_M: 3.80GB, PPL +0.0535 (가장 많이 추천, 균형)
- Q4_0: 3.35GB, PPL +0.1803 (구방식, 품질 저하)
- K-Quant: 이상치 처리 개선, 혼합 정밀도 (attention.wv/ff.w2에 Q6_K)

### VRAM 가이드
- 8GB GPU: Q4_K_M, 7-8B 모델
- 12GB: Q5_K_M~Q6_K, 7-8B
- 16GB: Q6_K~Q8_0, 7-8B / Q5_K_M 12-14B
- 24GB: Q8_0 7-8B / Q6_K 12-14B

### GGUF 변환 방법
1. llama.cpp: convert_hf_to_gguf.py (HF->FP16) + llama-quantize (FP16->양자화)
2. Unsloth: model.save_pretrained_gguf("dir", tokenizer, quantization_method="q4_k_m")
   - 내부적으로 llama.cpp 자동 다운로드, 총 ~16분 소요
   - Dynamic 2.0: 1.5M+ 토큰 캘리브레이션, 모델별 맞춤 양자화

### Ollama
- 설치: `curl -fsSL https://ollama.com/install.sh | sh`
- Docker: `docker run -d --gpus all -p 11434:11434 ollama/ollama`
- Modelfile: FROM(필수), PARAMETER, SYSTEM, TEMPLATE, ADAPTER, MESSAGE
- 주요 파라미터: temperature, num_ctx, top_k, top_p, repeat_penalty, seed, stop
- API: /api/generate, /api/chat, /api/embed, /api/tags, /api/ps
- OpenAI 호환: /v1/chat/completions
- GPU 환경변수: OLLAMA_NUM_GPU, OLLAMA_FLASH_ATTENTION, OLLAMA_KEEP_ALIVE
- 지원: NVIDIA CC 6.1+, AMD ROCm, Apple Metal, Vulkan

### Open-WebUI
- Docker: `ghcr.io/open-webui/open-webui:main` (포트 3000:8080)
- CUDA: `ghcr.io/open-webui/open-webui:cuda`
- 연결: OLLAMA_BASE_URL=http://ollama:11434
- RAG: 하이브리드 검색(BM25+벡터), CrossEncoder 재랭킹, 인용 표시
- 벡터DB: ChromaDB(기본), PGVector, Qdrant, Milvus 등 9종
- Arena: 모델 A/B 비교, ELO 레이팅
- MCP 지원, 도구/함수/파이프라인 확장

### Docker Compose 스택
- Ollama (GPU) + Open-WebUI + ChromaDB(RAG)
- NVIDIA Container Toolkit 필수: nvidia-ctk runtime configure --runtime=docker
- 모델 볼륨 마운트: ./models:/models

### 성능 참고
- Ollama: ~484 tok/s (개발/소규모)
- vLLM: ~8,033 tok/s (프로덕션 16.6x 빠름)
- llama.cpp CPU: ~8-15 tok/s

## 주요 출처
- https://docs.ollama.com/modelfile
- https://docs.ollama.com/api/introduction
- https://docs.ollama.com/gpu
- https://docs.openwebui.com/getting-started/quick-start/
- https://docs.openwebui.com/features/
- https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf
- https://github.com/ggml-org/llama.cpp/discussions/2094
- https://siquick.com/blog/model-quantization-fine-tuning-pick-right-gguf
- https://localllm.in/blog/ollama-vram-requirements-for-local-llms
- https://iotbyhvm.ooo/gguf-quantization-explained-what-q4_k_m-q5_k_s-and-q8_0-really-mean/
