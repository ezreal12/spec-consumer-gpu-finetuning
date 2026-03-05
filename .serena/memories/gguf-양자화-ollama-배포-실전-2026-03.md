# GGUF 양자화 + Ollama/Open-WebUI 배포 리서치 요약

> 검색일: 2026-03-05
> 검색 도구: tavily MCP
> 검색 쿼리:
> 1. "GGUF format explained GGML Unified Format vs SafeTensors structure metadata llama.cpp 2025"
> 2. "K-Quant quantization Q4_K_M Q5_K_M explained K-means clustering llama.cpp quantization levels comparison perplexity 2025"
> 3. "Unsloth save_pretrained_gguf code example multiple quantization formats GGUF conversion troubleshooting 2025"
> 4. "Ollama Modelfile parameters explained custom model registration finetuned GGUF step by step 2025"
> 5. "Ollama API usage curl Python openai compatible GPU memory management multiple models 2025"
> 6. "Open-WebUI Docker Compose Ollama vLLM backend RAG setup authentication configuration 2025"
> 7. "Unsloth Dynamic 2.0 GGUF quantization explained calibration dataset custom quantization per layer 2025"
> 8. "Ollama tokens per second measurement benchmark Python OpenAI API response speed test 2025"

## 핵심 요약

### GGUF 포맷
- GPT-Generated Unified Format, 2023년 8월 llama.cpp에서 GGML 후속으로 도입
- 단일 파일에 가중치+메타데이터+토크나이저 통합, mmap() 호환 빠른 로딩
- SafeTensors는 학습/공유용, GGUF는 추론/배포용 (서로 보완 관계)
- Header + Metadata KV Store + Tensor Info + Tensor Data 구조

### K-Quant 양자화
- K = K-means 클러스터링 기반 최적화, 비선형 매핑으로 동일 비트에서 더 낮은 오류
- S/M/L 접미사: 민감한 레이어에 더 높은 정밀도 할당 정도
- 7B 모델 기준 권장: Q4_K_M (3.80GB, +0.0535 ppl), Q5_K_M (4.45GB, +0.0142 ppl)
- Q8_0: +0.0004 ppl (거의 무손실), Q2_K: +0.8698 ppl (극심한 손실)

### Unsloth Dynamic 2.0 GGUF
- 레이어별 동적 양자화: 각 레이어 민감도 분석 후 다른 비트 할당
- 모델별 맞춤 양자화 스킴, 300K~1.5M 토큰 캘리브레이션 데이터셋
- 5-shot MMLU/KL Divergence 업계 최고 벤치마크
- 모든 아키텍처 지원 (MoE + non-MoE)

### Unsloth GGUF 변환
- model.save_pretrained_gguf("dir", tokenizer=tokenizer, quantization_method="q4_k_m")
- 지원 형식: f16, bf16, q8_0, q4_k_m, q4_k_s, q5_k_m, q5_k_s, q4_0, q4_1, q5_0, q5_1, q4_nl, q6_k
- 시간: llama.cpp 설치 3분 + FP16 변환 3분 + 양자화 10분/형식
- 트러블슈팅: llama.cpp 수동 빌드, Unsloth 최신 버전, quantization_method(type 아님) 파라미터

### Ollama 배포
- 설치: curl -fsSL https://ollama.com/install.sh | sh (Linux), Docker GPU 지원
- Modelfile: FROM ./model.gguf + SYSTEM + PARAMETER(temperature, num_ctx, top_p 등) + TEMPLATE
- 모델 등록: ollama create name -f ./Modelfile
- API: /api/generate, /api/chat, /v1/chat/completions (OpenAI 호환)
- 관리: ollama list/ps/show/rm/cp
- GPU 환경변수: OLLAMA_GPU_COUNT, OLLAMA_GPU_MEMORY_LIMIT, OLLAMA_KEEP_ALIVE, OLLAMA_MAX_LOADED_MODELS

### Open-WebUI
- Docker Compose: Ollama(11434) + Open-WebUI(3000:8080), OLLAMA_BASE_URL 설정
- vLLM 연결: OPENAI_API_BASE_URLS=http://vllm:8000/v1
- 인증: WEBUI_AUTH=True/False, ENABLE_SIGNUP, DEFAULT_USER_ROLE
- RAG: Knowledge 생성 → 문서 업로드 → 채팅에서 # 으로 호출

### 성능 측정
- ollama run --verbose: eval rate (생성 tok/s), prompt eval rate 표시
- API 응답의 eval_count, eval_duration으로 tok/s 계산
- 7B Q4_K_M RTX 4090 기준: ~40-80 tok/s 생성, ~500+ tok/s 프롬프트

## 주요 출처
- https://apxml.com/posts/gguf-explained-llm-file-format
- https://mbrenndoerfer.com/writing/gguf-format-quantized-llm-storage-inference
- https://github.com/ggml-org/llama.cpp/discussions/2094
- https://localllm.in/blog/quantization-explained
- https://kaitchup.substack.com/p/choosing-a-gguf-model-k-quants-i
- https://unsloth.ai/blog/dynamic-v2
- https://docs.ollama.com/modelfile
- https://oneuptime.com/blog/post/2026-02-02-ollama-api/view
- https://docs.openwebui.com/getting-started/quick-start/
- https://docs.vllm.ai/en/latest/deployment/frameworks/open-webui/
- https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking
