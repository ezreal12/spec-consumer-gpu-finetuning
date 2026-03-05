# 파인튜닝 프레임워크 비교 & Unsloth 실전 사용법 - 검색 결과 요약
> 검색일: 2026-03-05
> 검색 도구: tavily MCP

## 검색 쿼리 목록
1. "Unsloth 2025 2026 new features FP8 Dynamic 4-bit quantization latest version"
2. "Unsloth DPO GRPO training tutorial code example 2025 2026"
3. "Unsloth multi GPU DDP support gradient checkpointing unsloth mode chat template custom dataset"
4. "Unsloth GGUF conversion model merge save options quantization methods 2025"
5. "Axolotl vs Torchtune vs LLaMA-Factory vs Unsloth comparison finetuning framework 2025"
6. "LLaMA-Factory WebUI features AutoTrain HuggingFace fine-tuning comparison 2025"
7. "LLM fine-tuning troubleshooting common problems learning rate scheduling checkpoint management"
8. "Unsloth gradient checkpointing unsloth mode vs standard explanation VRAM savings"
9. "Torchtune PyTorch fine-tuning framework features 2025 2026 extensibility multi-GPU"

## 핵심 요약

### Unsloth 최신 기능 (2025~2026)
- FP8 RL/GRPO (2025.11): 소비자 GPU에서 FP8 정밀도 RL 가능
- Dynamic 2.0 GGUF (2025.04): 모든 모델에 모델별 맞춤 양자화, 업계 최고 벤치마크
- Dynamic 1-bit GGUF: DeepSeek-R1 715GB → 185GB
- 12x 빠른 MoE 훈련 (2026.02): Triton 커널, 35% VRAM 절감
- Ultra Long Context RL: ~7x+ 긴 컨텍스트, 380K 컨텍스트 지원
- 임베딩 모델 2x 빠른 훈련 (HuggingFace 협업)
- TTS 파인튜닝 (Sesame-CSM, Whisper)
- 네이티브 Tool Calling (BFCL 93.25%)
- 비전 모델 RL (Qwen2.5-VL, Gemma3 Vision)
- Gemma 3n 지원
- 합성 데이터 생성 (Meta 파트너십)
- GSPO, DR-GRPO, DAPO, BNPO 등 다양한 loss type

### 멀티 GPU 현황
- DDP 지원: torchrun/accelerate launch로 사용
- device_map="balanced"로 모델 분할 가능
- FSDP/DeepSpeed도 Accelerate를 통해 사용 가능
- 공식 멀티 GPU 지원 발표 예정

### Gradient Checkpointing "unsloth" 모드
- CPU RAM으로 활성화 비동기 오프로드
- CUDA Streams로 0.1% 오버헤드 (이전 1-3%)
- 4x 더 긴 컨텍스트 윈도우 (RTX 4090: 56K, H100: 228K)
- Tiled MLP: 추가 VRAM 절감 (unsloth_tiled_mlp=True)
- 자동 청킹: GPU VRAM에 따라 자동 조절

### GGUF 변환 옵션
- f16, bf16, q8_0, q4_k_m, q4_k_s, q5_k_m, q5_k_s, q4_0, q4_1, q5_0, q5_1, q4_nl
- save_pretrained_gguf() / push_to_hub_gguf()
- Dynamic 2.0: 1.5M+ 토큰 캘리브레이션 데이터셋 사용

### 프레임워크 비교 핵심
- Unsloth: 단일 GPU 최강, 2-5x 빠름, 70-80% VRAM 절감, 50K+ GitHub 스타
- Axolotl: 멀티 GPU 우수, YAML 설정, Ring FlashAttention 시퀀스 병렬화
- Torchtune: PyTorch 공식, 순수 PyTorch, FSDP 네이티브, 레시피당 600줄 미만
- LLaMA-Factory: WebUI 노코드, 100+ 모델, Unsloth 백엔드 사용 가능
- AutoTrain: 완전 노코드, HuggingFace 생태계

### W&B 벤치마크 결과
- Unsloth vs torchtune+torch.compile: 4090에서 23.4% 빠름/17.7% 적은 VRAM, 3090에서 27.1% 빠름/16.9% 적은 VRAM
- GRPO: TRL+FA2 대비 90% VRAM 절감 (Llama 3.1 8B: 510.8GB → 54.3GB)

## 주요 출처 URL
- https://unsloth.ai/docs (Unsloth 공식 문서)
- https://github.com/unslothai/unsloth/discussions/2810 (June 2025 릴리즈 노트)
- https://sourceforge.net/projects/unsloth.mirror/files/February-2026/ (Feb 2026 릴리즈)
- https://unsloth.ai/docs/basics/multi-gpu-training-with-unsloth/ddp (DDP 가이드)
- https://unsloth.ai/docs/basics/chat-templates (Chat Template 가이드)
- https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide (RL 가이드)
- https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/preference-dpo-orpo-and-kto (DPO 가이드)
- https://unsloth.ai/blog/long-context (Gradient Checkpointing 블로그)
- https://unsloth.ai/docs/blog/500k-context-length-fine-tuning (500K 컨텍스트)
- https://unsloth.ai/blog/dynamic-v2 (Dynamic 2.0 GGUF)
- https://www.hyperbolic.ai/blog/comparing-finetuning-frameworks (프레임워크 비교)
- https://modal.com/blog/fine-tuning-llms (프레임워크 비교)
- https://wandb.ai/augmxnt/train-bench/reports/Trainer-performance-comparison (벤치마크)
- https://github.com/hiyouga/LlamaFactory (LLaMA-Factory)
- https://learnopencv.com/unsloth-guide-efficient-llm-fine-tuning/ (Unsloth 가이드)
