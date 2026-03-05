# Unsloth 실전 튜토리얼 연구 요약

> 검색일: 2026-03-05
> 검색 쿼리: Unsloth installation, FastLanguageModel API, SFT training, DPO/GRPO, model export GGUF

## 핵심 요약

### 1. Unsloth 개요
- LLM 파인튜닝 2-5x 속도 향상, 70-80% VRAM 절감
- pip install unsloth (Python 3.10-3.13, CUDA 12+)
- 공식 Docker: unsloth/unsloth
- 지원 모델: Llama 4/3.x, Qwen 3/2.5, Gemma 3/2, Mistral, DeepSeek-R1/V3, Phi-4, gpt-oss 등

### 2. 핵심 API
- `FastLanguageModel.from_pretrained()`: model_name, max_seq_length, load_in_4bit, dtype, fast_inference(GRPO용), gpu_memory_utilization, float8_kv_cache
- `FastLanguageModel.get_peft_model()`: r(LoRA rank), target_modules(q/k/v/o/gate/up/down_proj), lora_alpha, use_gradient_checkpointing="unsloth"
- Chat Templates: get_chat_template() - chatml, llama-3.x, qwen-2.5, gemma-3 등 30+ 지원

### 3. VRAM 요구사항 (QLoRA 4-bit)
- 3B: 3.5GB, 7B: 5GB, 8B: 6GB, 14B: 8.5GB, 27B: 22GB, 70B: 41GB

### 4. SFT 학습
- 데이터셋 포맷: Alpaca(단일턴), ShareGPT(다중턴), ChatML/OpenAI
- SFTTrainer: batch_size=2, gradient_accum=4, lr=2e-4, optim=adamw_8bit
- conversation_extension으로 단일턴을 멀티턴으로 확장 가능

### 5. DPO/GRPO
- DPO: chosen/rejected 쌍, DPOTrainer, lr=5e-6
- GRPO: DeepSeek R1 방식, Value Model 불필요, 커스텀 보상함수
- GRPO VRAM: Unsloth 54.3GB vs Standard 510.8GB (90% 절감, 8B/20K컨텍스트)
- Loss types: grpo, dapo(기본), dr_grpo, bnpo, cispo, sapo, luspo
- fast_inference=True로 vLLM 활성화

### 6. 모델 저장/내보내기
- LoRA: model.save_pretrained() / model.save_lora()
- 병합: model.save_pretrained_merged(save_method="merged_16bit")
- GGUF: model.save_pretrained_gguf(quantization_method="q4_k_m")
- Hub: push_to_hub_merged(), push_to_hub_gguf()
- Dynamic 2.0 양자화: 레이어별 감도 분석 차등 양자화

## 주요 출처
- https://unsloth.ai/docs
- https://github.com/unslothai/unsloth
- https://pypi.org/project/unsloth/
- https://huggingface.co/blog/unsloth-trl
- https://unsloth.ai/blog/grpo
- https://learnopencv.com/unsloth-guide-efficient-llm-fine-tuning/
