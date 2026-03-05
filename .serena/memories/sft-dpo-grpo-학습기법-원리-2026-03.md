# SFT/DPO/GRPO 학습 기법 조사 요약

> 조사일: 2026-03-05
> 검색 도구: tavily MCP

## 검색 쿼리
1. "SFT Supervised Fine-Tuning LLM instruction tuning Alpaca ShareGPT ChatML format comparison 2024 2025"
2. "DPO Direct Preference Optimization RLHF comparison mathematical principle beta parameter reference policy model 2024 2025"
3. "GRPO Group Relative Policy Optimization DeepSeek reward model free reinforcement learning group sampling 2024 2025"
4. "Unsloth TRL SFT DPO GRPO training code example pipeline 2024 2025"
5. "UltraFeedback dataset DPO chosen rejected pairs format structure usage 2024"
6. "SFT DPO GRPO three stage training pipeline LLM alignment hyperparameters stage transition 2025"

## 핵심 내용 요약

### SFT (Supervised Fine-Tuning)
- 지도학습 기반 모델 적응. instruction-response 쌍으로 학습
- 데이터 포맷 3종: Alpaca(단일턴, instruction/input/output), ShareGPT(멀티턴, from/value), ChatML(멀티턴, role/content - 업계 표준)
- ShareGPT과 ChatML은 의미적으로 동등
- Cross-entropy loss 사용, completion-only 마스킹 권장
- 과적합 방지: Early stopping, validation set, weight decay, LoRA
- LIMA 논문: 1K 고품질 데이터로도 65B 모델 SFT 가능 (품질 > 양)
- 권장 LR: 1e-5~2e-4, Epochs: 1-3

### DPO (Direct Preference Optimization)
- RLHF의 복잡성(3단계, 4모델) 해결 위해 Rafailov et al.(2023) 제안
- 핵심 통찰: RLHF의 보상 최대화 문제에 해석적 해 존재 → 보상 모델 불필요
- 수식: r(x,y) = β*log(π*(y|x)/π_ref(y|x)) + β*logZ(x)
- DPO Loss: -E[log σ(β*log(π_θ(y_w|x)/π_ref(y_w|x)) - β*log(π_θ(y_l|x)/π_ref(y_l|x)))]
- β 파라미터: 0.1-0.5 (높을수록 보수적). 시작값 0.1 권장
- LR: SFT의 1/10~1/100 (예: 5e-6)
- 데이터: chosen/rejected 쌍. UltraFeedback Binarized (~60K)가 가장 널리 사용
- 한계: 오프라인 학습, chosen 확률 감소 현상, 추론 작업에 부적합

### GRPO (Group Relative Policy Optimization)
- DeepSeek팀이 DeepSeekMath(2024.02)에서 제안, DeepSeek-R1(2025.01)에서 대규모 활용
- PPO에서 Value Model 제거, Group sampling으로 대체
- Advantage: A_i = (r_i - mean(r)) / std(r) (그룹 내 Z-score 정규화)
- 보상 함수: 규칙 기반(수학/코딩), 보상 모델, LLM-as-Judge, 혼합
- PPO 대비 메모리 효율적 (Value Model 불필요)
- DPO 대비 온라인 탐색 가능
- 그룹 크기 G: 4-64, KL β: 0.01-0.05, Temperature: 0.7-1.0

### 3단계 파이프라인
- Stage 1: SFT (기본 능력) → Stage 2: DPO (선호도 정렬) → Stage 3: GRPO (추론 강화)
- LR 점진 감소: SFT 2e-4 → DPO 5e-6 → GRPO 1e-6
- LoRA 사용 시 각 단계 전이: merge_and_unload() 후 새 LoRA 적용
- 모든 단계 필수 아님: 목적에 따라 SFT만 또는 SFT+DPO만으로 충분

### 실전 코드
- Unsloth + TRL 조합이 가장 접근성 높음
- FastLanguageModel.from_pretrained() + get_peft_model()
- SFTTrainer, DPOTrainer, GRPOTrainer 순차 사용
- 컨슈머 GPU(RTX 3060 6GB)에서도 SFT+DPO 가능 (10-15분)
- GRPO는 vLLM 활용 시 효율적

## 주요 출처
- https://www.meta-intelligence.tech/en/insight-finetuning-data.html (데이터 포맷)
- https://medium.com/@vivekmgpr/direct-preference-optimization (DPO 수학적 원리)
- https://arxiv.org/html/2410.15595v2 (DPO 종합 서베이)
- https://huggingface.co/blog/ariG23498/rlhf-to-dpo (RLHF→DPO)
- https://www.tylerromero.com/posts/2024-04-dpo/ (DPO 심층 설명)
- https://www.philschmid.de/rl-with-llms-in-2025-dpo (DPO 실전 2025)
- https://cameronrwolfe.substack.com/p/grpo (GRPO 심층 분석)
- https://arxiv.org/html/2505.22257v1 (GRPO 재검토)
- https://epichka.com/blog/2025/grpo/ (GRPO 시각화)
- https://huggingface.co/docs/trl/en/grpo_trainer (TRL GRPO 문서)
- https://unsloth.ai/docs (Unsloth 공식 문서)
- https://www.philschmid.de/dpo-align-llms-in-2024-with-trl (UltraFeedback 활용)
