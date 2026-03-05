# SFT/DPO/GRPO 기법 원리 조사 결과

> 검색일: 2026-03-05
> 검색 도구: tavily MCP
> 용도: 초급자용 SFT→DPO→GRPO 단계별 훈련 기법 설명 리서치

## 검색 쿼리 목록
1. "SFT Supervised Fine-Tuning LLM beginner explanation cross-entropy loss training process 2024 2025"
2. "DPO Direct Preference Optimization vs RLHF chosen rejected training explained 2024 2025"
3. "GRPO Group Relative Policy Optimization DeepSeek-R1 reward function explained 2024 2025"
4. "Unsloth SFT DPO GRPO training code example TRL SFTTrainer PatchDPOTrainer 2024 2025"
5. "ORPO KTO SimPO comparison preference optimization LLM when to use 2024 2025"
6. "Unsloth GRPO training code example reward function 2025"
7. "SFT DPO GRPO recommended pipeline domain medical coding customer support data requirements training time"

## 핵심 내용 요약

### SFT
- Cross-Entropy Loss로 토큰 단위 지도 학습. 모범 답안(instruction-output 쌍)을 따라하도록 학습
- 1K~10K 고품질 데이터로 충분, 그 이상은 수확 체감
- 한계: 정답만 학습, 좋은 답 vs 나쁜 답 구분 불가, 스타일 학습 편향
- Unsloth + TRL SFTTrainer로 4bit QLoRA 학습 가능

### DPO
- RLHF를 단순화: 보상 모델 없이 (prompt, chosen, rejected) 쌍으로 직접 정책 최적화
- RLHF 3단계(SFT→Reward Model→PPO)를 1단계로 축소
- 핵심 파라미터: beta (0.1~0.5), learning_rate (1e-6~5e-6)
- 적합: 주관적 품질, 톤/스타일, 안전성 학습
- Unsloth: PatchDPOTrainer() 호출 후 DPOTrainer 사용

### GRPO
- DeepSeekMath(2024)에서 소개, DeepSeek-R1(2025)에서 대규모 적용
- 핵심: 질문당 G개 답변 생성 → 보상 함수로 점수 → 그룹 내 상대 평가 (advantage = (r_i - mean) / std)
- PPO의 가치 네트워크(critic)를 그룹 통계로 대체하여 효율적
- 보상 함수: 정답 검증(수학), 코드 실행 테스트, 형식 검증 등 자동화 가능
- Unsloth: QLoRA 지원, 5GB VRAM에서도 가능, VRAM 최대 90% 절감

### ORPO/KTO/SimPO
- ORPO: SFT+선호도 통합, 참조 모델 불필요
- KTO: 비쌍(unpaired) 데이터 사용 가능 (좋다/나쁘다만 라벨)
- SimPO: 참조 모델 불필요, 길이 정규화 보상, DPO보다 빠름

### 권장 파이프라인
- 의료: SFT → (DPO 선택)
- 코딩/수학: SFT → GRPO
- 고객지원: SFT만으로 충분

### 데이터 요구량
- SFT: 1K~10K개 (instruction-output 쌍)
- DPO: 1K~50K개 (preference 쌍)
- GRPO: 1K~100K개 (프롬프트만, 답변은 모델이 생성)

## 주요 출처 URL
- https://cameronrwolfe.substack.com/p/direct-preference-optimization
- https://cameronrwolfe.substack.com/p/grpo
- https://www.datacamp.com/blog/what-is-grpo-group-relative-policy-optimization
- https://www.tylerromero.com/posts/2024-04-dpo/
- https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide
- https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/preference-dpo-orpo-and-kto
- https://huggingface.co/docs/trl/en/grpo_trainer
- https://huggingface.co/blog/shivance/post-training-llm-for-reasoning-with-grpo
- https://www.emergentmind.com/topics/supervised-fine-tuning-sft-64576e04-447a-478e-a390-d56e566c3a37
- https://mbrenndoerfer.com/writing/dpo-variants-ipo-kto-orpo-cdpo-llm-alignment
- https://arxiv.org/html/2505.22257v1
