# QLoRA/LoRA 원리 상세 조사 결과
> 검색일: 2026-03-05
> 검색 도구: tavily MCP

## 검색 쿼리 목록
1. "LoRA Low-Rank Adaptation explained math intuition rank matrix decomposition VRAM savings calculation"
2. "QLoRA 4bit NormalFloat NF4 quantization double quantization paged optimizers VRAM comparison 7B model"
3. "full fine-tuning vs LoRA vs QLoRA VRAM usage comparison 7B model GPU memory breakdown gradients optimizer states"
4. "FP32 FP16 BF16 INT8 INT4 NF4 precision comparison quantization accuracy impact benchmarks bitsandbytes"
5. "LoRA prevents catastrophic forgetting frozen weights fine-tuning explanation alpha scaling factor target_modules selection"

## 핵심 요약

### VRAM 사용량 비교 (7B 모델 기준)
- 풀 파인튜닝: ~120GB (가중치 14GB + 그래디언트 14GB + 옵티마이저 56GB + 활성화)
- LoRA FP16: ~16GB (동결 가중치 14GB + LoRA 어댑터/그래디언트/옵티마이저 ~2GB)
- QLoRA 4-bit: ~6GB (4bit 가중치 3.5GB + LoRA 등 ~2.5GB)
- 파라미터당 메모리: 풀FT=16bytes, LoRA=동결가중치+작은학습부분, QLoRA=4bit저장+학습부분

### VRAM 비교 테이블 (Modal 블로그)
| 기법 | 정밀도 | 7B | 13B | 30B | 70B |
|------|--------|-----|------|------|------|
| Full FT | AMP | 120GB | 240GB | 600GB | 1200GB |
| Full FT | FP16 | 60GB | 120GB | 300GB | 600GB |
| LoRA | FP16 | 16GB | 32GB | 64GB | 160GB |
| QLoRA | 8-bit | 10GB | 20GB | 40GB | 80GB |
| QLoRA | 4-bit | 6GB | 12GB | 24GB | 48GB |

### LoRA 수학
- W = W0 + (alpha/r) * B * A, W0 동결, B(d x r), A(r x k) 학습
- r=8, 4096x4096 레이어: 65,536개 파라미터 (원래 16.7M의 0.39%)
- r=16, LLaMA-7B 전체: ~4000만 학습 파라미터 (70억의 0.57%)
- 초기화: A=가우시안, B=0 (시작 시 DeltaW=0)
- alpha/r = 스케일링 팩터, 보통 alpha=r 또는 alpha=2r

### QLoRA 3대 혁신
1. NF4: 정규분포 최적 4-bit 양자화, 등확률 구간 배치
2. Double Quantization: 양자화 상수 자체를 8-bit으로 2차 양자화, 0.37bit/param 절감
3. Paged Optimizers: NVIDIA Unified Memory로 옵티마이저 CPU 오프로드, OOM 방지

### NF4 vs INT4
- INT4: 균일 간격 16개 값
- NF4: 정규분포 분위수 기반 16개 값, 0 근처 촘촘, 극단 넓음
- 정보이론적으로 정규분포 가중치에 최적
- QLoRA NF4+DQ = 16-bit LoRA 성능 완전 회복 (MMLU 기준)

### 양자화 정밀도 비교
- FP32: 4bytes, 금본위, 최고 정밀도
- FP16: 2bytes, 높은 정밀도, 좁은 범위 (오버플로 위험)
- BF16: 2bytes, FP32 범위, 낮은 정밀도 (현대 LLM 기본)
- INT8: 1byte, ~1% 미만 정확도 손실
- INT4/NF4: 0.5bytes, NF4가 INT4보다 우수

### Catastrophic Forgetting & LoRA
- LoRA는 W0 동결(requires_grad=False)으로 사전학습 지식 물리적 보존
- 저랭크 부분공간에서만 업데이트 → 주요 특이값 방향 보존
- 어댑터 분리/교체 가능 → 태스크별 독립 지식 보존
- OPLoRA(2025): 직교 투영으로 수학적 보장 제안

### target_modules 선택
- ["q_proj", "v_proj"]: 최소, 원래 논문 권장
- ["q_proj", "k_proj", "v_proj", "o_proj"]: 어텐션 전체
- 모든 선형 레이어: 최근 권장, 최고 성능

## 주요 출처 URL
- https://arxiv.org/abs/2106.09685 (LoRA 원 논문)
- https://arxiv.org/abs/2305.14314 (QLoRA 원 논문)
- https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch
- https://nebius.com/blog/posts/fine-tuning/lora-low-rank-adaptation
- https://modal.com/blog/lora-qlora
- https://theneuralmaze.substack.com/p/qlora-explained-how-4-bit-quantization
- https://mccormickml.com/2024/09/14/qlora-and-4bit-quantization/
- https://towardsdatascience.com/lora-intuitively-and-exhaustively-explained-e944a6bff46b/
- https://luminary.blog/techs/numbers-in-machine-learning/
- https://research.aimultiple.com/llm-quantization/
- https://arxiv.org/html/2510.13003v2 (OPLoRA)
- https://mbrenndoerfer.com/writing/lora-concept-low-rank-adaptation-efficient-llm-fine-tuning
- https://www.truefoundry.com/blog/lora-fine-tuning
