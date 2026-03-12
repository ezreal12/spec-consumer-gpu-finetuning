# LLM 파인튜닝 과적합 및 종합 평가 기준 (2026-03-12 조사)

## 검색 쿼리
- "LLM fine-tuning overfitting detection evaluation metrics train eval loss gap perplexity 2024 2025"
- "LLM fine-tuning evaluation checklist complete metrics beyond accuracy generalization memorization diversity 2024 2025"

## 핵심: 과적합 감지 방법

### 1. Train vs Eval Loss Gap (가장 기본)
- Train Loss가 Eval Loss보다 훨씬 낮으면 과적합
- 권장 기준: 두 손실의 차이가 0.03 이상 벌어지면 주의
- 학습 중 체크포인트마다 모니터링 필요

### 2. Perplexity 비교
- 학습셋 perplexity vs 검증셋 perplexity
- 검증셋 perplexity가 학습셋보다 크게 높으면 과적합
- 공식: PPL = exp(eval_loss)

### 3. 일반화 테스트 (OOD)
- 학습 데이터와 다른 분포의 질문으로 테스트
- 성능이 크게 떨어지면 과적합 의심

## 완전한 LLM 파인튜닝 평가 체크리스트 (2025년 기준)

### 범주 A: 과적합/일반화
1. Train vs Eval Loss Gap 분석
2. Perplexity (학습셋 vs 검증셋)
3. OOD(Out-of-Distribution) 테스트
4. 데이터 암기(Memorization) 검출 - 학습 데이터 exact match
5. Early stopping 결과 분석

### 범주 B: 응답 품질
1. Accuracy / F1 (태스크별)
2. BLEU / ROUGE (텍스트 생성)
3. Token F1 ← 현재 구현됨
4. 키워드 매칭율 ← 현재 구현됨
5. Hallucination Rate - 잘못된 정보 생성 비율

### 범주 C: 도메인 특화
1. 도메인 용어 밀도 ← 현재 구현됨
2. 포맷 정확도 ← 현재 구현됨
3. 카테고리별 정확도 ← 현재 구현됨
4. 고정 질문 정확률 ← 현재 구현됨

### 범주 D: 응답 특성
1. 길이 비율 ← 현재 구현됨
2. 빈 응답 비율 ← 현재 구현됨
3. 반복 응답 비율 ← 현재 구현됨
4. 응답 다양성(Diversity) - 동일 질문에 대한 다양성
5. 응답 일관성(Consistency) - 동일 질문에 동일 답변

### 범주 E: 일반 능력 보존
1. Catastrophic Forgetting 벤치마크 ← 현재 구현됨 (08_benchmark.py)
2. 일반 추론 능력 (HellaSwag) ← 현재 구현됨

### 범주 F: 신뢰도 (선택사항)
1. Calibration - 모델 확신도 vs 실제 정확도
2. LLM-as-a-Judge (GPT-4 기반 평가)

## 주요 출처
- https://medium.com/@nraman.n6/the-complete-guide-to-fine-tuning-llms-and-slms-in-2025
- https://www.confident-ai.com/blog/llm-evaluation-metrics-everything-you-need-for-llm-evaluation
- https://labelyourdata.com/articles/llm-fine-tuning
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11976015/
