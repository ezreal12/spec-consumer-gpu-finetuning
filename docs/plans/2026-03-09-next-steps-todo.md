# 다음 단계 TODO 리스트

**작성일:** 2026-03-09
**현재 상태:** 1에폭 모델 E2E 검증 완료, 평가 시스템 강화 완료
**목표:** 프로덕션 수준의 D&D 3.5 전문가 모델 완성

---

## 프로젝트 목표

> **최종 목표:** Consumer GPU 1장으로 D&D 3.5 SRD 전문가 모델을 완성하여,
> 고정 질문 정확률 70%+ 달성 후 GGUF 변환 → Ollama 서빙까지 전 과정을 검증한다.

**현재 수치 (3에폭, 2026-03-12):**
```
Token F1:        0.7328
고정 질문 정확률:  56% (25개 중 14개)
character/클래스: 66.7% (목표 30% 초과 달성)
```

**목표 수치 (3에폭 후):**
```
Token F1:        0.85+ (자동 메트릭)
고정 질문 정확률:  60%+ (25개 중 15개+)
캐릭터/클래스:    30%+ (1개 이상 정확)
```

---

## Phase 1: 3에폭 전체 학습 및 평가 [최우선]

### TODO 1.1: 디스크 정리 및 학습 환경 준비 ✅ 완료 (2026-03-12)

**목적:** 3에폭 학습을 위한 디스크 공간 확보 및 환경 점검

**실행 내용:**
1. 1에폭 모델 체크포인트(checkpoint-1500, checkpoint-2000) 삭제 (최종 checkpoint-2271만 보존)
2. Unsloth 중복 GGUF 디렉토리(`models/gguf_gguf/`) 삭제
3. 16-bit 병합 모델(safetensors) 삭제
4. GPU 상태 확인 (VRAM 여유, 온도)
5. 1에폭 LoRA 어댑터를 `models/sft-dnd-lora-1epoch/`으로 백업 이동

**예상 변화:**
- 디스크: ~11GB 절약 (17GB → ~6GB)
- 1에폭 어댑터 보존: 나중에 1에폭 vs 3에폭 비교 가능
- GPU VRAM: 20GB 중 ~5GB 사용 예상 (22.6%)

**확인 방법:** `du -sh models/`, `nvidia-smi`

---

### TODO 1.2: 3에폭 SFT 학습 실행 ✅ 완료 (2026-03-12, Loss: 0.1516)

**목적:** 지식 정확도 향상을 위한 전체 학습 수행

**실행 내용:**
1. `configs/train_sft.yaml` 확인 — `num_train_epochs: 3` (이미 설정됨)
2. `python3 scripts/03_train_sft.py` 실행 (백그라운드)
3. 학습 중 loss 추이 모니터링
4. 학습 완료 후 체크포인트 및 LoRA 어댑터 확인

**예상 변화:**
- 총 스텝: ~6,813 (2,271 × 3)
- 소요 시간: ~4-5시간
- 최종 Train Loss: 0.05~0.08 (1에폭 0.133에서 추가 감소)
- 최종 Eval Loss: 0.08~0.10 (과적합 여부 주의 관찰)
- 어댑터 저장: `models/sft-dnd-lora/lora-adapter/`
- MLflow 로그: `mlruns/` 실험 기록 갱신

**핵심 관찰 포인트:**
- Epoch 2~3에서 Eval Loss가 다시 상승하면 **과적합 징후** → early stopping 고려
- Train Loss와 Eval Loss 간 격차가 0.03 이상 벌어지면 주의

**확인 방법:** `logs/training_log.txt`, `logs/trainer_state.json`, MLflow UI

---

### TODO 1.3: 3에폭 모델 평가 실행 ✅ 완료 (2026-03-12, 56% 달성)

**목적:** 강화된 평가 시스템으로 3에폭 모델의 품질을 정밀 측정

**실행 내용:**
1. `python3 scripts/04_evaluate.py` 실행
2. 50개 자동 샘플 + 25개 고정 질문 평가
3. 카테고리별 성능 분석
4. 결과물 저장: `outputs/eval_comparison.json`, `outputs/eval_side_by_side.txt`

**예상 변화:**
| 메트릭 | 1에폭 | 3에폭 예상 | 변화 예상 |
|--------|-------|-----------|----------|
| Token F1 | 0.72 | 0.80~0.90 | +10~25% |
| 키워드 매칭율 | 0.98 | 0.99 | 미미한 개선 |
| 고정 질문 정확률 | 28% | 50~70% | +22~42pp |
| 캐릭터/클래스 정확률 | 0% | 30%+ | 가장 큰 개선 기대 |
| 길이 비율 | 1.01 | 1.0~1.2 | 유사하게 유지 기대 |

**확인 방법:** 평가 스크립트 터미널 출력, `outputs/eval_comparison.json`

---

### TODO 1.4: 1에폭 vs 3에폭 비교 분석 레포트 ✅ 완료 (2026-03-12)

**목적:** 에폭 증가가 모델 품질에 미치는 영향을 정량적으로 분석

**실행 내용:**
1. 1에폭 결과(`logs/eval_comparison.json`)와 3에폭 결과 비교
2. 카테고리별 정확도 변화 분석
3. 환각(Hallucination) 빈도 변화 분석
4. 과적합 여부 판단 (길이 비율, 반복 응답률)
5. `docs/reports/epoch-comparison-analysis.md` 레포트 작성

**예상 변화:**
- 새 레포트 파일 1개 생성
- "스타일 학습 → 지식 학습" 전환점 확인
- 프로덕션 투입 여부 판단 기준 확보

---

## Phase 2: 벤치마크 및 하이퍼파라미터 실험

### TODO 2.1: lm-eval-harness 벤치마크 실행 ✅ 완료 (2026-03-12, Forgetting 없음)

**목적:** 파인튜닝 모델의 Catastrophic Forgetting(파국적 망각) 여부 측정

**실행 내용:**
1. `python3 scripts/08_benchmark.py` 실행
2. 커스텀 D&D 벤치마크 (4지선다 형식)
3. 일반 벤치마크: MMLU(abstract_algebra, high_school_math), HellaSwag
4. 베이스 모델 vs 3에폭 모델 점수 비교

**예상 변화:**
- `outputs/benchmark_results.json` — 벤치마크 결과 JSON
- `outputs/benchmark_comparison.png` — 비교 차트
- D&D 커스텀 벤치마크: 파인튜닝 모델이 크게 우위 예상
- 일반 벤치마크: LoRA 특성상 큰 성능 저하 없을 것으로 예상 (5% 이내)

**확인 방법:** `outputs/benchmark_results.json`, 터미널 출력

---

### TODO 2.2: LoRA Rank 비교 실험

**목적:** 최적 LoRA rank(r) 값을 탐색하여 성능-비용 트레이드오프 파악

**실행 내용:**
1. `python3 experiments/compare_rank.py` 실행
2. rank = [8, 16, 32, 64]로 각 1에폭 학습 (빠른 비교)
3. 각 rank별: 학습 가능 파라미터 수, VRAM, 학습 시간, loss, 답변 품질 비교

**예상 변화:**
- 4개 rank별 학습 결과 테이블 및 차트
- 최적 rank 도출 (현재 r=16이 기본값)
- rank 32-64가 더 좋으면 3에폭 재학습 고려

**확인 방법:** 실험 출력 JSON/차트

---

### TODO 2.3: 학습률 실험

**목적:** 학습률 변화가 지식 학습에 미치는 영향 탐색

**실행 내용:**
1. `configs/train_sft.yaml` 복사하여 실험 설정 준비
2. lr = [1e-4, 2e-4, 5e-4] × 1에폭 비교 학습
3. 각 lr별 loss 곡선 및 평가 결과 비교

**예상 변화:**
- 3개 lr별 loss 곡선 비교
- 5e-4가 더 빠르게 수렴하지만 과적합 위험 확인
- 1e-4가 안정적이지만 느린 학습 확인

---

## Phase 3: 고급 학습 (SFT 완료 후)

### TODO 3.1: DPO 학습 실행

**목적:** SFT 모델 기반으로 선호도 학습(DPO)을 적용하여 답변 정확성 향상

**전제 조건:** Phase 1 완료, 3에폭 SFT 모델의 정확률이 50%+ 달성

**실행 내용:**
1. `configs/train_dpo.yaml` 설정 확인/조정
2. `python3 scripts/07_train_dpo.py` 실행
   - SFT 모델로 rejected 답변 자동 생성 (high temperature)
   - 원본 정답을 chosen 답변으로 사용
3. DPO 학습 완료 후 평가 실행
4. SFT only vs SFT+DPO 비교

**예상 변화:**
- DPO 어댑터: `models/dpo-dnd-lora/`에 저장
- 환각 감소: 부정확한 수치/규칙 생성 빈도 감소 기대
- 정확률: SFT 대비 +5~15pp 개선 기대

---

### TODO 3.2: 데이터셋 품질 분석 ✅ 완료 (2026-03-12)

**목적:** 현재 데이터셋의 한계점을 정량적으로 파악하고 개선 방향 도출

**실행 내용:**
1. 데이터셋 통계 심층 분석
   - 답변 길이 분포 (현재 56%가 50자 미만)
   - 카테고리 분포 불균형 분석
   - 짧은 답변의 정보 충분성 평가
2. 카테고리별 데이터 수 파악
3. 보완 필요 영역 식별 (특히 character/class 관련)
4. `docs/reports/dataset-quality-analysis.md` 레포트 작성

**예상 변화:**
- 데이터셋 개선 로드맵 확보
- character/class 카테고리 보강 전략 수립

---

## Phase 4: 프로덕션 배포

### TODO 4.1: 최종 모델 GGUF 변환

**전제 조건:** Phase 1~3에서 선택된 최적 모델 확정

**실행 내용:**
1. 최적 모델로 `python3 scripts/05_convert_gguf.py` 실행
2. Q4_K_M + Q8_0 양자화
3. 변환 결과 무결성 확인

**예상 변화:**
- 새 GGUF 파일: Q4_K_M (~1.9GB), Q8_0 (~3.2GB)
- Ollama Modelfile 갱신

---

### TODO 4.2: Ollama 서빙 테스트

**전제 조건:** TODO 4.1 완료, Ollama 설치 환경

**실행 내용:**
1. Ollama 설치 (현재 환경에 미설치)
2. `python3 scripts/06_serve_ollama.py` 실행
3. 대화형 테스트: D&D 질문 시나리오 수행
4. 응답 지연시간, 품질 확인

**예상 변화:**
- Ollama 서빙 E2E 검증 완료
- 06_serve_ollama.py 정상 동작 확인 (현재 SKIP 상태)

---

## Phase 5: 문서화 및 마무리

### TODO 5.1: 최종 프로젝트 보고서

**실행 내용:**
1. 전체 실험 결과 종합
2. 최적 하이퍼파라미터 조합 문서화
3. 재현 가이드 업데이트
4. `docs/reports/final-project-report.md` 작성

---

## 실행 우선순위 및 의존성

```
Phase 1 (최우선, 즉시 실행 가능)
  TODO 1.1 디스크 정리 ──→ TODO 1.2 3에폭 학습 ──→ TODO 1.3 평가 ──→ TODO 1.4 비교 레포트
                                    ↓ (학습 중 병렬)
Phase 2 (Phase 1 학습 중 또는 완료 후)
  TODO 2.1 벤치마크 ←── Phase 1 완료 후
  TODO 2.2 Rank 비교 ←── Phase 1 학습 중 병렬 가능 (별도 모델 디렉토리)
  TODO 2.3 학습률 실험 ←── Phase 1 완료 후

Phase 3 (Phase 1 완료 후)
  TODO 3.1 DPO 학습 ←── 3에폭 SFT 모델 필요
  TODO 3.2 데이터셋 분석 ←── 독립 (언제든 가능)

Phase 4 (Phase 1 또는 3 최적 모델 확정 후)
  TODO 4.1 GGUF 변환 ←── 최적 모델 확정
  TODO 4.2 Ollama 서빙 ←── GGUF 변환 완료

Phase 5 (모든 Phase 완료 후)
  TODO 5.1 최종 보고서
```

---

## 예상 일정

| Phase | 소요 시간 | 비고 |
|-------|----------|------|
| Phase 1 | ~5-6시간 | 3에폭 학습 4-5시간 + 평가 1시간 |
| Phase 2 | ~6-8시간 | rank 비교 4개 × 90분 + 벤치마크 |
| Phase 3 | ~3-4시간 | DPO 학습 2-3시간 + 평가 |
| Phase 4 | ~1시간 | GGUF 변환 + 서빙 테스트 |
| Phase 5 | ~1시간 | 문서 작성 |

---

## 참고 문서

| 문서 | 경로 |
|------|------|
| 업무 일지 | [`docs/reports/work-journal.md`](../reports/work-journal.md) |
| 1에폭 평가 분석 | [`docs/reports/evaluation-analysis-2026-03-09.md`](../reports/evaluation-analysis-2026-03-09.md) |
| 인수인계 문서 | [`docs/reports/handover-report-2026-03-05.md`](../reports/handover-report-2026-03-05.md) |
| E2E 검증 보고서 | [`docs/reports/e2e-verification-report.md`](../reports/e2e-verification-report.md) |
| 평가 강화 계획 | [`docs/plans/2026-03-09-evaluation-enhancement.md`](./2026-03-09-evaluation-enhancement.md) |
| 학습 설정 | [`configs/train_sft.yaml`](../../configs/train_sft.yaml) |
| 평가 설정 | [`configs/eval.yaml`](../../configs/eval.yaml) |
