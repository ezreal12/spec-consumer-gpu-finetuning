# 업무 일지: Consumer GPU Fine-Tuning Pipeline

**프로젝트:** D&D 3.5 SRD 전문가 모델 파인튜닝 파이프라인
**프로젝트 경로:** `/workspace/spec-consumer-gpu-finetuning`
**작업자:** Claude (AI Assistant)

---

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [Day 1: 2026-03-05 — E2E 파이프라인 구축 및 1에폭 학습](#2-day-1-2026-03-05)
3. [Day 2: 2026-03-09 — 평가 시스템 강화 및 모델 검증](#3-day-2-2026-03-09)
4. [최종 검증 결과 및 평가](#4-최종-검증-결과-및-평가)
5. [누적 산출물 목록](#5-누적-산출물-목록)
6. [참고 문서 인덱스](#6-참고-문서-인덱스)
7. [다음 단계 권장사항](#7-다음-단계-권장사항)

---

## 1. 프로젝트 개요

Consumer GPU(NVIDIA RTX A4500 20GB) 한 장으로 오픈소스 LLM(Llama 3.2 3B Instruct)을 QLoRA 기법으로 파인튜닝하여 D&D 3.5 규칙 전문가 모델을 만드는 엔드투엔드 파이프라인 프로젝트입니다.

### 파이프라인 구조

```
01_download_data.py → 02_prepare_data.py → 03_train_sft.py → 04_evaluate.py → 05_convert_gguf.py → 06_serve_ollama.py
(데이터 다운로드)      (전처리/Chat Template)  (QLoRA SFT 학습)   (베이스 vs FT 평가)  (GGUF 변환)          (Ollama 서빙)
```

### 기술 스택

| 기술 | 버전 | 역할 |
|------|------|------|
| Unsloth | 2026.3.3 | 2x 빠른 QLoRA 학습 최적화 |
| TRL (SFTTrainer) | 0.18.1 | SFT 학습 프레임워크 |
| PEFT | 0.18.1 | LoRA 어댑터 관리 |
| bitsandbytes | 0.46.0 | 4-bit 양자화 |
| Transformers | 5.2.0 | 모델/토크나이저 |
| PyTorch | 2.10.0+cu128 | 딥러닝 프레임워크 |
| MLflow | latest | 실험 추적 |

### 검증 환경

| 항목 | 값 |
|------|-----|
| GPU | NVIDIA RTX A4500 (20GB VRAM) |
| CUDA Toolkit | 12.8 |
| GPU Driver | 580.126.20 |
| Python | 3.11.10 |
| OS | Linux 6.8.0-101-generic (Ubuntu) |

---

## 2. Day 1: 2026-03-05 — E2E 파이프라인 구축 및 1에폭 학습 {#2-day-1-2026-03-05}

> 상세 문서: [`docs/reports/handover-report-2026-03-05.md`](./handover-report-2026-03-05.md)
> E2E 검증 보고서: [`docs/reports/e2e-verification-report.md`](./e2e-verification-report.md)
> 실행 계획서: [`docs/plans/2026-03-05-e2e-verification.md`](../plans/2026-03-05-e2e-verification.md)

### 2.1 작업 목적

- 전체 파인튜닝 파이프라인(01~06)을 실제 GPU에서 실행하여 E2E 정상 동작 검증
- 발견된 버그를 검증-디버깅-검증 패턴으로 수정
- E2E 검증용으로 1에폭 학습 수행 (프로덕션 학습은 3에폭 예정)

### 2.2 실행 과정 요약

| Task | 스크립트 | 결과 | 발견된 버그 |
|------|---------|------|-----------|
| Task 1 | 환경 설정 | PASS | 없음 |
| Task 2 | 01_download_data.py | PASS | 없음 |
| Task 3 | 02_prepare_data.py | PASS (수정 후) | Arrow 형식 미인식 |
| Task 4 | 03_train_sft.py | PASS (수정 후) | 데이터 경로/split 이름 불일치 |
| Task 5 | 04_evaluate.py | PASS (수정 후) | LoRA 어댑터 경로 불일치 |
| Task 6 | 05_convert_gguf.py | PASS (수정 후) | 어댑터 경로 + GPU 속성명 + sudo 권한 |
| Task 7 | 보고서 작성 | 완료 | - |

### 2.3 발견 및 수정된 버그 (7건)

| # | 파일 | 문제 | 근본 원인 |
|---|------|------|----------|
| 1 | `02_prepare_data.py` | Arrow 형식 인식 실패 | 01↔02 데이터 형식 불일치 |
| 2 | `03_train_sft.py` | 데이터 경로 불일치 | 하드코딩된 `dnd-sft` 경로 |
| 3 | `03_train_sft.py` | validation split 이름 | `eval` → `validation` |
| 4 | `04_evaluate.py` | 어댑터 경로 불일치 | `lora-adapter/` 하위 디렉토리 |
| 5 | `04_evaluate.py` | validation 데이터 경로 | 하드코딩된 잘못된 경로 |
| 6 | `05_convert_gguf.py` | 어댑터 경로 불일치 | 위와 동일 |
| 7 | `05_convert_gguf.py` | GPU 속성명 오류 | `total_mem` → `total_memory` (PyTorch 2.10 변경) |

### 2.4 1에폭 학습 결과

```
모델:     unsloth/Llama-3.2-3B-Instruct (4-bit QLoRA)
데이터:   36,328 train / 4,037 validation (D&D 3.5 SRD, 40,365 QA 쌍)
LoRA:     r=16, alpha=32, dropout=0.05
학습:     1 epoch, batch=4, grad_accum=4 (유효 BS=16), lr=2e-4, cosine
```

| 메트릭 | 값 |
|--------|-----|
| 총 스텝 | 2,271 |
| 초기 Loss | 3.978 |
| 최종 Loss | 0.133 |
| Loss 감소율 | **96.7%** |
| 최종 Eval Loss | 0.125 |
| GPU VRAM | 4,627 / 20,470 MB (22.6%) |
| 소요 시간 | ~90분 |

### 2.5 초기 평가 결과 (10개 고정 질문, 50개 자동 샘플)

| 메트릭 | 베이스 | 파인튜닝 | 변화 |
|--------|--------|---------|------|
| 키워드 매칭율 | 0.66 | 0.98 | +48.5% |
| D&D 용어 밀도 | 0.067 | 0.274 | +309% |
| 빈 응답률 | 0% | 0% | 동일 |

### 2.6 GGUF 변환

- Q4_K_M (1.9 GB) + Q8_0 (3.2 GB) 생성 완료
- Ollama Modelfile 자동 생성
- 06_serve_ollama.py는 Ollama 미설치로 미검증 (SKIP)

### 2.7 Day 1 커밋 내역

```
38c2ed7 chore: 프로젝트 인프라 설정 (configs, Makefile, README, requirements)
75b0e23 docs: 기술 리서치 문서 추가 (QLoRA, Unsloth, GGUF, MLflow 등 17편)
e9e87b2 feat: 핵심 파이프라인 스크립트 구현 (01-06)
51302e8 feat: 확장 기능 스크립트 추가 (DPO 학습, 벤치마크)
19da0d1 feat: 실험 비교 스크립트 추가 (LoRA rank, 양자화, 베이스 모델)
e3825a0 data: 데이터셋 메타데이터 추가 (raw + processed)
34c853f feat: 모델 산출물 설정 파일 추가 (LoRA adapter, GGUF, 체크포인트)
e54e5dd data: 학습/평가/변환 실행 로그 추가
915262a data: 평가 결과 출력물 추가
5df37b2 docs: E2E 검증 계획 및 보고서 추가
34012ee docs: README에 현재 프로젝트 상태 및 구체적 사용법 반영
a167ebd docs: CLAUDE.md에 프로젝트 현재 상태 섹션 추가
a42472d chore: Serena 프로젝트 설정 업데이트
```

### 2.8 Day 1 종료 상태

E2E 파이프라인 01~05 단계 검증 완료. 7개 버그 수정. 1에폭 학습 모델 산출물(LoRA 어댑터, GGUF) 생성 완료.
평가 시스템의 한계점 발견:
- 10개 고정 질문만으로는 카테고리 커버리지 부족
- Token F1 등 정량적 정확도 메트릭 부재
- 응답 길이 비율 메트릭 부재
- 포맷 감지(주사위/규칙인용) 기능 없음

---

## 3. Day 2: 2026-03-09 — 평가 시스템 강화 및 모델 검증 {#3-day-2-2026-03-09}

> 평가 강화 계획서: [`docs/plans/2026-03-09-evaluation-enhancement.md`](../plans/2026-03-09-evaluation-enhancement.md)
> 평가 분석 레포트: [`docs/reports/evaluation-analysis-2026-03-09.md`](./evaluation-analysis-2026-03-09.md)

### 3.1 작업 목적

Day 1에서 발견된 평가 시스템 한계를 보완하고, 강화된 평가 시스템으로 1에폭 모델을 정밀 검증하여 분석 레포트를 작성합니다.

### 3.2 평가 시스템 강화 계획 (5개 태스크)

[`docs/plans/2026-03-09-evaluation-enhancement.md`](../plans/2026-03-09-evaluation-enhancement.md) (531줄)에 6개 평가 갭을 해소하기 위한 상세 구현 계획을 수립했습니다.

| Task | 내용 | 의존성 |
|------|------|--------|
| Task 1 | `configs/eval.yaml`에 카테고리 균형 25개 질문 추가 | 독립 |
| Task 2 | `scripts/eval_metrics.py` 메트릭 유틸리티 모듈 신규 생성 | 독립 |
| Task 3 | `scripts/04_evaluate.py` 리팩토링 — 새 메트릭 통합 | Task 1, 2 완료 후 |
| Task 4 | `scripts/08_benchmark.py` LoRA 경로 버그 수정 | 독립 |
| Task 5 | 통합 검증 | Task 1-4 완료 후 |

### 3.3 Task 1: 카테고리 균형 테스트 질문 추가

`configs/eval.yaml`에 `test_questions_v2` 섹션을 추가하여 7개 카테고리에 걸친 25개 질문을 설계했습니다.

| 카테고리 | 질문 수 | 설명 |
|---------|--------|------|
| action_resolution | 7 | "I attack/cast/try..." 형태의 행동 해결 |
| spell_magic | 5 | 주문 규칙, 구성요소, Spell Resistance |
| combat_rules | 4 | 기회 공격, 이니셔티브, 풀 어택, 엄폐 |
| character | 3 | 클래스 피처, BAB, 멀티클래싱 |
| equipment | 2 | 무기 데미지, 방어구 비교 |
| monster | 2 | 몬스터 스탯, CR |
| general_rules | 2 | 능력치 수정치, 행동 유형 |

각 질문에는 `question`, `category`, `expected_format` (dice_roll/rule_citation/general) 필드가 포함됩니다.

### 3.4 Task 2: 평가 메트릭 유틸리티 모듈 생성

`scripts/eval_metrics.py` (162줄)을 신규 생성하여 9개 메트릭 함수를 구현했습니다.

**기존 함수 마이그레이션 (04_evaluate.py에서 분리):**
- `calc_keyword_match_rate()` — 참조/생성 답변 간 키워드 매칭율
- `calc_response_completeness()` — 빈 응답/반복 응답 감지
- `calc_dnd_term_density()` — D&D 전문 용어 밀도 계산

**신규 구현:**
- `calc_token_f1()` — 토큰 수준 F1 점수 (Precision × Recall 기반)
- `calc_response_length_ratio()` — 참조 대비 생성 답변 길이 비율
- `detect_format()` — 응답 형식 감지 (dice_roll / rule_citation / general)
- `calc_exact_match()` — 정규화 후 정확 일치 여부
- `classify_question_category()` — 질문을 7개 카테고리로 자동 분류
- `calc_category_metrics()` — 카테고리별 집계 메트릭 산출

### 3.5 Task 3: 04_evaluate.py 리팩토링

`scripts/04_evaluate.py`를 1036줄에서 500줄로 축소하면서 새 메트릭을 통합했습니다.

주요 변경:
- 3개 인라인 메트릭 함수를 `eval_metrics` 모듈 import로 교체
- `run_auto_evaluation()`: Token F1, 길이 비율, 포맷 감지, 카테고리 분류 추가
- `run_fixed_question_evaluation()`: `test_questions_v2` (dict 형식 + category/expected_format) 지원
- `print_category_summary()`: Rich Table로 카테고리별 성능 출력
- `save_results()`: JSON에 `category_summary` 포함, 텍스트 보고서에 카테고리 섹션 추가
- `log_to_mlflow()`: 새 메트릭(Token F1, 길이 비율 등) MLflow 로깅 추가

### 3.6 Task 4: 08_benchmark.py LoRA 경로 수정

`scripts/08_benchmark.py` (1162-1167행)에 `lora-adapter/` 하위 디렉토리 자동 탐색 로직을 추가하여, 04_evaluate.py 및 05_convert_gguf.py와 동일한 패턴으로 통일했습니다.

### 3.7 Task 5: 통합 검증

통합 검증 과정에서 발견된 추가 이슈:

1. **`\bAC\b` 정규식 대소문자 버그 (eval_metrics.py:125)**
   - `classify_question_category()`가 입력을 `lower()`로 변환하지만, 정규식 `\bAC\b`는 대문자만 매칭
   - `\bac\b`로 수정하여 "What is the AC bonus?" → `combat_rules` 정상 분류

2. **Python 3.11 vs 3.12 경로 불일치**
   - `pip install` → 3.12 경로, `python3` → 3.11 실행
   - `python3 -m pip install mlflow unsloth`로 해결

### 3.8 1에폭 모델 최종 평가 실행

강화된 평가 시스템으로 1에폭 모델을 최종 검증했습니다.

**실행 명령:** `python3 scripts/04_evaluate.py`
**실행 시간:** 2026-03-09 12:24:08

결과는 아래 [Section 4](#4-최종-검증-결과-및-평가)에 상세 기술합니다.

### 3.9 Day 2 커밋 내역

```
fd4352b docs: 평가 강화 구현 계획서 추가
d2c8592 feat(eval): 카테고리 균형 테스트 질문 25개 추가 (test_questions_v2)
25b76a7 feat(eval): 평가 메트릭 유틸리티 모듈 생성 (eval_metrics.py)
de85b60 feat(eval): 04_evaluate.py 리팩토링 — 새 메트릭 통합 및 카테고리별 분석
835051c fix(benchmark): 08_benchmark.py LoRA 어댑터 경로 자동 탐색 추가
42600a6 docs: 1에폭 모델 평가 분석 레포트 및 결과물 추가
```

---

## 4. 최종 검증 결과 및 평가 {#4-최종-검증-결과-및-평가}

> 상세 분석 레포트: [`docs/reports/evaluation-analysis-2026-03-09.md`](./evaluation-analysis-2026-03-09.md)

### 4.1 종합 성능 메트릭 (Validation Set 50샘플)

| 메트릭 | 베이스 모델 | 파인튜닝 모델 | 변화 | 판정 |
|--------|-----------|------------|------|------|
| **Token F1** | 0.0310 | **0.7215** | +0.6905 (+23x) | 대폭 개선 |
| **길이 비율** (1.0 이상적) | 17.4608 | **1.0104** | -16.45 | 대폭 개선 |
| **키워드 매칭율** | 0.6733 | **0.9833** | +0.3100 (+31pp) | 대폭 개선 |
| **D&D 용어 밀도** | 0.0672 | **0.2738** | +0.2066 (+4x) | 대폭 개선 |
| 빈 응답 비율 | 0.0 | 0.0 | 동일 | 정상 |
| 반복 응답 비율 | 0.0 | 0.0 | 동일 | 정상 |

### 4.2 카테고리별 자동 메트릭 (Validation Set)

| 카테고리 | 샘플 수 | 평균 Token F1 | 평균 길이 비율 | 포맷 일치율 |
|---------|--------|-------------|-------------|-----------|
| general_rules | 36 | 0.7393 | 1.0137 | 100% |
| action_resolution | 11 | 0.6653 | 1.0025 | 100% |
| spell_magic | 2 | 0.7857 | 1.0000 | 100% |
| combat_rules | 1 | 0.5714 | 1.0000 | 100% |

### 4.3 고정 질문 25개 카테고리별 정확도

| 카테고리 | 정확 | 부분 | 부정확 | 합계 | 정확률 |
|---------|------|------|-------|------|-------|
| action_resolution | 3 | 1 | 3 | 7 | 43% |
| spell_magic | 2 | 2 | 1 | 5 | 40% |
| combat_rules | 1 | 1 | 2 | 4 | 25% |
| character | 0 | 0 | 3 | 3 | **0%** |
| equipment | 0 | 1 | 1 | 2 | 0% |
| monster | 0 | 2 | 0 | 2 | 0% |
| general_rules | 1 | 1 | 0 | 2 | 50% |
| **합계** | **7** | **8** | **10** | **25** | **28%** |

### 4.4 핵심 발견 사항

#### 파인튜닝으로 학습된 것 (성공)

1. **응답 스타일 학습** — 길이 비율 17.5 → 1.01, 데이터셋의 간결한 답변 스타일 완벽 모사
2. **주사위 표기법** — `[1d20+5] = 23 vs AC 16. Hit!` 형식의 행동 해결 패턴 (베이스 모델 불가)
3. **D&D 용어 사용** — 전문 용어 밀도 4배 증가 (6.7% → 27.4%)
4. **키워드 정밀도** — 참조 답변의 핵심 키워드 98% 재현

#### 파인튜닝으로 학습되지 않은 것 (한계)

1. **지식 정확성** — 25개 질문 중 7개만 완전 정확 (28%)
2. **캐릭터/클래스 지식 0%** — 가장 취약한 영역 (BAB, 클래스 피처 등)
3. **환각 현상** — 이니셔티브 = `1d20 + BAB + AC`, 그레이트소드 = 2d8 (실제 2d6) 등
4. **일관성 부족** — 7개 action_resolution 중 3개만 주사위 형식 사용 (43%)

### 4.5 최종 판정

| 판정 기준 | 결과 |
|---------|------|
| E2E 파이프라인 동작 여부 | **PASS** — 01~05 전 단계 정상 실행 |
| 파인튜닝 효과 존재 여부 | **YES** — 모든 자동 메트릭에서 개선 |
| 프로덕션 사용 가능 여부 | **NO** — 정확률 28%, 환각 존재 |
| 추가 학습 권장 여부 | **YES** — 3에폭 전체 학습 필요 |

### 4.6 결론

> **"1에폭은 스타일을 학습하지만, 지식을 학습하기에는 부족하다."**

1에폭 QLoRA 학습으로 모델은 D&D 3.5 SRD 데이터셋의 **형식과 스타일**을 성공적으로 학습했습니다.
그러나 정확한 수치와 규칙 지식은 1에폭으로는 충분히 내재화되지 않았으며,
3에폭 전체 학습을 통해 지식 정확도를 개선해야 합니다.

```
수치 요약:
  Token F1:        0.03 → 0.72  (+23x)
  키워드 매칭율:    67%  → 98%  (+31pp)
  D&D 용어 밀도:   6.7% → 27%  (+4x)
  길이 비율:       17.5 → 1.01 (정상화)
  고정 질문 정확률:  -   → 28% (25개 중 7개 정확)
```

---

## 5. 누적 산출물 목록

### 5.1 모델 산출물

| 경로 | 설명 | 크기 |
|------|------|------|
| `models/sft-dnd-lora/lora-adapter/` | LoRA 어댑터 (r=16, alpha=32) | 97.3 MB |
| `models/sft-dnd-lora/checkpoint-{1500,2000,2271}/` | 학습 체크포인트 | 각 ~100 MB |
| `models/gguf/llama-3.2-3b-instruct.Q4_K_M.gguf` | GGUF Q4_K_M 모델 | 1.9 GB |
| `models/gguf/llama-3.2-3b-instruct.Q8_0.gguf` | GGUF Q8_0 모델 | 3.2 GB |
| `models/gguf/Modelfile` | Ollama Modelfile | 1.9 KB |

### 5.2 데이터셋

| 경로 | 설명 | 건수 |
|------|------|------|
| `data/raw/dnd-mechanics/` | 원본 데이터 (Arrow) | 40,365 QA |
| `data/processed/dnd-mechanics-chat/train/` | 학습 데이터 | 36,328 |
| `data/processed/dnd-mechanics-chat/validation/` | 검증 데이터 | 4,037 |

### 5.3 로그 및 평가 결과

| 경로 | 설명 | 날짜 |
|------|------|------|
| `logs/training_log.txt` | 학습 loss/lr 로그 (227 스텝) | 03-05 |
| `logs/trainer_state.json` | Trainer 전체 상태 | 03-05 |
| `logs/eval_output.txt` | 평가 스크립트 터미널 출력 (Day 1) | 03-05 |
| `logs/eval_comparison.json` | 평가 메트릭 JSON (Day 1) | 03-05 |
| `logs/eval_side_by_side.txt` | 답변 비교 텍스트 (Day 1) | 03-05 |
| `logs/gguf_convert_final.txt` | GGUF 변환 로그 | 03-05 |
| `outputs/eval_comparison.json` | **강화된 평가 결과 JSON (Day 2)** | 03-09 |
| `outputs/eval_side_by_side.txt` | **강화된 답변 비교 (Day 2)** | 03-09 |
| `mlruns/` | MLflow 실험 추적 데이터 | 03-05~09 |

### 5.4 소스코드 변경 파일

| 파일 | Day 1 변경 | Day 2 변경 |
|------|-----------|-----------|
| `scripts/02_prepare_data.py` | Arrow 형식 지원 추가 | - |
| `scripts/03_train_sft.py` | 데이터 경로/split 수정 | - |
| `scripts/04_evaluate.py` | LoRA 경로 자동 탐색 | 리팩토링 (1036→500줄), 새 메트릭 통합 |
| `scripts/05_convert_gguf.py` | LoRA 경로 + GPU 속성 수정 | - |
| `scripts/eval_metrics.py` | - | **신규 생성** (162줄, 9개 메트릭 함수) |
| `scripts/08_benchmark.py` | - | LoRA 경로 자동 탐색 추가 |
| `configs/eval.yaml` | dataset_dir 추가 | test_questions_v2 (25개), format_patterns 추가 |
| `configs/train_sft.yaml` | dataset_dir, epochs 복원 | - |

---

## 6. 참고 문서 인덱스

### 보고서

| 문서 | 경로 | 설명 |
|------|------|------|
| 인수인계 문서 | [`docs/reports/handover-report-2026-03-05.md`](./handover-report-2026-03-05.md) | Day 1 전체 작업 상세 (592줄) |
| E2E 검증 보고서 | [`docs/reports/e2e-verification-report.md`](./e2e-verification-report.md) | 파이프라인 01~06 검증 결과 (293줄) |
| 평가 분석 레포트 | [`docs/reports/evaluation-analysis-2026-03-09.md`](./evaluation-analysis-2026-03-09.md) | Day 2 모델 평가 상세 분석 (259줄) |

### 계획서

| 문서 | 경로 | 설명 |
|------|------|------|
| E2E 검증 계획 | [`docs/plans/2026-03-05-e2e-verification.md`](../plans/2026-03-05-e2e-verification.md) | 7개 태스크 E2E 검증 계획 |
| 파이프라인 설계 | [`docs/plans/2026-03-05-consumer-gpu-finetuning.md`](../plans/2026-03-05-consumer-gpu-finetuning.md) | 전체 파이프라인 설계 |
| 커밋 전략 | [`docs/plans/2026-03-05-git-commit-strategy.md`](../plans/2026-03-05-git-commit-strategy.md) | Git 커밋 전략 |
| 평가 강화 계획 | [`docs/plans/2026-03-09-evaluation-enhancement.md`](../plans/2026-03-09-evaluation-enhancement.md) | 6개 평가 갭 해소 계획 (531줄) |

### 기술 리서치

`research/` 디렉토리에 17편의 기술 조사 문서가 있습니다 (QLoRA, Unsloth, GGUF, MLflow, DPO, GRPO 등).

---

## 7. 다음 단계 권장사항

### 7.1 즉시 필요한 작업

1. **3에폭 전체 학습 실행**
   - `configs/train_sft.yaml`의 `num_train_epochs: 3` (이미 복원됨)
   - 예상 소요: ~4시간 (GPU VRAM 22.6% 사용 기준)
   - 예상 결과: 지식 정확도 28% → 50%+ 개선

2. **학습률 스케줄 실험**
   - Cosine decay 외에 linear warmup → constant → linear decay 비교
   - `learning_rate: 1e-4` vs `2e-4` vs `5e-4` 비교

3. **08_benchmark.py로 체계적 벤치마크**
   - LoRA rank (8/16/32/64) 비교
   - 에폭 수 (1/3/5) 비교

### 7.2 중장기 개선 사항

1. **데이터셋 품질 개선** — 56%가 50자 미만 짧은 답변, 상세 규칙 설명 보강 필요
2. **DPO/GRPO 학습** — SFT 이후 선호도 학습으로 정확성 향상
3. **06_serve_ollama.py 검증** — Ollama 설치 환경에서 서빙 테스트
4. **lm-eval-harness 통합** — 표준화된 벤치마크 프레임워크 연동

---

*이 일지는 2026-03-05 ~ 2026-03-09 작업 내용을 기록합니다.*
*전체 커밋 히스토리: 19개 커밋 (38c2ed7 ~ 42600a6)*

---

## Day 3: 2026-03-12 — 3에폭 본격 학습 및 종합 평가

### 작업 요약
- 수행자: Claude Code (Sonnet 4.6)
- 목표: 3에폭 전체 SFT 학습 완료 및 종합 평가

### 완료된 작업

#### 1. 디스크 정리 (Task #9)
- models/ 17GB → 5.5GB (11.5GB 절약)
- 삭제: checkpoint-1500/2000, gguf_gguf/(5.1GB), 16-bit safetensors(~6GB)
- 보존: sft-dnd-lora-1epoch/(1에폭 백업), checkpoint-2271/, Q4/Q8 GGUF

#### 2. 3에폭 SFT 학습 완료 (Task #3)
- 소요 시간: 287.5분 (4시간 47분)
- 최종 Train Loss: 0.1516
- 최대 VRAM: 5,475 MB / 20,470 MB
- LoRA 어댑터: models/sft-dnd-lora/lora-adapter/ (109.2 MB)
- 학습 파라미터: 24,313,856 / 3,237,063,680 (0.75%)

#### 3. 3에폭 모델 평가 완료 (Task #11)
| 메트릭 | 1에폭 | 3에폭 |
|--------|-------|-------|
| Token F1 | 0.7215 | 0.7328 |
| 키워드 매칭율 | 0.9833 | 0.9867 |
| D&D 용어 밀도 | 0.2738 | 0.2749 |
| 고정 질문 정확률 | 28% (7/25) | 56% (14/25) |
| character 카테고리 | 0% | 66.7% |
| spell_magic | 40% | 80% |
| monster | - | 0% |

#### 4. lm-eval-harness 벤치마크 (Task #5)
- Catastrophic Forgetting: 없음 (모든 일반 벤치마크 5% 이내 변동)
- HellaSwag: 53.29% → 52.84% (-0.45%)
- MMLU High School Math: 37.04% → 38.89% (+1.85%)
- 결과 파일: outputs/benchmark_results.json, outputs/benchmark_comparison.png
- 주의: D&D 커스텀 MCQ 5%는 태스크 설계 문제, 신뢰도 낮음

#### 5. 데이터셋 품질 분석 (Task #10)
- 심각한 중복 발견: 고유 instruction 10.6% (9.4배 반복)
- character_class 데이터 단 100개 (0.2%) → 모델 정확률 0%의 원인
- 50자 미만 답변 56.1%
- 레포트: docs/reports/dataset-quality-analysis.md

#### 6. 1에폭 vs 3에폭 비교 분석 레포트 (Task #1)
- 결론: DPO 학습 + 취약 카테고리 데이터 보강 권고
- 프로덕션 판정: CONDITIONAL (일부 기능 제한적 사용 가능)
- 레포트: docs/reports/epoch-comparison-analysis.md

### 현재 모델 상태
- 위치: models/sft-dnd-lora/lora-adapter/
- 정확률: 56% (목표 60% 대비 4%p 부족)
- 다음 단계: DPO 학습 (#6) 또는 데이터 보강 후 재학습
