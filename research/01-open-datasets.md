# 도메인별 오픈 데이터셋 리서치

> 소형 LLM(3B~13B) 파인튜닝을 위한 HuggingFace 오픈 데이터셋 조사
> 조사일: 2026-03-05

---

## 목차

1. [의료/헬스케어](#1-의료헬스케어)
2. [법률](#2-법률)
3. [코딩/프로그래밍](#3-코딩프로그래밍)
4. [고객 지원](#4-고객-지원)
5. [수학/추론](#5-수학추론)
6. [범용 한국어](#6-범용-한국어)
7. [DPO/RLHF 선호도 데이터셋](#7-dporlhf-선호도-데이터셋)
8. [합성 데이터 생성용 시드 데이터셋](#8-합성-데이터-생성용-시드-데이터셋)
9. [데이터셋 품질 검증 방법론](#9-데이터셋-품질-검증-방법론)

---

## 1. 의료/헬스케어

### 주요 데이터셋 요약 테이블

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 한국어 | 비고 |
|---------|-----------------|------|------|---------|--------|------|
| AlpaCare-MedInstruct-52k | `lavita/AlpaCare-MedInstruct-52k` | 52K | Alpaca (instruction/input/output) | Apache 2.0 | X | GPT-4 생성 의료 instruction 데이터, 높은 품질 |
| Medical Meadow (통합) | `medalpaca/medical_meadow_*` | ~1.5M (전체) | Q&A pairs | GPL-3.0 | X | WikiDoc, Flashcards, MedQA, MEDIQA 등 하위 데이터셋 다수 |
| Medical Meadow - WikiDoc | `medalpaca/medical_meadow_wikidoc` | 67K | Q&A | GPL-3.0 | X | WikiDoc 기반 의료 Q&A |
| Medical Meadow - Flashcards | `medalpaca/medical_meadow_medical_flashcards` | 34K | Q&A | GPL-3.0 | X | Anki 의료 플래시카드 |
| Medical Meadow - MedQA | `medalpaca/medical_meadow_medqa` | ~11K | MCQ | GPL-3.0 | X | USMLE 스타일 객관식 |
| ChatDoctor-HealthCareMagic | `lavita/ChatDoctor-HealthCareMagic-100k` | 112K | 대화형 | Apache 2.0 | X | 환자-의사 대화 데이터, 다운로드 1.5K+ |
| PMC-LLaMA Instructions | `axiong/pmc_llama_instructions` | 514K | Instruction | 연구용 | X | PubMed Central 기반 대규모 의료 instruction |
| PubMedQA | `qiaojin/PubMedQA` | ~212K | Q&A | MIT | X | PubMed 논문 기반 예/아니오/아마도 Q&A |
| MedQuAD | `mlabonne/MedQuad-MedicalQnADataset` | ~47K | Q&A | 공개 | X | NIH 의료 Q&A |
| AI Medical Chatbot | `ruslanmv/ai-medical-chatbot` | ~256K | 대화형 | Apache 2.0 | X | 의료 챗봇 훈련용 대화 데이터 |
| ReasonMed | (2025 Q2 공개) | 370K | 추론 기반 | 확인 필요 | X | 2025년 최대 의료 추론 데이터셋, 멀티 에이전트 검증 |

### 상세 설명

**AlpaCare-MedInstruct-52k**: GPT-4로 생성한 52K개의 의료 도메인 instruction-following 데이터셋. Alpaca 형식(instruction, input, output)으로 구성되어 있어 바로 SFT에 사용 가능. 다양한 의료 분야(진단, 치료, 예방, 유전학 등)를 포괄하며, 품질이 높아 소규모 파인튜닝에 적합.

**Medical Meadow**: medAlpaca 프로젝트에서 수집한 통합 의료 데이터셋. WikiDoc, Anki 플래시카드, USMLE 문제, MEDIQA, CORD-19 등 다양한 소스를 Q&A 형식으로 변환. 전체 약 1.5M 데이터포인트이나 품질과 양이 하위 데이터셋마다 다르므로 서브샘플링 필요.

**ChatDoctor**: 실제 환자-의사 온라인 상담 대화를 기반으로 한 데이터셋. HealthCareMagic 플랫폼의 100K 대화와 iCliniq 데이터를 포함. 대화형 의료 AI 학습에 적합.

**가정용 GPU 파인튜닝 추천**: AlpaCare-MedInstruct-52k (52K, 적절한 크기) 또는 Medical Meadow 하위 데이터셋 조합 (10K~50K 서브샘플링)

---

## 2. 법률

### 주요 데이터셋 요약 테이블

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 한국어 | 비고 |
|---------|-----------------|------|------|---------|--------|------|
| LawInstruct | `joelito/LawInstruct` | ~12M (58개 데이터셋 통합) | Instruction (24개 언어) | 다양 (하위별 상이) | X | 최초의 법률 도메인 instruction 데이터셋, FLawN-T5 학습에 사용 |
| Case Law Access Project | HF Hub (후처리 버전) | 6.7M 판례 | 텍스트 | CC0 / Public Domain | X | 360년간 미국 판례법 디지털화, 40M 페이지 |
| CourtListener | Free Law Project | 대규모 | 텍스트 (판결문) | 공개 | X | 미국 판례, 판사 정보, 구두 변론 포함 |
| AdaptLLM Law | `AdaptLLM/law-LLM` | - | Reading Comprehension | 연구용 | X | 법률 도메인 적응 LLM, 법률 지식 프로빙 데이터 포함 |
| LawGPT (중국어) | GitHub 5.7K stars | - | Instruction | 공개 | X (중국어) | 중국 법률 특화 LLM 학습 데이터 |
| InternLM-Law | 공개 | - | Instruction | 공개 | X (중국어) | LawBench에서 GPT-4 능가 (13/20 과제) |

### 상세 설명

**LawInstruct**: 58개 기존 법률 NLP 데이터셋을 instruction tuning 형식으로 통합한 최초의 법률 도메인 instruction 데이터셋. 24개 언어, 약 12M 예제를 포함. 다양한 법률 체계와 개념을 다루며, LegalBench에서 SOTA 달성. HuggingFace에서 공개.

**Case Law Access Project**: Harvard Law Library와 협력하여 미국 360년간 6.7M 판례를 디지털화. OCR 오류 수정된 후처리 버전이 HuggingFace에 있음. CC0 라이선스로 자유롭게 사용 가능.

**한계점**: 법률 데이터셋은 대부분 영미법 또는 중국법 중심. 한국법 관련 오픈 데이터셋은 매우 제한적.

**가정용 GPU 파인튜닝 추천**: LawInstruct에서 영어 서브셋 추출 (10K~50K 서브샘플링)

---

## 3. 코딩/프로그래밍

### 주요 데이터셋 요약 테이블

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 한국어 | 비고 |
|---------|-----------------|------|------|---------|--------|------|
| Code Alpaca | `HuggingFaceH4/CodeAlpaca_20K` | 20K | Alpaca | Apache 2.0 | X | ChatGPT로 생성한 코드 instruction, 21개 시드 태스크 기반 |
| Evol-CodeAlpaca-v1 | `theblackcat102/evol-codealpaca-v1` | 80K | Instruction | Apache 2.0 | X | Evol-Instruct 방법론으로 Code Alpaca 확장 |
| Magicoder-OSS-Instruct | `ise-uiuc/Magicoder-OSS-Instruct-75K` | 75K | Instruction | Apache 2.0 | X | 실제 오픈소스 코드에서 영감 받아 생성 |
| Magicoder-Evol-Instruct | `ise-uiuc/Magicoder-Evol-Instruct-110K` | 110K | Instruction | Apache 2.0 | X | Evol-Instruct 확장 버전 |
| SelfCodeAlign | - | 50K | Instruction | 공개 | X | 베이스 코드 LLM이 자체 생성한 데이터로 학습 |
| OpenCodeInstruct | NVIDIA | 5M | Instruction + 메타데이터 | 공개 | X | 최대 규모 코드 instruction 데이터셋 (2025), 유닛 테스트/LLM 판단 포함 |
| Code-Feedback | - | 68K | 멀티턴 대화 | 공개 | X | 실행 피드백 + LLM 피드백 포함, 디버깅 학습용 |
| StarCoder Data | `bigcode/starcoderdata` | 783GB | 코드 | Apache 2.0 | X | 86개 프로그래밍 언어, pre-training용 |
| The Stack | `bigcode/the-stack` | ~6TB | 코드 | 다양 | X | 358개 프로그래밍 언어, GitHub 코드 |
| AIEV-Instruct (AutoCoder) | - | 169K | Instruction | 공개 | X | 2단계 에이전트 상호작용으로 생성, HumanEval에서 GPT-4 능가 |

### 상세 설명

**Code Alpaca (20K)**: Stanford Alpaca의 코드 버전. Self-Instruct 방법론으로 ChatGPT를 통해 20K개의 코드 instruction을 생성. SQL, Python, Java, C++ 등 다양한 언어 포함. 크기가 작아 가정용 GPU에서 빠르게 파인튜닝 가능.

**Evol-CodeAlpaca-v1 (80K)**: WizardCoder의 Evol-Instruct 방법론으로 Code Alpaca를 점진적으로 복잡하게 확장한 데이터셋. 80K 예제로 Code Alpaca보다 다양하고 어려운 문제 포함.

**Magicoder-OSS-Instruct (75K)**: 실제 오픈소스 코드 스니펫에서 영감을 받아 LLM이 새로운 코딩 문제를 생성하는 OSS-Instruct 방법론. 기존 Self-Instruct보다 더 현실적이고 다양한 문제 생성.

**OpenCodeInstruct (5M)**: NVIDIA에서 2025년 공개한 최대 규모 코드 instruction 데이터셋. 500K 샘플만으로도 Llama3-Instruct/Qwen2.5-Coder-Instruct를 능가. 유닛 테스트, 실행 피드백, LLM 판단 메타데이터 포함.

**가정용 GPU 파인튜닝 추천**: Code Alpaca 20K (빠른 실험) 또는 Evol-CodeAlpaca-v1 80K (더 나은 성능), Magicoder-OSS-Instruct 75K (현실적인 문제)

---

## 4. 고객 지원

### 주요 데이터셋 요약 테이블

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 한국어 | 비고 |
|---------|-----------------|------|------|---------|--------|------|
| Bitext Customer Support | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | 26.8K | Q&A (instruction/response) | CDLA-Sharing 1.0 | X | 27개 인텐트, 10개 카테고리, 30개 엔티티, 언어학자 제작 |
| DialogSum | `knkarthick/dialogsum` | ~13K | 대화 + 요약 | CC BY-NC-SA 4.0 | X | 실생활 대화 시나리오, 고객 서비스 포함 |
| OASST (OpenAssistant) | `OpenAssistant/oasst1`, `oasst2` | 161K (oasst1), 확장 (oasst2) | 대화 트리 | Apache 2.0 | 일부 | 크라우드소싱 다국어 대화, 35개 언어 |
| SmolTalk | `HuggingFaceTB/smoltalk` | 1M+ | 합성 대화 | Apache 2.0 | X | Q&A, 요약, 코딩 등 광범위한 합성 대화 |
| Schema-Guided Dialogue (SGD) | Google SGD | 16K+ | 태스크 지향 대화 | CC BY-SA 4.0 | X | 다중 도메인 태스크 지향 대화, 인텐트/슬롯 어노테이션 |
| LMSYS-Chat-1M | `lmsys/lmsys-chat-1m` | 1M | 실제 LLM 대화 | 커스텀 | X | Chatbot Arena 실제 사용자 대화 로그 |
| WildChat-1M | - | 1M | 실제 대화 | ODC-BY 1.0 | X | 실제 사용자-ChatGPT 대화 |

### 상세 설명

**Bitext Customer Support (26.8K)**: 언어학자가 제작한 고객 서비스 도메인 데이터셋. 27개 인텐트(계정 생성/삭제, 주문 추적, 환불 등), 10개 카테고리, 30개 엔티티/슬롯 타입을 포함. 20개 업종(소매, 은행, 보험, 통신 등)에 공통된 인텐트를 커버. 12가지 언어 생성 태그로 다양한 표현 변형 제공. LLM 파인튜닝 및 도메인 적응에 최적화.

**DialogSum (13K)**: CNN/DailyMail 스타일의 대화 요약 데이터셋. 실생활 시나리오(고객 서비스, 일상 대화 등) 포함. 대화 내용과 요약문 쌍으로 구성.

**OpenAssistant (OASST)**: 크라우드소싱으로 수집한 다국어 대화 데이터. 대화 트리 구조로 되어 있어 다양한 응답 경로 학습 가능. 35개 언어 지원하며 일부 한국어 포함.

**가정용 GPU 파인튜닝 추천**: Bitext Customer Support 26.8K (고객 서비스 특화) + OASST1/2 서브셋 (범용 대화 능력)

---

## 5. 수학/추론

### 주요 데이터셋 요약 테이블

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 한국어 | 비고 |
|---------|-----------------|------|------|---------|--------|------|
| MetaMathQA | `meta-math/MetaMathQA` | 395K | Q&A (질문/CoT 풀이) | MIT | X | GSM8K+MATH 부트스트래핑, 의미 재구성/자기검증/역추론 |
| OpenMathInstruct-1 | `nvidia/OpenMathInstruct-1` | 1.8M | Code-interpreter 풀이 | 상업적 허용 | X | Mixtral로 생성, GSM8K 84.6% / MATH 50.7% 달성 |
| OpenMathInstruct-2 | `nvidia/OpenMathInstruct-2` | 14M | Code-interpreter 풀이 | 상업적 허용 | X | v1 확장, 더 다양한 풀이 경로 |
| Orca-Math | `microsoft/orca-math-word-problems-200k` | 200K | Q&A | MIT | X | 수학 문장제 특화, phil schmid 가이드에서 예시로 사용 |
| NuminaMath | `AI-MO/NuminaMath-CoT` | 860K | CoT 풀이 | 공개 | X | 대회 수준 수학 문제 + CoT 추론 과정 |
| ScaleQuest | - | 1M | Q&A | 공개 | X | 7B 모델로 새로운 문제 생성 (QFT), 벤치마크 최고 성능 |
| GSM8K (벤치마크) | `openai/gsm8k` | 8.5K | Q&A | MIT | X | 초등학교 수준 수학 문장제, 다단계 추론 필요 |
| MATH (벤치마크) | `lighteval/MATH` | 12.5K | LaTeX 풀이 | MIT | X | 대회 수준 수학 (7개 주제), 난이도 1~5 |
| MAmmoTH2 | - | 10M | 웹 추출 instruction | 공개 | X | 사전학습 코퍼스에서 자연 발생 수학 데이터 추출 |
| Argilla-Math-DPO | `argilla/distilabel-math-preference-dpo` | - | DPO pairs | 공개 | X | 수학 DPO 학습용 선호도 데이터 |

### 상세 설명

**MetaMathQA (395K)**: GSM8K와 MATH 데이터셋의 질문을 의미적 재구성(rephrasing), 자기 검증(self-verification), 역추론(backward reasoning) 기법으로 부트스트래핑. 395K 엔트리로 원본 대비 크게 확장. 다양한 풀이 관점을 제공하여 모델의 수학적 추론 능력을 강화.

**OpenMathInstruct-1 (1.8M)**: NVIDIA에서 Mixtral 모델을 사용하여 GSM8K와 MATH의 코드 인터프리터 풀이를 합성. 상업적으로 허용되는 라이선스. OpenMath-CodeLlama-70B가 GSM8K 84.6%, MATH 50.7% 달성.

**Orca-Math (200K)**: Microsoft에서 제작한 200K 수학 문장제 데이터셋. 다양한 난이도의 word problem을 포함. Phil Schmid의 "How to fine-tune LLMs in 2025" 가이드에서 예시 데이터셋으로 사용되어 검증된 품질.

**ScaleQuest (1M)**: 7B 모델에 GSM8K+MATH 학습 데이터로 가볍게 QFT(Question Fine-Tuning)한 후, 시스템 프롬프트만으로 새로운 수학 문제를 생성. 복잡한 증강 전략 없이 벤치마크 최고 성능 달성 (평균 59.6).

**가정용 GPU 파인튜닝 추천**: Orca-Math 200K 또는 MetaMathQA에서 50K~100K 서브샘플링. 빠른 실험은 GSM8K 8.5K로 시작.

---

## 6. 범용 한국어

### 주요 데이터셋 요약 테이블

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 비고 |
|---------|-----------------|------|------|---------|------|
| KoAlpaca v1.1a | `beomi/KoAlpaca-v1.1a` | 21K | Alpaca (instruction/output) | CC BY-SA 4.0 | 한국어 Alpaca, 이준범님 제작 |
| KoAlpaca-RealQA | `beomi/KoAlpaca-RealQA` | 18K | 싱글턴 | CC BY-SA 4.0 | 2023-2024 ChatKoAlpaca 실제 사용자 대화 기반 |
| KULLM v2 | `nlpai-lab/kullm-v2` | 153K | 싱글턴 | 공개 | GPT4ALL, Dolly, Vicuna 데이터 DeepL 한국어 번역 |
| ShareGPT DeepL 번역 | `junelee/sharegpt_deepl_ko` | 620K(싱글)+84K(멀티) | 멀티턴 | CC BY 2.0 KR | ShareGPT 데이터 DeepL 한국어 번역 |
| OpenOrca-gugugo-ko | `squarelike/OpenOrca-gugugo-ko` | 640K+ | 싱글턴 | 공개 | OpenOrca 한국어 번역 (진행 중) |
| Magpie-Pro-MT-300K-ko | `nayohan/Magpie-Pro-MT-300K-v0.1-ko` | 300K | 멀티턴 | 공개 | Magpie 기법으로 생성된 합성 한국어 instruction |
| KIT-19 | 서울대학교 | 95K (19x5K) | Instruction | 공개 | 19개 한국어 NLP 태스크 기반, 문화적 특성 반영 |
| Won-Instruct | `KRX-Data/Won-Instruct` | 86K | 싱글턴 | 확인 필요 | 금융 도메인 특화 한국어 instruction (KRX 제작) |
| ko-limo | `junnei/ko-limo` | 1K | 싱글턴 | 공개 | LIMO 논문 데이터 한국어 번역, 추론 능력 강화 |
| Ko.WizardLM | - | 196K | 싱글턴 | 공개 | WizardLM evol_instruct 한국어 번역 |
| korean_textbooks | `maywell/korean_textbooks` | 1~10M | 합성 교과서 | 공개 | Gemini Pro로 생성한 한국어 합성 교과서 |
| KOREAN-SyntheticText-1.5B | `HAERAE-HUB/KOREAN-SyntheticText-1.5B` | 1.5B 토큰 | Pre-training용 | 공개 | HAERAE-HUB 한국어 합성 텍스트 |
| korean-webtext-edu | `eliceai/korean-webtext-edu` | 128만 docs | Pre-training/SFT | MIT | 교육적 콘텐츠 필터링, Qwen3 점수 산정 |
| ko_Ultrafeedback_binarized | `maywell/ko_Ultrafeedback_binarized` | - | DPO pairs | 공개 | 한국어 UltraFeedback DPO 데이터 |
| orca_math_korean_preference | `kuotient/orca-math-korean-preference` | - | DPO pairs | 공개 | 한국어 수학 DPO 데이터 |

### 상세 설명

**KoAlpaca (21K)**: 한국어 Alpaca 데이터셋의 시초. Stanford Alpaca를 참조하여 한국어 instruction-output 쌍으로 구성. 21K 규모로 가정용 GPU에서 빠르게 파인튜닝 가능. Gemma, LLaMA 등 다양한 모델의 한국어 파인튜닝 튜토리얼에서 널리 사용.

**KULLM v2 (153K)**: 서울대 NLP AI Lab에서 GPT4ALL, Dolly, Vicuna 데이터를 DeepL로 한국어 번역. 153K 규모로 적절한 크기. 다양한 태스크를 포함.

**ShareGPT DeepL 한국어 (620K+84K)**: 실제 ChatGPT 대화 공유 데이터를 DeepL로 번역. 싱글턴 620K + 멀티턴 84K로 대규모. 멀티턴 대화 학습에 유용.

**KIT-19 (95K)**: 서울대학교에서 제작한 19개 한국어 NLP 태스크 기반 instruction 데이터셋. 기계 번역이나 LLM 출력에 의존하지 않고 기존 한국어 NLP 데이터셋을 instruction 형식으로 변환. 한국어 문화적 특성을 잘 반영.

**Magpie-Pro-MT-300K-ko (300K)**: Magpie 기법(LLM에 빈 프롬프트를 넣어 자연스러운 instruction을 생성)으로 만든 한국어 멀티턴 데이터셋. 300K 규모, 2024-2025 최신.

**가정용 GPU 파인튜닝 추천**: KoAlpaca 21K (빠른 시작) -> KULLM v2 153K 또는 Magpie-Pro-MT-300K-ko (더 나은 성능). KIT-19는 한국어 NLP 태스크 특화에 적합.

---

## 7. DPO/RLHF 선호도 데이터셋

### 주요 데이터셋 요약 테이블

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 한국어 | 비고 |
|---------|-----------------|------|------|---------|--------|------|
| UltraFeedback (Binarized, Cleaned) | `argilla/ultrafeedback-binarized-preferences-cleaned` | ~61K | chosen/rejected | MIT | X | GPT-4 점수 기반 선호도, TruthfulQA 오염 제거, DPO 표준 |
| HH-RLHF (Anthropic) | `Anthropic/hh-rlhf` | ~170K | chosen/rejected | MIT | X | Anthropic의 인간 피드백 데이터, helpful + harmless |
| Orca DPO Pairs | `HuggingFaceH4/orca_dpo_pairs` | ~13K | chosen/rejected | MIT | X | GPT-4(chosen) vs Llama70B(rejected) |
| SHP (Stanford Human Preferences) | `stanfordnlp/SHP` | ~385K | 선호도 | 공개 | X | Reddit 기반 인간 선호도, 18개 도메인 |
| Capybara Preferences | `argilla/Capybara-Preferences-Filtered` | ~15K | chosen/rejected | 공개 | X | Argilla 필터링, 고품질 |
| HelpSteer | `nvidia/HelpSteer` | ~37K | 5개 속성 점수 | CC BY 4.0 | X | NVIDIA, 도움/정확/안전/문맥/장황함 점수 |
| CodeUltraFeedback | `coseal/CodeUltraFeedback_binarized` | - | chosen/rejected | 공개 | X | 코드 도메인 선호도 |
| PKU-SafeRLHF | `PKU-Alignment/PKU-SafeRLHF-30K` | 30K | chosen/rejected | 공개 | X | 안전성 중심 선호도 데이터 |
| TuluDPO | - | 대규모 | chosen/rejected | 공개 | X | Allen AI의 종합 DPO 데이터 |
| ko_Ultrafeedback_binarized | `maywell/ko_Ultrafeedback_binarized` | - | chosen/rejected | 공개 | O | 한국어 UltraFeedback |
| Yi-Ko-DPO | `We-Want-GPU/Yi-Ko-DPO-dataset` | - | chosen/rejected | 공개 | O | 한국어 Yi 모델용 DPO |
| orca_math_korean_preference | `kuotient/orca-math-korean-preference` | - | chosen/rejected | 공개 | O | 한국어 수학 선호도 |
| GrowingApple Medical DPO (한국어) | `GrowingApple/orpo_kor_translated_medical` | - | ORPO/DPO | 공개 | O | 한국어 의료 ORPO 데이터 |

### 상세 설명

**UltraFeedback (Cleaned)**: DPO 학습의 사실상 표준 데이터셋. OpenBMB에서 다양한 LLM 응답을 GPT-4로 평가하여 구성. Argilla에서 TruthfulQA 오염을 제거하고 정리한 버전이 `argilla/ultrafeedback-binarized-preferences-cleaned`. Zephyr 모델 학습에 사용되어 검증됨.

**DPO 데이터셋 생성 방법**:
1. 기존 오픈소스 데이터셋 활용 (SHP, HH-RLHF)
2. LLM으로 합성 선호도 생성 (UltraFeedback 방식)
3. 인간 어노테이션 (HH-RLHF 방식)
4. 품질 차이가 큰 LLM 조합: GPT-4(chosen) + 소형 LLM(rejected)

**RLHFlow 표준 포맷 컬렉션**: `RLHFlow` 조직에서 여러 DPO 데이터셋을 표준 포맷으로 변환하여 제공. UltraFeedback, HelpSteer, HH-RLHF, CodeUltraFeedback 등 포함.

**가정용 GPU 파인튜닝 추천**: UltraFeedback Cleaned (~61K) 또는 Orca DPO Pairs (~13K, 더 가벼움). 한국어: ko_Ultrafeedback_binarized.

---

## 8. 합성 데이터 생성용 시드 데이터셋

### 합성 데이터 생성 방법론

| 방법론 | 설명 | 시드 요구량 | 대표 데이터셋 |
|-------|------|-----------|-------------|
| **Self-Instruct** | 소량 시드에서 LLM이 새 instruction 생성 | 175개 시드 태스크 | Alpaca (52K), Code Alpaca (20K) |
| **Evol-Instruct** | 기존 instruction을 점진적으로 복잡하게 변형 | 기존 instruction 데이터셋 | WizardLM (196K), Evol-CodeAlpaca (80K) |
| **OSS-Instruct** | 실제 코드 스니펫에서 영감 받아 문제 생성 | 오픈소스 코드 | Magicoder (75K) |
| **Magpie** | 정렬된 LLM에 빈 프롬프트로 instruction 생성 | 시드 불필요 | Magpie-Pro (300K+) |
| **GLAN** | 인간 교육 체계 기반 분류법으로 전 분야 instruction 생성 | 분류법(taxonomy)만 | GLAN 데이터셋 |
| **QFT (Question Fine-Tuning)** | 소형 모델에 학습 데이터로 가볍게 튜닝 후 새 문제 생성 | GSM8K/MATH 학습셋 | ScaleQuest (1M) |
| **Distillation** | 대형 모델의 추론 과정을 소형 모델 학습용으로 변환 | 문제 데이터셋 | DeepSeek-R1 distillation |

### 시드 데이터셋 추천

| 용도 | 시드 데이터셋 | HuggingFace 경로 | 크기 |
|------|-------------|-----------------|------|
| 범용 instruction | LIMA | `GAIR/lima` | 1K (초고품질) |
| 범용 instruction | Alpaca | `tatsu-lab/alpaca` | 52K |
| 수학 | GSM8K + MATH | `openai/gsm8k` + `lighteval/MATH` | 8.5K + 12.5K |
| 코드 | MBPP | `mbpp` | 974 |
| 코드 | Code Alpaca | `HuggingFaceH4/CodeAlpaca_20K` | 20K |
| 한국어 | KoAlpaca | `beomi/KoAlpaca-v1.1a` | 21K |
| 대화 | ShareGPT | `anon8231489123/ShareGPT_Vicuna_unfiltered` | 90K |

### 합성 데이터 품질 개선 팁

1. **다양성 확보**: 시드 데이터의 태스크/주제 분포를 균일하게 유지
2. **필터링**: 생성된 데이터에서 중복, 저품질, 유해 콘텐츠 제거
3. **검증**: 코드는 실행 테스트, 수학은 정답 검증, 일반은 LLM-as-Judge
4. **반복 정제**: 생성 -> 필터링 -> 재생성 사이클로 품질 향상

---

## 9. 데이터셋 품질 검증 방법론

### 자동 검증

| 방법 | 적용 도메인 | 설명 |
|------|-----------|------|
| **실행 기반 검증** | 코드, 수학 | 코드 실행/유닛 테스트, 수학 정답 비교 |
| **LLM-as-Judge** | 범용 | GPT-4 등으로 응답 품질 점수화 (1-5점) |
| **Reward Model 점수** | DPO/RLHF | 학습된 보상 모델로 chosen > rejected 검증 |
| **Perplexity 기반** | 범용 | 기존 모델의 perplexity로 데이터 난이도/품질 측정 |
| **중복 제거** | 범용 | MinHash, 코사인 유사도로 중복 데이터 제거 |
| **독성/안전성** | 범용 | Perspective API, 독성 분류 모델로 유해 콘텐츠 필터 |

### 수동/반자동 검증

| 방법 | 설명 |
|------|------|
| **인간 어노테이션** | Argilla 등 플랫폼으로 크라우드소싱 평가 |
| **도메인 전문가 검토** | 의료/법률 등 전문 분야 정확성 검증 |
| **A/B 테스트** | 데이터셋 A vs B로 학습한 모델 성능 비교 |
| **벤치마크 평가** | 해당 도메인 벤치마크(MedQA, GSM8K, HumanEval 등)로 학습 효과 측정 |

### 품질 관리 체크리스트

- [ ] 데이터 형식 일관성 확인 (messages, Alpaca, ShareGPT 등)
- [ ] 중복 데이터 제거
- [ ] 벤치마크 데이터 오염(contamination) 확인
- [ ] 라이선스 호환성 확인
- [ ] 언어/인코딩 정확성
- [ ] 유해/편향 콘텐츠 필터링
- [ ] 서브샘플링 시 주제/난이도 분포 유지

---

## 부록: 가정용 GPU 파인튜닝 실전 데이터셋 추천

### 24GB VRAM (RTX 3090/4090) 기준

| 목적 | 추천 데이터셋 | 크기 | 예상 학습 시간 |
|------|-------------|------|-------------|
| 빠른 실험 | KoAlpaca v1.1a | 21K | ~30분 (QLoRA) |
| 한국어 범용 | KULLM v2 또는 Magpie-Pro-MT-300K-ko (서브샘플) | 50K~100K | 1~3시간 |
| 의료 | AlpaCare-MedInstruct-52k | 52K | ~1시간 |
| 코딩 | Code Alpaca 20K 또는 Evol-CodeAlpaca 80K | 20K~80K | 30분~2시간 |
| 수학 | Orca-Math (서브샘플) | 50K | ~1시간 |
| 고객 지원 | Bitext Customer Support | 26.8K | ~40분 |
| DPO 정렬 | Orca DPO Pairs 또는 UltraFeedback Cleaned | 13K~61K | 30분~2시간 |

### 데이터 형식 통일 참고

현대 파인튜닝 프레임워크(TRL, Axolotl 등)에서 지원하는 표준 형식:

```json
// Conversation 형식 (권장)
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}

// Instruction 형식
{"prompt": "<prompt>", "completion": "<completion>"}

// DPO 형식
{"chosen": "<chosen response>", "rejected": "<rejected response>"}
```

Alpaca 형식(instruction/input/output)은 위 conversation 형식으로 변환 필요:
```python
def alpaca_to_messages(sample):
    user_content = sample["instruction"]
    if sample.get("input"):
        user_content += f"\n{sample['input']}"
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": sample["output"]}
        ]
    }
```

---

> **검색 출처**: Tavily MCP 웹 검색 (2026-03-05)
> **참고 자료**: HuggingFace Hub, Phil Schmid "How to fine-tune LLMs in 2025", CS Virginia Datasets Guide (2025.12), LLM-Ko-Datasets (GitHub), KIT-19 논문 (LREC-COLING 2024), OpenMathInstruct 논문 (NeurIPS 2024), LawInstruct 논문 (NAACL 2025), Bitext Customer Support Dataset
