# 도메인별 오픈 데이터셋 리서치 (2026-03-05)

## 검색 쿼리
- "best open medical healthcare datasets HuggingFace LLM fine-tuning 2024 2025"
- "best open legal law datasets HuggingFace LLM fine-tuning instruction tuning 2024 2025"
- "best coding programming datasets HuggingFace fine-tuning code generation debugging 2024 2025"
- "customer support FAQ conversation dataset HuggingFace fine-tuning LLM open source 2024 2025"
- "math reasoning dataset HuggingFace LLM fine-tuning GSM8K MetaMathQA OpenMathInstruct 2024 2025"
- "Korean instruction tuning dataset HuggingFace 한국어 데이터셋 LLM fine-tuning KoAlpaca KULLM 2024 2025"
- "DPO RLHF preference dataset HuggingFace chosen rejected pairs open source 2024 2025"
- "synthetic data generation seed dataset LLM self-instruct evol-instruct Magpie 2024 2025"
- "medalpaca ChatDoctor medical_meadow lavita AlpaCare MedInstruct HuggingFace dataset size license"
- "Code Alpaca CodeFeedback OpenCodeInstruct evol-codealpaca HuggingFace dataset fine-tuning size rows"
- "customer service support chatbot dataset HuggingFace bitext Salesforce DialogSum oasst 2024 2025"

## 핵심 요약

### 1. 의료/헬스케어
- **AlpaCare-MedInstruct-52k** (`lavita/AlpaCare-MedInstruct-52k`): 52K, Alpaca, Apache 2.0 - GPT-4 생성
- **Medical Meadow** (`medalpaca/medical_meadow_*`): ~1.5M 통합, GPL-3.0 - WikiDoc/Flashcards/MedQA 등
- **ChatDoctor-HealthCareMagic** (`lavita/ChatDoctor-HealthCareMagic-100k`): 112K, Apache 2.0
- **PMC-LLaMA Instructions** (`axiong/pmc_llama_instructions`): 514K
- **PubMedQA** (`qiaojin/PubMedQA`): 212K, MIT
- **ReasonMed**: 370K (2025 Q2), 최대 의료 추론 데이터셋

### 2. 법률
- **LawInstruct** (`joelito/LawInstruct`): ~12M, 58개 데이터셋, 24개 언어
- **Case Law Access Project**: 6.7M 미국 판례, CC0
- **AdaptLLM/law-LLM**: 법률 도메인 적응 LLM
- 한국법 데이터셋은 매우 제한적

### 3. 코딩
- **Code Alpaca** (`HuggingFaceH4/CodeAlpaca_20K`): 20K, Apache 2.0
- **Evol-CodeAlpaca-v1** (`theblackcat102/evol-codealpaca-v1`): 80K
- **Magicoder-OSS-Instruct**: 75K, 실제 오픈소스 코드 기반
- **OpenCodeInstruct** (NVIDIA, 2025): 5M, 최대 규모
- **Code-Feedback**: 68K, 멀티턴 디버깅용

### 4. 고객 지원
- **Bitext Customer Support** (`bitext/Bitext-customer-support-llm-chatbot-training-dataset`): 26.8K, 27 인텐트
- **DialogSum** (`knkarthick/dialogsum`): 13K, CC BY-NC-SA 4.0
- **OASST** (`OpenAssistant/oasst1`): 161K, Apache 2.0, 35개 언어

### 5. 수학/추론
- **MetaMathQA** (`meta-math/MetaMathQA`): 395K, MIT
- **OpenMathInstruct-1** (`nvidia/OpenMathInstruct-1`): 1.8M, 상업 허용
- **Orca-Math** (`microsoft/orca-math-word-problems-200k`): 200K, MIT
- **NuminaMath**: 860K, 대회 수준
- **ScaleQuest**: 1M, 벤치마크 최고 성능

### 6. 범용 한국어
- **KoAlpaca** (`beomi/KoAlpaca-v1.1a`): 21K, CC BY-SA 4.0
- **KULLM v2** (`nlpai-lab/kullm-v2`): 153K
- **ShareGPT DeepL 번역** (`junelee/sharegpt_deepl_ko`): 620K+84K
- **Magpie-Pro-MT-300K-ko** (`nayohan/Magpie-Pro-MT-300K-v0.1-ko`): 300K 멀티턴
- **KIT-19**: 95K, 19개 한국어 NLP 태스크 (서울대)
- **Won-Instruct** (`KRX-Data/Won-Instruct`): 86K, 금융 특화

### 7. DPO/RLHF
- **UltraFeedback Cleaned** (`argilla/ultrafeedback-binarized-preferences-cleaned`): ~61K, MIT
- **HH-RLHF** (`Anthropic/hh-rlhf`): ~170K, MIT
- **Orca DPO** (`HuggingFaceH4/orca_dpo_pairs`): ~13K
- **ko_Ultrafeedback** (`maywell/ko_Ultrafeedback_binarized`): 한국어 DPO

### 8. 합성 데이터 생성 방법론
- Self-Instruct, Evol-Instruct, OSS-Instruct, Magpie, GLAN, QFT
- 시드: LIMA(1K), Alpaca(52K), GSM8K(8.5K), MBPP(974)

## 출처 URL
- https://www.philschmid.de/fine-tune-llms-in-2025
- https://www.cs.virginia.edu/~rmw7my/Courses/AgenticAISpring2026/datasets2025.html
- https://github.com/gyunggyung/LLM-Ko-Datasets
- https://huggingface.co/collections/Mahadih534/medical-llms-finetuning-datasets
- https://huggingface.co/collections/argilla/preference-datasets-for-dpo
- https://aclanthology.org/2025.findings-naacl.7.pdf (LawInstruct)
- https://arxiv.org/html/2504.04030v1 (OpenCodeInstruct)
- https://openreview.net/pdf?id=mTCbq2QssD (OpenMathInstruct-2)
- https://www.philschmid.de/dpo-align-llms-in-2024-with-trl
