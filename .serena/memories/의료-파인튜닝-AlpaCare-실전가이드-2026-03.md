# 의료 도메인 파인튜닝 실전 가이드 - 핵심 요약

> 검색일: 2026-03-05 | 출처: arXiv 2310.14558, HuggingFace, 관련 논문

## AlpaCare-MedInstruct-52k 데이터셋
- **HuggingFace**: `lavita/AlpaCare-MedInstruct-52k`
- **GitHub**: `XZhang97666/AlpaCare`
- **크기**: 52,000개 instruction-response 쌍
- **필드**: instruction(11~466자), input(0~3900자, `<noinput>` 가능), output(2~3730자), difficulty
- **생성**: 167개 전문가 시드 → GPT-4로 태스크 생성 → ChatGPT로 응답 생성
- **성과**: 의료 free-form instruction 38.1% 향상, 일반 도메인 6.7% 향상
- **한국어 버전**: `ChuGyouk/KoMedInstruct-52k` (DeepL Pro 번역)

## 핵심 전략
1. **SFT + QLoRA**: 소비자 GPU에서 가장 실현 가능한 방법
2. **환각 감소**: 고품질 데이터 큐레이션, RAG, CoT prompting, fact-checking
3. **Catastrophic Forgetting 방지**: LoRA 사용, 일반 데이터 10-20% 혼합, 낮은 학습률, 1-3 에폭
4. **한국어**: 영문+한국어 데이터 혼합 학습, 2단계 파인튜닝 권장

## GPU별 학습 시간 (52k, QLoRA 4bit, 7B 모델)
- RTX 3060 12GB: 1 에폭 ~8-15h, 3 에폭 ~24-45h (batch=1, r=8-16)
- RTX 4090 24GB: 1 에폭 ~2-4h, 3 에폭 ~6-12h (batch=2-4, r=16-64)

## 평가 벤치마크
- MedQA (USMLE): lm-eval `medqa_4options`
- KorMedMCQA (한국): lm-eval `kormedmcqa_doctor/nurse/pharm`
- PubMedQA: lm-eval `pubmedqa`
- MMLU 의료 서브셋

## MedQA 기대 정확도 (7B QLoRA)
- 베이스: ~45-55% → 파인튜닝 후: ~55-65% (3 에폭)
- GPT-4.1: 87.4%, Med-Gemini: 91.1% (SOTA 참고)

## 안전성 필수사항
- 의료 면책 조항 필수 (교육/연구 목적 명시)
- 규제: HIPAA, 한국 개인정보보호법, 의료기기법
- 데이터 비식별화, 환자 동의 필요
- 편향 검사, AI 생성 컨텐츠 표시

## 주요 URL
- 논문: https://arxiv.org/abs/2310.14558
- 데이터셋: https://huggingface.co/datasets/lavita/AlpaCare-MedInstruct-52k
- 한국어: https://huggingface.co/datasets/ChuGyouk/KoMedInstruct-52k
- KoMeP: PMC12086433 (한국어 의료 선호도 데이터셋)
- lm-eval-harness: https://github.com/EleutherAI/lm-evaluation-harness
