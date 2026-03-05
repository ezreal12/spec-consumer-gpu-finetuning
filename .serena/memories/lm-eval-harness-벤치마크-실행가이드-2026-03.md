# lm-evaluation-harness 의료 벤치마크 실행 가이드 요약

> 조사일: 2026-03-05
> 출처: EleutherAI/lm-evaluation-harness GitHub, NVIDIA NeMo 문서, arXiv 논문들

## 설치
```bash
pip install lm-eval            # 기본
pip install "lm_eval[vllm]"    # vLLM 포함
git clone https://github.com/EleutherAI/lm-evaluation-harness.git && pip install -e ".[dev]"
```

## CLI 기본 사용법
```bash
lm_eval --model vllm --model_args pretrained=model,dtype=auto --tasks mmlu --batch_size auto --output_path results/
```
최신 버전: `lm-eval run`, `lm-eval ls tasks`, `lm-eval validate`

## 지원 백엔드
- hf (HuggingFace), vllm (5-10x 빠름), sglang, local-completions, local-chat-completions

## 의료 벤치마크 태스크명
| 벤치마크 | 태스크명 | 유형 | 참고 점수(GPT-4) |
|---------|---------|------|----------------|
| MedQA | medqa_4options | 4지선다 USMLE | ~86% |
| MedMCQA | medmcqa | 4지선다 인도 의사시험 | ~71% |
| PubMedQA | pubmedqa | Yes/No/Maybe | ~79% |
| MMLU Medical | mmlu_medical_genetics, mmlu_anatomy, mmlu_clinical_knowledge, mmlu_professional_medicine, mmlu_college_medicine, mmlu_college_biology, mmlu_nutrition, mmlu_virology | 4지선다 | 각 70-85% |

## 일반 벤치마크 (Catastrophic Forgetting 측정)
| 벤치마크 | 태스크명 | few-shot | 참고(Llama-2-7B) |
|---------|---------|---------|----------------|
| MMLU | mmlu (전체), mmlu_stem 등 | 5-shot | 45.9% |
| HellaSwag | hellaswag | 10-shot | 76.5% |
| ARC | arc_challenge, arc_easy | 25-shot | ~43% |
| WinoGrande | winogrande | 5-shot | ~69% |

## 한국어 벤치마크
| 벤치마크 | 태스크명 | 설명 |
|---------|---------|------|
| KMMLU | kmmlu, kmmlu_direct, kmmlu_hard | 45과목 35,030문제, 5-shot |
| KoBEST | kobest_boolq, kobest_copa, kobest_hellaswag, kobest_sentineg, kobest_wic | 한국어 NLU |

## 핵심 실행 명령어
```bash
# 의료 벤치마크 전체
lm_eval --model vllm --model_args pretrained=your-model,dtype=auto,gpu_memory_utilization=0.8 --tasks medqa_4options,medmcqa,pubmedqa,mmlu_medical_genetics,mmlu_anatomy,mmlu_clinical_knowledge --batch_size auto --output_path results/

# LoRA 어댑터 평가
lm_eval --model hf --model_args pretrained=base-model,peft=/path/to/adapter --tasks medqa_4options --batch_size 8

# 빠른 테스트 (limit)
lm_eval --model vllm --model_args pretrained=model,dtype=auto --tasks medqa_4options --batch_size auto --limit 100
```

## 결과 출력
- JSON 형식 (results.json), acc/acc_norm/exact_match 메트릭
- wandb, HuggingFace Hub 연동 가능
- --log_samples로 개별 응답 로깅

## LLM-as-a-Judge
- GPT-4o/Claude를 심판으로 사용하여 의료 응답 품질 평가
- 평가 기준: 의학적 정확성, 임상 추론, 완전성, 안전성
- 비용 최적화: 2단계 파이프라인(mini→full), 배치API, 샘플링

## 상세 문서 위치
`/workspace/spec-consumer-gpu-finetuning/research/10-lm-eval-benchmark-guide.md`
