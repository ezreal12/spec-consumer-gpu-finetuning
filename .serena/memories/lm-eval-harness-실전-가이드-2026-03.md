# lm-evaluation-harness 실전 실행 가이드 조사 결과

> 검색일: 2026-03-05
> 검색 도구: tavily MCP

## 검색 쿼리 목록
1. "lm-evaluation-harness v0.4.9 medqa pubmedqa medmcqa exact command line examples 2025 2026"
2. "lm-evaluation-harness PEFT LoRA adapter evaluation --model_args peft= quantization 4bit example"
3. "lm-evaluation-harness custom task YAML format example 2025 custom benchmark"
4. "lm-evaluation-harness KMMLU Korean benchmark execution command 2025"
5. "lm-evaluation-harness results JSON output format structure interpretation example"
6. "lm-evaluation-harness 2025 December CLI refactor subcommands lm-eval run lm-eval ls new syntax"
7. "lm-evaluation-harness compare two models results python script visualization matplotlib benchmark comparison"

## 핵심 요약

### 1. 최신 버전 변경사항 (v0.4.9.2, 2025.12)
- CLI가 서브커맨드 방식으로 리팩토링: `lm-eval run`, `lm-eval ls tasks`, `lm-eval validate`
- 기존 방식 하위 호환됨: `lm-eval --model hf --tasks hellaswag`
- YAML 설정 파일 지원: `lm-eval run --config my_config.yaml`
- 기본 패키지에서 transformers/torch 제거 → `pip install "lm_eval[hf]"` 등 백엔드별 설치 필요
- Python 3.10+ 요구

### 2. 의료 벤치마크 태스크
- `medqa_4options`: USMLE 스타일 4지선다, ~1,273문제, GPT-4 86%
- `pubmedqa`: 생의학 논문 초록 기반 yes/no/maybe
- `medmcqa`: 인도 의학 입시 기반 187K+ 4지선다
- `kormedmcqa`: 한국어 의료 MCQ (v2.0, lm-eval 공식 지원)

### 3. PEFT/LoRA 평가
- `--model_args pretrained=BASE,peft=LORA_PATH` 형식으로 어댑터 로드
- 4bit 양자화: `load_in_4bit=True` 추가
- GPTQ 모델에서 LoRA 시 ExLlama 비활성화 필요할 수 있음
- 학습 시와 동일한 양자화 설정 사용 권장

### 4. 한국어 벤치마크 (v0.4.9.2 공식 지원)
- `kmmlu`: 한국어 MMLU (57과목 객관식)
- `kmmlu_direct`: KMMLU 다른 포맷
- `click`: CLIcK 한국어 벤치마크
- `kormedmcqa`: 한국어 의료 MCQ
- `kbl_2025`: KBL 2025
- `hrm8k`: 한국어/영어 수학
- Ko-ARC, Ko-HellaSwag는 공식 태스크 목록에 없을 수 있음 → 커스텀 YAML 또는 별도 리포 참고

### 5. 커스텀 태스크 YAML
- YAML 파일로 태스크 정의: task, dataset_path, doc_to_text, doc_to_target, metric_list
- `--include_path`로 커스텀 태스크 디렉토리 지정
- `process_docs: !function utils.process_docs`로 Python 전처리 함수 연동
- 로컬 JSONL: `dataset_path: json`, `dataset_kwargs: data_files: /path/to/file.jsonl`

### 6. 결과 JSON 구조
- `results/{모델명}/results_{timestamp}.json`
- 주요 키: `results.{task}.acc,none`, `acc_norm,none`, `acc_stderr,none`
- `--log_samples`로 개별 샘플 로그 저장 (JSONL)

### 7. 배치 크기 최적화
- `--batch_size auto`: GPU 메모리에 맞게 자동 조절
- `--batch_size auto:4`: 4번 재계산하며 최적화
- 8GB GPU: 7B 모델은 load_in_4bit=True 필수

## 출처 URL
- https://github.com/EleutherAI/lm-evaluation-harness
- https://github.com/EleutherAI/lm-evaluation-harness/releases
- https://slyracoon23.github.io/blog/posts/2025-03-21_eleutherai-evaluation-methods.html
- https://huggingface.co/blog/Neo111x/integrating-benchmarks-into-lm-evaluation-harness
- https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md
- https://trustyai.org/docs/main/lm-eval-tutorial
- https://learn.arm.com/learning-paths/servers-and-cloud-computing/vllm-acceleration/4-accuracy-benchmarking/
- https://arxiv.org/html/2507.08924v2
- https://github.com/daekeun-ml/evaluate-llm-on-korean-dataset
