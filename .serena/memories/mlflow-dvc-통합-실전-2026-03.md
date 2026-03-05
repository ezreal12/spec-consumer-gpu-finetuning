# MLflow + DVC + Unsloth 실전 통합 리서치 결과

> 검색일: 2026-03-05
> 검색 도구: tavily MCP

## 검색 쿼리 목록
1. "MLflow local server setup SQLite backend store tutorial 2024 2025"
2. "HuggingFace Trainer MLflow integration report_to mlflow autolog custom metrics 2024 2025"
3. "MLflow model registry alias champion staging register model artifacts 2024 2025"
4. "DVC init add pipeline dvc.yaml dvc repro tutorial step by step 2024 2025"
5. "Unsloth fine-tuning MLflow logging LoRA adapter save artifact GGUF 2024 2025"
6. "DVC add data file tracking local remote setup NAS external HDD dvc checkout version switch"
7. "DVC params diff metrics diff compare experiments parameter tracking"
8. "mlflow log_artifact log_artifacts save custom files model directory Python example"

## 핵심 내용 요약

### MLflow 로컬 서버 설정
- 기본: `mlflow server --port 5000` (SQLite 자동 사용, sqlite:///mlflow.db)
- 명시적 SQLite: `mlflow server --port 5000 --backend-store-uri sqlite:///mlflow.db`
- 서버 없이: `MLFLOW_TRACKING_URI=sqlite:///mlruns.db` 환경변수 또는 `mlflow.set_tracking_uri()`
- 파일 기반 레거시: `--backend-store-uri ./mlruns` (권장하지 않음, KTLO 모드)
- 웹 UI: http://localhost:5000

### HuggingFace Trainer + MLflow
- `TrainingArguments(report_to="mlflow")` 한 줄로 자동 로깅 활성화
- MLflowCallback이 자동 연결됨
- 자동 기록 항목: loss, grad_norm, learning_rate, epoch, eval_loss 등
- 커스텀 메트릭: compute_metrics 함수에서 반환하는 dict가 자동 기록됨
- 수동 로깅: `mlflow.log_metrics()`, `mlflow.log_params()`, `mlflow.set_tags()`

### MLflow Model Registry
- 모델 등록: `mlflow.register_model(model_uri, name)` 또는 `log_model(registered_model_name=...)`
- 별칭(Alias): `client.set_registered_model_alias(name, alias, version)`
  - 예: @champion, @staging, @dev
  - 모델 로드: `models:/{model_name}@champion`
- 태그: `client.set_model_version_tag(name, version, key, value)`
- 버전 조회: `client.search_model_versions(f"name='{name}'")`
- 별칭 재할당으로 프로덕션 코드 변경 없이 모델 교체 가능

### MLflow 아티팩트
- `mlflow.log_artifact(local_path, artifact_path)` - 단일 파일
- `mlflow.log_artifacts(local_dir, artifact_path)` - 디렉토리 전체
- LoRA 어댑터: model.save_pretrained() → mlflow.log_artifacts()
- GGUF: model.save_pretrained_gguf() → mlflow.log_artifacts()

### DVC 설정
- 초기화: `git init && dvc init && git add .dvc && git commit`
- 데이터 추적: `dvc add data/train.jsonl` → .dvc 포인터 파일 생성 + .gitignore 업데이트
- 로컬 리모트: `dvc remote add -d myremote /mnt/external-hdd/dvc-storage`
- NAS SSH: `dvc remote add -d nas ssh://user@server/path`
- 데이터 버전 전환: `git checkout <tag> -- data/train.jsonl.dvc && dvc checkout`
- 데이터 백업: `dvc push` / 복원: `dvc pull`

### DVC 파이프라인
- `dvc.yaml`: stages 정의 (cmd, deps, params, outs, metrics)
- `dvc stage add -n <name> -d <deps> -o <outs> -p <params> <command>`
- `dvc repro`: 변경된 스테이지만 자동 재실행
- `dvc.lock`: 실행 상태 기록 (해시값)
- `dvc params diff`: 파라미터 변경 비교
- `dvc metrics diff`: 메트릭 변경 비교
- `dvc exp show`: 모든 실험 테이블 표시
- `dvc exp diff`: 두 실험 비교

### Unsloth 관련
- LoRA 어댑터 저장: `model.save_pretrained(dir)` + `tokenizer.save_pretrained(dir)`
- GGUF 저장: `model.save_pretrained_gguf(dir, tokenizer, quantization_method="q4_k_m")`
- Unsloth는 HuggingFace SFTTrainer 사용하므로 report_to="mlflow"와 호환

## 주요 출처 URL
- https://mlflow.org/docs/latest/self-hosting/
- https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/
- https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/
- https://mlflow.org/docs/latest/ml/model-registry/workflow/
- https://mlflow.org/docs/latest/ml/model-registry/
- https://mlflow.org/docs/latest/ml/deep-learning/transformers/
- https://mlflow.org/docs/latest/python_api/mlflow.html
- https://mlflow.org/docs/latest/ml/deep-learning/transformers/tutorials/fine-tuning/transformers-peft/
- https://huggingface.co/docs/transformers/en/main_classes/trainer
- https://unsloth.ai/docs/get-started/fine-tuning-llms-guide
- https://doc.dvc.org/start/data-pipelines/data-pipelines
- https://doc.dvc.org/command-reference/repro
- https://doc.dvc.org/command-reference/params/diff
- https://doc.dvc.org/command-reference/exp/diff
- https://doc.dvc.org/command-reference/remote/add
