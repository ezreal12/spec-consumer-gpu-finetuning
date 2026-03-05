# MLflow + DVC 실전 통합 가이드 - 핵심 요약

> 검색일: 2026-03-05
> 검색 쿼리: MLflow setup, autologging, Model Registry, DVC pipeline, MLflow+DVC integration, LLM fine-tuning tracking, GPU metrics

## 핵심 내용 요약

### 1. MLflow 설치 및 서버 설정
- `pip install mlflow psycopg2 boto3`
- 로컬: `mlflow server --port 5000`
- Docker 프로덕션: PostgreSQL(메타데이터) + MinIO/S3(아티팩트) 구성
- docker-compose로 postgres + minio + mlflow 3개 컨테이너 구성

### 2. MLflow 핵심 API
- `mlflow.set_tracking_uri()`, `mlflow.set_experiment()`
- `mlflow.log_param()`, `mlflow.log_params()`, `mlflow.log_metric()`, `mlflow.log_metrics()`
- `mlflow.log_artifact()`, `mlflow.log_artifacts()`
- Autologging: `mlflow.pytorch.autolog()`, `mlflow.transformers.autolog()`
  - PyTorch autolog은 Lightning만 지원, 바닐라 PyTorch는 수동 로깅 필요

### 3. Model Registry
- 등록: `mlflow.register_model(model_uri, name)` 또는 `log_model(registered_model_name=...)`
- 레거시: Stage 기반 (None -> Staging -> Production -> Archived)
- 권장(2.x+): Alias 기반 (`@champion`, `@challenger`)
- 환경 분리: `dev.team.model`, `staging.team.model`, `prod.team.model`
- 서빙: `mlflow models serve -m "models:/ModelName@champion" --port 8000`

### 4. DVC 핵심 명령어
- `pip install dvc`, `pip install "dvc[s3]"`
- `dvc init`, `dvc add`, `dvc push`, `dvc pull`, `dvc checkout`
- 리모트: `dvc remote add -d name s3://bucket/path`
- 파이프라인: `dvc.yaml` + `params.yaml` -> `dvc repro`
- 메트릭: `dvc metrics show`, `dvc metrics diff`, `dvc plots show`
- 실험: `dvc exp run --set-param key=value`, `dvc exp show`

### 5. MLflow + DVC 통합 핵심
- DVC = 데이터/모델 파일 버전 관리, MLflow = 실험 추적/모델 레지스트리, Git = 코드
- 통합 방법: Git commit hash + DVC data hash를 MLflow 파라미터로 기록
- 재현: MLflow에서 git_commit 확인 -> git checkout -> dvc checkout -> dvc pull -> 재실행
- DVC 파이프라인(dvc.yaml) 내에서 MLflow 로깅 수행

### 6. LLM 파인튜닝 특화
- 체크포인트: best/final만 DVC 추적, .dvcignore로 중간 체크포인트 제외
- LoRA 어댑터: 수 MB~수백 MB로 작아 MLflow 아티팩트 + DVC 추적 병행
- GPU 메트릭: `mlflow.enable_system_metrics_logging()` 또는 `MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=true`
  - GPU 메모리, 활용률, 전력, 온도 자동 수집
  - 샘플링 간격: `set_system_metrics_sampling_interval(초)`
  - 분산학습: `set_system_metrics_node_id("node-0")`
- Transformers autolog: LoraConfig의 r, alpha, quant_type 등 수백 개 파라미터 자동 기록

## 주요 출처 URL
- https://mlflow.org/docs/latest/ml/tracking/quickstart/
- https://mlflow.org/docs/latest/ml/tracking/autolog/
- https://mlflow.org/docs/latest/ml/model-registry/
- https://mlflow.org/docs/latest/python_api/mlflow.system_metrics.html
- https://mlflow.org/docs/latest/ml/deep-learning/transformers/tutorials/fine-tuning/transformers-peft/
- https://doc.dvc.org/user-guide
- https://doc.dvc.org/start
- https://apxml.com/courses/data-versioning-experiment-tracking/chapter-4-integrating-dvc-mlflow/connecting-data-versions-experiments
- https://violincoding.substack.com/p/production-ready-mlflow-setup-in-your-local-machine
- https://www.databricks.com/blog/efficient-fine-tuning-lora-guide-llms
- https://www.thirstysprout.com/post/mlops-best-practices
