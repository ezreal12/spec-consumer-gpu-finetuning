# Git Commit Strategy - 구조화된 커밋 계획

> **작성일:** 2026-03-05
> **목표:** 프로젝트 완성 후 모든 소스코드를 작업별·유형별로 세밀하게 커밋

---

## 📊 커밋 그룹 전략

### Group 1: 프로젝트 기본 설정 및 문서
**파일:**
- `.gitignore` ← 새로 작성
- `CLAUDE.md`
- `README.md`
- `spec.md`
- `plan.md`
- `.env.example`
- `settings.json`
- `Makefile`
- `docker-compose.yml`
- `requirements.txt`

**커밋 메시지:**
```
build: add project configuration files and documentation
- Add .gitignore for Python/ML project
- Add project specifications and planning docs
- Add build automation and container config
- Add dependencies and environment templates
```

---

### Group 2: 연구 자료 및 학습 문서
**파일:**
- `research/01-open-datasets.md`
- `research/02-finetuning-frameworks.md`
- `research/03-mlops-experiment-tracking.md`
- `research/04-evaluation-benchmarks.md`
- `research/05-serving-monitoring.md`
- `research/06-llmops-pipeline-automation.md`
- `research/07-qlora-lora-principles.md`
- `research/08-unsloth-practical-tutorial.md`
- `research/09-medical-finetuning-*.md` (2개)
- `research/10-lm-eval-*.md` (2개)
- `research/11-sft-dpo-grpo-*.md` (2개)
- `research/12-gguf-ollama-deployment.md`
- `research/13-mlflow-dvc-integration.md`
- `research/14-docker-*.md` (2개)
- `docs/plans/` (계획 문서들)

**커밋 메시지:**
```
docs: add research materials and implementation guides
- Add open datasets research
- Add finetuning frameworks comparison
- Add MLOps/experiment tracking guides
- Add evaluation and serving strategies
- Add domain-specific finetuning guides (medical)
- Add deployment guides (GGUF, Ollama, vLLM)
- Add planning documents
```

---

### Group 3: 데이터 처리 파이프라인
**파일:**
- `scripts/01_download_data.py`
- `scripts/02_prepare_data.py`
- `configs/` 중 관련 YAML 파일들

**커밋 메시지:**
```
feat: implement data download and preparation pipeline
- Add script to download datasets
- Add script to prepare and format data for training
- Add data configuration templates
```

---

### Group 4: SFT (Supervised Fine-Tuning) 학습
**파일:**
- `scripts/03_train_sft.py`
- `configs/train_sft.yaml`

**커밋 메시지:**
```
feat: implement SFT training pipeline
- Add SFT training script with Unsloth optimization
- Add training configuration for QLoRA/LoRA
- Support for chat templates and custom chat datasets
```

---

### Group 5: 평가 및 벤치마크
**파일:**
- `scripts/04_evaluate.py`
- `scripts/08_benchmark.py`
- `configs/eval.yaml`
- `experiments/compare_base_model.py`
- `experiments/compare_quant.py`
- `experiments/compare_rank.py`

**커밋 메시지:**
```
feat: add evaluation and benchmarking tools
- Add model evaluation scripts using lm-eval-harness
- Add benchmark comparison tools
- Support for quantization and rank comparison
- Add evaluation configuration
```

---

### Group 6: 모델 변환 및 배포 준비
**파일:**
- `scripts/05_convert_gguf.py`
- `scripts/06_serve_ollama.py`
- `configs/serve.yaml`

**커밋 메시지:**
```
feat: add model conversion and deployment scripts
- Add GGUF quantization conversion script
- Add Ollama integration for local deployment
- Add serving configuration
```

---

### Group 7: DPO (Direct Preference Optimization) 학습
**파일:**
- `scripts/07_train_dpo.py`
- `configs/train_dpo.yaml`

**커밋 메시지:**
```
feat: implement DPO training pipeline
- Add DPO training script with Unsloth
- Add DPO configuration
- Support for preference data format
```

---

### Group 8: 모니터링 및 Claude Code 설정
**파일:**
- `monitoring/` (Prometheus, Grafana 설정)
- `.claude/` (Claude Code 스킬 설정)
- `.serena/` (Serena 메모리 및 프로젝트 설정)

**커밋 메시지:**
```
chore: add monitoring and development configuration
- Add Prometheus monitoring configuration
- Add Grafana dashboards for GPU/training metrics
- Add Claude Code development skills
- Add Serena project memory and settings
```

---

## 🔄 실행 순서

1. **Group 1** (기본 설정) ← `.gitignore` 포함
2. **Group 2** (연구 문서)
3. **Group 3** (데이터 파이프라인)
4. **Group 4** (SFT 학습)
5. **Group 5** (평가)
6. **Group 6** (배포)
7. **Group 7** (DPO)
8. **Group 8** (모니터링/개발 설정)

---

## 📝 주의사항

- ✅ 모든 커밋은 conventional commit 형식 사용
- ✅ 각 커밋은 독립적으로 실행 가능
- ✅ 모델/데이터는 `.gitignore`에 의해 자동 제외
- ✅ MLflow 실행 로그도 자동 제외
