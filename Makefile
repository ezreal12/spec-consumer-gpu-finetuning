# ============================================================
# 소비자 GPU 파인튜닝 프로젝트 - Makefile
# ============================================================
# 이 파일은 프로젝트의 모든 작업을 쉽게 실행할 수 있도록
# 도와주는 "명령어 모음집"입니다.
#
# 사용법:
#   make help      - 사용 가능한 모든 명령어를 확인합니다
#   make setup     - 처음 프로젝트를 시작할 때 실행하세요
#   make all       - 전체 파이프라인을 한 번에 실행합니다
#
# 팁: 각 단계를 하나씩 실행하며 결과를 확인하는 것을 추천합니다!
# ============================================================

# --- 변수 정의 ---
# 파이썬 가상환경 경로 (이 폴더 안에 패키지가 설치됩니다)
VENV_DIR     := .venv
# 가상환경 안의 파이썬 실행 파일 경로
PYTHON       := $(VENV_DIR)/bin/python
# pip: 파이썬 패키지 설치 도구
PIP          := $(VENV_DIR)/bin/pip
# 설정 파일들이 모여있는 디렉토리
CONFIG_DIR   := configs
# 스크립트 파일들이 모여있는 디렉토리
SCRIPTS_DIR  := scripts
# 실험 스크립트 디렉토리
EXPERIMENTS_DIR := experiments

# --- 기본 타겟 ---
# make 명령어를 인자 없이 실행하면 help가 출력됩니다
.DEFAULT_GOAL := help

# --- PHONY 선언 ---
# .PHONY: 이 타겟들은 실제 파일이 아니라 "명령어 이름"이라는 뜻입니다
# (같은 이름의 파일이 있어도 항상 실행됩니다)
.PHONY: help setup download prepare train evaluate convert serve \
        train-dpo benchmark experiment-rank experiment-quant experiment-model \
        stack-up stack-down all clean

# ============================================================
# 도움말 (make help)
# ============================================================
# 모든 타겟과 설명을 보기 좋게 출력합니다
help:
	@echo ""
	@echo "============================================================"
	@echo " 소비자 GPU 파인튜닝 프로젝트 - 사용 가능한 명령어"
	@echo "============================================================"
	@echo ""
	@echo " [초기 설정]"
	@echo "   make setup             가상환경 생성 + 패키지 설치"
	@echo ""
	@echo " [메인 파이프라인] (순서대로 실행하세요)"
	@echo "   make download          1단계: 학습 데이터 다운로드"
	@echo "   make prepare           2단계: 데이터 전처리 및 변환"
	@echo "   make train             3단계: SFT 파인튜닝 실행"
	@echo "   make evaluate          4단계: 모델 성능 평가"
	@echo "   make convert           5단계: GGUF 포맷으로 변환"
	@echo "   make all               1~5단계 전체를 한 번에 실행"
	@echo ""
	@echo " [서빙 & 배포]"
	@echo "   make serve             Ollama로 모델 서빙 시작"
	@echo "   make stack-up          Docker Compose 서비스 시작"
	@echo "   make stack-down        Docker Compose 서비스 종료"
	@echo ""
	@echo " [확장 학습]"
	@echo "   make train-dpo         DPO (선호도 학습) 실행"
	@echo "   make benchmark         벤치마크 평가 실행"
	@echo ""
	@echo " [실험 비교]"
	@echo "   make experiment-rank   LoRA rank별 성능 비교 실험"
	@echo "   make experiment-quant  양자화 방식별 성능 비교 실험"
	@echo "   make experiment-model  베이스 모델별 성능 비교 실험"
	@echo ""
	@echo " [유틸리티]"
	@echo "   make clean             임시 파일 및 캐시 정리"
	@echo "   make help              이 도움말 표시"
	@echo ""
	@echo "============================================================"
	@echo " 처음이시라면: make setup → make all 순서로 실행하세요!"
	@echo "============================================================"
	@echo ""

# ============================================================
# 초기 설정
# ============================================================
# 파이썬 가상환경을 만들고, 필요한 패키지를 설치합니다
# 프로젝트를 처음 시작할 때 반드시 한 번 실행하세요!
setup:
	@echo "[설정] 파이썬 가상환경을 생성합니다..."
	python3 -m venv $(VENV_DIR)
	@echo "[설정] 필요한 패키지를 설치합니다 (시간이 좀 걸립니다)..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "[설정] 완료! 가상환경이 $(VENV_DIR) 에 생성되었습니다."

# ============================================================
# 메인 파이프라인 - 각 단계별 실행
# ============================================================

# 1단계: 학습 데이터를 HuggingFace 등에서 다운로드합니다
download:
	@echo "[1단계] 학습 데이터를 다운로드합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/01_download_data.py
	@echo "[1단계] 다운로드 완료!"

# 2단계: 다운로드한 데이터를 학습에 맞는 형태로 변환합니다
prepare:
	@echo "[2단계] 데이터를 전처리합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/02_prepare_data.py
	@echo "[2단계] 데이터 전처리 완료!"

# 3단계: SFT (Supervised Fine-Tuning) 파인튜닝을 실행합니다
# 이 단계가 가장 오래 걸립니다 (GPU 사양에 따라 수십 분~수 시간)
train:
	@echo "[3단계] SFT 파인튜닝을 시작합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/03_train_sft.py
	@echo "[3단계] 파인튜닝 완료!"

# 4단계: 학습된 모델의 성능을 평가합니다
evaluate:
	@echo "[4단계] 모델을 평가합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/04_evaluate.py
	@echo "[4단계] 평가 완료!"

# 5단계: 모델을 GGUF 포맷으로 변환합니다
# GGUF는 Ollama, llama.cpp 등에서 사용하는 경량 포맷입니다
convert:
	@echo "[5단계] GGUF 포맷으로 변환합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/05_convert_gguf.py
	@echo "[5단계] 변환 완료!"

# ============================================================
# 서빙 & 배포
# ============================================================

# 변환된 모델을 Ollama를 통해 로컬에서 서빙합니다
# Ollama가 미리 설치되어 있어야 합니다
serve:
	@echo "[서빙] Ollama로 모델을 서빙합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/06_serve_ollama.py
	@echo "[서빙] 서빙이 시작되었습니다!"

# Docker Compose로 전체 서비스 스택을 시작합니다
# (Ollama + Open-WebUI + Grafana 등)
stack-up:
	@echo "[스택] Docker Compose 서비스를 시작합니다..."
	docker compose up -d
	@echo "[스택] 모든 서비스가 시작되었습니다!"

# Docker Compose 서비스를 종료합니다
stack-down:
	@echo "[스택] Docker Compose 서비스를 종료합니다..."
	docker compose down
	@echo "[스택] 모든 서비스가 종료되었습니다."

# ============================================================
# 확장 학습
# ============================================================

# DPO (Direct Preference Optimization) 학습을 실행합니다
# SFT로 학습한 모델을 기반으로 선호도 최적화를 추가합니다
train-dpo:
	@echo "[확장] DPO 학습을 시작합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/07_train_dpo.py
	@echo "[확장] DPO 학습 완료!"

# 다양한 벤치마크로 모델 성능을 측정합니다
benchmark:
	@echo "[확장] 벤치마크를 실행합니다..."
	$(PYTHON) $(SCRIPTS_DIR)/08_benchmark.py
	@echo "[확장] 벤치마크 완료!"

# ============================================================
# 실험 비교 - 다양한 설정을 바꿔가며 결과를 비교합니다
# ============================================================

# LoRA rank(8, 16, 32, 64)에 따른 성능 차이를 비교합니다
experiment-rank:
	@echo "[실험] LoRA rank 비교 실험을 시작합니다..."
	$(PYTHON) $(EXPERIMENTS_DIR)/compare_rank.py
	@echo "[실험] rank 비교 실험 완료!"

# 양자화 방식(4bit, 8bit, 16bit)에 따른 성능 차이를 비교합니다
experiment-quant:
	@echo "[실험] 양자화 비교 실험을 시작합니다..."
	$(PYTHON) $(EXPERIMENTS_DIR)/compare_quant.py
	@echo "[실험] 양자화 비교 실험 완료!"

# 서로 다른 베이스 모델의 파인튜닝 결과를 비교합니다
experiment-model:
	@echo "[실험] 베이스 모델 비교 실험을 시작합니다..."
	$(PYTHON) $(EXPERIMENTS_DIR)/compare_base_model.py
	@echo "[실험] 베이스 모델 비교 실험 완료!"

# ============================================================
# 전체 파이프라인 (make all)
# ============================================================
# download → prepare → train → evaluate → convert 를 순차 실행합니다
# 처음부터 끝까지 한 번에 돌리고 싶을 때 사용하세요
all: download prepare train evaluate convert
	@echo ""
	@echo "============================================================"
	@echo " 전체 파이프라인이 완료되었습니다!"
	@echo " 결과물 확인: models/ 디렉토리"
	@echo "============================================================"

# ============================================================
# 정리 (make clean)
# ============================================================
# 임시 파일, 캐시, 체크포인트 등을 삭제합니다
# 주의: 학습 결과물(models/)은 삭제하지 않습니다
clean:
	@echo "[정리] 임시 파일을 삭제합니다..."
	# 파이썬 캐시 파일 삭제
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	# Jupyter 노트북 체크포인트 삭제
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	# 임시 파일 삭제
	rm -rf .tmp/ tmp/
	@echo "[정리] 완료! (models/ 디렉토리는 보존됩니다)"
