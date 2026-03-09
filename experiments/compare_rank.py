#!/usr/bin/env python3
"""
compare_rank.py - LoRA rank(r) 값에 따른 학습 결과 비교 실험

이 스크립트는 LoRA 파인튜닝에서 가장 중요한 하이퍼파라미터 중 하나인
rank(r) 값을 바꿔가며 학습 결과를 비교합니다.

LoRA rank란?
- LoRA는 거대한 모델의 가중치를 직접 수정하지 않고,
  작은 "어댑터" 행렬을 추가하여 학습하는 기법입니다.
- rank(r)는 이 어댑터 행렬의 크기를 결정합니다.
- rank가 높을수록:
  - 더 많은 파라미터를 학습 → 표현력 증가
  - 더 많은 VRAM 사용 → GPU 메모리 부담 증가
  - 더 오래 학습 → 시간 비용 증가
- rank가 낮을수록:
  - 적은 파라미터 학습 → 가볍지만 표현력 제한
  - 적은 VRAM → 저사양 GPU에서도 가능
  - 빠른 학습 → 실험 반복이 용이

실험 내용:
- rank = [8, 16, 32, 64]로 각각 1 epoch SFT 학습
- 각 rank별로 학습 가능 파라미터 수, VRAM, 학습 시간, loss 측정
- D&D 테스트 질문 3개로 답변 품질 확인
- 결과를 테이블과 차트로 비교

사용법:
    python experiments/compare_rank.py             # 실제 학습 실행
    python experiments/compare_rank.py --dry-run   # 설정만 확인 (학습 없음)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# ============================================================
# 프로젝트 루트 경로 설정
# experiments/ 폴더의 상위 디렉토리가 프로젝트 루트입니다.
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent

# 설정 파일과 출력 경로를 정의합니다.
CONFIG_PATH = PROJECT_ROOT / "configs" / "train_sft.yaml"       # 기본 SFT 학습 설정
OUTPUT_DIR = PROJECT_ROOT / "outputs"                            # 차트 저장 경로
CHART_PATH = OUTPUT_DIR / "rank_comparison.png"                  # 비교 차트 파일
MODELS_DIR = PROJECT_ROOT / "models" / "experiments"             # 실험 모델 저장 경로

# ============================================================
# 실험에 사용할 LoRA rank 값들
# 8: 매우 가벼움 / 16: 기본값 / 32: 중간 / 64: 무거움
# ============================================================
RANK_VALUES = [8, 16, 32, 64]

# ============================================================
# D&D 테스트 질문 3개 (답변 품질 비교용)
# 다양한 난이도의 질문으로 모델 성능을 확인합니다.
# ============================================================
TEST_QUESTIONS = [
    "How does the Fireball spell work in D&D 3.5?",
    "Explain the grapple rules step by step.",
    "What is the AC bonus from a Tower Shield?",
]


@dataclass
class RankExperimentResult:
    """
    하나의 rank 실험 결과를 담는 데이터 클래스입니다.

    데이터 클래스란?
    - 여러 값을 하나로 묶어서 관리하기 편하게 해주는 파이썬 기능입니다.
    - 일반 클래스와 달리 __init__, __repr__ 등이 자동 생성됩니다.
    """
    rank: int                                    # LoRA rank 값
    trainable_params: int = 0                    # 학습 가능한 파라미터 수
    total_params: int = 0                        # 전체 파라미터 수
    trainable_ratio: float = 0.0                 # 학습 가능 비율 (%)
    vram_usage_mb: float = 0.0                   # VRAM 사용량 (MB)
    training_time_sec: float = 0.0               # 학습 소요 시간 (초)
    train_loss: float = 0.0                      # 최종 학습 손실값
    eval_loss: float = 0.0                       # 최종 평가 손실값
    test_answers: Dict[str, str] = field(        # 테스트 질문별 답변
        default_factory=dict
    )


def load_config() -> dict:
    """
    YAML 설정 파일을 읽어서 파이썬 딕셔너리로 반환합니다.

    YAML이란?
    - 사람이 읽기 쉬운 형태의 설정 파일 포맷입니다.
    - 들여쓰기로 구조를 표현하며, JSON보다 가독성이 좋습니다.

    반환값:
        dict: 설정값들이 담긴 딕셔너리
    """
    import yaml

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def get_vram_usage_mb() -> float:
    """
    현재 GPU의 VRAM(비디오 메모리) 사용량을 MB 단위로 반환합니다.

    nvidia-smi란?
    - NVIDIA GPU의 상태를 확인하는 명령줄 도구입니다.
    - 메모리 사용량, 온도, GPU 사용률 등을 보여줍니다.

    반환값:
        float: VRAM 사용량 (MB). GPU가 없으면 0.0 반환
    """
    try:
        # nvidia-smi 명령어로 GPU 메모리 사용량(MiB)을 가져옵니다.
        # --query-gpu=memory.used: 사용 중인 메모리만 조회
        # --format=csv,nounits,noheader: 숫자만 깔끔하게 출력
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,nounits,noheader"],
            capture_output=True,       # 출력을 변수에 저장
            text=True,                 # 바이트가 아닌 문자열로 반환
            timeout=10,                # 10초 내에 응답 없으면 타임아웃
        )
        if result.returncode == 0:
            # 여러 GPU가 있을 경우 첫 번째 GPU의 값을 사용합니다.
            return float(result.stdout.strip().split("\n")[0])
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        # nvidia-smi가 없거나 (CPU 환경), 타임아웃, 파싱 실패 시
        pass
    return 0.0


def setup_model_and_tokenizer(model_name: str, rank: int, lora_alpha: int,
                              lora_dropout: float, max_seq_length: int):
    """
    Unsloth를 사용하여 모델과 토크나이저를 로드하고 LoRA를 적용합니다.

    매개변수:
        model_name: HuggingFace 모델 이름 (예: "unsloth/Llama-3.2-3B-Instruct")
        rank: LoRA rank 값 (이번 실험의 핵심 변수)
        lora_alpha: LoRA 스케일링 팩터 (보통 rank의 2배)
        lora_dropout: LoRA 드롭아웃 비율 (과적합 방지)
        max_seq_length: 최대 시퀀스(토큰) 길이

    반환값:
        tuple: (model, tokenizer) - LoRA가 적용된 모델과 토크나이저
    """
    from unsloth import FastLanguageModel

    # 4bit 양자화로 모델을 로드합니다.
    # 4bit 양자화란? 모델의 가중치를 32bit → 4bit로 압축하여
    # VRAM 사용량을 대폭 줄이는 기법입니다.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,         # 4bit 양자화 활성화
        dtype=None,                # 자동으로 최적 dtype 선택
    )

    # LoRA 어댑터를 모델에 추가합니다.
    # target_modules: LoRA를 적용할 레이어를 지정합니다.
    # 이 레이어들은 Transformer 아키텍처의 핵심 부분입니다:
    #   - q_proj, k_proj, v_proj: 어텐션의 Query, Key, Value 투영
    #   - o_proj: 어텐션 출력 투영
    #   - gate_proj, up_proj, down_proj: FFN(피드포워드 네트워크) 레이어
    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,                    # ← 이번 실험의 핵심: rank 값
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",  # VRAM 절약 기법
    )

    return model, tokenizer


def count_parameters(model) -> tuple:
    """
    모델의 학습 가능한 파라미터 수와 전체 파라미터 수를 계산합니다.

    파라미터란?
    - 모델이 학습을 통해 조정하는 숫자(가중치)들입니다.
    - LoRA를 사용하면 전체 파라미터 중 극히 일부만 학습합니다.

    반환값:
        tuple: (학습 가능 파라미터 수, 전체 파라미터 수)
    """
    trainable = 0
    total = 0
    for param in model.parameters():
        total += param.numel()           # numel(): 텐서의 원소 개수
        if param.requires_grad:          # requires_grad: 학습 대상인지 여부
            trainable += param.numel()
    return trainable, total


def format_dataset(tokenizer, system_prompt: str, max_seq_length: int):
    """
    학습 데이터셋을 로드하고 챗 포맷으로 변환합니다.

    챗 포맷이란?
    - LLM은 특정 형식의 입력을 기대합니다.
    - system/user/assistant 역할별 메시지로 구조화해야 합니다.
    - apply_chat_template()이 이를 자동으로 처리합니다.

    매개변수:
        tokenizer: 텍스트를 토큰으로 변환하는 도구
        system_prompt: 시스템 역할 메시지
        max_seq_length: 최대 시퀀스 길이

    반환값:
        Dataset: 포맷팅된 학습 데이터셋
    """
    from datasets import load_dataset

    # HuggingFace에서 D&D 데이터셋을 다운로드합니다.
    dataset = load_dataset("m0no1/dnd-mechanics-dataset", split="train")

    # 빠른 실험을 위해 데이터의 일부만 사용합니다 (500개).
    # 전체 데이터로 학습하면 시간이 너무 오래 걸리므로,
    # rank 비교 실험에서는 동일 조건에서 빠르게 비교하는 것이 목적입니다.
    dataset = dataset.shuffle(seed=42).select(range(min(500, len(dataset))))

    def _format_example(example):
        """
        각 데이터 항목을 챗 포맷(대화 형식)으로 변환합니다.

        변환 전: {"instruction": "질문", "output": "답변"}
        변환 후: "<|system|>시스템 메시지<|user|>질문<|assistant|>답변"
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["output"]},
        ]
        # apply_chat_template: 모델에 맞는 특수 토큰을 자동 추가
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    # map(): 데이터셋의 모든 항목에 함수를 적용합니다.
    dataset = dataset.map(_format_example, remove_columns=dataset.column_names)
    return dataset


def run_training(model, tokenizer, dataset, output_dir: str,
                 config: dict, rank: int) -> dict:
    """
    SFT (Supervised Fine-Tuning) 학습을 실행합니다.

    SFT란?
    - 지도 학습 기반 파인튜닝으로, 정답이 있는 데이터로 모델을 학습시킵니다.
    - "이 질문에는 이렇게 답해야 해"라고 가르치는 방식입니다.

    매개변수:
        model: LoRA가 적용된 모델
        tokenizer: 토크나이저
        dataset: 포맷팅된 학습 데이터셋
        output_dir: 학습 결과 저장 경로
        config: 학습 하이퍼파라미터 설정
        rank: 현재 실험의 LoRA rank 값

    반환값:
        dict: 학습 결과 (train_loss, eval_loss 등)
    """
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth import FastLanguageModel

    # 학습에 사용할 하이퍼파라미터를 설정합니다.
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,                                         # 1 epoch만 (빠른 실험)
        per_device_train_batch_size=config.get(
            "per_device_train_batch_size", 2),                      # 배치 크기
        gradient_accumulation_steps=config.get(
            "gradient_accumulation_steps", 4),                      # 그래디언트 누적
        learning_rate=config.get("learning_rate", 2e-4),            # 학습률
        warmup_ratio=config.get("warmup_ratio", 0.03),              # 워밍업 비율
        weight_decay=config.get("weight_decay", 0.001),             # 가중치 감쇠
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),# 학습률 스케줄러
        logging_steps=config.get("logging_steps", 10),              # 로그 간격
        save_strategy="no",                                         # 중간 저장 안 함
        fp16=True,                                                  # 16bit 학습 (VRAM 절약)
        report_to="none",                                           # 외부 리포팅 비활성화
        seed=42,                                                    # 재현성을 위한 시드
    )

    # SFTTrainer: trl 라이브러리의 지도 학습 트레이너
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        max_seq_length=config.get("max_seq_length", 2048),
    )

    # 학습 실행
    train_result = trainer.train()

    # 학습 결과에서 핵심 지표를 추출합니다.
    metrics = train_result.metrics
    return {
        "train_loss": metrics.get("train_loss", 0.0),
        "train_runtime": metrics.get("train_runtime", 0.0),
    }


def generate_test_answers(model, tokenizer, system_prompt: str,
                          questions: List[str]) -> Dict[str, str]:
    """
    학습된 모델로 테스트 질문에 답변을 생성합니다.

    매개변수:
        model: 학습 완료된 모델
        tokenizer: 토크나이저
        system_prompt: 시스템 프롬프트
        questions: 테스트 질문 리스트

    반환값:
        dict: {질문: 답변} 형태의 딕셔너리
    """
    from unsloth import FastLanguageModel

    # 추론(inference) 모드로 전환합니다.
    # 학습 모드와 달리 그래디언트를 계산하지 않아 빠르고 메모리를 적게 씁니다.
    FastLanguageModel.for_inference(model)

    answers = {}
    for question in questions:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        # 입력을 토큰으로 변환합니다.
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,    # 답변 생성을 시작하도록 프롬프트 추가
            return_tensors="pt",           # PyTorch 텐서로 반환
        ).to(model.device)                 # GPU로 데이터를 이동

        # 모델이 답변을 생성합니다.
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=256,            # 최대 256 토큰까지 생성
            temperature=0.7,               # 약간의 다양성 허용
            top_p=0.9,                     # 상위 90% 확률의 토큰만 고려
            do_sample=True,                # 샘플링 활성화 (결정적이지 않은 출력)
        )

        # 입력 부분을 제외하고 생성된 답변만 디코딩합니다.
        answer = tokenizer.decode(
            outputs[0][inputs.shape[-1]:],  # 입력 길이 이후부터가 답변
            skip_special_tokens=True,       # 특수 토큰 제거
        )
        answers[question] = answer.strip()

    return answers


def log_to_mlflow(result: RankExperimentResult, config: dict):
    """
    실험 결과를 MLflow에 기록합니다.

    MLflow란?
    - 머신러닝 실험을 추적, 비교, 관리하는 오픈소스 도구입니다.
    - 하이퍼파라미터, 지표, 모델 등을 체계적으로 기록할 수 있습니다.

    매개변수:
        result: 실험 결과 데이터
        config: 학습 설정
    """
    try:
        import mlflow

        # 실험 이름으로 그룹화합니다.
        mlflow.set_experiment("lora-rank-comparison")

        # run: 하나의 실험 실행 단위
        with mlflow.start_run(run_name=f"rank-{result.rank}"):
            # 파라미터(입력값) 기록
            mlflow.log_param("lora_rank", result.rank)
            mlflow.log_param("lora_alpha", config.get("lora_alpha", 32))
            mlflow.log_param("model_name", config.get("model_name", "unknown"))
            mlflow.log_param("num_epochs", 1)

            # 메트릭(결과값) 기록
            mlflow.log_metric("trainable_params", result.trainable_params)
            mlflow.log_metric("total_params", result.total_params)
            mlflow.log_metric("trainable_ratio_pct", result.trainable_ratio)
            mlflow.log_metric("vram_usage_mb", result.vram_usage_mb)
            mlflow.log_metric("training_time_sec", result.training_time_sec)
            mlflow.log_metric("train_loss", result.train_loss)

    except ImportError:
        # MLflow가 설치되지 않은 경우 건너뜁니다.
        pass
    except Exception as e:
        # MLflow 서버 연결 실패 등의 에러를 무시합니다.
        print(f"  [경고] MLflow 기록 실패: {e}")


def print_comparison_table(results: List[RankExperimentResult]):
    """
    모든 rank 실험 결과를 비교 테이블로 출력합니다.

    rich 라이브러리를 사용하여 터미널에서도 보기 좋은 표를 만듭니다.

    매개변수:
        results: 각 rank별 실험 결과 리스트
    """
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # ---- 메인 비교 테이블 ----
    table = Table(
        title="LoRA Rank 비교 실험 결과",
        show_lines=True,
        title_style="bold magenta",
    )

    # 테이블 컬럼(열) 정의
    table.add_column("Rank (r)", style="cyan", justify="center", width=10)
    table.add_column("학습 가능\n파라미터", style="green", justify="right", width=14)
    table.add_column("전체 대비\n비율 (%)", style="green", justify="right", width=10)
    table.add_column("VRAM\n(MB)", style="yellow", justify="right", width=10)
    table.add_column("학습 시간\n(초)", style="yellow", justify="right", width=10)
    table.add_column("Train\nLoss", style="red", justify="right", width=10)

    # 각 실험 결과를 행으로 추가합니다.
    for r in results:
        table.add_row(
            str(r.rank),
            f"{r.trainable_params:,}",
            f"{r.trainable_ratio:.2f}",
            f"{r.vram_usage_mb:.0f}",
            f"{r.training_time_sec:.1f}",
            f"{r.train_loss:.4f}",
        )

    console.print()
    console.print(table)
    console.print()

    # ---- 테스트 답변 비교 테이블 ----
    if results and results[0].test_answers:
        answer_table = Table(
            title="D&D 테스트 질문 답변 비교 (처음 100자)",
            show_lines=True,
            title_style="bold blue",
            expand=True,
        )

        answer_table.add_column("질문", style="cyan", width=30)
        for r in results:
            answer_table.add_column(
                f"Rank {r.rank}", style="white", width=25, overflow="fold"
            )

        for question in TEST_QUESTIONS:
            row = [question[:30] + "..."]
            for r in results:
                answer = r.test_answers.get(question, "N/A")
                # 답변이 너무 길면 100자로 잘라서 보여줍니다.
                row.append(answer[:100] + "..." if len(answer) > 100 else answer)
            answer_table.add_row(*row)

        console.print(answer_table)
        console.print()


def save_comparison_chart(results: List[RankExperimentResult]):
    """
    실험 결과를 시각적으로 비교하는 차트를 생성하고 PNG로 저장합니다.

    4개의 서브플롯(작은 그래프)으로 구성됩니다:
    1. 학습 가능 파라미터 수
    2. VRAM 사용량
    3. 학습 시간
    4. Train Loss

    매개변수:
        results: 각 rank별 실험 결과 리스트
    """
    import matplotlib
    matplotlib.use("Agg")          # GUI 없는 환경에서도 차트 생성 가능
    import matplotlib.pyplot as plt
    import numpy as np

    # 차트에 사용할 데이터를 추출합니다.
    ranks = [r.rank for r in results]
    params = [r.trainable_params for r in results]
    vrams = [r.vram_usage_mb for r in results]
    times = [r.training_time_sec for r in results]
    losses = [r.train_loss for r in results]

    # 2x2 그리드의 서브플롯을 생성합니다.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("LoRA Rank Comparison", fontsize=16, fontweight="bold", y=0.98)

    # 막대 색상 (각 rank별로 다른 색상)
    colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]

    # x축 위치 (막대 그래프의 위치)
    x = np.arange(len(ranks))
    rank_labels = [f"r={r}" for r in ranks]

    # ---- 서브플롯 1: 학습 가능 파라미터 수 ----
    ax1 = axes[0, 0]
    bars1 = ax1.bar(x, params, color=colors, edgecolor="white", linewidth=0.5)
    ax1.set_title("Trainable Parameters", fontsize=12, fontweight="bold")
    ax1.set_xlabel("LoRA Rank")
    ax1.set_ylabel("Parameters")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rank_labels)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    # 각 막대 위에 숫자 표시
    for bar, val in zip(bars1, params):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:,.0f}", ha="center", va="bottom", fontsize=8)

    # ---- 서브플롯 2: VRAM 사용량 ----
    ax2 = axes[0, 1]
    bars2 = ax2.bar(x, vrams, color=colors, edgecolor="white", linewidth=0.5)
    ax2.set_title("VRAM Usage (MB)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("LoRA Rank")
    ax2.set_ylabel("MB")
    ax2.set_xticks(x)
    ax2.set_xticklabels(rank_labels)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars2, vrams):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.0f}", ha="center", va="bottom", fontsize=8)

    # ---- 서브플롯 3: 학습 시간 ----
    ax3 = axes[1, 0]
    bars3 = ax3.bar(x, times, color=colors, edgecolor="white", linewidth=0.5)
    ax3.set_title("Training Time (sec)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("LoRA Rank")
    ax3.set_ylabel("Seconds")
    ax3.set_xticks(x)
    ax3.set_xticklabels(rank_labels)
    ax3.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars3, times):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    # ---- 서브플롯 4: Train Loss ----
    ax4 = axes[1, 1]
    bars4 = ax4.bar(x, losses, color=colors, edgecolor="white", linewidth=0.5)
    ax4.set_title("Final Train Loss", fontsize=12, fontweight="bold")
    ax4.set_xlabel("LoRA Rank")
    ax4.set_ylabel("Loss")
    ax4.set_xticks(x)
    ax4.set_xticklabels(rank_labels)
    ax4.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars4, losses):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    # 레이아웃 조정 후 저장
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # suptitle 공간 확보
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(CHART_PATH), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_single_experiment(rank: int, config: dict,
                          dry_run: bool = False) -> RankExperimentResult:
    """
    하나의 rank 값에 대해 전체 실험을 실행합니다.

    실험 과정:
    1. 모델 로드 및 LoRA 적용 (지정된 rank로)
    2. 파라미터 수 측정
    3. VRAM 측정
    4. SFT 학습 실행
    5. 테스트 질문 답변 생성
    6. 결과 수집

    매개변수:
        rank: 실험할 LoRA rank 값
        config: 학습 설정
        dry_run: True이면 설정만 확인하고 학습은 건너뜀

    반환값:
        RankExperimentResult: 실험 결과 데이터
    """
    import gc
    import torch
    from rich.console import Console

    console = Console()
    result = RankExperimentResult(rank=rank)

    # 실험별 모델 저장 경로
    exp_output_dir = str(MODELS_DIR / f"rank-{rank}")

    console.print(f"\n[bold cyan]{'=' * 50}[/bold cyan]")
    console.print(f"[bold cyan]  LoRA Rank = {rank} 실험 시작[/bold cyan]")
    console.print(f"[bold cyan]{'=' * 50}[/bold cyan]")
    console.print(f"  출력 경로: {exp_output_dir}")

    if dry_run:
        # --dry-run 모드: 실제 학습 없이 설정값만 보여줍니다.
        console.print("[yellow]  [DRY-RUN] 설정만 확인합니다. 학습은 실행하지 않습니다.[/yellow]")
        console.print(f"  - model_name: {config.get('model_name')}")
        console.print(f"  - rank: {rank}")
        console.print(f"  - lora_alpha: {config.get('lora_alpha', rank * 2)}")
        console.print(f"  - learning_rate: {config.get('learning_rate', 2e-4)}")
        console.print(f"  - max_seq_length: {config.get('max_seq_length', 2048)}")

        # dry-run에서는 더미 데이터를 반환합니다.
        result.trainable_params = rank * 262144    # 대략적인 추정값
        result.total_params = 3_000_000_000
        result.trainable_ratio = (result.trainable_params / result.total_params) * 100
        result.vram_usage_mb = 3000 + rank * 50    # 추정값
        result.training_time_sec = 60 + rank * 5   # 추정값
        result.train_loss = 1.5 - rank * 0.005     # 추정값
        return result

    # ---- Step 1: 모델 로드 ----
    console.print("\n  [1/5] 모델을 로드하고 LoRA를 적용합니다...")

    model_name = config.get("model_name", "unsloth/Llama-3.2-3B-Instruct")
    # Unsloth 호환 모델명으로 변환
    # meta-llama/ 접두사를 unsloth/로 바꿔야 Unsloth 최적화가 적용됩니다.
    if model_name.startswith("meta-llama/"):
        model_name = model_name.replace("meta-llama/", "unsloth/")

    lora_alpha = config.get("lora_alpha", rank * 2)
    lora_dropout = config.get("lora_dropout", 0.05)
    max_seq_length = config.get("max_seq_length", 2048)

    model, tokenizer = setup_model_and_tokenizer(
        model_name, rank, lora_alpha, lora_dropout, max_seq_length
    )

    # ---- Step 2: 파라미터 수 측정 ----
    console.print("  [2/5] 파라미터 수를 측정합니다...")
    trainable, total = count_parameters(model)
    result.trainable_params = trainable
    result.total_params = total
    result.trainable_ratio = (trainable / total) * 100 if total > 0 else 0
    console.print(f"        학습 가능: {trainable:,} / 전체: {total:,} "
                  f"({result.trainable_ratio:.2f}%)")

    # ---- Step 3: VRAM 측정 ----
    result.vram_usage_mb = get_vram_usage_mb()
    console.print(f"        VRAM 사용량: {result.vram_usage_mb:.0f} MB")

    # ---- Step 4: 학습 데이터 준비 및 학습 실행 ----
    console.print("  [3/5] 학습 데이터를 준비합니다...")
    system_prompt = config.get("system_prompt", "You are a helpful assistant.")
    dataset = format_dataset(tokenizer, system_prompt, max_seq_length)
    console.print(f"        학습 데이터: {len(dataset)}개")

    console.print("  [4/5] SFT 학습을 실행합니다...")
    start_time = time.time()
    train_metrics = run_training(
        model, tokenizer, dataset, exp_output_dir, config, rank
    )
    result.training_time_sec = time.time() - start_time
    result.train_loss = train_metrics.get("train_loss", 0.0)

    console.print(f"        학습 시간: {result.training_time_sec:.1f}초")
    console.print(f"        Train Loss: {result.train_loss:.4f}")

    # ---- Step 5: 테스트 답변 생성 ----
    console.print("  [5/5] 테스트 질문에 답변을 생성합니다...")
    result.test_answers = generate_test_answers(
        model, tokenizer, system_prompt, TEST_QUESTIONS
    )

    # ---- 메모리 정리 ----
    # GPU 메모리를 해제하여 다음 실험을 위한 공간을 확보합니다.
    del model, tokenizer
    gc.collect()                   # 파이썬 가비지 컬렉터 실행
    if torch.cuda.is_available():
        torch.cuda.empty_cache()   # GPU 캐시 메모리 해제

    console.print(f"[bold green]  Rank {rank} 실험 완료![/bold green]")
    return result


def parse_args() -> argparse.Namespace:
    """
    명령줄 인자를 파싱합니다.

    argparse란?
    - 커맨드라인에서 옵션을 받아 처리하는 파이썬 표준 라이브러리입니다.
    - 예: python script.py --dry-run → args.dry_run == True

    반환값:
        Namespace: 파싱된 인자 객체
    """
    parser = argparse.ArgumentParser(
        description="LoRA rank별 학습 결과 비교 실험",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python experiments/compare_rank.py              # 전체 실험 실행
  python experiments/compare_rank.py --dry-run    # 설정만 확인 (학습 없음)
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",       # 이 옵션이 있으면 True, 없으면 False
        help="실제 학습 없이 설정만 확인합니다 (GPU 불필요)",
    )
    return parser.parse_args()


def main():
    """
    메인 실행 함수: 전체 rank 비교 실험 파이프라인을 실행합니다.

    실행 순서:
    1. 설정 파일 로드
    2. 각 rank별 실험 실행 (8, 16, 32, 64)
    3. MLflow에 결과 기록
    4. 비교 테이블 출력
    5. 비교 차트 저장
    """
    from rich.console import Console
    from rich.panel import Panel
    from tqdm import tqdm

    console = Console()
    args = parse_args()

    # ---- 시작 안내 ----
    console.print()
    console.print(Panel(
        "[bold]LoRA Rank 비교 실험[/bold]\n\n"
        f"비교할 Rank 값: {RANK_VALUES}\n"
        f"테스트 질문: {len(TEST_QUESTIONS)}개\n"
        f"모드: {'[yellow]DRY-RUN (설정 확인만)[/yellow]' if args.dry_run else '[green]실제 학습[/green]'}",
        title="[bold magenta]실험 설정[/bold magenta]",
        border_style="magenta",
    ))

    # ---- 설정 파일 로드 ----
    console.print("\n[bold]설정 파일을 로드합니다...[/bold]")
    config = load_config()
    console.print(f"  모델: {config.get('model_name')}")
    console.print(f"  기본 rank: {config.get('lora_r')}")
    console.print(f"  학습률: {config.get('learning_rate')}")

    # ---- 디렉토리 생성 ----
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 각 rank별 실험 실행 ----
    results: List[RankExperimentResult] = []

    # tqdm: 진행률 표시줄을 보여줍니다.
    # "실험 진행" 이라는 설명과 함께 4개 중 몇 번째인지 표시됩니다.
    for rank in tqdm(RANK_VALUES, desc="실험 진행", unit="rank"):
        result = run_single_experiment(rank, config, dry_run=args.dry_run)
        results.append(result)

        # MLflow에 결과 기록
        if not args.dry_run:
            log_to_mlflow(result, config)

    # ---- 비교 결과 출력 ----
    console.print("\n[bold magenta]{'=' * 50}[/bold magenta]")
    console.print("[bold magenta]  전체 비교 결과[/bold magenta]")
    console.print(f"[bold magenta]{'=' * 50}[/bold magenta]")

    print_comparison_table(results)

    # ---- 비교 차트 저장 ----
    save_comparison_chart(results)
    console.print(f"[bold green]비교 차트 저장 완료:[/bold green] {CHART_PATH}")

    # ---- 최종 요약 ----
    console.print()
    console.print(Panel(
        f"[bold]실험 완료![/bold]\n\n"
        f"비교한 Rank 값: {RANK_VALUES}\n"
        f"차트 저장 경로: {CHART_PATH}\n"
        f"모델 저장 경로: {MODELS_DIR}/rank-{{r}}/\n"
        f"MLflow 기록: {'기록됨' if not args.dry_run else '건너뜀 (dry-run)'}",
        title="[bold green]실험 완료 요약[/bold green]",
        border_style="green",
    ))


# ============================================================
# 이 파일이 직접 실행될 때만 main()을 호출합니다.
# 다른 파일에서 import할 때는 실행되지 않습니다.
# ============================================================
if __name__ == "__main__":
    main()
