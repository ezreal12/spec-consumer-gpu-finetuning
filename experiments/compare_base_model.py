#!/usr/bin/env python3
"""
compare_base_model.py - 서로 다른 베이스 모델의 파인튜닝 결과 비교

이 스크립트는 동일한 D&D 데이터셋으로 서로 다른 베이스 모델을 파인튜닝한 후,
성능을 비교합니다.

왜 베이스 모델 비교가 중요한가요?
- 같은 크기(파라미터 수)의 모델이라도 아키텍처와 학습 데이터가 다릅니다.
- 특정 태스크에 더 적합한 모델이 있을 수 있습니다.
- 실제 프로젝트에서는 여러 모델을 비교한 후 최적의 모델을 선택합니다.

비교 대상 모델:
1. Llama 3.2 3B Instruct (Meta)
   - Meta에서 개발한 오픈소스 LLM
   - 영어 중심, 강력한 지시 따르기 능력
2. Qwen 2.5 3B Instruct (Alibaba)
   - 알리바바에서 개발한 다국어 LLM
   - 다국어 지원, 수학/코딩에 강점
3. Gemma 2 2B IT (Google)
   - 구글에서 개발한 경량 LLM
   - 2B로 더 작지만 효율적인 아키텍처

중요: 각 모델은 서로 다른 chat template(대화 형식)을 사용합니다.
- Llama: <|begin_of_text|><|start_header_id|>system<|end_header_id|>...
- Qwen: <|im_start|>system\n...<|im_end|>
- Gemma: <start_of_turn>user\n...<end_of_turn>
→ tokenizer.apply_chat_template()을 사용하면 자동으로 올바른 형식이 적용됩니다.

사용법:
    python experiments/compare_base_model.py             # 실제 학습 실행
    python experiments/compare_base_model.py --dry-run   # 설정만 확인
"""

import argparse
import gc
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
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent

# 경로 정의
CONFIG_PATH = PROJECT_ROOT / "configs" / "train_sft.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHART_PATH = OUTPUT_DIR / "model_comparison.png"
MODELS_DIR = PROJECT_ROOT / "models" / "experiments"

# ============================================================
# 비교할 베이스 모델 목록
# 각 모델의 특징과 메타 정보를 함께 정의합니다.
# ============================================================
BASE_MODELS = [
    {
        "model_name": "unsloth/Llama-3.2-3B-Instruct",
        "short_name": "Llama-3.2-3B",
        "developer": "Meta",
        "params": "3B",
        "description": "Meta의 오픈소스 LLM, 영어 중심, 강력한 지시 따르기",
    },
    {
        "model_name": "unsloth/Qwen2.5-3B-Instruct",
        "short_name": "Qwen2.5-3B",
        "developer": "Alibaba",
        "params": "3B",
        "description": "알리바바의 다국어 LLM, 수학/코딩 강점",
    },
    {
        "model_name": "unsloth/gemma-2-2b-it",
        "short_name": "Gemma-2-2B",
        "developer": "Google",
        "params": "2B",
        "description": "구글의 경량 LLM, 효율적 아키텍처",
    },
]

# ============================================================
# D&D 테스트 질문 (모든 모델에 동일하게 적용)
# ============================================================
TEST_QUESTIONS = [
    "How does the Fireball spell work in D&D 3.5?",
    "Explain the grapple rules step by step.",
    "What is the AC bonus from a Tower Shield?",
]


@dataclass
class ModelExperimentResult:
    """
    하나의 베이스 모델에 대한 실험 결과를 담는 데이터 클래스입니다.
    """
    model_name: str                          # 전체 모델 이름
    short_name: str                          # 줄임 이름
    developer: str                           # 개발사
    params_label: str = ""                   # 파라미터 수 라벨 (예: "3B")
    description: str = ""                    # 모델 설명
    trainable_params: int = 0                # 학습 가능 파라미터 수
    total_params: int = 0                    # 전체 파라미터 수
    trainable_ratio: float = 0.0             # 학습 가능 비율 (%)
    vram_usage_mb: float = 0.0               # VRAM 사용량 (MB)
    training_time_sec: float = 0.0           # 학습 시간 (초)
    train_loss: float = 0.0                  # 최종 학습 손실
    test_answers: Dict[str, str] = field(    # 테스트 답변
        default_factory=dict
    )


def load_config() -> dict:
    """
    YAML 설정 파일을 읽어서 딕셔너리로 반환합니다.

    반환값:
        dict: 설정값 딕셔너리
    """
    import yaml

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_vram_usage_mb() -> float:
    """
    현재 GPU의 VRAM 사용량을 MB 단위로 반환합니다.

    nvidia-smi 명령어를 통해 GPU 메모리 사용량을 조회합니다.

    반환값:
        float: VRAM 사용량 (MB). GPU가 없으면 0.0
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,nounits,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return float(result.stdout.strip().split("\n")[0])
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return 0.0


def setup_model_and_tokenizer(model_name: str, rank: int, lora_alpha: int,
                              lora_dropout: float, max_seq_length: int):
    """
    Unsloth로 모델을 로드하고 LoRA를 적용합니다.

    주의: 각 모델은 서로 다른 아키텍처를 가지고 있습니다.
    - Llama: LlamaForCausalLM
    - Qwen: Qwen2ForCausalLM
    - Gemma: GemmaForCausalLM
    Unsloth의 FastLanguageModel은 이를 자동으로 감지합니다.

    매개변수:
        model_name: HuggingFace 모델 이름
        rank: LoRA rank 값
        lora_alpha: LoRA 스케일링 팩터
        lora_dropout: LoRA 드롭아웃 비율
        max_seq_length: 최대 시퀀스 길이

    반환값:
        tuple: (model, tokenizer)
    """
    from unsloth import FastLanguageModel

    # 4bit 양자화로 모델을 로드합니다.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    # LoRA 어댑터를 적용합니다.
    # 모든 모델에 동일한 LoRA 설정을 사용하여 공정하게 비교합니다.
    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
    )

    return model, tokenizer


def count_parameters(model) -> tuple:
    """
    모델의 학습 가능한 파라미터 수와 전체 파라미터 수를 계산합니다.

    반환값:
        tuple: (학습 가능 파라미터 수, 전체 파라미터 수)
    """
    trainable = 0
    total = 0
    for param in model.parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
    return trainable, total


def format_dataset(tokenizer, system_prompt: str, max_seq_length: int):
    """
    학습 데이터셋을 해당 모델의 chat template에 맞게 변환합니다.

    핵심: tokenizer.apply_chat_template()이 모델별 차이를 자동 처리합니다.
    - Llama 토크나이저 → Llama 형식으로 변환
    - Qwen 토크나이저 → Qwen 형식으로 변환
    - Gemma 토크나이저 → Gemma 형식으로 변환

    이렇게 하면 각 모델의 chat template 차이를 수동으로 처리할 필요가 없습니다!

    매개변수:
        tokenizer: 해당 모델의 토크나이저
        system_prompt: 시스템 프롬프트
        max_seq_length: 최대 시퀀스 길이

    반환값:
        Dataset: 포맷팅된 학습 데이터셋
    """
    from datasets import load_dataset

    dataset = load_dataset("m0no1/dnd-mechanics-dataset", split="train")

    # 빠른 실험을 위해 500개만 사용합니다.
    # 모든 모델에 동일한 데이터를 사용해야 공정한 비교가 됩니다.
    dataset = dataset.shuffle(seed=42).select(range(min(500, len(dataset))))

    def _format_example(example):
        """
        각 데이터를 해당 모델의 chat template 형식으로 변환합니다.

        apply_chat_template()이 모델에 맞는 특수 토큰을 자동으로 추가합니다.
        예를 들어 같은 메시지가:
        - Llama: <|begin_of_text|><|start_header_id|>user<|end_header_id|>Hello<|eot_id|>
        - Qwen:  <|im_start|>user\nHello<|im_end|>
        - Gemma: <start_of_turn>user\nHello<end_of_turn>
        이런 식으로 자동 변환됩니다.
        """
        # Gemma 모델은 system 역할을 지원하지 않는 경우가 있으므로,
        # system 메시지를 user 메시지에 합칩니다.
        if "gemma" in tokenizer.name_or_path.lower():
            messages = [
                {"role": "user",
                 "content": f"{system_prompt}\n\n{example['instruction']}"},
                {"role": "assistant", "content": example["output"]},
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["instruction"]},
                {"role": "assistant", "content": example["output"]},
            ]

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    dataset = dataset.map(_format_example, remove_columns=dataset.column_names)
    return dataset


def run_training(model, tokenizer, dataset, output_dir: str,
                 config: dict) -> dict:
    """
    SFT 학습을 실행합니다.

    모든 모델에 동일한 하이퍼파라미터를 사용하여 공정한 비교를 합니다.

    매개변수:
        model: LoRA가 적용된 모델
        tokenizer: 토크나이저
        dataset: 포맷팅된 학습 데이터셋
        output_dir: 결과 저장 경로
        config: 학습 설정

    반환값:
        dict: 학습 결과 지표
    """
    from trl import SFTTrainer
    from transformers import TrainingArguments

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,                                         # 1 epoch (빠른 비교)
        per_device_train_batch_size=config.get(
            "per_device_train_batch_size", 2),
        gradient_accumulation_steps=config.get(
            "gradient_accumulation_steps", 4),
        learning_rate=config.get("learning_rate", 2e-4),
        warmup_ratio=config.get("warmup_ratio", 0.03),
        weight_decay=config.get("weight_decay", 0.001),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        logging_steps=config.get("logging_steps", 10),
        save_strategy="no",
        fp16=True,
        report_to="none",
        seed=42,                                                    # 동일 시드로 재현성 확보
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        max_seq_length=config.get("max_seq_length", 2048),
    )

    train_result = trainer.train()
    metrics = train_result.metrics
    return {
        "train_loss": metrics.get("train_loss", 0.0),
        "train_runtime": metrics.get("train_runtime", 0.0),
    }


def generate_test_answers(model, tokenizer, system_prompt: str,
                          questions: List[str]) -> Dict[str, str]:
    """
    학습된 모델로 테스트 질문에 대한 답변을 생성합니다.

    모델별 chat template 차이는 tokenizer가 자동으로 처리합니다.

    매개변수:
        model: 학습 완료된 모델
        tokenizer: 토크나이저
        system_prompt: 시스템 프롬프트
        questions: 테스트 질문 리스트

    반환값:
        dict: {질문: 답변} 딕셔너리
    """
    from unsloth import FastLanguageModel

    # 추론 모드로 전환 (그래디언트 계산 비활성화)
    FastLanguageModel.for_inference(model)

    answers = {}
    for question in questions:
        # Gemma는 system 역할을 지원하지 않을 수 있으므로 분기 처리
        if "gemma" in tokenizer.name_or_path.lower():
            messages = [
                {"role": "user",
                 "content": f"{system_prompt}\n\n{question}"},
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ]

        # 입력을 토큰화합니다. apply_chat_template이 모델별 형식을 자동 적용합니다.
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)

        # 답변 생성
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )

        # 입력 부분을 제외한 생성된 답변만 디코딩
        answer = tokenizer.decode(
            outputs[0][inputs.shape[-1]:],
            skip_special_tokens=True,
        )
        answers[question] = answer.strip()

    return answers


def log_to_mlflow(result: ModelExperimentResult, config: dict):
    """
    실험 결과를 MLflow에 기록합니다.

    각 모델별 학습 결과를 "base-model-comparison" 실험 아래에 기록합니다.

    매개변수:
        result: 실험 결과 데이터
        config: 학습 설정
    """
    try:
        import mlflow

        mlflow.set_experiment("base-model-comparison")

        with mlflow.start_run(run_name=result.short_name):
            # 모델 정보 기록
            mlflow.log_param("model_name", result.model_name)
            mlflow.log_param("short_name", result.short_name)
            mlflow.log_param("developer", result.developer)
            mlflow.log_param("params_label", result.params_label)
            mlflow.log_param("lora_rank", config.get("lora_r", 16))

            # 성능 지표 기록
            mlflow.log_metric("trainable_params", result.trainable_params)
            mlflow.log_metric("total_params", result.total_params)
            mlflow.log_metric("trainable_ratio_pct", result.trainable_ratio)
            mlflow.log_metric("vram_usage_mb", result.vram_usage_mb)
            mlflow.log_metric("training_time_sec", result.training_time_sec)
            mlflow.log_metric("train_loss", result.train_loss)

    except ImportError:
        pass
    except Exception as e:
        print(f"  [경고] MLflow 기록 실패: {e}")


def print_comparison_table(results: List[ModelExperimentResult]):
    """
    모든 베이스 모델 실험 결과를 비교 테이블로 출력합니다.

    매개변수:
        results: 각 모델별 실험 결과 리스트
    """
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # ---- 모델 정보 테이블 ----
    info_table = Table(
        title="베이스 모델 정보",
        show_lines=True,
        title_style="bold blue",
    )
    info_table.add_column("모델", style="cyan", justify="left", width=18)
    info_table.add_column("개발사", style="white", justify="center", width=10)
    info_table.add_column("크기", style="green", justify="center", width=8)
    info_table.add_column("설명", style="dim", justify="left", width=40)

    for r in results:
        info_table.add_row(
            r.short_name, r.developer, r.params_label, r.description
        )

    console.print()
    console.print(info_table)

    # ---- 성능 비교 테이블 ----
    perf_table = Table(
        title="파인튜닝 성능 비교",
        show_lines=True,
        title_style="bold magenta",
    )

    perf_table.add_column("모델", style="cyan", justify="left", width=18)
    perf_table.add_column("학습 가능\n파라미터", style="green", justify="right", width=14)
    perf_table.add_column("전체 대비\n비율 (%)", style="green", justify="right", width=10)
    perf_table.add_column("VRAM\n(MB)", style="yellow", justify="right", width=10)
    perf_table.add_column("학습 시간\n(초)", style="yellow", justify="right", width=10)
    perf_table.add_column("Train\nLoss", style="red", justify="right", width=10)

    for r in results:
        perf_table.add_row(
            r.short_name,
            f"{r.trainable_params:,}",
            f"{r.trainable_ratio:.2f}",
            f"{r.vram_usage_mb:.0f}",
            f"{r.training_time_sec:.1f}",
            f"{r.train_loss:.4f}",
        )

    console.print()
    console.print(perf_table)
    console.print()

    # ---- 테스트 답변 비교 테이블 ----
    if results and results[0].test_answers:
        answer_table = Table(
            title="D&D 테스트 질문 답변 비교 (처음 100자)",
            show_lines=True,
            title_style="bold blue",
            expand=True,
        )

        answer_table.add_column("질문", style="cyan", width=25)
        for r in results:
            answer_table.add_column(
                r.short_name, style="white", width=25, overflow="fold"
            )

        for question in TEST_QUESTIONS:
            row = [question[:25] + "..."]
            for r in results:
                answer = r.test_answers.get(question, "N/A")
                row.append(answer[:100] + "..." if len(answer) > 100 else answer)
            answer_table.add_row(*row)

        console.print(answer_table)
        console.print()

    # ---- 최저 loss 모델 하이라이트 ----
    if results:
        valid_results = [r for r in results if r.train_loss > 0]
        if valid_results:
            best = min(valid_results, key=lambda r: r.train_loss)
            fastest = min(valid_results, key=lambda r: r.training_time_sec)
            lightest = min(valid_results, key=lambda r: r.vram_usage_mb)

            console.print("[bold]핵심 비교:[/bold]")
            console.print(f"  최저 Loss:    [green]{best.short_name}[/green] ({best.train_loss:.4f})")
            console.print(f"  최단 학습:    [green]{fastest.short_name}[/green] ({fastest.training_time_sec:.1f}초)")
            console.print(f"  최소 VRAM:    [green]{lightest.short_name}[/green] ({lightest.vram_usage_mb:.0f} MB)")
            console.print()


def save_comparison_chart(results: List[ModelExperimentResult]):
    """
    모델 비교 결과를 시각적 차트로 저장합니다.

    4개의 서브플롯으로 구성됩니다:
    1. 전체 파라미터 수 비교
    2. VRAM 사용량 비교
    3. 학습 시간 비교
    4. Train Loss 비교

    매개변수:
        results: 각 모델별 실험 결과 리스트
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    model_names = [r.short_name for r in results]
    total_params = [r.total_params / 1e9 for r in results]    # 십억 단위로 변환
    vrams = [r.vram_usage_mb for r in results]
    times = [r.training_time_sec for r in results]
    losses = [r.train_loss for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Base Model Comparison (Same D&D Dataset, Same LoRA Config)",
                 fontsize=14, fontweight="bold", y=0.98)

    # 모델별 색상 (개발사를 반영한 컬러 선택)
    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    x = np.arange(len(model_names))

    # ---- 서브플롯 1: 전체 파라미터 수 ----
    ax1 = axes[0, 0]
    bars1 = ax1.bar(x, total_params, color=colors[:len(model_names)],
                    edgecolor="white", linewidth=0.5)
    ax1.set_title("Total Parameters (Billions)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Params (B)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, fontsize=9)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars1, total_params):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.2f}B", ha="center", va="bottom", fontsize=9)

    # ---- 서브플롯 2: VRAM 사용량 ----
    ax2 = axes[0, 1]
    bars2 = ax2.bar(x, vrams, color=colors[:len(model_names)],
                    edgecolor="white", linewidth=0.5)
    ax2.set_title("VRAM Usage (MB)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("MB")
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, fontsize=9)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars2, vrams):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    # ---- 서브플롯 3: 학습 시간 ----
    ax3 = axes[1, 0]
    bars3 = ax3.bar(x, times, color=colors[:len(model_names)],
                    edgecolor="white", linewidth=0.5)
    ax3.set_title("Training Time (sec)", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Seconds")
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, fontsize=9)
    ax3.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars3, times):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    # ---- 서브플롯 4: Train Loss ----
    ax4 = axes[1, 1]
    bars4 = ax4.bar(x, losses, color=colors[:len(model_names)],
                    edgecolor="white", linewidth=0.5)
    ax4.set_title("Final Train Loss", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Loss")
    ax4.set_xticks(x)
    ax4.set_xticklabels(model_names, fontsize=9)
    ax4.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars4, losses):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(CHART_PATH), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_single_experiment(model_info: dict, config: dict,
                          dry_run: bool = False) -> ModelExperimentResult:
    """
    하나의 베이스 모델에 대해 전체 실험을 실행합니다.

    실험 과정:
    1. 해당 모델 로드 및 LoRA 적용
    2. 파라미터 수/VRAM 측정
    3. 해당 모델의 chat template으로 데이터 변환
    4. SFT 학습 실행
    5. 테스트 질문 답변 생성
    6. GPU 메모리 정리

    매개변수:
        model_info: 모델 정보 딕셔너리
        config: 학습 설정
        dry_run: True이면 학습 건너뜀

    반환값:
        ModelExperimentResult: 실험 결과
    """
    import torch
    from rich.console import Console

    console = Console()

    result = ModelExperimentResult(
        model_name=model_info["model_name"],
        short_name=model_info["short_name"],
        developer=model_info["developer"],
        params_label=model_info["params"],
        description=model_info["description"],
    )

    # 실험별 모델 저장 경로
    # 모델 이름에서 "/" 이후 부분을 디렉토리 이름으로 사용합니다.
    safe_name = model_info["model_name"].split("/")[-1].lower()
    exp_output_dir = str(MODELS_DIR / f"model-{safe_name}")

    console.print(f"\n[bold cyan]{'=' * 60}[/bold cyan]")
    console.print(f"[bold cyan]  모델: {model_info['short_name']} "
                  f"({model_info['developer']}) 실험 시작[/bold cyan]")
    console.print(f"[bold cyan]{'=' * 60}[/bold cyan]")
    console.print(f"  전체 이름: {model_info['model_name']}")
    console.print(f"  파라미터: {model_info['params']}")
    console.print(f"  출력 경로: {exp_output_dir}")

    if dry_run:
        console.print("[yellow]  [DRY-RUN] 설정만 확인합니다.[/yellow]")
        console.print(f"  - model_name: {model_info['model_name']}")
        console.print(f"  - rank: {config.get('lora_r', 16)}")
        console.print(f"  - learning_rate: {config.get('learning_rate', 2e-4)}")
        console.print(f"  - max_seq_length: {config.get('max_seq_length', 2048)}")
        console.print(f"  - chat template: 자동 감지 (apply_chat_template)")

        # dry-run 더미 데이터
        result.total_params = 3_000_000_000
        result.trainable_params = 5_000_000
        result.trainable_ratio = 0.17
        result.vram_usage_mb = 4000
        result.training_time_sec = 120
        result.train_loss = 1.2
        return result

    # ---- Step 1: 모델 로드 ----
    console.print("\n  [1/5] 모델을 로드하고 LoRA를 적용합니다...")

    rank = config.get("lora_r", 16)
    lora_alpha = config.get("lora_alpha", 32)
    lora_dropout = config.get("lora_dropout", 0.05)
    max_seq_length = config.get("max_seq_length", 2048)

    try:
        model, tokenizer = setup_model_and_tokenizer(
            model_info["model_name"], rank, lora_alpha, lora_dropout,
            max_seq_length
        )
    except Exception as e:
        console.print(f"[bold red]  모델 로드 실패: {e}[/bold red]")
        console.print("[yellow]  이 모델을 건너뛰고 다음 모델로 진행합니다.[/yellow]")
        return result

    # chat template 확인 (디버깅용)
    console.print(f"        토크나이저: {tokenizer.name_or_path}")
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        # chat template의 처음 80자만 보여줍니다.
        template_preview = tokenizer.chat_template[:80].replace("\n", "\\n")
        console.print(f"        Chat Template: {template_preview}...")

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
    console.print("  [3/5] 학습 데이터를 해당 모델의 chat template으로 변환합니다...")
    system_prompt = config.get("system_prompt", "You are a helpful assistant.")
    dataset = format_dataset(tokenizer, system_prompt, max_seq_length)
    console.print(f"        학습 데이터: {len(dataset)}개")

    console.print("  [4/5] SFT 학습을 실행합니다...")
    start_time = time.time()

    try:
        train_metrics = run_training(
            model, tokenizer, dataset, exp_output_dir, config
        )
        result.training_time_sec = time.time() - start_time
        result.train_loss = train_metrics.get("train_loss", 0.0)
        console.print(f"        학습 시간: {result.training_time_sec:.1f}초")
        console.print(f"        Train Loss: {result.train_loss:.4f}")

    except Exception as e:
        console.print(f"[bold red]  학습 실패: {e}[/bold red]")
        result.training_time_sec = time.time() - start_time
        # 학습 실패 시에도 나머지 실험은 계속합니다.

    # ---- Step 5: 테스트 답변 생성 ----
    console.print("  [5/5] 테스트 질문에 답변을 생성합니다...")
    try:
        result.test_answers = generate_test_answers(
            model, tokenizer, system_prompt, TEST_QUESTIONS
        )
    except Exception as e:
        console.print(f"[yellow]  답변 생성 실패: {e}[/yellow]")

    # ---- 메모리 정리 ----
    # 다음 모델을 로드하기 위해 현재 모델의 GPU 메모리를 해제합니다.
    # 이 과정이 없으면 OOM(Out of Memory) 에러가 발생할 수 있습니다.
    console.print("  GPU 메모리를 정리합니다...")
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # 완전한 메모리 해제를 위해 잠시 대기
        time.sleep(2)

    console.print(f"[bold green]  {model_info['short_name']} 실험 완료![/bold green]")
    return result


def parse_args() -> argparse.Namespace:
    """
    명령줄 인자를 파싱합니다.

    반환값:
        Namespace: 파싱된 인자 객체
    """
    parser = argparse.ArgumentParser(
        description="서로 다른 베이스 모델의 파인튜닝 결과 비교 실험",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python experiments/compare_base_model.py              # 전체 실험 실행
  python experiments/compare_base_model.py --dry-run    # 설정만 확인
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="실제 학습 없이 설정만 확인합니다 (GPU 불필요)",
    )
    return parser.parse_args()


def main():
    """
    메인 실행 함수: 전체 베이스 모델 비교 실험 파이프라인을 실행합니다.

    실행 순서:
    1. 설정 파일 로드
    2. 각 모델별 실험 실행 (Llama, Qwen, Gemma)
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
    model_list = "\n".join(
        f"  - {m['short_name']} ({m['developer']}, {m['params']})"
        for m in BASE_MODELS
    )
    console.print()
    console.print(Panel(
        f"[bold]베이스 모델 비교 실험[/bold]\n\n"
        f"비교할 모델:\n{model_list}\n\n"
        f"테스트 질문: {len(TEST_QUESTIONS)}개\n"
        f"모드: {'[yellow]DRY-RUN (설정 확인만)[/yellow]' if args.dry_run else '[green]실제 학습[/green]'}",
        title="[bold magenta]실험 설정[/bold magenta]",
        border_style="magenta",
    ))

    # ---- 설정 파일 로드 ----
    console.print("\n[bold]설정 파일을 로드합니다...[/bold]")
    config = load_config()
    console.print(f"  LoRA rank: {config.get('lora_r', 16)}")
    console.print(f"  학습률: {config.get('learning_rate', 2e-4)}")
    console.print(f"  최대 시퀀스 길이: {config.get('max_seq_length', 2048)}")

    # ---- 디렉토리 생성 ----
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 각 모델별 실험 실행 ----
    results: List[ModelExperimentResult] = []

    for model_info in tqdm(BASE_MODELS, desc="모델 실험", unit="model"):
        result = run_single_experiment(model_info, config, dry_run=args.dry_run)
        results.append(result)

        # MLflow에 결과 기록
        if not args.dry_run:
            log_to_mlflow(result, config)

    # ---- 비교 결과 출력 ----
    console.print(f"\n[bold magenta]{'=' * 60}[/bold magenta]")
    console.print("[bold magenta]  전체 비교 결과[/bold magenta]")
    console.print(f"[bold magenta]{'=' * 60}[/bold magenta]")

    print_comparison_table(results)

    # ---- 비교 차트 저장 ----
    save_comparison_chart(results)
    console.print(f"[bold green]비교 차트 저장 완료:[/bold green] {CHART_PATH}")

    # ---- 최종 요약 ----
    model_summary = ", ".join(r.short_name for r in results)
    console.print()
    console.print(Panel(
        f"[bold]실험 완료![/bold]\n\n"
        f"비교한 모델: {model_summary}\n"
        f"차트 저장 경로: {CHART_PATH}\n"
        f"모델 저장 경로: {MODELS_DIR}/model-*/\n"
        f"MLflow 기록: {'기록됨' if not args.dry_run else '건너뜀 (dry-run)'}\n\n"
        "[dim]참고: 각 모델의 chat template이 다르므로,\n"
        "tokenizer.apply_chat_template()으로 자동 변환하였습니다.[/dim]",
        title="[bold green]실험 완료 요약[/bold green]",
        border_style="green",
    ))


# ============================================================
# 이 파일이 직접 실행될 때만 main()을 호출합니다.
# ============================================================
if __name__ == "__main__":
    main()
