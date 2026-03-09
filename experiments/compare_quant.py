#!/usr/bin/env python3
"""
compare_quant.py - GGUF 양자화 레벨별 파일 크기/응답 품질/속도 비교

이 스크립트는 파인튜닝된 모델을 여러 양자화 레벨로 변환하고,
각각의 파일 크기와 응답 속도를 비교합니다.

양자화(Quantization)란?
- 모델의 가중치를 더 낮은 비트로 표현하는 기법입니다.
- 예: 32bit(FP32) → 8bit(Q8_0) → 4bit(Q4_K_M)
- 비트 수가 낮을수록:
  - 파일 크기가 작아집니다 (저장 공간 절약)
  - 추론(답변 생성) 속도가 빨라집니다
  - 하지만 정확도가 약간 떨어질 수 있습니다
- 비트 수가 높을수록:
  - 원본에 가까운 품질을 유지합니다
  - 파일 크기가 크고 느립니다

GGUF 포맷이란?
- llama.cpp 프로젝트에서 사용하는 모델 파일 포맷입니다.
- Ollama, LM Studio 등 로컬 LLM 도구에서 널리 사용됩니다.
- 다양한 양자화 방식을 지원합니다.

비교 대상:
- Q4_K_M: 4비트 양자화 (Medium) - 크기 최소, 속도 최고
- Q5_K_M: 5비트 양자화 (Medium) - 균형 잡힌 선택
- Q8_0:   8비트 양자화           - 품질 최고, 크기 최대

사용법:
    python experiments/compare_quant.py             # 실제 변환 실행
    python experiments/compare_quant.py --dry-run   # 설정만 확인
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
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent

# 경로 정의
CONFIG_PATH = PROJECT_ROOT / "configs" / "train_sft.yaml"
SERVE_CONFIG_PATH = PROJECT_ROOT / "configs" / "serve.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHART_PATH = OUTPUT_DIR / "quant_comparison.png"
GGUF_DIR = PROJECT_ROOT / "models" / "gguf"
LORA_DIR = PROJECT_ROOT / "models" / "sft-dnd-lora"

# ============================================================
# 비교할 양자화 방식들
# 각 방식의 특징을 딕셔너리로 정리합니다.
# ============================================================
QUANT_METHODS = {
    "q4_k_m": {
        "name": "Q4_K_M",
        "description": "4비트 양자화 (Medium) - 크기 최소",
        "bits": 4,
    },
    "q5_k_m": {
        "name": "Q5_K_M",
        "description": "5비트 양자화 (Medium) - 균형",
        "bits": 5,
    },
    "q8_0": {
        "name": "Q8_0",
        "description": "8비트 양자화 - 품질 우선",
        "bits": 8,
    },
}

# ============================================================
# D&D 테스트 질문 (응답 속도 측정용)
# ============================================================
TEST_QUESTIONS = [
    "How does the Fireball spell work in D&D 3.5?",
    "Explain the grapple rules step by step.",
    "What is the AC bonus from a Tower Shield?",
]


@dataclass
class QuantExperimentResult:
    """
    하나의 양자화 방식에 대한 실험 결과를 담는 데이터 클래스입니다.

    각 양자화별로 파일 크기, 변환 시간, 응답 속도 등을 기록합니다.
    """
    method: str                              # 양자화 방식 이름 (예: "Q4_K_M")
    bits: int = 0                            # 비트 수 (4, 5, 8)
    description: str = ""                    # 설명
    file_size_mb: float = 0.0                # GGUF 파일 크기 (MB)
    conversion_time_sec: float = 0.0         # 변환 소요 시간 (초)
    gguf_path: str = ""                      # 생성된 GGUF 파일 경로
    ollama_available: bool = False           # Ollama 테스트 가능 여부
    avg_response_time_sec: float = 0.0       # 평균 응답 시간 (초)
    test_answers: Dict[str, str] = field(    # 테스트 질문별 답변
        default_factory=dict
    )


def load_config(path: Path) -> dict:
    """
    YAML 설정 파일을 읽어서 딕셔너리로 반환합니다.

    매개변수:
        path: YAML 파일 경로

    반환값:
        dict: 설정값 딕셔너리
    """
    import yaml

    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def convert_to_gguf(model_dir: str, quant_method: str,
                    output_dir: str, config: dict) -> str:
    """
    Unsloth를 사용하여 파인튜닝된 모델을 GGUF 포맷으로 변환합니다.

    Unsloth의 save_pretrained_gguf() 함수는 내부적으로:
    1. LoRA 어댑터를 베이스 모델에 병합 (merge)
    2. 지정된 양자화 방식으로 가중치 압축
    3. GGUF 포맷으로 저장

    매개변수:
        model_dir: LoRA 어댑터가 저장된 경로
        quant_method: 양자화 방식 (예: "q4_k_m")
        output_dir: GGUF 파일 저장 경로
        config: 학습 설정

    반환값:
        str: 생성된 GGUF 파일 경로
    """
    from unsloth import FastLanguageModel

    max_seq_length = config.get("max_seq_length", 2048)

    # 파인튜닝된 모델(LoRA 어댑터 포함)을 로드합니다.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_dir,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    # GGUF 포맷으로 변환하여 저장합니다.
    # quantization_method: 양자화 방식을 지정하는 핵심 파라미터
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained_gguf(
        str(output_path),
        tokenizer,
        quantization_method=quant_method,  # ← 이번 실험의 핵심 변수
    )

    # 생성된 GGUF 파일을 찾습니다.
    # Unsloth는 파일명에 양자화 방식을 포함합니다.
    gguf_files = list(output_path.glob("*.gguf"))
    if gguf_files:
        return str(gguf_files[0])

    # 파일이 없으면 빈 문자열 반환
    return ""


def get_file_size_mb(file_path: str) -> float:
    """
    파일 크기를 MB 단위로 반환합니다.

    매개변수:
        file_path: 파일 경로

    반환값:
        float: 파일 크기 (MB). 파일이 없으면 0.0
    """
    path = Path(file_path)
    if path.exists():
        # 바이트를 MB로 변환: 1MB = 1024 * 1024 바이트
        return path.stat().st_size / (1024 * 1024)
    return 0.0


def check_ollama_available() -> bool:
    """
    Ollama 서버가 실행 중인지 확인합니다.

    Ollama란?
    - 로컬에서 LLM을 쉽게 실행할 수 있게 해주는 도구입니다.
    - Docker처럼 모델을 pull하고 run 하면 바로 사용 가능합니다.
    - GGUF 모델을 등록하면 API로 질문을 보낼 수 있습니다.

    반환값:
        bool: Ollama 서버가 실행 중이면 True
    """
    try:
        import requests

        # Ollama의 기본 API 엔드포인트에 GET 요청을 보냅니다.
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def register_and_test_ollama(gguf_path: str, quant_method: str,
                             questions: List[str],
                             system_prompt: str) -> tuple:
    """
    GGUF 모델을 Ollama에 등록하고 테스트 질문으로 응답 속도를 측정합니다.

    과정:
    1. Modelfile 생성 (Ollama가 모델을 등록하기 위한 설정 파일)
    2. ollama create 명령으로 모델 등록
    3. 테스트 질문 전송 및 응답 시간 측정
    4. 테스트 완료 후 모델 삭제 (디스크 절약)

    매개변수:
        gguf_path: GGUF 파일 경로
        quant_method: 양자화 방식 이름
        questions: 테스트 질문 리스트
        system_prompt: 시스템 프롬프트

    반환값:
        tuple: (평균 응답 시간, {질문: 답변} 딕셔너리)
    """
    import requests

    # Ollama에 등록할 모델 이름 (양자화 방식을 포함)
    model_name = f"dnd-expert-test-{quant_method}"

    # ---- Step 1: Modelfile 생성 ----
    # Modelfile은 Dockerfile처럼 모델의 설정을 정의하는 파일입니다.
    modelfile_content = f"""FROM {gguf_path}

SYSTEM \"\"\"{system_prompt}\"\"\"

PARAMETER temperature 0.7
PARAMETER top_p 0.9
"""
    modelfile_path = Path(gguf_path).parent / f"Modelfile-test-{quant_method}"
    with open(modelfile_path, "w") as f:
        f.write(modelfile_content)

    try:
        # ---- Step 2: Ollama에 모델 등록 ----
        subprocess.run(
            ["ollama", "create", model_name, "-f", str(modelfile_path)],
            capture_output=True, text=True, timeout=300,  # 5분 타임아웃
        )

        # ---- Step 3: 테스트 질문 전송 ----
        answers = {}
        response_times = []

        for question in questions:
            start = time.time()

            # Ollama API로 질문을 보냅니다.
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model_name,
                    "prompt": question,
                    "stream": False,       # 스트리밍 비활성화 (전체 응답을 한번에)
                },
                timeout=120,               # 2분 타임아웃
            )

            elapsed = time.time() - start
            response_times.append(elapsed)

            if response.status_code == 200:
                data = response.json()
                answers[question] = data.get("response", "")
            else:
                answers[question] = f"[오류: HTTP {response.status_code}]"

        # ---- Step 4: 테스트 모델 삭제 ----
        subprocess.run(
            ["ollama", "rm", model_name],
            capture_output=True, text=True, timeout=30,
        )

        # 평균 응답 시간 계산
        avg_time = sum(response_times) / len(response_times) if response_times else 0
        return avg_time, answers

    except Exception as e:
        # Ollama 관련 에러가 발생하면 빈 결과를 반환합니다.
        return 0.0, {q: f"[Ollama 에러: {e}]" for q in questions}

    finally:
        # Modelfile 임시 파일 삭제
        if modelfile_path.exists():
            modelfile_path.unlink()


def print_comparison_table(results: List[QuantExperimentResult]):
    """
    모든 양자화 실험 결과를 비교 테이블로 출력합니다.

    매개변수:
        results: 각 양자화 방식별 실험 결과 리스트
    """
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # ---- 메인 비교 테이블 ----
    table = Table(
        title="GGUF 양자화 비교 실험 결과",
        show_lines=True,
        title_style="bold magenta",
    )

    table.add_column("양자화\n방식", style="cyan", justify="center", width=12)
    table.add_column("비트\n수", style="green", justify="center", width=6)
    table.add_column("파일 크기\n(MB)", style="yellow", justify="right", width=12)
    table.add_column("변환 시간\n(초)", style="yellow", justify="right", width=10)
    table.add_column("평균 응답\n속도 (초)", style="red", justify="right", width=12)
    table.add_column("Ollama\n테스트", style="white", justify="center", width=10)
    table.add_column("설명", style="dim", justify="left", width=25)

    for r in results:
        # Ollama 테스트 결과를 시각적으로 표시
        ollama_status = "[green]성공[/green]" if r.ollama_available else "[dim]미실행[/dim]"
        response_time = f"{r.avg_response_time_sec:.2f}" if r.ollama_available else "-"

        table.add_row(
            r.method,
            str(r.bits),
            f"{r.file_size_mb:.1f}",
            f"{r.conversion_time_sec:.1f}",
            response_time,
            ollama_status,
            r.description,
        )

    console.print()
    console.print(table)
    console.print()

    # ---- 파일 크기 비교 요약 ----
    if len(results) >= 2 and results[0].file_size_mb > 0:
        # 가장 큰 파일 대비 각 양자화의 크기 비율을 보여줍니다.
        max_size = max(r.file_size_mb for r in results)
        console.print("[bold]파일 크기 비교 (가장 큰 파일 대비):[/bold]")
        for r in results:
            ratio = (r.file_size_mb / max_size) * 100 if max_size > 0 else 0
            # 막대 그래프를 텍스트로 표현합니다.
            bar_length = int(ratio / 2)  # 최대 50자
            bar = "[green]" + "#" * bar_length + "[/green]"
            console.print(f"  {r.method:8s} {bar} {ratio:.0f}% ({r.file_size_mb:.1f} MB)")
        console.print()


def save_comparison_chart(results: List[QuantExperimentResult]):
    """
    양자화 비교 결과를 차트로 시각화하여 PNG로 저장합니다.

    3개의 서브플롯:
    1. 파일 크기 비교
    2. 변환 시간 비교
    3. 평균 응답 속도 비교 (Ollama 테스트 시)

    매개변수:
        results: 각 양자화 방식별 실험 결과 리스트
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    methods = [r.method for r in results]
    sizes = [r.file_size_mb for r in results]
    conv_times = [r.conversion_time_sec for r in results]
    resp_times = [r.avg_response_time_sec for r in results]

    # Ollama 테스트가 실행되었는지에 따라 서브플롯 수를 결정합니다.
    has_ollama = any(r.ollama_available for r in results)
    n_plots = 3 if has_ollama else 2

    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 6))
    fig.suptitle("GGUF Quantization Comparison",
                 fontsize=16, fontweight="bold", y=1.02)

    # 양자화 방식별 색상
    colors = ["#e74c3c", "#f39c12", "#2ecc71"]
    x = np.arange(len(methods))

    # ---- 서브플롯 1: 파일 크기 ----
    ax1 = axes[0] if n_plots > 1 else axes
    bars1 = ax1.bar(x, sizes, color=colors[:len(methods)],
                    edgecolor="white", linewidth=0.5)
    ax1.set_title("File Size (MB)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Quantization Method")
    ax1.set_ylabel("Size (MB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars1, sizes):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    # ---- 서브플롯 2: 변환 시간 ----
    ax2 = axes[1]
    bars2 = ax2.bar(x, conv_times, color=colors[:len(methods)],
                    edgecolor="white", linewidth=0.5)
    ax2.set_title("Conversion Time (sec)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Quantization Method")
    ax2.set_ylabel("Seconds")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, val in zip(bars2, conv_times):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    # ---- 서브플롯 3: 응답 속도 (Ollama 테스트 시에만) ----
    if has_ollama:
        ax3 = axes[2]
        bars3 = ax3.bar(x, resp_times, color=colors[:len(methods)],
                        edgecolor="white", linewidth=0.5)
        ax3.set_title("Avg Response Time (sec)", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Quantization Method")
        ax3.set_ylabel("Seconds")
        ax3.set_xticks(x)
        ax3.set_xticklabels(methods)
        ax3.grid(axis="y", alpha=0.3, linestyle="--")
        for bar, val in zip(bars3, resp_times):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{val:.2f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(CHART_PATH), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_single_experiment(method_key: str, method_info: dict,
                          config: dict, serve_config: dict,
                          dry_run: bool = False) -> QuantExperimentResult:
    """
    하나의 양자화 방식에 대해 전체 실험을 실행합니다.

    실험 과정:
    1. 파인튜닝된 모델을 해당 양자화 방식으로 GGUF 변환
    2. 생성된 파일 크기 측정
    3. (Ollama 사용 가능 시) 모델 등록 및 응답 속도 측정

    매개변수:
        method_key: 양자화 방식 키 (예: "q4_k_m")
        method_info: 양자화 방식 정보 딕셔너리
        config: 학습 설정
        serve_config: 서빙 설정
        dry_run: True이면 설정만 확인

    반환값:
        QuantExperimentResult: 실험 결과
    """
    import gc
    import torch
    from rich.console import Console

    console = Console()

    method_name = method_info["name"]
    result = QuantExperimentResult(
        method=method_name,
        bits=method_info["bits"],
        description=method_info["description"],
    )

    # 양자화별 출력 디렉토리
    quant_output_dir = str(GGUF_DIR / f"experiment-{method_key}")

    console.print(f"\n[bold cyan]{'=' * 50}[/bold cyan]")
    console.print(f"[bold cyan]  양자화: {method_name} 실험 시작[/bold cyan]")
    console.print(f"[bold cyan]{'=' * 50}[/bold cyan]")
    console.print(f"  설명: {method_info['description']}")
    console.print(f"  출력 경로: {quant_output_dir}")

    if dry_run:
        console.print("[yellow]  [DRY-RUN] 설정만 확인합니다.[/yellow]")
        console.print(f"  - 양자화 방식: {method_name}")
        console.print(f"  - 비트 수: {method_info['bits']}")
        console.print(f"  - LoRA 모델 경로: {LORA_DIR}")
        console.print(f"  - GGUF 출력 경로: {quant_output_dir}")

        # dry-run 더미 데이터
        result.file_size_mb = 3000 / method_info["bits"]  # 대략적 추정
        result.conversion_time_sec = method_info["bits"] * 10
        return result

    # ---- Step 1: GGUF 변환 ----
    console.print("\n  [1/3] GGUF 포맷으로 변환합니다...")

    # LoRA 모델이 존재하는지 확인합니다.
    if not LORA_DIR.exists() or not any(LORA_DIR.iterdir()):
        console.print(f"[bold red]  오류: LoRA 모델을 찾을 수 없습니다: {LORA_DIR}[/bold red]")
        console.print("[yellow]  먼저 'make train'으로 모델을 학습해 주세요.[/yellow]")
        return result

    start_time = time.time()

    try:
        gguf_path = convert_to_gguf(
            str(LORA_DIR), method_key, quant_output_dir, config
        )
        result.conversion_time_sec = time.time() - start_time
        result.gguf_path = gguf_path
        console.print(f"        변환 시간: {result.conversion_time_sec:.1f}초")

    except Exception as e:
        console.print(f"[bold red]  변환 실패: {e}[/bold red]")
        result.conversion_time_sec = time.time() - start_time
        return result

    # ---- Step 2: 파일 크기 측정 ----
    console.print("  [2/3] 파일 크기를 측정합니다...")

    if gguf_path:
        result.file_size_mb = get_file_size_mb(gguf_path)
        console.print(f"        파일 크기: {result.file_size_mb:.1f} MB")
        console.print(f"        파일 경로: {gguf_path}")
    else:
        # GGUF 파일이 생성되지 않은 경우 디렉토리 내 모든 GGUF 파일을 확인
        quant_dir = Path(quant_output_dir)
        total_size = sum(
            f.stat().st_size for f in quant_dir.rglob("*.gguf") if f.is_file()
        )
        result.file_size_mb = total_size / (1024 * 1024)
        console.print(f"        총 파일 크기: {result.file_size_mb:.1f} MB")

    # ---- Step 3: Ollama 테스트 (가능한 경우) ----
    console.print("  [3/3] Ollama 응답 속도를 테스트합니다...")

    if check_ollama_available() and gguf_path:
        console.print("        Ollama 서버 감지됨 - 테스트를 실행합니다...")
        system_prompt = config.get(
            "system_prompt",
            "You are a knowledgeable D&D 3.5 Edition rules expert."
        )

        avg_time, answers = register_and_test_ollama(
            gguf_path, method_key, TEST_QUESTIONS, system_prompt
        )
        result.ollama_available = True
        result.avg_response_time_sec = avg_time
        result.test_answers = answers
        console.print(f"        평균 응답 시간: {avg_time:.2f}초")
    else:
        console.print("        [dim]Ollama를 사용할 수 없어 응답 속도 테스트를 건너뜁니다.[/dim]")
        console.print("        [dim]Ollama 설치 후 'ollama serve'로 서버를 시작해 주세요.[/dim]")

    # 메모리 정리
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    console.print(f"[bold green]  {method_name} 실험 완료![/bold green]")
    return result


def parse_args() -> argparse.Namespace:
    """
    명령줄 인자를 파싱합니다.

    반환값:
        Namespace: 파싱된 인자 객체
    """
    parser = argparse.ArgumentParser(
        description="GGUF 양자화 레벨별 비교 실험",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python experiments/compare_quant.py              # 전체 실험 실행
  python experiments/compare_quant.py --dry-run    # 설정만 확인
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="실제 변환 없이 설정만 확인합니다",
    )
    return parser.parse_args()


def main():
    """
    메인 실행 함수: 전체 양자화 비교 실험 파이프라인을 실행합니다.

    실행 순서:
    1. 설정 파일 로드
    2. 각 양자화 방식별 실험 실행 (Q4_K_M, Q5_K_M, Q8_0)
    3. 비교 테이블 출력
    4. 비교 차트 저장
    """
    from rich.console import Console
    from rich.panel import Panel
    from tqdm import tqdm

    console = Console()
    args = parse_args()

    # ---- 시작 안내 ----
    methods_list = ", ".join(m["name"] for m in QUANT_METHODS.values())
    console.print()
    console.print(Panel(
        "[bold]GGUF 양자화 비교 실험[/bold]\n\n"
        f"비교할 양자화 방식: {methods_list}\n"
        f"테스트 질문: {len(TEST_QUESTIONS)}개\n"
        f"모드: {'[yellow]DRY-RUN (설정 확인만)[/yellow]' if args.dry_run else '[green]실제 변환[/green]'}",
        title="[bold magenta]실험 설정[/bold magenta]",
        border_style="magenta",
    ))

    # ---- 설정 파일 로드 ----
    console.print("\n[bold]설정 파일을 로드합니다...[/bold]")
    config = load_config(CONFIG_PATH)
    serve_config = load_config(SERVE_CONFIG_PATH)
    console.print(f"  모델: {config.get('model_name', 'N/A')}")
    console.print(f"  LoRA 모델 경로: {LORA_DIR}")

    # Ollama 상태 확인
    ollama_status = check_ollama_available()
    console.print(f"  Ollama 상태: {'[green]실행 중[/green]' if ollama_status else '[yellow]미실행[/yellow]'}")

    # ---- 디렉토리 생성 ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GGUF_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 각 양자화 방식별 실험 실행 ----
    results: List[QuantExperimentResult] = []

    for method_key in tqdm(QUANT_METHODS, desc="양자화 실험", unit="method"):
        method_info = QUANT_METHODS[method_key]
        result = run_single_experiment(
            method_key, method_info, config, serve_config, dry_run=args.dry_run
        )
        results.append(result)

    # ---- 비교 결과 출력 ----
    console.print(f"\n[bold magenta]{'=' * 50}[/bold magenta]")
    console.print("[bold magenta]  전체 비교 결과[/bold magenta]")
    console.print(f"[bold magenta]{'=' * 50}[/bold magenta]")

    print_comparison_table(results)

    # ---- 비교 차트 저장 ----
    save_comparison_chart(results)
    console.print(f"[bold green]비교 차트 저장 완료:[/bold green] {CHART_PATH}")

    # ---- 권장 양자화 방식 안내 ----
    console.print()
    console.print(Panel(
        "[bold]양자화 방식 선택 가이드[/bold]\n\n"
        "[cyan]Q4_K_M[/cyan]: VRAM/디스크 절약이 중요할 때 (모바일, 엣지 기기)\n"
        "[cyan]Q5_K_M[/cyan]: 크기와 품질의 균형 (일반적인 데스크톱 사용)\n"
        "[cyan]Q8_0[/cyan]:   품질이 가장 중요할 때 (서버 환경, 충분한 리소스)\n\n"
        f"차트 저장 경로: {CHART_PATH}",
        title="[bold green]실험 완료 요약[/bold green]",
        border_style="green",
    ))


# ============================================================
# 이 파일이 직접 실행될 때만 main()을 호출합니다.
# ============================================================
if __name__ == "__main__":
    main()
