#!/usr/bin/env python3
"""
============================================================
QLoRA SFT 파인튜닝 학습 스크립트
============================================================
이 스크립트는 Unsloth + QLoRA를 사용하여 LLM을 SFT(Supervised Fine-Tuning)
방식으로 파인튜닝합니다.

주요 기능:
  - configs/train_sft.yaml에서 모든 설정을 로드
  - 4-bit 양자화(QLoRA)로 메모리 효율적인 학습
  - MLflow를 통한 실험 추적
  - GPU VRAM/전력 모니터링 (커스텀 콜백)
  - 학습 전후 추론 비교 테스트

사용법:
  python scripts/03_train_sft.py
  python scripts/03_train_sft.py --config configs/train_sft.yaml
============================================================
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table
from rich import box

# ============================================================
# 전역 설정
# ============================================================
# Rich 콘솔: 터미널에 예쁘게 출력하기 위한 라이브러리
console = Console()

# 프로젝트 루트 디렉토리 (이 스크립트 기준으로 한 단계 위)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# 유틸리티 함수들
# ============================================================
def load_config(config_path: str) -> dict:
    """
    YAML 설정 파일을 읽어서 딕셔너리(dict)로 반환합니다.

    Args:
        config_path: YAML 파일 경로 (예: "configs/train_sft.yaml")

    Returns:
        설정값이 담긴 딕셔너리
    """
    config_file = Path(config_path)

    # 상대 경로인 경우, 프로젝트 루트 기준으로 절대 경로 변환
    if not config_file.is_absolute():
        config_file = PROJECT_ROOT / config_file

    if not config_file.exists():
        console.print(f"[red bold]오류: 설정 파일을 찾을 수 없습니다: {config_file}[/]")
        sys.exit(1)

    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    console.print(f"[green]설정 파일 로드 완료:[/] {config_file}")
    return config


def get_gpu_info() -> dict:
    """
    nvidia-smi 명령어를 호출하여 GPU 정보를 가져옵니다.

    Returns:
        GPU 정보 딕셔너리 (VRAM 사용량, 전력 사용량, 온도 등)
        GPU가 없으면 빈 딕셔너리 반환
    """
    try:
        # nvidia-smi에서 필요한 정보만 CSV 형태로 가져오기
        # --query-gpu: 어떤 정보를 가져올지 지정
        # --format=csv,noheader,nounits: CSV 형태, 헤더 없이, 단위 없이
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,power.draw,power.limit,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,  # 출력을 캡처 (화면에 안 보이게)
            text=True,  # 결과를 문자열로 받기
            timeout=5,  # 5초 안에 응답 없으면 타임아웃
        )

        if result.returncode != 0:
            return {}

        # CSV 파싱: "GPU Name, 1234, 8192, 150.0, 300.0, 65, 95" 형태
        values = [v.strip() for v in result.stdout.strip().split(",")]
        if len(values) >= 7:
            return {
                "gpu_name": values[0],
                "vram_used_mb": float(values[1]),
                "vram_total_mb": float(values[2]),
                "power_draw_w": float(values[3]),
                "power_limit_w": float(values[4]),
                "temperature_c": float(values[5]),
                "gpu_utilization_pct": float(values[6]),
            }
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        # nvidia-smi가 없거나 에러 발생 시
        pass

    return {}


def print_gpu_status(title: str = "GPU 상태"):
    """
    현재 GPU 상태를 보기 좋게 출력합니다.

    Args:
        title: 출력 패널의 제목
    """
    gpu_info = get_gpu_info()

    if not gpu_info:
        console.print("[yellow]GPU 정보를 가져올 수 없습니다. (nvidia-smi 미설치 또는 GPU 없음)[/]")
        return

    # VRAM 사용률 계산
    vram_pct = (gpu_info["vram_used_mb"] / gpu_info["vram_total_mb"]) * 100

    table = Table(title=title, box=box.ROUNDED)
    table.add_column("항목", style="cyan")
    table.add_column("값", style="green")

    table.add_row("GPU 모델", gpu_info["gpu_name"])
    table.add_row(
        "VRAM 사용량",
        f"{gpu_info['vram_used_mb']:.0f} / {gpu_info['vram_total_mb']:.0f} MB ({vram_pct:.1f}%)",
    )
    table.add_row(
        "전력 사용량",
        f"{gpu_info['power_draw_w']:.1f} / {gpu_info['power_limit_w']:.1f} W",
    )
    table.add_row("GPU 온도", f"{gpu_info['temperature_c']:.0f} C")
    table.add_row("GPU 사용률", f"{gpu_info['gpu_utilization_pct']:.0f}%")

    console.print(table)


def print_model_info(model, title: str = "모델 파라미터 정보"):
    """
    모델의 파라미터 수와 학습 가능 파라미터 비율을 출력합니다.
    LoRA를 적용하면 전체 파라미터 중 극히 일부만 학습 대상이 됩니다.

    Args:
        model: 파이토치 모델 객체
        title: 출력 패널의 제목
    """
    # 전체 파라미터 수 계산
    total_params = sum(p.numel() for p in model.parameters())
    # 학습 가능한(requires_grad=True) 파라미터 수 계산
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 비율 계산
    trainable_pct = (trainable_params / total_params) * 100 if total_params > 0 else 0

    table = Table(title=title, box=box.ROUNDED)
    table.add_column("항목", style="cyan")
    table.add_column("값", style="green")

    table.add_row("전체 파라미터 수", f"{total_params:,}")
    table.add_row("학습 가능 파라미터 수", f"{trainable_params:,}")
    table.add_row("학습 가능 비율", f"{trainable_pct:.4f}%")

    # 예상 VRAM 사용량 추정
    # 4-bit 양자화 모델: 파라미터당 약 0.5바이트
    # LoRA 파라미터: fp16이므로 파라미터당 2바이트
    # 옵티마이저 상태: 학습 가능 파라미터의 약 2배 (AdamW 기준)
    base_vram_gb = (total_params * 0.5) / (1024**3)
    lora_vram_gb = (trainable_params * 2) / (1024**3)
    optimizer_vram_gb = (trainable_params * 2 * 2) / (1024**3)  # AdamW: m, v 상태
    gradient_vram_gb = (trainable_params * 2) / (1024**3)
    estimated_total_gb = base_vram_gb + lora_vram_gb + optimizer_vram_gb + gradient_vram_gb

    table.add_row("", "")  # 빈 줄
    table.add_row("[bold]예상 VRAM 사용량[/]", "")
    table.add_row("  베이스 모델 (4-bit)", f"{base_vram_gb:.2f} GB")
    table.add_row("  LoRA 가중치 (fp16)", f"{lora_vram_gb:.4f} GB")
    table.add_row("  옵티마이저 상태 (AdamW)", f"{optimizer_vram_gb:.4f} GB")
    table.add_row("  그래디언트", f"{gradient_vram_gb:.4f} GB")
    table.add_row("  [bold]합계 (추정)[/]", f"[bold]{estimated_total_gb:.2f} GB[/]")

    console.print(table)


def run_inference(model, tokenizer, prompts: list, system_prompt: str, max_new_tokens: int = 256) -> list:
    """
    주어진 프롬프트 목록에 대해 모델 추론을 실행합니다.

    Args:
        model: 추론할 모델
        tokenizer: 토크나이저
        prompts: 질문 문자열 리스트
        system_prompt: 시스템 프롬프트
        max_new_tokens: 생성할 최대 토큰 수

    Returns:
        생성된 답변 문자열 리스트
    """
    # Unsloth의 FastLanguageModel을 추론 모드로 전환
    # 추론 모드에서는 메모리 사용량이 줄고 속도가 빨라집니다
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)

    results = []

    for prompt in prompts:
        # Llama 3 Instruct 형식으로 대화 구성
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        # 토크나이저의 chat template을 사용하여 입력 텍스트 생성
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,  # 아직 토큰화하지 않음 (문자열로 반환)
            add_generation_prompt=True,  # 모델이 답변을 시작할 위치 표시 추가
        )

        # 텍스트를 토큰(숫자)으로 변환하고 GPU로 이동
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

        # 모델로 텍스트 생성
        with torch.no_grad():  # 추론 시에는 그래디언트 계산 불필요 (메모리 절약)
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,  # 낮을수록 일관된 답변, 높을수록 창의적
                top_p=0.9,  # 상위 확률 90%의 토큰만 고려
                do_sample=True,  # 확률적 샘플링 사용 (False면 항상 같은 답변)
                pad_token_id=tokenizer.eos_token_id,  # 패딩 토큰 설정
            )

        # 입력 부분을 제외한 생성된 부분만 디코딩
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        results.append(response.strip())

    return results


# ============================================================
# GPU 모니터링 콜백
# ============================================================
# TrainerCallback: HuggingFace Trainer가 학습 중 특정 시점에 호출하는 함수들의 모음
# on_log: 로깅이 발생할 때마다 호출 (logging_steps마다)
from transformers import TrainerCallback


class GPUMonitorCallback(TrainerCallback):
    """
    학습 중 GPU 사용량(VRAM, 전력)을 주기적으로 기록하는 콜백입니다.

    Trainer가 로그를 기록할 때마다 (logging_steps 간격) 자동으로
    nvidia-smi를 호출하여 GPU 상태를 MLflow에 기록합니다.
    """

    def __init__(self):
        super().__init__()
        # 학습 시작 시간 기록 (총 학습 시간 계산용)
        self.training_start_time = None
        # 최대 VRAM 사용량 추적
        self.peak_vram_mb = 0.0
        # 최대 전력 사용량 추적
        self.peak_power_w = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        """학습이 시작될 때 호출됩니다."""
        self.training_start_time = time.time()
        console.print("[bold green]학습을 시작합니다...[/]")

    def on_log(self, args, state, control, logs=None, **kwargs):
        """
        로그가 기록될 때마다 호출됩니다.
        nvidia-smi로 GPU 정보를 가져와서 MLflow에 기록합니다.
        """
        gpu_info = get_gpu_info()

        if not gpu_info:
            return  # GPU 정보를 가져올 수 없으면 건너뛰기

        # 최대값 업데이트
        self.peak_vram_mb = max(self.peak_vram_mb, gpu_info["vram_used_mb"])
        self.peak_power_w = max(self.peak_power_w, gpu_info["power_draw_w"])

        # MLflow에 GPU 메트릭 기록
        try:
            import mlflow

            step = state.global_step
            mlflow.log_metrics(
                {
                    "gpu/vram_used_mb": gpu_info["vram_used_mb"],
                    "gpu/vram_total_mb": gpu_info["vram_total_mb"],
                    "gpu/vram_usage_pct": (gpu_info["vram_used_mb"] / gpu_info["vram_total_mb"]) * 100,
                    "gpu/power_draw_w": gpu_info["power_draw_w"],
                    "gpu/temperature_c": gpu_info["temperature_c"],
                    "gpu/utilization_pct": gpu_info["gpu_utilization_pct"],
                },
                step=step,
            )
        except Exception:
            # MLflow 기록 실패는 학습에 영향을 주지 않도록 무시
            pass

        # 터미널에도 간단히 출력
        vram_pct = (gpu_info["vram_used_mb"] / gpu_info["vram_total_mb"]) * 100
        if state.global_step % (args.logging_steps * 5) == 0:
            # 5번에 한 번만 상세 출력 (너무 자주 출력하면 로그가 지저분해짐)
            console.print(
                f"  [dim]Step {state.global_step} | "
                f"VRAM: {gpu_info['vram_used_mb']:.0f}/{gpu_info['vram_total_mb']:.0f}MB ({vram_pct:.1f}%) | "
                f"Power: {gpu_info['power_draw_w']:.0f}W | "
                f"Temp: {gpu_info['temperature_c']:.0f}C[/]"
            )

    def on_train_end(self, args, state, control, **kwargs):
        """학습이 끝났을 때 호출됩니다."""
        elapsed = time.time() - self.training_start_time if self.training_start_time else 0

        console.print(Panel(
            f"[bold]학습 완료![/]\n"
            f"총 학습 시간: {elapsed / 60:.1f}분\n"
            f"최대 VRAM 사용량: {self.peak_vram_mb:.0f} MB\n"
            f"최대 전력 사용량: {self.peak_power_w:.1f} W",
            title="GPU 모니터링 요약",
            border_style="green",
        ))


# ============================================================
# 데이터셋 로드 함수
# ============================================================
def load_dataset_for_training(config: dict):
    """
    학습용 데이터셋을 로드합니다.

    02_prepare_data.py에서 전처리한 데이터를 불러옵니다.
    데이터셋이 없으면 에러 메시지를 출력하고 종료합니다.

    Args:
        config: 설정 딕셔너리

    Returns:
        (train_dataset, eval_dataset) 튜플
    """
    # 데이터셋 경로 설정
    dataset_dir = Path(config.get("dataset_dir", "data/processed/dnd-mechanics-chat"))
    if not dataset_dir.is_absolute():
        dataset_dir = PROJECT_ROOT / dataset_dir

    train_path = dataset_dir / "train"
    eval_path = dataset_dir / "validation"

    # 데이터셋 존재 확인
    if not train_path.exists():
        console.print(
            f"[red bold]오류: 학습 데이터셋을 찾을 수 없습니다: {train_path}[/]\n"
            f"[yellow]먼저 02_prepare_data.py를 실행하여 데이터셋을 준비하세요.[/]"
        )
        sys.exit(1)

    # Arrow 형식 데이터셋 로드
    console.print(f"[cyan]학습 데이터셋 로드 중:[/] {train_path}")
    train_dataset = load_from_disk(str(train_path))
    console.print(f"  학습 데이터: {len(train_dataset):,}개 샘플")

    eval_dataset = None
    if eval_path.exists():
        console.print(f"[cyan]평가 데이터셋 로드 중:[/] {eval_path}")
        eval_dataset = load_from_disk(str(eval_path))
        console.print(f"  평가 데이터: {len(eval_dataset):,}개 샘플")
    else:
        console.print("[yellow]평가 데이터셋이 없습니다. 학습 데이터만 사용합니다.[/]")

    return train_dataset, eval_dataset


# ============================================================
# 메인 학습 함수
# ============================================================
def main():
    """
    QLoRA SFT 파인튜닝의 전체 흐름을 실행합니다.

    순서:
      1. 설정 로드
      2. GPU 확인
      3. 데이터셋 로드
      4. 모델 로드 (4-bit 양자화)
      5. LoRA 어댑터 부착
      6. 학습 전 베이스 모델 추론 테스트
      7. SFTTrainer로 학습
      8. 학습 후 파인튜닝 모델 추론 테스트
      9. 모델 및 토크나이저 저장
      10. 결과 요약 출력
    """

    # ----------------------------------------------------------
    # 0. 시작 시간 기록 및 인자 파싱
    # ----------------------------------------------------------
    total_start_time = time.time()

    parser = argparse.ArgumentParser(description="QLoRA SFT 파인튜닝 학습 스크립트")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_sft.yaml",
        help="학습 설정 YAML 파일 경로 (기본값: configs/train_sft.yaml)",
    )
    args = parser.parse_args()

    # 멋진 시작 배너 출력
    console.print(Panel(
        "[bold cyan]QLoRA SFT 파인튜닝 학습 스크립트[/]\n"
        f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        title="D&D 3.5 Edition 규칙 전문가 파인튜닝",
        border_style="cyan",
    ))

    # ----------------------------------------------------------
    # 1. 설정 파일 로드
    # ----------------------------------------------------------
    console.rule("[bold]1단계: 설정 파일 로드")
    config = load_config(args.config)

    # 설정값을 보기 좋게 출력
    config_table = Table(title="학습 설정", box=box.ROUNDED)
    config_table.add_column("설정 항목", style="cyan")
    config_table.add_column("값", style="green")

    # 주요 설정만 표시
    display_keys = [
        ("model_name", "모델 이름"),
        ("max_seq_length", "최대 시퀀스 길이"),
        ("learning_rate", "학습률"),
        ("num_train_epochs", "에폭 수"),
        ("per_device_train_batch_size", "배치 크기 (GPU당)"),
        ("gradient_accumulation_steps", "그래디언트 누적 스텝"),
        ("lora_r", "LoRA 랭크 (r)"),
        ("lora_alpha", "LoRA 알파"),
        ("lora_dropout", "LoRA 드롭아웃"),
        ("output_dir", "출력 디렉토리"),
    ]
    for key, label in display_keys:
        if key in config:
            config_table.add_row(label, str(config[key]))

    console.print(config_table)

    # ----------------------------------------------------------
    # 2. GPU 확인
    # ----------------------------------------------------------
    console.rule("[bold]2단계: GPU 환경 확인")

    if not torch.cuda.is_available():
        console.print(Panel(
            "[red bold]GPU를 사용할 수 없습니다![/]\n\n"
            "이 스크립트는 NVIDIA GPU가 필요합니다.\n"
            "다음을 확인하세요:\n"
            "  1. NVIDIA GPU가 설치되어 있는지\n"
            "  2. CUDA 드라이버가 설치되어 있는지\n"
            "  3. PyTorch가 CUDA 지원 버전인지",
            title="GPU 오류",
            border_style="red",
        ))
        sys.exit(1)

    console.print(f"[green]CUDA 사용 가능[/] (PyTorch CUDA 버전: {torch.version.cuda})")
    console.print(f"[green]사용 GPU:[/] {torch.cuda.get_device_name(0)}")
    print_gpu_status("학습 전 GPU 상태")

    # ----------------------------------------------------------
    # 3. 데이터셋 로드
    # ----------------------------------------------------------
    console.rule("[bold]3단계: 데이터셋 로드")
    train_dataset, eval_dataset = load_dataset_for_training(config)

    # 데이터 샘플 미리보기 (첫 번째 샘플의 일부)
    if len(train_dataset) > 0:
        sample = train_dataset[0]
        if "text" in sample:
            preview = sample["text"][:300]
            console.print(Panel(
                f"{preview}...",
                title="데이터 샘플 미리보기 (첫 번째)",
                border_style="dim",
            ))

    # ----------------------------------------------------------
    # 4. 모델 로드 (4-bit 양자화)
    # ----------------------------------------------------------
    console.rule("[bold]4단계: 모델 로드 (4-bit 양자화)")

    # Unsloth: HuggingFace Transformers를 감싸서 학습 속도를 2배 이상 높여주는 라이브러리
    # 4-bit 양자화: 모델의 가중치를 32-bit에서 4-bit로 압축 (메모리 약 8배 절약)
    from unsloth import FastLanguageModel

    console.print(f"[cyan]모델 로드 중:[/] {config['model_name']}")
    console.print("[dim]4-bit 양자화 적용 중... (처음 실행 시 모델 다운로드에 시간이 걸립니다)[/]")

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config["model_name"],
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config.get("load_in_4bit", True),  # 4-bit 양자화 활성화
            dtype=None,  # 자동으로 최적의 dtype 선택 (GPU에 따라 bf16/fp16)
        )
        console.print("[green]모델 로드 완료![/]")
    except Exception as e:
        console.print(Panel(
            f"[red bold]모델 로드 실패![/]\n\n"
            f"에러: {e}\n\n"
            f"가능한 원인:\n"
            f"  1. VRAM이 부족합니다 (최소 6GB 필요)\n"
            f"  2. 모델 이름이 잘못되었습니다: {config['model_name']}\n"
            f"  3. 인터넷 연결이 필요합니다 (모델 다운로드)\n"
            f"  4. HuggingFace 토큰이 필요할 수 있습니다 (huggingface-cli login)",
            title="모델 로드 오류",
            border_style="red",
        ))
        sys.exit(1)

    # ----------------------------------------------------------
    # 5. LoRA 어댑터 부착
    # ----------------------------------------------------------
    console.rule("[bold]5단계: LoRA 어댑터 설정")

    # LoRA (Low-Rank Adaptation): 거대 모델의 가중치를 직접 수정하지 않고,
    # 작은 "어댑터" 레이어만 추가하여 학습하는 기법
    # - r (랭크): 어댑터의 크기. 클수록 표현력은 높지만 메모리 사용 증가
    # - alpha: LoRA 스케일링 계수. 보통 r의 2배로 설정
    # - dropout: 과적합 방지를 위한 드롭아웃 비율
    # - target_modules: LoRA를 적용할 레이어들

    target_modules = config.get(
        "target_modules",
        ["q_proj", "k_proj", "v_proj", "o_proj",  # 어텐션 레이어
         "gate_proj", "up_proj", "down_proj"]       # FFN (피드포워드) 레이어
    )

    console.print(f"  LoRA 랭크 (r): {config['lora_r']}")
    console.print(f"  LoRA 알파: {config['lora_alpha']}")
    console.print(f"  LoRA 드롭아웃: {config['lora_dropout']}")
    console.print(f"  대상 모듈: {target_modules}")

    model = FastLanguageModel.get_peft_model(
        model,
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=target_modules,
        use_gradient_checkpointing="unsloth",  # Unsloth 최적화된 그래디언트 체크포인팅
        random_state=42,  # 재현성을 위한 시드값
        use_rslora=False,  # Rank-Stabilized LoRA 비사용 (기본 LoRA 사용)
        loftq_config=None,  # LoftQ 초기화 비사용
    )

    console.print("[green]LoRA 어댑터 부착 완료![/]")

    # 모델 파라미터 정보 출력
    print_model_info(model)
    print_gpu_status("LoRA 적용 후 GPU 상태")

    # ----------------------------------------------------------
    # 6. 학습 전 베이스 모델 추론 테스트
    # ----------------------------------------------------------
    console.rule("[bold]6단계: 학습 전 베이스 모델 추론 테스트")

    # D&D 관련 테스트 질문 3개
    test_prompts = [
        "What is the attack bonus for a level 5 Fighter with 18 Strength using a longsword?",
        "How does the grapple mechanic work in D&D 3.5?",
        "Explain the difference between arcane and divine spellcasting in D&D 3.5 Edition.",
    ]

    test_prompts_ko = [
        "18 힘 능력치를 가진 5레벨 파이터가 장검을 사용할 때 공격 보너스는?",
        "D&D 3.5에서 잡기(grapple) 메카닉은 어떻게 작동하나요?",
        "D&D 3.5 Edition에서 비전(arcane) 주문과 신성(divine) 주문의 차이를 설명해주세요.",
    ]

    system_prompt = config.get(
        "system_prompt",
        "You are a knowledgeable D&D 3.5 Edition rules expert. "
        "Answer questions accurately based on the d20 System Reference Document (SRD)."
    )

    console.print("[cyan]베이스 모델로 테스트 질문에 답변 생성 중...[/]")
    console.print("[dim](학습 전이므로 답변 품질이 낮을 수 있습니다)[/]")

    try:
        base_responses = run_inference(model, tokenizer, test_prompts, system_prompt)

        for i, (q_ko, q_en, resp) in enumerate(zip(test_prompts_ko, test_prompts, base_responses)):
            console.print(Panel(
                f"[bold cyan]질문:[/] {q_ko}\n"
                f"[dim]{q_en}[/]\n\n"
                f"[bold yellow]베이스 모델 답변:[/]\n{resp[:500]}",
                title=f"테스트 {i + 1}/3 (학습 전)",
                border_style="yellow",
            ))
    except Exception as e:
        console.print(f"[yellow]베이스 모델 추론 테스트 건너뜀: {e}[/]")
        base_responses = ["(추론 실패)"] * len(test_prompts)

    # ----------------------------------------------------------
    # 7. MLflow 설정
    # ----------------------------------------------------------
    console.rule("[bold]7단계: MLflow 실험 추적 설정")

    import mlflow

    # MLflow: 머신러닝 실험을 추적하고 관리하는 도구
    # 학습률, 로스(loss) 변화, 모델 메트릭 등을 자동으로 기록
    mlflow_tracking_uri = str(PROJECT_ROOT / "mlruns")
    mlflow.set_tracking_uri(f"file://{mlflow_tracking_uri}")

    experiment_name = config.get("mlflow_experiment_name", "dnd-sft-finetuning")
    mlflow.set_experiment(experiment_name)

    console.print(f"[green]MLflow 실험 이름:[/] {experiment_name}")
    console.print(f"[green]MLflow 추적 URI:[/] file://{mlflow_tracking_uri}")

    # 자동 로깅 활성화: Trainer의 모든 메트릭을 자동으로 MLflow에 기록
    os.environ["MLFLOW_TRACKING_URI"] = f"file://{mlflow_tracking_uri}"
    os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment_name

    # ----------------------------------------------------------
    # 8. SFTTrainer 설정 및 학습 실행
    # ----------------------------------------------------------
    console.rule("[bold]8단계: SFTTrainer 설정 및 학습 실행")

    from trl import SFTTrainer, SFTConfig

    # 출력 디렉토리 설정
    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # eval 관련 설정: eval 데이터셋이 있을 때만 eval 수행
    eval_strategy = "steps" if eval_dataset is not None else "no"

    # SFTConfig: SFT 학습에 필요한 모든 하이퍼파라미터를 담는 설정 객체
    sft_config = SFTConfig(
        output_dir=str(output_dir),

        # --- 학습 스케줄 ---
        num_train_epochs=config["num_train_epochs"],         # 전체 데이터를 몇 번 반복할지
        per_device_train_batch_size=config["per_device_train_batch_size"],  # GPU당 배치 크기
        gradient_accumulation_steps=config["gradient_accumulation_steps"],  # 그래디언트 누적 횟수
        # 실제 배치 크기 = per_device_batch_size * gradient_accumulation_steps
        # 예: 2 * 4 = 8 (VRAM이 적을 때 큰 배치 효과)

        # --- 학습률 설정 ---
        learning_rate=config["learning_rate"],       # 학습률 (얼마나 빠르게 학습할지)
        warmup_ratio=config["warmup_ratio"],         # 워밍업 비율 (처음에 학습률을 서서히 올림)
        weight_decay=config["weight_decay"],         # 가중치 감쇠 (과적합 방지)
        lr_scheduler_type=config["lr_scheduler_type"],  # 학습률 스케줄러 (cosine: 코사인 곡선으로 감소)

        # --- 로깅/저장 설정 ---
        logging_steps=config["logging_steps"],       # 몇 스텝마다 로그 출력
        save_steps=config["save_steps"],             # 몇 스텝마다 체크포인트 저장
        eval_steps=config.get("eval_steps", config["save_steps"]),  # 몇 스텝마다 평가
        eval_strategy=eval_strategy,                 # 평가 전략
        save_total_limit=config.get("save_total_limit", 3),  # 체크포인트 최대 보관 수

        # --- 정밀도 설정 ---
        # bf16: bfloat16 (최신 GPU에서 지원, fp16보다 안정적)
        # fp16: float16 (구형 GPU용)
        fp16=config.get("fp16", not torch.cuda.is_bf16_supported()),
        bf16=config.get("bf16", torch.cuda.is_bf16_supported()),

        # --- MLflow 연동 ---
        report_to="mlflow",  # 학습 메트릭을 MLflow로 보고

        # --- SFT 전용 설정 ---
        dataset_text_field="text",           # 데이터셋에서 텍스트 필드 이름
        max_seq_length=config["max_seq_length"],  # 최대 시퀀스 길이

        # --- 기타 ---
        seed=42,                           # 재현성을 위한 시드
        optim="adamw_8bit",               # 8-bit AdamW 옵티마이저 (메모리 절약)
        packing=False,                     # 시퀀스 패킹 비사용 (여러 샘플을 하나로 묶는 기법)
        load_best_model_at_end=True if eval_dataset is not None else False,
    )

    # GPU 모니터링 콜백 생성
    gpu_callback = GPUMonitorCallback()

    # SFTTrainer 생성
    # SFTTrainer: HuggingFace Trainer를 SFT에 특화시킨 클래스
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
        callbacks=[gpu_callback],  # GPU 모니터링 콜백 추가
    )

    # 학습 전 최종 GPU 상태 확인
    print_gpu_status("학습 직전 GPU 상태")

    # VRAM 부족 가능성 경고
    gpu_info = get_gpu_info()
    if gpu_info:
        vram_free_mb = gpu_info["vram_total_mb"] - gpu_info["vram_used_mb"]
        if vram_free_mb < 1000:  # 남은 VRAM이 1GB 미만
            console.print(Panel(
                f"[yellow bold]경고: 남은 VRAM이 {vram_free_mb:.0f}MB로 적습니다.[/]\n"
                f"학습 중 OOM(Out of Memory) 에러가 발생할 수 있습니다.\n\n"
                f"해결 방법:\n"
                f"  1. per_device_train_batch_size를 1로 줄이기\n"
                f"  2. max_seq_length를 줄이기 (현재: {config['max_seq_length']})\n"
                f"  3. gradient_checkpointing 활성화 확인",
                title="VRAM 경고",
                border_style="yellow",
            ))

    # 학습 실행!
    console.print("\n[bold green]>>> 학습을 시작합니다! <<<[/]\n")

    try:
        train_result = trainer.train()
    except torch.cuda.OutOfMemoryError:
        console.print(Panel(
            "[red bold]VRAM 부족 (Out of Memory) 에러 발생![/]\n\n"
            "다음 설정을 조정하세요:\n"
            "  1. per_device_train_batch_size를 줄이기 (현재: "
            f"{config['per_device_train_batch_size']})\n"
            f"  2. max_seq_length를 줄이기 (현재: {config['max_seq_length']})\n"
            "  3. gradient_accumulation_steps를 늘리기\n"
            "  4. lora_r 값을 줄이기",
            title="OOM 에러",
            border_style="red",
        ))
        sys.exit(1)
    except Exception as e:
        console.print(f"[red bold]학습 중 에러 발생:[/] {e}")
        raise

    # ----------------------------------------------------------
    # 9. 모델 저장
    # ----------------------------------------------------------
    console.rule("[bold]9단계: 모델 및 토크나이저 저장")

    # LoRA 어댑터만 저장 (전체 모델이 아님!)
    # LoRA는 수십~수백 MB로 매우 작은 크기
    lora_output_dir = output_dir / "lora-adapter"
    lora_output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[cyan]LoRA 어댑터 저장 중:[/] {lora_output_dir}")
    model.save_pretrained(str(lora_output_dir))

    console.print(f"[cyan]토크나이저 저장 중:[/] {lora_output_dir}")
    tokenizer.save_pretrained(str(lora_output_dir))

    # 저장된 파일 크기 확인
    total_size = sum(f.stat().st_size for f in lora_output_dir.rglob("*") if f.is_file())
    console.print(f"[green]저장 완료![/] 총 크기: {total_size / (1024 * 1024):.1f} MB")

    # ----------------------------------------------------------
    # 10. 학습 후 파인튜닝 모델 추론 테스트
    # ----------------------------------------------------------
    console.rule("[bold]10단계: 학습 후 파인튜닝 모델 추론 테스트")

    console.print("[cyan]파인튜닝된 모델로 테스트 질문에 답변 생성 중...[/]")

    try:
        finetuned_responses = run_inference(model, tokenizer, test_prompts, system_prompt)

        for i, (q_ko, q_en, base_resp, ft_resp) in enumerate(
            zip(test_prompts_ko, test_prompts, base_responses, finetuned_responses)
        ):
            console.print(Panel(
                f"[bold cyan]질문:[/] {q_ko}\n"
                f"[dim]{q_en}[/]\n\n"
                f"[bold yellow]학습 전 (베이스 모델):[/]\n{base_resp[:300]}\n\n"
                f"[bold green]학습 후 (파인튜닝 모델):[/]\n{ft_resp[:300]}",
                title=f"테스트 {i + 1}/3 (전후 비교)",
                border_style="green",
            ))
    except Exception as e:
        console.print(f"[yellow]파인튜닝 모델 추론 테스트 건너뜀: {e}[/]")

    # ----------------------------------------------------------
    # 11. 학습 결과 요약
    # ----------------------------------------------------------
    console.rule("[bold]학습 결과 요약")

    total_elapsed = time.time() - total_start_time

    # 학습 메트릭 추출
    train_loss = train_result.training_loss if hasattr(train_result, "training_loss") else "N/A"
    metrics = train_result.metrics if hasattr(train_result, "metrics") else {}

    summary_table = Table(title="학습 결과 요약", box=box.DOUBLE)
    summary_table.add_column("항목", style="cyan bold")
    summary_table.add_column("값", style="green")

    summary_table.add_row("모델", config["model_name"])
    summary_table.add_row("총 소요 시간", f"{total_elapsed / 60:.1f}분 ({total_elapsed:.0f}초)")
    summary_table.add_row(
        "최종 학습 손실 (Loss)",
        f"{train_loss:.4f}" if isinstance(train_loss, float) else str(train_loss),
    )
    summary_table.add_row("에폭 수", str(config["num_train_epochs"]))
    summary_table.add_row(
        "총 학습 스텝",
        str(metrics.get("train_steps", metrics.get("total_flos", "N/A"))),
    )
    summary_table.add_row(
        "실효 배치 크기",
        str(config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]),
    )
    summary_table.add_row("LoRA 어댑터 경로", str(lora_output_dir))
    summary_table.add_row("LoRA 어댑터 크기", f"{total_size / (1024 * 1024):.1f} MB")

    # GPU 모니터링 정보 추가
    if gpu_callback.peak_vram_mb > 0:
        summary_table.add_row("최대 VRAM 사용량", f"{gpu_callback.peak_vram_mb:.0f} MB")
    if gpu_callback.peak_power_w > 0:
        summary_table.add_row("최대 전력 사용량", f"{gpu_callback.peak_power_w:.1f} W")

    console.print(summary_table)

    # 최종 GPU 상태 출력
    print_gpu_status("학습 완료 후 GPU 상태")

    console.print(Panel(
        f"[bold green]파인튜닝이 성공적으로 완료되었습니다![/]\n\n"
        f"LoRA 어댑터 저장 위치: {lora_output_dir}\n"
        f"MLflow 실험 기록: file://{mlflow_tracking_uri}\n\n"
        f"[dim]다음 단계: 04_evaluate.py로 모델 성능을 평가하세요.[/]",
        title="완료",
        border_style="green",
    ))


# ============================================================
# 스크립트 실행 진입점
# ============================================================
if __name__ == "__main__":
    main()
