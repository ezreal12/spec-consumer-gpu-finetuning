"""
05_convert_gguf.py - 파인튜닝된 LoRA 모델을 GGUF 형식으로 변환하는 스크립트

이 스크립트는 다음 작업을 수행합니다:
1. 파인튜닝된 LoRA 어댑터를 로드합니다 (models/sft-dnd-lora)
2. 베이스 모델과 LoRA 어댑터를 병합합니다 (merge_and_unload)
3. Unsloth의 save_pretrained_gguf()를 사용하여 GGUF 형식으로 변환합니다
   - Q4_K_M: 크기와 품질의 균형이 좋은 추천 양자화 방식
   - Q8_0: 품질을 우선시하는 고품질 양자화 방식
4. 변환된 GGUF 파일을 models/gguf/ 디렉토리에 저장합니다
5. 원본 대비 압축률 등 변환 결과를 보기 좋게 출력합니다
6. Ollama에서 바로 사용할 수 있는 Modelfile을 자동 생성합니다

사용법:
    python scripts/05_convert_gguf.py

필수 패키지:
    - unsloth: LoRA 모델 로드 및 GGUF 변환
    - torch: PyTorch (GPU 연산)
    - rich: 터미널 출력 포맷팅 (표, 색상 등)
"""

import os
import sys
import time
from pathlib import Path

# ============================================================
# rich 라이브러리 임포트
# rich는 터미널에 예쁜 표, 색상, 진행 표시줄 등을 출력하는 라이브러리입니다.
# ============================================================
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

# 콘솔 객체 생성 - 이후 모든 출력은 이 객체를 통해 수행합니다
console = Console()

# ============================================================
# 프로젝트 경로 설정
# 모든 경로는 프로젝트 루트(이 스크립트의 상위 디렉토리)를 기준으로 설정합니다.
# ============================================================
# 프로젝트 루트 디렉토리 (scripts/ 폴더의 상위 디렉토리)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# LoRA 어댑터가 저장된 경로 (파인튜닝 결과물)
# 환경변수 LORA_MODEL_DIR로 경로를 오버라이드할 수 있습니다.
# DPO 모델: models/dpo-dnd-lora
# SFT 모델: models/sft-dnd-lora
import os as _os
_env_lora_dir = _os.environ.get("LORA_MODEL_DIR")
if _env_lora_dir:
    LORA_MODEL_DIR = Path(_env_lora_dir)
else:
    # 기본값: DPO 모델 우선, 없으면 SFT 모델 사용
    _dpo_dir = PROJECT_ROOT / "models" / "dpo-dnd-lora"
    _sft_dir = PROJECT_ROOT / "models" / "sft-dnd-lora"
    _sft_subdir = _sft_dir / "lora-adapter"
    if (_dpo_dir / "adapter_config.json").exists():
        LORA_MODEL_DIR = _dpo_dir
    elif (_sft_subdir / "adapter_config.json").exists():
        LORA_MODEL_DIR = _sft_subdir
    else:
        LORA_MODEL_DIR = _sft_dir

# GGUF 변환 결과가 저장될 경로
GGUF_OUTPUT_DIR = PROJECT_ROOT / "models" / "gguf"

# 최대 시퀀스 길이 (모델이 한 번에 처리할 수 있는 토큰 수)
MAX_SEQ_LENGTH = 2048


def get_directory_size_mb(path: Path) -> float:
    """
    디렉토리의 전체 크기를 MB 단위로 계산합니다.

    모든 하위 파일의 크기를 합산하여 반환합니다.
    예: 모델 폴더 안에 여러 .safetensors 파일이 있을 때 전체 크기를 구합니다.

    Args:
        path: 크기를 계산할 디렉토리 경로

    Returns:
        디렉토리 전체 크기 (MB 단위, 소수점 둘째자리)
    """
    total_size = 0
    # rglob("*")은 모든 하위 파일/폴더를 재귀적으로 탐색합니다
    for file in path.rglob("*"):
        if file.is_file():
            total_size += file.stat().st_size
    # 바이트를 MB로 변환 (1MB = 1024 * 1024 바이트)
    return round(total_size / (1024 * 1024), 2)


def get_file_size_mb(path: Path) -> float:
    """
    단일 파일의 크기를 MB 단위로 반환합니다.

    Args:
        path: 크기를 확인할 파일 경로

    Returns:
        파일 크기 (MB 단위, 소수점 둘째자리)
    """
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 2)


def find_gguf_file(output_dir: Path, quantization: str) -> Path | None:
    """
    GGUF 변환 후 생성된 파일을 찾습니다.

    Unsloth가 생성하는 GGUF 파일의 이름 패턴은 다양할 수 있으므로,
    양자화 방식 이름이 포함된 .gguf 파일을 탐색합니다.

    Args:
        output_dir: GGUF 파일이 저장된 디렉토리
        quantization: 양자화 방식 이름 (예: "q4_k_m", "q8_0")

    Returns:
        찾은 GGUF 파일의 경로, 없으면 None
    """
    # 양자화 이름이 포함된 .gguf 파일을 찾습니다
    # 예: unsloth.Q4_K_M.gguf, model-q4_k_m.gguf 등
    for gguf_file in output_dir.glob("*.gguf"):
        if quantization.lower().replace("_", "") in gguf_file.name.lower().replace("_", ""):
            return gguf_file
    # 패턴 매칭이 안 되면 가장 최근 생성된 .gguf 파일을 반환합니다
    gguf_files = sorted(output_dir.glob("*.gguf"), key=lambda f: f.stat().st_mtime, reverse=True)
    if gguf_files:
        return gguf_files[0]
    return None


def validate_environment():
    """
    스크립트 실행에 필요한 환경을 검증합니다.

    확인 항목:
    - LoRA 모델 디렉토리 존재 여부
    - LoRA 모델 파일(adapter_config.json) 존재 여부
    - GPU(CUDA) 사용 가능 여부 (경고만 표시)
    """
    console.print(Panel(
        "[bold cyan]환경 검증 중...[/bold cyan]",
        title="Step 0",
        border_style="cyan",
    ))

    # ── 1) LoRA 모델 디렉토리 확인 ──
    if not LORA_MODEL_DIR.exists():
        console.print(
            f"[bold red]오류: LoRA 모델 디렉토리를 찾을 수 없습니다.[/bold red]\n"
            f"  경로: {LORA_MODEL_DIR}\n\n"
            f"  먼저 파인튜닝 스크립트(04_*.py)를 실행하여\n"
            f"  LoRA 어댑터를 학습시켜야 합니다."
        )
        sys.exit(1)

    # ── 2) adapter_config.json 존재 확인 ──
    # 이 파일은 LoRA 어댑터의 설정 정보를 담고 있으며,
    # 제대로 학습이 완료되었다면 반드시 존재해야 합니다.
    adapter_config = LORA_MODEL_DIR / "adapter_config.json"
    if not adapter_config.exists():
        console.print(
            f"[bold red]오류: LoRA 어댑터 설정 파일을 찾을 수 없습니다.[/bold red]\n"
            f"  경로: {adapter_config}\n\n"
            f"  'models/sft-dnd-lora' 디렉토리에 유효한 LoRA 어댑터가\n"
            f"  저장되어 있는지 확인해주세요."
        )
        sys.exit(1)

    # ── 3) GPU 사용 가능 여부 확인 ──
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            console.print(
                f"  GPU 감지: [green]{gpu_name}[/green] "
                f"(VRAM: {gpu_memory:.1f}GB)"
            )
        else:
            console.print(
                "[yellow]  경고: CUDA GPU를 감지하지 못했습니다.[/yellow]\n"
                "  CPU로 변환이 진행되며, 시간이 오래 걸릴 수 있습니다."
            )
    except ImportError:
        console.print("[bold red]오류: PyTorch가 설치되지 않았습니다.[/bold red]")
        sys.exit(1)

    # ── 4) 원본 모델 크기 출력 ──
    original_size = get_directory_size_mb(LORA_MODEL_DIR)
    console.print(f"  LoRA 모델 경로: [cyan]{LORA_MODEL_DIR}[/cyan]")
    console.print(f"  LoRA 모델 크기: [cyan]{original_size:.2f} MB[/cyan]")
    console.print("[green]  환경 검증 완료![/green]\n")


def load_model():
    """
    파인튜닝된 LoRA 모델을 로드합니다.

    Unsloth의 FastLanguageModel을 사용하여 LoRA 어댑터가 적용된
    모델과 토크나이저를 함께 로드합니다.

    Returns:
        tuple: (model, tokenizer) - 로드된 모델과 토크나이저
    """
    console.print(Panel(
        "[bold cyan]LoRA 모델 로드 중...[/bold cyan]\n"
        f"경로: {LORA_MODEL_DIR}",
        title="Step 1",
        border_style="cyan",
    ))

    try:
        from unsloth import FastLanguageModel

        # FastLanguageModel.from_pretrained()는 베이스 모델 + LoRA 어댑터를
        # 함께 로드합니다. load_in_4bit=True로 메모리를 절약합니다.
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(LORA_MODEL_DIR),  # LoRA 어댑터 경로
            max_seq_length=MAX_SEQ_LENGTH,    # 최대 시퀀스 길이
            load_in_4bit=True,                # 4비트 양자화로 로드 (메모리 절약)
        )
        console.print("[green]  모델 로드 완료![/green]\n")
        return model, tokenizer

    except ImportError:
        console.print(
            "[bold red]오류: unsloth 패키지가 설치되지 않았습니다.[/bold red]\n"
            "  설치 방법: pip install unsloth"
        )
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]오류: 모델 로드 실패[/bold red]\n  {e}")
        sys.exit(1)


def convert_to_gguf(model, tokenizer, quantization: str, output_filename: str):
    """
    모델을 지정된 양자화 방식으로 GGUF 형식으로 변환합니다.

    GGUF(GPT-Generated Unified Format)는 llama.cpp, Ollama 등에서
    사용하는 모델 파일 형식입니다. 양자화를 통해 모델 크기를 줄이면서도
    적절한 품질을 유지할 수 있습니다.

    Args:
        model: 변환할 모델 객체
        tokenizer: 모델에 대응하는 토크나이저
        quantization: 양자화 방식 (예: "q4_k_m", "q8_0")
        output_filename: 출력 GGUF 파일 이름 (확장자 제외)

    Returns:
        tuple: (변환 소요 시간(초), GGUF 파일 경로) 또는 실패 시 (소요 시간, None)
    """
    console.print(Panel(
        f"[bold cyan]GGUF 변환 중: {quantization.upper()}[/bold cyan]\n"
        f"양자화 방식: {quantization}\n"
        f"출력 디렉토리: {GGUF_OUTPUT_DIR}",
        title=f"변환 - {quantization.upper()}",
        border_style="yellow",
    ))

    # 출력 디렉토리가 없으면 생성합니다
    GGUF_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    try:
        # save_pretrained_gguf()는 내부적으로 다음 작업을 수행합니다:
        # 1. LoRA 어댑터를 베이스 모델에 병합 (merge_and_unload)
        # 2. 병합된 모델을 지정된 양자화 방식으로 GGUF 변환
        # 3. 결과 파일을 지정된 디렉토리에 저장
        model.save_pretrained_gguf(
            str(GGUF_OUTPUT_DIR),       # 저장 경로
            tokenizer,                   # 토크나이저 (어휘 정보 포함)
            quantization_method=quantization,  # 양자화 방식
        )

        elapsed = time.time() - start_time

        # 변환된 GGUF 파일 찾기
        gguf_file = find_gguf_file(GGUF_OUTPUT_DIR, quantization)

        if gguf_file:
            # 원하는 파일명으로 이름 변경
            # 예: unsloth.Q4_K_M.gguf -> dnd-expert-q4_k_m.gguf
            target_path = GGUF_OUTPUT_DIR / f"{output_filename}.gguf"
            if gguf_file != target_path:
                gguf_file.rename(target_path)
                gguf_file = target_path

            file_size = get_file_size_mb(gguf_file)
            console.print(
                f"  [green]변환 완료![/green]\n"
                f"  파일: {gguf_file.name}\n"
                f"  크기: {file_size:.2f} MB\n"
                f"  소요 시간: {elapsed:.1f}초\n"
            )
            return elapsed, gguf_file
        else:
            console.print("[yellow]  경고: GGUF 파일을 찾을 수 없습니다.[/yellow]\n")
            return elapsed, None

    except Exception as e:
        elapsed = time.time() - start_time
        console.print(f"[bold red]오류: GGUF 변환 실패 ({quantization})[/bold red]\n  {e}\n")
        return elapsed, None


def create_modelfile(quantization: str, gguf_filename: str):
    """
    Ollama에서 사용할 Modelfile을 생성합니다.

    Modelfile은 Ollama가 모델을 로드할 때 참조하는 설정 파일입니다.
    모델 파일 경로, 생성 파라미터, 시스템 프롬프트, 템플릿 등을 정의합니다.

    사용 방법 (Ollama):
        ollama create dnd-expert -f models/gguf/Modelfile-q4_k_m

    Args:
        quantization: 양자화 방식 이름 (예: "q4_k_m", "q8_0")
        gguf_filename: GGUF 파일 이름 (예: "dnd-expert-q4_k_m.gguf")
    """
    # Modelfile 내용 정의
    # FROM: 사용할 GGUF 모델 파일 경로 (Modelfile과 같은 디렉토리 기준)
    # PARAMETER: 텍스트 생성 시 사용할 파라미터들
    # SYSTEM: 모델의 기본 역할/성격을 정의하는 시스템 프롬프트
    # TEMPLATE: 입력 형식 템플릿 (Llama 3 형식)
    modelfile_content = f"""FROM ./{gguf_filename}

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 2048
PARAMETER stop "<|eot_id|>"

SYSTEM \"\"\"You are a knowledgeable D&D 3.5 Edition rules expert. You provide accurate
rules interpretations, spell descriptions, combat mechanics, and character
building advice based on the D&D 3.5 SRD (System Reference Document).
Always cite specific rules when possible.\"\"\"

TEMPLATE \"\"\"<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{{{{ .System }}}}<|eot_id|><|start_header_id|>user<|end_header_id|>
{{{{ .Prompt }}}}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
\"\"\"
"""

    # Modelfile 저장
    modelfile_path = GGUF_OUTPUT_DIR / f"Modelfile-{quantization}"
    modelfile_path.write_text(modelfile_content, encoding="utf-8")
    console.print(f"  Modelfile 생성: [cyan]{modelfile_path}[/cyan]")


def print_results_table(original_size_mb: float, results: dict):
    """
    변환 결과를 보기 좋은 표 형태로 출력합니다.

    원본 모델 크기, 각 양자화 파일 크기, 압축률 등을 비교하여
    사용자가 한눈에 확인할 수 있도록 합니다.

    Args:
        original_size_mb: 원본 LoRA 모델 디렉토리 크기 (MB)
        results: 변환 결과 딕셔너리
            {양자화이름: {"file": Path, "size_mb": float, "elapsed": float}}
    """
    # ── 결과 요약 표 ──
    table = Table(
        title="GGUF 변환 결과 요약",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )

    # 표 열(column) 정의
    table.add_column("항목", style="cyan", justify="left", min_width=20)
    table.add_column("파일명", style="white", justify="left", min_width=25)
    table.add_column("크기 (MB)", style="green", justify="right", min_width=12)
    table.add_column("압축률", style="yellow", justify="right", min_width=10)
    table.add_column("소요 시간", style="blue", justify="right", min_width=10)

    # 원본 모델 행 추가
    table.add_row(
        "원본 (LoRA 모델)",
        str(LORA_MODEL_DIR.name),
        f"{original_size_mb:.2f}",
        "-",
        "-",
    )
    table.add_section()  # 구분선 추가

    # 각 양자화 결과 행 추가
    for quant_name, result in results.items():
        if result["file"] is not None:
            size_mb = result["size_mb"]
            # 압축률 계산: 양자화 파일 크기 / 원본 크기 * 100
            # 원본 크기가 0이면 나눗셈 오류 방지
            if original_size_mb > 0:
                ratio = f"{(size_mb / original_size_mb) * 100:.1f}%"
            else:
                ratio = "N/A"
            elapsed = f"{result['elapsed']:.1f}초"
            filename = result["file"].name
        else:
            size_mb = 0
            ratio = "실패"
            elapsed = f"{result['elapsed']:.1f}초"
            filename = "(변환 실패)"

        # 추천 양자화 방식에는 표시를 추가합니다
        label = quant_name.upper()
        if quant_name == "q4_k_m":
            label += " (추천)"

        table.add_row(label, filename, f"{size_mb:.2f}", ratio, elapsed)

    console.print()
    console.print(table)


def print_usage_guide(results: dict):
    """
    변환 완료 후 Ollama 사용 방법을 안내합니다.

    사용자가 바로 따라할 수 있도록 구체적인 명령어를 포함합니다.

    Args:
        results: 변환 결과 딕셔너리
    """
    # 성공한 양자화 목록 필터링
    successful = {k: v for k, v in results.items() if v["file"] is not None}

    if not successful:
        console.print("[bold red]변환에 성공한 파일이 없습니다.[/bold red]")
        return

    # 사용 안내 패널 생성
    usage_lines = [
        "[bold]Ollama에서 모델 사용하기:[/bold]\n",
    ]

    for quant_name in successful:
        usage_lines.append(
            f"  [cyan]# {quant_name.upper()} 모델 등록[/cyan]\n"
            f"  ollama create dnd-expert-{quant_name} "
            f"-f {GGUF_OUTPUT_DIR}/Modelfile-{quant_name}\n"
        )

    usage_lines.append(
        "\n[bold]모델 실행:[/bold]\n"
        "  ollama run dnd-expert-q4_k_m\n"
        "\n[bold]대화 예시:[/bold]\n"
        '  >>> "Fireball 주문의 데미지와 범위를 알려줘"\n'
        '  >>> "5레벨 파이터의 추천 특기(feat)는?"\n'
    )

    console.print(Panel(
        "\n".join(usage_lines),
        title="사용 안내",
        border_style="green",
        padding=(1, 2),
    ))


def main():
    """
    메인 함수 - GGUF 변환의 전체 과정을 순서대로 실행합니다.

    실행 순서:
    1. 환경 검증 (모델 파일, GPU 등 확인)
    2. LoRA 모델 로드
    3. Q4_K_M 양자화로 GGUF 변환
    4. Q8_0 양자화로 GGUF 변환
    5. Ollama Modelfile 생성
    6. 결과 요약 출력
    7. 사용 방법 안내
    """
    console.print(Panel(
        "[bold white]GGUF 변환 스크립트[/bold white]\n\n"
        "파인튜닝된 LoRA 모델을 GGUF 형식으로 변환합니다.\n"
        "GGUF는 llama.cpp, Ollama 등에서 사용하는 경량 모델 형식입니다.\n\n"
        "[dim]Q4_K_M: 크기/품질 균형 (추천) | Q8_0: 고품질[/dim]",
        title="D&D 3.5 Expert - GGUF Converter",
        border_style="bright_blue",
        padding=(1, 2),
    ))

    # ── Step 0: 환경 검증 ──
    validate_environment()

    # 원본 모델 크기 기록 (나중에 압축률 계산에 사용)
    original_size_mb = get_directory_size_mb(LORA_MODEL_DIR)

    # ── Step 1: 모델 로드 ──
    model, tokenizer = load_model()

    # ── Step 2: GGUF 변환 ──
    # 변환할 양자화 방식 목록
    # 각 항목: (양자화 방식 이름, 출력 파일명)
    # 모델 유형에 따라 출력 파일명 결정
    _model_prefix = "dnd-expert-dpo" if "dpo" in str(LORA_MODEL_DIR) else "dnd-expert"
    quantization_configs = [
        ("q4_k_m", f"{_model_prefix}-q4_k_m"),  # 추천: 크기/품질 균형
        ("q8_0", f"{_model_prefix}-q8_0"),       # 고품질
    ]

    # 변환 결과를 저장할 딕셔너리
    results = {}

    for quant_method, output_name in quantization_configs:
        elapsed, gguf_file = convert_to_gguf(model, tokenizer, quant_method, output_name)

        # 결과 기록
        results[quant_method] = {
            "file": gguf_file,
            "size_mb": get_file_size_mb(gguf_file) if gguf_file else 0,
            "elapsed": elapsed,
        }

    # ── Step 3: Ollama Modelfile 생성 ──
    console.print(Panel(
        "[bold cyan]Ollama Modelfile 생성 중...[/bold cyan]",
        title="Step 3",
        border_style="cyan",
    ))

    for quant_method, output_name in quantization_configs:
        if results[quant_method]["file"] is not None:
            create_modelfile(quant_method, f"{output_name}.gguf")

    console.print()

    # ── Step 4: 결과 요약 ──
    print_results_table(original_size_mb, results)

    # ── Step 5: 사용 안내 ──
    print_usage_guide(results)

    # ── 완료 메시지 ──
    # 성공/실패 개수 집계
    success_count = sum(1 for r in results.values() if r["file"] is not None)
    total_count = len(results)

    if success_count == total_count:
        console.print(Panel(
            f"[bold green]모든 변환이 성공적으로 완료되었습니다! "
            f"({success_count}/{total_count})[/bold green]\n"
            f"출력 디렉토리: {GGUF_OUTPUT_DIR}",
            border_style="green",
        ))
    elif success_count > 0:
        console.print(Panel(
            f"[bold yellow]일부 변환이 완료되었습니다. "
            f"({success_count}/{total_count})[/bold yellow]\n"
            f"출력 디렉토리: {GGUF_OUTPUT_DIR}",
            border_style="yellow",
        ))
    else:
        console.print(Panel(
            "[bold red]모든 변환이 실패했습니다. "
            "위의 오류 메시지를 확인해주세요.[/bold red]",
            border_style="red",
        ))
        sys.exit(1)


# ============================================================
# 스크립트 진입점
# 이 파일이 직접 실행될 때만 main() 함수를 호출합니다.
# (다른 파일에서 import할 때는 실행되지 않음)
# ============================================================
if __name__ == "__main__":
    main()
