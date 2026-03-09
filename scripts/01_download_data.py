#!/usr/bin/env python3
"""
01_download_data.py - D&D 3.5 Mechanics 데이터셋 다운로드 및 탐색

이 스크립트는 HuggingFace에서 D&D 3.5 규칙 QA 데이터셋을 다운로드하고,
데이터의 구조와 통계를 확인합니다.

D&D 3.5 Mechanics 데이터셋이란?
- 던전 앤 드래곤 3.5판 규칙에 관한 질문-답변 쌍으로 구성된 데이터셋입니다.
- instruction(질문), input(추가 맥락), output(답변) 필드로 구성됩니다.
- 이 데이터를 사용해 LLM을 파인튜닝하면, D&D 규칙에 특화된 AI를 만들 수 있습니다.

사용법:
    python scripts/01_download_data.py
    # 또는
    make download
"""

import os
import sys
from pathlib import Path

# ============================================================
# 프로젝트 루트 경로 설정
# __file__은 현재 스크립트의 경로를 나타냅니다.
# .parent.parent를 통해 scripts/ 폴더의 상위(=프로젝트 루트)로 이동합니다.
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent

# 출력 파일들이 저장될 경로를 미리 정의합니다.
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "dnd-mechanics"       # 데이터셋 저장 경로
OUTPUT_DIR = PROJECT_ROOT / "outputs"                             # 시각화 이미지 저장 경로
HISTOGRAM_PATH = OUTPUT_DIR / "data_length_distribution.png"      # 히스토그램 파일 경로

# HuggingFace 데이터셋 이름 (저장소 경로)
DATASET_NAME = "m0no1/dnd-mechanics-dataset"


def ensure_directories():
    """
    필요한 디렉토리가 없으면 자동으로 생성합니다.

    왜 필요한가요?
    - 데이터를 저장할 폴더가 없으면 에러가 발생합니다.
    - mkdir(parents=True)를 사용하면 중간 폴더도 한꺼번에 만들어 줍니다.
    - exist_ok=True를 사용하면 이미 폴더가 있어도 에러 없이 넘어갑니다.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset():
    """
    HuggingFace Hub에서 D&D Mechanics 데이터셋을 다운로드합니다.

    반환값:
        datasets.DatasetDict: 다운로드된 데이터셋 객체

    에러가 발생할 수 있는 경우:
        - 인터넷 연결이 안 될 때
        - HuggingFace 서버가 응답하지 않을 때
        - 데이터셋 이름이 잘못되었을 때
    """
    from datasets import load_dataset

    console = _get_console()
    console.print(f"\n[bold blue]>>> HuggingFace에서 데이터셋 다운로드 중...[/bold blue]")
    console.print(f"    데이터셋: [cyan]{DATASET_NAME}[/cyan]")

    try:
        # load_dataset()은 HuggingFace Hub에서 데이터를 자동으로 다운로드합니다.
        # 한 번 다운로드하면 캐시에 저장되어 다음에는 더 빠르게 로드됩니다.
        dataset = load_dataset(DATASET_NAME)
        console.print("[bold green]    다운로드 완료![/bold green]\n")
        return dataset

    except Exception as e:
        # 네트워크 오류 등 다운로드 실패 시 사용자에게 알려줍니다.
        console.print(f"[bold red]    다운로드 실패: {e}[/bold red]")
        console.print("[yellow]    인터넷 연결을 확인하고 다시 시도해 주세요.[/yellow]")
        sys.exit(1)  # 프로그램을 에러 코드 1로 종료합니다.


def print_data_structure(dataset):
    """
    데이터셋의 구조(컬럼, 타입, 행 수)를 보기 좋게 출력합니다.

    매개변수:
        dataset: HuggingFace DatasetDict 객체
    """
    from rich.table import Table
    console = _get_console()

    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  1. 데이터 구조 확인[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # 데이터셋에 포함된 split(분할) 정보를 출력합니다.
    # 보통 train, validation, test 등으로 나뉩니다.
    for split_name, split_data in dataset.items():
        console.print(f"[bold]Split: [cyan]{split_name}[/cyan][/bold]")
        console.print(f"  총 행(row) 수: [green]{len(split_data):,}[/green]개\n")

        # ---- 컬럼 정보 테이블 ----
        # 각 컬럼의 이름과 데이터 타입을 표로 보여줍니다.
        col_table = Table(title=f"[{split_name}] 컬럼 정보")
        col_table.add_column("컬럼명", style="cyan", justify="left")
        col_table.add_column("데이터 타입", style="green", justify="left")

        for col_name, col_type in split_data.features.items():
            col_table.add_row(col_name, str(col_type))

        console.print(col_table)
        console.print()  # 빈 줄 추가

    return dataset


def print_examples(dataset):
    """
    데이터셋에서 예시 5개를 표 형태로 출력합니다.

    왜 예시를 확인하나요?
    - 데이터가 어떤 형태인지 직접 눈으로 확인하는 것이 중요합니다.
    - 예상과 다른 형태의 데이터가 있을 수 있기 때문입니다.
    """
    from rich.table import Table
    console = _get_console()

    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  2. 데이터 예시 (상위 5개)[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # 첫 번째 split의 데이터를 사용합니다 (보통 'train').
    split_name = list(dataset.keys())[0]
    data = dataset[split_name]

    # 예시 테이블 생성
    example_table = Table(
        title=f"[{split_name}] 데이터 예시",
        show_lines=True,  # 행 사이에 구분선을 표시합니다.
        expand=True,       # 터미널 너비에 맞춰 확장합니다.
    )

    # 컬럼 헤더 추가
    example_table.add_column("#", style="dim", width=3, justify="right")
    for col_name in data.column_names:
        # max_width를 설정해 너무 긴 텍스트가 표를 깨뜨리지 않도록 합니다.
        example_table.add_column(col_name, style="white", max_width=50, overflow="fold")

    # 상위 5개 행을 테이블에 추가합니다.
    for i in range(min(5, len(data))):
        row = data[i]
        # 각 필드 값을 문자열로 변환하고, 너무 길면 잘라냅니다.
        values = []
        for col_name in data.column_names:
            value = str(row[col_name])
            if len(value) > 150:
                value = value[:147] + "..."  # 150자 이상이면 줄임표 추가
            values.append(value)
        example_table.add_row(str(i + 1), *values)

    console.print(example_table)
    console.print()


def compute_statistics(dataset):
    """
    데이터셋의 텍스트 길이 통계를 계산하고 출력합니다.

    계산하는 통계:
    - instruction(질문) 필드: 평균/최대/최소 글자 수
    - output(답변) 필드: 평균/최대/최소 글자 수
    - input 필드: 비어있는 비율 (%)

    왜 통계가 필요한가요?
    - 파인튜닝 시 토큰 길이 제한을 설정하는 데 참고합니다.
    - 너무 긴 텍스트나 비어있는 데이터를 사전에 파악할 수 있습니다.
    """
    import numpy as np
    from rich.table import Table
    console = _get_console()

    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  3. 데이터 통계[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # 첫 번째 split의 데이터를 사용합니다.
    split_name = list(dataset.keys())[0]
    data = dataset[split_name]

    # ---- instruction 필드 통계 ----
    # 각 instruction의 글자 수를 리스트로 만듭니다.
    instruction_lengths = [len(text) for text in data["instruction"]]
    instruction_lengths = np.array(instruction_lengths)

    # ---- output 필드 통계 ----
    output_lengths = [len(text) for text in data["output"]]
    output_lengths = np.array(output_lengths)

    # ---- input 필드 비어있는 비율 ----
    # input이 None이거나 빈 문자열("")인 경우를 '비어있다'로 판단합니다.
    total_count = len(data)
    empty_input_count = sum(
        1 for text in data["input"]
        if text is None or str(text).strip() == ""
    )
    empty_ratio = (empty_input_count / total_count) * 100 if total_count > 0 else 0

    # ---- 통계 테이블 출력 ----
    stats_table = Table(title="텍스트 길이 통계 (글자 수 기준)")
    stats_table.add_column("필드", style="cyan", justify="left")
    stats_table.add_column("평균 길이", style="green", justify="right")
    stats_table.add_column("최소 길이", style="yellow", justify="right")
    stats_table.add_column("최대 길이", style="red", justify="right")

    stats_table.add_row(
        "instruction (질문)",
        f"{instruction_lengths.mean():.1f}",
        f"{instruction_lengths.min():,}",
        f"{instruction_lengths.max():,}",
    )
    stats_table.add_row(
        "output (답변)",
        f"{output_lengths.mean():.1f}",
        f"{output_lengths.min():,}",
        f"{output_lengths.max():,}",
    )

    console.print(stats_table)
    console.print()

    # input 필드 비어있는 비율을 별도로 출력합니다.
    console.print(
        f"  [bold]input 필드 비어있는 비율:[/bold] "
        f"[yellow]{empty_input_count:,}[/yellow]/{total_count:,}개 "
        f"([red]{empty_ratio:.1f}%[/red])\n"
    )

    # 히스토그램 생성을 위해 instruction 길이 데이터를 반환합니다.
    return instruction_lengths


def save_histogram(instruction_lengths):
    """
    instruction(질문) 텍스트 길이의 분포를 히스토그램으로 시각화하고 저장합니다.

    히스토그램이란?
    - 데이터가 어떤 범위에 얼마나 분포하는지 막대 그래프로 보여줍니다.
    - 예: "100~200자 질문이 가장 많다" 같은 패턴을 한눈에 파악할 수 있습니다.

    매개변수:
        instruction_lengths: instruction 필드의 글자 수 배열 (numpy array)
    """
    import matplotlib
    matplotlib.use("Agg")  # GUI 없는 서버 환경에서도 그래프를 생성할 수 있도록 설정합니다.
    import matplotlib.pyplot as plt
    import numpy as np

    console = _get_console()
    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  4. 길이 분포 히스토그램 생성[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # ---- 그래프 설정 ----
    fig, ax = plt.subplots(figsize=(12, 6))  # 가로 12인치, 세로 6인치 크기

    # 히스토그램 그리기
    # bins=50: 막대를 50개 구간으로 나눕니다.
    # edgecolor: 막대 테두리 색상
    # alpha: 투명도 (0~1, 1이면 불투명)
    ax.hist(
        instruction_lengths,
        bins=50,
        color="#4A90D9",
        edgecolor="#2C3E50",
        alpha=0.85,
    )

    # ---- 그래프 제목 및 축 라벨 ----
    ax.set_title(
        "D&D 3.5 Mechanics - Instruction Length Distribution",
        fontsize=16,
        fontweight="bold",
        pad=15,  # 제목과 그래프 사이 여백
    )
    ax.set_xlabel("Instruction Length (characters)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)

    # ---- 통계 정보를 그래프 안에 텍스트로 표시 ----
    # 평균, 중앙값, 표준편차를 그래프 우측 상단에 표시합니다.
    stats_text = (
        f"Mean: {instruction_lengths.mean():.1f}\n"
        f"Median: {np.median(instruction_lengths):.1f}\n"
        f"Std: {instruction_lengths.std():.1f}\n"
        f"Total: {len(instruction_lengths):,}"
    )
    # bbox: 텍스트 배경 상자 스타일
    ax.text(
        0.97, 0.95,  # x, y 위치 (0~1 비율, 우측 상단)
        stats_text,
        transform=ax.transAxes,  # 좌표를 축 비율로 해석
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8),
    )

    # 그리드(격자선)를 추가하여 읽기 쉽게 합니다.
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # 레이아웃을 자동 조정하여 잘리는 부분이 없도록 합니다.
    plt.tight_layout()

    # ---- PNG 파일로 저장 ----
    # dpi=150: 해상도 설정 (높을수록 선명하지만 파일이 커집니다)
    plt.savefig(str(HISTOGRAM_PATH), dpi=150, bbox_inches="tight")
    plt.close(fig)  # 메모리 해제를 위해 그래프를 닫습니다.

    console.print(
        f"  히스토그램 저장 완료: [green]{HISTOGRAM_PATH.relative_to(PROJECT_ROOT)}[/green]\n"
    )


def save_dataset(dataset):
    """
    다운로드한 데이터셋을 로컬 디스크에 저장합니다.

    save_to_disk()를 사용하면:
    - Arrow 포맷으로 저장되어 빠르게 다시 로드할 수 있습니다.
    - 인터넷 없이도 저장된 데이터를 사용할 수 있습니다.
    - load_from_disk()로 다시 불러올 수 있습니다.

    매개변수:
        dataset: 저장할 DatasetDict 객체
    """
    console = _get_console()
    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  5. 데이터셋 로컬 저장[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    try:
        dataset.save_to_disk(str(DATA_DIR))
        console.print(f"  저장 완료: [green]{DATA_DIR.relative_to(PROJECT_ROOT)}[/green]")

        # 저장된 파일 크기를 계산하여 사용자에게 알려줍니다.
        total_size = sum(
            f.stat().st_size for f in DATA_DIR.rglob("*") if f.is_file()
        )
        # 바이트를 MB로 변환합니다 (1MB = 1024 * 1024 바이트).
        size_mb = total_size / (1024 * 1024)
        console.print(f"  총 용량: [cyan]{size_mb:.2f} MB[/cyan]\n")

    except Exception as e:
        console.print(f"[bold red]  저장 실패: {e}[/bold red]")
        console.print("[yellow]  디스크 용량을 확인해 주세요.[/yellow]\n")
        sys.exit(1)


def print_summary(dataset):
    """
    전체 실행 결과를 요약하여 출력합니다.

    모든 작업이 완료된 후 핵심 정보를 한눈에 볼 수 있도록 정리합니다.
    """
    from rich.panel import Panel
    console = _get_console()

    split_name = list(dataset.keys())[0]
    data = dataset[split_name]

    summary_lines = [
        f"[bold]데이터셋:[/bold]      {DATASET_NAME}",
        f"[bold]Split:[/bold]         {', '.join(dataset.keys())}",
        f"[bold]총 데이터 수:[/bold]  {len(data):,}개",
        f"[bold]컬럼:[/bold]          {', '.join(data.column_names)}",
        "",
        f"[bold]저장 경로:[/bold]",
        f"  데이터셋  -> [green]{DATA_DIR.relative_to(PROJECT_ROOT)}[/green]",
        f"  히스토그램 -> [green]{HISTOGRAM_PATH.relative_to(PROJECT_ROOT)}[/green]",
    ]

    # Panel: rich 라이브러리의 테두리가 있는 박스 형태 출력입니다.
    console.print(
        Panel(
            "\n".join(summary_lines),
            title="[bold green]실행 완료 요약[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )


def _get_console():
    """
    rich Console 객체를 반환합니다.

    rich.Console은 터미널에 색상, 표, 패널 등을 예쁘게 출력해 주는 도구입니다.
    """
    from rich.console import Console
    return Console()


def main():
    """
    메인 실행 함수: 전체 파이프라인을 순서대로 실행합니다.

    실행 순서:
    1. 디렉토리 생성
    2. 데이터셋 다운로드
    3. 데이터 구조 출력
    4. 예시 데이터 출력
    5. 통계 계산 및 출력
    6. 히스토그램 저장
    7. 데이터셋 로컬 저장
    8. 요약 출력
    """
    console = _get_console()
    console.print("\n[bold]=" * 50)
    console.print("[bold blue]  D&D 3.5 Mechanics 데이터셋 다운로드 및 탐색[/bold blue]")
    console.print("[bold]=" * 50)

    # Step 1: 필요한 폴더 생성
    ensure_directories()

    # Step 2: HuggingFace에서 데이터셋 다운로드
    dataset = download_dataset()

    # Step 3: 데이터 구조(컬럼, 타입, 행 수) 확인
    print_data_structure(dataset)

    # Step 4: 예시 데이터 5개를 표 형태로 출력
    print_examples(dataset)

    # Step 5: 텍스트 길이 통계 계산 및 출력
    instruction_lengths = compute_statistics(dataset)

    # Step 6: instruction 길이 분포 히스토그램을 PNG로 저장
    save_histogram(instruction_lengths)

    # Step 7: 데이터셋을 로컬 디스크에 저장 (나중에 오프라인으로 사용 가능)
    save_dataset(dataset)

    # Step 8: 전체 실행 결과 요약
    print_summary(dataset)


# ============================================================
# 이 파일이 직접 실행될 때만 main()을 호출합니다.
# 다른 파일에서 import할 때는 실행되지 않습니다.
#
# 예시:
#   python 01_download_data.py  -> main() 실행됨
#   from 01_download_data import download_dataset  -> main() 실행 안 됨
# ============================================================
if __name__ == "__main__":
    main()
