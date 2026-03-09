#!/usr/bin/env python3
"""
02_prepare_data.py - 데이터 전처리 및 Chat Template 변환

Alpaca 형식의 원본 데이터를 Llama 3 Chat Template으로 변환하고,
학습/검증 세트로 분할합니다.

[전체 흐름]
  1. YAML 설정 파일에서 모델명, 최대 토큰 길이, 시스템 프롬프트 읽기
  2. data/raw/dnd-mechanics/ 에서 Alpaca 형식 데이터 로드
  3. Llama 3 Chat Template 으로 변환 (instruction/input/output → 대화형)
  4. 토큰 길이가 max_seq_length를 초과하는 샘플 필터링
  5. Train/Validation 분할 (90/10, seed=42)
  6. data/processed/ 에 저장
  7. 변환 전후 예시와 통계 출력

사용법:
    python scripts/02_prepare_data.py
    # 또는
    make prepare
"""

# ============================================================
# 라이브러리 임포트
# ============================================================
# 파이썬 기본 라이브러리
import os          # 파일/디렉토리 경로를 다루는 라이브러리
import sys         # 시스템 관련 기능 (스크립트 종료 등)
import json        # JSON 파일 읽기/쓰기
import yaml        # YAML 설정 파일을 읽기 위한 라이브러리
from pathlib import Path  # 파일 경로를 객체로 다루는 현대적 방식

# 외부 라이브러리 (pip install 필요)
from datasets import load_dataset, load_from_disk, Dataset, DatasetDict  # Hugging Face 데이터셋 라이브러리
from transformers import AutoTokenizer                    # 토크나이저 자동 로드
from rich.console import Console                          # 터미널 출력을 예쁘게 만드는 라이브러리
from rich.table import Table                              # 터미널에 표를 그리는 도구
from rich.panel import Panel                              # 터미널에 패널(박스)을 그리는 도구
from rich.syntax import Syntax                            # 코드를 구문 강조해서 보여주는 도구
from rich import box                                      # 표/패널의 테두리 스타일

# ============================================================
# 상수 및 경로 설정
# ============================================================
# 프로젝트 루트 디렉토리를 기준으로 모든 경로를 설정합니다.
# 이렇게 하면 어디서 스크립트를 실행하든 동일하게 동작합니다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # scripts/ 의 상위 = 프로젝트 루트

# 설정 파일 경로
CONFIG_PATH = PROJECT_ROOT / "configs" / "train_sft.yaml"

# 데이터 경로
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "dnd-mechanics"     # 원본 데이터
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"                 # 전처리된 데이터 저장 위치

# 데이터 분할 비율 및 시드값
# - seed(시드): 난수 생성의 시작점. 같은 시드를 쓰면 항상 같은 결과가 나옵니다.
#   → 실험의 재현성(reproducibility)을 보장하기 위해 고정합니다.
TRAIN_RATIO = 0.9   # 전체 데이터의 90%를 학습용으로 사용
SEED = 42            # 랜덤 시드 (42는 관례적으로 많이 쓰이는 값)

# Rich 콘솔 객체 생성 (터미널 출력용)
console = Console()


# ============================================================
# 유틸리티 함수
# ============================================================

def load_config(config_path: Path) -> dict:
    """
    YAML 설정 파일을 읽어서 딕셔너리로 반환합니다.

    YAML이란?
      - 사람이 읽기 쉬운 설정 파일 형식입니다.
      - 들여쓰기로 계층 구조를 표현합니다.
      - 예: model_name: "meta-llama/Llama-3.1-8B-Instruct"

    매개변수:
        config_path: YAML 파일의 경로 (Path 객체)

    반환값:
        dict: 설정값들이 담긴 딕셔너리
              예: {"model_name": "meta-llama/...", "max_seq_length": 2048, ...}
    """
    # 파일이 존재하는지 먼저 확인합니다.
    if not config_path.exists():
        console.print(f"[red bold]오류:[/] 설정 파일을 찾을 수 없습니다: {config_path}")
        console.print("[yellow]힌트:[/] configs/train_sft.yaml 파일이 있는지 확인하세요.")
        sys.exit(1)  # 오류 코드 1과 함께 프로그램 종료

    # YAML 파일을 열고 파싱(해석)합니다.
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)  # safe_load: 안전하게 YAML을 파싱 (악성 코드 실행 방지)

    console.print(f"[green]설정 파일 로드 완료:[/] {config_path}")
    return config


def load_raw_data(data_dir: Path) -> Dataset:
    """
    원본 데이터 디렉토리에서 Alpaca 형식의 데이터를 로드합니다.

    Alpaca 형식이란?
      Stanford Alpaca 프로젝트에서 사용한 데이터 형식으로,
      각 샘플이 다음 3개 필드를 가집니다:
        - instruction: 모델에게 주는 지시/질문
        - input: 추가 맥락 정보 (없을 수도 있음)
        - output: 기대하는 응답

    지원하는 파일 형식:
      - .json: JSON 배열 형태 [{"instruction": ..., "input": ..., "output": ...}, ...]
      - .jsonl: 줄 단위 JSON (한 줄에 하나의 JSON 객체)

    매개변수:
        data_dir: 원본 데이터가 있는 디렉토리 경로

    반환값:
        Dataset: Hugging Face Dataset 객체
    """
    # 디렉토리 존재 여부 확인
    if not data_dir.exists():
        console.print(f"[red bold]오류:[/] 데이터 디렉토리를 찾을 수 없습니다: {data_dir}")
        console.print("[yellow]힌트:[/] 먼저 01_download_data.py를 실행하여 데이터를 다운로드하세요.")
        sys.exit(1)

    # ── 방법 1: HuggingFace Arrow 형식 (save_to_disk 으로 저장된 데이터) ──
    # 01_download_data.py가 save_to_disk()으로 저장하면 Arrow 형식이 됩니다.
    # dataset_dict.json 또는 dataset_info.json 이 있으면 Arrow 형식으로 판단합니다.
    arrow_marker = data_dir / "dataset_dict.json"
    arrow_info = data_dir / "dataset_info.json"
    train_subdir = data_dir / "train"

    if arrow_marker.exists() or arrow_info.exists() or train_subdir.exists():
        console.print("  [cyan]Arrow 형식 데이터 감지 → load_from_disk() 사용[/]")
        try:
            loaded = load_from_disk(str(data_dir))
            # DatasetDict인 경우 "train" split 추출
            if isinstance(loaded, DatasetDict):
                if "train" in loaded:
                    dataset = loaded["train"]
                else:
                    # 첫 번째 split 사용
                    first_key = list(loaded.keys())[0]
                    dataset = loaded[first_key]
                    console.print(f"  [yellow]'train' split 없음, '{first_key}' split 사용[/]")
            else:
                dataset = loaded

            console.print(f"  [green]Arrow 형식 로드 완료:[/] {len(dataset):,}개 샘플")

            # 필수 필드 검증 (instruction, output)
            required_fields = {"instruction", "output"}
            if not required_fields.issubset(set(dataset.column_names)):
                missing = required_fields - set(dataset.column_names)
                console.print(f"[red bold]오류:[/] 필수 필드가 없습니다: {missing}")
                console.print(f"[yellow]발견된 필드:[/] {dataset.column_names}")
                sys.exit(1)

            # input 필드가 없으면 빈 문자열로 추가
            if "input" not in dataset.column_names:
                dataset = dataset.map(lambda x: {"input": ""})

            return dataset
        except Exception as e:
            console.print(f"  [yellow]Arrow 로드 실패, JSON 폴백 시도:[/] {e}")

    # ── 방법 2: JSON/JSONL 파일 직접 로드 (폴백) ──
    json_files = list(data_dir.glob("*.json")) + list(data_dir.glob("*.jsonl"))
    # dataset_dict.json은 HuggingFace 메타데이터이므로 제외합니다
    json_files = [f for f in json_files if f.name != "dataset_dict.json"]

    if not json_files:
        console.print(f"[red bold]오류:[/] {data_dir} 에 JSON/JSONL 파일이 없습니다.")
        sys.exit(1)

    # 모든 JSON/JSONL 파일에서 데이터를 읽어 하나의 리스트로 합칩니다.
    all_records = []  # 모든 데이터를 모을 리스트

    for file_path in sorted(json_files):
        console.print(f"  [dim]로딩:[/] {file_path.name}")

        if file_path.suffix == ".jsonl":
            # JSONL: 한 줄에 하나의 JSON 객체
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()  # 줄 끝의 공백/줄바꿈 제거
                    if line:             # 빈 줄 건너뛰기
                        all_records.append(json.loads(line))
        else:
            # JSON: 전체가 하나의 JSON 배열
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # JSON 파일이 리스트인 경우와 딕셔너리인 경우를 모두 처리
                if isinstance(data, list):
                    all_records.extend(data)
                elif isinstance(data, dict) and "data" in data:
                    # {"data": [...]} 형태도 지원
                    all_records.extend(data["data"])
                else:
                    console.print(f"  [yellow]경고:[/] {file_path.name}의 형식을 인식할 수 없습니다. 건너뜁니다.")

    if not all_records:
        console.print("[red bold]오류:[/] 로드된 데이터가 없습니다.")
        sys.exit(1)

    # 필수 필드(instruction, output)가 있는지 검증합니다.
    required_fields = {"instruction", "output"}
    first_record_keys = set(all_records[0].keys())

    if not required_fields.issubset(first_record_keys):
        missing = required_fields - first_record_keys
        console.print(f"[red bold]오류:[/] 필수 필드가 없습니다: {missing}")
        console.print(f"[yellow]발견된 필드:[/] {first_record_keys}")
        sys.exit(1)

    # input 필드가 없는 레코드에는 빈 문자열을 넣어줍니다.
    # (Alpaca 형식에서 input은 선택 사항이므로)
    for record in all_records:
        if "input" not in record:
            record["input"] = ""

    # 리스트를 Hugging Face Dataset 객체로 변환
    dataset = Dataset.from_list(all_records)
    console.print(f"[green]데이터 로드 완료:[/] 총 {len(dataset):,}개 샘플")

    return dataset


# ============================================================
# Chat Template 변환 함수
# ============================================================

def format_chat_template(example: dict, tokenizer) -> dict:
    """
    Alpaca 형식의 단일 샘플을 Llama 3 Chat Template으로 변환합니다.

    [변환 과정]
      Alpaca 형식 (Before):
        {
          "instruction": "What is a saving throw?",
          "input": "",
          "output": "A saving throw is a roll made to resist..."
        }

      Chat Template (After):
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are a knowledgeable D&D 3.5 Edition rules expert...
        <|eot_id|><|start_header_id|>user<|end_header_id|>
        What is a saving throw?
        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
        A saving throw is a roll made to resist...
        <|eot_id|>

    매개변수:
        example: Alpaca 형식의 데이터 샘플 (dict)
            - "instruction": 지시/질문 (필수)
            - "input": 추가 맥락 (선택, 빈 문자열 가능)
            - "output": 기대 응답 (필수)
        tokenizer: Hugging Face 토크나이저 객체
            - apply_chat_template() 메서드를 사용하여 올바른 형식을 생성합니다.

    반환값:
        dict: "text" 키에 변환된 Chat Template 문자열이 담긴 딕셔너리
    """
    # --- 사용자 메시지 구성 ---
    # instruction이 기본 질문이고, input이 있으면 추가 맥락으로 붙입니다.
    user_message = example["instruction"]

    # input 필드에 내용이 있으면 instruction 뒤에 추가합니다.
    # 예: "다음 주문을 설명하세요." + "\n\nFireball" → 합쳐진 질문
    if example.get("input", "").strip():
        user_message += f"\n\n{example['input'].strip()}"

    # --- 대화 메시지 리스트 구성 ---
    # Llama 3 Chat Template은 "역할(role)"과 "내용(content)"의 리스트로 구성됩니다.
    # 역할은 system(시스템), user(사용자), assistant(AI 어시스턴트) 3가지입니다.
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,  # 전역 변수로 설정된 시스템 프롬프트
        },
        {
            "role": "user",
            "content": user_message,   # 사용자의 질문/지시
        },
        {
            "role": "assistant",
            "content": example["output"],  # 모델이 학습할 정답 응답
        },
    ]

    # --- 토크나이저의 Chat Template 적용 ---
    # tokenizer.apply_chat_template()은 메시지 리스트를 모델이 이해하는
    # 특수 토큰이 포함된 문자열로 변환합니다.
    # tokenize=False: 토큰 ID가 아닌 문자열로 반환
    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,           # 문자열로 반환 (토큰 ID 아님)
        add_generation_prompt=False,  # 학습 데이터이므로 생성 프롬프트 불필요
    )

    # 변환된 텍스트를 "text" 필드로 반환
    return {"text": formatted_text}


# ============================================================
# 필터링 함수
# ============================================================

def filter_by_token_length(example: dict, tokenizer, max_seq_length: int) -> bool:
    """
    토큰 길이가 max_seq_length 이하인 샘플만 통과시킵니다.

    왜 필터링이 필요한가?
      - GPU 메모리는 한정되어 있습니다.
      - 너무 긴 텍스트는 학습 시 메모리 부족(OOM)을 일으킬 수 있습니다.
      - max_seq_length(기본 2048)를 초과하는 샘플은 제거합니다.

    매개변수:
        example: "text" 필드가 포함된 데이터 샘플
        tokenizer: 토크나이저 객체
        max_seq_length: 허용 최대 토큰 수

    반환값:
        bool: True면 유지, False면 제거
    """
    # 텍스트를 토큰으로 변환하여 길이를 측정합니다.
    # add_special_tokens=False: 이미 chat template에 특수 토큰이 포함되어 있으므로
    token_ids = tokenizer.encode(example["text"], add_special_tokens=False)
    return len(token_ids) <= max_seq_length


# ============================================================
# 출력/시각화 함수
# ============================================================

def show_conversion_examples(raw_dataset: Dataset, converted_dataset: Dataset, num_examples: int = 3):
    """
    변환 전후의 데이터 예시를 나란히 보여줍니다.

    학습 데이터가 어떻게 변환되었는지 시각적으로 확인할 수 있습니다.

    매개변수:
        raw_dataset: 원본 Alpaca 형식 데이터셋
        converted_dataset: Chat Template으로 변환된 데이터셋
        num_examples: 보여줄 예시 개수 (기본 3개)
    """
    console.print()
    console.rule("[bold cyan]변환 전후 예시 비교 (Before / After)")
    console.print()

    for i in range(min(num_examples, len(raw_dataset))):
        # --- Before: 원본 Alpaca 형식 ---
        raw_example = raw_dataset[i]
        before_text = (
            f"instruction: {raw_example['instruction']}\n"
            f"input: {raw_example.get('input', '')}\n"
            f"output: {raw_example['output']}"
        )

        # 긴 텍스트는 잘라서 보여줍니다 (터미널 가독성을 위해)
        before_display = before_text[:500] + ("..." if len(before_text) > 500 else "")

        console.print(Panel(
            before_display,
            title=f"[bold yellow]예시 {i + 1} - BEFORE (Alpaca 형식)",
            border_style="yellow",
            expand=True,
        ))

        # --- After: Chat Template 형식 ---
        after_text = converted_dataset[i]["text"]
        after_display = after_text[:800] + ("..." if len(after_text) > 800 else "")

        console.print(Panel(
            Syntax(after_display, "text", theme="monokai", word_wrap=True),
            title=f"[bold green]예시 {i + 1} - AFTER (Llama 3 Chat Template)",
            border_style="green",
            expand=True,
        ))

        console.print()  # 예시 사이에 빈 줄


def show_split_statistics(
    total_count: int,
    filtered_count: int,
    train_count: int,
    val_count: int,
    max_seq_length: int,
):
    """
    데이터 분할 및 필터링 통계를 표로 출력합니다.

    매개변수:
        total_count: 전체 원본 데이터 수
        filtered_count: 토큰 길이 초과로 필터링된 수
        train_count: 학습 세트 크기
        val_count: 검증 세트 크기
        max_seq_length: 최대 토큰 길이 기준
    """
    console.print()
    console.rule("[bold cyan]데이터 분할 통계")
    console.print()

    # Rich Table을 사용해서 예쁜 표를 만듭니다.
    table = Table(
        title="데이터셋 분할 결과",
        box=box.ROUNDED,           # 둥근 테두리 스타일
        show_header=True,
        header_style="bold magenta",
    )

    # 표의 열(column) 정의
    table.add_column("항목", style="cyan", justify="left", min_width=30)
    table.add_column("값", style="white", justify="right", min_width=15)

    # 표의 행(row) 추가
    table.add_row("전체 원본 데이터", f"{total_count:,}개")
    table.add_row(f"필터링된 데이터 (>{max_seq_length} 토큰)", f"{filtered_count:,}개")
    table.add_row("필터링 후 유효 데이터", f"{total_count - filtered_count:,}개")
    table.add_row("", "")  # 빈 줄로 구분
    table.add_row("[bold]학습 세트 (Train)[/]", f"[bold green]{train_count:,}개[/]")
    table.add_row("[bold]검증 세트 (Validation)[/]", f"[bold green]{val_count:,}개[/]")
    table.add_row("", "")
    table.add_row("분할 비율", f"Train {TRAIN_RATIO*100:.0f}% / Val {(1-TRAIN_RATIO)*100:.0f}%")
    table.add_row("랜덤 시드", str(SEED))
    table.add_row("최대 시퀀스 길이", f"{max_seq_length:,} 토큰")

    console.print(table)


# ============================================================
# 메인 실행 함수
# ============================================================

def main():
    """
    데이터 전처리 파이프라인의 메인 함수입니다.

    실행 순서:
      1. 설정 파일 로드
      2. 토크나이저 로드
      3. 원본 데이터 로드
      4. Chat Template 변환
      5. 변환 예시 출력
      6. 토큰 길이 필터링
      7. Train/Validation 분할
      8. 디스크에 저장
      9. 통계 출력
    """
    # 전역 변수 선언 (format_chat_template 함수에서 사용)
    global SYSTEM_PROMPT

    # --------------------------------------------------------
    # Step 1: 설정 파일 로드
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 1: 설정 파일 로드")
    config = load_config(CONFIG_PATH)

    # 설정에서 필요한 값 추출
    model_name = config["model_name"]              # 사용할 모델 이름
    max_seq_length = config["max_seq_length"]      # 최대 토큰 길이
    SYSTEM_PROMPT = config["system_prompt"].strip() # 시스템 프롬프트 (앞뒤 공백 제거)

    console.print(f"  모델: [bold]{model_name}[/]")
    console.print(f"  최대 시퀀스 길이: [bold]{max_seq_length:,}[/] 토큰")
    console.print(f"  시스템 프롬프트: [dim]{SYSTEM_PROMPT[:80]}...[/]")

    # --------------------------------------------------------
    # Step 2: 토크나이저 로드
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 2: 토크나이저 로드")

    # 토크나이저(Tokenizer)란?
    #   텍스트를 모델이 이해할 수 있는 숫자(토큰 ID)로 변환하는 도구입니다.
    #   예: "Hello world" → [15496, 1917]
    #   각 모델마다 고유한 토크나이저가 있으며, 반드시 같은 것을 사용해야 합니다.
    console.print(f"  [dim]토크나이저 다운로드/로드 중: {model_name}[/]")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,  # 커스텀 코드가 있는 모델도 허용
    )

    # 패딩 토큰 설정
    # 패딩(padding): 길이가 다른 텍스트들을 같은 길이로 맞추기 위해 채우는 토큰
    # Llama 모델은 기본 패딩 토큰이 없으므로, eos(문장 끝) 토큰을 대신 사용합니다.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        console.print("  [yellow]패딩 토큰이 없어 eos_token으로 설정했습니다.[/]")

    console.print(f"  [green]토크나이저 로드 완료[/] (어휘 크기: {tokenizer.vocab_size:,})")

    # --------------------------------------------------------
    # Step 3: 원본 데이터 로드
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 3: 원본 데이터 로드")
    raw_dataset = load_raw_data(RAW_DATA_DIR)
    total_count = len(raw_dataset)

    # --------------------------------------------------------
    # Step 4: Chat Template 변환
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 4: Chat Template 변환")
    console.print("  Alpaca 형식 → Llama 3 Chat Template으로 변환 중...")

    # dataset.map()은 데이터셋의 모든 샘플에 함수를 적용합니다.
    # lambda를 사용하여 tokenizer를 함께 전달합니다.
    converted_dataset = raw_dataset.map(
        lambda example: format_chat_template(example, tokenizer),
        desc="Chat Template 변환",  # 진행 표시줄에 표시될 설명
    )

    console.print(f"  [green]변환 완료:[/] {len(converted_dataset):,}개 샘플에 'text' 필드 추가됨")

    # --------------------------------------------------------
    # Step 5: 변환 전후 예시 출력
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 5: 변환 예시 확인")
    show_conversion_examples(raw_dataset, converted_dataset, num_examples=3)

    # --------------------------------------------------------
    # Step 6: 토큰 길이 필터링
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 6: 토큰 길이 필터링")
    console.print(f"  최대 {max_seq_length:,} 토큰을 초과하는 샘플을 제거합니다...")

    # dataset.filter()는 조건을 만족하는 샘플만 남깁니다.
    filtered_dataset = converted_dataset.filter(
        lambda example: filter_by_token_length(example, tokenizer, max_seq_length),
        desc="토큰 길이 필터링",
    )

    filtered_count = total_count - len(filtered_dataset)
    console.print(f"  [green]필터링 완료:[/] {filtered_count:,}개 제거, {len(filtered_dataset):,}개 유지")

    # --------------------------------------------------------
    # Step 7: Train/Validation 분할
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 7: Train/Validation 분할")
    console.print(f"  비율: Train {TRAIN_RATIO*100:.0f}% / Validation {(1-TRAIN_RATIO)*100:.0f}%")
    console.print(f"  랜덤 시드: {SEED}")

    # train_test_split()으로 데이터를 분할합니다.
    # test_size: 검증 세트의 비율 (0.1 = 10%)
    # seed: 재현성을 위한 랜덤 시드
    split_dataset = filtered_dataset.train_test_split(
        test_size=1 - TRAIN_RATIO,  # 10%를 검증용으로
        seed=SEED,
    )

    # 키 이름을 "test" → "validation"으로 변경
    # (train_test_split은 기본적으로 "train"과 "test"로 분할하지만,
    #  우리는 "test" 대신 "validation"이라는 이름을 사용합니다.)
    final_dataset = DatasetDict({
        "train": split_dataset["train"],
        "validation": split_dataset["test"],  # "test"를 "validation"으로 이름 변경
    })

    train_count = len(final_dataset["train"])
    val_count = len(final_dataset["validation"])

    console.print(f"  [green]분할 완료:[/] Train {train_count:,}개, Validation {val_count:,}개")

    # --------------------------------------------------------
    # Step 8: 디스크에 저장
    # --------------------------------------------------------
    console.print()
    console.rule("[bold blue]Step 8: 전처리된 데이터 저장")

    # 저장 디렉토리 생성 (없으면 새로 만듦)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Hugging Face Dataset의 save_to_disk()로 저장
    # 이 형식은 나중에 load_from_disk()로 빠르게 로드할 수 있습니다.
    save_path = PROCESSED_DIR / "dnd-mechanics-chat"
    final_dataset.save_to_disk(str(save_path))
    console.print(f"  [green]저장 완료:[/] {save_path}")

    # 각 분할의 저장 경로도 표시
    console.print(f"    ├── train/       ({train_count:,}개 샘플)")
    console.print(f"    └── validation/  ({val_count:,}개 샘플)")

    # --------------------------------------------------------
    # Step 9: 통계 출력
    # --------------------------------------------------------
    show_split_statistics(
        total_count=total_count,
        filtered_count=filtered_count,
        train_count=train_count,
        val_count=val_count,
        max_seq_length=max_seq_length,
    )

    # --------------------------------------------------------
    # 완료 메시지
    # --------------------------------------------------------
    console.print()
    console.print(Panel(
        "[bold green]데이터 전처리가 완료되었습니다![/]\n\n"
        f"저장 위치: [cyan]{save_path}[/]\n"
        "다음 단계: [bold]python scripts/03_train_sft.py[/] 로 학습을 시작하세요.",
        title="[bold]완료",
        border_style="green",
    ))


# ============================================================
# 스크립트 진입점
# ============================================================
# 이 파일을 직접 실행했을 때만 main() 함수가 호출됩니다.
# 다른 파일에서 import 할 때는 실행되지 않습니다.
if __name__ == "__main__":
    main()
