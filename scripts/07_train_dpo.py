#!/usr/bin/env python3
"""
07_train_dpo.py - DPO (Direct Preference Optimization) 학습 스크립트

이 스크립트는 SFT(Supervised Fine-Tuning)로 학습된 모델을 기반으로,
DPO를 통해 답변 품질을 한 단계 더 높입니다.

DPO란 무엇인가요?
- "좋은 답변(chosen)"과 "나쁜 답변(rejected)"을 비교하여
  모델이 좋은 답변 쪽으로 학습하도록 유도하는 방법입니다.
- 기존 RLHF처럼 별도의 보상 모델(Reward Model)이 필요 없어서
  구현이 간단하고 학습이 안정적입니다.

전체 흐름:
1. SFT 학습 완료된 모델 로드
2. D&D validation 데이터에서 preference 데이터셋 자동 생성
   - 원본 정답 → chosen (좋은 답변)
   - SFT 모델이 높은 온도로 생성한 답변 → rejected (나쁜 답변)
3. DPOTrainer로 선호도 학습
4. MLflow로 학습 과정 기록
5. SFT vs SFT+DPO 비교 추론 테스트

사용법:
    python scripts/07_train_dpo.py
"""

import os
import sys
import time
import random
from pathlib import Path

# ============================================================
# 프로젝트 루트 경로 설정
# __file__은 현재 스크립트의 경로를 나타냅니다.
# .parent.parent를 통해 scripts/ 폴더의 상위(=프로젝트 루트)로 이동합니다.
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent

# 설정 파일 경로
CONFIG_PATH = PROJECT_ROOT / "configs" / "train_dpo.yaml"


def _get_console():
    """
    rich Console 객체를 반환합니다.

    rich.Console은 터미널에 색상, 표, 패널 등을 예쁘게 출력해 주는 도구입니다.
    """
    from rich.console import Console
    return Console()


def load_config():
    """
    YAML 설정 파일을 읽어서 파이썬 딕셔너리로 반환합니다.

    YAML이란?
    - 사람이 읽기 쉬운 데이터 직렬화 형식입니다.
    - 들여쓰기로 구조를 표현하며, JSON보다 읽기 편합니다.
    - 학습 하이퍼파라미터를 코드 밖에서 관리할 수 있어 편리합니다.

    반환값:
        dict: 설정값 딕셔너리
    """
    import yaml

    console = _get_console()

    if not CONFIG_PATH.exists():
        console.print(f"[bold red]설정 파일을 찾을 수 없습니다: {CONFIG_PATH}[/bold red]")
        console.print("[yellow]configs/train_dpo.yaml 파일이 있는지 확인해 주세요.[/yellow]")
        sys.exit(1)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    console.print(f"\n[bold green]설정 파일 로드 완료:[/bold green] {CONFIG_PATH.relative_to(PROJECT_ROOT)}")
    return config


def print_config(config):
    """
    로드된 설정값을 보기 좋게 테이블로 출력합니다.

    매개변수:
        config: YAML에서 로드한 설정 딕셔너리
    """
    from rich.table import Table
    console = _get_console()

    console.print("\n[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  DPO 학습 설정[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # 설정값을 카테고리별로 정리하여 출력합니다.
    table = Table(title="DPO 학습 하이퍼파라미터", show_lines=True)
    table.add_column("항목", style="cyan", justify="left", min_width=30)
    table.add_column("값", style="green", justify="left")

    # 모델 설정
    table.add_row("[bold]--- 모델 ---[/bold]", "")
    table.add_row("SFT 모델 경로", str(config["sft_model_path"]))
    table.add_row("최대 시퀀스 길이", str(config["max_seq_length"]))
    table.add_row("4비트 양자화", str(config["load_in_4bit"]))

    # DPO 하이퍼파라미터
    table.add_row("[bold]--- DPO ---[/bold]", "")
    table.add_row("Beta (KL 패널티)", str(config["beta"]))
    table.add_row("학습률", str(config["learning_rate"]))
    table.add_row("에포크 수", str(config["num_train_epochs"]))
    table.add_row("배치 크기 (GPU당)", str(config["per_device_train_batch_size"]))
    table.add_row("그래디언트 축적", str(config["gradient_accumulation_steps"]))

    # LoRA 설정
    table.add_row("[bold]--- LoRA ---[/bold]", "")
    table.add_row("LoRA rank (r)", str(config["lora_r"]))
    table.add_row("LoRA alpha", str(config["lora_alpha"]))
    table.add_row("LoRA dropout", str(config.get("lora_dropout", 0)))
    table.add_row("Target modules", ", ".join(config.get("target_modules", [])))

    # 데이터 생성 설정
    table.add_row("[bold]--- 데이터 생성 ---[/bold]", "")
    table.add_row("Preference 샘플 수", str(config["num_preference_samples"]))
    table.add_row("Chosen 생성 온도", str(config["generation_temperature_chosen"]))
    table.add_row("Rejected 생성 온도", str(config["generation_temperature_rejected"]))

    # 저장 설정
    table.add_row("[bold]--- 저장 ---[/bold]", "")
    table.add_row("출력 디렉토리", str(config["output_dir"]))
    table.add_row("MLflow 실험명", str(config["mlflow_experiment_name"]))

    console.print(table)
    console.print()


def load_sft_model(config):
    """
    SFT 학습이 완료된 모델과 토크나이저를 로드합니다.

    Unsloth의 FastLanguageModel을 사용하면:
    - 4비트 양자화로 GPU 메모리를 크게 절약할 수 있습니다.
    - LoRA 어댑터가 자동으로 병합됩니다.
    - 일반 Transformers보다 2~5배 빠른 추론이 가능합니다.

    매개변수:
        config: 설정 딕셔너리

    반환값:
        tuple: (model, tokenizer) 쌍
    """
    from unsloth import FastLanguageModel

    console = _get_console()

    console.print("\n[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  1단계: SFT 모델 로드[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # ---- lora-adapter 서브디렉토리 자동 탐색 ----
    # 03_train_sft.py는 어댑터를 models/sft-dnd-lora/lora-adapter/ 에 저장합니다.
    # 설정 파일에는 상위 경로(models/sft-dnd-lora)만 지정되어 있으므로
    # 실제 adapter_config.json 위치를 확인하여 올바른 경로를 사용합니다.
    _base_lora_dir = PROJECT_ROOT / config["sft_model_path"]
    _lora_subdir = _base_lora_dir / "lora-adapter"
    if (_lora_subdir / "adapter_config.json").exists():
        sft_model_path = str(_lora_subdir)
        console.print(f"  [dim]lora-adapter 서브디렉토리 발견: {_lora_subdir.relative_to(PROJECT_ROOT)}[/dim]")
    else:
        sft_model_path = str(_base_lora_dir)

    console.print(f"  모델 경로: [cyan]{sft_model_path}[/cyan]")
    console.print(f"  4비트 양자화: [cyan]{config['load_in_4bit']}[/cyan]")
    console.print(f"  최대 시퀀스 길이: [cyan]{config['max_seq_length']}[/cyan]")
    console.print()

    try:
        # FastLanguageModel.from_pretrained()는 모델과 토크나이저를 함께 로드합니다.
        # load_in_4bit=True로 설정하면 모델 가중치를 4비트로 양자화하여
        # GPU 메모리 사용량을 약 1/4로 줄일 수 있습니다.
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=sft_model_path,
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config["load_in_4bit"],
        )
        console.print("[bold green]  SFT 모델 로드 완료![/bold green]\n")
        return model, tokenizer

    except Exception as e:
        console.print(f"[bold red]  모델 로드 실패: {e}[/bold red]")
        console.print("[yellow]  models/sft-dnd-lora 경로에 SFT 학습 결과가 있는지 확인해 주세요.[/yellow]")
        console.print("[yellow]  먼저 SFT 학습(05_train_sft.py)을 완료해야 합니다.[/yellow]")
        sys.exit(1)


def load_validation_data():
    """
    D&D 3.5 Mechanics 데이터셋의 validation split을 로드합니다.

    왜 validation 데이터를 사용하나요?
    - SFT 학습에 사용하지 않은 데이터로 preference 쌍을 만들어야
      모델이 새로운 데이터에 대해서도 좋은 답변을 생성하도록 학습됩니다.
    - 학습 데이터(train)를 재사용하면 과적합(overfitting) 위험이 있습니다.

    반환값:
        Dataset: validation 데이터셋 객체
    """
    from datasets import load_dataset, load_from_disk

    console = _get_console()

    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  2단계: Validation 데이터 로드[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # ---- 1순위: 로컬 처리 데이터 사용 ----
    # 02_prepare_data.py가 생성한 validation split을 먼저 시도합니다.
    local_val_path = PROJECT_ROOT / "data" / "processed" / "dnd-mechanics-chat" / "validation"
    if local_val_path.exists():
        try:
            dataset = load_from_disk(str(local_val_path))
            console.print(f"  로컬 Validation 데이터 로드: [cyan]{local_val_path.relative_to(PROJECT_ROOT)}[/cyan]")
            console.print(f"  Validation 데이터 수: [green]{len(dataset):,}[/green]개")
            console.print("[bold green]  데이터 로드 완료![/bold green]\n")
            return dataset
        except Exception as e:
            console.print(f"  [yellow]로컬 데이터 로드 실패 ({e}), HuggingFace에서 로드 시도...[/yellow]")

    # ---- 2순위: HuggingFace에서 로드 (train split의 마지막 10% 사용) ----
    # HuggingFace의 m0no1/dnd-mechanics-dataset에는 validation split이 없으므로
    # train split 전체를 받아 마지막 10%를 validation으로 사용합니다.
    try:
        console.print("  HuggingFace에서 데이터셋 로드 중...")
        full_dataset = load_dataset("m0no1/dnd-mechanics-dataset")

        if "validation" in full_dataset:
            dataset = full_dataset["validation"]
            console.print(f"  Validation split 사용: [green]{len(dataset):,}[/green]개")
        else:
            # validation split이 없으면 train의 마지막 10%를 사용합니다.
            train_data = full_dataset["train"]
            split_idx = int(len(train_data) * 0.9)
            dataset = train_data.select(range(split_idx, len(train_data)))
            console.print(
                f"  Validation split 없음 → Train 마지막 10% 사용: [green]{len(dataset):,}[/green]개"
            )

        console.print("[bold green]  데이터 로드 완료![/bold green]\n")
        return dataset

    except Exception as e:
        console.print(f"[bold red]  데이터 로드 실패: {e}[/bold red]")
        console.print("[yellow]  인터넷 연결을 확인하거나, 먼저 01_download_data.py를 실행해 주세요.[/yellow]")
        sys.exit(1)


def generate_preference_dataset(model, tokenizer, validation_data, config):
    """
    SFT 모델을 사용하여 DPO용 preference(선호도) 데이터셋을 자동 생성합니다.

    생성 방식:
    1. validation 데이터에서 랜덤으로 샘플을 추출합니다.
    2. 각 질문에 대해 SFT 모델로 답변을 생성합니다:
       - temperature=0.9 (높음): 다양하지만 부정확할 수 있는 답변
    3. 원본 정답을 "chosen"(좋은 답변)으로 설정합니다.
    4. 모델이 생성한 답변을 "rejected"(나쁜 답변)으로 설정합니다.

    왜 이렇게 하나요?
    - 원본 정답은 사람이 검증한 정확한 답변이므로 "chosen"으로 적합합니다.
    - 모델이 높은 온도로 생성한 답변은 정확도가 떨어질 수 있어 "rejected"로 사용합니다.
    - 이렇게 만든 데이터로 DPO 학습하면, 모델이 정확한 답변 스타일을 학습합니다.

    매개변수:
        model: SFT 학습된 모델
        tokenizer: 토크나이저
        validation_data: validation 데이터셋
        config: 설정 딕셔너리

    반환값:
        Dataset: {"prompt", "chosen", "rejected"} 형태의 DPO 데이터셋
    """
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

    console = _get_console()

    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  3단계: Preference 데이터셋 생성[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    num_samples = min(config["num_preference_samples"], len(validation_data))
    temp_rejected = config["generation_temperature_rejected"]

    console.print(f"  생성할 샘플 수: [cyan]{num_samples}[/cyan]개")
    console.print(f"  Rejected 생성 온도: [cyan]{temp_rejected}[/cyan]")
    console.print(f"  원본 정답 → chosen (좋은 답변)")
    console.print(f"  모델 생성 답변 → rejected (나쁜 답변)")
    console.print()

    # ---- 샘플 랜덤 추출 ----
    # 전체 validation 데이터에서 필요한 수만큼 랜덤으로 인덱스를 선택합니다.
    # random.seed()로 시드를 고정하면 매번 같은 샘플이 선택되어 재현성이 보장됩니다.
    random.seed(42)
    indices = random.sample(range(len(validation_data)), num_samples)
    sampled_data = validation_data.select(indices)

    console.print(f"  [green]{num_samples}개 샘플 랜덤 추출 완료[/green]\n")

    # ---- 추론 모드로 전환 ----
    # FastLanguageModel.for_inference()를 호출하면 모델이 추론(생성) 모드로 전환됩니다.
    # 학습 모드와 달리 그래디언트 계산을 하지 않아 메모리를 절약하고 속도가 빨라집니다.
    FastLanguageModel.for_inference(model)

    # ---- 시스템 프롬프트 정의 ----
    # 설정 파일에서 시스템 프롬프트를 가져옵니다.
    # D&D 규칙 전문가로서 답변하도록 지시하는 메시지입니다.
    system_prompt = config.get(
        "system_prompt",
        "You are a knowledgeable D&D 3.5 Edition rules expert. "
        "Answer questions accurately based on the d20 System Reference Document (SRD). "
        "Provide clear explanations with specific rule references when possible."
    ).strip()

    # ---- Preference 데이터 생성 ----
    # 각 샘플에 대해 prompt, chosen, rejected를 생성합니다.
    preference_data = {
        "prompt": [],       # 질문 (프롬프트)
        "chosen": [],       # 좋은 답변 (원본 정답)
        "rejected": [],     # 나쁜 답변 (모델 생성)
    }

    # rich의 Progress 바를 사용하여 진행률을 실시간으로 표시합니다.
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TextColumn("[bold]{task.fields[status]}"),
        console=console,
    ) as progress:
        task = progress.add_task(
            "Preference 데이터 생성 중...",
            total=num_samples,
            status="",
        )

        for i in range(num_samples):
            sample = sampled_data[i]

            # instruction(질문)과 input(추가 맥락)을 결합하여 프롬프트를 만듭니다.
            instruction = sample["instruction"]
            input_text = sample.get("input", "")
            original_output = sample["output"]  # 원본 정답

            # 프롬프트 구성: input이 있으면 함께 포함합니다.
            if input_text and str(input_text).strip():
                user_message = f"{instruction}\n\nContext: {input_text}"
            else:
                user_message = instruction

            # ---- 챗 템플릿 적용 ----
            # 대화형 모델은 특정 형식의 프롬프트를 기대합니다.
            # apply_chat_template()으로 모델이 이해할 수 있는 형식으로 변환합니다.
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,  # 모델이 답변을 시작할 수 있도록 프롬프트 추가
            )

            # ---- rejected 답변 생성 (높은 온도) ----
            # temperature가 높으면 다양하지만 부정확한 답변이 생성될 확률이 높아집니다.
            # 이를 "rejected"(나쁜 답변)로 사용합니다.
            try:
                inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

                import torch
                with torch.no_grad():
                    # generate()로 모델이 답변을 생성합니다.
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=256,             # 최대 256 토큰까지 생성
                        temperature=temp_rejected,      # 높은 온도 → 다양한 답변
                        top_p=0.9,                      # 상위 90% 확률의 토큰만 고려
                        do_sample=True,                 # 샘플링 활성화 (temperature 사용 시 필수)
                        use_cache=True,                 # KV 캐시 사용 (속도 향상)
                    )

                # 생성된 토큰에서 입력 부분을 제거하고 답변 부분만 추출합니다.
                generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
                rejected_response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

                # 빈 답변이 생성된 경우 건너뜁니다.
                if not rejected_response:
                    progress.update(task, advance=1, status=f"[yellow]빈 응답 건너뜀[/yellow]")
                    continue

            except Exception as e:
                # 생성 중 에러가 발생하면 해당 샘플을 건너뜁니다.
                progress.update(task, advance=1, status=f"[red]에러: {str(e)[:30]}[/red]")
                continue

            # ---- Preference 쌍 저장 ----
            # prompt: 사용자의 질문
            # chosen: 원본 정답 (좋은 답변)
            # rejected: 모델이 높은 온도로 생성한 답변 (나쁜 답변)
            preference_data["prompt"].append(prompt_text)
            preference_data["chosen"].append(original_output)
            preference_data["rejected"].append(rejected_response)

            progress.update(task, advance=1, status=f"[green]{len(preference_data['prompt'])}개 생성됨[/green]")

    # ---- HuggingFace Dataset으로 변환 ----
    # 딕셔너리를 HuggingFace Dataset 객체로 변환합니다.
    # DPOTrainer가 이 형식의 데이터를 기대합니다.
    dpo_dataset = Dataset.from_dict(preference_data)

    console.print(f"\n  [bold green]Preference 데이터셋 생성 완료![/bold green]")
    console.print(f"  총 {len(dpo_dataset):,}개의 (prompt, chosen, rejected) 쌍 생성\n")

    # ---- 생성된 데이터 예시 출력 ----
    # 첫 번째 샘플을 출력하여 데이터가 올바르게 생성되었는지 확인합니다.
    if len(dpo_dataset) > 0:
        from rich.panel import Panel
        sample = dpo_dataset[0]

        # 프롬프트에서 사용자 메시지 부분만 추출하여 출력합니다.
        prompt_preview = sample["prompt"][-200:] if len(sample["prompt"]) > 200 else sample["prompt"]
        chosen_preview = sample["chosen"][:200] + "..." if len(sample["chosen"]) > 200 else sample["chosen"]
        rejected_preview = sample["rejected"][:200] + "..." if len(sample["rejected"]) > 200 else sample["rejected"]

        example_text = (
            f"[bold cyan]Prompt (끝부분):[/bold cyan]\n{prompt_preview}\n\n"
            f"[bold green]Chosen (원본 정답):[/bold green]\n{chosen_preview}\n\n"
            f"[bold red]Rejected (모델 생성):[/bold red]\n{rejected_preview}"
        )
        console.print(Panel(example_text, title="[bold]Preference 데이터 예시[/bold]", border_style="blue"))
        console.print()

    return dpo_dataset


def setup_mlflow(config):
    """
    MLflow 실험 추적을 설정합니다.

    MLflow란?
    - 머신러닝 실험을 추적하고 관리하는 오픈소스 도구입니다.
    - 학습률, 손실값 등 하이퍼파라미터와 메트릭을 자동으로 기록합니다.
    - 나중에 실험 결과를 비교하고 최적의 설정을 찾는 데 유용합니다.

    매개변수:
        config: 설정 딕셔너리
    """
    import mlflow

    console = _get_console()

    # MLflow 추적 서버 URI를 설정합니다.
    # 로컬에서 실행하므로 파일 기반 저장소를 사용합니다.
    mlflow_dir = PROJECT_ROOT / "mlruns"
    mlflow.set_tracking_uri(f"file://{mlflow_dir}")

    # 실험 이름을 설정합니다.
    # 같은 이름의 실험이 이미 있으면 해당 실험에 추가됩니다.
    mlflow.set_experiment(config["mlflow_experiment_name"])

    console.print(f"  MLflow 실험: [cyan]{config['mlflow_experiment_name']}[/cyan]")
    console.print(f"  추적 URI: [cyan]file://{mlflow_dir}[/cyan]\n")

    return mlflow


def train_dpo(model, tokenizer, dpo_dataset, config):
    """
    DPOTrainer를 사용하여 모델을 DPO 학습합니다.

    DPO 학습의 핵심 아이디어:
    - "chosen" 답변의 확률은 높이고, "rejected" 답변의 확률은 낮추는 방향으로 학습합니다.
    - beta 값으로 원래 모델에서 얼마나 벗어날 수 있는지를 조절합니다.
    - ref_model=None으로 설정하면 Unsloth가 내부적으로 참조 모델을 자동 관리합니다.

    매개변수:
        model: SFT 학습된 모델
        tokenizer: 토크나이저
        dpo_dataset: preference 데이터셋
        config: 설정 딕셔너리

    반환값:
        tuple: (학습된 모델, 학습 결과)
    """
    from unsloth import FastLanguageModel, PatchDPOTrainer
    from trl import DPOTrainer, DPOConfig
    import mlflow

    console = _get_console()

    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  4단계: DPO 학습[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # ---- Unsloth DPO 패치 적용 ----
    # PatchDPOTrainer()를 호출하면 DPOTrainer가 Unsloth 최적화를 사용하도록 패치됩니다.
    # 이를 통해 메모리 사용량이 줄고 학습 속도가 빨라집니다.
    PatchDPOTrainer()
    console.print("  [green]Unsloth DPO 패치 적용 완료[/green]")

    # ---- LoRA 어댑터 설정 ----
    # get_peft_model()로 모델에 LoRA 어댑터를 추가합니다.
    # LoRA는 모델의 일부 파라미터만 학습하여 메모리를 절약합니다.
    # 설정 파일에서 target_modules 목록을 가져옵니다.
    # 지정하지 않으면 기본 어텐션 + FFN 레이어를 사용합니다.
    target_modules = config.get("target_modules", [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    model = FastLanguageModel.get_peft_model(
        model,
        r=config["lora_r"],                           # LoRA rank: 학습 가능 파라미터 수 결정
        lora_alpha=config["lora_alpha"],               # 스케일링 팩터
        target_modules=target_modules,                 # LoRA를 적용할 레이어 지정
        lora_dropout=config.get("lora_dropout", 0),    # 드롭아웃 비율
        bias="none",                                   # 바이어스는 학습하지 않음
        use_gradient_checkpointing="unsloth",          # Unsloth 최적화된 그래디언트 체크포인팅
    )
    console.print("  [green]LoRA 어댑터 설정 완료[/green]")

    # ---- 출력 디렉토리 생성 ----
    output_dir = PROJECT_ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- DPO 학습 설정 ----
    # DPOConfig는 학습에 필요한 모든 하이퍼파라미터를 담는 객체입니다.
    dpo_config = DPOConfig(
        # === 핵심 DPO 파라미터 ===
        beta=config["beta"],                     # KL divergence 패널티 강도

        # === 학습 하이퍼파라미터 ===
        learning_rate=config["learning_rate"],    # 학습률 (SFT보다 낮게)
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],

        # === 최적화 설정 ===
        # fp16/bf16: 부동소수점 정밀도 설정 (bf16이 더 안정적이지만 GPU 지원 필요)
        fp16=config.get("fp16", False),
        bf16=config.get("bf16", True),
        optim="adamw_8bit",                      # 8비트 AdamW 옵티마이저 (메모리 절약)
        warmup_ratio=config.get("warmup_ratio", 0.05),  # 학습 초반 워밍업 비율
        weight_decay=config.get("weight_decay", 0.01),  # 가중치 감쇠 (과적합 방지)
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),  # 학습률 스케줄러
        max_grad_norm=config.get("max_grad_norm", 1.0),  # 그래디언트 클리핑 (학습 안정화)

        # === 로깅 및 저장 설정 ===
        logging_steps=config.get("logging_steps", 5),    # N스텝마다 로그 출력
        save_steps=config.get("save_steps", 200),        # N스텝마다 체크포인트 저장
        save_total_limit=config.get("save_total_limit", 2),  # 최대 체크포인트 수
        output_dir=str(output_dir),              # 체크포인트 저장 경로
        report_to="mlflow",                      # MLflow로 메트릭 기록

        # === 시퀀스 길이 ===
        max_length=config["max_seq_length"],     # 전체 시퀀스 최대 길이
        max_prompt_length=config["max_seq_length"] // 2,  # 프롬프트 최대 길이

        # === 기타 ===
        remove_unused_columns=False,             # 사용하지 않는 컬럼 자동 제거 비활성화
        seed=42,                                 # 랜덤 시드 (재현성 보장)
    )

    console.print("  [green]DPO 학습 설정 완료[/green]\n")

    # ---- 학습 정보 출력 ----
    # 실효 배치 크기를 계산합니다.
    effective_batch = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    total_steps = (len(dpo_dataset) // effective_batch) * config["num_train_epochs"]

    console.print(f"  학습 데이터 수: [cyan]{len(dpo_dataset):,}[/cyan]개")
    console.print(f"  실효 배치 크기: [cyan]{effective_batch}[/cyan] (GPU당 {config['per_device_train_batch_size']} x 축적 {config['gradient_accumulation_steps']})")
    console.print(f"  예상 총 스텝 수: [cyan]{total_steps:,}[/cyan]")
    console.print(f"  Beta (KL 패널티): [cyan]{config['beta']}[/cyan]")
    console.print()

    # ---- MLflow 실행 시작 ----
    mlflow_instance = setup_mlflow(config)

    with mlflow_instance.start_run(run_name="dpo-training"):
        # 학습 하이퍼파라미터를 MLflow에 기록합니다.
        mlflow_instance.log_params({
            "beta": config["beta"],
            "learning_rate": config["learning_rate"],
            "num_train_epochs": config["num_train_epochs"],
            "effective_batch_size": effective_batch,
            "lora_r": config["lora_r"],
            "lora_alpha": config["lora_alpha"],
            "num_preference_samples": len(dpo_dataset),
            "max_seq_length": config["max_seq_length"],
        })

        # ---- DPOTrainer 생성 및 학습 시작 ----
        console.print("  [bold blue]DPO 학습을 시작합니다...[/bold blue]\n")

        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,               # Unsloth에서는 None으로 설정 (자동 처리)
            train_dataset=dpo_dataset,
            tokenizer=tokenizer,
            args=dpo_config,
        )

        # 학습 시작 시간을 기록합니다.
        start_time = time.time()

        # train()을 호출하면 실제 DPO 학습이 시작됩니다.
        train_result = dpo_trainer.train()

        # 학습 소요 시간을 계산합니다.
        elapsed_time = time.time() - start_time
        elapsed_min = elapsed_time / 60

        console.print(f"\n  [bold green]DPO 학습 완료![/bold green]")
        console.print(f"  소요 시간: [cyan]{elapsed_min:.1f}분[/cyan]")

        # ---- 학습 결과 기록 ----
        # 학습 손실(loss)과 소요 시간을 MLflow에 기록합니다.
        if hasattr(train_result, "metrics"):
            mlflow_instance.log_metrics({
                "train_loss": train_result.metrics.get("train_loss", 0),
                "training_time_minutes": elapsed_min,
            })
            console.print(f"  최종 Loss: [cyan]{train_result.metrics.get('train_loss', 'N/A')}[/cyan]")

    return model, train_result


def save_model(model, tokenizer, config):
    """
    DPO 학습이 완료된 모델을 저장합니다.

    LoRA 어댑터만 저장하면:
    - 파일 크기가 매우 작습니다 (수십 MB 수준).
    - 원본 모델 + LoRA 어댑터를 합쳐서 추론할 수 있습니다.
    - 여러 어댑터를 교체하며 사용할 수 있습니다.

    매개변수:
        model: 학습 완료된 모델
        tokenizer: 토크나이저
        config: 설정 딕셔너리
    """
    console = _get_console()

    console.print("\n[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  5단계: 모델 저장[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    output_dir = PROJECT_ROOT / config["output_dir"]

    try:
        # save_pretrained()로 LoRA 어댑터와 토크나이저를 저장합니다.
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        console.print(f"  저장 경로: [green]{output_dir.relative_to(PROJECT_ROOT)}[/green]")

        # 저장된 파일 크기를 계산합니다.
        total_size = sum(
            f.stat().st_size for f in output_dir.rglob("*") if f.is_file()
        )
        size_mb = total_size / (1024 * 1024)
        console.print(f"  총 용량: [cyan]{size_mb:.2f} MB[/cyan]")
        console.print("[bold green]  모델 저장 완료![/bold green]\n")

    except Exception as e:
        console.print(f"[bold red]  모델 저장 실패: {e}[/bold red]")
        sys.exit(1)


def compare_models(model, tokenizer, config):
    """
    SFT 모델과 SFT+DPO 모델의 답변을 비교합니다.

    3개의 D&D 관련 질문에 대해 두 모델의 답변을 나란히 출력하여
    DPO 학습의 효과를 눈으로 확인할 수 있도록 합니다.

    비교 방식:
    - SFT 모델: 원래 SFT 학습만 완료된 모델 (새로 로드)
    - SFT+DPO 모델: DPO 학습까지 완료된 모델 (현재 메모리에 로드됨)
    - 같은 질문에 대한 답변을 비교하여 품질 차이를 확인합니다.

    매개변수:
        model: DPO 학습 완료된 모델 (SFT+DPO)
        tokenizer: 토크나이저
        config: 설정 딕셔너리
    """
    from unsloth import FastLanguageModel
    from rich.panel import Panel
    from rich.table import Table
    import torch

    console = _get_console()

    console.print("[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  6단계: SFT vs SFT+DPO 비교 추론[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]\n")

    # ---- 비교용 테스트 질문 3개 ----
    # 다양한 난이도의 D&D 관련 질문을 준비합니다.
    test_questions = [
        "How does the Fireball spell work in D&D 3.5?",
        "Explain the grapple rules step by step.",
        "What are the benefits of multiclassing as a Fighter/Wizard?",
    ]

    # ---- 시스템 프롬프트 (설정 파일에서 로드) ----
    system_prompt = config.get(
        "system_prompt",
        "You are a knowledgeable D&D 3.5 Edition rules expert. "
        "Answer questions accurately based on the d20 System Reference Document (SRD). "
        "Provide clear explanations with specific rule references when possible."
    ).strip()

    # ---- SFT 모델 로드 (비교용) ----
    console.print("  SFT 원본 모델을 비교용으로 로드합니다...\n")

    try:
        # lora-adapter 서브디렉토리 자동 탐색 (load_sft_model과 동일한 로직)
        _base_lora_dir = PROJECT_ROOT / config["sft_model_path"]
        _lora_subdir = _base_lora_dir / "lora-adapter"
        if (_lora_subdir / "adapter_config.json").exists():
            sft_model_path = str(_lora_subdir)
            console.print(f"  [dim]lora-adapter 서브디렉토리 발견: {_lora_subdir.relative_to(PROJECT_ROOT)}[/dim]")
        else:
            sft_model_path = str(_base_lora_dir)
        sft_model, sft_tokenizer = FastLanguageModel.from_pretrained(
            model_name=sft_model_path,
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config["load_in_4bit"],
        )
        FastLanguageModel.for_inference(sft_model)
        console.print("  [green]SFT 모델 로드 완료[/green]\n")
    except Exception as e:
        console.print(f"  [yellow]SFT 모델 로드 실패: {e}[/yellow]")
        console.print("  [yellow]DPO 모델만으로 추론 테스트를 진행합니다.[/yellow]\n")
        sft_model = None

    # ---- DPO 모델을 추론 모드로 전환 ----
    FastLanguageModel.for_inference(model)

    # ---- 각 질문에 대해 답변 생성 및 비교 ----
    for q_idx, question in enumerate(test_questions, 1):
        console.print(f"  [bold]질문 {q_idx}/{len(test_questions)}:[/bold] [cyan]{question}[/cyan]\n")

        # 챗 템플릿 적용
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # ---- DPO 모델 답변 생성 ----
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            dpo_outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.3,   # 낮은 온도: 결정적이고 정확한 답변
                top_p=0.9,
                do_sample=True,
                use_cache=True,
            )
        dpo_tokens = dpo_outputs[0][inputs["input_ids"].shape[1]:]
        dpo_answer = tokenizer.decode(dpo_tokens, skip_special_tokens=True).strip()

        # ---- SFT 모델 답변 생성 (로드 성공한 경우만) ----
        sft_answer = "(SFT 모델 로드 실패로 비교 불가)"
        if sft_model is not None:
            try:
                sft_inputs = sft_tokenizer(prompt_text, return_tensors="pt").to(sft_model.device)
                with torch.no_grad():
                    sft_outputs = sft_model.generate(
                        **sft_inputs,
                        max_new_tokens=256,
                        temperature=0.3,
                        top_p=0.9,
                        do_sample=True,
                        use_cache=True,
                    )
                sft_tokens = sft_outputs[0][sft_inputs["input_ids"].shape[1]:]
                sft_answer = sft_tokenizer.decode(sft_tokens, skip_special_tokens=True).strip()
            except Exception as e:
                sft_answer = f"(생성 실패: {e})"

        # ---- 비교 결과 출력 ----
        # 두 모델의 답변을 패널로 나란히 출력합니다.
        sft_panel = Panel(
            sft_answer[:500] if len(sft_answer) > 500 else sft_answer,
            title="[bold yellow]SFT 모델 답변[/bold yellow]",
            border_style="yellow",
        )
        dpo_panel = Panel(
            dpo_answer[:500] if len(dpo_answer) > 500 else dpo_answer,
            title="[bold green]SFT+DPO 모델 답변[/bold green]",
            border_style="green",
        )

        console.print(sft_panel)
        console.print(dpo_panel)
        console.print()

    # ---- SFT 모델 메모리 해제 ----
    if sft_model is not None:
        del sft_model
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        console.print("  [dim]SFT 비교 모델 메모리 해제 완료[/dim]\n")


def print_summary(config, dpo_dataset_size):
    """
    전체 DPO 학습 결과를 요약하여 출력합니다.

    매개변수:
        config: 설정 딕셔너리
        dpo_dataset_size: 생성된 preference 데이터 수
    """
    from rich.panel import Panel
    console = _get_console()

    output_dir = PROJECT_ROOT / config["output_dir"]

    summary_lines = [
        f"[bold]SFT 모델:[/bold]          {config['sft_model_path']}",
        f"[bold]DPO 모델 저장:[/bold]     {config['output_dir']}",
        f"[bold]Preference 데이터:[/bold] {dpo_dataset_size:,}개",
        f"[bold]Beta (KL 패널티):[/bold]  {config['beta']}",
        f"[bold]학습률:[/bold]            {config['learning_rate']}",
        f"[bold]에포크:[/bold]            {config['num_train_epochs']}",
        f"[bold]LoRA rank:[/bold]         {config['lora_r']}",
        "",
        f"[bold]MLflow 실험:[/bold]       {config['mlflow_experiment_name']}",
        f"[bold]모델 경로:[/bold]         [green]{output_dir.relative_to(PROJECT_ROOT)}[/green]",
    ]

    console.print(
        Panel(
            "\n".join(summary_lines),
            title="[bold green]DPO 학습 완료 요약[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )


def main():
    """
    메인 실행 함수: DPO 학습 전체 파이프라인을 순서대로 실행합니다.

    실행 순서:
    1. 설정 파일 로드 (configs/train_dpo.yaml)
    2. SFT 학습 완료된 모델 로드
    3. Validation 데이터 로드
    4. Preference 데이터셋 자동 생성
    5. DPO 학습
    6. 모델 저장
    7. SFT vs SFT+DPO 비교 추론 테스트
    8. 결과 요약 출력
    """
    console = _get_console()

    console.print("\n[bold]=" * 56)
    console.print("[bold blue]  DPO (Direct Preference Optimization) 학습 스크립트[/bold blue]")
    console.print("[bold]=" * 56)

    # Step 1: YAML 설정 파일 로드
    config = load_config()
    print_config(config)

    # Step 2: SFT 학습 완료된 모델 로드
    model, tokenizer = load_sft_model(config)

    # Step 3: D&D validation 데이터 로드
    validation_data = load_validation_data()

    # Step 4: Preference 데이터셋 자동 생성
    # 원본 정답을 chosen, 모델 생성 답변을 rejected로 설정합니다.
    dpo_dataset = generate_preference_dataset(model, tokenizer, validation_data, config)

    # 데이터셋이 비어있는 경우 학습을 중단합니다.
    if len(dpo_dataset) == 0:
        console.print("[bold red]  Preference 데이터셋이 비어있습니다. 학습을 중단합니다.[/bold red]")
        sys.exit(1)

    dpo_dataset_size = len(dpo_dataset)

    # Step 5: DPO 학습 실행
    model, train_result = train_dpo(model, tokenizer, dpo_dataset, config)

    # Step 6: 학습 완료된 모델 저장
    save_model(model, tokenizer, config)

    # Step 7: SFT vs SFT+DPO 비교 추론 테스트 (3개 질문)
    compare_models(model, tokenizer, config)

    # Step 8: 전체 결과 요약
    print_summary(config, dpo_dataset_size)


# ============================================================
# 이 파일이 직접 실행될 때만 main()을 호출합니다.
# 다른 파일에서 import할 때는 실행되지 않습니다.
#
# 예시:
#   python scripts/07_train_dpo.py  -> main() 실행됨
#   from scripts.07_train_dpo import generate_preference_dataset  -> main() 실행 안 됨
# ============================================================
if __name__ == "__main__":
    main()
