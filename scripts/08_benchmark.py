#!/usr/bin/env python3
"""
08_benchmark.py - 자동 벤치마크: 베이스 모델 vs 파인튜닝 모델 비교 평가

이 스크립트는 파인튜닝 전후 모델의 성능을 체계적으로 비교합니다.
크게 두 가지 관점에서 평가합니다:

1. 커스텀 D&D 벤치마크:
   - validation 데이터를 4지선다(multiple-choice) 형식으로 변환합니다.
   - lm-evaluation-harness를 사용하여 정확도를 측정합니다.
   - "파인튜닝이 실제로 D&D 지식을 얼마나 향상시켰는가?"를 확인합니다.

2. 일반 벤치마크 (Catastrophic Forgetting 측정):
   - MMLU(abstract_algebra, high_school_mathematics)와 HellaSwag을 평가합니다.
   - "파인튜닝 후 일반적인 능력이 떨어지지 않았는가?"를 확인합니다.

Catastrophic Forgetting(파국적 망각)이란?
    특정 분야를 학습하면서 기존에 알고 있던 일반 지식을 잊어버리는 현상입니다.
    LoRA 같은 PEFT 기법은 이 문제를 크게 완화하지만, 실제로 확인하는 것이 중요합니다.

사용법:
    python scripts/08_benchmark.py
    # 또는
    python scripts/08_benchmark.py --base-model unsloth/Llama-3.2-3B-Instruct
    python scripts/08_benchmark.py --skip-general  # 일반 벤치마크 생략
"""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ============================================================
# 프로젝트 루트 경로 설정
# __file__은 현재 스크립트의 경로입니다.
# .parent.parent로 scripts/ 폴더의 상위(=프로젝트 루트)로 이동합니다.
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent

# 설정 파일 경로
EVAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "eval.yaml"

# 데이터 경로 (01_download_data.py에서 다운로드한 데이터)
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "dnd-mechanics"

# 출력 경로
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "benchmark_results.json"
CHART_PATH = OUTPUT_DIR / "benchmark_comparison.png"

# 커스텀 태스크 관련 경로
# lm-evaluation-harness가 커스텀 태스크를 인식할 수 있도록 별도 폴더에 저장합니다.
CUSTOM_TASK_DIR = PROJECT_ROOT / "outputs" / "lm_eval_tasks"
CUSTOM_TASK_DATA_DIR = CUSTOM_TASK_DIR / "dnd_mc" / "data"

# ============================================================
# 기본값 상수
# ============================================================
DEFAULT_BASE_MODEL = "unsloth/Llama-3.2-3B-Instruct"
DEFAULT_LORA_PATH = "models/sft-dnd-lora"

# 커스텀 D&D 벤치마크에서 만들 4지선다 문제 수
NUM_MC_QUESTIONS = 100

# 오답 생성 시 사용할 틀린 답변 템플릿
# 실제 D&D와 비슷하지만 틀린 정보를 포함하는 문장들입니다.
WRONG_ANSWER_TEMPLATES = [
    "This is not covered in the standard D&D 3.5 rules.",
    "The rules state that this is not possible under any circumstances.",
    "According to the SRD, this requires a DC 30 check which is nearly impossible.",
    "This only applies to epic-level characters (level 21+).",
    "This rule was removed in the 3.5 revision and no longer applies.",
    "The DM must always approve this action with a special house rule.",
    "This ability can only be used once per campaign, not per session.",
    "No modifier or bonus applies in this situation according to RAW.",
    "This is a common misconception; the actual rule is the opposite.",
    "The base DC for this is 50, making it effectively impossible.",
    "Only NPCs can use this ability, not player characters.",
    "This requires a full-round action and provokes 3 attacks of opportunity.",
    "The spell slot required is actually 2 levels higher than stated.",
    "This feat has been errata'd and no longer functions as described.",
    "A natural 20 does not apply to this type of check.",
    "This bonus is untyped and therefore does not stack with anything.",
    "The range for this ability is touch only, not ranged.",
    "This class feature is only available at level 20.",
    "Movement during this action is limited to 0 feet.",
    "This requires concentration as a standard action each round.",
]

# 일반 벤치마크 태스크 목록
# MMLU 서브셋 + HellaSwag으로 일반 능력을 측정합니다.
GENERAL_BENCHMARK_TASKS = [
    "mmlu_abstract_algebra",
    "mmlu_high_school_mathematics",
    "hellaswag",
]


def _get_console():
    """
    rich Console 객체를 반환합니다.
    터미널에 색상, 표, 패널 등을 예쁘게 출력해 주는 도구입니다.
    """
    from rich.console import Console

    return Console()


def load_eval_config() -> dict:
    """
    configs/eval.yaml 파일에서 평가 설정을 읽어옵니다.

    반환값:
        dict: 설정값 딕셔너리 (base_model, finetuned_model 등)

    eval.yaml이 없어도 기본값으로 동작할 수 있도록 처리합니다.
    """
    import yaml

    if EVAL_CONFIG_PATH.exists():
        with open(EVAL_CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def ensure_directories():
    """
    벤치마크 결과를 저장할 디렉토리들을 생성합니다.
    이미 존재하면 아무 일도 하지 않습니다.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_TASK_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_TASK_DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Phase 1: 커스텀 D&D 벤치마크 태스크 생성
# ============================================================


def load_validation_data() -> list:
    """
    validation 데이터셋을 로드합니다.

    HuggingFace 데이터셋 라이브러리를 사용하여 로드하며,
    validation split이 없으면 train split의 일부를 사용합니다.

    반환값:
        list: 각 항목이 {"instruction": ..., "output": ...} 형태인 리스트
    """
    from datasets import load_dataset, load_from_disk

    console = _get_console()
    console.print("\n[bold blue]>>> Validation 데이터 로딩 중...[/bold blue]")

    # 먼저 로컬에 저장된 데이터셋을 시도합니다.
    try:
        if DATA_DIR.exists():
            dataset = load_from_disk(str(DATA_DIR))
            console.print(f"    로컬 데이터 로드 완료: [cyan]{DATA_DIR}[/cyan]")
        else:
            # 로컬에 없으면 HuggingFace에서 다운로드합니다.
            dataset = load_dataset("m0no1/dnd-mechanics-dataset")
            console.print("    HuggingFace에서 데이터 다운로드 완료")
    except Exception as e:
        console.print(f"[bold red]    데이터 로드 실패: {e}[/bold red]")
        console.print("[yellow]    먼저 01_download_data.py를 실행해 주세요.[/yellow]")
        sys.exit(1)

    # validation split 확인
    if "validation" in dataset:
        data = dataset["validation"]
        console.print(f"    Validation split 사용: [green]{len(data):,}[/green]개 샘플")
    elif "test" in dataset:
        # validation이 없으면 test split을 사용합니다.
        data = dataset["test"]
        console.print(f"    Test split 사용: [green]{len(data):,}[/green]개 샘플")
    else:
        # 둘 다 없으면 train의 마지막 10%를 validation으로 사용합니다.
        train_data = dataset["train"]
        split_idx = int(len(train_data) * 0.9)
        data = train_data.select(range(split_idx, len(train_data)))
        console.print(
            f"    Train split의 마지막 10% 사용: [green]{len(data):,}[/green]개 샘플"
        )

    return list(data)


def generate_wrong_answers(correct_answer: str, num_wrong: int = 3) -> list:
    """
    정답과 다른 오답 3개를 랜덤으로 생성합니다.

    4지선다 문제를 만들려면 정답 1개 + 오답 3개가 필요합니다.
    오답은 미리 준비된 템플릿에서 랜덤으로 선택합니다.

    매개변수:
        correct_answer: 정답 텍스트
        num_wrong: 생성할 오답 수 (기본값 3)

    반환값:
        list: 오답 텍스트 리스트 (길이 = num_wrong)
    """
    # 정답과 겹치지 않는 템플릿만 선택합니다.
    available = [t for t in WRONG_ANSWER_TEMPLATES if t != correct_answer]

    # 충분한 후보가 없으면 전체에서 선택합니다.
    if len(available) < num_wrong:
        available = WRONG_ANSWER_TEMPLATES

    return random.sample(available, min(num_wrong, len(available)))


def create_mc_dataset(validation_data: list, num_questions: int) -> list:
    """
    validation 데이터를 4지선다(multiple-choice) 형식으로 변환합니다.

    각 문제의 구조:
    {
        "question": "원래 질문 텍스트",
        "choices": ["A) 정답", "B) 오답1", "C) 오답2", "D) 오답3"],
        "answer": 0  (정답의 인덱스, 셔플 후 변경됨)
    }

    매개변수:
        validation_data: validation 데이터 리스트
        num_questions: 생성할 문제 수

    반환값:
        list: 4지선다 문제 리스트
    """
    console = _get_console()
    console.print(f"\n[bold blue]>>> 4지선다 문제 {num_questions}개 생성 중...[/bold blue]")

    # 데이터가 요청 수보다 적으면 전체를 사용합니다.
    if len(validation_data) < num_questions:
        console.print(
            f"    [yellow]데이터가 {len(validation_data)}개뿐이므로 "
            f"전체를 사용합니다.[/yellow]"
        )
        num_questions = len(validation_data)

    # 랜덤으로 샘플을 선택합니다.
    selected = random.sample(validation_data, num_questions)
    mc_questions = []

    for item in selected:
        # instruction 필드에서 질문, output 필드에서 정답을 가져옵니다.
        question = item.get("instruction", item.get("question", ""))
        correct = item.get("output", item.get("answer", ""))

        # 정답이 너무 길면 첫 200자로 자릅니다.
        # lm-eval에서 너무 긴 선택지는 비효율적입니다.
        if len(correct) > 200:
            correct = correct[:197] + "..."

        # 오답 3개를 생성합니다.
        wrong_answers = generate_wrong_answers(correct, num_wrong=3)

        # 정답 + 오답을 합쳐서 셔플합니다.
        # 정답이 항상 같은 위치에 있으면 모델이 위치를 외울 수 있기 때문입니다.
        choices = [correct] + wrong_answers
        random.shuffle(choices)

        # 셔플 후 정답의 새로운 인덱스를 찾습니다.
        answer_idx = choices.index(correct)

        mc_questions.append(
            {
                "question": question,
                "choices": choices,
                "answer": answer_idx,
            }
        )

    console.print(f"    [green]{len(mc_questions)}[/green]개 문제 생성 완료")
    return mc_questions


def save_mc_dataset_jsonl(mc_questions: list):
    """
    4지선다 문제를 JSONL 형식으로 저장합니다.

    JSONL(JSON Lines)이란?
    - 각 줄이 하나의 JSON 객체인 파일 형식입니다.
    - 대용량 데이터를 한 줄씩 읽을 수 있어서 메모리 효율적입니다.
    - lm-evaluation-harness가 이 형식을 지원합니다.

    매개변수:
        mc_questions: 4지선다 문제 리스트
    """
    # test split용 JSONL 파일 경로
    jsonl_path = CUSTOM_TASK_DATA_DIR / "test.jsonl"

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for q in mc_questions:
            # lm-evaluation-harness의 multiple_choice 형식에 맞춥니다.
            record = {
                "question": q["question"],
                "choices": q["choices"],
                "answer": q["answer"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    console = _get_console()
    console.print(
        f"    JSONL 저장 완료: [green]{jsonl_path.relative_to(PROJECT_ROOT)}[/green]"
    )


def create_task_yaml():
    """
    lm-evaluation-harness용 커스텀 태스크 YAML 파일을 생성합니다.

    lm-evaluation-harness란?
    - EleutherAI에서 만든 LLM 평가 프레임워크입니다.
    - MMLU, HellaSwag 등 표준 벤치마크를 쉽게 실행할 수 있습니다.
    - YAML 파일로 커스텀 태스크를 정의할 수도 있습니다.

    이 함수는 D&D 4지선다 태스크의 YAML 설정을 생성합니다.
    """
    import yaml

    # 태스크 정의: lm-evaluation-harness가 이해할 수 있는 형식
    task_config = {
        "task": "dnd_mc",
        "dataset_path": "json",
        # data_files: JSONL 파일 경로를 지정합니다.
        "dataset_kwargs": {
            "data_files": {"test": str(CUSTOM_TASK_DATA_DIR / "test.jsonl")},
        },
        "output_type": "multiple_choice",
        "test_split": "test",
        # doc_to_text: 모델에 보여줄 프롬프트를 구성합니다.
        "doc_to_text": "Question: {{question}}\nA) {{choices[0]}}\nB) {{choices[1]}}\nC) {{choices[2]}}\nD) {{choices[3]}}\nAnswer:",
        # doc_to_target: 정답 인덱스를 지정합니다.
        "doc_to_target": "{{answer}}",
        "doc_to_choice": "{{choices}}",
        "metric_list": [
            {"metric": "acc", "aggregation": "mean", "higher_is_better": True},
            {"metric": "acc_norm", "aggregation": "mean", "higher_is_better": True},
        ],
    }

    yaml_path = CUSTOM_TASK_DIR / "dnd_mc" / "dnd_mc.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(task_config, f, default_flow_style=False, allow_unicode=True)

    console = _get_console()
    console.print(
        f"    태스크 YAML 저장: [green]{yaml_path.relative_to(PROJECT_ROOT)}[/green]"
    )
    return yaml_path


# ============================================================
# Phase 2: lm-evaluation-harness 실행
# ============================================================


def check_lm_eval_installed() -> bool:
    """
    lm-evaluation-harness가 설치되어 있는지 확인합니다.

    반환값:
        bool: 설치되어 있으면 True, 없으면 False
    """
    try:
        import lm_eval  # noqa: F401

        return True
    except ImportError:
        return False


def run_lm_eval_python_api(
    model_path: str,
    tasks: list,
    num_fewshot: int = 0,
    peft_path: str | None = None,
    limit: int | None = None,
) -> dict:
    """
    lm-evaluation-harness Python API를 사용하여 모델을 평가합니다.

    subprocess 대신 Python API를 직접 호출하면:
    - 결과를 딕셔너리로 바로 받을 수 있어서 파싱이 쉽습니다.
    - 에러 처리가 더 깔끔합니다.

    매개변수:
        model_path: HuggingFace 모델 ID 또는 로컬 경로
        tasks: 평가할 태스크 이름 리스트 (예: ["mmlu_abstract_algebra", "hellaswag"])
        num_fewshot: few-shot 예시 수 (0이면 zero-shot)
        peft_path: PEFT/LoRA 어댑터 경로 (None이면 베이스 모델만 사용)
        limit: 태스크당 평가할 최대 샘플 수 (None이면 전체)

    반환값:
        dict: {태스크명: {"acc": 정확도, "acc_norm": 정규화 정확도}} 형태의 딕셔너리
    """
    import lm_eval

    console = _get_console()

    # model_args 문자열을 구성합니다.
    # dtype=float16: float16으로 로드 (load_in_4bit은 lm-eval 0.4.x에서 직접 지원하지 않음)
    model_args = f"pretrained={model_path},dtype=float16"

    # PEFT(LoRA) 어댑터가 있으면 model_args에 추가합니다.
    if peft_path:
        model_args += f",peft={peft_path}"
        console.print(f"    모델: [cyan]{model_path}[/cyan] + LoRA: [cyan]{peft_path}[/cyan]")
    else:
        console.print(f"    모델: [cyan]{model_path}[/cyan] (베이스)")

    console.print(f"    태스크: [yellow]{', '.join(tasks)}[/yellow]")
    console.print(f"    few-shot: {num_fewshot}")

    start_time = time.time()

    try:
        # simple_evaluate: lm-evaluation-harness의 핵심 평가 함수
        results = lm_eval.simple_evaluate(
            model="hf",  # HuggingFace 모델 사용
            model_args=model_args,
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size="auto",  # GPU 메모리에 맞춰 자동 조절
            limit=limit,
        )

        elapsed = time.time() - start_time
        console.print(f"    [green]평가 완료[/green] ({elapsed:.1f}초 소요)")

        # 결과에서 태스크별 점수를 추출합니다.
        parsed = {}
        if "results" in results:
            for task_name, task_results in results["results"].items():
                parsed[task_name] = {
                    # acc: 단순 정확도 (정답 수 / 전체 수)
                    "acc": task_results.get("acc,none", task_results.get("acc", 0.0)),
                    # acc_norm: 길이 정규화 정확도 (선택지 길이 차이를 보정)
                    "acc_norm": task_results.get(
                        "acc_norm,none", task_results.get("acc_norm", 0.0)
                    ),
                }
        return parsed

    except Exception as e:
        console.print(f"    [bold red]평가 실패: {e}[/bold red]")
        return {}


def run_lm_eval_subprocess(
    model_path: str,
    tasks: str,
    num_fewshot: int = 0,
    peft_path: str | None = None,
    include_path: str | None = None,
    limit: int | None = None,
) -> dict:
    """
    lm-evaluation-harness를 subprocess(명령줄)로 실행합니다.

    Python API가 실패할 경우 대체(fallback) 방법으로 사용합니다.
    커스텀 태스크를 실행할 때 --include_path 옵션이 필요한 경우에도 유용합니다.

    매개변수:
        model_path: 모델 경로 또는 HuggingFace ID
        tasks: 쉼표로 구분된 태스크 이름 (예: "mmlu_abstract_algebra,hellaswag")
        num_fewshot: few-shot 예시 수
        peft_path: PEFT 어댑터 경로 (없으면 None)
        include_path: 커스텀 태스크 YAML이 있는 디렉토리 경로
        limit: 태스크당 최대 평가 샘플 수

    반환값:
        dict: {태스크명: {"acc": 정확도, "acc_norm": 정규화 정확도}}
    """
    console = _get_console()

    # model_args 구성
    model_args = f"pretrained={model_path},dtype=float16"
    if peft_path:
        model_args += f",peft={peft_path}"

    # 결과를 저장할 임시 디렉토리를 만듭니다.
    output_dir = OUTPUT_DIR / "lm_eval_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # lm_eval 명령어를 구성합니다.
    # python3.11로 명시 실행 (torch가 python3.11에 설치되어 있음)
    cmd = [
        "python3.11", "-m", "lm_eval",
        "--model",
        "hf",
        "--model_args",
        model_args,
        "--tasks",
        tasks,
        "--num_fewshot",
        str(num_fewshot),
        "--batch_size",
        "auto",
        "--output_path",
        str(output_dir),
    ]

    # 커스텀 태스크의 YAML 파일 위치를 지정합니다.
    if include_path:
        cmd.extend(["--include_path", include_path])

    # 평가 샘플 수를 제한합니다 (빠른 테스트용).
    if limit is not None:
        cmd.extend(["--limit", str(limit)])

    console.print(f"    명령어: [dim]{' '.join(cmd)}[/dim]")

    try:
        # subprocess.run으로 명령어를 실행합니다.
        # capture_output=True: stdout과 stderr을 캡처합니다.
        # text=True: 결과를 문자열로 반환합니다 (바이트 대신).
        # timeout=1800: 30분 제한 (벤치마크는 오래 걸릴 수 있음)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
            cwd=str(PROJECT_ROOT),
        )

        if result.returncode != 0:
            console.print(f"    [bold red]lm_eval 실행 실패[/bold red]")
            console.print(f"    stderr: {result.stderr[:500]}")
            return {}

        # 결과 JSON 파일을 찾아서 파싱합니다.
        return _parse_lm_eval_output(output_dir)

    except subprocess.TimeoutExpired:
        console.print("    [bold red]평가 시간 초과 (30분)[/bold red]")
        return {}
    except FileNotFoundError:
        console.print("    [bold red]lm_eval 명령어를 찾을 수 없습니다[/bold red]")
        return {}


def _parse_lm_eval_output(output_dir: Path) -> dict:
    """
    lm_eval subprocess 실행 결과 JSON 파일을 파싱합니다.

    lm-evaluation-harness는 결과를 JSON 파일로 저장합니다.
    이 함수는 가장 최근 결과 파일을 찾아서 파싱합니다.

    매개변수:
        output_dir: lm_eval 결과가 저장된 디렉토리

    반환값:
        dict: 파싱된 태스크별 결과
    """
    parsed = {}

    # 결과 JSON 파일들을 최신순으로 탐색합니다.
    json_files = sorted(output_dir.rglob("results_*.json"), reverse=True)

    if not json_files:
        # results_*.json이 없으면 다른 패턴의 JSON을 찾습니다.
        json_files = sorted(output_dir.rglob("*.json"), reverse=True)

    if not json_files:
        return parsed

    # 가장 최근 파일을 읽습니다.
    with open(json_files[0], "r", encoding="utf-8") as f:
        data = json.load(f)

    # lm-evaluation-harness 결과 구조에서 태스크별 점수를 추출합니다.
    results_section = data.get("results", {})
    for task_name, task_results in results_section.items():
        parsed[task_name] = {
            "acc": task_results.get("acc,none", task_results.get("acc", 0.0)),
            "acc_norm": task_results.get(
                "acc_norm,none", task_results.get("acc_norm", 0.0)
            ),
        }

    return parsed


def evaluate_model(
    model_path: str,
    tasks: list,
    peft_path: str | None = None,
    include_path: str | None = None,
    num_fewshot: int = 0,
    limit: int | None = None,
) -> dict:
    """
    모델을 평가하는 통합 함수입니다.

    Python API를 먼저 시도하고, 실패하면 subprocess로 대체합니다.
    커스텀 태스크(include_path가 있는 경우)는 subprocess를 사용합니다.

    매개변수:
        model_path: 모델 경로
        tasks: 태스크 리스트
        peft_path: PEFT 어댑터 경로 (옵션)
        include_path: 커스텀 태스크 디렉토리 (옵션)
        num_fewshot: few-shot 수
        limit: 최대 평가 샘플 수

    반환값:
        dict: {태스크명: {"acc": ..., "acc_norm": ...}}
    """
    # 커스텀 태스크는 --include_path가 필요하므로 subprocess를 사용합니다.
    if include_path:
        return run_lm_eval_subprocess(
            model_path=model_path,
            tasks=",".join(tasks),
            num_fewshot=num_fewshot,
            peft_path=peft_path,
            include_path=include_path,
            limit=limit,
        )

    # 일반 태스크는 Python API를 먼저 시도합니다.
    try:
        return run_lm_eval_python_api(
            model_path=model_path,
            tasks=tasks,
            num_fewshot=num_fewshot,
            peft_path=peft_path,
            limit=limit,
        )
    except Exception:
        # Python API 실패 시 subprocess로 대체합니다.
        console = _get_console()
        console.print("    [yellow]Python API 실패, subprocess로 재시도...[/yellow]")
        return run_lm_eval_subprocess(
            model_path=model_path,
            tasks=",".join(tasks),
            num_fewshot=num_fewshot,
            peft_path=peft_path,
            limit=limit,
        )


# ============================================================
# Phase 3: 결과 비교 및 시각화
# ============================================================


def build_comparison_table(
    base_results: dict, ft_results: dict
) -> tuple[list, list]:
    """
    베이스 모델과 파인튜닝 모델의 결과를 비교 테이블로 정리합니다.

    매개변수:
        base_results: 베이스 모델의 평가 결과
        ft_results: 파인튜닝 모델의 평가 결과

    반환값:
        tuple: (테이블 행 리스트, 차트용 데이터 리스트)
            - 행: [태스크명, 베이스 정확도, 파인튜닝 정확도, 변화량]
            - 차트: [{"task": ..., "base": ..., "finetuned": ...}, ...]
    """
    from rich.table import Table

    console = _get_console()

    # 모든 태스크명을 합칩니다 (중복 제거).
    all_tasks = sorted(set(list(base_results.keys()) + list(ft_results.keys())))

    rows = []
    chart_data = []

    for task in all_tasks:
        base_acc = base_results.get(task, {}).get("acc", 0.0)
        ft_acc = ft_results.get(task, {}).get("acc", 0.0)
        # 변화량: 양수면 파인튜닝이 더 좋고, 음수면 나빠진 것입니다.
        diff = ft_acc - base_acc

        rows.append(
            {
                "task": task,
                "base_acc": base_acc,
                "ft_acc": ft_acc,
                "diff": diff,
            }
        )
        chart_data.append(
            {
                "task": task,
                "base": base_acc,
                "finetuned": ft_acc,
            }
        )

    # ---- rich 테이블 출력 ----
    table = Table(title="벤치마크 결과 비교 (베이스 vs 파인튜닝)")
    table.add_column("태스크", style="cyan", justify="left")
    table.add_column("베이스 모델 (Acc)", style="white", justify="right")
    table.add_column("파인튜닝 모델 (Acc)", style="white", justify="right")
    table.add_column("변화량", justify="right")

    for row in rows:
        # 변화량에 따라 색상을 다르게 표시합니다.
        # 양수(향상): 초록색, 음수(하락): 빨간색, 0: 노란색
        if row["diff"] > 0.001:
            diff_str = f"[bold green]+{row['diff']:.4f}[/bold green]"
        elif row["diff"] < -0.001:
            diff_str = f"[bold red]{row['diff']:.4f}[/bold red]"
        else:
            diff_str = f"[yellow]{row['diff']:.4f}[/yellow]"

        table.add_row(
            row["task"],
            f"{row['base_acc']:.4f}",
            f"{row['ft_acc']:.4f}",
            diff_str,
        )

    console.print()
    console.print(table)
    console.print()

    return rows, chart_data


def save_comparison_chart(chart_data: list, output_path: Path):
    """
    베이스 vs 파인튜닝 모델의 비교 차트를 PNG로 저장합니다.

    막대 그래프(bar chart)로 태스크별 정확도를 나란히 비교합니다.
    왼쪽이 베이스 모델, 오른쪽이 파인튜닝 모델입니다.

    매개변수:
        chart_data: [{"task": ..., "base": ..., "finetuned": ...}, ...]
        output_path: 차트를 저장할 파일 경로 (PNG)
    """
    import matplotlib

    # GUI가 없는 서버 환경(SSH 접속 등)에서도 그래프를 생성할 수 있도록 합니다.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    console = _get_console()

    if not chart_data:
        console.print("    [yellow]차트 데이터가 없어서 차트를 생성하지 않습니다.[/yellow]")
        return

    # ---- 데이터 준비 ----
    tasks = [d["task"] for d in chart_data]
    base_scores = [d["base"] * 100 for d in chart_data]  # 퍼센트로 변환
    ft_scores = [d["finetuned"] * 100 for d in chart_data]

    # x축 위치를 설정합니다.
    x = np.arange(len(tasks))
    width = 0.35  # 막대 너비

    # ---- 그래프 생성 ----
    fig, ax = plt.subplots(figsize=(max(10, len(tasks) * 2.5), 7))

    # 베이스 모델 막대 (파란색)
    bars_base = ax.bar(
        x - width / 2,
        base_scores,
        width,
        label="Base Model",
        color="#4A90D9",
        edgecolor="#2C3E50",
        alpha=0.85,
    )

    # 파인튜닝 모델 막대 (주황색)
    bars_ft = ax.bar(
        x + width / 2,
        ft_scores,
        width,
        label="Fine-tuned Model",
        color="#E8833A",
        edgecolor="#2C3E50",
        alpha=0.85,
    )

    # ---- 막대 위에 수치 표시 ----
    # 각 막대 위에 정확도 값을 표시하면 읽기 쉽습니다.
    for bar in bars_base:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),  # 막대 위로 4포인트 올림
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    for bar in bars_ft:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # ---- 그래프 꾸미기 ----
    ax.set_title(
        "Benchmark Comparison: Base vs Fine-tuned Model",
        fontsize=16,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlabel("Benchmark Task", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_xticks(x)
    # 태스크 이름이 길 수 있으므로 살짝 기울입니다.
    ax.set_xticklabels(tasks, rotation=20, ha="right", fontsize=10)
    ax.legend(fontsize=11, loc="upper right")

    # y축 범위를 0~100으로 설정합니다 (퍼센트이므로).
    ax.set_ylim(0, min(max(base_scores + ft_scores) * 1.3, 105))
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()

    # ---- PNG로 저장 ----
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    console.print(
        f"    차트 저장 완료: [green]{output_path.relative_to(PROJECT_ROOT)}[/green]"
    )


def save_results_json(
    base_results: dict, ft_results: dict, comparison_rows: list, metadata: dict
):
    """
    벤치마크 결과를 JSON 파일로 저장합니다.

    나중에 결과를 다시 확인하거나 다른 도구에서 활용할 수 있도록
    모든 결과를 구조화된 JSON으로 저장합니다.

    매개변수:
        base_results: 베이스 모델 평가 결과
        ft_results: 파인튜닝 모델 평가 결과
        comparison_rows: 비교 테이블 행 리스트
        metadata: 실험 메타데이터 (모델명, 실행 시각 등)
    """
    output = {
        "metadata": metadata,
        "base_model_results": {
            task: {k: float(v) for k, v in scores.items()}
            for task, scores in base_results.items()
        },
        "finetuned_model_results": {
            task: {k: float(v) for k, v in scores.items()}
            for task, scores in ft_results.items()
        },
        "comparison": [
            {
                "task": row["task"],
                "base_acc": float(row["base_acc"]),
                "finetuned_acc": float(row["ft_acc"]),
                "diff": float(row["diff"]),
            }
            for row in comparison_rows
        ],
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    console = _get_console()
    console.print(
        f"    결과 JSON 저장: [green]{RESULTS_JSON_PATH.relative_to(PROJECT_ROOT)}[/green]"
    )


# ============================================================
# Phase 4: MLflow 로깅
# ============================================================


def log_to_mlflow(
    base_results: dict,
    ft_results: dict,
    comparison_rows: list,
    base_model: str,
    lora_path: str,
):
    """
    벤치마크 결과를 MLflow에 기록합니다.

    MLflow란?
    - 머신러닝 실험을 추적(tracking)하고 관리하는 오픈소스 플랫폼입니다.
    - 파라미터, 메트릭, 아티팩트(파일)를 기록하여 실험을 재현할 수 있습니다.
    - 웹 UI(기본: http://localhost:5000)에서 결과를 시각적으로 비교할 수 있습니다.

    매개변수:
        base_results: 베이스 모델 결과
        ft_results: 파인튜닝 모델 결과
        comparison_rows: 비교 행 리스트
        base_model: 베이스 모델명
        lora_path: LoRA 어댑터 경로
    """
    console = _get_console()

    try:
        import mlflow
    except ImportError:
        console.print(
            "    [yellow]mlflow가 설치되어 있지 않아 로깅을 건너뜁니다.[/yellow]"
        )
        console.print("    [dim]설치: pip install mlflow[/dim]")
        return

    console.print("\n[bold blue]>>> MLflow에 벤치마크 결과 로깅 중...[/bold blue]")

    # MLflow 실험 이름을 설정합니다.
    # 같은 실험 이름 아래에서 여러 번 실행한 결과를 비교할 수 있습니다.
    mlflow.set_experiment("dnd-benchmark")

    with mlflow.start_run(run_name="benchmark-comparison"):
        # ---- 파라미터 기록 ----
        # 이번 실험에서 사용한 설정값들을 기록합니다.
        mlflow.log_param("base_model", base_model)
        mlflow.log_param("lora_path", lora_path)
        mlflow.log_param("num_mc_questions", NUM_MC_QUESTIONS)
        mlflow.log_param("general_tasks", ",".join(GENERAL_BENCHMARK_TASKS))

        # ---- 메트릭 기록 ----
        # 각 태스크별 정확도를 메트릭으로 기록합니다.
        for task, scores in base_results.items():
            mlflow.log_metric(f"base_{task}_acc", scores.get("acc", 0.0))

        for task, scores in ft_results.items():
            mlflow.log_metric(f"ft_{task}_acc", scores.get("acc", 0.0))

        # 태스크별 변화량(diff)도 기록합니다.
        for row in comparison_rows:
            mlflow.log_metric(f"diff_{row['task']}", row["diff"])

        # ---- 아티팩트(파일) 기록 ----
        # 결과 JSON과 비교 차트를 MLflow에 업로드합니다.
        if RESULTS_JSON_PATH.exists():
            mlflow.log_artifact(str(RESULTS_JSON_PATH))
        if CHART_PATH.exists():
            mlflow.log_artifact(str(CHART_PATH))

    console.print("    [green]MLflow 로깅 완료[/green]")


# ============================================================
# Phase 5: 요약 출력
# ============================================================


def print_summary(comparison_rows: list, base_model: str, lora_path: str):
    """
    전체 벤치마크 결과를 요약하여 출력합니다.

    각 벤치마크 결과의 의미를 해석하고,
    Catastrophic Forgetting 여부를 판단하여 알려줍니다.

    매개변수:
        comparison_rows: 비교 테이블 행 리스트
        base_model: 베이스 모델명
        lora_path: LoRA 어댑터 경로
    """
    from rich.panel import Panel

    console = _get_console()

    # ---- 결과 해석 ----
    # D&D 태스크에서의 향상과 일반 태스크에서의 변화를 분석합니다.
    dnd_rows = [r for r in comparison_rows if "dnd" in r["task"].lower()]
    general_rows = [r for r in comparison_rows if "dnd" not in r["task"].lower()]

    lines = [
        f"[bold]베이스 모델:[/bold]  {base_model}",
        f"[bold]LoRA 경로:[/bold]   {lora_path}",
        "",
    ]

    # D&D 벤치마크 결과 해석
    if dnd_rows:
        dnd_diff = sum(r["diff"] for r in dnd_rows) / len(dnd_rows)
        if dnd_diff > 0:
            lines.append(
                f"[bold green]D&D 벤치마크:[/bold green] "
                f"평균 +{dnd_diff:.4f} 향상 (파인튜닝 효과 확인!)"
            )
        else:
            lines.append(
                f"[bold red]D&D 벤치마크:[/bold red] "
                f"평균 {dnd_diff:.4f} (추가 학습 필요)"
            )

    # 일반 벤치마크 결과 해석 (Catastrophic Forgetting 판단)
    if general_rows:
        general_diff = sum(r["diff"] for r in general_rows) / len(general_rows)
        if general_diff >= -0.02:
            # 2% 이내의 하락은 정상 범위입니다.
            lines.append(
                f"[bold green]일반 벤치마크:[/bold green] "
                f"평균 {general_diff:+.4f} (Catastrophic Forgetting 없음)"
            )
        else:
            lines.append(
                f"[bold red]일반 벤치마크:[/bold red] "
                f"평균 {general_diff:+.4f} (Catastrophic Forgetting 주의!)"
            )
            lines.append(
                "    -> LoRA rank를 낮추거나 학습률을 줄여보세요."
            )

    lines.extend(
        [
            "",
            f"[bold]결과 파일:[/bold]",
            f"  JSON: [green]outputs/benchmark_results.json[/green]",
            f"  차트: [green]outputs/benchmark_comparison.png[/green]",
        ]
    )

    console.print(
        Panel(
            "\n".join(lines),
            title="[bold green]벤치마크 완료 요약[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )


# ============================================================
# 메인 실행 함수
# ============================================================


def parse_args():
    """
    명령줄 인자를 파싱합니다.

    사용 가능한 옵션:
        --base-model: 베이스 모델 경로/ID (기본: configs/eval.yaml의 값)
        --lora-path: LoRA 어댑터 경로 (기본: models/sft-dnd-lora)
        --num-questions: D&D 4지선다 문제 수 (기본: 100)
        --skip-general: 일반 벤치마크 생략 (빠르게 D&D만 테스트)
        --skip-dnd: D&D 커스텀 벤치마크 생략
        --limit: 태스크당 최대 샘플 수 (빠른 테스트용)
        --seed: 랜덤 시드 (재현 가능한 결과용)
    """
    parser = argparse.ArgumentParser(
        description="자동 벤치마크: 베이스 모델 vs 파인튜닝 모델 비교 평가",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
    # 전체 벤치마크 실행
    python scripts/08_benchmark.py

    # 베이스 모델 지정
    python scripts/08_benchmark.py --base-model meta-llama/Llama-3.1-8B-Instruct

    # D&D 벤치마크만 빠르게 실행
    python scripts/08_benchmark.py --skip-general --limit 50

    # 일반 벤치마크만 실행 (Catastrophic Forgetting 확인)
    python scripts/08_benchmark.py --skip-dnd
        """,
    )

    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="베이스 모델 경로 또는 HuggingFace ID (기본: eval.yaml의 값)",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default=None,
        help="LoRA 어댑터 경로 (기본: models/sft-dnd-lora)",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=NUM_MC_QUESTIONS,
        help=f"D&D 4지선다 문제 수 (기본: {NUM_MC_QUESTIONS})",
    )
    parser.add_argument(
        "--skip-general",
        action="store_true",
        help="일반 벤치마크(MMLU, HellaSwag)를 생략합니다",
    )
    parser.add_argument(
        "--skip-dnd",
        action="store_true",
        help="D&D 커스텀 벤치마크를 생략합니다",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="태스크당 최대 평가 샘플 수 (빠른 테스트용)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="랜덤 시드 (기본: 42, 재현 가능한 결과를 위해 고정)",
    )

    return parser.parse_args()


def main():
    """
    메인 실행 함수: 전체 벤치마크 파이프라인을 순서대로 실행합니다.

    실행 순서:
    1. 설정 로드 및 디렉토리 생성
    2. lm-evaluation-harness 설치 확인
    3. D&D 커스텀 벤치마크 태스크 생성
    4. 베이스 모델 평가
    5. 파인튜닝 모델 평가
    6. 결과 비교 테이블 생성
    7. 비교 차트 생성 (PNG)
    8. MLflow 로깅
    9. 결과 JSON 저장
    10. 요약 출력
    """
    console = _get_console()
    args = parse_args()

    console.print("\n" + "=" * 60)
    console.print("[bold blue]  자동 벤치마크: 베이스 vs 파인튜닝 모델 비교[/bold blue]")
    console.print("=" * 60)

    # ---- Step 1: 설정 로드 ----
    config = load_eval_config()
    base_model = args.base_model or config.get("base_model", DEFAULT_BASE_MODEL)
    lora_path = args.lora_path or config.get("finetuned_model", DEFAULT_LORA_PATH)

    # LoRA 경로가 상대 경로이면 프로젝트 루트 기준으로 변환합니다.
    lora_abs_path = Path(lora_path)
    if not lora_abs_path.is_absolute():
        lora_abs_path = PROJECT_ROOT / lora_path
    # lora-adapter/ 하위 디렉토리 자동 탐색 (04_evaluate.py, 05_export_gguf.py와 동일)
    lora_subdir = lora_abs_path / "lora-adapter"
    if (lora_subdir / "adapter_config.json").exists():
        lora_abs_path = lora_subdir

    console.print(f"\n[bold]설정:[/bold]")
    console.print(f"  베이스 모델: [cyan]{base_model}[/cyan]")
    console.print(f"  LoRA 경로:  [cyan]{lora_abs_path}[/cyan]")
    console.print(f"  랜덤 시드:  [cyan]{args.seed}[/cyan]")

    # 랜덤 시드를 고정합니다.
    # 같은 시드를 사용하면 같은 결과를 재현할 수 있습니다.
    random.seed(args.seed)

    # 디렉토리 생성
    ensure_directories()

    # ---- Step 2: lm-evaluation-harness 설치 확인 ----
    if not check_lm_eval_installed():
        console.print(
            "\n[bold red]lm-evaluation-harness가 설치되어 있지 않습니다![/bold red]"
        )
        console.print("[yellow]다음 명령어로 설치해 주세요:[/yellow]")
        console.print("[dim]  pip install lm-eval[/dim]")
        console.print("[dim]  # 또는[/dim]")
        console.print(
            "[dim]  pip install git+https://github.com/EleutherAI/lm-evaluation-harness.git[/dim]"
        )
        sys.exit(1)

    console.print("\n[green]lm-evaluation-harness 설치 확인 완료[/green]")

    # LoRA 어댑터 존재 확인
    if not lora_abs_path.exists():
        console.print(
            f"\n[bold yellow]경고: LoRA 어댑터를 찾을 수 없습니다: {lora_abs_path}[/bold yellow]"
        )
        console.print("[yellow]파인튜닝 모델 평가를 건너뛰고 베이스 모델만 평가합니다.[/yellow]")
        lora_abs_path = None

    # ---- Step 3: 평가할 태스크 목록 구성 ----
    # 베이스 모델과 파인튜닝 모델 각각의 전체 결과를 저장할 딕셔너리
    all_base_results = {}
    all_ft_results = {}

    # ============================================================
    # D&D 커스텀 벤치마크
    # ============================================================
    if not args.skip_dnd:
        console.print("\n[bold magenta]========================================[/bold magenta]")
        console.print("[bold magenta]  Phase 1: D&D 커스텀 벤치마크 태스크 생성[/bold magenta]")
        console.print("[bold magenta]========================================[/bold magenta]")

        # validation 데이터를 로드합니다.
        validation_data = load_validation_data()

        # 4지선다 문제를 생성합니다.
        mc_questions = create_mc_dataset(validation_data, args.num_questions)

        # JSONL과 YAML 파일을 저장합니다.
        save_mc_dataset_jsonl(mc_questions)
        create_task_yaml()

        console.print(
            "\n[bold magenta]========================================[/bold magenta]"
        )
        console.print(
            "[bold magenta]  Phase 2: D&D 벤치마크 평가 실행[/bold magenta]"
        )
        console.print(
            "[bold magenta]========================================[/bold magenta]"
        )

        # ---- 베이스 모델로 D&D 태스크 평가 ----
        console.print("\n[bold]>> 베이스 모델 - D&D 벤치마크[/bold]")
        dnd_base = evaluate_model(
            model_path=base_model,
            tasks=["dnd_mc"],
            include_path=str(CUSTOM_TASK_DIR),
            limit=args.limit,
        )
        all_base_results.update(dnd_base)

        # ---- 파인튜닝 모델로 D&D 태스크 평가 ----
        if lora_abs_path:
            console.print("\n[bold]>> 파인튜닝 모델 - D&D 벤치마크[/bold]")
            dnd_ft = evaluate_model(
                model_path=base_model,
                tasks=["dnd_mc"],
                peft_path=str(lora_abs_path),
                include_path=str(CUSTOM_TASK_DIR),
                limit=args.limit,
            )
            all_ft_results.update(dnd_ft)

    # ============================================================
    # 일반 벤치마크 (Catastrophic Forgetting 측정)
    # ============================================================
    if not args.skip_general:
        console.print(
            "\n[bold magenta]========================================[/bold magenta]"
        )
        console.print(
            "[bold magenta]  Phase 3: 일반 벤치마크 (Catastrophic Forgetting 측정)[/bold magenta]"
        )
        console.print(
            "[bold magenta]========================================[/bold magenta]"
        )

        # ---- 베이스 모델로 일반 태스크 평가 ----
        console.print("\n[bold]>> 베이스 모델 - 일반 벤치마크[/bold]")
        general_base = evaluate_model(
            model_path=base_model,
            tasks=GENERAL_BENCHMARK_TASKS,
            num_fewshot=0,
            limit=args.limit,
        )
        all_base_results.update(general_base)

        # ---- 파인튜닝 모델로 일반 태스크 평가 ----
        if lora_abs_path:
            console.print("\n[bold]>> 파인튜닝 모델 - 일반 벤치마크[/bold]")
            general_ft = evaluate_model(
                model_path=base_model,
                tasks=GENERAL_BENCHMARK_TASKS,
                peft_path=str(lora_abs_path),
                num_fewshot=0,
                limit=args.limit,
            )
            all_ft_results.update(general_ft)

    # ============================================================
    # 결과 비교 및 시각화
    # ============================================================
    console.print("\n[bold magenta]========================================[/bold magenta]")
    console.print("[bold magenta]  Phase 4: 결과 비교 및 시각화[/bold magenta]")
    console.print("[bold magenta]========================================[/bold magenta]")

    # 결과가 하나도 없으면 종료합니다.
    if not all_base_results and not all_ft_results:
        console.print("[bold red]평가 결과가 없습니다. 오류를 확인해 주세요.[/bold red]")
        sys.exit(1)

    # 비교 테이블 생성 및 출력
    comparison_rows, chart_data = build_comparison_table(all_base_results, all_ft_results)

    # 비교 차트 생성 (matplotlib bar chart)
    save_comparison_chart(chart_data, CHART_PATH)

    # 실험 메타데이터 구성
    metadata = {
        "base_model": base_model,
        "lora_path": str(lora_abs_path) if lora_abs_path else None,
        "num_mc_questions": args.num_questions,
        "general_tasks": GENERAL_BENCHMARK_TASKS if not args.skip_general else [],
        "seed": args.seed,
        "limit": args.limit,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 결과를 JSON으로 저장합니다.
    save_results_json(all_base_results, all_ft_results, comparison_rows, metadata)

    # ---- MLflow 로깅 ----
    log_to_mlflow(
        base_results=all_base_results,
        ft_results=all_ft_results,
        comparison_rows=comparison_rows,
        base_model=base_model,
        lora_path=str(lora_abs_path) if lora_abs_path else "N/A",
    )

    # ---- 최종 요약 출력 ----
    print_summary(comparison_rows, base_model, str(lora_abs_path) if lora_abs_path else "N/A")


# ============================================================
# 이 파일이 직접 실행될 때만 main()을 호출합니다.
# 다른 파일에서 import할 때는 실행되지 않습니다.
#
# 예시:
#   python scripts/08_benchmark.py  -> main() 실행됨
#   from scripts.benchmark import evaluate_model  -> main() 실행 안 됨
# ============================================================
if __name__ == "__main__":
    main()
