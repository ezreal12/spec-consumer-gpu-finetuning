#!/usr/bin/env python3
"""
============================================================
04_evaluate.py - 베이스 모델 vs 파인튜닝 모델 비교 평가 스크립트
============================================================

이 스크립트는 파인튜닝(LoRA) 전후의 모델 성능을 비교합니다.

평가 방법 2가지:
  A. 자동 평가: validation 데이터에서 샘플을 뽑아 메트릭으로 비교
  B. 고정 질문 평가: 미리 정의된 D&D 질문으로 답변 품질 비교

결과물:
  - outputs/eval_comparison.json  : 메트릭 수치 (JSON)
  - outputs/eval_side_by_side.txt : 두 모델 답변 나란히 비교 (텍스트)
  - MLflow에 메트릭 로깅

사용법:
  python scripts/04_evaluate.py
"""

# ============================================================
# 라이브러리 임포트
# ============================================================
import json       # 결과를 JSON 파일로 저장하기 위한 라이브러리
import os         # 파일 경로, 디렉토리 생성 등 운영체제 기능
import random     # validation 데이터에서 랜덤 샘플 추출용
import re         # 정규식(Regular Expression)으로 D&D 용어 탐지
import sys        # 시스템 관련 기능 (경로 추가 등)
import textwrap   # 긴 텍스트를 보기 좋게 줄바꿈
from datetime import datetime  # 평가 실행 시간 기록

import yaml       # YAML 설정 파일 읽기
import torch      # PyTorch - 딥러닝 프레임워크
from datasets import load_from_disk  # 저장된 데이터셋 불러오기
from rich.console import Console     # 터미널에 예쁘게 출력
from rich.table import Table         # 터미널용 테이블 생성
from rich.panel import Panel         # 터미널용 패널(박스) 생성
from tqdm import tqdm                # 진행률 표시 막대

# ============================================================
# Unsloth - 빠른 추론을 위한 최적화 라이브러리
# ============================================================
from unsloth import FastLanguageModel

# ============================================================
# MLflow - 실험 추적 및 메트릭 로깅
# ============================================================
import mlflow

# Rich 콘솔 객체 생성 (터미널 출력용)
console = Console()


# ============================================================
# 1. 설정 파일 로드
# ============================================================
def load_config(config_path: str = "configs/eval.yaml") -> dict:
    """
    YAML 설정 파일을 읽어서 Python 딕셔너리로 반환합니다.

    매개변수:
        config_path: 설정 파일 경로 (기본값: configs/eval.yaml)

    반환값:
        dict: 설정값이 담긴 딕셔너리
    """
    # 파일이 존재하는지 먼저 확인
    if not os.path.exists(config_path):
        console.print(f"[red]설정 파일을 찾을 수 없습니다: {config_path}[/red]")
        sys.exit(1)

    # YAML 파일 읽기
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    console.print(f"[green]설정 파일 로드 완료: {config_path}[/green]")
    return config


# ============================================================
# 2. 모델 로드 함수
# ============================================================
def load_base_model(model_name: str, max_seq_length: int = 2048):
    """
    베이스 모델(파인튜닝 전 원본)을 로드합니다.

    매개변수:
        model_name: Hugging Face 모델 ID (예: "unsloth/Llama-3.2-3B-Instruct")
        max_seq_length: 최대 시퀀스 길이 (토큰 수)

    반환값:
        tuple: (모델 객체, 토크나이저 객체)
    """
    console.print(f"\n[cyan]베이스 모델 로드 중: {model_name}[/cyan]")

    # Unsloth의 FastLanguageModel로 모델과 토크나이저를 함께 로드
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        # 4비트 양자화: GPU 메모리를 크게 절약 (정확도 약간 감소)
        load_in_4bit=True,
        dtype=None,  # 자동으로 최적 데이터 타입 선택
    )

    # 추론 모드로 전환 (학습용 기능 비활성화 → 속도 2배 향상)
    FastLanguageModel.for_inference(model)

    console.print("[green]베이스 모델 로드 완료[/green]")
    return model, tokenizer


def load_finetuned_model(
    base_model_name: str,
    adapter_path: str,
    max_seq_length: int = 2048,
):
    """
    파인튜닝된 모델(베이스 + LoRA 어댑터)을 로드합니다.

    LoRA 어댑터란?
    - 원본 모델의 일부 가중치만 수정한 "패치" 같은 것
    - 전체 모델을 복사하지 않아 저장 공간이 적게 듦 (수십 MB)
    - 베이스 모델 위에 어댑터를 "얹어서" 사용

    매개변수:
        base_model_name: 베이스 모델 ID
        adapter_path: LoRA 어댑터가 저장된 로컬 경로
        max_seq_length: 최대 시퀀스 길이

    반환값:
        tuple: (모델 객체, 토크나이저 객체)
    """
    console.print(f"\n[cyan]파인튜닝 모델 로드 중: {adapter_path}[/cyan]")

    # 어댑터 디렉토리 존재 확인 — lora-adapter 하위 디렉토리 우선 탐색
    actual_path = adapter_path
    lora_subdir = os.path.join(adapter_path, "lora-adapter")
    if os.path.exists(os.path.join(lora_subdir, "adapter_config.json")):
        actual_path = lora_subdir
    elif not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        console.print(
            f"[red]어댑터 경로를 찾을 수 없습니다: {adapter_path}[/red]"
        )
        console.print(
            "[yellow]먼저 03_train_sft.py로 파인튜닝을 완료해주세요.[/yellow]"
        )
        sys.exit(1)

    console.print(f"[dim]어댑터 실제 경로: {actual_path}[/dim]")

    # 베이스 모델을 먼저 로드한 뒤, LoRA 어댑터를 적용
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=actual_path,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    # 추론 모드로 전환
    FastLanguageModel.for_inference(model)

    console.print("[green]파인튜닝 모델 로드 완료[/green]")
    return model, tokenizer


# ============================================================
# 3. 답변 생성 함수
# ============================================================
def generate_answer(
    model,
    tokenizer,
    question: str,
    system_prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.1,
    top_p: float = 0.9,
) -> str:
    """
    주어진 질문에 대해 모델의 답변을 생성합니다.

    매개변수:
        model: 언어 모델 객체
        tokenizer: 토크나이저 (텍스트 ↔ 토큰 변환기)
        question: 사용자 질문 (문자열)
        system_prompt: 시스템 프롬프트 (모델 역할 지정)
        max_new_tokens: 최대 생성 토큰 수
        temperature: 생성 온도 (0에 가까울수록 결정적)
        top_p: nucleus sampling 파라미터

    반환값:
        str: 모델이 생성한 답변 텍스트
    """
    # 채팅 형식의 메시지 구성 (시스템 + 사용자 질문)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    # 토크나이저의 chat_template을 사용하여 프롬프트 생성
    # add_generation_prompt=True: 모델이 답변을 시작하도록 유도
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # 텍스트를 토큰(숫자)으로 변환하고 GPU로 전송
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    # 모델로 답변 생성 (gradient 계산 불필요 → 메모리 절약)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            # 반복 방지: 같은 토큰이 반복되면 페널티 부여
            repetition_penalty=1.1,
            # do_sample=True: temperature, top_p 사용하려면 필요
            do_sample=True if temperature > 0 else False,
        )

    # 생성된 토큰을 텍스트로 변환
    # 입력 부분은 제외하고 새로 생성된 부분만 디코딩
    generated_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return answer.strip()


# ============================================================
# 4. 메트릭 계산 함수들
# ============================================================
def calc_keyword_match_rate(
    reference: str, generated: str, keywords: list[str]
) -> float:
    """
    키워드 매칭율을 계산합니다.

    정답(reference)에 포함된 D&D 핵심 키워드가
    생성된 답변(generated)에도 포함되어 있는지 비율을 측정합니다.

    예시:
        정답에 "AC", "damage", "d20"이 있고
        생성 답변에 "AC", "damage"만 있으면 → 2/3 = 66.7%

    매개변수:
        reference: 정답 텍스트
        generated: 모델이 생성한 답변
        keywords: D&D 핵심 키워드 리스트

    반환값:
        float: 매칭율 (0.0 ~ 1.0)
    """
    # 정답에 실제로 등장하는 키워드만 필터링
    # (정답에 없는 키워드는 평가 대상이 아님)
    reference_lower = reference.lower()
    relevant_keywords = [
        kw for kw in keywords if kw.lower() in reference_lower
    ]

    # 정답에 키워드가 하나도 없으면 평가 불가 → 1.0 반환
    if not relevant_keywords:
        return 1.0

    # 생성 답변에 해당 키워드가 포함된 개수 세기
    generated_lower = generated.lower()
    matched = sum(
        1 for kw in relevant_keywords if kw.lower() in generated_lower
    )

    return matched / len(relevant_keywords)


def calc_response_completeness(generated: str) -> dict:
    """
    응답 완성도를 평가합니다.

    다음 두 가지를 확인합니다:
    1. 빈 응답인지 (모델이 아무 말도 안 한 경우)
    2. 반복 응답인지 (같은 문장/단어가 반복되는 경우)

    매개변수:
        generated: 모델이 생성한 답변

    반환값:
        dict: {
            "is_empty": True/False (빈 응답 여부),
            "is_repetitive": True/False (반복 응답 여부),
            "word_count": 단어 수
        }
    """
    result = {
        "is_empty": False,
        "is_repetitive": False,
        "word_count": 0,
    }

    # 빈 응답 체크: 공백 제거 후 길이가 10자 미만이면 빈 응답으로 판단
    stripped = generated.strip()
    if len(stripped) < 10:
        result["is_empty"] = True
        return result

    # 단어 수 계산
    words = stripped.split()
    result["word_count"] = len(words)

    # 반복 응답 체크: 고유 단어 비율이 너무 낮으면 반복으로 판단
    # 예: "damage damage damage damage" → 고유 단어 1개 / 전체 4개 = 25%
    if len(words) > 10:
        unique_ratio = len(set(w.lower() for w in words)) / len(words)
        # 고유 단어 비율이 20% 미만이면 반복 응답으로 판단
        if unique_ratio < 0.2:
            result["is_repetitive"] = True

    # 연속 3-gram(3단어 묶음) 반복 체크
    if len(words) > 15:
        trigrams = [
            " ".join(words[i : i + 3]) for i in range(len(words) - 2)
        ]
        unique_trigrams = set(trigrams)
        # 3-gram의 50% 이상이 중복이면 반복 응답
        if len(unique_trigrams) / len(trigrams) < 0.5:
            result["is_repetitive"] = True

    return result


def calc_dnd_term_density(generated: str) -> float:
    """
    D&D 용어 밀도를 측정합니다.

    정규식으로 D&D 관련 용어가 답변에 얼마나 자주 등장하는지 계산합니다.
    밀도 = (D&D 용어 등장 횟수) / (전체 단어 수)

    매개변수:
        generated: 모델이 생성한 답변

    반환값:
        float: D&D 용어 밀도 (0.0 ~ 1.0)
    """
    # D&D 관련 용어를 찾기 위한 정규식 패턴들
    # \b는 단어 경계(boundary) - "d20"은 잡지만 "ld20"은 안 잡음
    dnd_patterns = [
        r"\bd\d+\b",                      # 주사위: d4, d6, d8, d10, d12, d20
        r"\b\d+d\d+\b",                   # 주사위 표현: 2d6, 3d8, 1d20
        r"\bAC\b",                         # Armor Class (방어도)
        r"\bDC\b",                         # Difficulty Class (난이도)
        r"\bHP\b",                         # Hit Points (체력)
        r"\bhit points?\b",               # hit point / hit points
        r"\bsaving throws?\b",            # 내성 굴림
        r"\battack rolls?\b",             # 공격 굴림
        r"\bspell(?:s|casting)?\b",       # 주문/주문시전
        r"\b(?:str|dex|con|int|wis|cha)\b",  # 능력치 약어
        r"\bstrength\b",                   # 힘
        r"\bdexterity\b",                  # 민첩
        r"\bconstitution\b",              # 건강
        r"\bintelligence\b",              # 지능
        r"\bwisdom\b",                     # 지혜
        r"\bcharisma\b",                   # 매력
        r"\bfeat\b",                       # 특기
        r"\bmodifier\b",                   # 수정치
        r"\bbonus\b",                      # 보너스
        r"\bdamage\b",                     # 피해
        r"\blevel\b",                      # 레벨
        r"\bclass\b",                      # 클래스(직업)
        r"\brace\b",                       # 종족
        r"\bskill check\b",              # 기술 판정
        r"\binitiative\b",               # 선제점
        r"\bflanking\b",                  # 측면 공격
        r"\bgrapple\b",                   # 잡기
        r"\bcritical hit\b",             # 치명타
        r"\bnatural \d+\b",              # natural 1, natural 20
    ]

    # 전체 단어 수 계산
    words = generated.split()
    if not words:
        return 0.0

    # 모든 패턴에 대해 매치 횟수 합산
    total_matches = 0
    text_lower = generated.lower()
    for pattern in dnd_patterns:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        total_matches += len(matches)

    # 밀도 = D&D 용어 수 / 전체 단어 수
    density = total_matches / len(words)
    return density


# ============================================================
# 5. 자동 평가 (Validation Set)
# ============================================================
def run_auto_evaluation(
    base_model,
    base_tokenizer,
    ft_model,
    ft_tokenizer,
    config: dict,
) -> dict:
    """
    Validation 데이터셋에서 샘플을 뽑아 두 모델을 자동으로 평가합니다.

    과정:
    1. validation 데이터 로드 → 랜덤 샘플 추출
    2. 각 샘플에 대해 두 모델로 답변 생성
    3. 메트릭(키워드 매칭율, 완성도, D&D 용어 밀도) 계산
    4. 결과 집계 및 반환

    매개변수:
        base_model: 베이스 모델 객체
        base_tokenizer: 베이스 모델 토크나이저
        ft_model: 파인튜닝 모델 객체
        ft_tokenizer: 파인튜닝 모델 토크나이저
        config: 평가 설정 딕셔너리

    반환값:
        dict: 평가 결과 (메트릭, 상세 결과 포함)
    """
    console.print(
        Panel(
            "[bold cyan]자동 평가 시작 (Validation Set)[/bold cyan]",
            title="Phase A",
        )
    )

    # --- 5-1. Validation 데이터 로드 ---
    val_data_path = os.path.join(
        config.get("dataset_dir", "data/processed/dnd-mechanics-chat"),
        "validation"
    )
    if not os.path.exists(val_data_path):
        console.print(
            f"[red]Validation 데이터를 찾을 수 없습니다: {val_data_path}[/red]"
        )
        console.print(
            "[yellow]02_prepare_data.py를 먼저 실행하여 데이터를 준비해주세요.[/yellow]"
        )
        return {"error": "Validation 데이터 없음"}

    val_dataset = load_from_disk(val_data_path)
    console.print(f"[green]Validation 데이터 로드: {len(val_dataset)}개 샘플[/green]")

    # --- 5-2. 랜덤 샘플 추출 ---
    num_samples = min(config.get("num_samples", 50), len(val_dataset))
    sample_indices = random.sample(range(len(val_dataset)), num_samples)
    console.print(f"[cyan]평가할 샘플 수: {num_samples}개[/cyan]")

    # --- 5-3. 시스템 프롬프트 설정 ---
    system_prompt = (
        "You are a knowledgeable D&D 3.5 Edition rules expert. "
        "Answer questions accurately based on the d20 System Reference Document (SRD). "
        "Provide clear explanations with specific rule references when possible."
    )

    # 설정값 가져오기
    max_new_tokens = config.get("max_new_tokens", 256)
    temperature = config.get("temperature", 0.1)
    top_p = config.get("top_p", 0.9)
    dnd_keywords = config.get("dnd_keywords", [])

    # --- 5-4. 메트릭 수집용 리스트 ---
    # 베이스 모델 메트릭
    base_keyword_rates = []     # 키워드 매칭율 모음
    base_empty_count = 0        # 빈 응답 수
    base_repetitive_count = 0   # 반복 응답 수
    base_dnd_densities = []     # D&D 용어 밀도 모음

    # 파인튜닝 모델 메트릭
    ft_keyword_rates = []
    ft_empty_count = 0
    ft_repetitive_count = 0
    ft_dnd_densities = []

    # 상세 결과 저장용
    detailed_results = []

    # --- 5-5. 각 샘플에 대해 평가 수행 ---
    for idx in tqdm(sample_indices, desc="자동 평가 진행 중"):
        sample = val_dataset[idx]

        # 데이터셋 구조에 따라 질문과 정답 추출
        # 일반적인 instruction 형식: instruction, input, output
        question = sample.get("instruction", sample.get("question", ""))
        # input 필드가 있으면 질문에 추가 (추가 맥락 제공)
        extra_input = sample.get("input", "")
        if extra_input:
            question = f"{question}\n{extra_input}"
        reference = sample.get("output", sample.get("answer", ""))

        # 질문이 비어있으면 건너뛰기
        if not question.strip():
            continue

        # 베이스 모델로 답변 생성
        base_answer = generate_answer(
            base_model, base_tokenizer, question, system_prompt,
            max_new_tokens, temperature, top_p,
        )

        # 파인튜닝 모델로 답변 생성
        ft_answer = generate_answer(
            ft_model, ft_tokenizer, question, system_prompt,
            max_new_tokens, temperature, top_p,
        )

        # --- 메트릭 계산 ---
        # (a) 키워드 매칭율
        base_kw_rate = calc_keyword_match_rate(reference, base_answer, dnd_keywords)
        ft_kw_rate = calc_keyword_match_rate(reference, ft_answer, dnd_keywords)
        base_keyword_rates.append(base_kw_rate)
        ft_keyword_rates.append(ft_kw_rate)

        # (b) 응답 완성도
        base_comp = calc_response_completeness(base_answer)
        ft_comp = calc_response_completeness(ft_answer)
        if base_comp["is_empty"]:
            base_empty_count += 1
        if base_comp["is_repetitive"]:
            base_repetitive_count += 1
        if ft_comp["is_empty"]:
            ft_empty_count += 1
        if ft_comp["is_repetitive"]:
            ft_repetitive_count += 1

        # (c) D&D 용어 밀도
        base_density = calc_dnd_term_density(base_answer)
        ft_density = calc_dnd_term_density(ft_answer)
        base_dnd_densities.append(base_density)
        ft_dnd_densities.append(ft_density)

        # 상세 결과 저장
        detailed_results.append({
            "question": question[:200],  # 너무 긴 질문은 200자로 자르기
            "reference": reference[:200],
            "base_answer": base_answer[:500],
            "ft_answer": ft_answer[:500],
            "base_keyword_rate": round(base_kw_rate, 4),
            "ft_keyword_rate": round(ft_kw_rate, 4),
            "base_dnd_density": round(base_density, 4),
            "ft_dnd_density": round(ft_density, 4),
        })

    # --- 5-6. 전체 메트릭 집계 ---
    # 평균 계산 헬퍼 (빈 리스트 방지)
    def safe_avg(lst):
        return sum(lst) / len(lst) if lst else 0.0

    metrics = {
        "num_samples": num_samples,
        "base_model": {
            "avg_keyword_match_rate": round(safe_avg(base_keyword_rates), 4),
            "empty_response_rate": round(base_empty_count / num_samples, 4),
            "repetitive_response_rate": round(base_repetitive_count / num_samples, 4),
            "avg_dnd_term_density": round(safe_avg(base_dnd_densities), 4),
        },
        "finetuned_model": {
            "avg_keyword_match_rate": round(safe_avg(ft_keyword_rates), 4),
            "empty_response_rate": round(ft_empty_count / num_samples, 4),
            "repetitive_response_rate": round(ft_repetitive_count / num_samples, 4),
            "avg_dnd_term_density": round(safe_avg(ft_dnd_densities), 4),
        },
        "detailed_results": detailed_results,
    }

    return metrics


# ============================================================
# 6. 고정 질문 평가 (Side-by-Side)
# ============================================================
def run_fixed_question_evaluation(
    base_model,
    base_tokenizer,
    ft_model,
    ft_tokenizer,
    config: dict,
) -> list[dict]:
    """
    미리 정의된 D&D 질문들로 두 모델의 답변을 나란히 비교합니다.

    매개변수:
        base_model: 베이스 모델 객체
        base_tokenizer: 베이스 모델 토크나이저
        ft_model: 파인튜닝 모델 객체
        ft_tokenizer: 파인튜닝 모델 토크나이저
        config: 평가 설정 딕셔너리

    반환값:
        list[dict]: 각 질문에 대한 두 모델의 답변 목록
    """
    console.print(
        Panel(
            "[bold cyan]고정 질문 평가 시작 (Side-by-Side)[/bold cyan]",
            title="Phase B",
        )
    )

    # 설정에서 테스트 질문 목록 가져오기
    test_questions = config.get("test_questions", [])
    if not test_questions:
        console.print("[yellow]테스트 질문이 설정에 없습니다.[/yellow]")
        return []

    system_prompt = (
        "You are a knowledgeable D&D 3.5 Edition rules expert. "
        "Answer questions accurately based on the d20 System Reference Document (SRD). "
        "Provide clear explanations with specific rule references when possible."
    )

    max_new_tokens = config.get("max_new_tokens", 256)
    temperature = config.get("temperature", 0.1)
    top_p = config.get("top_p", 0.9)

    results = []

    for i, question in enumerate(
        tqdm(test_questions, desc="고정 질문 평가 진행 중"), start=1
    ):
        console.print(f"\n[dim]질문 {i}/{len(test_questions)}: {question}[/dim]")

        # 두 모델로 각각 답변 생성
        base_answer = generate_answer(
            base_model, base_tokenizer, question, system_prompt,
            max_new_tokens, temperature, top_p,
        )
        ft_answer = generate_answer(
            ft_model, ft_tokenizer, question, system_prompt,
            max_new_tokens, temperature, top_p,
        )

        results.append({
            "question_num": i,
            "question": question,
            "base_answer": base_answer,
            "finetuned_answer": ft_answer,
        })

    return results


# ============================================================
# 7. 결과 출력 함수
# ============================================================
def print_metrics_table(metrics: dict, config: dict):
    """
    자동 평가 메트릭을 Rich 테이블로 예쁘게 출력합니다.

    매개변수:
        metrics: 자동 평가 결과 딕셔너리
        config: 설정 딕셔너리 (모델 이름 표시용)
    """
    if "error" in metrics:
        console.print(f"[red]자동 평가 실패: {metrics['error']}[/red]")
        return

    # 메트릭 비교 테이블 생성
    table = Table(
        title="모델 성능 비교 (자동 평가)",
        show_header=True,
        header_style="bold magenta",
    )

    # 테이블 열(컬럼) 정의
    table.add_column("메트릭", style="cyan", width=30)
    table.add_column("베이스 모델", justify="center", style="yellow", width=20)
    table.add_column("파인튜닝 모델", justify="center", style="green", width=20)
    table.add_column("개선", justify="center", style="bold", width=15)

    base_m = metrics["base_model"]
    ft_m = metrics["finetuned_model"]

    # 각 메트릭에 대해 행 추가
    metric_rows = [
        (
            "키워드 매칭율 (높을수록 좋음)",
            base_m["avg_keyword_match_rate"],
            ft_m["avg_keyword_match_rate"],
            True,   # True = 높을수록 좋음
        ),
        (
            "빈 응답 비율 (낮을수록 좋음)",
            base_m["empty_response_rate"],
            ft_m["empty_response_rate"],
            False,  # False = 낮을수록 좋음
        ),
        (
            "반복 응답 비율 (낮을수록 좋음)",
            base_m["repetitive_response_rate"],
            ft_m["repetitive_response_rate"],
            False,
        ),
        (
            "D&D 용어 밀도 (높을수록 좋음)",
            base_m["avg_dnd_term_density"],
            ft_m["avg_dnd_term_density"],
            True,
        ),
    ]

    for name, base_val, ft_val, higher_is_better in metric_rows:
        # 개선 여부 표시: 화살표와 차이값
        diff = ft_val - base_val
        if higher_is_better:
            # 높을수록 좋은 메트릭: 양수면 개선
            if diff > 0:
                improvement = f"[green]+{diff:.4f} ^[/green]"
            elif diff < 0:
                improvement = f"[red]{diff:.4f} v[/red]"
            else:
                improvement = "[dim]0.0000 =[/dim]"
        else:
            # 낮을수록 좋은 메트릭: 음수면 개선
            if diff < 0:
                improvement = f"[green]{diff:.4f} ^[/green]"
            elif diff > 0:
                improvement = f"[red]+{diff:.4f} v[/red]"
            else:
                improvement = "[dim]0.0000 =[/dim]"

        table.add_row(
            name,
            f"{base_val:.4f}",
            f"{ft_val:.4f}",
            improvement,
        )

    console.print()
    console.print(table)
    console.print(f"\n[dim]평가 샘플 수: {metrics['num_samples']}개[/dim]")


def print_side_by_side(results: list[dict]):
    """
    고정 질문 평가 결과를 side-by-side 형식으로 출력합니다.

    매개변수:
        results: 고정 질문 평가 결과 리스트
    """
    if not results:
        console.print("[yellow]출력할 고정 질문 결과가 없습니다.[/yellow]")
        return

    console.print(
        Panel(
            "[bold cyan]고정 질문 답변 비교 (Side-by-Side)[/bold cyan]",
            title="비교 결과",
        )
    )

    for item in results:
        # 각 질문에 대한 비교 테이블 생성
        table = Table(
            title=f"질문 {item['question_num']}: {item['question']}",
            show_header=True,
            header_style="bold",
            width=120,
        )
        table.add_column("베이스 모델", style="yellow", width=55)
        table.add_column("파인튜닝 모델", style="green", width=55)

        # 긴 답변은 줄바꿈 처리 (한 줄에 55자까지)
        base_wrapped = textwrap.fill(item["base_answer"], width=55)
        ft_wrapped = textwrap.fill(item["finetuned_answer"], width=55)

        table.add_row(base_wrapped, ft_wrapped)
        console.print(table)
        console.print()  # 질문 사이 빈 줄


# ============================================================
# 8. 결과 저장 함수
# ============================================================
def save_results(
    metrics: dict,
    side_by_side_results: list[dict],
    config: dict,
    output_dir: str = "outputs",
):
    """
    평가 결과를 파일로 저장합니다.

    저장 파일:
    - eval_comparison.json: 메트릭 수치 (프로그래밍적 활용 가능)
    - eval_side_by_side.txt: 사람이 읽기 좋은 텍스트 형식

    매개변수:
        metrics: 자동 평가 결과
        side_by_side_results: 고정 질문 평가 결과
        config: 평가 설정
        output_dir: 출력 디렉토리 경로
    """
    # 출력 디렉토리 생성 (이미 있으면 무시)
    os.makedirs(output_dir, exist_ok=True)

    # --- 8-1. JSON 결과 저장 ---
    json_path = os.path.join(output_dir, "eval_comparison.json")
    json_output = {
        "eval_timestamp": datetime.now().isoformat(),
        "config": {
            "base_model": config.get("base_model", ""),
            "finetuned_model": config.get("finetuned_model", ""),
            "num_samples": config.get("num_samples", 0),
            "max_new_tokens": config.get("max_new_tokens", 0),
            "temperature": config.get("temperature", 0),
        },
        "auto_eval_metrics": {
            k: v for k, v in metrics.items() if k != "detailed_results"
        } if "error" not in metrics else {"error": metrics["error"]},
        "fixed_question_results": side_by_side_results,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_output, f, ensure_ascii=False, indent=2)
    console.print(f"\n[green]JSON 결과 저장 완료: {json_path}[/green]")

    # --- 8-2. Side-by-Side 텍스트 저장 ---
    txt_path = os.path.join(output_dir, "eval_side_by_side.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("모델 평가 비교 결과 (Side-by-Side)\n")
        f.write(f"생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"베이스 모델: {config.get('base_model', 'N/A')}\n")
        f.write(f"파인튜닝 모델: {config.get('finetuned_model', 'N/A')}\n")
        f.write("=" * 80 + "\n\n")

        # 자동 평가 메트릭 요약
        if "error" not in metrics:
            f.write("-" * 40 + "\n")
            f.write("자동 평가 메트릭 요약\n")
            f.write("-" * 40 + "\n")
            f.write(f"평가 샘플 수: {metrics['num_samples']}\n\n")

            f.write(f"{'메트릭':<30} {'베이스':>10} {'파인튜닝':>10}\n")
            f.write("-" * 52 + "\n")
            base_m = metrics["base_model"]
            ft_m = metrics["finetuned_model"]
            f.write(
                f"{'키워드 매칭율':<30} "
                f"{base_m['avg_keyword_match_rate']:>10.4f} "
                f"{ft_m['avg_keyword_match_rate']:>10.4f}\n"
            )
            f.write(
                f"{'빈 응답 비율':<30} "
                f"{base_m['empty_response_rate']:>10.4f} "
                f"{ft_m['empty_response_rate']:>10.4f}\n"
            )
            f.write(
                f"{'반복 응답 비율':<30} "
                f"{base_m['repetitive_response_rate']:>10.4f} "
                f"{ft_m['repetitive_response_rate']:>10.4f}\n"
            )
            f.write(
                f"{'D&D 용어 밀도':<30} "
                f"{base_m['avg_dnd_term_density']:>10.4f} "
                f"{ft_m['avg_dnd_term_density']:>10.4f}\n"
            )
            f.write("\n")

        # 고정 질문 답변 비교
        f.write("=" * 80 + "\n")
        f.write("고정 질문 답변 비교\n")
        f.write("=" * 80 + "\n\n")

        for item in side_by_side_results:
            f.write(f"--- 질문 {item['question_num']} ---\n")
            f.write(f"Q: {item['question']}\n\n")
            f.write("[베이스 모델 답변]\n")
            f.write(f"{item['base_answer']}\n\n")
            f.write("[파인튜닝 모델 답변]\n")
            f.write(f"{item['finetuned_answer']}\n\n")
            f.write("-" * 80 + "\n\n")

    console.print(f"[green]텍스트 결과 저장 완료: {txt_path}[/green]")


# ============================================================
# 9. MLflow 로깅
# ============================================================
def log_to_mlflow(metrics: dict, config: dict):
    """
    평가 메트릭을 MLflow에 기록합니다.

    MLflow란?
    - 머신러닝 실험을 추적하는 도구
    - 여러 번 실험의 결과를 비교하기 쉽게 해줌
    - 웹 UI로 그래프, 테이블 형태로 시각화 가능

    매개변수:
        metrics: 자동 평가 결과
        config: 평가 설정
    """
    if "error" in metrics:
        console.print("[yellow]자동 평가 오류로 MLflow 로깅을 건너뜁니다.[/yellow]")
        return

    try:
        # 실험 이름 설정 (같은 이름이면 같은 그룹에 기록됨)
        mlflow.set_experiment("dnd-sft-evaluation")

        with mlflow.start_run(run_name="eval-comparison"):
            # 설정값 기록 (파라미터)
            mlflow.log_param("base_model", config.get("base_model", ""))
            mlflow.log_param("finetuned_model", config.get("finetuned_model", ""))
            mlflow.log_param("num_samples", config.get("num_samples", 0))
            mlflow.log_param("max_new_tokens", config.get("max_new_tokens", 0))
            mlflow.log_param("temperature", config.get("temperature", 0))

            # 베이스 모델 메트릭 기록
            base_m = metrics["base_model"]
            mlflow.log_metric("base_keyword_match_rate", base_m["avg_keyword_match_rate"])
            mlflow.log_metric("base_empty_response_rate", base_m["empty_response_rate"])
            mlflow.log_metric("base_repetitive_response_rate", base_m["repetitive_response_rate"])
            mlflow.log_metric("base_dnd_term_density", base_m["avg_dnd_term_density"])

            # 파인튜닝 모델 메트릭 기록
            ft_m = metrics["finetuned_model"]
            mlflow.log_metric("ft_keyword_match_rate", ft_m["avg_keyword_match_rate"])
            mlflow.log_metric("ft_empty_response_rate", ft_m["empty_response_rate"])
            mlflow.log_metric("ft_repetitive_response_rate", ft_m["repetitive_response_rate"])
            mlflow.log_metric("ft_dnd_term_density", ft_m["avg_dnd_term_density"])

            # 개선율 기록 (파인튜닝 - 베이스)
            mlflow.log_metric(
                "improvement_keyword_match",
                ft_m["avg_keyword_match_rate"] - base_m["avg_keyword_match_rate"],
            )
            mlflow.log_metric(
                "improvement_dnd_density",
                ft_m["avg_dnd_term_density"] - base_m["avg_dnd_term_density"],
            )

            # 결과 파일을 아티팩트로 저장 (나중에 다운로드 가능)
            json_path = "outputs/eval_comparison.json"
            txt_path = "outputs/eval_side_by_side.txt"
            if os.path.exists(json_path):
                mlflow.log_artifact(json_path)
            if os.path.exists(txt_path):
                mlflow.log_artifact(txt_path)

        console.print("[green]MLflow 로깅 완료[/green]")

    except Exception as e:
        console.print(f"[yellow]MLflow 로깅 중 오류 (계속 진행): {e}[/yellow]")


# ============================================================
# 10. 메인 실행 함수
# ============================================================
def main():
    """
    평가 스크립트의 메인 실행 함수입니다.

    실행 순서:
    1. 설정 파일 로드
    2. 베이스 모델 로드
    3. 파인튜닝 모델 로드
    4. 자동 평가 (validation set)
    5. 고정 질문 평가 (test questions)
    6. 결과 출력 및 저장
    7. MLflow 로깅
    """
    console.print(
        Panel(
            "[bold white]D&D 3.5 SRD 파인튜닝 모델 평가[/bold white]\n"
            "[dim]베이스 모델 vs 파인튜닝(LoRA) 모델 성능 비교[/dim]",
            title="04_evaluate.py",
            border_style="blue",
        )
    )

    # --- 10-1. 설정 로드 ---
    config = load_config("configs/eval.yaml")

    # --- 10-2. 모델 로드 ---
    # 베이스 모델 (파인튜닝 전 원본)
    base_model, base_tokenizer = load_base_model(
        config.get("base_model", "unsloth/Llama-3.2-3B-Instruct")
    )

    # 파인튜닝 모델 (LoRA 어댑터 적용)
    ft_model, ft_tokenizer = load_finetuned_model(
        base_model_name=config.get("base_model", "unsloth/Llama-3.2-3B-Instruct"),
        adapter_path=config.get("finetuned_model", "models/sft-dnd-lora"),
    )

    # --- 10-3. 자동 평가 (Phase A) ---
    auto_metrics = run_auto_evaluation(
        base_model, base_tokenizer,
        ft_model, ft_tokenizer,
        config,
    )

    # --- 10-4. 고정 질문 평가 (Phase B) ---
    side_by_side_results = run_fixed_question_evaluation(
        base_model, base_tokenizer,
        ft_model, ft_tokenizer,
        config,
    )

    # --- 10-5. 결과 출력 ---
    print_metrics_table(auto_metrics, config)
    print_side_by_side(side_by_side_results)

    # --- 10-6. 결과 저장 ---
    save_results(auto_metrics, side_by_side_results, config)

    # --- 10-7. MLflow 로깅 ---
    log_to_mlflow(auto_metrics, config)

    # --- 10-8. 완료 메시지 ---
    console.print(
        Panel(
            "[bold green]평가 완료![/bold green]\n\n"
            "결과 파일:\n"
            "  - outputs/eval_comparison.json  (메트릭 수치)\n"
            "  - outputs/eval_side_by_side.txt (답변 비교)",
            title="완료",
            border_style="green",
        )
    )


# ============================================================
# 스크립트 직접 실행 시 main() 호출
# ============================================================
if __name__ == "__main__":
    # 재현성을 위한 랜덤 시드 고정
    # 같은 시드 → 같은 랜덤 샘플 선택 → 결과 재현 가능
    random.seed(42)
    main()
