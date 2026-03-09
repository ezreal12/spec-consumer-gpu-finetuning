#!/usr/bin/env python3
"""04_evaluate.py - 베이스 모델 vs 파인튜닝 모델 비교 평가 스크립트

평가: A. 자동 평가 (validation set) / B. 고정 질문 평가 (side-by-side)
결과: outputs/eval_comparison.json, outputs/eval_side_by_side.txt, MLflow
"""

import json, os, random, sys, textwrap
from datetime import datetime

import yaml, torch, mlflow
from datasets import load_from_disk
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from tqdm import tqdm
from unsloth import FastLanguageModel

from eval_metrics import (
    calc_keyword_match_rate, calc_response_completeness, calc_dnd_term_density,
    calc_token_f1, calc_response_length_ratio, detect_format,
    classify_question_category, calc_category_metrics,
)

console = Console()

_SYSTEM_PROMPT = (
    "You are a knowledgeable D&D 3.5 Edition rules expert. "
    "Answer questions accurately based on the d20 System Reference Document (SRD). "
    "Provide clear explanations with specific rule references when possible."
)


def load_config(config_path: str = "configs/eval.yaml") -> dict:
    """YAML 설정 파일을 읽어서 딕셔너리로 반환."""
    if not os.path.exists(config_path):
        console.print(f"[red]설정 파일을 찾을 수 없습니다: {config_path}[/red]")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    console.print(f"[green]설정 파일 로드 완료: {config_path}[/green]")
    return config


def load_base_model(model_name: str, max_seq_length: int = 2048):
    """베이스 모델(파인튜닝 전 원본)을 로드."""
    console.print(f"\n[cyan]베이스 모델 로드 중: {model_name}[/cyan]")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name, max_seq_length=max_seq_length,
        load_in_4bit=True, dtype=None,
    )
    FastLanguageModel.for_inference(model)
    console.print("[green]베이스 모델 로드 완료[/green]")
    return model, tokenizer


def load_finetuned_model(base_model_name: str, adapter_path: str,
                         max_seq_length: int = 2048):
    """파인튜닝된 모델(베이스 + LoRA 어댑터)을 로드."""
    console.print(f"\n[cyan]파인튜닝 모델 로드 중: {adapter_path}[/cyan]")
    actual_path = adapter_path
    lora_subdir = os.path.join(adapter_path, "lora-adapter")
    if os.path.exists(os.path.join(lora_subdir, "adapter_config.json")):
        actual_path = lora_subdir
    elif not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        console.print(f"[red]어댑터 경로를 찾을 수 없습니다: {adapter_path}[/red]")
        console.print("[yellow]먼저 03_train_sft.py로 파인튜닝을 완료해주세요.[/yellow]")
        sys.exit(1)
    console.print(f"[dim]어댑터 실제 경로: {actual_path}[/dim]")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=actual_path, max_seq_length=max_seq_length,
        load_in_4bit=True, dtype=None,
    )
    FastLanguageModel.for_inference(model)
    console.print("[green]파인튜닝 모델 로드 완료[/green]")
    return model, tokenizer


def generate_answer(model, tokenizer, question: str, system_prompt: str,
                    max_new_tokens: int = 256, temperature: float = 0.1,
                    top_p: float = 0.9) -> str:
    """주어진 질문에 대해 모델의 답변을 생성."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, temperature=temperature,
            top_p=top_p, repetition_penalty=1.1,
            do_sample=True if temperature > 0 else False,
        )
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def run_auto_evaluation(base_model, base_tokenizer, ft_model, ft_tokenizer,
                        config: dict) -> dict:
    """Validation 데이터셋에서 샘플을 뽑아 두 모델을 자동 평가."""
    console.print(Panel("[bold cyan]자동 평가 시작 (Validation Set)[/bold cyan]",
                        title="Phase A"))
    val_data_path = os.path.join(
        config.get("dataset_dir", "data/processed/dnd-mechanics-chat"), "validation")
    if not os.path.exists(val_data_path):
        console.print(f"[red]Validation 데이터를 찾을 수 없습니다: {val_data_path}[/red]")
        return {"error": "Validation 데이터 없음"}

    val_dataset = load_from_disk(val_data_path)
    console.print(f"[green]Validation 데이터 로드: {len(val_dataset)}개 샘플[/green]")
    num_samples = min(config.get("num_samples", 50), len(val_dataset))
    sample_indices = random.sample(range(len(val_dataset)), num_samples)
    console.print(f"[cyan]평가할 샘플 수: {num_samples}개[/cyan]")

    max_new_tokens = config.get("max_new_tokens", 256)
    temperature = config.get("temperature", 0.1)
    top_p = config.get("top_p", 0.9)
    dnd_keywords = config.get("dnd_keywords", [])
    gen_args = (max_new_tokens, temperature, top_p)

    # 메트릭 수집 리스트
    bkr, fkr = [], []  # 키워드 매칭율
    bec, brc, fec, frc = 0, 0, 0, 0  # 빈/반복 응답 카운트
    bdd, fdd = [], []  # D&D 용어 밀도
    bf1, ff1 = [], []  # Token F1
    blr, flr = [], []  # 길이 비율
    detailed, cat_records = [], []

    for idx in tqdm(sample_indices, desc="자동 평가 진행 중"):
        sample = val_dataset[idx]
        question = sample.get("instruction", sample.get("question", ""))
        extra = sample.get("input", "")
        if extra:
            question = f"{question}\n{extra}"
        reference = sample.get("output", sample.get("answer", ""))
        if not question.strip():
            continue

        ba = generate_answer(base_model, base_tokenizer, question,
                             _SYSTEM_PROMPT, *gen_args)
        fa = generate_answer(ft_model, ft_tokenizer, question,
                             _SYSTEM_PROMPT, *gen_args)

        # 키워드 매칭율
        bk = calc_keyword_match_rate(reference, ba, dnd_keywords)
        fk = calc_keyword_match_rate(reference, fa, dnd_keywords)
        bkr.append(bk); fkr.append(fk)

        # 응답 완성도
        bc = calc_response_completeness(ba)
        fc = calc_response_completeness(fa)
        if bc["is_empty"]: bec += 1
        if bc["is_repetitive"]: brc += 1
        if fc["is_empty"]: fec += 1
        if fc["is_repetitive"]: frc += 1

        # D&D 용어 밀도
        bd = calc_dnd_term_density(ba); fd = calc_dnd_term_density(fa)
        bdd.append(bd); fdd.append(fd)

        # Token F1
        b1 = calc_token_f1(reference, ba); f1 = calc_token_f1(reference, fa)
        bf1.append(b1); ff1.append(f1)

        # 길이 비율
        bl = calc_response_length_ratio(reference, ba)
        fl = calc_response_length_ratio(reference, fa)
        blr.append(bl); flr.append(fl)

        ft_fmt = detect_format(fa)
        category = classify_question_category(question)
        cat_records.append({"instruction": question, "reference": reference,
                            "generated": fa})
        detailed.append({
            "question": question[:200], "reference": reference[:200],
            "base_answer": ba[:500], "ft_answer": fa[:500],
            "base_keyword_rate": round(bk, 4), "ft_keyword_rate": round(fk, 4),
            "base_dnd_density": round(bd, 4), "ft_dnd_density": round(fd, 4),
            "base_token_f1": round(b1, 4), "ft_token_f1": round(f1, 4),
            "base_length_ratio": round(bl, 4), "ft_length_ratio": round(fl, 4),
            "ft_format": ft_fmt["format_type"], "category": category,
        })

    sa = lambda lst: sum(lst) / len(lst) if lst else 0.0  # noqa: E731
    metrics = {
        "num_samples": num_samples,
        "base_model": {
            "avg_keyword_match_rate": round(sa(bkr), 4),
            "empty_response_rate": round(bec / num_samples, 4),
            "repetitive_response_rate": round(brc / num_samples, 4),
            "avg_dnd_term_density": round(sa(bdd), 4),
            "avg_token_f1": round(sa(bf1), 4),
            "avg_length_ratio": round(sa(blr), 4),
        },
        "finetuned_model": {
            "avg_keyword_match_rate": round(sa(fkr), 4),
            "empty_response_rate": round(fec / num_samples, 4),
            "repetitive_response_rate": round(frc / num_samples, 4),
            "avg_dnd_term_density": round(sa(fdd), 4),
            "avg_token_f1": round(sa(ff1), 4),
            "avg_length_ratio": round(sa(flr), 4),
        },
        "detailed_results": detailed,
    }
    if cat_records:
        metrics["category_summary"] = calc_category_metrics(cat_records)
    return metrics


def run_fixed_question_evaluation(base_model, base_tokenizer, ft_model,
                                  ft_tokenizer, config: dict) -> list[dict]:
    """미리 정의된 D&D 질문으로 두 모델 답변을 나란히 비교."""
    console.print(Panel("[bold cyan]고정 질문 평가 시작 (Side-by-Side)[/bold cyan]",
                        title="Phase B"))

    # test_questions_v2 (dict) 우선, 없으면 test_questions (str list) 사용
    q_v2 = config.get("test_questions_v2", [])
    q_v1 = config.get("test_questions", [])
    if q_v2:
        test_items = q_v2
        console.print(f"[cyan]test_questions_v2 사용: {len(test_items)}개 질문[/cyan]")
    elif q_v1:
        test_items = [{"question": q} for q in q_v1]
        console.print(f"[cyan]test_questions (v1) 사용: {len(test_items)}개 질문[/cyan]")
    else:
        console.print("[yellow]테스트 질문이 설정에 없습니다.[/yellow]")
        return []

    max_new_tokens = config.get("max_new_tokens", 256)
    temperature = config.get("temperature", 0.1)
    top_p = config.get("top_p", 0.9)
    gen_args = (max_new_tokens, temperature, top_p)

    results = []
    for i, item in enumerate(tqdm(test_items, desc="고정 질문 평가 진행 중"), start=1):
        question = item.get("question", item) if isinstance(item, dict) else str(item)
        exp_cat = item.get("category", "") if isinstance(item, dict) else ""
        exp_fmt = item.get("expected_format", "") if isinstance(item, dict) else ""
        console.print(f"\n[dim]질문 {i}/{len(test_items)}: {question}[/dim]")

        ba = generate_answer(base_model, base_tokenizer, question,
                             _SYSTEM_PROMPT, *gen_args)
        fa = generate_answer(ft_model, ft_tokenizer, question,
                             _SYSTEM_PROMPT, *gen_args)
        ft_fmt = detect_format(fa)

        entry = {
            "question_num": i, "question": question,
            "base_answer": ba, "finetuned_answer": fa,
            "detected_format": ft_fmt["format_type"],
            "auto_category": classify_question_category(question),
        }
        if exp_cat:
            entry["expected_category"] = exp_cat
        if exp_fmt:
            entry["expected_format"] = exp_fmt
            entry["format_match"] = (ft_fmt["format_type"] == exp_fmt)
        results.append(entry)
    return results


# --- 결과 출력 ---

def _improvement_str(base_val: float, ft_val: float, higher_better: bool) -> str:
    """메트릭 개선 여부를 Rich 마크업 문자열로 반환."""
    diff = ft_val - base_val
    if higher_better:
        if diff > 0: return f"[green]+{diff:.4f} ^[/green]"
        if diff < 0: return f"[red]{diff:.4f} v[/red]"
    else:
        if diff < 0: return f"[green]{diff:.4f} ^[/green]"
        if diff > 0: return f"[red]+{diff:.4f} v[/red]"
    return "[dim]0.0000 =[/dim]"


def print_metrics_table(metrics: dict, config: dict):
    """자동 평가 메트릭을 Rich 테이블로 출력."""
    if "error" in metrics:
        console.print(f"[red]자동 평가 실패: {metrics['error']}[/red]")
        return
    table = Table(title="모델 성능 비교 (자동 평가)", show_header=True,
                  header_style="bold magenta")
    table.add_column("메트릭", style="cyan", width=30)
    table.add_column("베이스 모델", justify="center", style="yellow", width=20)
    table.add_column("파인튜닝 모델", justify="center", style="green", width=20)
    table.add_column("개선", justify="center", style="bold", width=15)

    bm, fm = metrics["base_model"], metrics["finetuned_model"]
    rows = [
        ("키워드 매칭율 (↑)", "avg_keyword_match_rate", True),
        ("빈 응답 비율 (↓)", "empty_response_rate", False),
        ("반복 응답 비율 (↓)", "repetitive_response_rate", False),
        ("D&D 용어 밀도 (↑)", "avg_dnd_term_density", True),
        ("Token F1 (↑)", "avg_token_f1", True),
        ("길이 비율 (→1.0)", "avg_length_ratio", True),
    ]
    for name, key, hb in rows:
        table.add_row(name, f"{bm[key]:.4f}", f"{fm[key]:.4f}",
                      _improvement_str(bm[key], fm[key], hb))
    console.print()
    console.print(table)
    console.print(f"\n[dim]평가 샘플 수: {metrics['num_samples']}개[/dim]")


def print_category_summary(category_metrics: dict):
    """카테고리별 메트릭을 Rich 테이블로 출력."""
    if not category_metrics:
        console.print("[yellow]카테고리 요약 데이터가 없습니다.[/yellow]")
        return
    table = Table(title="카테고리별 성능 요약 (파인튜닝 모델)", show_header=True,
                  header_style="bold magenta")
    table.add_column("카테고리", style="cyan", width=20)
    table.add_column("샘플 수", justify="center", width=10)
    table.add_column("평균 Token F1", justify="center", style="green", width=15)
    table.add_column("평균 길이 비율", justify="center", style="yellow", width=15)
    table.add_column("포맷 매치율", justify="center", style="blue", width=15)
    for cat, d in sorted(category_metrics.items()):
        table.add_row(cat, str(d["count"]), f"{d['avg_token_f1']:.4f}",
                      f"{d['avg_length_ratio']:.4f}", f"{d['format_match_rate']:.4f}")
    console.print()
    console.print(table)


def print_side_by_side(results: list[dict]):
    """고정 질문 평가 결과를 side-by-side 형식으로 출력."""
    if not results:
        console.print("[yellow]출력할 고정 질문 결과가 없습니다.[/yellow]")
        return
    console.print(Panel("[bold cyan]고정 질문 답변 비교 (Side-by-Side)[/bold cyan]",
                        title="비교 결과"))
    for item in results:
        table = Table(title=f"질문 {item['question_num']}: {item['question']}",
                      show_header=True, header_style="bold", width=120)
        table.add_column("베이스 모델", style="yellow", width=55)
        table.add_column("파인튜닝 모델", style="green", width=55)
        table.add_row(textwrap.fill(item["base_answer"], width=55),
                      textwrap.fill(item["finetuned_answer"], width=55))
        console.print(table)
        console.print()


# --- 결과 저장 ---

def save_results(metrics: dict, side_by_side_results: list[dict],
                 config: dict, output_dir: str = "outputs"):
    """평가 결과를 JSON 및 텍스트 파일로 저장."""
    os.makedirs(output_dir, exist_ok=True)

    # JSON 저장
    json_path = os.path.join(output_dir, "eval_comparison.json")
    if "error" not in metrics:
        auto_eval = {k: v for k, v in metrics.items()
                     if k not in ("detailed_results", "category_summary")}
        auto_eval["category_summary"] = metrics.get("category_summary", {})
    else:
        auto_eval = {"error": metrics["error"]}

    json_output = {
        "eval_timestamp": datetime.now().isoformat(),
        "config": {k: config.get(k, "") for k in
                   ("base_model", "finetuned_model", "num_samples",
                    "max_new_tokens", "temperature")},
        "auto_eval_metrics": auto_eval,
        "fixed_question_results": side_by_side_results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_output, f, ensure_ascii=False, indent=2)
    console.print(f"\n[green]JSON 결과 저장 완료: {json_path}[/green]")

    # 텍스트 저장
    txt_path = os.path.join(output_dir, "eval_side_by_side.txt")
    _write_text_report(txt_path, metrics, side_by_side_results, config)
    console.print(f"[green]텍스트 결과 저장 완료: {txt_path}[/green]")


def _write_text_report(path: str, metrics: dict, sbs: list[dict], config: dict):
    """Side-by-Side 텍스트 리포트 파일 작성."""
    _METRIC_KEYS = [
        ("키워드 매칭율", "avg_keyword_match_rate"),
        ("빈 응답 비율", "empty_response_rate"),
        ("반복 응답 비율", "repetitive_response_rate"),
        ("D&D 용어 밀도", "avg_dnd_term_density"),
        ("Token F1", "avg_token_f1"),
        ("길이 비율", "avg_length_ratio"),
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n모델 평가 비교 결과 (Side-by-Side)\n")
        f.write(f"생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"베이스 모델: {config.get('base_model', 'N/A')}\n")
        f.write(f"파인튜닝 모델: {config.get('finetuned_model', 'N/A')}\n")
        f.write("=" * 80 + "\n\n")

        if "error" not in metrics:
            bm, fm = metrics["base_model"], metrics["finetuned_model"]
            f.write("-" * 40 + "\n자동 평가 메트릭 요약\n" + "-" * 40 + "\n")
            f.write(f"평가 샘플 수: {metrics['num_samples']}\n\n")
            f.write(f"{'메트릭':<30} {'베이스':>10} {'파인튜닝':>10}\n" + "-" * 52 + "\n")
            for label, key in _METRIC_KEYS:
                f.write(f"{label:<30} {bm[key]:>10.4f} {fm[key]:>10.4f}\n")
            f.write("\n")
            # 카테고리 요약
            cs = metrics.get("category_summary", {})
            if cs:
                f.write("-" * 40 + "\n카테고리별 성능 요약\n" + "-" * 40 + "\n")
                f.write(f"{'카테고리':<20} {'수':>5} {'F1':>8} {'길이비':>8} {'포맷':>8}\n")
                f.write("-" * 52 + "\n")
                for cat, d in sorted(cs.items()):
                    f.write(f"{cat:<20} {d['count']:>5} {d['avg_token_f1']:>8.4f} "
                            f"{d['avg_length_ratio']:>8.4f} {d['format_match_rate']:>8.4f}\n")
                f.write("\n")

        f.write("=" * 80 + "\n고정 질문 답변 비교\n" + "=" * 80 + "\n\n")
        for item in sbs:
            f.write(f"--- 질문 {item['question_num']} ---\nQ: {item['question']}\n\n")
            f.write(f"[베이스 모델 답변]\n{item['base_answer']}\n\n")
            f.write(f"[파인튜닝 모델 답변]\n{item['finetuned_answer']}\n\n")
            if "detected_format" in item:
                f.write(f"[포맷: {item['detected_format']}] "
                        f"[카테고리: {item.get('auto_category', '')}]\n")
            f.write("-" * 80 + "\n\n")


# --- MLflow 로깅 ---

def log_to_mlflow(metrics: dict, config: dict):
    """평가 메트릭을 MLflow에 기록."""
    if "error" in metrics:
        console.print("[yellow]자동 평가 오류로 MLflow 로깅을 건너뜁니다.[/yellow]")
        return
    try:
        mlflow.set_experiment("dnd-sft-evaluation")
        with mlflow.start_run(run_name="eval-comparison"):
            for k in ("base_model", "finetuned_model", "num_samples",
                      "max_new_tokens", "temperature"):
                mlflow.log_param(k, config.get(k, ""))
            bm, fm = metrics["base_model"], metrics["finetuned_model"]
            for key, val in bm.items():
                mlflow.log_metric(f"base_{key}", val)
            for key, val in fm.items():
                mlflow.log_metric(f"ft_{key}", val)
            # 개선율
            for suffix in ("avg_keyword_match_rate", "avg_dnd_term_density", "avg_token_f1"):
                mlflow.log_metric(f"improvement_{suffix}",
                                  fm[suffix] - bm[suffix])
            for p in ("outputs/eval_comparison.json", "outputs/eval_side_by_side.txt"):
                if os.path.exists(p):
                    mlflow.log_artifact(p)
        console.print("[green]MLflow 로깅 완료[/green]")
    except Exception as e:
        console.print(f"[yellow]MLflow 로깅 중 오류 (계속 진행): {e}[/yellow]")


# --- 메인 ---

def main():
    """평가 스크립트의 메인 실행 함수."""
    console.print(Panel(
        "[bold white]D&D 3.5 SRD 파인튜닝 모델 평가[/bold white]\n"
        "[dim]베이스 모델 vs 파인튜닝(LoRA) 모델 성능 비교[/dim]",
        title="04_evaluate.py", border_style="blue",
    ))
    config = load_config("configs/eval.yaml")

    base_model, base_tokenizer = load_base_model(
        config.get("base_model", "unsloth/Llama-3.2-3B-Instruct"))
    ft_model, ft_tokenizer = load_finetuned_model(
        base_model_name=config.get("base_model", "unsloth/Llama-3.2-3B-Instruct"),
        adapter_path=config.get("finetuned_model", "models/sft-dnd-lora"),
    )

    auto_metrics = run_auto_evaluation(
        base_model, base_tokenizer, ft_model, ft_tokenizer, config)
    sbs_results = run_fixed_question_evaluation(
        base_model, base_tokenizer, ft_model, ft_tokenizer, config)

    # 결과 출력
    print_metrics_table(auto_metrics, config)
    if "category_summary" in auto_metrics:
        print_category_summary(auto_metrics["category_summary"])
    print_side_by_side(sbs_results)

    # 저장 및 로깅
    save_results(auto_metrics, sbs_results, config)
    log_to_mlflow(auto_metrics, config)

    console.print(Panel(
        "[bold green]평가 완료![/bold green]\n\n"
        "결과 파일:\n"
        "  - outputs/eval_comparison.json  (메트릭 수치)\n"
        "  - outputs/eval_side_by_side.txt (답변 비교)",
        title="완료", border_style="green",
    ))


if __name__ == "__main__":
    random.seed(42)
    main()
