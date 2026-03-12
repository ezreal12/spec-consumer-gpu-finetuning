#!/usr/bin/env python3
"""04_evaluate.py - 베이스 모델 vs 파인튜닝 모델 비교 평가 스크립트

평가: A. 자동 평가 (validation set) / B. 고정 질문 평가 (side-by-side)
결과: outputs/eval_comparison.json, outputs/eval_side_by_side.txt, MLflow
"""

import json, math, os, random, re, sys, textwrap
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
                 config: dict, output_dir: str = "outputs",
                 overfitting_result: dict | None = None,
                 diversity_result: dict | None = None):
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
        "overfitting_analysis": overfitting_result or {},
        "diversity_analysis": diversity_result or {},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_output, f, ensure_ascii=False, indent=2)
    console.print(f"\n[green]JSON 결과 저장 완료: {json_path}[/green]")

    # 텍스트 저장
    txt_path = os.path.join(output_dir, "eval_side_by_side.txt")
    _write_text_report(txt_path, metrics, side_by_side_results, config,
                       overfitting_result=overfitting_result,
                       diversity_result=diversity_result)
    console.print(f"[green]텍스트 결과 저장 완료: {txt_path}[/green]")


def _write_text_report(path: str, metrics: dict, sbs: list[dict], config: dict,
                       overfitting_result: dict | None = None,
                       diversity_result: dict | None = None):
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

        # 과적합 분석 섹션
        if overfitting_result and "error" not in overfitting_result:
            f.write("=" * 80 + "\n과적합 분석 (Phase C)\n" + "=" * 80 + "\n\n")
            le = overfitting_result.get("last_eval", {})
            fe = overfitting_result.get("first_eval", {})
            gap = overfitting_result.get("loss_gap_eval_minus_train")
            f.write(f"데이터 소스: {overfitting_result.get('source', 'N/A')}\n")
            f.write(f"Eval 체크포인트: {overfitting_result.get('data_points', 0)}개\n\n")
            f.write(f"{'항목':<30} {'값':>15}\n" + "-" * 47 + "\n")
            f.write(f"{'초기 Eval Loss':<30} {fe.get('eval_loss', 'N/A'):>15} (epoch {fe.get('epoch', '?')})\n")
            f.write(f"{'최종 Eval Loss':<30} {le.get('eval_loss', 'N/A'):>15} (epoch {le.get('epoch', '?')})\n")
            f.write(f"{'최종 Perplexity':<30} {le.get('perplexity', 'N/A'):>15}\n")
            f.write(f"{'최종 Train Loss':<30} {str(overfitting_result.get('final_train_loss', 'N/A')):>15}\n")
            f.write(f"{'Loss Gap (Eval-Train)':<30} {str(gap) if gap is not None else 'N/A':>15}\n")
            f.write(f"{'단조 감소 여부':<30} {str(overfitting_result.get('monotonic_decrease', '?')):>15}\n")
            f.write(f"\n과적합 판정: {overfitting_result.get('overfitting_verdict', 'N/A')}\n")
            for reason in overfitting_result.get("verdict_reasons", []):
                f.write(f"  • {reason}\n")
            f.write("\nEval Loss 이력:\n")
            f.write(f"{'Epoch':>8} {'Step':>8} {'EvalLoss':>12} {'Perplexity':>12}\n")
            f.write("-" * 44 + "\n")
            for entry in overfitting_result.get("eval_loss_history", []):
                f.write(f"{entry['epoch']:>8.4f} {entry['step']:>8} "
                        f"{entry['eval_loss']:>12.6f} {entry['perplexity']:>12.4f}\n")
            f.write("\n")

        # 다양성 분석 섹션
        if diversity_result and "error" not in diversity_result:
            f.write("=" * 80 + "\n응답 다양성 분석 (Phase D)\n" + "=" * 80 + "\n\n")
            f.write(f"테스트 질문 수: {diversity_result.get('questions_tested', 0)}\n")
            f.write(f"테스트 Temperature: {diversity_result.get('temperatures_used', [])}\n")
            f.write(f"평균 고유 토큰 비율: {diversity_result.get('avg_unique_token_ratio', 'N/A'):.4f}\n")
            f.write(f"다양성 판정: {diversity_result.get('diversity_verdict', 'N/A')}\n")
            f.write(f"  • {diversity_result.get('verdict_reason', '')}\n\n")
            for item in diversity_result.get("per_question_results", []):
                f.write(f"질문: {item['question']}\n")
                f.write(f"  고유 토큰 비율: {item.get('unique_token_ratio', 0):.4f}\n")
                for i, (temp, ans) in enumerate(
                        zip(diversity_result.get("temperatures_used", []), item.get("answers", []))):
                    f.write(f"  [temp={temp}] {ans[:150]}...\n")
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

def log_to_mlflow(metrics: dict, config: dict,
                  overfitting_result: dict | None = None):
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
            # 과적합 지표
            if overfitting_result and "error" not in overfitting_result:
                le = overfitting_result.get("last_eval", {})
                if le.get("eval_loss") is not None:
                    mlflow.log_metric("final_eval_loss", le["eval_loss"])
                    mlflow.log_metric("final_perplexity", le["perplexity"])
                gap = overfitting_result.get("loss_gap_eval_minus_train")
                if gap is not None:
                    mlflow.log_metric("loss_gap_eval_minus_train", gap)
                mlflow.log_param("overfitting_verdict",
                                 overfitting_result.get("overfitting_verdict", "N/A"))
            for p in ("outputs/eval_comparison.json", "outputs/eval_side_by_side.txt"):
                if os.path.exists(p):
                    mlflow.log_artifact(p)
        console.print("[green]MLflow 로깅 완료[/green]")
    except Exception as e:
        console.print(f"[yellow]MLflow 로깅 중 오류 (계속 진행): {e}[/yellow]")


# --- 과적합 평가 ---

def analyze_overfitting_from_logs(config: dict) -> dict:
    """학습 로그에서 Train/Eval Loss Gap, Perplexity 등 과적합 지표를 분석.

    데이터 소스 우선순위:
      1. logs/training_3epoch.log (3에폭 JSON 항목 파싱)
      2. logs/trainer_state.json (1에폭 공식 상태 파일)
    """
    console.print(Panel("[bold cyan]과적합 평가 시작 (Training Log 분석)[/bold cyan]",
                        title="Phase C"))

    eval_history: list[dict] = []
    final_train_loss: float | None = None
    source = "없음"

    # --- 소스 1: training_3epoch.log ---
    log_path = "logs/training_3epoch.log"
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                content = f.read()
            entries = re.findall(r"\{[^{}]+\}", content)
            for entry in entries:
                try:
                    d = eval(entry.replace("true", "True").replace("false", "False"))
                    if isinstance(d, dict) and "eval_loss" in d and isinstance(d["eval_loss"], float):
                        eval_history.append({
                            "epoch": round(float(d.get("epoch", 0)), 4),
                            "step": int(d.get("step", 0)),
                            "eval_loss": round(d["eval_loss"], 6),
                            "perplexity": round(math.exp(d["eval_loss"]), 4),
                        })
                except Exception:
                    pass
            # 마지막 train loss 추출
            train_match = re.findall(r"최종 학습 손실 \(Loss\).*?([0-9.]+)", content)
            if train_match:
                final_train_loss = float(train_match[-1])
            source = "logs/training_3epoch.log"
            console.print(f"[green]3에폭 로그에서 {len(eval_history)}개 eval 항목 파싱 완료[/green]")
        except Exception as e:
            console.print(f"[yellow]3에폭 로그 파싱 오류: {e}[/yellow]")

    # --- 소스 2: trainer_state.json (fallback) ---
    if not eval_history:
        state_path = "logs/trainer_state.json"
        if os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)
                for entry in state.get("log_history", []):
                    if "eval_loss" in entry:
                        eval_history.append({
                            "epoch": round(float(entry.get("epoch", 0)), 4),
                            "step": int(entry.get("step", 0)),
                            "eval_loss": round(entry["eval_loss"], 6),
                            "perplexity": round(math.exp(entry["eval_loss"]), 4),
                        })
                # 마지막 train loss
                for entry in reversed(state.get("log_history", [])):
                    if "loss" in entry and "eval_loss" not in entry:
                        final_train_loss = round(entry["loss"], 6)
                        break
                source = "logs/trainer_state.json"
                console.print(f"[green]trainer_state.json에서 {len(eval_history)}개 eval 항목 로드[/green]")
            except Exception as e:
                console.print(f"[yellow]trainer_state.json 파싱 오류: {e}[/yellow]")

    if not eval_history:
        console.print("[red]과적합 분석 데이터를 찾을 수 없습니다.[/red]")
        return {"error": "학습 로그 없음", "source": source}

    first_eval = eval_history[0]
    last_eval = eval_history[-1]

    # Loss gap: eval_loss - train_loss (양수 = eval이 더 높음)
    loss_gap = None
    if final_train_loss is not None:
        loss_gap = round(last_eval["eval_loss"] - final_train_loss, 6)

    # Eval loss 단조 감소 여부 (과적합 = 어딘가에서 eval_loss 상승)
    eval_losses = [e["eval_loss"] for e in eval_history]
    monotonic_decrease = all(eval_losses[i] >= eval_losses[i + 1]
                             for i in range(len(eval_losses) - 1))
    max_increase = 0.0
    for i in range(len(eval_losses) - 1):
        increase = eval_losses[i + 1] - eval_losses[i]
        if increase > max_increase:
            max_increase = increase

    # 판정 로직
    verdict = "GOOD"
    reasons = []
    if loss_gap is not None:
        if loss_gap > 0.10:
            verdict = "CRITICAL"
            reasons.append(f"Loss Gap {loss_gap:.4f} > 0.10 (심각한 과적합)")
        elif loss_gap > 0.05:
            verdict = "WARNING"
            reasons.append(f"Loss Gap {loss_gap:.4f} > 0.05 (과적합 주의)")
        else:
            reasons.append(f"Loss Gap {loss_gap:.4f} ≤ 0.05 (정상)")
    if not monotonic_decrease:
        if verdict == "GOOD":
            verdict = "WARNING"
        reasons.append(f"Eval Loss 단조 감소 아님 (최대 증가폭: {max_increase:.6f})")
    else:
        reasons.append("Eval Loss 단조 감소 (과적합 없음)")

    result = {
        "source": source,
        "data_points": len(eval_history),
        "eval_loss_history": eval_history,
        "first_eval": {"epoch": first_eval["epoch"], "eval_loss": first_eval["eval_loss"],
                       "perplexity": first_eval["perplexity"]},
        "last_eval": {"epoch": last_eval["epoch"], "eval_loss": last_eval["eval_loss"],
                      "perplexity": last_eval["perplexity"]},
        "eval_loss_reduction": round(first_eval["eval_loss"] - last_eval["eval_loss"], 6),
        "final_train_loss": final_train_loss,
        "loss_gap_eval_minus_train": loss_gap,
        "monotonic_decrease": monotonic_decrease,
        "max_eval_increase": round(max_increase, 6),
        "overfitting_verdict": verdict,
        "verdict_reasons": reasons,
    }

    # 콘솔 출력
    _print_overfitting_report(result)
    return result


def _print_overfitting_report(result: dict):
    """과적합 분석 결과를 Rich 테이블로 출력."""
    color = {"GOOD": "green", "WARNING": "yellow", "CRITICAL": "red"}.get(
        result["overfitting_verdict"], "white")

    table = Table(title="과적합 분석 결과", show_header=True, header_style="bold magenta")
    table.add_column("항목", style="cyan", width=30)
    table.add_column("값", style="white", width=30)
    table.add_column("해석", style="dim", width=30)

    fe = result.get("first_eval", {})
    le = result.get("last_eval", {})
    gap = result.get("loss_gap_eval_minus_train")
    gap_str = f"{gap:.6f}" if gap is not None else "N/A"
    gap_interpret = ("정상 (eval ≤ train)" if gap is not None and gap <= 0.05
                     else ("주의 필요" if gap is not None and gap <= 0.10 else "과적합 위험"))

    rows = [
        ("데이터 소스", result.get("source", "N/A"), ""),
        ("Eval 체크포인트 수", str(result.get("data_points", 0)), ""),
        ("초기 Eval Loss", f"{fe.get('eval_loss', 'N/A')} (epoch {fe.get('epoch', '?')})",
         f"Perplexity: {fe.get('perplexity', 'N/A')}"),
        ("최종 Eval Loss", f"{le.get('eval_loss', 'N/A')} (epoch {le.get('epoch', '?')})",
         f"Perplexity: {le.get('perplexity', 'N/A')}"),
        ("Eval Loss 감소량", f"{result.get('eval_loss_reduction', 'N/A'):.6f}", "클수록 학습 효과 좋음"),
        ("최종 Train Loss", str(result.get("final_train_loss", "N/A")), ""),
        ("Loss Gap (Eval-Train)", gap_str, gap_interpret),
        ("단조 감소 여부", str(result.get("monotonic_decrease", "?")), "True = 과적합 없음"),
        ("최대 Eval 증가폭", f"{result.get('max_eval_increase', 0):.6f}", "0이면 완벽한 단조 감소"),
    ]
    for row in rows:
        table.add_row(*row)
    console.print(table)

    verdict = result.get("overfitting_verdict", "?")
    console.print(f"\n[bold {color}]과적합 판정: {verdict}[/bold {color}]")
    for reason in result.get("verdict_reasons", []):
        console.print(f"  [dim]• {reason}[/dim]")


def run_diversity_test(ft_model, ft_tokenizer, config: dict) -> dict:
    """응답 다양성 테스트: 동일 질문에 다른 temperature로 3회 생성하여 다양성 측정.

    다양성 지표: 고유 unigram 비율 (높을수록 다양한 답변 생성 가능)
    과적합된 모델은 temperature 변화에도 동일한 답변을 반복함.
    """
    console.print(Panel("[bold cyan]응답 다양성 테스트 시작[/bold cyan]", title="Phase D"))

    diversity_questions = [
        "What is a Fireball spell and what damage does it deal?",
        "How does the attack of opportunity work in D&D 3.5?",
        "What is the difference between a Fighter and a Paladin?",
    ]
    temperatures = [0.3, 0.7, 1.0]
    results = []
    total_diversity = []

    for q in diversity_questions:
        console.print(f"\n[dim]질문: {q[:80]}[/dim]")
        answers = []
        for temp in temperatures:
            ans = generate_answer(ft_model, ft_tokenizer, q, _SYSTEM_PROMPT,
                                  max_new_tokens=128, temperature=temp, top_p=0.9)
            answers.append(ans)
            console.print(f"  [dim]temp={temp}: {ans[:60]}...[/dim]")

        # 고유 unigram 비율 계산
        all_tokens = []
        for ans in answers:
            all_tokens.extend(ans.lower().split())
        unique_ratio = len(set(all_tokens)) / len(all_tokens) if all_tokens else 0

        # 답변 간 유사도 (간단: 가장 짧은 공통 부분 비율)
        identical_count = sum(
            1 for i in range(len(answers) - 1)
            if answers[i].strip() == answers[i + 1].strip()
        )

        results.append({
            "question": q,
            "answers": answers,
            "unique_token_ratio": round(unique_ratio, 4),
            "identical_consecutive_pairs": identical_count,
        })
        total_diversity.append(unique_ratio)
        console.print(f"  [green]고유 토큰 비율: {unique_ratio:.4f}[/green]")

    avg_diversity = round(sum(total_diversity) / len(total_diversity), 4) if total_diversity else 0

    # 판정
    if avg_diversity >= 0.60:
        diversity_verdict = "GOOD"
        verdict_reason = f"평균 고유 토큰 비율 {avg_diversity:.4f} ≥ 0.60 (다양한 답변 생성)"
    elif avg_diversity >= 0.45:
        diversity_verdict = "WARNING"
        verdict_reason = f"평균 고유 토큰 비율 {avg_diversity:.4f} (중간 수준)"
    else:
        diversity_verdict = "CRITICAL"
        verdict_reason = f"평균 고유 토큰 비율 {avg_diversity:.4f} < 0.45 (응답 고정화 — 과적합 의심)"

    summary = {
        "questions_tested": len(diversity_questions),
        "temperatures_used": temperatures,
        "avg_unique_token_ratio": avg_diversity,
        "diversity_verdict": diversity_verdict,
        "verdict_reason": verdict_reason,
        "per_question_results": results,
    }
    color = {"GOOD": "green", "WARNING": "yellow", "CRITICAL": "red"}.get(
        diversity_verdict, "white")
    console.print(f"\n[bold {color}]다양성 판정: {diversity_verdict}[/bold {color}]")
    console.print(f"  [dim]{verdict_reason}[/dim]")
    return summary


def print_overfitting_summary(overfitting: dict, diversity: dict):
    """과적합 분석 + 다양성 종합 요약을 출력."""
    console.print(Panel("[bold white]과적합 종합 판정[/bold white]", title="Phase C+D 결과"))

    ov = overfitting.get("overfitting_verdict", "N/A")
    dv = diversity.get("diversity_verdict", "N/A")

    verdicts = [ov, dv]
    if "CRITICAL" in verdicts:
        final = "CRITICAL"
    elif "WARNING" in verdicts:
        final = "WARNING"
    elif all(v == "GOOD" for v in verdicts if v != "N/A"):
        final = "GOOD"
    else:
        final = "N/A"

    color = {"GOOD": "green", "WARNING": "yellow", "CRITICAL": "red"}.get(final, "white")
    console.print(f"  Loss Gap 분석:     [{color}]{ov}[/{color}]")
    console.print(f"  응답 다양성:       [{color}]{dv}[/{color}]")
    console.print(f"\n[bold {color}]  최종 종합 판정:  {final}[/bold {color}]")

    guidance = {
        "GOOD": "과적합 징후 없음. 현재 모델을 프로덕션에 사용할 수 있습니다.",
        "WARNING": "경미한 과적합 징후. 추가 에폭 학습 시 주의 필요.",
        "CRITICAL": "심각한 과적합. 학습률 감소, 드롭아웃 증가, 또는 데이터 보강을 권장합니다.",
    }
    console.print(f"\n  [italic]{guidance.get(final, '')}[/italic]")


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

    # Phase C: 과적합 분석 (학습 로그 기반, GPU 불필요)
    overfitting_result = analyze_overfitting_from_logs(config)

    # Phase D: 응답 다양성 테스트 (GPU 사용, 가벼운 샘플)
    diversity_result = run_diversity_test(ft_model, ft_tokenizer, config)

    # 결과 출력
    print_metrics_table(auto_metrics, config)
    if "category_summary" in auto_metrics:
        print_category_summary(auto_metrics["category_summary"])
    print_side_by_side(sbs_results)
    print_overfitting_summary(overfitting_result, diversity_result)

    # 저장 및 로깅
    save_results(auto_metrics, sbs_results, config,
                 overfitting_result=overfitting_result,
                 diversity_result=diversity_result)
    log_to_mlflow(auto_metrics, config, overfitting_result=overfitting_result)

    console.print(Panel(
        "[bold green]평가 완료![/bold green]\n\n"
        "결과 파일:\n"
        "  - outputs/eval_comparison.json  (메트릭 수치 + 과적합 분석)\n"
        "  - outputs/eval_side_by_side.txt (답변 비교 + 과적합 보고서)\n\n"
        "신규 평가 항목:\n"
        "  - Phase C: Train/Eval Loss Gap, Perplexity, 단조 감소 여부\n"
        "  - Phase D: 응답 다양성 (temperature 변화 실험)",
        title="완료", border_style="green",
    ))


if __name__ == "__main__":
    random.seed(42)
    main()
