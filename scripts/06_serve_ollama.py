#!/usr/bin/env python3
"""
Ollama 서빙 및 테스트 스크립트
================================
파인튜닝 후 GGUF로 변환된 모델을 Ollama에 등록하고,
테스트 질문을 자동으로 실행하여 응답 품질과 성능을 측정합니다.

사용법:
    python scripts/06_serve_ollama.py

사전 준비:
    1. Ollama 설치: curl -fsSL https://ollama.com/install.sh | sh
    2. Ollama 서버 실행: ollama serve
    3. GGUF 모델 파일 준비: models/gguf/ 디렉토리
    4. Modelfile 준비: models/gguf/Modelfile-q4_k_m
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# ============================================================
# 프로젝트 루트 경로 설정
# ============================================================
# 이 스크립트는 scripts/ 폴더 안에 있으므로,
# 한 단계 위로 올라가면 프로젝트 루트 디렉토리입니다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Rich 콘솔 객체 (컬러 출력용)
console = Console()


def load_config() -> dict:
    """
    설정 파일(configs/serve.yaml)을 읽어옵니다.

    Returns:
        dict: YAML 설정 내용을 딕셔너리로 반환합니다.

    설정 파일이 없으면 오류 메시지를 출력하고 프로그램을 종료합니다.
    """
    config_path = PROJECT_ROOT / "configs" / "serve.yaml"

    if not config_path.exists():
        console.print(
            f"[bold red]오류:[/] 설정 파일을 찾을 수 없습니다: {config_path}"
        )
        console.print(
            "[yellow]configs/serve.yaml 파일을 먼저 생성해주세요.[/]"
        )
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    console.print(f"[green]설정 파일 로드 완료:[/] {config_path}")
    return config


def check_ollama_installed() -> bool:
    """
    Ollama가 시스템에 설치되어 있는지 확인합니다.

    'ollama --version' 명령어를 실행하여 설치 여부를 판단합니다.

    Returns:
        bool: 설치되어 있으면 True, 아니면 False
    """
    try:
        # subprocess.run()은 외부 명령어를 실행하는 함수입니다.
        # capture_output=True: 명령어의 출력 결과를 캡처합니다.
        # text=True: 결과를 바이트가 아닌 문자열로 받습니다.
        result = subprocess.run(
            ["ollama", "--version"],
            capture_output=True,
            text=True,
            timeout=10,  # 10초 안에 응답이 없으면 타임아웃
        )

        if result.returncode == 0:
            # 버전 정보에서 불필요한 공백 제거 후 출력
            version = result.stdout.strip()
            console.print(f"[green]Ollama 설치 확인:[/] {version}")
            return True
        else:
            return False

    except FileNotFoundError:
        # 'ollama' 명령어 자체를 찾을 수 없는 경우
        return False
    except subprocess.TimeoutExpired:
        # 명령어 실행이 10초 이상 걸리는 경우
        console.print("[yellow]경고: ollama 버전 확인 시 타임아웃 발생[/]")
        return False


def check_ollama_server(ollama_host: str) -> bool:
    """
    Ollama API 서버가 실행 중인지 확인합니다.

    Ollama 서버의 루트 엔드포인트(/)에 GET 요청을 보내
    응답이 오는지 확인합니다.

    Args:
        ollama_host: Ollama API 서버 주소 (예: http://localhost:11434)

    Returns:
        bool: 서버가 실행 중이면 True, 아니면 False
    """
    try:
        # 서버에 간단한 요청을 보내 살아있는지 확인합니다.
        response = requests.get(ollama_host, timeout=5)
        if response.status_code == 200:
            console.print(f"[green]Ollama 서버 실행 중:[/] {ollama_host}")
            return True
        else:
            return False
    except requests.ConnectionError:
        # 서버에 연결할 수 없는 경우
        return False
    except requests.Timeout:
        # 요청이 5초 안에 완료되지 않은 경우
        return False


def check_gguf_model(gguf_path: str) -> bool:
    """
    GGUF 모델 파일이 존재하는지 확인합니다.

    GGUF는 GGML 형식의 모델 파일로, Ollama가 사용하는
    경량 모델 포맷입니다.

    Args:
        gguf_path: GGUF 모델 파일이 있는 디렉토리 경로

    Returns:
        bool: .gguf 파일이 하나 이상 존재하면 True
    """
    model_dir = PROJECT_ROOT / gguf_path

    if not model_dir.exists():
        console.print(
            f"[bold red]오류:[/] GGUF 모델 디렉토리가 없습니다: {model_dir}"
        )
        console.print(
            "[yellow]먼저 모델을 GGUF 형식으로 변환해주세요.[/]"
        )
        return False

    # .gguf 확장자를 가진 파일 목록 가져오기
    gguf_files = list(model_dir.glob("*.gguf"))

    if not gguf_files:
        console.print(
            f"[bold red]오류:[/] {model_dir} 디렉토리에 .gguf 파일이 없습니다."
        )
        console.print(
            "[yellow]GGUF 변환 스크립트를 먼저 실행해주세요.[/]"
        )
        return False

    # 발견된 GGUF 파일 목록 출력
    console.print(f"[green]GGUF 모델 파일 발견:[/] {len(gguf_files)}개")
    for f in gguf_files:
        # 파일 크기를 MB 단위로 변환하여 표시합니다.
        size_mb = f.stat().st_size / (1024 * 1024)
        console.print(f"  - {f.name} ({size_mb:.1f} MB)")

    return True


def check_modelfile(modelfile_path: str) -> bool:
    """
    Ollama Modelfile이 존재하는지 확인합니다.

    Modelfile은 Ollama에 커스텀 모델을 등록할 때 사용하는
    설정 파일입니다. Docker의 Dockerfile과 비슷한 역할을 합니다.

    Args:
        modelfile_path: Modelfile 경로

    Returns:
        bool: Modelfile이 존재하면 True
    """
    full_path = PROJECT_ROOT / modelfile_path

    if not full_path.exists():
        console.print(
            f"[bold red]오류:[/] Modelfile을 찾을 수 없습니다: {full_path}"
        )
        console.print(
            "[yellow]models/gguf/Modelfile-q4_k_m 파일을 먼저 생성해주세요.[/]"
        )
        return False

    console.print(f"[green]Modelfile 확인:[/] {full_path}")
    return True


def create_ollama_model(model_name: str, modelfile_path: str) -> bool:
    """
    Ollama에 커스텀 모델을 등록합니다.

    'ollama create' 명령어로 Modelfile을 기반으로
    커스텀 모델을 생성합니다.

    Args:
        model_name: 등록할 모델 이름 (예: dnd-expert)
        modelfile_path: Modelfile 경로

    Returns:
        bool: 모델 등록 성공 시 True
    """
    full_modelfile_path = PROJECT_ROOT / modelfile_path

    console.print(
        f"\n[bold cyan]모델 등록 중:[/] {model_name} "
        f"(Modelfile: {full_modelfile_path})"
    )

    try:
        # 'ollama create 모델명 -f Modelfile경로' 명령어를 실행합니다.
        # 이 명령어는 Modelfile의 지시에 따라 GGUF 파일을 Ollama에 등록합니다.
        result = subprocess.run(
            [
                "ollama", "create",
                model_name,
                "-f", str(full_modelfile_path),
            ],
            capture_output=True,
            text=True,
            timeout=300,  # 모델 등록은 시간이 걸릴 수 있으므로 5분 타임아웃
            cwd=str(PROJECT_ROOT),  # 프로젝트 루트에서 실행 (상대 경로 해결)
        )

        if result.returncode == 0:
            console.print(
                f"[bold green]모델 등록 성공:[/] {model_name}"
            )
            # 등록 과정의 출력 내용 표시
            if result.stdout.strip():
                console.print(f"  {result.stdout.strip()}")
            return True
        else:
            console.print(
                f"[bold red]모델 등록 실패:[/]\n{result.stderr}"
            )
            return False

    except subprocess.TimeoutExpired:
        console.print(
            "[bold red]오류:[/] 모델 등록 시간 초과 (5분)"
        )
        return False
    except Exception as e:
        console.print(f"[bold red]오류:[/] {e}")
        return False


def list_ollama_models() -> bool:
    """
    Ollama에 등록된 모델 목록을 확인합니다.

    'ollama list' 명령어를 실행하여 현재 등록된 모든 모델을 표시합니다.

    Returns:
        bool: 명령어 실행 성공 시 True
    """
    console.print("\n[bold cyan]등록된 모델 목록:[/]")

    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=10,
        )

        if result.returncode == 0:
            # 'ollama list' 결과를 그대로 출력합니다.
            output = result.stdout.strip()
            if output:
                console.print(output)
            else:
                console.print("[yellow]등록된 모델이 없습니다.[/]")
            return True
        else:
            console.print(f"[red]오류:[/] {result.stderr}")
            return False

    except Exception as e:
        console.print(f"[red]오류:[/] {e}")
        return False


def chat_with_ollama(
    ollama_host: str, model_name: str, prompt: str
) -> dict:
    """
    Ollama API로 채팅 요청을 보내고 응답을 받습니다.

    Ollama의 /api/generate 엔드포인트를 사용하여
    모델에 질문을 보내고 응답을 받습니다.

    Args:
        ollama_host: Ollama API 서버 주소
        model_name: 사용할 모델 이름
        prompt: 모델에 보낼 질문 텍스트

    Returns:
        dict: 응답 내용, 소요 시간, 토큰 수, 초당 토큰 수를 포함한 딕셔너리
    """
    # 요청 시작 시간 기록 (성능 측정용)
    start = time.time()

    try:
        # Ollama API에 POST 요청을 보냅니다.
        # stream=False로 설정하면 전체 응답을 한 번에 받습니다.
        response = requests.post(
            f"{ollama_host}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,  # 스트리밍 비활성화 (전체 응답 한번에 수신)
            },
            timeout=120,  # 응답 생성에 최대 2분까지 대기
        )
        response.raise_for_status()  # HTTP 에러 발생 시 예외 처리

    except requests.ConnectionError:
        return {
            "response": "[오류] Ollama 서버에 연결할 수 없습니다.",
            "elapsed_sec": 0,
            "eval_count": 0,
            "tokens_per_sec": 0,
            "error": True,
        }
    except requests.Timeout:
        return {
            "response": "[오류] 응답 시간 초과 (120초)",
            "elapsed_sec": 120,
            "eval_count": 0,
            "tokens_per_sec": 0,
            "error": True,
        }
    except requests.HTTPError as e:
        return {
            "response": f"[오류] HTTP 에러: {e}",
            "elapsed_sec": 0,
            "eval_count": 0,
            "tokens_per_sec": 0,
            "error": True,
        }

    # 소요 시간 계산
    elapsed = time.time() - start

    # API 응답을 JSON으로 파싱합니다.
    data = response.json()

    # eval_count: 모델이 생성한 토큰 수 (Ollama가 자동으로 제공)
    eval_count = data.get("eval_count", 0)

    # tokens/sec 계산: 생성된 토큰 수 / 소요 시간
    # Ollama API가 eval_duration(나노초 단위)을 제공하면 더 정확한 값 사용
    eval_duration_ns = data.get("eval_duration", 0)
    if eval_duration_ns > 0 and eval_count > 0:
        # Ollama가 제공하는 정확한 평가 시간 사용 (나노초 → 초 변환)
        tokens_per_sec = eval_count / (eval_duration_ns / 1e9)
    elif elapsed > 0 and eval_count > 0:
        # 폴백: 전체 경과 시간 기준으로 계산
        tokens_per_sec = eval_count / elapsed
    else:
        tokens_per_sec = 0

    return {
        "response": data.get("response", ""),
        "elapsed_sec": round(elapsed, 2),
        "eval_count": eval_count,
        "tokens_per_sec": round(tokens_per_sec, 2),
        "error": False,
    }


def run_test_questions(
    ollama_host: str, model_name: str, questions: list[str]
) -> list[dict]:
    """
    테스트 질문 목록을 순차적으로 실행하고 결과를 수집합니다.

    각 질문에 대해 모델의 응답, 소요 시간, 토큰 처리 속도를
    측정하여 리스트로 반환합니다.

    Args:
        ollama_host: Ollama API 서버 주소
        model_name: 사용할 모델 이름
        questions: 테스트 질문 리스트

    Returns:
        list[dict]: 각 질문의 결과를 담은 딕셔너리 리스트
    """
    results = []

    console.print(
        f"\n[bold cyan]테스트 질문 실행 중[/] "
        f"(모델: {model_name}, 질문 수: {len(questions)}개)\n"
    )

    for i, question in enumerate(questions, 1):
        console.print(
            f"[bold]질문 {i}/{len(questions)}:[/] {question}"
        )

        # Ollama API로 질문 전송 및 응답 수신
        result = chat_with_ollama(ollama_host, model_name, question)

        # 결과에 질문 텍스트와 번호 추가
        result["question"] = question
        result["question_number"] = i

        # 응답 미리보기 출력 (처음 100자만 표시)
        preview = result["response"][:100].replace("\n", " ")
        if len(result["response"]) > 100:
            preview += "..."

        if result.get("error"):
            console.print(f"  [red]{preview}[/]\n")
        else:
            console.print(f"  [dim]{preview}[/]")
            console.print(
                f"  [green]응답 시간: {result['elapsed_sec']}초 | "
                f"토큰: {result['eval_count']} | "
                f"속도: {result['tokens_per_sec']} tokens/sec[/]\n"
            )

        results.append(result)

    return results


def display_results_table(results: list[dict]) -> None:
    """
    테스트 결과를 Rich Table로 깔끔하게 출력합니다.

    Rich 라이브러리의 Table을 사용하여 터미널에서
    보기 좋은 표 형태로 결과를 표시합니다.

    Args:
        results: 테스트 결과 딕셔너리 리스트
    """
    # 테이블 생성 (제목과 테두리 스타일 지정)
    table = Table(
        title="Ollama 서빙 테스트 결과",
        title_style="bold cyan",
        show_lines=True,  # 행 사이에 구분선 표시
    )

    # 테이블 열(컬럼) 정의
    table.add_column("#", style="bold", width=3, justify="center")
    table.add_column("질문", style="white", max_width=40)
    table.add_column("응답 (미리보기)", style="dim", max_width=50)
    table.add_column("응답 시간", style="cyan", justify="right")
    table.add_column("토큰 수", style="green", justify="right")
    table.add_column("tokens/sec", style="yellow", justify="right")

    for r in results:
        # 응답 미리보기: 처음 80자만 표시하고 줄바꿈은 공백으로 치환
        preview = r["response"][:80].replace("\n", " ")
        if len(r["response"]) > 80:
            preview += "..."

        # 에러가 발생한 경우 빨간색으로 표시
        style = "red" if r.get("error") else None

        table.add_row(
            str(r["question_number"]),
            r["question"],
            preview,
            f"{r['elapsed_sec']}s",
            str(r["eval_count"]),
            f"{r['tokens_per_sec']}",
            style=style,
        )

    console.print()
    console.print(table)

    # 요약 통계 출력
    # 에러가 아닌 결과만 필터링하여 통계를 계산합니다.
    valid = [r for r in results if not r.get("error")]
    if valid:
        avg_time = sum(r["elapsed_sec"] for r in valid) / len(valid)
        avg_tps = sum(r["tokens_per_sec"] for r in valid) / len(valid)
        total_tokens = sum(r["eval_count"] for r in valid)

        console.print(
            Panel(
                f"성공: {len(valid)}/{len(results)}개 | "
                f"평균 응답 시간: {avg_time:.2f}초 | "
                f"평균 속도: {avg_tps:.2f} tokens/sec | "
                f"총 토큰: {total_tokens}",
                title="요약",
                border_style="green",
            )
        )


def save_results(results: list[dict], output_path: str) -> None:
    """
    테스트 결과를 JSON 파일로 저장합니다.

    결과를 파일로 저장해두면 나중에 다른 모델과
    성능을 비교할 때 활용할 수 있습니다.

    Args:
        results: 테스트 결과 딕셔너리 리스트
        output_path: 저장할 JSON 파일 경로
    """
    full_path = PROJECT_ROOT / output_path

    # 출력 디렉토리가 없으면 자동 생성합니다.
    # parents=True: 중간 디렉토리도 함께 생성
    # exist_ok=True: 이미 존재해도 에러 없이 진행
    full_path.parent.mkdir(parents=True, exist_ok=True)

    # 저장할 데이터 구성
    output_data = {
        "test_date": datetime.now().isoformat(),
        "total_questions": len(results),
        "successful": len([r for r in results if not r.get("error")]),
        "results": results,
    }

    # JSON 파일로 저장
    # ensure_ascii=False: 한국어 등 유니코드 문자를 그대로 저장
    # indent=2: 보기 좋게 들여쓰기
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    console.print(
        f"\n[green]결과 저장 완료:[/] {full_path}"
    )


def main():
    """
    메인 실행 함수

    전체 워크플로우를 순서대로 실행합니다:
    1. 설정 파일 로드
    2. Ollama 설치 확인
    3. Ollama 서버 상태 확인
    4. GGUF 모델 파일 확인
    5. Modelfile 확인
    6. 커스텀 모델 등록
    7. 등록된 모델 목록 확인
    8. 테스트 질문 실행
    9. 결과 출력 및 저장
    """
    console.print(
        Panel(
            "[bold]Ollama 서빙 및 테스트 스크립트[/]\n"
            "파인튜닝된 GGUF 모델을 Ollama에 등록하고 테스트합니다.",
            border_style="cyan",
        )
    )

    # --------------------------------------------------------
    # Step 1: 설정 파일 로드
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 1: 설정 파일 로드 ===[/]")
    config = load_config()

    # 설정값 추출 (기본값 설정 포함)
    model_name = config.get("model_name", "dnd-expert")
    gguf_path = config.get("gguf_path", "models/gguf")
    modelfile_path = config.get("modelfile_path", "models/gguf/Modelfile-q4_k_m")
    ollama_host = config.get("ollama_host", "http://localhost:11434")
    test_questions = config.get("test_questions", [])
    output_path = config.get("output_path", "outputs/serve_test_results.json")

    # --------------------------------------------------------
    # Step 2: Ollama 설치 확인
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 2: Ollama 설치 확인 ===[/]")
    if not check_ollama_installed():
        console.print(
            Panel(
                "[bold red]Ollama가 설치되어 있지 않습니다.[/]\n\n"
                "아래 명령어로 설치할 수 있습니다:\n"
                "[cyan]curl -fsSL https://ollama.com/install.sh | sh[/]\n\n"
                "또는 공식 사이트에서 다운로드:\n"
                "[cyan]https://ollama.com/download[/]",
                title="설치 안내",
                border_style="red",
            )
        )
        sys.exit(1)

    # --------------------------------------------------------
    # Step 3: Ollama 서버 상태 확인
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 3: Ollama 서버 상태 확인 ===[/]")
    if not check_ollama_server(ollama_host):
        console.print(
            Panel(
                "[bold red]Ollama 서버가 실행 중이 아닙니다.[/]\n\n"
                "다른 터미널에서 아래 명령어로 서버를 시작해주세요:\n"
                "[cyan]ollama serve[/]\n\n"
                "또는 백그라운드로 실행:\n"
                "[cyan]nohup ollama serve &[/]\n\n"
                f"현재 설정된 서버 주소: {ollama_host}",
                title="서버 시작 안내",
                border_style="red",
            )
        )
        sys.exit(1)

    # --------------------------------------------------------
    # Step 4: GGUF 모델 파일 확인
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 4: GGUF 모델 파일 확인 ===[/]")
    if not check_gguf_model(gguf_path):
        sys.exit(1)

    # --------------------------------------------------------
    # Step 5: Modelfile 확인
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 5: Modelfile 확인 ===[/]")
    if not check_modelfile(modelfile_path):
        sys.exit(1)

    # --------------------------------------------------------
    # Step 6: 커스텀 모델 등록
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 6: 커스텀 모델 등록 ===[/]")
    if not create_ollama_model(model_name, modelfile_path):
        console.print(
            "[yellow]모델 등록에 실패했습니다. "
            "이미 등록된 모델로 테스트를 시도합니다.[/]"
        )

    # --------------------------------------------------------
    # Step 7: 등록된 모델 목록 확인
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 7: 등록된 모델 목록 ===[/]")
    list_ollama_models()

    # --------------------------------------------------------
    # Step 8: 테스트 질문 실행
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 8: 테스트 질문 실행 ===[/]")
    if not test_questions:
        console.print(
            "[yellow]설정 파일에 테스트 질문이 없습니다. "
            "test_questions 항목을 추가해주세요.[/]"
        )
        sys.exit(1)

    results = run_test_questions(ollama_host, model_name, test_questions)

    # --------------------------------------------------------
    # Step 9: 결과 출력 및 저장
    # --------------------------------------------------------
    console.print("\n[bold]=== Step 9: 결과 출력 및 저장 ===[/]")
    display_results_table(results)
    save_results(results, output_path)

    console.print(
        "\n[bold green]모든 작업이 완료되었습니다![/]"
    )


if __name__ == "__main__":
    main()
