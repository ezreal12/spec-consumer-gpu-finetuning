# Evaluation Enhancement Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 기존 평가 코드의 6가지 부족한 부분을 보충하여 데이터셋 특성에 맞는 종합적인 모델 검증 로직을 완성한다.

**Architecture:** 평가 메트릭 함수를 `scripts/eval_metrics.py`로 분리하고, `configs/eval.yaml`에 카테고리 균형 잡힌 테스트 질문을 추가한 뒤, `04_evaluate.py`에서 새로운 평가 시나리오를 통합한다. 기존 코드의 하위 호환성을 유지한다.

**Tech Stack:** Python 3.11, scikit-learn (F1 score), PyYAML, datasets (HuggingFace)

**보충 대상 (6가지 gap):**
1. 행동 해결형(action resolution) 평가 누락 — 데이터의 50%+ 차지
2. 고정 질문 카테고리 불균형 — 10개 질문이 한쪽에 치우침
3. 정확도(accuracy) 미측정 — 키워드 매칭만 존재
4. 응답 길이 적정성 미평가 — 데이터셋 중간값 47자 vs 모델 답변 길이
5. 텍스트 유사도 메트릭 없음 — Token F1 등
6. 08_benchmark.py LoRA 어댑터 경로 버그

---

### Task 1: configs/eval.yaml — 카테고리 균형 테스트 질문 추가

**Files:**
- Modify: `configs/eval.yaml`

**목표:** 현재 10개의 고정 질문(모두 규칙 설명형)을 25개로 확장하고, 데이터셋 카테고리 분포에 맞게 균형을 맞춘다.

**카테고리 배분 (데이터셋 비율 기반):**
- 행동 해결형 (Action Resolution): 7개 — "I attack X", "I cast X", "I check X"
- 주문/마법 (Spell/Magic): 5개 — 주문 규칙, 시전 조건
- 전투 규칙 (Combat Rules): 4개 — 전투 메카닉스 설명
- 캐릭터/클래스 (Character): 3개 — 클래스 능력, 레벨업
- 장비 (Equipment): 2개 — 무기, 방어구 규칙
- 몬스터 (Monster/Creature): 2개 — 몬스터 특성
- 일반 규칙 (General Rules): 2개 — 기존 질문 유지

**Step 1: eval.yaml에 카테고리 라벨과 새 질문 추가**

기존 `test_questions` 리스트를 카테고리별로 구조화하고, 각 질문에 `category`와 `expected_format` 힌트를 추가한다.

```yaml
# 카테고리별 테스트 질문 (25개)
test_questions_v2:
  # --- 행동 해결형 (Action Resolution) - 7개 ---
  - question: "I attack the orc with my longsword"
    category: "action_resolution"
    expected_format: "dice_roll"

  - question: "I cast Magic Missile at the goblin"
    category: "action_resolution"
    expected_format: "dice_roll"

  - question: "I try to pick the lock on the chest"
    category: "action_resolution"
    expected_format: "dice_roll"

  - question: "I attempt to intimidate the guard"
    category: "action_resolution"
    expected_format: "dice_roll"

  - question: "I use my breath weapon on the group of enemies"
    category: "action_resolution"
    expected_format: "dice_roll"

  - question: "I charge the enemy with my lance while mounted"
    category: "action_resolution"
    expected_format: "dice_roll"

  - question: "I try to disarm the opponent"
    category: "action_resolution"
    expected_format: "dice_roll"

  # --- 주문/마법 (Spell/Magic) - 5개 ---
  - question: "How does the Fireball spell work?"
    category: "spell_magic"
    expected_format: "rule_citation"

  - question: "Can I cast Reverse Gravity at wizard level 12?"
    category: "spell_magic"
    expected_format: "rule_citation"

  - question: "What is the range and duration of Haste?"
    category: "spell_magic"
    expected_format: "rule_citation"

  - question: "Can a Cleric spontaneously cast healing spells?"
    category: "spell_magic"
    expected_format: "rule_citation"

  - question: "How does counterspelling work?"
    category: "spell_magic"
    expected_format: "rule_citation"

  # --- 전투 규칙 (Combat Rules) - 4개 ---
  - question: "How does flanking work in combat?"
    category: "combat_rules"
    expected_format: "rule_citation"

  - question: "Explain the grapple rules step by step."
    category: "combat_rules"
    expected_format: "rule_citation"

  - question: "What happens when I roll a natural 1 on an attack?"
    category: "combat_rules"
    expected_format: "rule_citation"

  - question: "How does Power Attack work with a two-handed weapon?"
    category: "combat_rules"
    expected_format: "rule_citation"

  # --- 캐릭터/클래스 (Character) - 3개 ---
  - question: "How many hit points does a level 5 Fighter have on average?"
    category: "character"
    expected_format: "rule_citation"

  - question: "What are the saving throw DCs for a level 7 Wizard's spells?"
    category: "character"
    expected_format: "rule_citation"

  - question: "What feats can a Fighter take at level 6?"
    category: "character"
    expected_format: "rule_citation"

  # --- 장비 (Equipment) - 2개 ---
  - question: "What is the AC bonus from a Tower Shield?"
    category: "equipment"
    expected_format: "rule_citation"

  - question: "What is the damage and critical range of a greatsword?"
    category: "equipment"
    expected_format: "rule_citation"

  # --- 몬스터 (Monster) - 2개 ---
  - question: "What are the special abilities of a Beholder?"
    category: "monster"
    expected_format: "rule_citation"

  - question: "How does a dragon's frightful presence work?"
    category: "monster"
    expected_format: "rule_citation"

# 응답 형식 감지 패턴
format_patterns:
  dice_roll:
    - "\\[?\\d*d\\d+[+\\-]?\\d*\\]?"
    - "\\d+d\\d+"
    - "vs\\s+(AC|DC)"
  rule_citation:
    - "\\b(level|spell|feat|class|DC|AC)\\b"
    - "SRD|PHB|DMG"
```

**Step 2: 기존 test_questions는 하위 호환성을 위해 유지**

기존 `test_questions` 리스트는 그대로 두고, 새로운 `test_questions_v2` 리스트를 추가한다. 04_evaluate.py에서 v2가 있으면 v2를 사용하고, 없으면 기존 리스트를 폴백으로 사용한다.

**Step 3: 커밋**

```bash
git add configs/eval.yaml
git commit -m "feat(eval): 카테고리 균형 테스트 질문 25개 추가 (eval.yaml)"
```

---

### Task 2: scripts/eval_metrics.py — 평가 메트릭 모듈 생성

**Files:**
- Create: `scripts/eval_metrics.py`

**목표:** 재사용 가능한 평가 메트릭 함수를 독립 모듈로 생성한다. 04_evaluate.py와 08_benchmark.py 모두에서 사용할 수 있도록 한다.

**포함할 메트릭 (5가지):**

1. **Token F1 Score** — 참조 답변과 생성 답변의 토큰 수준 F1 점수
2. **Response Length Ratio** — 생성 답변 길이 / 참조 답변 길이 (1.0에 가까울수록 좋음)
3. **Format Detection** — 주사위 표기법(1d20+4), 규칙 인용 형식 감지
4. **Exact Match Rate** — 짧은 답변의 정확 일치율
5. **Category Classifier** — instruction 텍스트로 카테고리 자동 분류

**Step 1: scripts/eval_metrics.py 생성**

```python
"""
eval_metrics.py - 모델 평가 메트릭 유틸리티

04_evaluate.py와 08_benchmark.py에서 공통으로 사용하는
평가 메트릭 함수를 모듈화합니다.
"""
import re
from collections import Counter


def calc_token_f1(reference: str, generated: str) -> float:
    """토큰 수준 F1 점수를 계산합니다."""
    ref_tokens = reference.lower().split()
    gen_tokens = generated.lower().split()
    if not ref_tokens or not gen_tokens:
        return 0.0
    common = Counter(ref_tokens) & Counter(gen_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(gen_tokens)
    recall = num_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def calc_response_length_ratio(reference: str, generated: str) -> float:
    """응답 길이 비율을 계산합니다 (1.0에 가까울수록 좋음)."""
    ref_len = max(len(reference.split()), 1)
    gen_len = len(generated.split())
    return gen_len / ref_len


def detect_format(text: str) -> dict:
    """답변의 형식을 감지합니다."""
    patterns = {
        "has_dice_notation": bool(re.search(r'\d*d\d+', text)),
        "has_roll_result": bool(re.search(r'\[?\d*d\d+[+\-]?\d*\]?\s*=\s*\d+', text)),
        "has_dc_ac_ref": bool(re.search(r'\b(vs\s+)?(AC|DC)\s*\d*', text, re.I)),
        "has_rule_terms": bool(re.search(
            r'\b(level|spell|feat|class|bonus|modifier|save|check)\b', text, re.I
        )),
        "has_stat_block": bool(re.search(r'\b(Str|Dex|Con|Int|Wis|Cha)\b', text)),
    }
    # 형식 유형 결정
    if patterns["has_roll_result"] or patterns["has_dice_notation"]:
        patterns["format_type"] = "dice_roll"
    elif patterns["has_rule_terms"]:
        patterns["format_type"] = "rule_citation"
    else:
        patterns["format_type"] = "general"
    return patterns


def calc_exact_match(reference: str, generated: str) -> bool:
    """정규화된 정확 일치를 확인합니다."""
    def normalize(text):
        text = text.lower().strip()
        text = re.sub(r'[^\w\s\d+\-]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text
    return normalize(reference) == normalize(generated)


def classify_question_category(instruction: str) -> str:
    """질문 텍스트로 카테고리를 자동 분류합니다."""
    inst_lower = instruction.lower()
    # 행동 해결형 패턴
    action_patterns = [
        r'^i (attack|cast|try|attempt|use|charge|shoot|throw|grapple|disarm)',
        r'^i .*(with my|at the|on the|the lock|the door)',
    ]
    for p in action_patterns:
        if re.search(p, inst_lower):
            return "action_resolution"
    # 주문/마법
    if any(kw in inst_lower for kw in ['spell', 'cast', 'magic', 'wizard', 'sorcerer',
                                        'divine', 'arcane', 'counterspell']):
        return "spell_magic"
    # 전투
    if any(kw in inst_lower for kw in ['attack', 'damage', 'combat', 'grapple',
                                        'flanking', 'critical', 'initiative']):
        return "combat_rules"
    # 캐릭터
    if any(kw in inst_lower for kw in ['class', 'level', 'feat', 'skill', 'hit points',
                                        'ability', 'race', 'alignment']):
        return "character"
    # 장비
    if any(kw in inst_lower for kw in ['armor', 'shield', 'weapon', 'sword',
                                        'equipment', 'item']):
        return "equipment"
    # 몬스터
    if any(kw in inst_lower for kw in ['monster', 'creature', 'dragon', 'undead',
                                        'beast', 'beholder']):
        return "monster"
    return "general_rules"


def calc_category_metrics(results: list[dict]) -> dict:
    """카테고리별 메트릭을 집계합니다."""
    from collections import defaultdict
    category_data = defaultdict(lambda: {"f1_scores": [], "length_ratios": [],
                                          "format_matches": 0, "total": 0})
    for r in results:
        cat = r.get("category", "unknown")
        cd = category_data[cat]
        cd["total"] += 1
        if "token_f1" in r:
            cd["f1_scores"].append(r["token_f1"])
        if "length_ratio" in r:
            cd["length_ratios"].append(r["length_ratio"])
        if r.get("format_match"):
            cd["format_matches"] += 1

    summary = {}
    for cat, cd in category_data.items():
        summary[cat] = {
            "count": cd["total"],
            "avg_token_f1": (sum(cd["f1_scores"]) / len(cd["f1_scores"])
                            if cd["f1_scores"] else 0.0),
            "avg_length_ratio": (sum(cd["length_ratios"]) / len(cd["length_ratios"])
                                 if cd["length_ratios"] else 0.0),
            "format_match_rate": (cd["format_matches"] / cd["total"]
                                  if cd["total"] else 0.0),
        }
    return summary
```

**Step 2: 커밋**

```bash
git add scripts/eval_metrics.py
git commit -m "feat(eval): 평가 메트릭 유틸리티 모듈 생성 (eval_metrics.py)"
```

---

### Task 3: scripts/04_evaluate.py — 기존 메트릭 분리 + 새 평가 시나리오 통합

**Files:**
- Modify: `scripts/04_evaluate.py`

**목표:**
1. 기존 메트릭 함수(calc_keyword_match_rate, calc_response_completeness, calc_dnd_term_density)를 eval_metrics.py로 이동
2. eval_metrics.py의 새 메트릭 통합 (Token F1, 길이 비율, 형식 감지)
3. 카테고리별 평가 결과 출력 추가
4. test_questions_v2 지원
5. 파일 600줄 제한 준수

**Step 1: 기존 메트릭 함수를 eval_metrics.py로 이동**

`scripts/04_evaluate.py`에서 다음 3개 함수를 삭제하고 `scripts/eval_metrics.py`에 추가:
- `calc_keyword_match_rate()` (235~273행)
- `calc_response_completeness()` (276~328행)
- `calc_dnd_term_density()` (331~392행)

대신 import문 추가:
```python
from eval_metrics import (
    calc_keyword_match_rate,
    calc_response_completeness,
    calc_dnd_term_density,
    calc_token_f1,
    calc_response_length_ratio,
    detect_format,
    classify_question_category,
    calc_category_metrics,
)
```

**Step 2: run_auto_evaluation() 함수에 새 메트릭 추가**

기존 자동 평가 루프에 Token F1, 길이 비율, 형식 감지를 추가한다:

```python
# 기존 메트릭에 추가
ft_f1 = calc_token_f1(reference, ft_answer)
ft_length_ratio = calc_response_length_ratio(reference, ft_answer)
ft_format = detect_format(ft_answer)
ref_format = detect_format(reference)
format_match = ft_format["format_type"] == ref_format["format_type"]
category = classify_question_category(question)
```

**Step 3: run_fixed_question_evaluation()에서 test_questions_v2 지원**

```python
# v2가 있으면 v2 사용, 없으면 기존 리스트 폴백
test_questions_raw = config.get("test_questions_v2", config.get("test_questions", []))
# v2는 딕셔너리 리스트, 기존은 문자열 리스트
if test_questions_raw and isinstance(test_questions_raw[0], dict):
    test_questions = [q["question"] for q in test_questions_raw]
    categories = [q.get("category", "unknown") for q in test_questions_raw]
    expected_formats = [q.get("expected_format", "unknown") for q in test_questions_raw]
else:
    test_questions = test_questions_raw
    categories = [classify_question_category(q) for q in test_questions]
    expected_formats = ["unknown"] * len(test_questions)
```

**Step 4: 카테고리별 결과 출력 함수 추가**

```python
def print_category_summary(category_metrics: dict):
    """카테고리별 평가 결과를 테이블로 출력합니다."""
    table = Table(title="카테고리별 성능 분석", show_header=True)
    table.add_column("카테고리", style="cyan")
    table.add_column("샘플 수", justify="center")
    table.add_column("평균 Token F1", justify="center")
    table.add_column("평균 길이 비율", justify="center")
    table.add_column("형식 일치율", justify="center")
    for cat, m in sorted(category_metrics.items()):
        table.add_row(
            cat, str(m["count"]),
            f"{m['avg_token_f1']:.4f}",
            f"{m['avg_length_ratio']:.2f}",
            f"{m['format_match_rate']:.2%}",
        )
    console.print(table)
```

**Step 5: save_results()에 새 메트릭 포함**

JSON 출력에 `enhanced_metrics`, `category_summary` 필드를 추가한다.

**Step 6: 커밋**

```bash
git add scripts/04_evaluate.py scripts/eval_metrics.py
git commit -m "feat(eval): 04_evaluate.py에 Token F1, 길이 비율, 형식 감지, 카테고리별 분석 추가"
```

---

### Task 4: scripts/08_benchmark.py — LoRA 어댑터 경로 수정

**Files:**
- Modify: `scripts/08_benchmark.py`

**목표:** 04, 05 스크립트에 적용된 것과 동일한 `lora-adapter/` 하위 디렉토리 자동 탐색 로직을 추가한다.

**Step 1: main() 함수의 LoRA 경로 처리 수정**

```python
# 기존 (1162~1164행)
lora_abs_path = Path(lora_path)
if not lora_abs_path.is_absolute():
    lora_abs_path = PROJECT_ROOT / lora_path

# 변경 후
lora_abs_path = Path(lora_path)
if not lora_abs_path.is_absolute():
    lora_abs_path = PROJECT_ROOT / lora_path
# lora-adapter/ 하위 디렉토리 자동 탐색
lora_subdir = lora_abs_path / "lora-adapter"
if (lora_subdir / "adapter_config.json").exists():
    lora_abs_path = lora_subdir
```

**Step 2: 커밋**

```bash
git add scripts/08_benchmark.py
git commit -m "fix(benchmark): 08_benchmark.py LoRA 어댑터 경로 자동 탐색 추가"
```

---

### Task 5: 검증 및 최종 확인

**Files:**
- Read: `scripts/eval_metrics.py`, `scripts/04_evaluate.py`, `configs/eval.yaml`, `scripts/08_benchmark.py`

**목표:** 모든 변경사항이 올바르게 작동하는지 검증한다.

**Step 1: eval_metrics.py 단독 실행 검증**

```bash
python3 -c "
from scripts.eval_metrics import (
    calc_token_f1, calc_response_length_ratio, detect_format,
    calc_exact_match, classify_question_category, calc_category_metrics
)
# Token F1 테스트
assert calc_token_f1('attack roll d20 damage', 'attack d20 damage bonus') > 0.5
# 길이 비율 테스트
assert 0.5 < calc_response_length_ratio('short answer here', 'another short one') < 2.0
# 형식 감지 테스트
fmt = detect_format('Attack: [1d20+4] = 17 vs AC 15')
assert fmt['has_dice_notation'] == True
assert fmt['format_type'] == 'dice_roll'
# 카테고리 분류 테스트
assert classify_question_category('I attack the orc') == 'action_resolution'
assert classify_question_category('How does Fireball work?') == 'spell_magic'
print('All eval_metrics tests passed!')
"
```

**Step 2: eval.yaml 구문 검증**

```bash
python3 -c "
import yaml
with open('configs/eval.yaml') as f:
    config = yaml.safe_load(f)
v2 = config.get('test_questions_v2', [])
print(f'test_questions_v2: {len(v2)}개 질문')
assert len(v2) >= 20, f'최소 20개 질문 필요, 현재 {len(v2)}개'
cats = set(q['category'] for q in v2)
print(f'카테고리: {cats}')
assert 'action_resolution' in cats, '행동 해결형 카테고리 필수'
print('eval.yaml validation passed!')
"
```

**Step 3: 04_evaluate.py 구문 검증**

```bash
python3 -c "
import ast
with open('scripts/04_evaluate.py') as f:
    code = f.read()
ast.parse(code)
lines = len(code.splitlines())
print(f'04_evaluate.py: {lines}줄 (600줄 제한)')
assert lines <= 600, f'파일이 너무 깁니다: {lines}줄'
print('04_evaluate.py syntax check passed!')
"
```

**Step 4: 08_benchmark.py 구문 검증**

```bash
python3 -c "
import ast
with open('scripts/08_benchmark.py') as f:
    code = f.read()
ast.parse(code)
print('08_benchmark.py syntax check passed!')
"
```

**Step 5: 최종 커밋 (검증 통과 후)**

```bash
git status
# 모든 변경사항이 커밋되었는지 확인
```
