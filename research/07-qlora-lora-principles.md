# QLoRA/LoRA 원리 - 초급 개발자용 상세 설명

> 조사일: 2026-03-05
> 목표: "왜 7B 모델을 8GB GPU에서 파인튜닝할 수 있는지" 완전히 이해하기

---

## 1. 풀 파인튜닝 vs LoRA vs QLoRA 원리 비교

### 1.1 풀 파인튜닝 (Full Fine-Tuning)

풀 파인튜닝은 모델의 **모든 파라미터를 업데이트**하는 전통적인 방식이다.

#### VRAM에 저장되어야 하는 것들

학습(Training) 시 GPU 메모리에는 다음 4가지가 동시에 올라가야 한다:

| 구성 요소 | 바이트/파라미터 | 7B 모델 기준 | 설명 |
|-----------|---------------|-------------|------|
| **모델 가중치 (Weights)** | 2 bytes (FP16) | ~14 GB | 모델 파라미터 자체 |
| **그래디언트 (Gradients)** | 2 bytes (FP16) | ~14 GB | 역전파 시 계산되는 기울기 |
| **옵티마이저 상태 (Optimizer States)** | 8 bytes (FP32) | ~56 GB | AdamW: momentum(4B) + variance(4B) |
| **활성화 (Activations)** | 가변 | ~8-16 GB | 순전파 중 저장, 배치 크기에 비례 |

**총합: 파라미터당 약 16 bytes**

```
7B 모델 풀 파인튜닝 VRAM 추정:
= 7B x 16 bytes/param
= 112 GB (활성화 제외)
= 약 120-160 GB (활성화 포함)
```

> 비유: 책 전체를 복사하면서(가중치), 모든 페이지에 빨간펜 수정(그래디언트)을 달고,
> 수정 이력과 통계(옵티마이저)까지 전부 기록하는 것과 같다.
> 원본 책 + 수정 메모 + 통계 노트 = 엄청난 공간이 필요하다.

#### 왜 이렇게 VRAM이 많이 필요한가?

1. **AdamW 옵티마이저**: 각 파라미터마다 1차 모멘텀(평균 그래디언트)과 2차 모멘텀(그래디언트 분산)을 FP32로 저장. 파라미터당 8바이트 추가.
2. **Mixed Precision Training**: 가중치를 FP16으로 저장하더라도, 옵티마이저 상태는 수치 안정성을 위해 FP32로 유지해야 함.
3. **활성화 메모리**: 역전파를 위해 각 레이어의 중간 결과를 저장. 배치 크기와 시퀀스 길이에 비례하여 증가.

---

### 1.2 LoRA (Low-Rank Adaptation) 원리

#### 핵심 아이디어

2021년 Microsoft 연구진(Hu et al.)이 발표한 LoRA의 핵심 가설:

> "파인튜닝 시 가중치의 변화량(DeltaW)은 **낮은 고유 차원(low intrinsic rank)**을 가진다."
> "사전학습된 과매개변수화(over-parametrized) 모델은 실제로 낮은 고유 차원(low intrinsic dimension)에 존재한다."

즉, 수십억 개의 파라미터가 변하지만, 실제로 의미 있는 변화의 방향은 훨씬 적다는 것이다.

#### 행렬 분해 (Matrix Decomposition)

원래 가중치 행렬 W0(d x k 크기)의 업데이트를 두 개의 작은 행렬로 분해한다:

```
W = W0 + DeltaW = W0 + B x A

여기서:
- W0: 원래 가중치 (d x k), 동결(frozen) - 학습하지 않음
- DeltaW: 가중치 변화량 (d x k)
- B: (d x r) 행렬 - 학습 가능
- A: (r x k) 행렬 - 학습 가능
- r: rank (랭크) - 보통 8, 16, 64 등 작은 값
```

#### 행렬 랭크(Rank)의 직관적 이해

랭크는 행렬이 표현할 수 있는 **독립적인 정보의 차원 수**이다.

```
1000x1000 크기의 행렬이 있다고 하자.
겉보기에는 1,000,000개의 숫자를 담고 있지만,
실제로 많은 행이 다른 행의 선형 조합이라면,
이 행렬의 실제 정보량은 크기보다 훨씬 적다.

예를 들어 랭크가 8이라면,
1,000,000개의 숫자 대부분이 단 8개의 독립적인 패턴으로 설명된다.
```

**3D 변환 예시로 이해하기** (Nebius 블로그 설명):
- 3D 공간에서 2D 평면으로의 변환(rank-2 행렬)은 두 단계로 분해 가능:
  1. 먼저 2D 평면을 1D 선에 매핑 (행렬 A: 1x2)
  2. 그 선을 3D 공간에 임베딩 (행렬 B: 3x1)
- 결과: W(3x2) = B(3x1) * A(1x2) → 원래 6개 파라미터가 5개로 줄어듦
- 이 원리가 수천 차원에서 적용되면 압축 효과가 극대화됨

#### 파라미터 수 비교 (구체적 계산)

```
예시: 4096 x 4096 크기의 가중치 행렬 (Mistral-7B의 q_proj 레이어)

원래 파라미터 수: 4096 x 4096 = 16,777,216개 (약 1677만 개)

LoRA (r=8) 파라미터 수:
- A 행렬: 8 x 4096 = 32,768개
- B 행렬: 4096 x 8 = 32,768개
- 합계: 65,536개 (약 6.5만 개)

압축률: 16,777,216 / 65,536 = 256배 압축!
원래의 0.39%만 학습하면 됨
```

> 비유: 원본 레시피(W0)는 그대로 두고, "양념 추가 메모"(B x A)만 작성하는 것.
> 레시피 전체를 새로 쓰는 대신, "소금 조금 더, 후추 약간 줄여" 같은 메모만 붙이면 된다.
> 이 메모지가 매우 작기 때문에 공간(VRAM)이 훨씬 적게 든다.

#### 순전파(Forward Pass) 계산

```
출력 = 입력 x (W0 + B x A)
     = 입력 x W0 + 입력 x B x A
     = (원래 출력) + (LoRA 보정값)
```

원래 가중치를 통한 계산과 LoRA 행렬을 통한 계산이 **독립적으로** 이루어지므로, LoRA 어댑터를 분리하거나 교체하기 쉽다.

#### LoRA의 VRAM 절감 원리

| 구성 요소 | 풀 파인튜닝 | LoRA |
|-----------|-----------|------|
| 모델 가중치 | 14 GB (FP16) | 14 GB (FP16, 동결) |
| 학습 가능 파라미터 | 7B (100%) | ~35M (0.5%) |
| 그래디언트 | ~14 GB | ~70 MB |
| 옵티마이저 상태 | ~56 GB | ~280 MB |
| **합계** | **~120+ GB** | **~16 GB** |

LoRA는 기본 모델 가중치(14GB)는 여전히 올려야 하지만, 그래디언트와 옵티마이저 상태가 극적으로 줄어든다.

---

### 1.3 QLoRA (Quantized LoRA) 원리

#### QLoRA의 3대 혁신

QLoRA(Dettmers et al., 2023)는 LoRA에 3가지 기술을 추가하여 VRAM을 더욱 절감한다:

**1) 4-bit NormalFloat (NF4) 양자화**
- 동결된 기본 모델을 4비트로 양자화하여 저장
- 14GB(FP16) -> 약 3.5GB(4bit)로 압축
- 계산 시에만 BF16으로 역양자화(dequantize)하여 사용
- 실제 학습되는 LoRA 어댑터는 전체 정밀도(16-bit) 유지

**2) Double Quantization (이중 양자화)**
- 양자화에 사용되는 상수(스케일링 팩터) 자체를 한 번 더 양자화
- 32비트 양자화 상수를 8비트로 압축 (블록 크기 256)
- 파라미터당 평균 0.37비트 추가 절감
- 70B 모델에서는 수백 MB 절약

**3) Paged Optimizers (페이지드 옵티마이저)**
- NVIDIA Unified Memory를 활용
- GPU 메모리가 부족하면 옵티마이저 상태를 자동으로 CPU RAM으로 오프로드
- 필요할 때 다시 GPU로 가져옴
- 그래디언트 체크포인팅 중 메모리 스파이크로 인한 OOM 방지
- QLoRA 논문: 24GB GPU에서 33B 모델을 학습하는 데 **필수적**이라고 명시

#### QLoRA의 VRAM 사용량 (7B 모델 기준)

| 구성 요소 | LoRA (FP16) | QLoRA (4-bit) |
|-----------|-------------|---------------|
| 기본 모델 가중치 | 14 GB (FP16) | ~3.5 GB (NF4) |
| LoRA 어댑터 | ~70 MB | ~70 MB |
| 그래디언트 | ~70 MB | ~70 MB |
| 옵티마이저 상태 | ~280 MB | ~280 MB (일부 CPU 오프로드 가능) |
| 활성화/버퍼 | ~2-4 GB | ~2-4 GB |
| **합계** | **~16 GB** | **~6 GB** |

#### 전체 비교 테이블

다양한 모델 크기별 VRAM 요구량 (Modal 블로그 기준):

| 기법 | 정밀도 | 7B | 13B | 30B | 70B |
|------|--------|-----|------|------|------|
| Full FT | AMP | 120 GB | 240 GB | 600 GB | 1,200 GB |
| Full FT | FP16 | 60 GB | 120 GB | 300 GB | 600 GB |
| LoRA | FP16 | 16 GB | 32 GB | 64 GB | 160 GB |
| QLoRA | 8-bit | 10 GB | 20 GB | 40 GB | 80 GB |
| QLoRA | 4-bit | 6 GB | 12 GB | 24 GB | 48 GB |

> 결론: 7B 모델의 경우, 풀 파인튜닝에 120GB가 필요하지만, QLoRA 4-bit은 6GB로 가능.
> RTX 3060(12GB)이나 RTX 4060 Ti(8GB)에서도 충분히 학습 가능!

---

## 2. 양자화(Quantization) 기초

### 2.1 정밀도 비교: FP32부터 INT4까지

| 형식 | 비트 수 | 표현 가능 값 | 메모리/파라미터 | 특징 |
|------|--------|-------------|---------------|------|
| **FP32** | 32 bits | ~4.2 x 10^9 | 4 bytes | 학습의 "금본위제". 최고 정밀도와 넓은 범위 |
| **FP16** | 16 bits | 65,536 | 2 bytes | 정밀도 높음(mantissa 10bit), 범위 좁음(+-65,504). 오버플로 위험 |
| **BF16** | 16 bits | 65,536 | 2 bytes | FP32와 동일한 범위(+-10^38), 정밀도 낮음(mantissa 7bit). 현대 LLM 학습 기본 |
| **INT8** | 8 bits | 256 | 1 byte | 추론 최적. FP32 대비 4배 압축. 정확도 손실 ~1% 미만 |
| **INT4** | 4 bits | 16 | 0.5 bytes | 8배 압축이지만 단순 INT4는 정확도 손실 큼 |
| **NF4** | 4 bits | 16 | 0.5 bytes | 정규 분포에 최적화된 4-bit. INT4보다 정보 보존 우수 |

#### 비트 수 차이의 직관적 이해

```
FP32 (32비트): 약 42억 가지 수를 표현 가능
  -> 매우 정밀한 눈금의 자가 있는 것

FP16 (16비트): 65,536 가지
  -> 밀리미터 눈금의 자

INT8 (8비트): 256 가지
  -> 센티미터 눈금의 자

INT4 (4비트): 16 가지
  -> 거친 눈금의 자 (0cm, 2cm, 4cm, ...)

NF4 (4비트): 16 가지이지만 눈금 간격이 다름
  -> 자주 사용하는 범위에 눈금을 더 촘촘히 배치한 특수 자
```

### 2.2 NF4 (NormalFloat4) 상세 원리

#### 왜 일반 INT4보다 좋은가?

일반 INT4는 -8부터 +7까지 **균일한 간격**으로 16개의 값을 배치한다. 하지만 LLM 가중치는 **정규 분포(Normal Distribution)**를 따른다. 즉, 0 근처에 대부분의 값이 몰려 있고, 극단값은 드물다.

**NF4는 정규 분포의 분위수(quantile)를 기반으로 16개의 값을 배치한다:**
- 각 구간에 동일한 확률의 데이터가 포함되도록 설계 (등확률 구간)
- 0 근처에 더 촘촘한 눈금, 극단값에는 넓은 눈금
- 정보 이론적으로 정규 분포 가중치에 대해 **최적(optimal)**

```
INT4 (균일 간격):  |---|---|---|---|---|---|---|---|
                   -8  -6  -4  -2   0  +2  +4  +6

NF4 (정규분포 최적): |--|-|--|---|---|--|-|--|
                    극단  조밀 ... 0 ... 조밀  극단
                    (드문 값)    (흔한 값)    (드문 값)
```

#### NF4 코드북 구성 과정

1. 표준 정규분포 N(0,1)의 16-분위수를 계산
2. 각 분위수 사이의 중간값을 코드북 값으로 설정
3. NF4는 7개의 음수값과 8개의 양수값을 가짐 (비대칭)
4. 이를 통해 0 근처에 3개의 추가 값을 배치하여 정밀도 향상

#### 블록 단위 양자화 과정

```
[64개 가중치를 하나의 블록으로 묶음]
1. 블록 내 절대값 최대치(absmax)로 정규화 → 값을 [-1, 1] 범위로 변환
2. 정규화된 값을 가장 가까운 NF4 코드북 값에 매핑
3. 4-bit 인덱스 + 32-bit 스케일 팩터 저장
4. 계산 시: 인덱스 → NF4 코드북 값 → 스케일 팩터 곱 → BF16 복원
```

> 비유: 일반 INT4는 1부터 100까지 균등한 간격의 눈금자.
> NF4는 사람들이 가장 많이 재는 키(160-180cm) 범위에 눈금을 더 촘촘히 배치한 신장 측정기.
> 같은 16개의 눈금이지만, 실제 사용에서 NF4가 훨씬 정확하다.

### 2.3 Double Quantization 상세 원리

#### 문제: 양자화 상수의 메모리 오버헤드

4-bit 양자화는 각 블록(64개 가중치)마다 32-bit 스케일 팩터를 저장해야 한다:
- 가중치당 추가 메모리: 32/64 = **0.5 bit/parameter**
- 4-bit 양자화 + 스케일 팩터 = 총 4.5 bits/parameter

#### Double Quantization 해법

양자화 상수 자체를 한 번 더 양자화한다:

```
1차 양자화: 가중치 → 4-bit NF4 (블록 크기 64, 32-bit 스케일 팩터)
2차 양자화: 1차 스케일 팩터 → 8-bit FP8 (블록 크기 256, 32-bit 메타 스케일)

메모리 계산:
- 가중치 자체: 4 bits/param
- 1차 스케일: 8/64 = 0.125 bits/param (32-bit → 8-bit로 압축)
- 2차 스케일: 32/(64 x 256) = 0.002 bits/param
- 총합: 약 4.127 bits/param (Double Quantization 적용)
- 절감량: 4.5 - 4.127 = 약 0.373 bits/param
```

> 70B 모델 기준: 0.373 bit x 70B = 약 3.26GB 절약!
> 이 여유분으로 배치 크기를 늘리거나 시퀀스 길이를 확장할 수 있다.

### 2.4 Paged Optimizers 상세 원리

#### 메모리 스파이크 문제

Gradient Checkpointing 사용 시, 역전파 중 활성화를 재계산하면서 옵티마이저 상태가 일시적으로 GPU 메모리를 급격히 차지하는 **메모리 스파이크**가 발생할 수 있다.

```
[정상 작동 시]
옵티마이저 상태 → GPU 메모리에 유지

[메모리 스파이크 발생 시]
옵티마이저 상태 → 자동으로 CPU RAM으로 오프로드
→ GPU 메모리 확보
→ 필요 시 다시 GPU로 로드
```

- GPU 한계에 도달해도 학습이 중단되지 않음
- 시스템의 128GB DDR5 RAM을 24GB GPU VRAM의 임시 확장으로 활용
- bitsandbytes 라이브러리에서 4-bit 학습 시 자동 처리

설정 방법:
```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    optim="paged_adamw_32bit",  # 또는 "paged_adamw_8bit"
    # ...
)
```

### 2.5 QLoRA 성능이 풀 파인튜닝에 근접한 이유

1. **NF4의 정보 보존**: 정규분포를 따르는 가중치에 대해 정보 이론적으로 최적인 양자화 → 양자화 오차 최소화
2. **계산은 16-bit**: 저장만 4-bit이고, 순전파/역전파 시 BF16으로 역양자화하여 계산 → 수치 정밀도 유지
3. **LoRA 어댑터는 전체 정밀도**: 실제 학습되는 파라미터(A, B 행렬)는 양자화되지 않고 16-bit 유지
4. **Double Quantization으로 추가 메모리 확보**: 확보된 메모리로 더 큰 배치 크기 사용 가능 → 학습 안정성 향상
5. **Paged Optimizers로 안정적 학습**: 메모리 스파이크에도 학습 중단 없음

QLoRA 논문 실험 결과:
- NF4 QLoRA는 16-bit 전체 파인튜닝과 16-bit LoRA 파인튜닝 모두의 성능을 **완전히 복구**
- 7B~65B 파라미터 스케일에서 일관된 결과
- Guanaco 모델: 단일 GPU에서 24시간 파인튜닝으로 Vicuna 벤치마크에서 ChatGPT 성능의 99.3% 달성

#### QLoRA 코드 설정

```python
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
import torch

# QLoRA용 양자화 설정
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                    # 4-bit 양자화 활성화
    bnb_4bit_quant_type="nf4",            # NF4 양자화 (권장)
    bnb_4bit_use_double_quant=True,       # Double Quantization 활성화
    bnb_4bit_compute_dtype=torch.bfloat16 # 계산 시 BF16 사용
)

# 모델 로드
model = AutoModelForCausalLM.from_pretrained(
    "모델명",
    quantization_config=bnb_config,
    device_map="auto"
)
```

### 2.6 NF4 vs FP4 실측 비교

| 양자화 방식 | MMLU 성능 | 설명 |
|------------|-----------|------|
| **NF4** | 16-bit LoRA와 동등 | 정규분포 최적화, **권장** |
| **FP4** | 16-bit 대비 약 1% 하락 | 표준 4-bit 부동소수점 |

---

## 3. LoRA 수학적 직관과 하이퍼파라미터

### 3.1 수식: W = W0 + DeltaW = W0 + B x A

#### 단계별 이해

```
1단계: 사전 학습된 가중치 W0가 있다 (동결, 학습하지 않음)
2단계: 파인튜닝으로 변하는 양 DeltaW를 구하고 싶다
3단계: DeltaW를 직접 구하면 너무 크다 (d x k 크기)
4단계: DeltaW를 B x A로 분해한다 (B: d x r, A: r x k)
5단계: r을 작게 설정하면 학습할 파라미터가 극적으로 줄어든다

최종 가중치: W = W0 + (alpha/r) * B x A
```

#### 초기화

- **A 행렬**: 가우시안 랜덤 초기화 (작은 값)
- **B 행렬**: 제로 초기화 (모든 값이 0)
- **의미**: 학습 시작 시 `B x A = 0`이므로, 출력은 원래 모델과 **완전히 동일**하다.
  점진적으로 학습하면서 어댑터가 유의미한 값을 갖게 된다.

### 3.2 Rank (r) 파라미터 - LoRA에서 가장 중요한 하이퍼파라미터

rank(r)는 적응(adaptation)이 일어나는 **부분 공간의 차원**을 결정한다.

#### Rank 값에 따른 특성과 적합한 작업

| Rank (r) | 학습 파라미터 (4096x4096 기준) | 특성 | 적합한 작업 |
|-----------|----------------------------|------|-----------|
| **r = 4~8** | 32K~65K | 강한 정규화, 표현력 제한 | 단순 스타일 변환, 도메인 어휘 적응, 간단한 분류 |
| **r = 16** | 131K | 균형 잡힌 선택 (**가장 보편적**) | 일반적인 지시문 따르기, 챗봇, 요약, 추론 |
| **r = 32** | 262K | 높은 표현력 | 복잡한 추론, 수학, 다중 턴 대화 |
| **r = 64** | 524K | 매우 높은 표현력 | 데이터가 풍부한 복잡한 도메인 |
| **r = 128+** | 1M+ | 전체 파인튜닝에 근접 | 매우 복잡한 적응, 대규모 데이터 |

#### 실전 Rank 선택 가이드

1. **기본 시작값**: r=16 (가장 보편적인 선택)
2. **메모리 제한 시**: r=8 또는 r=4로 축소
3. **성능 우선 시**: r=32~64로 확대
4. **놀라운 사실**: LoRA 논문에서 r=1~8과 같은 매우 낮은 값도 전체 파인튜닝과 **경쟁적인 성능**을 보임
5. **추론(Reasoning) 모델**: Sebastian Raschka의 2025년 분석에 따르면, r=16이 추론 작업에서 최적점(sweet spot)이며, r=8과 r=32도 잘 작동
6. **Hugging Face 가이드**: 간단한 스타일 적응은 r=8, 중간 복잡도는 r=32~64, 데이터가 풍부한 복잡 도메인은 r=128+ 권장

### 3.3 학습 파라미터 수 계산 (7B 모델)

LLaMA-2 7B 모델의 주요 선형 레이어:

```
모델 구조: 32개 Transformer 레이어

각 레이어의 선형 레이어들:
- q_proj: (4096 x 4096) - Query 프로젝션
- k_proj: (4096 x 4096) - Key 프로젝션
- v_proj: (4096 x 4096) - Value 프로젝션
- o_proj: (4096 x 4096) - Output 프로젝션
- gate_proj: (4096 x 11008) - MLP Gate
- up_proj: (4096 x 11008) - MLP Up
- down_proj: (11008 x 4096) - MLP Down
```

**설정별 학습 파라미터 수 비교:**

| 설정 | r | 타겟 모듈 수 | 학습 파라미터 | 전체 대비 |
|------|---|-----------|------------|---------|
| 최소 | 8 | 2 (q,v) | ~4.2M | 0.06% |
| 표준 | 16 | 4 (q,k,v,o) | ~16.8M | 0.24% |
| 확장 | 32 | 4 (q,k,v,o) | ~33.6M | 0.48% |
| 전체 선형 | 16 | 7 (전체) | ~40M | 0.57% |
| 최대 | 64 | 7 (전체) | ~117M | 1.68% |

> 70억 개 중 1680만 개만 학습 (r=16, 어텐션 4개 모듈) = 약 0.24%
> 나머지 99.76%는 동결된 상태!

### 3.4 Alpha와 Scaling Factor

#### Alpha(alpha)의 역할

alpha는 LoRA 적응의 **크기(magnitude)를 조절**하는 스케일링 팩터이다.

```
최종 출력 = W0 * x + (alpha / r) * B * A * x
                      ^^^^^^^^^
                    스케일링 팩터
```

#### Alpha가 필요한 이유

r 값을 바꿀 때마다 B*A의 합산 결과 크기가 달라진다:
- r=8이면 8개의 숫자를 합산
- r=16이면 16개의 숫자를 합산
- alpha/r로 정규화하면 **r 값을 변경해도 출력 스케일이 일정하게 유지**
- 학습률(learning rate)을 r에 따라 매번 재조정할 필요가 없어짐

#### Alpha 설정 가이드

| 전략 | 설정 | 스케일링 팩터 | 설명 |
|------|------|------------|------|
| **Microsoft 권장 (기본)** | alpha = 2 * r | 2.0 | 가장 보편적인 기본값 |
| **보수적** | alpha = r | 1.0 | 안정적인 학습, 사전학습 지식 보존 |
| **공격적** | alpha = 4 * r | 4.0 | 빠른 적응, 과적합 위험 증가 |

예시:
```
r=16, alpha=32 → scaling = 32/16 = 2.0 (일반적)
r=8,  alpha=16 → scaling = 16/8  = 2.0 (동일한 효과)
r=32, alpha=32 → scaling = 32/32 = 1.0 (보수적)
r=16, alpha=16 → scaling = 16/16 = 1.0 (보수적)
```

> alpha가 클수록: LoRA 적응이 최종 출력에 미치는 영향이 커짐 (새 작업에 더 적응)
> alpha가 작을수록: 사전학습 지식을 더 많이 유지 (안정적이지만 적응력 감소)

### 3.5 target_modules 선택

LoRA를 어떤 레이어에 적용하느냐에 따라 성능이 달라진다.

#### 셀프 어텐션 레이어의 투영 행렬

| 모듈 | 역할 | LoRA 적용 효과 |
|------|------|--------------|
| **q_proj (Query)** | 각 토큰이 "무엇을 찾고 있는지" 결정 | 어텐션 패턴 변경에 효과적 |
| **k_proj (Key)** | 각 토큰이 "자신이 무엇을 담고 있는지" 표현 | 토큰 매칭 방식 변경 |
| **v_proj (Value)** | 어텐션 계산 후 전달할 정보 결정 | 출력 내용 변경에 효과적 |
| **o_proj (Output)** | 멀티헤드 출력을 결합 | 최종 어텐션 출력 조절 |

#### MLP(피드포워드) 레이어

| 모듈 | 역할 |
|------|------|
| **gate_proj** | 게이트 메커니즘 (SwiGLU 등) |
| **up_proj** | 차원 확장 |
| **down_proj** | 차원 축소 |

#### 타겟 모듈 전략 비교

| 전략 | target_modules | 학습 파라미터 | 성능 | 용도 |
|------|---------------|-------------|------|------|
| **최소** | `["q_proj", "v_proj"]` | 최소 | 좋음 | 원래 LoRA 논문 권장, 메모리 최소화 |
| **표준** | `["q_proj", "k_proj", "v_proj", "o_proj"]` | 중간 | 더 좋음 | 어텐션 전체 적용, 균형 잡힌 선택 |
| **전체 선형** | `"all-linear"` 또는 모든 proj | 최대 | **가장 좋음** | 최근 권장, 전체 파인튜닝에 가장 근접 |

연구 결과 (arxiv 2505.13515): 더 많은 모듈을 타겟으로 할수록 전체 파인튜닝에 가까운 결과를 얻는다. 특히 **수학 데이터셋**의 경우 타겟 모듈 수를 늘릴수록 성능 향상이 두드러졌다.

#### 코드 예시

```python
from peft import LoraConfig

# 최소 설정 (메모리 우선)
lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05
)

# 표준 설정 (어텐션 전체)
lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05
)

# 최대 설정 (모든 선형 레이어)
lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules="all-linear",  # PEFT 라이브러리 자동 감지
    lora_dropout=0.05
)
```

---

## 4. 실전 하이퍼파라미터 가이드

### 4.1 소비자 GPU별 권장 설정

#### RTX 4060 / 3060 (8GB VRAM)

```python
# 8GB GPU: 1.5B~3B 모델까지 QLoRA 가능
LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1
)

TrainingArguments(
    per_device_train_batch_size=1,       # 배치 크기 최소화
    gradient_accumulation_steps=8,        # 유효 배치 = 8
    max_seq_length=512,                   # 시퀀스 길이 제한
    optim="paged_adamw_8bit",            # 8-bit 옵티마이저
    fp16=True,                           # FP16 학습
    gradient_checkpointing=True,         # 메모리 절약 필수
)
```

실측 데이터 (RTX 4060, Qwen2.5-1.5B-Instruct, QLoRA, arxiv:2509.12229):
- 기본 설정: VRAM 피크 6.2GB
- 2048 토큰 + paged optimizer: VRAM 피크 8.06GB (안정 동작)
- bf16보다 fp16이 이 아키텍처에서 더 효율적
- 에너지 효율: 0.15~0.23 J/token

#### RTX 4070 / 3060 Ti (12GB VRAM)

```python
# 12GB GPU: 7B 모델 QLoRA 가능
LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05
)

TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,        # 유효 배치 = 8
    max_seq_length=1024,
    optim="paged_adamw_32bit",
    bf16=True,
    gradient_checkpointing=True,
)
```

#### RTX 4090 / 3090 (24GB VRAM)

```python
# 24GB GPU: 7B LoRA 또는 13B~33B QLoRA 가능
LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules="all-linear",          # 모든 선형 레이어
    lora_dropout=0.05
)

TrainingArguments(
    per_device_train_batch_size=4,        # 또는 QLoRA 시 12~24
    gradient_accumulation_steps=2,
    max_seq_length=2048,
    optim="paged_adamw_32bit",
    bf16=True,
    gradient_checkpointing=True,
)
```

**Google Cloud 벤치마크** (openLLaMA-7B):
- A100 40GB: LoRA batch=2, QLoRA batch=24 권장
- L4 (24GB): LoRA OOM, QLoRA batch=12 권장
- V100 (16GB): LoRA OOM, QLoRA batch=8 권장

**Sebastian Raschka 실측 비교** (7B 모델):
- LoRA (16-bit): 학습 1.85시간, 메모리 21.33GB
- QLoRA (4-bit NF4): 학습 2.79시간, 메모리 14.18GB
- 메모리 33% 절감, 학습 시간 39% 증가, 모델 성능은 거의 동일

**Google Cloud LoRA vs QLoRA 종합 비교**:

| 항목 | LoRA | QLoRA | 우위 |
|------|------|-------|------|
| GPU 메모리 효율 | - | 약 75% 적은 피크 VRAM | **QLoRA** |
| 학습 속도 | 약 66% 빠름 | - | **LoRA** |
| 비용 효율 | 최대 40% 저렴 | - | **LoRA** |
| 최대 시퀀스 길이 | 제한적 | 더 긴 시퀀스 가능 | **QLoRA** |
| 정확도 | 동등 | 동등 | 동등 |

### 4.2 batch_size, gradient_accumulation_steps, learning_rate 관계

#### 유효 배치 크기 (Effective Batch Size)

```
유효 배치 크기 = per_device_batch_size x gradient_accumulation_steps x num_gpus
```

예시:
- batch=1, accumulation=8, GPU 1개 → 유효 배치 = 8
- batch=2, accumulation=4, GPU 1개 → 유효 배치 = 8 (동일 효과)
- batch=4, accumulation=2, GPU 2개 → 유효 배치 = 16

#### 배치 크기와 학습률 관계

| 유효 배치 크기 | 권장 학습률 범위 | 비고 |
|---------------|----------------|------|
| 1~4 | 1e-5 ~ 5e-5 | 작은 배치에서는 낮은 lr |
| 8~16 | 2e-4 ~ 5e-4 | LoRA 표준 범위 |
| 32~64 | 3e-4 ~ 1e-3 | 큰 배치에서는 lr 증가 가능 |

> QLoRA 논문 팁: 모델 크기가 커질수록(33B, 65B) 학습률을 **절반으로 줄이고**, 배치 크기를 **2배로** 늘린다.
> 7B에서 찾은 하이퍼파라미터가 더 큰 모델에서도 일반화되었으나, lr과 batch_size만 조절 필요.

#### Learning Rate 가이드

```python
# LoRA/QLoRA 일반적인 학습률
learning_rate = 2e-4       # 가장 보편적인 기본값

# 모델 크기별 조절
# 7B: lr = 2e-4 ~ 3e-4
# 13B: lr = 2e-4
# 33B: lr = 1e-4
# 65B~70B: lr = 1e-4
```

### 4.3 Epochs와 과적합 방지

#### Epochs 설정

| 데이터셋 크기 | 권장 Epochs | 이유 |
|-------------|------------|------|
| < 1,000 샘플 | 3~5 | 데이터 부족 시 여러 번 반복 필요하나 과적합 주의 |
| 1,000~10,000 | 2~3 | 일반적인 설정 |
| 10,000~100,000 | 1~2 | 데이터 충분 시 1 epoch로도 충분 |
| > 100,000 | 1 | 다중 epoch은 과적합 위험 |

> **주의**: 정적 데이터셋에서 다중 epoch 반복은 종종 결과를 **악화**시킨다.
> Hugging Face 가이드에서도 "다중 epoch 학습을 피하라"고 권고.

#### 과적합 방지 기법

```python
LoraConfig(
    lora_dropout=0.05~0.1,     # LoRA 드롭아웃 (정규화)
)

TrainingArguments(
    weight_decay=0.01~0.1,      # 가중치 감쇠
    warmup_ratio=0.03~0.1,      # 웜업 비율
    lr_scheduler_type="cosine", # 학습률 스케줄러
    max_grad_norm=0.3,          # 그래디언트 클리핑
)
```

### 4.4 Warmup Ratio, Weight Decay, 스케줄러

#### Warmup Ratio

학습 초기에 학습률을 0에서 목표 학습률까지 점진적으로 증가시키는 비율.

```
warmup_ratio = 0.03~0.1  # 전체 학습의 3~10%를 웜업에 사용
# 또는
warmup_steps = 100        # 100 스텝 동안 웜업
```

- **목적**: 학습 초기의 불안정성 방지
- **너무 긴 웜업**: 학습 시간 낭비
- **너무 짧은 웜업**: 초기 불안정

#### Weight Decay

```python
weight_decay = 0.01   # 일반적인 기본값
# 과적합이 심하면 0.05~0.1로 증가
```

#### Learning Rate Scheduler

| 스케줄러 | 특성 | 권장 |
|---------|------|------|
| **cosine** | 코사인 곡선으로 감소 | 가장 보편적, 안정적 |
| **linear** | 선형으로 감소 | 단순하고 효과적 |
| **constant** | 일정 유지 | 짧은 학습에 적합 |
| **constant_with_warmup** | 웜업 후 일정 | 빠른 실험에 유용 |

---

## 5. LoRA 어댑터 관리

### 5.1 어댑터 병합(Merge) vs 분리 사용

#### 방법 1: 병합 (Static Deployment) - merge_and_unload

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

# 1. 베이스 모델 + LoRA 어댑터 로드
base_model = AutoModelForCausalLM.from_pretrained("base-model")
peft_model = PeftModel.from_pretrained(base_model, "lora-adapter-path")

# 2. 어댑터를 베이스 모델에 병합
merged_model = peft_model.merge_and_unload()

# 3. 병합된 모델 저장 (베이스 모델과 동일 크기)
merged_model.save_pretrained("merged-model-path")
```

수학적으로: `W_merged = W0 + (alpha/r) * B * A`
→ 병합 후에는 단일 가중치 행렬만 남음

**장점**:
- 추론 시 추가 연산 없음 (순수 가중치)
- 모든 추론 프레임워크와 호환 (GGUF 변환, vLLM, TensorRT 등)
- 배포가 단순함
- 추론 지연 시간 없음

**단점**:
- 병합 후에는 어댑터를 분리할 수 없음 (비가역적)
- 어댑터별로 전체 모델 크기의 복사본이 필요 (~14GB/모델)
- 여러 작업용 어댑터가 있으면 저장 비효율적

#### 방법 2: 분리 사용 (Dynamic Adapter Loading)

```python
from peft import PeftModel

# 베이스 모델 한 번 로드
base_model = AutoModelForCausalLM.from_pretrained("base-model")

# 어댑터 로드
model = PeftModel.from_pretrained(base_model, "adapter-A-path", adapter_name="A")

# 추가 어댑터 로드
model.load_adapter("adapter-B-path", adapter_name="B")

# 어댑터 전환
model.set_adapter("A")   # 작업 A 수행
model.set_adapter("B")   # 작업 B 수행

# 여러 어댑터 동시 활성화 (modules_to_save 미사용 시)
model.set_adapter(["A", "B"])
```

**장점**:
- 베이스 모델 하나로 여러 작업 지원
- 저장 효율적 (어댑터는 수 MB vs 모델은 수십 GB)
- 유연한 작업 전환
- 원본 모델로 언제든 복귀 가능

**단점**:
- 추론 시 약간의 추가 연산 (B*A 계산)
- PEFT 지원 프레임워크 필요
- 동시 요청 처리 시 복잡성 증가

#### 선택 가이드

| 시나리오 | 권장 방식 | 이유 |
|---------|---------|------|
| 단일 작업 프로덕션 배포 | **병합** | 단순하고 최적 성능, 범용 호환 |
| 다중 작업 서빙 | **분리** | 메모리 효율적, 유연한 전환 |
| 실험/프로토타이핑 | **분리** | 빠른 전환, 비교 용이 |
| GGUF/ONNX 변환 필요 | **병합** | 변환 프레임워크 호환 |
| 100+ 작업 대규모 서빙 | **분리 + S-LoRA** | 메모리 효율 극대화 |

### 5.2 다중 LoRA 어댑터 활용

#### 독립 어댑터 학습 및 관리

```python
from peft import LoraConfig, get_peft_model

# 첫 번째 어댑터 (의료 도메인)
model = get_peft_model(base_model, medical_lora_config, adapter_name="medical")
# ... 의료 데이터로 학습 ...

# 두 번째 어댑터 추가 (법률 도메인)
model.add_adapter("legal", legal_lora_config)
model.set_adapter("legal")
# ... 법률 데이터로 학습 ...
```

#### 어댑터 가중 결합

여러 어댑터의 지식을 결합하는 방법:

```python
# PEFT의 add_weighted_adapter로 가중 결합
model.add_weighted_adapter(
    adapters=["medical", "general"],
    weights=[0.7, 0.3],
    adapter_name="combined"
)
```

주요 병합 기법:
- **Linear Merging**: 단순 가중 평균 결합
- **TIES (Task Interference Elimination)**: 작업 간 간섭을 고려한 병합
- **DARE (Drop And REscale)**: 무작위 드롭 후 리스케일링

> 연구 결과 (Zhu et al., 2024; Tian et al., 2024): LoRA의 **A 행렬**은 서로 다른 작업에서도 비교적 유사한 값으로 수렴하는 반면, **B 행렬**은 작업에 따라 크게 차별화된다. 이 특성을 활용하여 HydraLoRA는 A 행렬을 공유하고 B 행렬만 작업별로 분리하는 효율적인 구조를 제안했다.

#### 대규모 서빙: S-LoRA

S-LoRA(Sheng et al., 2024)는 수천 개의 LoRA 어댑터를 동시에 서빙하는 시스템:
- 단일 GPU에서 수천 개의 LoRA 어댑터 동시 처리
- 베이스 모델은 한 번만 로드, 어댑터만 동적 교체
- 각 요청마다 적절한 어댑터 자동 선택
- vLLM에서도 멀티 LoRA 서빙 지원

### 5.3 어댑터 크기와 베이스 모델 크기 비교

7B 모델 (FP16) 기준:

| 구성요소 | 크기 | 비율 |
|---------|------|------|
| **베이스 모델** | ~14GB | 100% |
| **LoRA 어댑터 (r=8, q/v만)** | ~5MB | 0.04% |
| **LoRA 어댑터 (r=16, 4개 모듈)** | ~33MB | 0.24% |
| **LoRA 어댑터 (r=64, 전체 모듈)** | ~230MB | 1.64% |
| **병합된 모델** | ~14GB | ~100% |

> **핵심 장점**: 10개의 서로 다른 LoRA 어댑터를 저장해도 총 ~330MB (r=16 기준).
> 반면 10개의 풀 파인튜닝 모델은 **140GB**가 필요.
> 로그 스케일로 보면 어댑터 저장이 얼마나 효율적인지 극명하게 드러남.

---

## 6. Catastrophic Forgetting과 LoRA의 관계

### 6.1 Catastrophic Forgetting이란?

Catastrophic Forgetting(파국적 망각)은 신경망이 새로운 태스크를 학습할 때 **이전에 학습한 지식을 급격히 잊어버리는 현상**이다.

```
예시:
1. LLM이 사전 학습으로 일반적인 언어 능력을 습득
2. 의료 데이터로 풀 파인튜닝 수행
3. 의료 질문에는 잘 답하지만, 일반 질문 능력이 크게 저하됨
   -> 이것이 Catastrophic Forgetting
```

### 6.2 LoRA가 왜 Forgetting을 자연 방지하는가?

**1) 원래 지식의 물리적 보존**
```
W = W0(동결) + B x A(학습)

- W0는 requires_grad=False로 설정 - 그래디언트가 전혀 흐르지 않음
- 사전 학습된 지식이 W0에 그대로 보존됨
- 새로운 태스크 지식은 B x A에만 축적됨
```

**2) 업데이트 범위의 제한**
- LoRA는 전체 가중치 공간의 **저랭크 부분 공간**에서만 업데이트
- 사전 학습된 가중치의 주요 특이값 방향(principal singular directions)을 변경하지 않음
- 모델의 핵심 능력을 보존하는 효과

**3) 어댑터 분리 가능**
```python
# 원래 모델로 돌아가기 - LoRA 어댑터 제거하면 원래 모델 그대로
output_original = W0 * x

# 태스크 A용 LoRA
output_task_a = W0 * x + B_a * A_a * x

# 태스크 B용 LoRA
output_task_b = W0 * x + B_b * A_b * x
```

> 비유: 풀 파인튜닝은 교과서 원본에 직접 수정하는 것 - 원래 내용이 지워질 수 있다.
> LoRA는 교과서 위에 투명 필름을 올려 메모하는 것 - 필름을 벗기면 원본이 그대로 있다.

---

## 7. 초급자용 비유와 시각적 비교

### 7.1 VRAM 사용량 시각적 비교 (7B 모델)

```
풀 파인튜닝 (~120 GB):
[================================================] 120 GB
[가중치 14GB][그래디언트14GB][===옵티마이저 56GB===][활성화 ~36GB]

LoRA (~16 GB):
[========] 16 GB
[가중치 14GB][LoRA+Grad+Opt ~2GB]

QLoRA 4-bit (~6 GB):
[===] 6 GB
[4bit 가중치 3.5GB][LoRA+etc ~2.5GB]

GPU 메모리 기준:
A100 80GB:   [=====================================] 풀FT 가능
RTX 4090 24GB: [===========]                          LoRA 가능
RTX 3060 12GB: [=====]                                QLoRA 가능
RTX 4060 8GB:  [===]                                  QLoRA 가능 (tight)
```

### 7.2 전체 관계 다이어그램

```
                    풀 파인튜닝
                    (모든 파라미터 학습)
                    VRAM: 120GB+
                    |
                    | "대부분의 변화는 저랭크이다"
                    v
                    LoRA
                    (저랭크 어댑터만 학습)
                    VRAM: ~16GB
                    |
                    | "동결 가중치를 양자화하면?"
                    v
                    QLoRA
                    (4-bit 양자화 + LoRA)
                    VRAM: ~6GB
                    |
                    +-- NF4 양자화: 모델 크기 4배 축소
                    +-- Double Quantization: 추가 0.37bit/param 절감
                    +-- Paged Optimizer: OOM 방지 안전장치
```

### 7.3 초보자를 위한 종합 시작 설정

```python
# QLoRA 기본 설정 (12~24GB GPU, 7B 모델)
from transformers import BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

lora_config = LoraConfig(
    r=16,                                # 표준 랭크
    lora_alpha=32,                       # alpha = 2 * r (Microsoft 권장)
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

training_args = TrainingArguments(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,       # 유효 배치 = 16
    num_train_epochs=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    optim="paged_adamw_32bit",
    bf16=True,
    gradient_checkpointing=True,
    max_grad_norm=0.3,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,
)
```

---

## 8. 출처 및 참고 자료

### 핵심 논문
- Hu, E. et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models" - https://arxiv.org/abs/2106.09685
- Dettmers, T. et al. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs" - https://arxiv.org/abs/2305.14314
- Sheng, Y. et al. (2024). "S-LoRA: Serving Thousands of Concurrent LoRA Adapters" - MLSys 2024
- arxiv:2509.12229 "Profiling LoRA/QLoRA Fine-Tuning Efficiency on Consumer GPUs"
- arxiv:2505.13515 "Efficient LoRA Adaptation Across Large Language Model Upgrades"

### 기술 블로그/문서
- Sebastian Raschka. "Practical Tips for Finetuning LLMs Using LoRA" - https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms
- Sebastian Raschka. "LoRA and DoRA from Scratch" - https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch
- Nebius. "Fundamentals of LoRA and low-rank fine-tuning" - https://nebius.com/blog/posts/fine-tuning/lora-low-rank-adaptation
- Modal. "LoRA vs. QLoRA: Efficient fine-tuning techniques for LLMs" - https://modal.com/blog/lora-qlora
- Google Cloud. "LoRA and QLoRA recommendations for LLMs" - https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-garden/lora-qlora
- The Neural Maze. "Understanding LoRA from First Principles" - https://theneuralmaze.substack.com/p/understanding-lora-from-first-principles
- The Neural Maze. "QLoRA Explained" - https://theneuralmaze.substack.com/p/qlora-explained-how-4-bit-quantization
- Emergent Mind. "QLoRA Optimization" - https://www.emergentmind.com/topics/qlora-optimization
- Emergent Mind. "4-bit NormalFloat (NF4)" - https://www.emergentmind.com/topics/4-bit-normalfloat-nf4
- Chris McCormick. "QLoRA and 4-bit Quantization" - https://mccormickml.com/2024/09/14/qlora-and-4bit-quantization/
- Hugging Face. "Understanding LoRA" - https://huggingface.co/blog/Neural-Hacker/lora
- ApX ML. "Merging LoRA Weights" - https://apxml.com/courses/lora-peft-efficient-llm-training/
- Docker. "LoRA Explained" - https://www.docker.com/blog/lora-explained/
- Towards Data Science. "LoRA Intuitively Explained" - https://towardsdatascience.com/lora-intuitively-and-exhaustively-explained-e944a6bff46b/
- IBM. "What is LoRA" - https://www.ibm.com/think/topics/lora
