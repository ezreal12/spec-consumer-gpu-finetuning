# QLoRA/LoRA 원리 및 하이퍼파라미터 연구 요약

## 조사일: 2026-03-05
## 검색 쿼리
- "LoRA Low-Rank Adaptation explained rank alpha parameters"
- "QLoRA 4-bit NormalFloat NF4 double quantization paged optimizers"
- "LoRA QLoRA hyperparameter guide consumer GPU 8GB 12GB 24GB"
- "LoRA adapter merge vs separate multiple adapters management"
- "LoRA rank r comparison 8 16 32 64 target_modules selection"

## 핵심 내용 요약

### 1. LoRA 원리
- 가중치 변화량 DeltaW를 저랭크 행렬 B(d×r) × A(r×k)로 분해
- r << min(d,k)로 학습 파라미터를 0.5~5%로 축소
- 4096×4096 행렬에 r=8 적용 시: 16.7M → 65K 파라미터 (256배 압축)
- B는 제로 초기화, A는 가우시안 초기화 → 학습 시작 시 원래 모델과 동일

### 2. Rank 선택 가이드
- r=8: 단순 스타일/도메인 적응 (시작값으로 적합)
- r=16: 가장 보편적, 추론 모델에서도 최적점 (Sebastian Raschka 2025)
- r=32~64: 복잡한 작업, 수학, 다중 턴 대화
- r=128+: 매우 복잡한 도메인, 데이터 풍부 시

### 3. Alpha 설정
- 스케일링 팩터 = alpha/r
- Microsoft 권장: alpha = 2×r (가장 보편적)
- r 변경 시에도 학습률 재조정 불필요

### 4. Target Modules
- 최소: q_proj, v_proj (원래 LoRA 논문)
- 표준: q_proj, k_proj, v_proj, o_proj
- 전체: all-linear (최근 권장, 성능 최고)

### 5. QLoRA 3대 혁신
- **NF4**: 정규분포 분위수 기반 4-bit 양자화 (정보 이론적 최적)
- **Double Quantization**: 양자화 상수 재양자화로 0.37bit/param 절감
- **Paged Optimizers**: GPU↔CPU 자동 오프로드로 OOM 방지

### 6. VRAM 비교 (7B 모델)
- Full FT: 120GB / LoRA: 16GB / QLoRA 4-bit: 6GB

### 7. 소비자 GPU별 권장
- 8GB (RTX 4060): QLoRA, r=8, batch=1, acc=8, seq=512
- 12GB (RTX 4070): QLoRA, r=16, batch=2, acc=4, seq=1024
- 24GB (RTX 4090): LoRA/QLoRA, r=32, batch=4, acc=2, seq=2048

### 8. 실측 데이터
- Sebastian Raschka: LoRA 21.33GB/1.85h vs QLoRA 14.18GB/2.79h (33% 메모리 절감, 39% 시간 증가)
- RTX 4060 (8GB): QLoRA로 Qwen2.5-1.5B 파인튜닝 가능 (피크 6.2~8.1GB)
- Google: QLoRA는 LoRA 대비 75% 적은 피크 VRAM, LoRA는 66% 빠름

### 9. 어댑터 관리
- 병합 (merge_and_unload): 프로덕션 단일 작업에 적합, 비가역적
- 분리 (dynamic loading): 다중 작업에 적합, 어댑터는 수 MB vs 모델 수십 GB
- S-LoRA: 수천 개 어댑터 동시 서빙 가능
- 어댑터 크기: r=16, 4모듈 기준 ~33MB (베이스 14GB의 0.24%)

## 주요 출처
- arxiv:2106.09685 (LoRA 논문)
- arxiv:2305.14314 (QLoRA 논문)
- Sebastian Raschka 블로그 (실측 비교)
- Google Cloud LoRA/QLoRA 권장 문서
- Modal 블로그 (VRAM 비교 테이블)
- arxiv:2509.12229 (소비자 GPU 프로파일링)
- The Neural Maze (LoRA/QLoRA 상세 설명)
- Emergent Mind (NF4, QLoRA 최적화 토픽)
