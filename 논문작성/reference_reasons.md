# 참고문헌 인용 근거 전수 점검

기준 원고: `논문작성/full_paper_draft_v3.md`

점검 기준:
- 본문 첫 등장 순서와 참고문헌 번호 [1]-[22]를 대조했다.
- 원문 파일은 `참고논문/`의 현재 번호가 붙은 PDF를 기준으로 삼았다.
- [1]-[7], [9]-[21]은 로컬 PDF 텍스트 추출본 `tmp/ref_audit/texts/ref_XX.txt`와 본문 인용 위치를 대조했다.
- [8], [22]는 로컬 PDF의 일반 텍스트 추출이 불완전해서 기존 NotebookLM 소스 질의 결과로 원문 문장을 보강했다.
- 아래의 "논문 원문에 있는 핵심 문장"은 저작권 문제를 피하기 위해 짧은 문장 또는 구절만 남겼다.

NotebookLM 소스 상태:
- 기존 NotebookLM 노트북 `Chaotic Dynamics Research`는 33개 소스를 포함하고 있어 v3의 22개 참고문헌 체계와 일치하지 않는다.
- 새 노트북 `full_paper_draft_v3 reference audit - clean sources`는 만들었지만, 로컬 원고와 PDF를 외부 NotebookLM에 새로 업로드하는 단계는 명시 승인 없이는 진행하지 못했다.
- 따라서 NotebookLM 소스 정리는 아직 완료 상태가 아니다. 이 파일의 주 검증 근거는 로컬 PDF와 기존 NotebookLM에 이미 있던 [8], [22] 질의 결과다.

요약 판정:
- 직접 적합: [1], [2], [3], [4], [5], [7], [8], [9], [11], [12], [14], [15], [16], [19], [20], [21], [22]
- 조건부 적합: [6], [10], [13], [17], [18]
- 삭제 전 보고 후보: [1]의 드문 대규모 오차 위험 근거, [6]의 일반적 고정확도 표현, [13]의 다중 스텝 예측 근거, [17]-[18]의 PINN 적응형 샘플링 유비, [21]의 FTLE 구현 관례 근거

---

## [1] Rasheed, San & Kvamsdal (2020)

원문 파일: `참고논문/[1] Digital Twin Values Challenges and Enablers From a Modeling Perspective - Rasheed 2020.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:71`: 동역학 응답 예측이 디지털 트윈, HILS, 실시간 제어의 기술 요구라는 배경.
- `full_paper_draft_v3.md:79`: 메타모델이 디지털 트윈의 빠른 응답 모델에 활용될 수 있다는 배경.
- `full_paper_draft_v3.md:86`: 드문 대규모 오차가 디지털 트윈 또는 제어 보조 모델에서 위험 양상일 수 있다는 주장.

논문 원문에 있는 핵심 문장:
> "virtual representation of a physical asset enabled through data and simulators"

논문이 실제로 하는 주장:
- 디지털 트윈은 물리 자산의 가상 표현이며, 데이터와 시뮬레이터를 통해 예측, 모니터링, 제어, 최적화에 연결된다.
- 모델링 관점에서 빠른 시뮬레이션, reduced-order model, surrogate model이 디지털 트윈 구현 요소로 다뤄진다.

우리 논문에서 참조한 부분:
- 1.1절의 디지털 트윈 배경과 빠른 응답 모델 필요성에는 적합하다.
- 평균 오차보다 드문 대규모 오차가 중요하다는 문장에는 단독 근거로는 약하다. 이 부분은 [10]의 극단 사건 논의와 함께 제한적으로만 쓸 수 있다.

해석 및 쉬운 설명:
- 이 논문은 "왜 빠른 대체 모델이 디지털 트윈에서 필요한가"를 설명하는 배경 논문이다.
- "카오스 꼬리 오차가 디지털 트윈 위험이다"를 직접 검증한 논문은 아니다.

적합성 판정:
- 조건부 적합. 배경 근거로는 적합하지만, 드문 고오차 위험의 직접 근거로 쓰려면 문장을 약화해야 한다.

---

## [2] Archut & Corves (2026)

원문 파일: `참고논문/[2] Systematic mapping of methods for real-time capable multibody simulation of road vehicles using PRISMA - Archut Corves 2026.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:71`: 실시간 다물체 시뮬레이션 요구.
- `full_paper_draft_v3.md:72`: MBD 응답을 ODE/DAE 수치 적분으로 구한다는 설명.

논문 원문에 있는 핵심 문장:
> "The EOM, either formulated as ODE or DAE, are usually nonlinear"

논문이 실제로 하는 주장:
- 차량 다물체 시뮬레이션에서 운동방정식은 ODE 또는 DAE로 정식화되고 시간 영역에서 수치적으로 풀린다.
- 실시간 응용에서는 각 시간 스텝 안에 방정식 평가와 적분이 끝나야 하므로 모델 단순화, 정식화, 적분법 선택이 중요하다.

우리 논문에서 참조한 부분:
- 1.1절에서 전통적 MBD 해석의 수치 적분 구조와 실시간 계산 부담을 설명하는 근거로 썼다.

해석 및 쉬운 설명:
- 이 논문은 "다물체 해석은 결국 비선형 방정식을 반복적으로 풀어야 하므로 실시간성이 어려워진다"는 배경에 맞다.
- DNN 메타모델 자체의 성능 근거는 아니다.

적합성 판정:
- 적합.

---

## [3] Han et al. (2021, KSME A)

원문 파일: `참고논문/[3] A DNN-based metamodeling techniques for real-time simulations of flexible multibody system dynamics.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:74`: 유한요소 기반 모델의 반복 계산과 실시간 병목.
- `full_paper_draft_v3.md:77-78`: 입력 조건에서 시간 응답을 직접 추정하는 DNN 메타모델.
- `full_paper_draft_v3.md:96`: 복잡 시스템 동적 응답을 빠르게 추정하는 기존 DNN 메타모델 연구.
- `full_paper_draft_v3.md:408`: 기준 수치해석 모델 대비 추론 시간 비교가 실시간성 근거로 사용된다는 설명.

논문 원문에 있는 핵심 문장:
> "obtain the positions, stresses, and strains of the nodes of a flexible body in real-time"

논문이 실제로 하는 주장:
- 유연체 노드의 위치, 응력, 변형률을 설계 변수 입력으로부터 실시간 추정하기 위해 DNN 기반 메타모델을 제안한다.
- 학습 데이터 일부와 오차 보정 절차를 이용해 효율, 정확도, 실시간 시뮬레이션 가능성을 보인다.

우리 논문에서 참조한 부분:
- 1.1절과 1.2절에서 DNN 기반 MBD/FMDB 메타모델 선행연구의 배경으로 사용했다.
- 4.3절에서 실시간성 논의가 수치해석 대비 추론 시간 비교로 제시된다는 관찰의 근거로 사용했다.

해석 및 쉬운 설명:
- 이 논문은 우리 연구의 "DNN으로 동역학 응답을 바로 예측하는 흐름"과 가장 가까운 국내 선행연구 중 하나다.
- 다만 카오스 시스템의 FTLE 기반 재가중이나 꼬리 오차 문제를 다룬 논문은 아니다.

적합성 판정:
- 적합.

---

## [4] Han et al. (2021, CMA)

원문 파일: `참고논문/[4] A DNN-based data-driven modeling employing coarse sample data for real-time flexible multibody dynamics simulations.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:74-78`: FMBD 실시간 병목과 DNN 메타모델 배경.
- `full_paper_draft_v3.md:101`: coarse sample 학습 후 outlier 조건에 대해 오차 보정 절차를 적용한 선행연구.
- `full_paper_draft_v3.md:408`: 기존 논문의 추론 시간 비교 방식.

논문 원문에 있는 핵심 문장:
> "To achieve real-time simulations for flexible multibody dynamics (FMBD) systems"

논문이 실제로 하는 주장:
- FMBD 실시간 해석을 위해 DNN 기반 data-driven metamodel을 제안한다.
- coarse data로 순차 학습한 뒤, 검증 데이터의 outlier 오차를 별도 DNN으로 보정하는 SGD-EC 구조를 제시한다.
- ROM은 가정이 바뀌면 재구성이 필요하고, DNN은 입력 조건에 대한 응답을 짧은 시간에 제공할 수 있다고 설명한다.

우리 논문에서 참조한 부분:
- 선행 DNN-FMBD 메타모델과 outlier 보정 접근을 소개하는 부분에 정확히 대응한다.
- 우리 방법이 outlier 사후 보정이 아니라 FTLE와 baseline 오차를 결합해 학습 표본과 손실을 재가중한다는 차이를 설명하는 데 쓸 수 있다.

해석 및 쉬운 설명:
- 이 논문은 "큰 오차가 나는 조건을 따로 다룬다"는 점에서 우리 논문의 문제의식과 접점이 있다.
- 그러나 이 논문은 카오스 민감도나 FTLE를 쓰지 않으므로, 우리 방법의 직접 근거가 아니라 비교 선행연구다.

적합성 판정:
- 적합.

---

## [5] Choi et al. (2021)

원문 파일: `참고논문/[5] Data-driven simulation for general-purpose multibody dynamics using deep neural networks.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:78-79`: 오프라인 학습 후 온라인 순전파로 동적 응답을 산출하는 DNN 메타모델.
- `full_paper_draft_v3.md:96-97`: 설계 변수, 초기 조건, 외력 조건을 시간 응답으로 매핑하는 신경망 선행연구.

논문 원문에 있는 핵심 문장:
> "provides motion estimation without solving the analytical equations of motion"

논문이 실제로 하는 주장:
- DNN으로 general-purpose MBD 문제의 data-based metamodel을 구성하고, 분석적 운동방정식을 매번 풀지 않고 동작을 추정한다.
- 시간 변수를 입력으로 두는 학습 데이터 구조가 MBD 응답 예측에 유리할 수 있음을 보인다.

우리 논문에서 참조한 부분:
- DNN 메타모델이 수치해석 결과를 학습해 온라인 단계에서 응답을 빠르게 예측한다는 배경에 부합한다.

해석 및 쉬운 설명:
- 이 논문은 "MBD를 DNN으로 대체 예측하는 일반 프레임"을 뒷받침한다.
- 카오스 꼬리 오차, FTLE, 불균형 회귀 재가중의 근거는 아니다.

적합성 판정:
- 적합.

---

## [6] Koutsoupakis & Giagopoulos (2024)

원문 파일: `참고논문/[6] AI-Based Surrogate Models for Multibody Dynamics Systems.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:78-79`: AI surrogate/metamodel의 실시간 응답 가능성.
- `full_paper_draft_v3.md:96-97`: 복잡한 MBD 시스템 응답을 빠르게 추정하는 선행연구.

논문 원문에 있는 핵심 문장:
> "at a fraction of the computational burden"

논문이 실제로 하는 주장:
- 고충실도 FE/MBD 해석은 계산 비용이 크고, AI surrogate가 계산 부담을 줄일 수 있다.
- 사례 연구에서는 RNN 기반 surrogate를 기존 MBD와 비교한다.

우리 논문에서 참조한 부분:
- MBD 분야에서 AI surrogate가 계산 비용 절감 목적으로 연구된다는 배경에는 맞다.

해석 및 쉬운 설명:
- 이 논문은 "AI surrogate가 MBD 계산을 가볍게 만들 수 있다"는 넓은 배경 근거다.
- 다만 특정 사례에서 오차가 충분히 작다는 일반 명제로 확장하면 위험하다.

적합성 판정:
- 조건부 적합. 계산 비용 절감 배경으로만 쓰고, "높은 정확도를 일반적으로 달성한다"는 식의 표현은 피해야 한다.

---

## [7] Lee (2012)

원문 파일: `참고논문/[7] Lee 2012 CDE Surrogate-Based Optimization.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:82`: 반복 시뮬레이션 평가의 계산 비용을 줄이기 위한 surrogate-based optimization.

논문 원문에 있는 핵심 문장:
> "a single simulation can take many hours or even days"

논문이 실제로 하는 주장:
- 공학 설계 최적화에서는 목적함수 평가를 위해 많은 해석이나 시뮬레이션이 필요하고, 단일 해석이 오래 걸리면 최적화가 어려워진다.
- 여러 surrogate와 optimizer를 함께 쓰는 heuristic SBO 알고리즘을 제안한다.

우리 논문에서 참조한 부분:
- 설계 최적화에서 surrogate가 계산 비용 절감 도구로 쓰인다는 배경에 맞다.

해석 및 쉬운 설명:
- 이 논문은 CDE 국내 분야의 surrogate 활용 예시다.
- 동역학 메타모델 성능이나 카오스 꼬리 오차 근거는 아니다.

적합성 판정:
- 적합. 단, 사용 범위는 설계 최적화 배경으로 제한해야 한다.

---

## [8] Wolf et al. (1985)

원문 파일: `참고논문/[8] Determining Lyapunov exponents from a time series - Wolf et al 1985.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:84`: 작은 초기 차이가 유한 시간 안에 큰 응답 차이로 증폭될 수 있다는 카오스 배경.
- `full_paper_draft_v3.md:104`: 카오스 동역학에서 예측 난이도가 입력 조건과 시간 위치에 따라 달라질 수 있다는 설명.
- `full_paper_draft_v3.md:135-139`: 리야프노프 지수 정의, 양의 지수와 카오스 판정, 시계열 기반 추정 알고리즘.
- `full_paper_draft_v3.md:234`: 작은 모델 오차가 시간이 지나며 커질 수 있다는 설명.

논문 원문에 있는 핵심 문장:
> "Any system containing at least one positive Lyapunov exponent is defined to be chaotic"

논문이 실제로 하는 주장:
- 리야프노프 지수는 인접 궤도의 평균 지수적 발산 또는 수렴률이다.
- 하나 이상의 양의 리야프노프 지수를 가진 시스템은 카오스로 정의될 수 있고, 그 크기는 예측 불가능성이 나타나는 시간 규모와 관련된다.
- 시계열 데이터로부터 리야프노프 지수를 추정하는 알고리즘을 제시한다.

우리 논문에서 참조한 부분:
- 카오스 민감도와 리야프노프 지수의 기본 정의에는 직접 적합하다.
- FTLE의 유한 시간 계산식이나 본 논문 구현의 세부 관례는 [21]과 코드/실험 설명으로 분리해야 한다.

해석 및 쉬운 설명:
- 이 논문은 "양의 리야프노프 지수는 카오스 판정과 예측 난이도 설명에 쓰인다"는 기본 근거다.
- 우리 논문의 FTLE 기반 샘플링 자체를 제안한 논문은 아니다.

적합성 판정:
- 적합.

---

## [9] Shinbrot et al. (1992)

원문 파일: `참고논문/[9] Chaos in a double pendulum.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:84`, `104`, `234`: 작은 차이의 증폭과 카오스 거동.
- `full_paper_draft_v3.md:154-156`: 이중 진자가 대표적 카오스 벤치마크라는 설명.
- `full_paper_draft_v3.md:285`: 실험 대상 시스템으로 이중 진자를 쓰는 근거.

논문 원문에 있는 핵심 문장:
> "The exponents are positive, as expected for a chaotic system."

논문이 실제로 하는 주장:
- 이중 진자에서 초기 조건 민감성과 발산 거동을 실험 및 수치해석으로 관찰한다.
- 특정 조건에서 양의 리야프노프 지수가 나타나며, 이를 카오스 시스템의 증거로 해석한다.

우리 논문에서 참조한 부분:
- 이중 진자를 카오스 동역학 벤치마크로 사용하는 근거에 적합하다.
- 본 논문의 점질량 이중진자 방정식 또는 학습법의 성능을 직접 뒷받침하지는 않는다.

해석 및 쉬운 설명:
- 이 논문은 "이중 진자는 단순하지만 카오스가 나타나는 대표 예제"라는 문장을 받쳐준다.

적합성 판정:
- 적합.

---

## [10] Qi & Majda (2020)

원문 파일: `참고논문/[10] Using machine learning to predict extreme events in complex systems.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:86`: 드문 대규모 오차가 평균 오차보다 더 중요한 위험 양상일 수 있다는 설명.
- `full_paper_draft_v3.md:91`: 드문 큰 응답이나 극단 사건이 시스템 해석에 중요할 수 있다는 설명.

논문 원문에 있는 핵심 문장:
> "prediction of extreme events in complex turbulent dynamical systems"

논문이 실제로 하는 주장:
- 복잡한 난류 동역학 시스템에서 극단 사건 예측은 중요한 문제다.
- 극단 사건은 highly skewed statistics로 나타날 수 있고, 평균적 오차만으로는 중요한 거동을 놓칠 수 있다.
- 정확한 궤적 하나보다 극단 사건의 통계적 특징을 포착하는 것이 중요한 경우가 있음을 논의한다.

우리 논문에서 참조한 부분:
- 카오스/복잡 동역학에서 드문 큰 응답이나 극단적 거동을 별도로 고려해야 한다는 배경에는 맞다.

해석 및 쉬운 설명:
- 이 논문은 "평균 성능만 보면 드문 큰 사건을 놓칠 수 있다"는 문제의식과 맞다.
- 디지털 트윈 제어 안전성이나 이중 진자 메타모델을 직접 검증한 논문은 아니다.

적합성 판정:
- 조건부 적합. 극단 사건 배경에는 적합하지만, 본 논문의 위험 주장에 직접 증거처럼 쓰면 과하다.

---

## [11] Yang et al. (2021)

원문 파일: `참고논문/[11] Delving into Deep Imbalanced Regression.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:90`, `108`: 연속형 회귀의 불균형 분포와 평균 성능 편향.
- `full_paper_draft_v3.md:203`: 고오차 조건이 학습에서 충분히 반영되지 않을 수 있다는 설명.
- `full_paper_draft_v3.md:248`, `252`: Focal-R 및 오차 인지 재가중 설명.

논문 원문에 있는 핵심 문장:
> "learning continuous targets from natural imbalanced data"

논문이 실제로 하는 주장:
- imbalanced regression은 연속형 목표값에서 일부 구간 표본이 부족한 문제다.
- 연속 라벨은 클래스처럼 단절되지 않고 거리와 유사성이 중요하므로, 분류 불균형 기법을 그대로 옮기기 어렵다.
- Focal-R은 절대 오차 크기에 따라 손실 스케일을 조정하는 회귀용 변형이다.

우리 논문에서 참조한 부분:
- 연속형 동역학 응답 예측에서 고오차/희소 영역을 더 반영하려는 손실 재가중 논리에 직접 대응한다.

해석 및 쉬운 설명:
- 이 논문은 우리 방법의 "회귀에서도 어려운 구간을 더 보게 만들 필요가 있다"는 부분을 뒷받침한다.

적합성 판정:
- 적합.

---

## [12] Branco, Torgo & Ribeiro (2017)

원문 파일: `참고논문/[12] SMOGN - a pre-processing approach for imbalanced regression.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:90`, `108`: 희소하고 중요한 목표값 구간의 성능 저하.
- `full_paper_draft_v3.md:203`, `248`: 균등 샘플링에서 고오차 조건이 충분히 반영되지 않을 수 있다는 설명.

논문 원문에 있는 핵심 문장:
> "performance degradation is usually observed on the most rare and relevant cases"

논문이 실제로 하는 주장:
- 회귀 문제에서도 사용자가 중요하게 보는 희소 구간이 있고, 이 구간에서 성능 저하가 나타날 수 있다.
- SMOGN은 under-sampling과 synthetic over-sampling을 결합하는 전처리 방법이다.

우리 논문에서 참조한 부분:
- 희소하거나 중요한 회귀 구간을 학습에서 더 반영해야 한다는 배경 근거로 적합하다.

해석 및 쉬운 설명:
- 이 논문은 "회귀에서도 표본 분포가 한쪽으로 몰리면 중요한 희소 영역이 약해질 수 있다"는 근거다.
- 우리 방법은 SMOGN처럼 데이터를 합성하지 않고, 표본 추출 및 손실 가중을 조정한다.

적합성 판정:
- 적합.

---

## [13] Taieb, Bontempi, Atiya & Sorjamaa (2012)

원문 파일: `참고논문/[13] A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:105`: 이전 예측값을 다음 입력으로 쓰는 다중 스텝 예측에서 오차가 전달될 수 있다는 설명.

논문 원문에 있는 핵심 문장:
> "sensitive to the accumulation of errors"

논문이 실제로 하는 주장:
- multi-step ahead forecasting은 one-step forecasting보다 어렵고, recursive strategy는 예측값을 다시 입력으로 쓰기 때문에 오차 누적에 민감하다.
- multiple-output 방식은 recursive error accumulation을 피할 수 있는 대안으로 논의된다.

우리 논문에서 참조한 부분:
- 우리 모델이 recursive multi-step 예측기라는 근거가 아니라, "recursive 방식에서는 작은 오차가 다음 시점으로 전달될 수 있다"는 비교 배경으로만 맞다.

해석 및 쉬운 설명:
- 이 논문은 시계열 예측 전략 문헌이다.
- 현재 원고의 모델이 전체 구간을 직접 출력하는 구조라면, [13]은 "우리가 피하려는 recursive 오차 누적"을 설명할 때만 적합하다.

적합성 판정:
- 조건부 적합. 현재 문장처럼 "이전 예측값을 다음 입력으로 쓰는 모델에서는"이라고 한정하면 유지 가능하다.

---

## [14] Lin et al. (2017)

원문 파일: `참고논문/[14] Focal loss for dense object detection.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:109`: 쉬운 예제가 손실을 지배하는 문제를 줄이기 위한 Focal Loss.
- `full_paper_draft_v3.md:251`: 어려운 예제에 학습 초점을 맞추는 Focal Loss의 원리.

논문 원문에 있는 핵심 문장:
> "focuses training on a sparse set of hard examples"

논문이 실제로 하는 주장:
- 객체 검출에서 쉬운 negative example이 손실을 지배하는 class imbalance 문제를 줄이기 위해 Focal Loss를 제안한다.
- 잘 분류된 쉬운 예제의 손실 기여를 낮추고, 어려운 예제의 학습 기여를 상대적으로 키운다.

우리 논문에서 참조한 부분:
- "어려운 예제에 더 초점을 둔다"는 손실 설계 아이디어의 원전으로 적합하다.
- 회귀 문제 적용은 [11]의 Focal-R과 함께 연결해야 한다.

해석 및 쉬운 설명:
- 이 논문은 원래 객체 검출 논문이다.
- 우리 논문에서는 Focal Loss 자체를 그대로 쓰는 것이 아니라, 어려운 샘플을 더 보게 하는 아이디어의 출처로 쓰는 것이 맞다.

적합성 판정:
- 적합. 단, 회귀 근거는 [11]과 함께 써야 한다.

---

## [15] Raissi, Perdikaris & Karniadakis (2019)

원문 파일: `참고논문/[15] Physics-informed neural networks.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:110`: PINN은 지배방정식이나 물리 법칙을 학습 과정에 반영한다는 설명.

논문 원문에 있는 핵심 문장:
> "respecting any given laws of physics"

논문이 실제로 하는 주장:
- PINN은 데이터 손실과 PDE residual 손실을 함께 써서 물리 법칙을 신경망 학습에 반영한다.
- 자동미분으로 미분 연산자를 계산하고, collocation point에서 방정식 residual을 작게 만든다.

우리 논문에서 참조한 부분:
- 물리 법칙을 직접 손실에 넣는 계열의 대표 선행연구로 사용했다.
- 우리 방법은 PDE residual을 쓰지 않으므로, 직접 방법론 근거가 아니라 대비군이다.

해석 및 쉬운 설명:
- PINN은 "방정식 자체를 학습 제약으로 넣는 방법"이다.
- 우리 방법은 방정식을 제약으로 넣는 대신, 민감도와 오차에 기반해 데이터 학습을 재가중한다.

적합성 판정:
- 적합.

---

## [16] Karniadakis et al. (2021)

원문 파일: `참고논문/[16] Physics-informed machine learning.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:110`: physics-informed learning의 넓은 배경.

논문 원문에 있는 핵심 문장:
> "enforcing the physical laws"

논문이 실제로 하는 주장:
- 순수 데이터 기반 모델은 물리적으로 일관되지 않을 수 있고, 물리 법칙과 데이터를 결합하는 방법이 필요할 수 있다.
- PINN/PIML은 PDE, 보존 법칙, 도메인 지식을 학습 과정에 넣는 넓은 계열이다.
- well-posed forward problem에서는 고전 수치해석기가 PINN보다 나은 경우가 있음을 명시한다.

우리 논문에서 참조한 부분:
- physics-informed 계열을 관련 연구로 위치시키는 데 적합하다.
- 본 논문 방법이 물리 법칙을 강제한다고 말하는 근거로 쓰면 안 된다.

해석 및 쉬운 설명:
- 이 논문은 "물리 지식을 넣는 신경망" 전체를 조망하는 리뷰다.
- 우리 논문은 이 방향과 다르게, 사전 민감도 지표와 사후 오차 지표로 학습 비중을 바꾼다.

적합성 판정:
- 적합.

---

## [17] Mao & Meng (2023)

원문 파일: `참고논문/[17] Physics-informed neural networks with residual-gradient-based adaptive sampling methods for solving partial differential equations with sharp solutions.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:111`: residual 또는 gradient가 큰 영역에 collocation point를 더 배치하는 적응형 샘플링 연구.

논문 원문에 있는 핵심 문장:
> "residual/gradient-based adaptive sampling methods"

논문이 실제로 하는 주장:
- sharp solution이 있는 PDE에서 PINN 성능은 residual point 분포에 영향을 받는다.
- PDE residual과 예측해의 gradient를 이용해 residual point를 적응적으로 추가하는 방법을 제안한다.

우리 논문에서 참조한 부분:
- "어려운 영역에 학습 포인트를 더 배치한다"는 넓은 문제의식에는 대응한다.
- 본 논문은 PINN collocation point가 아니라 supervised trajectory sample의 가중 추출을 다룬다.

해석 및 쉬운 설명:
- 이 논문은 PINN의 계산점 배치 문제다.
- 우리 방법과 닮은 점은 "어려운 영역을 더 자주 보게 한다"는 사고방식이고, 대상과 지표는 다르다.

적합성 판정:
- 조건부 적합. 유비 관계로만 사용해야 한다.

---

## [18] Zeng, Zhang & Zou (2022)

원문 파일: `참고논문/[18] Adaptive deep neural networks methods for high-dimensional partial differential equations.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:111`: residual이 큰 영역에 sampling point를 더 두는 적응형 학습 전략.

논문 원문에 있는 핵심 문장:
> "more sampling points should be put in those subdomains"

논문이 실제로 하는 주장:
- 고차원 PDE용 DNN에서 adaptive loss, adaptive activation, adaptive sampling을 제안한다.
- 지역 residual error가 큰 하위 영역에 sampling point를 더 배치한다.

우리 논문에서 참조한 부분:
- 샘플링 분포를 문제 난이도에 맞춰 조정한다는 관련 연구 배경에는 맞다.

해석 및 쉬운 설명:
- 이 논문도 PDE 풀이용 DNN 문헌이다.
- 우리 논문은 PDE residual 대신 FTLE와 baseline error를 기준으로 학습 샘플을 다시 뽑는다.

적합성 판정:
- 조건부 적합. 직접 선행방법이 아니라 적응형 샘플링의 유비 근거다.

---

## [19] Greydanus, Dzamba & Yosinski (2019)

원문 파일: `참고논문/[19] Hamiltonian Neural Networks.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:112`: Hamiltonian Neural Network가 에너지 보존 구조를 신경망에 반영하는 관련 연구라는 설명.

논문 원문에 있는 핵심 문장:
> "learns to exactly conserve a quantity"

논문이 실제로 하는 주장:
- Hamiltonian mechanics에서 영감을 받아, 신경망이 Hamiltonian을 학습하고 보존량을 반영하도록 구성한다.
- 일반 신경망은 물리 법칙을 직접 학습하지 못해 장기 예측에서 drift가 생길 수 있다.
- 마찰 등 비보존 효과는 별도 모델링이 필요하다는 한계도 있다.

우리 논문에서 참조한 부분:
- 구조보존 신경망 계열의 대표 예로 적합하다.
- 본 논문 모델이 에너지 보존 구조를 갖는다는 근거로 쓰면 안 된다.

해석 및 쉬운 설명:
- HNN은 모델 구조 자체에 보존 법칙을 넣는 접근이다.
- 우리 논문은 구조보존 대신 꼬리 오차 완화를 위한 학습 재가중을 택한다.

적합성 판정:
- 적합.

---

## [20] Jin et al. (2020)

원문 파일: `참고논문/[20] SympNets - Intrinsic structure-preserving symplectic networks for identifying Hamiltonian systems.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:112`: SympNet이 symplectic 구조를 신경망에 반영하는 관련 연구라는 설명.

논문 원문에 있는 핵심 문장:
> "phase flow of Hamiltonian systems is a symplectic map"

논문이 실제로 하는 주장:
- Hamiltonian system의 phase flow는 symplectic map이라는 구조를 갖는다.
- SympNet은 데이터를 통해 Hamiltonian system의 symplectic map을 학습하도록 설계된 구조보존 네트워크다.
- learned map이 symplectic하지 않으면 장기 적분에서 Hamiltonian 보존이 깨질 수 있다고 설명한다.

우리 논문에서 참조한 부분:
- 구조보존 신경망 관련 연구의 예시로 적합하다.
- 본 논문 방법이 symplectic 구조를 보존한다는 근거는 아니다.

해석 및 쉬운 설명:
- SympNet은 "물리 구조를 네트워크 구조에 넣는 방법"이다.
- 우리 방법은 구조보존 네트워크가 아니라 데이터 기반 재가중 학습이다.

적합성 판정:
- 적합.

---

## [21] Shadden, Lekien & Marsden (2005)

원문 파일: `참고논문/[21] Definition and properties of Lagrangian coherent structures from finite-time Lyapunov exponents.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:142-145`: FTLE 정의와 유한 시간 민감도 설명.
- `full_paper_draft_v3.md:203-206`: FTLE가 baseline 모델의 사후 오차가 아니라 입력 조건의 민감도를 나타내는 사전 지표라는 설명.

논문 원문에 있는 핵심 문장:
> "FTLE is a finite time average of the maximum expansion"

논문이 실제로 하는 주장:
- FTLE는 유한 시간 동안의 최대 팽창률 평균으로, finite-time flow에서 입자 분리와 LCS ridge를 해석하는 데 쓰인다.
- 전통적 Lyapunov exponent는 무한 시간 극한이지만, FTLE는 특정 시간 구간의 혼합 구조와 분리 특성을 보여준다.

우리 논문에서 참조한 부분:
- FTLE를 유한 시간 민감도 지표로 사용하는 근거에 적합하다.
- 본 논문의 FTLE 구현 세부, 특히 음수/작은 값을 어떻게 처리하는지는 [21]만으로 정당화하면 안 된다.

해석 및 쉬운 설명:
- 이 논문은 "FTLE가 어떤 시간 구간에서 얼마나 크게 벌어지는지를 보는 지표"라는 근거다.
- 우리 논문에서 FTLE를 샘플링 지표로 쓰는 것은 이 정의를 응용한 것이다.

적합성 판정:
- 적합. 단, 구현 관례는 코드와 실험 설정으로 별도 설명해야 한다.

---

## [22] Lorenz (1963)

원문 파일: `참고논문/[22] Lorenz - Deterministic nonperiodic flow.pdf`

본문 사용 위치:
- `full_paper_draft_v3.md:168-170`: 로렌츠 시스템이 결정론적 비주기성과 초기 조건 민감성을 보이는 대표 카오스 예제라는 설명.
- `full_paper_draft_v3.md:323`: 보조 벤치마크로 로렌츠 시스템을 사용하는 근거.

논문 원문에 있는 핵심 문장:
> "slightly differing initial states can evolve into considerably different states"

논문이 실제로 하는 주장:
- 강제 소산 유체 흐름을 단순화한 결정론적 비선형 ODE 시스템에서 비주기적 해가 나타날 수 있다.
- 아주 작은 초기 상태 차이가 시간이 지나며 크게 다른 상태로 발전할 수 있어 장기 순간 상태 예측이 어려워진다.

우리 논문에서 참조한 부분:
- 로렌츠 시스템을 카오스 동역학의 표준 보조 벤치마크로 쓰는 근거에 적합하다.

해석 및 쉬운 설명:
- 이 논문은 "결정론적 방정식이어도 장기 예측이 어려운 비주기적 거동이 나타난다"는 고전 근거다.
- 로렌츠 결과를 MBD 일반화 근거로 확장하면 안 된다.

적합성 판정:
- 적합.

---

# 삭제 전 보고 후보

아래 항목은 지금 즉시 참고문헌에서 빼기보다, 본문 표현을 약화하거나 인용 위치를 조정할지 판단해야 하는 후보로 남긴다.

1. [1] `full_paper_draft_v3.md:86`
   - 현재 문장: 디지털 트윈이나 제어 보조 모델에서 드문 대규모 오차가 평균 오차보다 중요한 위험 양상일 수 있다.
   - 문제: [1]은 디지털 트윈 모델링 배경과 실시간 예측/제어 연결은 뒷받침하지만, 카오스 꼬리 오차 위험을 직접 다루지는 않는다.
   - 처리안: [1]은 디지털 트윈 배경으로 남기고, 드문 큰 응답/극단 사건 근거는 [10] 중심으로 약화하는 편이 더 안전하다.

2. [6] `full_paper_draft_v3.md:78-79`, `96-97`
   - 문제: AI surrogate의 계산비용 절감 배경에는 맞지만, 일반적인 고정확도 또는 기존 ROM 대체를 강하게 주장하면 원문 범위를 넘을 수 있다.
   - 처리안: "계산 부담을 줄이는 대안으로 연구된다" 수준으로 유지한다.

3. [13] `full_paper_draft_v3.md:105`
   - 문제: [13]은 recursive multi-step forecasting의 오차 누적 문헌이다. 현재 원고 모델이 recursive 구조가 아니라면 직접 배경으로는 좁게 써야 한다.
   - 처리안: "이전 예측값을 다음 입력으로 쓰는 모델에서는"이라는 한정 문구를 유지한다.

4. [17], [18] `full_paper_draft_v3.md:111`
   - 문제: 두 논문은 PINN/PDE collocation point의 적응형 배치 문헌이다. 본 논문은 supervised trajectory sample 재가중이므로 방법론 대상이 다르다.
   - 처리안: "문제의식 일부를 공유한다" 정도의 유비로만 유지한다.

5. [21] `full_paper_draft_v3.md:145`, `203-206`
   - 문제: FTLE 정의 근거로는 강하지만, 본 논문의 FTLE clipping 또는 정규화 같은 구현 관례는 [21]에서 직접 나온 것이 아니다.
   - 처리안: 구현 관례는 코드/실험 설정으로 별도 서술하고, [21]은 FTLE 정의와 유한 시간 민감도 근거로만 쓴다.

