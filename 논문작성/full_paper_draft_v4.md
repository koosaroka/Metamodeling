# 카오스 동역학 메타모델의 꼬리 오차 완화를 위한 FTLE-오차 결합 재가중 학습 프레임워크

## FTLE-Error Reweighted Learning for Tail-Error Mitigation in Chaotic Dynamics Metamodels

---

## 초록

심층신경망(deep neural network, DNN) 기반 메타모델은 시스템의 시간 응답을 빠르게 예측할 수 있어 디지털 트윈, 실시간 설계 탐색, 제어 보조 모델에 활용될 수 있다.
그러나 카오스 동역학처럼 초기 조건과 매개변수 변화에 민감한 시스템에서는 평균 오차가 낮은 모델이라도 일부 조건에서 큰 응답 오차를 낼 수 있다.
이러한 꼬리 오차는 전체 데이터에서 차지하는 비중이 작기 때문에 표준 학습과 균등 샘플링만으로는 충분히 반영되지 않을 수 있다.

이를 위해 사전 학습된 모델의 예측 오차와 유한 시간 리야프노프 지수(finite-time Lyapunov exponent, FTLE)를 결합한 재가중 학습 프레임워크를 제안한다.
먼저 표준 MSE로 baseline 메타모델을 학습하고, 해당 모델의 샘플별 오차와 FTLE를 이용해 학습 샘플링 확률을 재분배한다.
이후 예측 구간 후반부의 오차를 강조하는 시간 가중 손실과 잔차 크기에 따른 Focal 가중을 적용하여 고오차 샘플의 손실 기여도를 조정한다.

제안 프레임워크는 모델 구조를 변경하지 않고 학습 분포와 손실 함수만 조정한다.
또한 운동방정식 잔차나 문제별 물리 제약을 손실 함수에 직접 포함하지 않으므로, 입출력 시간 응답 데이터가 정의된 회귀형 동역학 메타모델에 데이터 기반 재가중 절차로 적용할 수 있다.
이중 진자와 로렌츠 시스템을 통해 평균 오차, 상위 분위 오차, 최대 오차, 임계값 기반 고오차 비율 등 오차 분포 지표의 변화를 평가하였다.
실험 결과는 제안한 접근을 모든 샘플의 균일한 개선이 아니라, 고오차 영역의 학습 비중을 조정하는 재가중 전략으로 해석해야 함을 시사한다.

**주요어**: 카오스 동역학, 메타모델링, 유한 시간 리야프노프 지수, 불균형 회귀, 중요도 샘플링, 디지털 트윈

---

## Abstract

Deep neural network-based metamodels can rapidly predict dynamic responses, but chaotic systems may still produce large trajectory errors for a small subset of sensitive parameter conditions even when the mean error is low.
This study proposes an FTLE-error reweighted learning framework for reducing such tail errors in chaotic dynamics metamodels.
A baseline model is first trained with uniform sampling and standard MSE.
Its sample-wise prediction errors are then combined with finite-time Lyapunov exponent (FTLE) values computed from simulated trajectories to redistribute the sampling probabilities for fine-tuning.
The fine-tuning stage also applies a time-weighted trajectory loss and a residual-based focal weighting term to increase the contribution of late-stage and high-error responses.
The framework changes only the training distribution and loss weighting, without modifying the network architecture or directly imposing equation-of-motion residuals.
The method is evaluated on point-mass double-pendulum and Lorenz benchmarks using mean error, upper-quantile errors, maximum error, and threshold-based high-error ratios.
The results show that the method should be interpreted as a tail-oriented reweighting strategy rather than a uniformly better predictor for all samples.

**Keywords**: Chaotic dynamics, digital twin, finite-time Lyapunov exponent, imbalanced regression, importance sampling, metamodeling

---

## 1. 서론

### 1.1 연구 배경

동역학 시스템의 동적 응답을 실시간으로 시뮬레이션 하는 문제는 디지털 트윈, HILS(Hardware-in-the-Loop Simulation), 실시간 제어 및 시뮬레이션, 설계 최적화에서 주요 기술 요구로 다루어지고 있다 [1],[2].
전통적으로 이러한 응답은 라그랑주 역학, 뉴턴-오일러 공식, 또는 동역학 정식화에 기반한 미분방정식을 수치 적분하여 구한다 [2].
이 접근은 물리적으로 해석 가능하고 신뢰도가 높지만, 시스템 자유도와 비선형성이 증가할수록 반복 계산 비용이 커진다.
특히 유한요소 기반 모델에서는 입력 조건이 바뀔 때마다 질량, 강성, 외력 관련 행렬을 다시 구성하고 해를 반복적으로 계산해야 하므로, 엄격한 실시간 응답을 요구하는 상황에서는 계산 병목이 발생할 수 있다 [3],[4].
이러한 계산 부담을 낮추기 위해 차수축소모델(reduced-order model, ROM)이 사용되어 왔다.
ROM은 고차원 모델의 자유도를 줄여 계산 속도를 높일 수 있지만, 실시간 해석 환경에서는 초기 조건, 경계 조건 등 다양한 조건들이 가정에 의존하여 정확한 실시간 응답 예측에 한계가 있다 [4].
이 때문에 입력 조건에서 시간 응답을 직접 추정하는 데이터 기반 메타 모델이 함께 연구되어 왔다 [3],[4].
메타모델은 인공 신경망을 통해 오프라인 단계에서 데이터를 학습한 뒤, 온라인 단계에서는 입력 변수에 대한 동적 응답을 순전파만으로 산출할 수 있다 [3],[4],[5],[6].
이 특성 때문에 메타모델은 디지털 트윈의 빠른 응답 모델과 설계 변수 탐색에 활용될 수 있다 [1],[5],[6].

이러한 빠른 응답 모델은 단순한 계산 가속 수단에 그치지 않고, 디지털 트윈에서 해석 결과를 설계·운영 의사결정에 연결하는 구성 요소로 사용된다.
공학 설계 최적화에서도 반복 해석이나 시뮬레이션 평가의 계산 비용을 줄이기 위해 surrogate-based optimization이 활용되어 왔다 [7].
그러나 메타모델의 평균 정확도가 높다는 사실만으로 모든 운용 조건에서 충분한 예측 품질이 확보된다고 말할 수는 없다.
카오스 시스템의 경우 초기 조건이나 매개변수의 작은 차이가 유한 시간 안에 큰 응답 차이로 증폭될 수 있다 [8],[9].
따라서 카오스 시스템의 메타모델은 전체 평균 오차가 낮더라도 일부 민감한 조건에서 큰 오차를 낼 수 있다.

디지털 트윈이나 제어 보조 모델에서는 이러한 드문 대규모 오차가 평균 오차보다 더 중요한 위험 양상으로 작용할 수 있다 [1],[10].
표준 신경망 학습은 미니배치 전체의 평균 손실을 줄이는 방향으로 최적화된다.
이때 안정적이고 쉽게 근사되는 조건이 학습 데이터의 대부분을 차지하면, 드물게 나타나는 고오차 조건은 학습 과정에서 상대적으로 약하게 반영될 수 있다.
복잡한 동역학계에서는 드물게 발생하는 큰 응답이나 극단 사건이 전체 시스템 거동을 해석하는 데 중요한 정보를 제공할 수 있다 [10].
따라서 카오스 동역학 메타모델에서도 평균 오차에 가려지는 고오차 조건을 별도로 식별하고 학습에 반영할 필요가 있다.

### 1.2 관련 연구

인공신경망 기반 메타모델은 복잡한 시스템의 동적 응답을 빠르게 추정하기 위한 방법으로 연구되어 왔다 [3],[4],[5],[6].
기존 연구들은 수치해석으로 생성한 학습 데이터를 이용해 설계 변수, 초기 조건, 외력 조건을 변위, 속도, 가속도 등의 시간 응답으로 매핑하는 신경망을 구성하였다 [5],[6].
이러한 접근은 온라인 단계에서 지배방정식을 반복적으로 풀지 않고도 응답을 추정할 수 있다는 장점이 있으며, 디지털 트윈과 실시간 해석 응용에서 계산 비용을 줄이는 방향으로 발전해 왔다.
메타모델의 기본 목적도 고비용 수치해석 모델을 대체하거나 보조할 수 있는 빠른 입력-응답 근사 모델을 구성하는 데 있다.
이 과정에서 학습 데이터의 구성과 오차 보정도 중요한 문제로 다루어져 왔다.
예를 들어 소규모 샘플 데이터를 이용한 메타모델 연구에서는 제한된 학습 데이터로 모델을 구성한 뒤, 검증 데이터에서 상대적으로 큰 오차를 보이는 outlier 조건에 대해 별도의 오차 보정 절차를 적용하였다 [4].
이는 메타모델의 오차가 입력 공간 전반에서 균일하지 않을 수 있음을 시사한다.
이러한 오차 불균일성은 카오스 동역학 시스템의 메타 모델을 생성할 때 더 중요한 문제가 될 수 있다.
카오스 동역학 시스템에서는 초기 조건이나 모델 근사의 작은 차이가 시간이 지나며 커질 수 있으므로 [8],[9], 동일한 예측 구간 안에서도 입력 조건과 시간 위치에 따라 메타모델의 예측 난이도가 크게 달라질 수 있다.
연속형 회귀 문제에서는 관심 있는 목표값 구간의 표본이 부족하거나 희소 영역이 전체 평균 손실에서 충분히 반영되지 않을 때, 모델이 다수 영역의 평균 성능에 치우칠 수 있다는 점이 논의되어 왔다 [11],[12].
이러한 특성 때문에 이전 예측값을 다음 단계 입력으로 사용하는 시계열 예측 모델을 활용하는 메타모델에서는 작은 예측 오차가 이후 시점으로 전달되며 더 크게 나타날 수 있다 [13].
따라서 카오스 동역학 메타모델에서는 주로 사용되는 평가 지표인 평균 정확도뿐 아니라, 일부 조건에서 크게 나타나는 오차도 고려하여 학습하여야 한다.
이 문제의식은 연속형 회귀의 불균형, Focal Loss [14], 물리정보 신경망의 적응형 샘플링 연구와 부분적으로 연결된다.
Focal Loss는 객체 검출에서 쉬운 예제가 손실을 지배하는 문제를 줄이기 위해 제안되었다.
물리정보 신경망(physics-informed neural network, PINN)은 지배방정식이나 물리 법칙을 손실 함수와 학습 과정에 반영하는 방식이며 [15],[16], PINN의 적응형 샘플링 연구는 잔차나 해의 기울기가 큰 영역에 collocation point를 더 배치한다는 점에서 본 논문의 접근과 유사하다 [17],[18].
한편, 모델 구조 차원에서 물리적 특성을 반영하려는 접근도 있다.
Hamiltonian Neural Network [19]와 SympNet [20] 등 구조보존 신경망은 에너지 보존 또는 symplectic 구조를 모델 구조에 반영하는 접근이다.
반면 본 논문은 물리 잔차를 직접 계산하거나 모델 구조를 보존형으로 설계하지 않고, 일반적인 심층 신경망을 사용하여 학습 비중을 조정하는 방법을 제시한다.

### 1.3 연구 기여

본 논문은 동역학 메타모델에서 평균 성능 뒤에 가려질 수 있는 고오차 조건을 별도의 분석 대상으로 다룬다.
이를 위해 평균 오차와 함께 상위 분위 오차, 최대 오차 등의 지표를 도입하여 제안하는 재가중 학습이 오차 분포의 어느 영역을 변화시키는지 평가한다.
또한 이미 생성된 시간 응답 데이터에서 추가 데이터나 생성이나 모델 구조 변경, 손실 함수를 문제에 특성화 하는 등의 방법을 사용하지 않고, baseline 메타모델의 예측 오차와 FTLE를 결합하여 파인튜닝 단계의 샘플링 확률을 조정하고, 시간 가중 손실과 잔차 기반 Focal 가중을 통해 높은 오차를 보이는 구간의 학습 기여도를 높인다.
제안된 방법은 이중 진자와 로렌츠 시스템에서 평가하며, 네트워크 구조를 고정한 상태로 학습 분포와 손실 가중만 바꾸었을 때 평균 오차, 상위 분위 오차, 극단 오차가 어떻게 달라지는지 비교한다.

본 논문의 구성은 다음과 같다.
2장에서는 리야프노프 지수, FTLE, 대상 실험 시스템의 이론적 배경을 소개한다.
3장에서는 제안하는 학습 방법을 기술한다.
4장에서는 실험 조건과 평가 지표를 정의하고, 5장에서 실험 결과를 분석한다.
6장에서 결론과 한계를 정리한다.

---

## 2. 이론적 배경

### 2.1 리야프노프 지수와 유한 시간 리야프노프 지수(FTLE)

동역학 시스템에서 카오스 거동의 핵심 특성은 초기 조건에 대한 민감성이다.
이를 정량적으로 측정하는 대표적인 지표가 리야프노프 지수(Lyapunov exponent)이다.
리야프노프 지수는 인접한 두 궤적이 시간에 따라 지수적으로 멀어지는 속도를 나타낸다.
양의 리야프노프 지수를 가지는 시스템은 카오스 거동을 보이며, 그 값이 클수록 초기 조건에 더 민감하게 반응한다.

Wolf 등[8]은 시계열 데이터로부터 리야프노프 지수를 추정하는 알고리즘을 제안하여, 실험 데이터에서도 카오스 여부를 판정할 수 있는 방법을 제시하였다.
그러나 전통적인 리야프노프 지수는 무한 시간 극한에서 정의되므로, 유한한 시뮬레이션 구간에서의 국소적 민감도를 나타내기에는 적합하지 않다.

이러한 한계를 보완하기 위해 유한 시간 리야프노프 지수(finite-time Lyapunov exponent, FTLE)가 사용된다 [21].
FTLE는 유한한 시간 구간에서 인접한 두 초기조건의 해가 얼마나 빠르게 벌어지는지를 나타내는 지표이다.
여기서는 기준 초기 상태 x₀와 여기에 작은 섭동 δx₀를 더한 상태를 각각 적분하고, 시간 T 후의 분리 정도를 이용해 FTLE를 계산한다.
값이 클수록 해당 조건에서 작은 초기 차이가 큰 응답 차이로 확대될 가능성이 크며, FTLE는 다음과 같이 정의된다 [21].

λ_FTLE = (1/T) · ln(max(1.0, √λ_max))  (1)

여기서 λ_max는 유한 시간 구간에서 섭동의 최대 성장 방향에 대응하는 값이며, max(1.0, ·) 항은 수치적으로 수축하는 조건에서 음의 값을 만들지 않도록 적용한 하한 처리이다.
FTLE가 큰 조건은 예측 구간 안에서 작은 초기 차이가 큰 응답 차이로 확대되는 영역을 의미하며, 본 논문에서는 이를 메타모델이 상대적으로 근사하기 어려운 조건을 나타내는 지표로 사용한다.

### 2.2 이중 진자

이중 진자는 두 강체 링크가 직렬 연결된 2자유도 보존계로, 카오스 동역학의 대표적인 벤치마크 시스템이다 [9].
구조가 간단하면서도 초기 조건과 매개변수에 따라 규칙적 운동에서 카오스 운동까지 다양한 거동을 나타낸다 [9].
Shinbrot 등 [9]은 이중 진자의 초기 조건 민감성을 실험 및 수치해석으로 확인하고, 실험 조건에 따라 양의 리야프노프 지수가 관찰됨을 보였다.
이러한 특성은 매개변수 공간에서 안정 영역과 카오스 영역이 함께 존재하는 구조를 만들며, 이러한 특성 때문에 균등 격자 기반 데이터에서는 국소적인 카오스 조건이 상대적으로 희소하게 포함될 수 있으며, 이는 메타모델 학습에서 일부 고오차 조건의 학습 부족으로 이어질 수 있다.

입력 범위와 학습 및 평가 조건은 4장에서 기술한다.
데이터 생성에 사용한 점 질량 이중 진자의 운동방정식은 다음과 같다.
여기서 L₁과 L₂는 각 링크의 길이, m₁과 m₂는 각 질점의 질량, θ₁과 θ₂는 일반화 좌표, ω₁과 ω₂는 각속도를 의미한다.
g는 중력가속도이며, δ는 두 링크 각도의 차이인 θ₂ − θ₁로 정의한다.

dω₁/dt = [m₂g sin(θ₂)cos(δ) − m₂ sin(δ)(L₁ω₁²cos(δ) + L₂ω₂²) − (m₁+m₂)g sin(θ₁)] / [L₁(m₁ + m₂ sin²(δ))]  (2)

dω₂/dt = [(m₁+m₂)(L₁ω₁²sin(δ) − g sin(θ₂) + g sin(θ₁)cos(δ)) + m₂L₂ω₂²sin(δ)cos(δ)] / [L₂(m₁ + m₂ sin²(δ))]  (3)

### 2.3 로렌츠(Lorenz) 시스템

로렌츠 시스템은 대류 운동을 단순화한 3차원 비선형 상미분방정식으로 제안되었으며, 결정론적 방정식에서도 비주기적이고 초기 조건에 민감한 거동이 나타날 수 있음을 보인 대표적 카오스 예제이다 [22].
이 시스템은 세 개의 상태 변수만으로 구성되지만, 매개변수 조건에 따라 규칙적 거동과 비주기적 거동이 함께 나타날 수 있다.
따라서 로렌츠 시스템은 구조가 비교적 단순하면서도 카오스 동역학의 초기 조건 민감성과 예측 난이도를 검토하기에 적합한 표준 비선형 상미분방정식(ordinary differential equation, ODE)으로 사용된다 [22].
로렌츠 시스템의 지배방정식은 다음과 같다.
여기서 x, y, z는 로렌츠 시스템의 상태 변수이고, σ, ρ, β_L는 각각 Prandtl 수, Rayleigh 수, 기하 계수에 해당한다.

dx/dt = σ(y − x)
dy/dt = x(ρ − z) − y
dz/dt = xy − β_L z  (4)

이 값들의 조합에 따라 상태 궤적의 안정성과 분리 양상이 달라진다.
구체적인 입력 범위와 학습·평가 조건은 4.1.2절에서 정의한다.

---

## 3. 제안 방법

이 절에서는 고오차 조건의 학습 비중을 높이기 위한 재가중 학습 프레임워크를 설명한다.
사용한 메타모델은 설계 변수 등을 입력으로 받아 해당 조건에서의 전체 시간 응답을 한 번에 출력하는 심층신경망 기반 메타모델이다.
학습 샘플 i는 입력 조건 z_i와 시간 응답 Y_i로 구성되며, 재가중 절차는 이 샘플 단위의 추출 확률과 손실 함수를 조정한다.

먼저, 표준 MSE와 균등 샘플링을 사용하는 일반적인 메타모델인 baseline 모델을 학습한다.
이 단계에서는 샘플링 분포나 손실 함수에 어떠한 조정도 가하지 않으며, 모든 학습 데이터가 동일한 확률과 동일한 가중치로 학습에 참여한다.
이후 baseline 모델의 샘플별 예측 오차와 각 조건에서 계산한 FTLE를 이용하여 학습 샘플의 추출 가중치를 다시 정하고, 예측 구간 후반부의 오차가 더 크게 반영되도록 손실 함수를 조정한다.
마지막으로 잔차가 큰 샘플의 손실 기여도를 추가로 높여 최종 모델을 학습한다.
전체 학습 파이프라인은 Fig. 1에 정리하였다.

![Reweighted Learning Framework](./fig1_reweighted_learning_framework.svg)

Fig. 1. Overall pipeline of the proposed reweighted learning framework, consisting of baseline model training, error-FTLE-based sample weighting, time-weighted loss, and residual-based focal weighting.

FTLE는 추론 과정에서 매번 계산하는 값이 아니라, 오프라인 데이터 준비 단계에서 각 샘플의 동역학적 민감도를 나타내기 위해 미리 계산한 값이다.
샘플 추출 가중치, 시간 가중 손실, 잔차 크기 기반 가중의 구체적 형태는 이하 절에서 순서대로 정의한다.

### 3.1 오차와 FTLE를 이용한 샘플 추출 가중치

균등 샘플링에서는 전체 데이터에서 수가 적은 고오차 조건이나 카오스 조건이 학습 과정에 충분히 반영되지 않을 수 있다 [11],[12].
이 문제를 줄이기 위해 각 학습 샘플에 대한 추출 가중치를 정의하고, 후속 학습에서 이 가중치에 따라 샘플이 선택되도록 하였다.

여기서 FTLE는 baseline 모델의 성능에서 얻어지는 사후 오차 지표가 아니라, 각 입력 조건에서 실제 동역학 응답이 얼마나 민감하게 분리되는지를 나타내는 사전 지표이다 [21].
FTLE의 역할은 baseline 오차를 대체하는 것이 아니라, 오차 기반 샘플링이 간과할 수 있는 동역학적으로 불안정한 조건을 학습 분포에 추가로 반영하는 데 있다.

가중치 계산은 baseline 모델에서 출발한다.
baseline 모델을 전체 학습 데이터에 적용하여 각 샘플의 예측 오차 e_i를 구한다.
이 오차는 현재 모델이 충분히 근사하지 못한 조건을 나타내지만, 그대로 사용하면 일부 극단값이 샘플 추출 확률을 지나치게 크게 만들 수 있다.
이를 피하기 위해 오차는 99백분위수에서 한 번 절단한 뒤 사용한다.
이후 절단된 오차와 FTLE는 단위와 값의 범위가 서로 다르므로, 절단된 오차는 최대값으로 나누고 FTLE는 전체 샘플의 최대 FTLE 값으로 나누어 정규화하였다.
이렇게 얻은 정규화 오차와 정규화 FTLE를 각각 ẽ_i와 λ̃_i로 두었다.

다음 단계에서는 정규화된 오차와 정규화된 FTLE를 결합하여 가중치를 만든다.

오차 항은 ẽ_i^α로 두어 baseline에서 큰 오차를 보인 샘플의 비중을 높이고, FTLE는 1 + βλ̃_i 형태의 보정항으로 곱해 동역학적으로 민감한 조건의 추출 확률을 추가로 높였다.
계산된 가중치는 학습 샘플 추출기의 상대 가중치로 사용된다.

w_raw,i = ẽ_i^α × (1.0 + β · λ̃_i)  (5)

여기서 α와 β를 조절하여 baseline 오차와 FTLE의 반영 정도를 조절한다.
이때 학습 데이터의 개수나 에포크당 추출 횟수는 바뀌지 않고, 각 샘플이 선택될 상대적 확률만 바뀐다.
본 논문의 두 벤치마크는 모두 식 (5)를 사용하여 baseline 오차와 FTLE를 결합하고, 이를 샘플 추출 확률 조정에 사용한다.
벤치마크별 차이는 가중치 결합 방식이 아니라 batch size, 시간 가중 계수, 최대 epoch 등 세부 학습 조건에 두었다.
이러한 세부 설정은 4.3절의 학습 조건에서 함께 제시한다.

이처럼 두 지표를 함께 사용하면 이미 큰 오차를 보인 샘플뿐 아니라, 동역학적으로 민감한 조건도 후속 학습에 더 자주 포함시킬 수 있다.

### 3.2 시간 가중 손실

카오스 시스템에서는 초기 조건이나 모델 근사의 작은 차이가 시간이 지나며 커질 수 있으므로 [8],[9], 동일한 예측 구간 안에서도 후반부 응답에서 오차가 더 두드러질 수 있다.
사용한 모델은 전체 시간 응답을 한 번에 출력하지만, 손실을 단순 평균하면 이러한 후반부 오차가 전체 시점의 평균 안에서 약하게 반영될 수 있다.
이를 보완하기 위해 예측 구간의 일정 비율이 지난 뒤에는 손실 가중치가 점진적으로 증가하도록 시간 가중 함수를 정의하였다.

w_t(t) = 1 + (η_t − 1)S(t)  (6)

여기서 S(t)는 예측 구간의 상대 시간 위치를 기준으로 r_th 이후 0에서 1까지 증가하는 3차 보간 함수이다.
r_th는 시간 가중이 시작되는 위치, η_t는 예측 구간 후반부의 오차 항에 곱해지는 최대 배율을 의미한다.
예측 구간의 전반부에는 모든 시점의 오차를 동일하게 반영하고, 후반부로 갈수록 손실 기여도가 점진적으로 커지도록 시간 가중을 정의하였다.
이를 통해 시간에 따라 오차가 누적되거나 발산이 두드러지는 구간을 학습 과정에서 더 크게 반영한다.

### 3.3 Focal loss 기반 오차 가중

표준 MSE도 잔차를 제곱하므로, 개별 샘플 수준에서는 큰 잔차가 작은 잔차보다 더 큰 손실을 만든다.
그러나 미니배치 손실은 여러 샘플의 손실을 평균한 값이므로, 저오차 샘플이 데이터의 대부분을 차지하면 이들의 작은 손실이 누적되어 드문 고오차 샘플의 상대적 기여도를 희석할 수 있다.
불균형 회귀 연구에서도 연속형 목표값 문제에서 관심 영역의 표본이 부족하면 해당 영역의 예측 성능이 저하될 수 있음이 논의되었다 [11],[12].
이러한 평균화 효과를 줄이기 위해, 평균 손실 안에서 고오차 잔차가 차지하는 상대적 비중을 Focal 가중으로 추가 조정하였다.

Focal Loss는 원래 객체 검출에서 쉬운 예제가 전체 손실을 지배하는 문제를 줄이고, 어려운 예제에 학습 초점을 맞추기 위해 제안되었다 [14].
또한 Yang의 연구 [11]에서는 Focal Loss의 아이디어를 연속형 회귀 문제에 맞게 확장한 Focal-R 손실을 제시하고, 절대 오차 크기에 따라 손실 스케일을 조정하는 오차 인지 재가중 방식을 사용하였다.
본 연구에서는 하나의 연속 목표값을 예측하는 일반 회귀와 달리, 여러 좌표와 시간 구간에서 발생하는 잔차 분포를 함께 다룬다.
이 점을 고려하여 Focal-R 수식을 그대로 적용하기보다, 큰 잔차를 보이는 좌표와 시점이 평균 MSE에서 희석되지 않도록 MSE 항에 잔차 크기 기반 가중을 곱하는 형태로 사용한다.

w_focal = (|e| + ε)^γ  (7)

여기서 e는 좌표와 시점별 예측 잔차이며, ε = 10⁻³, γ = 0.5이다.
이 가중을 적용하면 최종 잔차 항은 대략 |e|^(2+γ)에 비례한다.
잔차가 작은 샘플의 손실 기여도는 낮아지고, 잔차가 큰 샘플은 표준 MSE보다 더 큰 기울기 기여도를 갖는다.

이 가중 방식은 좌표와 시점별 잔차 크기에 따라 손실 항의 상대적 비중을 조정한다.
그 결과 시간 응답 전체의 평균 손실 안에서 큰 잔차를 보이는 구간이 더 크게 반영된다.

### 3.4 전체 손실 함수

위의 시간 가중과 잔차 크기 기반 가중은 서로 독립적인 손실 함수를 추가하는 방식이 아니라, 표준 MSE 항의 각 시점 및 잔차 항에 곱해지는 가중 항으로 사용된다.
두 가중 항을 동시에 적용하면 최종 손실 함수는 다음과 같다.

L_total = E[w_focal · e² · w_t(t)]  (8)

여기서 E[·]는 미니배치 안의 샘플, 출력 좌표, 시간 시점에 대한 평균 연산을 의미한다.
최종 손실은 표준 평균제곱오차 항 e²에 시간 가중과 잔차 크기 기반 가중을 곱한 weighted MSE 형태이다.
따라서 제안 방법은 baseline 오차와 FTLE를 샘플링 분포 조정의 기준으로 활용하고, 시간 가중과 잔차 기반 Focal 가중을 통해 손실 항 내부의 상대적 비중을 조정한다.
이 절차는 네트워크 구조나 표현 용량을 변경하지 않으며, 대상 시스템의 운동방정식 잔차나 기구학적 제약을 손실 함수에 별도로 추가하지 않는다.
즉, 특정 물리식을 직접 강제하는 방식이 아니라, 고오차 조건과 후반부 오차 구간이 최적화 과정에 더 크게 반영되도록 학습 분포와 손실 스케일을 재배치하는 데이터 기반 재가중 절차이다.
따라서 제안 방법은 특정 운동방정식이나 기구학적 제약식에 직접 종속되지 않으며, 시간 응답 데이터가 정의된 다양한 회귀형 동역학 메타모델에 적용할 수 있다.

## 4. 실험

### 4.1 대상 시스템별 실험 조건

#### 4.1.1 이중 진자

대상 실험 시스템은 2.2절에 제시한 점 질량 이중 진자이다 [9].
2.2절의 운동방정식을 사용하여 학습을 위한 데이터를 생성하였다.

입력 변수는 링크 길이 L₁, L₂, 질량 m₁, m₂, 초기 각속도 ω₁,₀, ω₂,₀의 6개 변수이다.
초기 각도는 θ₁,₀ = θ₂,₀ = 1.6 rad로 고정하고, 시스템 매개변수와 초기 각속도 변화가 고오차 조건 형성에 미치는 영향을 비교하였다.
이 값은 하향 평형점 주변의 작은 진폭 운동을 피하고, 링크 길이, 질량, 초기 각속도 변화에 따라 큰 진폭 비선형 응답이 나타날 수 있도록 설정한 것이다.
이중 진자의 고정 조건과 입력 설계 변수 범위는 Table 1과 같다.

Table 1. Fixed conditions and input design variables for the double-pendulum

|      Category      | Variable (unit) | Value or range | Training grid points | Test grid points |
| :----------------: | :-------------: | :------------: | :------------------: | :--------------: |
|  Fixed condition  |    g (m/s²)    |      9.81      |          -          |        -        |
|  Fixed condition  |  θ₁,₀ (rad)  |      1.6      |          -          |        -        |
|  Fixed condition  |  θ₂,₀ (rad)  |      1.6      |          -          |        -        |
| Analysis condition |      T (s)      |      5.0      |          -          |        -        |
| Analysis condition |     Δt (s)     |      0.01      |          -          |        -        |
|   Input variable   |     L₁ (m)     |    1.0-3.0    |          10          |        5        |
|   Input variable   |     L₂ (m)     |    3.0-5.0    |          10          |        5        |
|   Input variable   |    m₁ (kg)    |    1.0-4.0    |          10          |        5        |
|   Input variable   |    m₂ (kg)    |    0.5-3.0    |          10          |        5        |
|   Input variable   | ω₁,₀ (rad/s) |    0.0-0.1    |          10          |        5        |
|   Input variable   | ω₂,₀ (rad/s) |    0.3-0.5    |          10          |        5        |

출력 변수는 각 진자의 궤적 (x₁, y₁, x₂, y₂)이다.
예측 대상으로 각도 θ₁, θ₂를 직접 사용하면, 카오스 영역에서 진자가 연속적으로 회전할 때 각도가 2π를 넘어 불연속적으로 도약하는 문제가 생긴다.
이러한 불연속은 DNN이 학습해야 할 함수의 연속성을 깨뜨려 해당 영역의 예측 정확도를 떨어뜨릴 수 있다.
따라서 좌표 변환을 적용하여 직교 좌표를 직접 예측하였다.

시뮬레이션 시간은 T = 5.0초, 시간 간격은 Δt = 0.01초로 설정하여 501개 시점 × 4개 좌표 = 2,004차원의 출력 벡터를 구성하였다.

이중 진자 학습 데이터는 6개 변수 각각을 10개 등간격 격자점으로 구성하여 총 10⁶ = 1,000,000건을 생성하였다.
각 격자점에 대해 4차 Runge-Kutta 방법으로 5초간의 시간 응답을 수치 적분하였다.
테스트 데이터는 각 변수를 5개 격자점으로 이산화하여 5⁶ = 15,625건의 조합을 생성하였다.
테스트 격자점은 학습 격자와 동일 범위 내에 위치하되 학습 격자와 일치하지 않도록 배치하여, 모델의 보간 성능을 평가하였다.

#### 4.1.2 로렌츠 시스템

두 번째 벤치마크는 2.3절에서 정의한 로렌츠 시스템이다 [22].

로렌츠 시스템은 이중 진자와 다른 형태의 카오스 동역학계에서 제안한 시스템이다.
본 연구에서는 제안한 재가중 절차의 효과를 검증하기 위한 추가 예제로 활용했다.
로렌츠 시스템은 세 매개변수에 의해 규칙적 거동과 카오스 거동이 나타나는 표준 저차원 ODE이다.
입력 변수는 Prandtl 수 σ, Rayleigh 수 ρ, 기하 계수 β_L의 3개 변수이다.
초기 조건은 (x₀, y₀, z₀) = (1, 1, 1)로 고정하였다.
입력 범위는 규칙적 거동, 전이적 거동, 카오스 거동이 혼재하는 구간을 포함하도록 설정하였으며, 고정 조건과 입력 설계 변수 범위는 Table 2와 같다.

Table 2. Fixed conditions and input design variables for the Lorenz system

|      Category      | Variable | Value or range | Training grid points | Test grid points |
| :----------------: | :------: | :------------: | :------------------: | :--------------: |
|  Fixed condition  |   x₀   |      1.0      |          -          |        -        |
|  Fixed condition  |   y₀   |      1.0      |          -          |        -        |
|  Fixed condition  |   z₀   |      1.0      |          -          |        -        |
| Analysis condition |  T (s)  |      10.0      |          -          |        -        |
| Analysis condition | Δt (s) |      0.02      |          -          |        -        |
|   Input variable   |    σ    |    8.0-12.0    |         100         |        25        |
|   Input variable   |    ρ    |   24.0-32.0   |         100         |        25        |
|   Input variable   |   β_L   |    2.4-3.0    |         100         |        25        |

출력 변수는 T = 10.0초, Δt = 0.02초에서 계산한 (x, y, z) 전체 시간 응답이다.
따라서 출력 벡터의 차원은 501개 시점 × 3개 상태 변수 = 1,503차원이다.

로렌츠 시스템에서는 3개 입력 변수 각각을 100개 등간격 격자점으로 이산화하여 100³ = 1,000,000건의 학습 데이터를 생성하였다.
테스트 데이터는 각 변수의 학습 격자 중간점에서 25개씩 선택한 offset 격자로 구성하여 25³ = 15,625건을 생성하였다.
이중 진자와 마찬가지로 학습 및 테스트 격자는 같은 입력 범위를 공유하지만, 각 축의 격자점이 서로 일치하지 않도록 구성하였다.

### 4.2 평가 지표

각 테스트 샘플의 오차는 평균제곱오차(MSE)로 계산하였다.
따라서 테스트셋 15,625건에 대해 샘플별 MSE 값이 하나씩 산출되며, 본 논문에서는 이 MSE 분포를 다음 통계 지표로 요약하여 평가한다.

- **Mean MSE**: 전체 테스트 샘플의 산술 평균 오차
- **Std**: 테스트 오차의 표준편차
- **p95, p99**: 오차의 95, 99백분위수
- **Max Error**: 단일 테스트 샘플에서 관찰된 최대 오차

### 4.3 모델 구조 및 학습 조건

Baseline 모델은 설계 변수를 전체 시계열 좌표로 직접 매핑하는 일반적인 심층신경망 기반 메타 모델로 구성하였다.
이중 진자에서는 6차원 입력을 2,004차원 출력으로 매핑하고, 로렌츠 시스템에서는 3차원 입력을 1,503차원 출력으로 매핑한다.
두 예제의 네트워크 구조와 기본 학습 조건은 Table 3에 정리하였다.

Table 3. Baseline network architecture and basic training conditions for each benchmark

|            Item            | double-pendulum benchmark | Lorenz system |
| :------------------------: | :-----------------------: | :-----------: |
|      Input dimension      |             6             |       3       |
|      Output dimension      |           2,004           |     1,503     |
|     Hidden layer units     |       256-512-1024       |  128-256-512  |
|    Activation function    |           ReLU           |     ReLU     |
|       Loss function       |            MSE            |      MSE      |
|         Optimizer         |           Adam           |     Adam     |
| Input/output normalization |          Applied          |    Applied    |

재가중 학습 단계에서도 baseline과 동일한 네트워크 구조를 사용하였다.
따라서 비교에서 달라지는 요소는 모델 용량이 아니라 학습 샘플의 추출 확률, 시간 가중 손실, 잔차 기반 Focal 가중의 적용 여부이다.

두 벤치마크 모두 baseline 모델에서 출발하여 오차-FTLE 결합 샘플링, 시간 가중 손실, 잔차 기반 Focal 가중을 적용한 제안 모델을 학습하였다.

다만 데이터 규모와 출력 차원이 서로 다르므로 batch size, 시간 가중 계수, 최대 epoch 등 세부 학습 조건은 벤치마크별로 설정하였다.
주요 재가중 학습 조건은 Table 4와 같다.

Table 4. Reweighted training and fine-tuning conditions

|                 Item                 | Point-mass double-pendulum benchmark |      Lorenz benchmark      |
| :-----------------------------------: | :----------------------------------: | :------------------------: |
|              Batch size              |                1,024                |           4,096           |
|         Sample weighting form         |      ẽ^α × (1+βλ̃)      | ẽ^α × (1+βλ̃) |
|      Sampling-weight parameters      |         α = 0.6, β = 0.45         |    α = 0.6, β = 0.45    |
|                 r_th                 |                 0.6                 |            0.6            |
|                  η_t                 |                 1.5                 |            1.2            |
|                  γ                  |                 0.5                 |            0.5            |
| Reweighted fine-tuning learning rate |              1×10⁻⁴              |         1×10⁻⁴         |
| Reweighted fine-tuning maximum epochs |                  80                  |             40             |
|          Focal learning rate          |              3×10⁻⁵              |   Included in main stage   |
|         Focal maximum epochs         |                  15                  |   Included in main stage   |

Table 4의 학습 조건은 baseline 이후 재가중 학습을 수행할 때 사용한 주요 설정을 정리한 것이다.
Reweighted fine-tuning learning rate와 maximum epochs는 오차-FTLE 샘플링 및 시간 가중 손실을 적용한 주 학습 단계의 조건을 의미한다.
Focal learning rate와 Focal maximum epochs는 잔차 기반 Focal 가중을 추가로 적용할 때의 학습률과 최대 반복 횟수를 나타낸다.
두 벤치마크의 핵심 방법론은 오차-FTLE 샘플링, 시간 가중 손실, 잔차 기반 Focal 가중을 결합한다는 점에서 동일하다.
Table 4의 차이는 데이터 규모와 출력 차원에 맞춘 학습률, 반복 횟수, 적용 스케줄의 차이를 나타내며, 서로 다른 방법론을 사용했다는 의미는 아니다.

---

## 5. 결과 및 고찰

### 5.1 전체 성능 비교

Baseline과 제안 모델을 동일한 테스트 데이터에서 비교하였다.

Table 5. Performance comparison between the baseline and proposed models for the point-mass double-pendulum benchmark

|  Metric  | Baseline | Proposed model | Change |
| :-------: | :------: | :------------: | :-----: |
| Mean MSE |  0.0166  |     0.0154     | −7.4% |
|    p95    |  0.0657  |     0.0582     | −11.4% |
|    p99    |  0.3051  |     0.2950     | −3.3% |
| Max Error |  2.2982  |     1.7385     | −24.4% |

Table 5에서 제안 모델은 평균 오차와 상위 분위 오차를 모두 낮추었다.
Mean MSE와 p95의 감소는 전체 테스트셋에서의 평균적인 예측 성능이 유지되거나 개선되었음을 의미하며, p99와 Max Error의 감소는 상대적으로 큰 오차가 발생하는 조건에서도 예측 오차가 완화되었음을 보여준다.
특히 Max Error의 감소율이 24.4%로 가장 크게 나타난 점은, 제안 방법이 단순히 평균 손실을 낮추는 데 그치지 않고 오차 분포의 상위 영역을 줄이는 방향으로 작동했음을 시사한다.

Table 6은 Baseline 오차 분위별 평균 변화를 정리한 것이다.

Table 6. Double-pendulum performance changes by baseline error quantile

| Baseline error quantile | Sample count | Baseline mean | Proposed mean | Mean change | Proposed lower-error ratio |
| :---------------------: | :----------: | :-----------: | :-----------: | :---------: | :------------------------: |
|          0-50%          |    7,812    |   0.001041   |   0.000844   | −0.000197 |           78.71%           |
|         50-90%         |    6,250    |   0.007292   |   0.007008   | −0.000283 |           63.84%           |
|         90-95%         |     781     |   0.040237   |   0.035934   | −0.004303 |           70.55%           |
|         95-99%         |     625     |   0.133974   |   0.123523   | −0.010451 |           68.80%           |
|         99-100%         |     157     |   0.578474   |   0.540140   | −0.038334 |           69.43%           |

Table 6에서 제안 모델은 Baseline 오차로 구분한 모든 분위에서 평균 MSE를 낮추었다.
특히 상위 95-99% 구간과 99-100% 구간의 평균 감소량은 각각 −0.010451, −0.038334로, 하위 구간보다 절대 감소폭이 크다.
이는 제안한 재가중 학습이 본 논문의 목표인 고오차 꼬리 영역을 실제로 완화했음을 보여준다.

### 5.2 Ablation Study

제안 프레임워크의 각 구성요소가 맡는 역할을 보기 위해 5개 모델 변형을 비교하였다.

Table 7. Ablation study results for the point-mass double-pendulum benchmark

|             Model             |   Sampling   | Time W | Focal | Mean MSE |  p95  |  p99  |  Max  | >0.24 (%) | >0.50 (%) |
| :----------------------------: | :-----------: | :----: | :---: | :------: | :----: | :----: | :---: | :-------: | :-------: |
|          A. Baseline          |    Uniform    |   X   |   X   |  0.0166  | 0.0657 | 0.3051 | 2.298 |   1.434   |   0.486   |
|         B. Error-based         |  Error only  |   X   |   X   |  0.0199  | 0.0817 | 0.2486 | 1.898 |   1.133   |   0.205   |
|         C. Error-FTLE         | FTLE combined |   X   |   X   |  0.0209  | 0.0856 | 0.2675 | 1.744 |   1.158   |   0.262   |
| D. Error-FTLE + time weighting | FTLE combined |   O   |   X   |  0.0155  | 0.0576 | 0.3070 | 1.905 |   1.280   |   0.480   |
|       E. Proposed model       | FTLE combined |   O   |   O   |  0.0154  | 0.0582 | 0.2950 | 1.738 |   1.293   |   0.474   |

![Ablation Bar Chart](../results_double_pendulum/ablation_bar_chart.png)

Fig. 2. Bar chart of the ablation study results in Table 7 for the main error metrics

Table 7은 제안 방법의 각 구성요소가 동일한 방식으로 모든 지표를 개선하는 것이 아니라, 서로 다른 오차 영역을 담당함을 보여준다.
Error 기반 샘플링(B)은 Baseline 대비 Max Error를 2.298에서 1.898로 낮추고, >0.50% 비율도 0.486%에서 0.205%로 줄였다.
FTLE를 결합한 샘플링(C)은 Max Error를 1.744까지 낮추어 꼬리의 최댓값 억제에 더 유리하게 작용하였다.
다만 샘플링만 변경한 B와 C에서는 Mean MSE와 p95가 증가하였다.
이는 학습 샘플의 분포가 고오차 조건 쪽으로 이동하면서, 상대적으로 많은 저오차 조건에 대한 최적화 비중이 줄어든 중간 단계의 결과로 해석할 수 있다.
따라서 샘플 재가중만으로는 어려운 조건의 극단 오차를 줄이는 효과는 얻을 수 있지만, 전체 오차 분포의 균형을 동시에 확보하기에는 제한이 있다.

시간 가중을 추가한 D에서는 Mean MSE와 p95가 Baseline보다 낮아져, 예측 후반부 오차를 강조하는 손실이 평균 및 상위 분위 성능을 회복하는 데 기여하였다.
최종 모델 E는 Mean MSE 0.0154, p99 0.2950, Max Error 1.738을 기록하여 평균 오차와 꼬리 오차를 동시에 낮춘 균형점을 형성하였다.
따라서 Ablation 결과는 구성요소를 단순히 누적할수록 모든 지표가 단조 개선된다는 주장이 아니라, 샘플 재가중, 시간 가중, Focal 가중이 서로 다른 오차 영역을 조정하여 최종적으로 본 연구의 목표 지표를 개선한다는 점을 보여준다.

### 5.3 예시 궤적 비교

Fig. 3은 Baseline 대비 제안 모델의 개선 결과를 보여주는 대표적인 케이스이다.

![Representative double-pendulum trajectory](./fig5_double_pendulum_representative_trajectory.png)

Fig. 3. Example trajectory comparison for a double-pendulum test condition. The gray dashed line denotes the numerical ground truth (GT), the orange solid line denotes the baseline prediction, and the blue solid line denotes the proposed model prediction.

이 시험 조건에서 Baseline 오차는 0.1385, 제안 모델 오차는 0.0461로 계산되었다.
이 단일 예시에서는 제안 모델이 참값 궤적에 더 가까운 형태를 보이며, 오차 감소율은 약 66.7%이다.
그림에서 Baseline은 일부 구간에서 참값 궤적을 벗어나며 두 번째 질점의 위치 차이가 커지는 반면, 제안 모델은 같은 조건에서 참값 궤적의 회전 형태와 위치 변화를 더 안정적으로 예측한다.
이 예시는 Table 5와 Table 6에서 확인된 고오차 완화가 대표 조건의 궤적 비교에서도 위치 편차 감소로 나타남을 보여준다.

### 5.4 로렌츠 시스템

4.1.2절에서 정의한 로렌츠 시스템에도 제안 방법론을 적용하였다.
이 절에서는 이중 진자와 다른 표준 카오스 ODE에서도 동일한 재가중 학습 해석이 성립하는지 확인한다.

Table 8은 로렌츠 테스트셋 15,625건에 대한 Baseline과 제안 모델의 성능을 비교한 것이다.

Table 8. Performance comparison between the baseline and proposed models for the Lorenz benchmark

|  Metric  | Baseline | Proposed model | Change |
| :-------: | :------: | :------------: | :-----: |
| Mean MSE |  0.8518  |     0.7945     | −6.7% |
|    p95    |  5.1385  |     4.7024     | −8.5% |
|    p99    | 17.0246 |    15.1628    | −10.9% |
| Max Error | 60.6135 |    50.5879    | −16.5% |

로렌츠 결과에서도 제안 모델은 Mean MSE, p95, p99, Max Error 을 모두 낮추었다.
Mean MSE는 6.7% 감소하였고, p95와 p99는 각각 8.5%, 10.9% 감소하였다.
Max Error는 60.6135에서 50.5879로 16.5% 감소하였으며, Baseline p99를 초과하는 샘플 비율도 1.0048%에서 0.7616%로 줄었다.
이는 이중 진자 결과와 마찬가지로, 제안 방법이 평균 오차뿐 아니라 오차 분포의 상위 꼬리와 극단값을 낮추는 방향으로 작동했음을 의미한다.

로렌츠 예시 조건은 궤적 대신 시간별 거리 오차로 제시한다.
로렌츠 시스템에서는 3차원 궤적의 회전 형태가 반복되기 때문에, 정적 궤적 그림만으로는 두 예측의 시간별 이탈 정도를 구분하기 어렵다.
따라서 동일 시점의 참값과 예측값 사이의 거리를 시간에 따라 비교하였다.
Fig. 4는 한 로렌츠 시험 조건의 시간별 추적 거리를 나타낸다.

![Lorenz tracking distance](../results_lorenz/lorenz_hero_case_2695_distance.png)

Fig. 4. Time-dependent tracking distance comparison for a Lorenz test condition

이 시험 조건에서 Baseline MSE는 0.1010, 제안 모델 MSE는 0.0373으로 감소하였다.
시간별 평균 거리 ||ŷ(t)-y(t)||는 0.4268에서 0.2556으로 낮아졌고, 거리 곡선의 적분 비율은 Baseline 대비 0.5974로 계산되었다.
또한 거리 0.5를 처음 초과하는 시점은 6.24초에서 8.22초로, 거리 1.0을 처음 초과하는 시점은 7.26초에서 10.02초로 늦어졌다.
이 예시는 제안 모델이 특정 로렌츠 조건에서 단순히 최종 오차만 낮춘 것이 아니라, 시간 전반에 걸친 추적 거리의 누적 크기를 줄였음을 보여준다.
Table 8의 분포 지표와 함께 보면, 로렌츠 벤치마크에서도 제안 방법의 효과는 이중 진자와 동일하게 학습 자원을 고오차 조건과 후반부 오차에 재배분하여 꼬리 오차를 완화하는 것으로 해석된다.

---

## 6. 결론

본 논문에서는 카오스 동역학 시스템의 심층신경망 기반 메타모델에서 발생하는 꼬리 오차 문제를 다루기 위해, baseline 예측 오차와 FTLE를 결합한 다단계 재가중 학습 프레임워크를 제안하였다.
제안 방법은 기존에 생성된 시간 응답 데이터에서 얻은 오차 및 동역학 민감도 정보를 이용해 샘플링 분포와 손실 항의 상대적 비중을 조정하며, 네트워크 구조 변경이나 시스템에 특화된 손실함수 변경 없이 일반적인 심층신경망 구조의 메타모델에 적용이 가능하다.
두 예제에 적용한 결과 제안 모델이 Baseline 대비 Mean MSE, p95, p99, Max Error를 모두 낮추었고, Baseline 오차 분위별 분석에서도 모든 분위의 평균 MSE가 감소하였다.
특히 상위 오차 분위에서 절대 감소량이 크게 나타나, 제안 방법이 목표로 한 꼬리 오차 완화가 실제 결과 지표로 확인되었다.
대표 케이스 분석에서도 제안 모델은 정답 궤적에 더 가까운 위치 변화를 보였다.

Ablation 분석에서는 각 구성요소의 역할이 지표별로 구분되었다.
오차 또는 FTLE 결합 샘플링만 적용한 모델은 상대적으로 어려운 조건의 샘플을 학습함으로써 Mean MSE가 증가할 수 있었지만, 이 증가는 학습 자원이 고오차 조건으로 이동하는 과정에서 나타나는 중간 단계의 현상이다.
실제로 해당 단계에서는 Max Error와 고오차 비율이 감소하였고, 이후 시간 가중과 Focal 가중을 결합한 최종 모델에서는 Mean MSE와 꼬리 지표가 함께 개선되었다.
따라서 제안 방법의 핵심은 특정 구성요소 하나의 독립적 우월성이 아니라, 샘플링 분포와 손실 가중을 함께 조정하여 저오차 영역과 고오차 영역 사이의 학습 비중을 재배치하는 데 있다.

본 연구의 범위는 기존 시간 응답 데이터와 오프라인 FTLE 계산값을 사용할 수 있는 회귀형 동역학 메타모델에 한정된다.
또한 제안 방법은 카오스 시스템의 장기 예측 한계를 제거하는 방법이 아니라, 정해진 예측 시간 구간 안에서 큰 응답 오차가 발생하는 조건의 학습 기여도를 높이는 절차이다.
향후 연구에서는 실제 공학 응용에 가까운 다물체 동역학 시스템으로 대상을 확장하고, 허용 가능한 오차 기준을 응용 목적별로 정의할 필요가 있다.
또한 재가중 하이퍼파라미터의 선택 기준, FTLE 계산 비용과 학습 이득의 관계, 기준 수치적분과 메타모델 추론 시간의 동일 환경 비교를 함께 제시하면, 제안 방법이 디지털 트윈 또는 설계 탐색 환경에서 갖는 실용적 범위를 더 명확히 평가할 수 있다.

---

## 참고문헌

[1] Rasheed, A., San, O. and Kvamsdal, T., 2020, Digital Twin: Values, Challenges and Enablers From a Modeling Perspective, IEEE Access, 8, pp.21980-22012, https://doi.org/10.1109/ACCESS.2020.2970143.

[2] Archut, J.-L.
and Corves, B., 2026, Systematic Mapping of Methods for Real-Time Capable Multibody Simulation of Road Vehicles Using PRISMA, Multibody System Dynamics, 66, pp.599-646, https://doi.org/10.1007/s11044-025-10081-1.

[3] Han, S., Choi, H.-S., Choi, J., Choi, J.H.
and Kim, J.-G., 2021, A DNN-Based Metamodeling Techniques for Real-Time Simulations of Flexible Multibody System Dynamics, Transactions of the Korean Society of Mechanical Engineers A, 45(10), pp.853-861, https://doi.org/10.3795/KSME-A.2021.45.10.853.

[4] Han, S., Choi, H.-S., Choi, J., Choi, J.H.
and Kim, J.-G., 2021, A DNN-Based Data-Driven Modeling Employing Coarse Sample Data for Real-Time Flexible Multibody Dynamics Simulations, Computer Methods in Applied Mechanics and Engineering, 373, Article 113480, https://doi.org/10.1016/j.cma.2020.113480.

[5] Choi, H.-S., An, J., Han, S., Kim, J.-G., Jung, J.-Y., Choi, J., Orzechowski, G., Mikkola, A. and Choi, J.H., 2021, Data-Driven Simulation for General-Purpose Multibody Dynamics Using Deep Neural Networks, Multibody System Dynamics, 51(4), pp.419-454, https://doi.org/10.1007/s11044-020-09772-8.

[6] Koutsoupakis, J. and Giagopoulos, D., 2024, AI-Based Surrogate Models for Multibody Dynamics Systems, Journal of Physics: Conference Series, 2647, Article 022002, https://doi.org/10.1088/1742-6596/2647/2/022002.

[7] Lee, S.J., 2012, An Efficient Heuristic Algorithm of Surrogate-Based Optimization for Global Optimal Design Problems, Korean Journal of Computational Design and Engineering, 17(5), pp.376-386, https://doi.org/10.7315/CADCAM.2012.375.

[8] Wolf, A., Swift, J.B., Swinney, H.L.
and Vastano, J.A., 1985, Determining Lyapunov Exponents from a Time Series, Physica D: Nonlinear Phenomena, 16(3), pp.285-317, https://doi.org/10.1016/0167-2789(85)90011-9.

[9] Shinbrot, T., Grebogi, C., Wisdom, J. and Yorke, J.A., 1992, Chaos in a Double Pendulum, American Journal of Physics, 60(6), pp.491-499, https://doi.org/10.1119/1.16860.

[10] Qi, D. and Majda, A.J., 2020, Using Machine Learning to Predict Extreme Events in Complex Systems, Proceedings of the National Academy of Sciences, 117(1), pp.52-59, https://doi.org/10.1073/pnas.1917285117.

[11] Yang, Y., Zha, K., Chen, Y., Wang, H. and Katabi, D., 2021, Delving into Deep Imbalanced Regression, Proceedings of the 38th International Conference on Machine Learning, PMLR 139, pp.11842-11851.

[12] Branco, P., Torgo, L. and Ribeiro, R.P., 2017, SMOGN: A Pre-Processing Approach for Imbalanced Regression, Proceedings of the First International Workshop on Learning with Imbalanced Domains: Theory and Applications, PMLR 74, pp.36-50.

[13] Taieb, S.B., Bontempi, G., Atiya, A.F.
and Sorjamaa, A., 2012, A Review and Comparison of Strategies for Multi-Step Ahead Time Series Forecasting Based on the NN5 Forecasting Competition, Expert Systems with Applications, 39(8), pp.7067-7083, https://doi.org/10.1016/j.eswa.2012.01.039.

[14] Lin, T.-Y., Goyal, P., Girshick, R., He, K. and Dollar, P., 2017, Focal Loss for Dense Object Detection, Proceedings of the IEEE International Conference on Computer Vision, pp.2999-3007, https://doi.org/10.1109/ICCV.2017.324.

[15] Raissi, M., Perdikaris, P. and Karniadakis, G.E., 2019, Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear Partial Differential Equations, Journal of Computational Physics, 378, pp.686-707, https://doi.org/10.1016/j.jcp.2018.10.045.

[16] Karniadakis, G.E., Kevrekidis, I.G., Lu, L., Perdikaris, P., Wang, S. and Yang, L., 2021, Physics-Informed Machine Learning, Nature Reviews Physics, 3, pp.422-440, https://doi.org/10.1038/s42254-021-00314-5.

[17] Mao, Z. and Meng, X., 2023, Physics-Informed Neural Networks with Residual/Gradient-Based Adaptive Sampling Methods for Solving Partial Differential Equations with Sharp Solutions, Applied Mathematics and Mechanics (English Edition), 44(7), pp.1069-1084, https://doi.org/10.1007/s10483-023-2994-7.

[18] Zeng, S., Zhang, Z. and Zou, Q., 2022, Adaptive Deep Neural Networks Methods for High-Dimensional Partial Differential Equations, Journal of Computational Physics, 463, Article 111232, https://doi.org/10.1016/j.jcp.2022.111232.

[19] Greydanus, S., Dzamba, M. and Yosinski, J., 2019, Hamiltonian Neural Networks, Advances in Neural Information Processing Systems, 32.

[20] Jin, P., Zhang, Z., Zhu, A. and Karniadakis, G.E., 2020, SympNets: Intrinsic Structure-Preserving Symplectic Networks for Identifying Hamiltonian Systems, Neural Networks, 132, pp.166-179, https://doi.org/10.1016/j.neunet.2020.08.017.

[21] Shadden, S.C., Lekien, F. and Marsden, J.E., 2005, Definition and Properties of Lagrangian Coherent Structures from Finite-Time Lyapunov Exponents in Two-Dimensional Aperiodic Flows, Physica D: Nonlinear Phenomena, 212(3-4), pp.271-304, https://doi.org/10.1016/j.physd.2005.10.007.

[22] Lorenz, E.N., 1963, Deterministic Nonperiodic Flow, Journal of the Atmospheric Sciences, 20(2), pp.130-141, https://doi.org/10.1175/1520-0469(1963)020%3C0130:DNF%3E2.0.CO;2.
