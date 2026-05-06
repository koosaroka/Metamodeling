import re

path = r'C:\Users\user\.gemini\antigravity\brain\a5fcbbfe-82f1-4a59-8bf5-0f485c6cb9ed\full_paper_draft.md'
with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

# --- 1. Abstract ---
abstract_new = '''## 초록

카오스 특성을 지니는 동역학 시스템의 응답을 심층신경망(Deep Neural Network, DNN) 기반 메타모델로 실시간 예측할 때, 기존의 균등 샘플링 및 평균 제곱 오차(Mean Squared Error, MSE) 최적화 전략은 안정 궤적에서의 정밀도 극대화에 학습 자원을 집중하는 반면, 극소수의 카오스 민감 궤적에서 발생하는 치명적 예측 실패를 등한시하는 구조적 한계를 갖는다. 본 연구에서는 이러한 한계를 해결하기 위해, 사전 학습된 모델의 예측 오차와 유한 시간 리야프노프 지수(Finite-Time Lyapunov Exponent, FTLE)를 결합하여 카오스 민감 샘플의 추출 확률을 증폭시키는 혼합 중요도 샘플링(mixed importance sampling) 전략과, 시간 가중 MSE, 링크 길이 보존 물리 제약 손실, 그리고 데이터 독립적인 범용 기법인 Focal 오차 가중치를 결합한 다단계 파인 튜닝 프레임워크를 제안한다. 

이중 진자(double pendulum) 벤치마크 시스템에 대한 수치 검증 결과, 제안 프레임워크는 기존 모델 대비 전체 평균 정밀도를 유사한 수준으로 유지하면서도, 최악 단일 궤적 오차 및 치명적 궤적 발산 비율을 대폭 저감하여 추론의 강건성을 크게 향상시켰다. Ablation 분석을 통해 혼합 가중 샘플링, 물리 제약, Focal 가중이 각각 꼬리 오차 저감, 평균 정밀도 복구, 최악 오차 억제라는 특정적이고 상보적인 역할을 수행함을 정량적으로 확인하였다. 본 연구는 다물체 동역학 메타모델의 치명적 오차를 억제하여 디지털 트윈 및 실시간 제어 응용에서의 신뢰성을 확보하는 범용적 파이프라인을 제시한다는 데 의의가 있다.

**핵심어 (Key Words)**: 카오스 동역학 (Chaotic Dynamics), 메타모델링 (Metamodeling), 유한 시간 리야프노프 지수 (Finite-Time Lyapunov Exponent), 불균형 회귀 (Imbalanced Regression), 디지털 트윈 (Digital Twin)

---

## Abstract

When predicting responses of chaotic dynamical systems in real-time using Deep Neural Network (DNN)-based metamodels, conventional uniform sampling and Mean Squared Error (MSE) optimization strategies concentrate learning resources on stable trajectories, neglecting catastrophic prediction failures in chaos-sensitive trajectories. To address this, we propose a multi-stage fine-tuning framework that integrates: (1) a mixed importance sampling strategy that amplifies the extraction probability of chaos-sensitive samples by combining a pre-trained model's prediction error with the Finite-Time Lyapunov Exponent (FTLE); (2) a time-weighted MSE loss; (3) a physics constraint loss for rod-length preservation; and (4) a purely data-driven focal error weighting. 

Numerical validation on a double pendulum benchmark system demonstrates that the proposed framework substantially reduces worst-case trajectory errors and the ratio of severe trajectory divergences, significantly improving inference robustness while maintaining overall mean precision comparable to the baseline. Ablation analysis confirms that mixed weighted sampling, physics constraints, and focal weighting perform targeted and complementary roles—tail error reduction, mean precision recovery, and worst-case suppression, respectively. This study provides a generalized pipeline to ensure the reliability of multibody dynamics metamodels in digital twin and real-time control applications by suppressing catastrophic errors.'''

text = re.sub(r'## 초록.*?## Abstract.*?(?=---)', abstract_new + '\n\n', text, flags=re.DOTALL)

# --- 2. Sections 1 to 3 ---
sec1_3 = '''## 1. 서론

### 1.1 연구 배경

다물체 동역학(multibody dynamics) 시스템의 실시간 시뮬레이션은 로보틱스, 자동차, 항공우주 등 다양한 산업 분야에서 핵심 기술로 요구된다. 특히 실제 물리 시스템과 동기화되는 디지털 트윈(digital twin) 기반의 상태 모니터링, 하드웨어-인-더-루프(Hardware-In-the-Loop, HIL) 시뮬레이션 및 사전 대응 제어 시스템에서는 고신뢰도의 시스템 응답 예측을 밀리초(ms) 단위의 짧은 지연 시간 내에 수행하는 것이 필수적이다 [8]. 전통적으로 이러한 다물체 동역학 시스템의 거동은 라그랑주(Lagrange) 또는 뉴턴-오일러(Newton-Euler) 접근법으로 유도된 비선형 상미분 방정식을 수치 적분기(예: Runge-Kutta)로 해석하여 구하지만, 시스템 자유도와 기하학적 복잡도가 증가함에 따라 연산 비용이 지수 함수적으로 상승하여 실시간 요구 조건을 충족하기 어렵다.

이러한 연산 병목을 근본적으로 해소하기 위해 심층신경망(DNN) 기반 메타모델링(metamodeling)이 활발히 연구되고 있다. 메타모델은 초기 설계 변수나 시스템 상태를 입력받아 전체 시계열 응답을 단일 순전파(forward pass) 연산으로 즉각 추론하므로, 기존 수치 적분 대비 수십에서 수백 배 개선된 연산 속도를 달성할 수 있다 [1, 2, 3].

### 1.2 문제 제기

그러나 기존의 일반적인 DNN 기반 메타모델링을 비선형성이 극대화되는 카오스(chaos) 동역학 시스템에 적용할 경우 심각한 한계가 발생한다. 카오스 시스템은 초기 조건의 극미한 제원 변동이 궤적의 지수함수적 발산을 유발하는 본질적 민감성을 지닌다. 본 연구는 이러한 다물체 카오스 시스템의 대표적 벤치마크로서 이중 진자(double pendulum)를 채택하였다. 이 시스템은 매개변수 공간의 특정 좁은 영역에서만 극한의 카오스 거동을 보이며 나머지 대부분의 영역에서는 상대적으로 예측이 용이한 안정 궤적을 그린다.

이때, 전체 평균 제곱 오차(MSE)를 최소화하는 표준적 학습 전략은 깊은 구조적 결함을 노출한다.

첫째, **손실 함수의 평균화 특성**이다. MSE는 미니배치 내 전체 학습 데이터 오차의 산술 평균을 취한다. 따라서 다수를 차지하는 안정 궤적의 미세 오차를 줄이는 데 대부분의 정밀도 최적화 역량이 집중된다. 이는 극소수의 카오스 궤적에서 발생하는 막대한 스케일의 예측 실패가 평균치에 희석되어 적절한 학습 신호로 전환되지 못하게 만든다. 이러한 현상은 객체 검출이나 회귀 문제에서 지배적 다수 클래스가 손실 범위를 삼켜버리는 심층 불균형 회귀(Deep Imbalanced Regression) [9] 문제와 핵심 구조를 공유한다. 자율 주행이나 로봇 안전 제어 시 한 번의 큰 예측 실패가 시스템 파국을 부를 수 있는 실증 응용에서 이는 치명적이다.

둘째, **균등 샘플링에 의한 학습 분포 편향**이다. 데이터셋 내에서 카오스 취약 조건은 드물게 존재함에도 불구하고, 표준 학습 파이프라인은 모든 데이터를 동등 확률로 샘플링한다. 결과적으로 카오스에 취약한 극한 조건 패턴을 네트워크가 관찰하고 학습할 기회가 배제된다.

이러한 이유로 기존의 메타모델은 전체 평균 오차는 낮아 보이지만 꼬리 오차(tail error)가 극단적으로 커지는 취약한 모델이 된다.

### 1.3 관련 연구

**카오스 시계열 예측과 불균형 데이터 처리.** 카오스 시계열의 예측을 위해 LSTM 등 순환 신경망 구조를 바탕으로 궤적의 시간 구조를 명시화하려는 시도들이 있었다 [4]. 딥러닝에서 희소한 스케일의 연속형 극단값 예측을 위해 SMOGN [10] 전처리나 특화된 분산 스무딩 기법들이 고안되어 왔으나, 다물체 동역학 시뮬레이션 환경의 물리적 난이도를 샘플링에 연동하는 접근과는 결이 다르다.

**물리정보 신경망(PINN)과 적응적 샘플링.** 물리 지배방정식을 손실 함수 잔차(residual)로 포함시키는 PINN [5] 프레임워크 연구들 중, 잔차 오차가 큰 텐서 영역을 자동 탐지하여 배치점(collocation points)을 동적으로 재배치하는 적응적 샘플링 기법들이 활발히 논의되었다 [6]. 그러나 해당 기법들은 방정식 풀이 중 공간상의 잔차 평가를 온라인(online)으로 실시하는 특화된 접근 방식이다. 대상 도메인이 바뀔 때마다 복잡한 PDE/ODE 텐서 미분 식을 다시 코딩해야 하므로 프레임워크 재사용이 구조적으로 제한된다. 반면 데이터 기반 메타모델링은 시뮬레이터를 통해 이선(offline) 과정으로 입출력 맵핑 함수를 도출하는 별도의 패러다임이므로, 이식성이 강한 샘플링 전략이 필요하다.

**Focal Loss.** 객체 검출 분야에서 오분류된 어려운 샘플(hard examples)에 손실 가중치를 집중시키는 Focal Loss [7]가 제안되어 배경 클래스와 소수 객체 간의 극심한 불균형을 해결한 바 있다.

지금까지 궤적 훈련 과정에서 정량적 카오스 지표(FTLE)를 기존 메타모델 오차 함수와 앙상블 조합하고 데이터 독립적인 Focal 가중체계를 융합하여 훈련 자원을 동역학적 난이도 구역에 재편성시킨 방법론 파이프라인은 제시된 바 없다.

### 1.4 연구 목표 및 기여

본 연구의 핵심 목적은 카오스 동역학 메타모델이 겪는 치명적 소수 꼬리 오차의 발현을 억제하면서도 전역적인 추론 성능을 담보할 수 있는 **일반화된 다단계 파인 튜닝 파이프라인의 구축**이다.

본 연구의 구체적 기여는 다음과 같다:

1. **에러-물리 복합 중요도 샘플링(Mixed Importance Sampling) 제안**: 신경망의 현재 한계를 나타내는 '예측 오차(모델적 난이도)'를 주 가중치로 삼고, 수리 시뮬레이터로 산출되는 '유한 시간 리야프노프 지수(FTLE, 물리적 난이도)'를 곱셈 항 보정 계수로 결합한 신규 다중 가중치 할당 공식을 고안하였다.
2. **범용 Focal 가중 구조 적용**: 지배방정식이나 시뮬레이터 환경 정보의 간섭 없이 예측 오차 텐서 거동의 절댓값 자체에 기반해 다이내믹하게 Loss 비중을 제어하는 Focal Loss를 반영하였다. 이는 문제 종류에 종속되지 않고 적용 가능한 범용 파이프라인 구성이 가능케 한다.
3. **물리적 구속 조건의 상보적 효과 분석**: 강체 길이와 같은 대상 시스템의 물리적 구속 조건(rod constraint)을 손실 보완 함수로 사용할 때, 샘플 편중화로 인한 궤적 평균 정밀도 하락을 성공적으로 방어하는 사실을 교차 검증하였다.

본 연구는 이중 진자를 기반으로 한 15,625건의 비대칭 테스트 케이스를 통해 위 요소들의 개별 성능과 복합 상승효과를 성공적으로 증명하였다.

---

## 2. 이론적 배경

### 2.1 다물체 카오스 동역학의 기하학적 특성

다물체 카오스 동역학계는 보통 라그랑주 역학 등을 활용한 고차 비선형 미분 방정식으로 구조가 기술된다. 본 연구의 평가 지표로 활용된 이중 진자 역시 두 강체의 질량 역학과 운동 각도 제어를 포함하는 고전적 시스템이다. (구체적인 지배방정식 및 관련 변수 제원은 4.1절 실험 조건에서 상세 기술한다.) 해석적 고립해가 부재한 대다수 연속 카오스 시스템들이 수치 범용 접근 과정에서 겪는 동일한 민감도 문제를 야기한다.

### 2.2 각도 불연속성 극복을 위한 직교 평면 변환

심층신경망 목표 출력값으로 진자 링크의 각도 인벨로프(theta1, theta2)를 단순 채택할 시, 카오스계 특유의 연속 멀티 턴 회전에서 초래되는 '기하학적 각도 단절(angle wrapping, 2*pi에서 0으로 도약)' 문제가 야기된다. 이는 물리적 위치와 위상이 연속임에도 수치상 포맷에서 강제 단절이 띄워지는 현상으로 DNN의 훈련 성능을 치명적으로 붕괴시킨다.

따라서 각 실체 링크 팁의 평면 직교 좌표 (x, y) 시계열을 예측의 최종 표적으로 삼았다.

[수식 1]

    x_1 =  L_1 sin(theta_1)
    y_1 = -L_1 cos(theta_1)
    x_2 = x_1 + L_2 sin(theta_2)
    y_2 = y_1 - L_2 cos(theta_2)

좌표계 변환 접근은 위상 연속성을 보장할 뿐 아니라, 강체 봉 두 개의 길이가 L_1, L_2를 벗어나게 관측되지 않도록 하는 시스템 고유 물리 제약을 파인-튜닝 손실 구조로 자연스레 투영시킬 수 있는 연결고리가 된다.

### 2.3 유한 시간 리야프노프 지수 (FTLE)

리야프노프 지수(Lyapunov Exponent)는 좁은 위상 공간 주변의 초기 인접 궤적들이 서로 얼마나 빠른 비율의 기하급수적 발산-수렴을 내포하고 있는지 수학적으로 정량화한 지시자다.

주어진 시뮬레이터 진행 한계 시간 T에 대한 유한 시간 단위 인덱스 lambda_FTLE를 연산하기 위하여, 상태 초기 변수 x_0 공간 벡터에 극미 섭동 분산 epsilon을 주입하고 변형 기울기 텐서 행렬을 도출한다. 이후 코시-그린 텐서 최대 고유값인 lambda_max를 산출해 추적 궤적 발산 속도를 측정한다. 유도된 최대 고유치가 1 미만일 경우 거리가 수렴하는 평형 상태(비-카오스)를 나타낸다. 해당 상태 케이스들은 학습상 물리적 난포성이 낮다고 간주되므로 이 경우 lambda_max를 1로 하위 클리핑(clipping) 하여 불필요한 음수 영역을 제어하여 노이즈로 작용하지 않게 하였다.

[수식 2]

    lambda_FTLE = (1/T) ln( max(1.0, sqrt(lambda_max)) )


---

## 3. 제안 방법론

본 연구의 하드 궤적 제어형 훈련 파형 프레임워크는 (1) 사전 학습(Baseline) 기본기를 구축하는 단계와 (2) 에러-물리 복합 중요도 샘플링과 로드 제약 패널티를 삽입한 파인-튜닝 단계, 그리고 (3) 순수 예측 텐서 기반 극점 제어인 Focal Loss의 최종 혼합 단계로 구성된다.

전체적인 파이프라인 플로우 도식은 아래 그림 1과 같다. (주: Baseline 네트워크 제원 및 구조상 상세 수치는 4장 실험 셋업 영역에서 공통 기재하였다.)

[그림 1 삽입 위치: 제안 프레임워크의 전체 흐름도 (framework_flowchart.png). Phase 1: Baseline 측정 -> Phase 2: Error-FTLE Mixed-Importance 기반 샘플링 확률 부스팅 + 물리 제약 파인 튜닝 -> Phase 3: Focal Loss 기반 극한 오차 억제 튜닝]

### 3.1 예측 오차-FTLE 융합형 중요도 추출 확률 전략

기존 균등(Uniform) 확률 기반 샘플링 시, 메타모델 기울기 최적화 스텝은 다수 분포하는 '안정적이고 점진적인 궤적'의 오차를 소거함에 대부분의 업데이트 연산력이 소비된다. 반대 급부로 소수 빈도에 불과한 카오스 구간의 기울기 학습 파동은 그 거대한 평균화 흐름에 삼켜진다. 이를 타파하기 위해 WeightedRandomSampler 추출 개체의 기준 확률 가항치(w_i) 할당 매트릭스를 새롭게 구성하였다.

최종 적용된 확률 가중치 w_i는 앞서 선-학습된 모델 관점에서의 **‘현재 예측 오답률(Prediction Error)’**과 물리 수치 시뮬레이터 외부 관측을 통한 **‘본질적 시스템 요동 난이도(FTLE)’**의 승수 융합 공식으로 도출된다. 

**단계 1**: Baseline 관측 베이스 오차 시계열 예측 (prediction error_i 측정)
**단계 2**: 단발적인 초거대 오차 아웃라이어가 추출 파이프라인 확률을 과도하게 독점하는 현상을 진압하기 위해, 전체 백분위 99% 컷트라인에서 상한치 상쇄(Clipping) 가동.
**단계 3**: 이하의 다성분 복합 함수로 샘플링 가중승수 어레이를 최종 구축.

[수식 3]

    w_i = ( min(err_i, err_99percent) )^alpha  *  (1.0 + beta * lambda_FTLE_i)

가중 파라미터 팩터 인덱스인 alpha=0.6, beta=0.45는 실증 스윕 파라미터 테스트 추출 값이다. 에러 또는 FTLE 단일 지표에만 훈련 기회를 위임할 경우 초래되던 상호 약점 불균형을 해당 공식의 교차 상승 편향으로 봉쇄하여, 동역학 난해 케이스가 미니배치(Mini Batch)에 고빈도 로딩되도록 유도하였다.

### 3.2 시간 스텝별 발산 분기점 가중 함수 구조 개선

카오스 동역학계 시계열 진행에서 초기 오차의 잠재성이 중후반 발산 지점을 만나 궤멸적으로 분기한다. 전체 스텝 구간에 등간격 MSE를 부여할 경우 초반 안정 구간의 대다수 분산값이 잔차 스코어 누계액을 교란시킨다. 그러므로, 분기 지점 이후 구간에 대해 시간대별 가중 텀을 타격하는 변수를 설계했다.

[수식 4]

    tw(t) = 1.0     (t <= t_threshold)
    tw(t) = w_late  (t > t_threshold)

벤치마크 실험 관측치 기준인 도달 3.0초 시간 구간 단면을 t_threshold 로 삼아, 이 분기점 위로 w_late = 1.2의 페널티 부과율을 배정해 모델망의 뒷 시간 파동 예측 실패를 교정한다.

### 3.3 강체 파훼 방지용 물리 구속 안전장치 (Rod Constraint)

카타스트로피 극점 샘플에 집중하는 급진적인 확률 가중 편향은 전체 스페이스 데이터 커버리지에 구조적인 악영향을 발현시켜 "보통 난이도의 안정적 궤적 퀄리티 평균 스코어가 이탈하는" 역설 부작용 트리거를 지니게 된다. 이 손실은 대상 시스템 메커니즘을 규명하는 고유 정보(L1, L2 거리 제약)의 개입 플러그인을 통해 선방이 가능하다.

[수식 5]

    L_rod = E [ ( sqrt(x_1^2 + y_1^2) - L_1 )^2 + ( sqrt((x_2 - x_1)^2 + (y_2 - y_1)^2) - L_2 )^2 ]

기본 추세 타율성을 보조하기 위한 해당 기하학 형상 구속 제약식은 궤도 이탈을 직접 제재함과 더불어 타율 하락을 예방하고 공통 페널티 항목인 gamma_rod(=0.06) 파라미터로 최종 로스(Loss)단에 개입한다.

### 3.4 데이터 독립-포커싱 범용 Focal 오차 튜닝

위 시스템 고유 특성 분석과 물리 제약 편법(L_rod, FTLE 모수 등)과는 완전히 궤를 달리하는 독성(Agnostic) 어텐션 장치로써 객체 검출(Object detection) 신경망에서 영감을 받은 구조 Focal Target을 연속형 시계열 회귀 모델링에 이식하였다.

[수식 6]

    w_focal = (|e| + epsilon)^gamma_focal

본 구조는 잔차 관측 e의 절댓값 규모 자릿수에만 전적으로 의존한다 (epsilon=1e-3, gamma_focal=0.5 사용). 즉, 지배방정식이 무엇이든, 진자 시스템의 자유도가 몇 도이든 아무 상관 없이 입력되는 오차 배열 벡터 자체에서 하드 극점을 제동한다. 그러므로 이 기법은 여타 다른 복합 물리 시뮬레이션에서도 이식이 자유로운 보편적 메타 모델링 안전장치 역할을 한다.

최종 목표 함의는 이러한 모든 독립 파이프라인 제약식의 총합으로 조립된다:

[수식 7]

    L_total = E [ w_focal * e^2 * tw ] + gamma_rod * L_rod
'''

text = re.sub(r'## 1\. 서론.*?## 4\. 실험 조건', sec1_3 + '\n\n---\n\n\n## 4. 실험 조건', text, flags=re.DOTALL)

# --- 3. References ---
refs = '''[8] A. Rasheed, O. San, and T. Kvamsdal, "Digital Twin: Values, Challenges and Enablers From a Modeling Perspective," IEEE Access, Vol. 8, pp. 21980-22012, 2020.

[9] Y. Yang, K. Zha, Y. Chen, H. Wang, and D. Katabi, "Delving into Deep Imbalanced Regression," in International Conference on Machine Learning (ICML), pp. 11842-11851, 2021.

[10] P. Branco, L. Torgo, and R. P. Ribeiro, "SMOGN: a pre-processing approach for imbalanced regression," in Proceedings of the 1st International Workshop on Learning with Imbalanced Domains: Theory and Applications, pp. 36-50, 2017.'''

text = re.sub(r'\[8\] \[.*?\]', refs, text)

with open(path, 'w', encoding='utf-8') as f:
    f.write(text)

print("Modification complete.")
