# 원고 선반영 항목 추적

이 문서는 원고에는 먼저 반영했지만, 코드 수정 또는 결과 재실행이 아직 필요한 항목을 추적하기 위한 문서이다.
아래 항목은 최종 제출 전 코드, 결과 파일, 표, 그림, 본문 해석이 서로 일치하는지 다시 확인해야 한다.

## 1. 오차-FTLE 샘플링 가중치 결합식 통일

- 상태: 선반영
- 원고 위치:
  - `논문작성/full_paper_draft_v3.md` 3.1절, 샘플 추출 가중치 설명
  - `논문작성/full_paper_draft_v3.md` Table 4, `Sample weighting form`
  - `논문작성/full_paper_draft_v4.md` 3.1절, 샘플 추출 가중치 설명
  - `논문작성/full_paper_draft_v4.md` Table 4, `Sample weighting form`
- 선반영 내용:
  - 이중 진자와 로렌츠 보조 벤치마크 모두 식 (6)의 동일한 결합식, 즉 `Error power × FTLE factor`를 사용한다고 원고에 반영하였다.
  - 벤치마크별 차이는 가중치 결합 방식이 아니라 `batch size`, 시간 가중 계수, 최대 epoch 등 세부 학습 조건에 두는 것으로 정리하였다.
- 아직 필요한 작업:
  - `lorenz_pipeline.py`의 로렌츠 샘플링 가중치 계산을 식 (6)과 같은 곱셈형 결합식으로 수정한다.
  - 로렌츠 baseline 이후 proposed 학습을 다시 실행한다.
  - `results_lorenz`의 성능표, CDF, FTLE-오차 분석, 대표 궤적/거리 지표를 재생성한다.
  - `full_paper_draft_v3.md` 및 `full_paper_draft_v4.md`의 로렌츠 결과 수치와 해석을 재실행 결과에 맞춰 갱신한다.
- 주의:
  - 현재 원고 문장은 최종 방법론 의도에 맞춘 선반영이다.
  - 기존 로렌츠 결과는 이전 가중합 기반 결합식으로 생성된 결과일 수 있으므로, 재실행 전에는 code-backed claim으로 보고하면 안 된다.

## 2. 시간 가중 함수의 점진 증가식

- 상태: 선반영 후보 / 판단 필요
- 원고 위치:
  - `논문작성/full_paper_draft_v3.md` 3.2절, 식 (7)
- 원고 내용:
  - `r_th` 이후 `s(u)=3u²−2u³` 형태의 smoothstep 함수를 사용하여 시간 가중치가 후반부로 갈수록 점진적으로 증가한다고 설명한다.
- 현재 코드 근거:
  - `ablation_no_rod.py`는 `tw[:, 300:, :] *= beta_time` 형태로 특정 시점 이후 모든 후반부 시점에 같은 상수 배율을 곱한다.
  - `lorenz_pipeline.py`도 `tw[:, TIME_WEIGHT_START:, :] *= beta_time` 형태의 step weighting을 사용한다.
- 아직 필요한 작업:
  - 최종 방법론을 원고처럼 smoothstep 시간 가중으로 둘지, 현재 코드처럼 step weighting으로 둘지 결정한다.
  - smoothstep을 최종 방법론으로 채택할 경우, 이중 진자와 로렌츠 학습 코드를 모두 수정하고 결과를 재실행해야 한다.
  - 현재 step weighting을 유지할 경우, `full_paper_draft_v3.md`의 식 (7)과 "점진적으로 증가" 표현을 step weighting 설명으로 되돌려야 한다.
- 주의:
  - 현재 식 (7)은 실행된 코드와 일치하지 않으므로, 재실행 또는 원고 수정 전에는 code-backed claim으로 보고하면 안 된다.

## 3. 이중 진자 시간 가중 계수 β_time

- 상태: 불일치 / 선반영 여부 미확정
- 원고 위치:
  - `논문작성/full_paper_draft_v3.md` Table 4, `β_time`
- 원고 내용:
  - 점 질량 이중 진자 벤치마크의 `β_time`을 `1.5`로 제시한다.
- 현재 코드 근거:
  - `ablation_no_rod.py`의 `BETA_TIME`은 `1.2`이다.
  - 로렌츠의 `BETA_TIME`도 `lorenz_pipeline.py`에서 `1.2`이다.
- 아직 필요한 작업:
  - 이중 진자 최종 재실행에서 `β_time=1.5`를 사용할 계획인지 확인한다.
  - `β_time=1.5`를 최종 방법론으로 채택할 경우, 이중 진자 재가중 학습과 ablation 결과를 재실행하고 Table 5--7 및 관련 해석을 갱신해야 한다.
  - 기존 실행 조건을 유지할 경우, Table 4의 이중 진자 `β_time`을 `1.2`로 수정해야 한다.
- 주의:
  - 현재 결과 CSV의 Table 5--7 수치는 원고 표와 대체로 일치하지만, 해당 결과가 `β_time=1.5`로 생성되었다는 근거는 현재 코드에서 확인되지 않았다.
