# 태양광 발전 출력 예측 및 머신러닝 회귀 모델 성능 비교

## 1. 프로젝트 소개

본 프로젝트는 두 태양광 발전소의 인버터별 발전 데이터와 기상 센서 데이터를 결합하여 발전소 단위의 교류 발전 출력(`AC_POWER`)을 예측하는 머신러닝 프로젝트이다. 기온, 태양광 패널 온도, 일사량, 측정 시간 등의 정보를 활용하여 세 가지 회귀 모델을 학습하고, MAE, RMSE, 결정계수(R²)를 기준으로 성능을 비교한다.

- 실행 파일: `기학실 과제 (2)(2).ipynb`
- 실행 방식: Jupyter Notebook 또는 VS Code의 Jupyter 환경
- 예측 대상: 동일 측정 시각에 기록된 발전소 전체 인버터의 `AC_POWER` 합계
- 사용 모델: Linear Regression, Random Forest Regressor, CatBoost Regressor
- 데이터 분할: 날짜 기준 학습 70%, 검증 30% (행 개수 기준이 아님)

> 본 프로젝트는 같은 시각의 기상 관측값을 이용하여 출력을 추정한다. 미래 기상값 없이 일정 시간 후의 출력을 예측하는 별도의 다중 시점 예보 모델은 구현하지 않았다.

## 2. 실행 환경 및 라이브러리

원본 노트북에 저장된 실행 환경은 Windows, Anaconda, Python 3.13.9(ipykernel)이다. 아래 라이브러리가 설치된 Python 환경에서 실행할 수 있다. 새 환경을 구성하는 경우 Python 3.11 또는 3.12도 선택할 수 있으나, 해당 환경에서의 전체 재실행은 별도로 검증하지 않았다.

| 라이브러리 | 용도 |
| --- | --- |
| pandas | CSV 로드, 결측치 확인, 데이터 집계 및 결합 |
| numpy | 수치 연산 및 RMSE 계산 |
| matplotlib | 박스플롯, 산점도, 선 그래프, 막대그래프 |
| scikit-learn | 날짜 분할, LabelEncoder, 선형회귀, 랜덤포레스트, 평가지표 |
| catboost | CatBoost 회귀 모델 |
| jupyter, ipykernel | 노트북 실행 환경 |
| os, zipfile | 파일 목록 확인 및 압축 해제(Python 기본 라이브러리) |

원본 노트북에서 확인 가능한 패키지 버전은 pandas 2.3.3, numpy 2.3.5, matplotlib 3.10.6, catboost 1.2.10이다. scikit-learn 버전은 원본 출력에 기록되어 있지 않다. 버전 차이에 따라 결과가 소폭 달라질 수 있다.

## 3. 데이터 다운로드 및 파일 준비

노트북만으로는 실행할 수 없으며 발전 데이터 및 기상 데이터가 포함된 ZIP 파일이 필요하다.

### 3.1 데이터 다운로드

노트북의 CSV 파일명과 일치하는 공개 데이터셋은 다음과 같다.

- 데이터셋: Solar Power Generation Data (Ani Kannal)
- 다운로드: <https://www.kaggle.com/datasets/anikannal/solar-power-generation-data>

1. 위 Kaggle 페이지에 접속한다.
2. 필요한 경우 로그인한 후 `Download` 버튼을 눌러 데이터 전체를 다운로드한다.
3. 다운로드한 ZIP 파일의 이름을 `archive.zip`으로 변경한다. 이미 같은 이름이면 변경할 필요가 없다.
4. 노트북과 `archive.zip`을 동일한 폴더에 저장한다.
5. ZIP 파일 내부에 다음 CSV 파일 4개가 바로 들어 있는지 확인한다.

| 파일명 | 설명 |
| --- | --- |
| `Plant_1_Generation_Data.csv` | 발전소 1의 인버터별 발전 및 출력 데이터 |
| `Plant_1_Weather_Sensor_Data.csv` | 발전소 1의 기온, 패널 온도 및 일사량 데이터 |
| `Plant_2_Generation_Data.csv` | 발전소 2의 인버터별 발전 및 출력 데이터 |
| `Plant_2_Weather_Sensor_Data.csv` | 발전소 2의 기온, 패널 온도 및 일사량 데이터 |

### 3.2 실행 전 폴더 구조

예를 들어 `solar_project`라는 폴더를 생성한 후 아래와 같이 파일을 배치한다.

```text
solar_project/
├── README.md
├── 기학실 과제 (2)(2).ipynb
└── archive.zip
```

코드가 실행되면 `zipfile`을 이용해 `solar_data` 폴더를 만들고 CSV를 자동으로 압축 해제한다.

### 3.3 압축 해제 후 폴더 구조

```text
solar_project/
├── README.md
├── 기학실 과제 (2)(2).ipynb
├── archive.zip
└── solar_data/
    ├── Plant_1_Generation_Data.csv
    ├── Plant_1_Weather_Sensor_Data.csv
    ├── Plant_2_Generation_Data.csv
    └── Plant_2_Weather_Sensor_Data.csv
```

이미 CSV 파일을 직접 내려받았다면 `solar_data` 폴더 안에 위 4개 파일을 넣고 노트북의 압축 해제 셀만 건너뛰어도 된다. 그 다음 파일 목록 확인 셀부터 진행한다.

## 4. 코드 실행 방법

### 방법 A. VS Code에서 실행하기 (Windows)

1. Python 또는 Anaconda가 설치되어 있는지 확인한다.
2. VS Code의 확장(Extensions, `Ctrl+Shift+X`)에서 Microsoft의 **Python** 및 **Jupyter** 확장을 설치한다.
3. VS Code에서 `File > Open Folder`를 선택하고 앞서 만든 `solar_project` 폴더를 연다.
4. `Terminal > New Terminal`을 선택한다. 새 conda 환경을 사용할 경우 Anaconda Prompt에서 다음 명령을 순서대로 실행해도 된다.

   ```bash
   conda create -n solar_ml python=3.12 -y
   conda activate solar_ml
   python -m pip install pandas numpy matplotlib scikit-learn catboost jupyter ipykernel
   ```

   기존 Anaconda 환경을 사용한다면 새 환경 생성은 생략하고 해당 환경에서 마지막 설치 명령만 실행한다.

5. 탐색기에서 `기학실 과제 (2)(2).ipynb` 파일을 연다.
6. 노트북 오른쪽 상단의 `Select Kernel`을 클릭한 뒤 설치를 진행한 Python 환경(예: `solar_ml` 또는 기존 Anaconda 환경)을 선택한다.
7. 첫 번째 셀을 실행하면 `%pip install catboost`가 실행된다. 필요한 패키지가 이미 설치되어 있다면 `Requirement already satisfied`가 출력될 수 있으며, 이는 오류가 아니다. 설치 후 패키지를 불러오지 못하면 커널을 재시작한다.
8. 노트북 상단의 `Run All`을 눌러 모든 셀을 위에서 아래로 실행한다. 개별 셀을 확인하며 진행하려면 `Shift+Enter`를 사용한다.
9. 마지막 성능 비교 표와 최적 모델 출력이 나타나는지 확인하고 `Ctrl+S`로 저장한다.

### 방법 B. Jupyter Notebook에서 실행하기

1. Anaconda Prompt(또는 Python을 실행할 수 있는 터미널)를 연다.
2. 필요한 라이브러리를 설치한다.

   ```bash
   python -m pip install pandas numpy matplotlib scikit-learn catboost jupyter ipykernel
   ```

3. 노트북과 ZIP 파일을 저장한 폴더로 이동한다. 아래 경로는 예시이므로 실제 폴더 경로로 바꾼다.

   ```bat
   cd /d "C:\Users\사용자이름\Desktop\solar_project"
   jupyter notebook
   ```

   `cd /d`는 Anaconda Prompt 또는 Windows 명령 프롬프트 기준이다. PowerShell에서는 `cd "실제 폴더 경로"`를 사용한다.

4. 브라우저의 Jupyter 파일 목록에서 `기학실 과제 (2)(2).ipynb`를 선택한다.
5. Python 3 커널을 선택하고 `Run All` 또는 `Run > Run All Cells`를 실행한다(버전에 따라 메뉴 이름이 다를 수 있음).
6. 모든 셀의 실행이 완료되면 출력 결과를 확인한다.

### 실행 전 작업 경로 확인 (필요시)

노트북에 임시 코드 셀을 추가하여 다음 코드를 실행한다.

```python
import os
import sys

print('현재 작업 폴더:', os.getcwd())
print('Python 경로:', sys.executable)
print('ZIP 존재 여부:', os.path.isfile('archive.zip'))
```

`archive.zip`을 사용하는 경우 마지막 결과가 `True`여야 한다. `False`라면 ZIP 파일 위치와 현재 작업 폴더가 같은지 확인한다.

## 5. 전체 코드 실행 순서 및 설명

아래 셀 번호는 노트북의 위에서부터 첫 번째 코드 셀을 1번으로 계산한 번호이다. 중간 셀만 먼저 실행하면 이전 셀에서 생성하는 변수가 없어 오류가 발생할 수 있다.

| 셀 | 실행 내용 | 주요 코드 및 결과 |
| --- | --- | --- |
| 1~2 | 패키지 설치 및 라이브러리 불러오기 | `%pip install catboost`, `import` |
| 3~4 | ZIP 압축 해제 및 파일 확인 | `zipfile.ZipFile`, `os.listdir()` |
| 5~9 | CSV 파일 4개 로드 및 미리 보기 | `pd.read_csv()`, `.head()` |
| 10~11 | 날짜 형식 통일 및 결측치·중복 확인 | `pd.to_datetime()`, `.isnull()`, `.duplicated()` |
| 12 | 발전소 단위 출력 집계 | `groupby()`, `agg()`, 전체 인버터 관측 여부 확인 |
| 13~16 | 발전·기상 데이터 결합, 불필요한 열 제거 및 결측치 재확인 | `pd.merge()`, `pd.concat()`, `sort_values()`, `drop()` |
| 17~20 | 음수값 제거, 이상치 확인 및 상관관계 분석 | 조건 필터링, 박스플롯, `corr()`, 산점도 |
| 21~22 | 특성공학 및 시간대별 출력 시각화 | `HOUR`, `MINUTE`, `TEMP_DIFF`, `TEMP_IRR` 생성 |
| 23~25 | 날짜 기준 데이터 분할, 발전소 ID 인코딩, 입력과 목표 변수 분리 | `train_test_split()`, `LabelEncoder`, `x_train`, `y_train` |
| 26 | 선형회귀 모델 학습 및 평가 | `LinearRegression()` |
| 27 | 랜덤포레스트 모델 학습 및 평가 | `RandomForestRegressor()` |
| 28 | CatBoost 모델 학습 및 평가 | `CatBoostRegressor()` |
| 29~31 | 모델 성능 비교 및 최적 모델 선정 | `result`, R² 비교 막대그래프, `best` |

마지막 32번 셀은 비어 있으며 실행하지 않아도 된다.

### 5.1 데이터 불러오기 및 전처리

- `gen1`, `gen2`: 발전소 1, 2의 인버터별 발전 데이터
- `weather1`, `weather2`: 발전소 1, 2의 기상 센서 데이터
- 발전소 1의 발전 데이터는 `%d-%m-%Y %H:%M` 형식을 지정하여 날짜를 변환하고 나머지 데이터도 `datetime` 형태로 변환한다.
- 원본 코드에서는 결측치 및 완전히 동일한 중복 행의 개수를 확인한다. 저장된 실행 결과에서는 모두 0이므로 별도 결측치 대체나 `drop_duplicates()`는 수행하지 않는다.

### 5.2 인버터별 데이터를 발전소 단위로 변환

동일한 `DATE_TIME`과 `PLANT_ID`에 해당하는 인버터들의 `AC_POWER`를 합산한다. 일부 인버터의 기록이 빠져 있으면 발전소 전체 출력이 실제보다 작게 집계될 수 있으므로 다음 조건을 모두 만족하는 시점만 사용한다.

- `COUNT`: 해당 시각의 서로 다른 인버터 수가 전체 인버터 수와 같아야 한다.
- `VALID`: 해당 시각의 결측치가 아닌 출력 관측값 수가 전체 인버터 수와 같아야 한다.

이후 집계 검사용 `COUNT`, `VALID` 열을 삭제한다.

### 5.3 발전 데이터와 기상 데이터 통합

`DATE_TIME`과 `PLANT_ID`를 기준으로 발전 데이터와 기상 데이터를 내부 조인(`inner join`)한다. 두 발전소의 데이터를 `pd.concat()`으로 통합하고 시간 순서로 정렬한다. 기상 센서의 `SOURCE_KEY`는 제거한다.

### 5.4 탐색적 데이터 분석(EDA)

- 음수인 발전 출력과 음수 일사량을 제외한다. 원본 코드의 일사량 조건은 결측값을 허용하므로 결측치가 존재하는 다른 데이터를 쓸 경우 추가 처리가 필요하다.
- 기온, 패널 온도, 일사량의 박스플롯을 그려 이상치 분포를 확인한다. 박스플롯의 IQR 경계 밖 값을 자동 삭제하거나 보간하지는 않는다.
- 상관계수와 산점도를 통해 기상 변수와 발전 출력의 관계를 확인한다.
- 시간대별 평균 발전 출력을 선 그래프로 나타낸다.

### 5.5 특성공학 및 모델 입력 변수

최종 독립변수는 총 8개이며 종속변수는 `AC_POWER`이다.

| 구분 | 변수명 | 설명 |
| --- | --- | --- |
| 입력 | `PLANT_ID` | 발전소 식별 번호를 LabelEncoder로 변환한 값 |
| 입력 | `AMBIENT_TEMPERATURE` | 주변 기온 |
| 입력 | `MODULE_TEMPERATURE` | 태양광 패널 온도 |
| 입력 | `IRRADIATION` | 일사량 |
| 입력 | `HOUR` | 측정 시각의 시(0~23) |
| 입력 | `MINUTE` | 측정 시각의 분 |
| 입력 | `TEMP_DIFF` | 패널 온도 - 주변 기온 |
| 입력 | `TEMP_IRR` | 일사량 × 패널 온도 |
| 목표 | `AC_POWER` | 발전소 전체 교류 발전 출력 |

`DATE_TIME`, `DATE`는 분할 및 특성 생성에만 사용하고 모델 입력에서는 제거한다. `StandardScaler`를 import하지만 원본 코드에서는 실제 표준화를 적용하지 않는다.

### 5.6 학습 및 검증 데이터 분할

전체 날짜를 오름차순 정렬한 후 `train_test_split(dates, test_size=0.3, shuffle=False)`를 사용한다. 앞쪽 날짜 약 70%는 학습용, 뒤쪽 날짜 약 30%는 검증용으로 사용한다. 날짜가 겹치지 않게 하여 과거 데이터로 학습하고 이후 데이터로 검증한다. 날짜별 관측 행 수가 다르므로 실제 행 수 비율은 70:30과 다를 수 있다.

원본 실행 결과:

```text
train.shape : (3302, 11)
valid.shape : (2110, 11)
```

발전소 ID의 인코더는 학습 데이터에서 `fit_transform()`하고, 검증 데이터에는 같은 인코더로 `transform()`한다. 이후 입력 변수(`x_train`, `x_valid`)와 목표 변수(`y_train`, `y_valid`)를 분리한다.

### 5.7 회귀 모델 학습

| 모델 | 하이퍼파라미터 |
| --- | --- |
| Linear Regression | 기본 설정 |
| Random Forest | `n_estimators=100`, `max_depth=10`, `random_state=42` |
| CatBoost | `depth=6`, `iterations=500`, `learning_rate=0.1`, `random_seed=42`, `verbose=False` |

각 모델에 대해 `fit(x_train, y_train)`으로 학습한 다음 `predict(x_valid)`로 검증 데이터의 출력을 예측한다. CatBoost는 `verbose=False`이므로 학습 중 로그가 표시되지 않을 수 있다.

## 6. 실행 결과 확인

### 6.1 성능 평가 지표

| 평가지표 | 의미 | 좋은 성능의 기준 |
| --- | --- | --- |
| MAE | 실제 출력과 예측 출력의 절대 오차 평균 | 작을수록 좋음 |
| RMSE | 오차 제곱 평균의 제곱근 (큰 오차에 더 민감함) | 작을수록 좋음 |
| R² | 실제 출력의 변동을 모델이 얼마나 설명하는지를 나타내는 결정계수 | 1에 가까울수록 좋음 |

### 6.2 모델별 성능 비교

다음 수치는 제출된 노트북에 이미 저장된 실행 결과이며, 소수점 아래 일부를 반올림하였다.

| 모델 | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 1087.933579 | 2037.686450 | 0.919367 |
| Random Forest | 504.956151 | 1439.187004 | 0.959777 |
| CatBoost | 532.575897 | 1468.166523 | 0.958141 |

원본 노트북의 마지막 셀에서는 다음 코드로 가장 높은 R²를 가진 모델을 선택한다.

```python
best = result.loc[result['R2'].idxmax()]
print(best)
```

예상 출력(원본 저장 결과):

```text
Model    Random Forest
MAE         504.956151
RMSE       1439.187004
R2            0.959777
Name: 1, dtype: object
```

세 모델 중 랜덤포레스트가 가장 높은 R²와 가장 낮은 MAE, RMSE를 기록했다. R² 약 0.9598은 검증 데이터 출력 변동의 약 96%를 설명한다는 의미이며 분류 정확도 96%와는 다른 개념이다. 동일 검증 데이터에서 모델을 비교하고 선택했으므로 독립적인 최종 테스트 성능으로 해석하지 않는다.

### 6.3 생성되는 시각화 및 출력

| 출력 | 확인 내용 |
| --- | --- |
| 기상 변수 박스플롯 3개 | 기온, 패널 온도, 일사량의 분포 및 이상치 후보 |
| 상관계수 표 | 기상 변수와 발전 출력 사이의 상관관계 |
| Irradiation vs AC Power | 일사량과 발전 출력의 관계 |
| Hourly Solar Power | 시간대별 평균 발전 출력 변화 |
| R2 Score Comparison | 세 회귀 모델의 결정계수 비교 |
| 최적 모델 정보 | 결정계수가 가장 높은 모델과 해당 평가 지표 |

모든 결과는 노트북의 각 코드 셀 아래에 표시된다. 원본 코드는 모델, 평가 표 또는 그래프를 별도 파일로 저장하지 않는다. 실행 후 노트북을 저장하면 출력 결과도 함께 저장된다.

성능 비교 표를 CSV로 추가 저장하고 싶은 경우 모든 셀이 실행된 뒤 아래 코드를 새 셀에서 실행한다(선택 사항).

```python
result.to_csv('model_results.csv', index=False, encoding='utf-8-sig')
```

## 7. 실행 중 발생할 수 있는 오류 및 해결 방법

| 오류 또는 증상 | 원인 및 해결 방법 |
| --- | --- |
| `ModuleNotFoundError: No module named 'catboost'` | 현재 커널에 CatBoost가 설치되지 않은 경우. 노트북 셀에서 `%pip install catboost` 실행 후 커널 재시작. |
| `ModuleNotFoundError: No module named 'sklearn'` | `%pip install scikit-learn` 실행. 설치 패키지명은 `scikit-learn`, import 이름은 `sklearn`이다. |
| `ModuleNotFoundError` (pandas, numpy, matplotlib) | 현재 노트북 셀에서 `%pip install pandas numpy matplotlib` 실행 후 커널 재시작. |
| `FileNotFoundError: ... 'archive.zip'` | ZIP 파일명과 위치를 확인한다. `os.getcwd()` 및 `os.listdir()`로 현재 폴더를 확인한다. |
| `FileNotFoundError: ... 'solar_data/Plant_1_Generation_Data.csv'` | 압축이 해제되지 않았거나 CSV가 하위 폴더에 들어 있는 경우. 4개 CSV 파일이 `solar_data` 바로 아래에 위치하도록 정리한다. |
| `BadZipFile` | 실제 ZIP 파일인지 확인하고 손상된 경우 다시 다운로드한다. |
| `NameError: name 'df' is not defined` | 앞부분의 셀을 실행하지 않은 경우. 커널 재시작 후 위에서부터 `Run All`을 실행한다. |
| `ValueError` (날짜 변환) | CSV 형식이 원본과 다를 수 있다. `gen1['DATE_TIME'].head()`를 확인하고 해당 날짜 형식과 변환 코드가 일치하는지 확인한다. |
| `KeyError` | 필요한 열이 누락되었거나 다른 CSV 파일을 불러온 경우. `.columns`로 열 이름을 확인한다. |
| `Input X contains NaN` | 원본과 다른 데이터에 결측치가 존재할 수 있다. 입력 데이터의 `.isnull().sum()`을 확인하고 학습·검증 간 데이터 누수가 없도록 결측치를 처리한 뒤 재실행한다. |
| 학습 중 실행 표시가 계속됨 | 랜덤포레스트와 CatBoost는 데이터 및 컴퓨터 환경에 따라 학습 시간이 달라질 수 있다. 커널 실행 상태를 확인한다. |
| 설치했는데 계속 import 오류가 발생함 | VS Code에서 선택한 커널과 패키지를 설치한 Python 환경이 다를 수 있다. `sys.executable`을 확인하고 올바른 커널을 선택한다. |

## 8. 재현 및 제출 시 유의사항

- 노트북과 `archive.zip`을 동일한 폴더에 배치하거나 `solar_data` 폴더에 CSV 파일 4개를 준비한다.
- 모든 셀을 위에서 아래 순서대로 실행한다. 커널을 재시작하면 기존 변수는 사라진다.
- 원본 데이터 및 코드와 라이브러리 버전이 동일할수록 결과 재현에 유리하다.
- 원본 코드에는 별도의 테스트 데이터, 교차검증, GridSearchCV 또는 학습된 모델 파일 저장 기능이 포함되어 있지 않다.
- 제출 시 노트북 및 README.md를 함께 제공하고, 원본 데이터 파일을 포함할 수 없다면 데이터 다운로드 링크와 파일 배치 방법을 안내한다.
- 이 README는 제공된 노트북의 전체 코드와 저장된 실행 결과를 바탕으로 작성하였다. 원본 ZIP/CSV 파일은 함께 제공되지 않아 이번 문서 작성 과정에서 모델 학습을 새로 실행해 결과를 검증하지는 않았다.

## 9. 데이터 출처

Ani Kannal, *Solar Power Generation Data*, Kaggle.

<https://www.kaggle.com/datasets/anikannal/solar-power-generation-data>

노트북에 출처 URL이 별도로 기재되어 있지 않아, 위 링크는 코드에서 사용하는 4개 CSV 파일명과 데이터 구성이 일치하는 공개 데이터셋을 확인하여 기재하였다.
