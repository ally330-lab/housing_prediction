"""월세 원본 자료에서 예측용 추가 피처를 만들고 성능을 비교합니다."""

# 큰 원본 데이터프레임을 사용한 뒤 메모리를 회수할 때 사용합니다.
import gc
import time
from pathlib import Path

# 그래프를 화면 대신 PNG 파일로 저장하도록 설정합니다.
import matplotlib

matplotlib.use("Agg")

# 표 데이터 처리, 수치 계산, 그래프 작성에 사용합니다.
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 누락값 대체와 모델 성능 평가에 필요한 도구를 불러옵니다.
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# train.py의 날짜 분할 함수를 사용해 기존과 같은 학습·검증 기준을 지킵니다.
from train import split_by_contract_date


# 이 파일이 있는 폴더를 기준으로 데이터와 결과의 위치를 정합니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILES = [
    BASE_DIR / "서울특별시_전월세가_2024.csv",
    BASE_DIR / "서울특별시_전월세가_2025.csv",
]
RENT_CLEAN_FILE = BASE_DIR / "rent_clean.csv"
ENHANCED_FILE = BASE_DIR / "rent_enhanced.csv"
TUNING_RESULTS_FILE = BASE_DIR / "results" / "tuning_results.csv"
RESULTS_FILE = BASE_DIR / "results" / "feature_engineering_results.csv"
FIGURES_DIR = BASE_DIR / "figures"
FIGURE_FILE = FIGURES_DIR / "11_feature_engineering_validation_r2.png"

# rent_clean.csv와 동일한 월세 입력 변수, 계약일, 예측 대상을 지정합니다.
BASE_FEATURES = [
    "자치구명",
    "법정동명",
    "임대면적",
    "보증금(만원)",
    "건축년도",
    "건물용도",
    "계약연도",
]
DATE_COLUMN = "계약일"
TARGET_COLUMN = "임대료(만원)"
CORE_COLUMNS = BASE_FEATURES + [DATE_COLUMN, TARGET_COLUMN]

# 원본 CSV에서 실제로 확인한 컬럼명입니다.
SOURCE_RENT_TYPE_COLUMN = "전월세구분"
SOURCE_FLOOR_COLUMN = "층"
SOURCE_CONTRACT_TYPE_COLUMN = "신규계약구분"
ALLOWED_BUILDING_TYPES = ["아파트", "연립다세대", "단독다가구", "오피스텔"]
UNKNOWN_CATEGORY = "정보없음"

# 기존 튜닝에서 선정한 랜덤 포레스트 설정을 모든 실험에서 동일하게 사용합니다.
RANDOM_FOREST_PARAMETERS = {
    "n_estimators": 150,
    "max_depth": 32,
    "min_samples_leaf": 5,
    "max_features": 0.5,
    "random_state": 42,
    "n_jobs": 2,
}

# 기능별로 비교할 입력 변수 목록입니다.
FLOOR_FEATURES = ["층수", "층수정보유무"]
CONTRACT_TYPE_FEATURES = ["신규계약구분"]
AGE_DEPOSIT_FEATURES = ["건물연식", "면적당보증금(만원/㎡)"]
MONTH_REGION_FEATURES = ["계약월", "세부지역"]


def load_csv(file_path: Path) -> tuple[pd.DataFrame, str]:
    """cp949를 우선 사용하고, 실패하면 UTF-8 인코딩으로 원본을 읽습니다."""
    for encoding in ("cp949", "utf-8-sig", "utf-8"):
        try:
            return (
                pd.read_csv(file_path, encoding=encoding, low_memory=False),
                encoding,
            )
        except UnicodeDecodeError:
            continue

    raise UnicodeError(
        f"{file_path.name} 파일을 cp949 또는 UTF-8 인코딩으로 읽을 수 없습니다."
    )


def validate_source_columns(data: pd.DataFrame) -> None:
    """원본에 필요한 컬럼이 있는지 확인하고 없으면 구체적으로 알립니다."""
    required_columns = set(
        CORE_COLUMNS
        + [
            SOURCE_RENT_TYPE_COLUMN,
            SOURCE_FLOOR_COLUMN,
            SOURCE_CONTRACT_TYPE_COLUMN,
            "건축년도",
        ]
    )
    # 계약연도는 원본 컬럼이 아니라 실제 계약일에서 계산합니다.
    required_columns.discard("계약연도")
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "원본 CSV에 필요한 컬럼이 없습니다: "
            + ", ".join(sorted(missing_columns))
        )


def read_and_combine_sources() -> pd.DataFrame:
    """두 원본 CSV를 읽고 기존 전처리와 같은 완전 중복 제거를 수행합니다."""
    missing_files = [path.name for path in INPUT_FILES if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "프로젝트 폴더에서 원본 CSV를 찾을 수 없습니다: "
            + ", ".join(missing_files)
        )

    loaded_data = []
    for file_path in INPUT_FILES:
        data, encoding = load_csv(file_path)
        print(
            f"{file_path.name}: {len(data):,}행, {len(data.columns)}열 "
            f"({encoding} 인코딩)"
        )
        print(f"원본 컬럼: {list(data.columns)}")
        loaded_data.append(data)

    # 두 연도 파일의 컬럼 구성과 순서가 같아야 같은 방법으로 합칠 수 있습니다.
    expected_columns = list(loaded_data[0].columns)
    if any(list(data.columns) != expected_columns for data in loaded_data[1:]):
        raise ValueError("두 원본 CSV의 컬럼 구성이나 순서가 서로 다릅니다.")
    validate_source_columns(loaded_data[0])

    # 기존 전처리와 동일하게 모든 원본 컬럼 값이 같은 행만 중복으로 봅니다.
    combined = pd.concat(loaded_data, ignore_index=True)
    del loaded_data
    gc.collect()

    before_deduplication = len(combined)
    duplicate_count = int(combined.duplicated().sum())
    combined = combined.drop_duplicates()
    print("\n[원본 통합 및 완전 중복 제거]")
    print(f"통합 전 행 수: {before_deduplication:,}")
    print(f"모든 원본 컬럼이 같아 제거한 중복 행 수: {duplicate_count:,}")
    print(f"중복 제거 후 행 수: {len(combined):,}")
    return combined


def create_enhanced_data(source_data: pd.DataFrame) -> pd.DataFrame:
    """기존 전처리 기준을 그대로 적용하고 추가 변수를 행마다 만듭니다."""
    # 월세만 남긴 뒤 실제 계약일을 날짜로 변환해 계약연도를 계산합니다.
    monthly = source_data.loc[
        source_data[SOURCE_RENT_TYPE_COLUMN].eq("월세")
    ].copy()
    del source_data
    gc.collect()

    parsed_dates = pd.to_datetime(
        monthly[DATE_COLUMN].astype("string"),
        format="%Y%m%d",
        errors="coerce",
    )
    monthly[DATE_COLUMN] = parsed_dates
    monthly["계약연도"] = parsed_dates.dt.year

    # 기존 전처리와 같은 숫자형 변환을 적용합니다.
    for column in [
        "임대면적",
        "보증금(만원)",
        TARGET_COLUMN,
        "건축년도",
        SOURCE_FLOOR_COLUMN,
    ]:
        monthly[column] = pd.to_numeric(monthly[column], errors="coerce")

    # rent_clean.csv를 만들 때 사용한 서비스 분석 범위와 정확히 같은 조건입니다.
    # 이 조건은 오류 거래를 판정하는 규칙이 아니라 프로젝트의 분석 범위입니다.
    in_existing_scope = (
        monthly["계약연도"].isin([2024, 2025])
        & monthly["임대면적"].between(10, 40)
        & monthly["보증금(만원)"].between(0, 10000)
        & monthly[TARGET_COLUMN].gt(0)
        & monthly[TARGET_COLUMN].le(200)
        & monthly["건축년도"].ge(1900)
        & monthly["건축년도"].le(monthly["계약연도"])
        & monthly["건물용도"].isin(ALLOWED_BUILDING_TYPES)
    )

    # 기존 rent_clean.csv와 같은 필수 컬럼만 기준으로 결측 행을 제거합니다.
    # 층수나 계약 유형의 결측은 이 단계에서 행을 제거하는 조건에 넣지 않습니다.
    scoped = monthly.loc[in_existing_scope].copy()
    rows_in_scope = len(scoped)
    scoped = scoped.dropna(subset=CORE_COLUMNS).copy()
    missing_core_rows_removed = rows_in_scope - len(scoped)

    # 기존 전처리 파일과 같은 자료형으로 맞춰 정확한 행 단위 대조를 합니다.
    for column in ["보증금(만원)", "건축년도", "계약연도", TARGET_COLUMN]:
        scoped[column] = scoped[column].astype("int64")
    scoped["임대면적"] = scoped["임대면적"].astype("float64")

    # 층수는 숫자형 값 그대로 둡니다. 지하층의 음수 층수와 미기재 결측을 구분합니다.
    scoped["층수"] = scoped[SOURCE_FLOOR_COLUMN].astype("float64")
    scoped["층수정보유무"] = np.where(
        scoped["층수"].notna(),
        "정보있음",
        UNKNOWN_CATEGORY,
    )

    # 비어 있거나 누락된 신규계약구분은 모델에서 별도 범주로 다룹니다.
    contract_type = scoped[SOURCE_CONTRACT_TYPE_COLUMN].astype("string").str.strip()
    contract_type = contract_type.mask(contract_type.eq(""))
    scoped["신규계약구분"] = contract_type.fillna(UNKNOWN_CATEGORY).astype("string")

    # 계약 시점에 알 수 있는 건축년도와 계약연도만으로 건물 연식을 계산합니다.
    scoped["건물연식"] = scoped["계약연도"] - scoped["건축년도"]

    # 보증금 단위를 그대로 사용해 임대면적 1㎡당 보증금을 계산합니다.
    scoped["면적당보증금(만원/㎡)"] = (
        scoped["보증금(만원)"] / scoped["임대면적"]
    )

    # 계약일에서 월을 추출하고, 계절 효과를 범주형으로 학습할 수 있게 문자열화합니다.
    scoped["계약월"] = scoped[DATE_COLUMN].dt.strftime("%m").astype("string")

    # 자치구와 법정동을 합쳐 같은 법정동 이름이 구마다 다른 점을 구분합니다.
    scoped["세부지역"] = (
        scoped["자치구명"].astype("string").str.strip()
        + " "
        + scoped["법정동명"].astype("string").str.strip()
    )

    # 내부 원본 컬럼과 분석용 마스크는 새 파일에 포함하지 않습니다.
    enhanced_columns = CORE_COLUMNS + [
        "층수",
        "층수정보유무",
        "신규계약구분",
        "건물연식",
        "면적당보증금(만원/㎡)",
        "계약월",
        "세부지역",
    ]
    enhanced = scoped[enhanced_columns].reset_index(drop=True)

    print("\n[기존 범위 및 새 피처 점검]")
    print(f"기존 필수 컬럼 결측으로 제외된 행: {missing_core_rows_removed:,}")
    print(f"추가 변수 생성 후 행 수: {len(enhanced):,}")
    print(f"추가 변수 때문에 제거한 행: 0")
    print("층수 값 및 결측 개수:")
    print(enhanced["층수"].value_counts(dropna=False).sort_index().to_string())
    print("층수 정보 유무:")
    print(enhanced["층수정보유무"].value_counts(dropna=False).to_string())
    print("신규계약구분 범주 및 결측 처리 결과:")
    print(enhanced["신규계약구분"].value_counts(dropna=False).to_string())
    print(
        "계약일 기준 계약월별 거래 건수:"
    )
    print(enhanced["계약월"].value_counts().sort_index().to_string())
    print(f"신규 데이터 전체 결측 셀 수: {int(enhanced.isna().sum().sum()):,}")

    # 원본 데이터를 더 이상 보관하지 않아도 되므로 큰 임시 객체를 정리합니다.
    del monthly, parsed_dates, in_existing_scope, scoped
    gc.collect()
    return enhanced


def verify_matches_existing_data(enhanced: pd.DataFrame) -> None:
    """기존 rent_clean.csv와 행 수·순서·핵심 컬럼이 일치하는지 검증합니다."""
    if not RENT_CLEAN_FILE.is_file():
        raise FileNotFoundError(
            f"{RENT_CLEAN_FILE.name} 파일이 없습니다. "
            "먼저 preprocess.py를 실행해야 합니다."
        )

    existing = pd.read_csv(
        RENT_CLEAN_FILE,
        encoding="utf-8-sig",
        parse_dates=[DATE_COLUMN],
        low_memory=False,
    )
    if len(enhanced) != len(existing):
        raise ValueError(
            "원본 재전처리 결과와 rent_clean.csv의 행 수가 다릅니다. "
            f"새 데이터 {len(enhanced):,}행, 기존 데이터 {len(existing):,}행입니다. "
            "기존 거래를 유지하기 위해 새 파일 저장을 중단합니다."
        )

    # 정렬이나 거래 식별용 추정 키를 사용하지 않고 원본 처리 순서 그대로 비교합니다.
    for column in CORE_COLUMNS:
        if column not in existing.columns:
            raise ValueError(f"rent_clean.csv에 {column} 컬럼이 없습니다.")

        old_values = existing[column].reset_index(drop=True)
        new_values = enhanced[column].reset_index(drop=True)
        if column == DATE_COLUMN:
            old_values = pd.to_datetime(old_values, errors="coerce")
            new_values = pd.to_datetime(new_values, errors="coerce")
        elif column in ["임대면적"]:
            old_values = pd.to_numeric(old_values, errors="coerce").astype("float64")
            new_values = pd.to_numeric(new_values, errors="coerce").astype("float64")
        elif column in ["보증금(만원)", "건축년도", "계약연도", TARGET_COLUMN]:
            old_values = pd.to_numeric(old_values, errors="coerce").astype("int64")
            new_values = pd.to_numeric(new_values, errors="coerce").astype("int64")

        if not old_values.equals(new_values):
            mismatch_count = int(old_values.ne(new_values).sum())
            raise ValueError(
                f"기존 데이터의 {column} 값 또는 행 순서가 "
                f"{mismatch_count:,}개 행에서 다릅니다. "
                "중복 거래 생성이나 거래 유실을 막기 위해 저장을 중단합니다."
            )

    # 기준 데이터의 모든 거래가 그대로 있고 추가 거래가 생기지 않았음을 확인합니다.
    print("\n[기존 데이터와 행 단위 대조]")
    print(f"rent_clean.csv 데이터: {len(existing):,}행")
    print(f"새 데이터: {len(enhanced):,}행")
    print(f"기존 핵심 컬럼 및 행 순서 일치: 예 ({len(CORE_COLUMNS)}개 컬럼)")
    print("기존 거래 유실: 0건, 새 거래 생성: 0건")
    del existing
    gc.collect()


def load_previous_best_metrics() -> tuple[float, float]:
    """기존 튜닝 결과에서 랜덤 포레스트의 검증 R²와 MAE를 가져옵니다."""
    if not TUNING_RESULTS_FILE.is_file():
        raise FileNotFoundError(
            f"{TUNING_RESULTS_FILE} 파일을 찾을 수 없습니다."
        )

    results = pd.read_csv(TUNING_RESULTS_FILE, encoding="utf-8-sig")
    required_columns = {"모델", "튜닝 검증 R²", "튜닝 검증 MAE"}
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(
            "기존 튜닝 결과에 필요한 컬럼이 없습니다: "
            + ", ".join(sorted(missing_columns))
        )

    best_random_forest = results.loc[
        results["모델"].eq("RandomForestRegressor")
    ]
    if len(best_random_forest) != 1:
        raise ValueError("기존 튜닝 결과에서 랜덤 포레스트 행을 하나로 찾지 못했습니다.")

    row = best_random_forest.iloc[0]
    return float(row["튜닝 검증 R²"]), float(row["튜닝 검증 MAE"])


def define_experiments() -> list[dict[str, object]]:
    """기준 모델과 다섯 가지 피처 추가 실험의 변수 구성을 만듭니다."""
    experiment_specs = [
        {
            "이름": "기존 입력 변수 7개",
            "추가 변수": "없음",
            "변수": BASE_FEATURES.copy(),
        },
        {
            "이름": "층수 + 층수 정보 유무",
            "추가 변수": "층수, 층수 정보 유무",
            "변수": BASE_FEATURES + FLOOR_FEATURES,
        },
        {
            "이름": "신규계약구분 추가",
            "추가 변수": "신규계약구분",
            "변수": BASE_FEATURES + CONTRACT_TYPE_FEATURES,
        },
        {
            "이름": "건물 연식 + 면적당 보증금",
            "추가 변수": "건물연식, 면적당보증금(만원/㎡)",
            "변수": BASE_FEATURES + AGE_DEPOSIT_FEATURES,
        },
        {
            "이름": "계약월 + 세부 지역",
            "추가 변수": "계약월, 세부지역",
            "변수": BASE_FEATURES + MONTH_REGION_FEATURES,
        },
        {
            "이름": "추가 변수 전체 적용",
            "추가 변수": "층수, 층수 정보 유무, 신규계약구분, 건물연식, "
            "면적당보증금, 계약월, 세부지역",
            "변수": (
                BASE_FEATURES
                + FLOOR_FEATURES
                + CONTRACT_TYPE_FEATURES
                + AGE_DEPOSIT_FEATURES
                + MONTH_REGION_FEATURES
            ),
        },
    ]
    return experiment_specs


def create_model_pipeline(
    feature_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    """학습 자료에서만 결측치 대체와 원-핫 인코딩을 학습하는 파이프라인을 만듭니다."""
    numeric_columns = [
        column for column in feature_columns if column not in categorical_columns
    ]

    # 수치 결측치는 학습 데이터 중앙값으로 대체하므로 층수 결측 행을 유지할 수 있습니다.
    numeric_pipeline = Pipeline(
        steps=[
            ("결측치대체", SimpleImputer(strategy="median")),
        ]
    )

    # 범주형 결측치는 명시적 정보없음 범주로 채우고 희소 원-핫 인코딩을 합니다.
    categorical_pipeline = Pipeline(
        steps=[
            (
                "결측치대체",
                SimpleImputer(strategy="constant", fill_value=UNKNOWN_CATEGORY),
            ),
            (
                "원핫인코딩",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("범주형", categorical_pipeline, categorical_columns),
            ("수치형", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    # 기존 튜닝에서 선택된 설정을 모든 입력 변수 구성에서 공정하게 재사용합니다.
    random_forest = RandomForestRegressor(**RANDOM_FOREST_PARAMETERS)
    return Pipeline(
        steps=[
            ("전처리", preprocessor),
            ("랜덤포레스트", random_forest),
        ]
    )


def run_experiment(
    experiment: dict[str, object],
    training: pd.DataFrame,
    validation: pd.DataFrame,
    previous_r2: float,
    previous_mae: float,
    experiment_number: int,
    experiment_count: int,
) -> dict[str, object]:
    """하나의 입력 변수 구성을 학습하고 별도 검증 데이터에서 성능을 측정합니다."""
    feature_columns = list(experiment["변수"])
    categorical_columns = [
        column
        for column in [
            "자치구명",
            "법정동명",
            "건물용도",
            "층수정보유무",
            "신규계약구분",
            "계약월",
            "세부지역",
        ]
        if column in feature_columns
    ]

    # 각 실험은 같은 시간 분할의 학습 데이터와 검증 데이터를 사용합니다.
    training_features = training[feature_columns]
    training_target = training[TARGET_COLUMN]
    validation_features = validation[feature_columns]
    validation_target = validation[TARGET_COLUMN]
    model = create_model_pipeline(feature_columns, categorical_columns)

    print(
        f"\n[{experiment_number}/{experiment_count}] "
        f"{experiment['이름']} 학습 시작 "
        f"(입력 변수 {len(feature_columns)}개, "
        f"범주형 {len(categorical_columns)}개)",
        flush=True,
    )
    start_time = time.perf_counter()
    model.fit(training_features, training_target)
    fit_seconds = time.perf_counter() - start_time

    # 학습 성능은 과대적합 점검에, 검증 성능은 실험 비교에만 사용합니다.
    training_predictions = model.predict(training_features)
    validation_predictions = model.predict(validation_features)
    training_r2 = float(r2_score(training_target, training_predictions))
    validation_r2 = float(r2_score(validation_target, validation_predictions))
    validation_mae = float(mean_absolute_error(validation_target, validation_predictions))
    validation_mse = float(mean_squared_error(validation_target, validation_predictions))
    validation_rmse = float(np.sqrt(validation_mse))

    result = {
        "실험": experiment["이름"],
        "추가 변수": experiment["추가 변수"],
        "입력 변수 수": len(feature_columns),
        "입력 변수": ", ".join(feature_columns),
        "학습 데이터 수": len(training),
        "검증 데이터 수": len(validation),
        "학습 R²": training_r2,
        "검증 R²": validation_r2,
        "검증 MAE(만원)": validation_mae,
        "검증 MSE": validation_mse,
        "검증 RMSE(만원)": validation_rmse,
        "기존 최적 모델 검증 R²": previous_r2,
        "기존 최적 모델 대비 검증 R² 변화": validation_r2 - previous_r2,
        "기존 최적 모델 검증 MAE(만원)": previous_mae,
        "기존 최적 모델 대비 MAE 개선(만원)": previous_mae - validation_mae,
        "학습-검증 R² 차이": training_r2 - validation_r2,
        "학습 소요 시간(초)": fit_seconds,
    }

    print(
        f"{experiment['이름']}: "
        f"학습 R²={training_r2:.4f}, 검증 R²={validation_r2:.4f}, "
        f"MAE={validation_mae:.4f}만 원, RMSE={validation_rmse:.4f}만 원, "
        f"학습={fit_seconds:.1f}초",
        flush=True,
    )

    # 현재 실험의 큰 배열과 모델을 해제하고 다음 실험으로 넘어갑니다.
    del model, training_features, training_target
    del validation_features, validation_target
    del training_predictions, validation_predictions
    gc.collect()
    return result


def configure_korean_font() -> str:
    """그래프에서 사용할 수 있는 설치된 한글 글꼴을 찾습니다."""
    candidates = ["Malgun Gothic", "Noto Sans KR", "NanumGothic", "Gulim"]
    installed_fonts = {
        font.name for font in font_manager.fontManager.ttflist
    }
    for font_name in candidates:
        if font_name in installed_fonts:
            plt.rcParams["font.family"] = font_name
            plt.rcParams["axes.unicode_minus"] = False
            return font_name

    print("경고: 설치된 한글 글꼴이 없어 그래프 한글이 깨질 수 있습니다.")
    plt.rcParams["axes.unicode_minus"] = False
    return "기본 글꼴"


def save_validation_r2_plot(results: pd.DataFrame) -> None:
    """각 실험의 검증 R²와 기존 최적 모델 점수를 비교해 PNG로 저장합니다."""
    # 신규 모델의 검증 R²가 높은 순서로 그래프를 정렬합니다.
    plot_data = results.sort_values("검증 R²", ascending=False).reset_index(drop=True)
    positions = np.arange(len(plot_data))
    figure, axis = plt.subplots(figsize=(12, 7))

    bars = axis.bar(
        positions,
        plot_data["검증 R²"],
        color=["#2171B5" if index == 0 else "#74A9CF" for index in positions],
    )
    axis.axhline(
        y=float(plot_data["기존 최적 모델 검증 R²"].iloc[0]),
        color="#D7301F",
        linestyle="--",
        linewidth=1.5,
        label=f"기존 최적 랜덤 포레스트 R² ({plot_data['기존 최적 모델 검증 R²'].iloc[0]:.4f})",
    )
    axis.axhline(y=0.8, color="#238B45", linestyle=":", label="목표 R² (0.8)")
    axis.set_title("피처 엔지니어링 실험별 검증 R² 비교")
    axis.set_xlabel("입력 변수 구성")
    axis.set_ylabel("검증 R² (높을수록 좋음)")
    axis.set_xticks(positions, plot_data["실험"], rotation=15, ha="right")
    axis.set_ylim(
        min(0, float(plot_data["검증 R²"].min()) - 0.05),
        max(0.85, float(plot_data["검증 R²"].max()) + 0.08),
    )
    axis.grid(axis="y", alpha=0.3)
    axis.legend()

    for bar, value in zip(bars, plot_data["검증 R²"]):
        axis.annotate(
            f"{value:.4f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE_FILE, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"검증 R² 그래프 저장: {FIGURE_FILE}")


def print_results_summary(results: pd.DataFrame) -> None:
    """모델별 개선 정도와 사용자 입력 시 고려할 사항을 요약합니다."""
    ordered = results.sort_values("검증 R²", ascending=False)
    print("\n[피처 엔지니어링 실험 결과 - 검증 R² 높은 순]")
    columns_to_show = [
        "실험",
        "학습 R²",
        "검증 R²",
        "기존 최적 모델 대비 검증 R² 변화",
        "검증 MAE(만원)",
        "검증 RMSE(만원)",
        "학습-검증 R² 차이",
    ]
    print(
        ordered[columns_to_show].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    best = ordered.iloc[0]
    baseline = results.loc[results["실험"].eq("기존 입력 변수 7개")].iloc[0]
    print(
        f"\n가장 높은 검증 R²: {best['실험']} "
        f"(R²={best['검증 R²']:.4f}, MAE={best['검증 MAE(만원)']:.4f}만 원)"
    )
    print(
        "같은 코드로 다시 학습한 기준 7개 변수 모델: "
        f"검증 R²={baseline['검증 R²']:.4f}, "
        f"검증 MAE={baseline['검증 MAE(만원)']:.4f}만 원"
    )
    if best["검증 R²"] >= 0.8:
        print(
            "검증 데이터에서 목표 R² 0.8 이상을 확인했습니다. "
            "최종 평가 데이터 성능은 이번 단계에서 확인하지 않았습니다."
        )
    else:
        print(
            "검증 R² 0.8 목표에는 아직 도달하지 못했습니다. "
            "최종 평가 데이터는 이번 단계에서 학습이나 모델 선택에 사용하지 않았습니다."
        )

    print(
        "\n추후 CLI 입력 참고: 층수는 모르는 경우 비워 둘 수 있고, "
        "모델 파이프라인이 학습 데이터 중앙값으로 대체하며 정보 유무도 별도로 사용합니다. "
        "신규계약구분을 모르면 '정보없음'으로 예측할 수 있습니다. "
        "계약월은 예측 기준 월 입력이 필요하고, 세부지역은 기존 자치구·법정동 입력에서 "
        "자동으로 결합할 수 있습니다."
    )


def main() -> None:
    """원본으로 피처를 만들고 기존 시간 분할로 여섯 가지 모델을 비교합니다."""
    print("[실제 원본 데이터 확인]")
    source_data = read_and_combine_sources()
    enhanced = create_enhanced_data(source_data)
    verify_matches_existing_data(enhanced)

    # 확장 데이터를 새 파일로만 저장하며 rent_clean.csv는 변경하지 않습니다.
    enhanced.to_csv(
        ENHANCED_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
    )
    print(f"\n확장 데이터를 저장했습니다: {ENHANCED_FILE}")
    print(
        f"rent_clean.csv와 동일하게 {len(enhanced):,}건을 유지했습니다. "
        "새 변수 결측 때문에 제거한 행은 없습니다."
    )

    # train.py에서 사용한 동일 날짜 경계를 재사용합니다.
    training, validation, final_test = split_by_contract_date(enhanced)
    print("\n[기존 시간순 데이터 분리 기준]")
    print(
        f"학습: {len(training):,}행, "
        f"{training[DATE_COLUMN].min().date()} ~ "
        f"{training[DATE_COLUMN].max().date()}"
    )
    print(
        f"검증: {len(validation):,}행, "
        f"{validation[DATE_COLUMN].min().date()} ~ "
        f"{validation[DATE_COLUMN].max().date()}"
    )
    print(
        f"최종 평가: {len(final_test):,}행, 날짜 "
        f"{final_test[DATE_COLUMN].min().date()} ~ "
        f"{final_test[DATE_COLUMN].max().date()} "
        "(모델 학습·실험 비교에는 사용하지 않음)"
    )
    if len(training) != 205470 or len(validation) != 51282 or len(final_test) != 64481:
        raise ValueError(
            "기존에 확인한 시간순 분할 건수와 다릅니다. "
            "결과 비교를 진행하지 않습니다."
        )
    if (
        training[DATE_COLUMN].min() != pd.Timestamp("2024-01-01")
        or training[DATE_COLUMN].max() != pd.Timestamp("2025-04-26")
        or validation[DATE_COLUMN].min() != pd.Timestamp("2025-04-27")
        or validation[DATE_COLUMN].max() != pd.Timestamp("2025-08-05")
    ):
        raise ValueError("학습·검증 계약일 범위가 기존 기준과 다릅니다.")

    # 최종 평가 분할의 크기와 날짜만 확인한 뒤, 해당 데이터는 즉시 메모리에서 제거합니다.
    del final_test, enhanced
    gc.collect()

    previous_r2, previous_mae = load_previous_best_metrics()
    print(
        "\n기존 튜닝 랜덤 포레스트 기준: "
        f"검증 R²={previous_r2:.4f}, 검증 MAE={previous_mae:.4f}만 원"
    )
    print(
        "모든 실험에서 동일 설정 사용: "
        f"{RANDOM_FOREST_PARAMETERS}"
    )

    experiment_specs = define_experiments()
    result_rows = []
    for number, experiment in enumerate(experiment_specs, start=1):
        result_rows.append(
            run_experiment(
                experiment=experiment,
                training=training,
                validation=validation,
                previous_r2=previous_r2,
                previous_mae=previous_mae,
                experiment_number=number,
                experiment_count=len(experiment_specs),
            )
        )

    # 성능이 실제로 좋아졌는지 검증 데이터 기준 결과표로 기록합니다.
    results = pd.DataFrame(result_rows)
    results = results.sort_values("검증 R²", ascending=False).reset_index(drop=True)
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_FILE, index=False, encoding="utf-8-sig")
    print(f"\n실험 결과 저장: {RESULTS_FILE}")

    # 그래프와 설명은 검증 점수만 비교하며 최종 평가 점수는 계산하지 않습니다.
    selected_font = configure_korean_font()
    print(f"그래프 한글 글꼴: {selected_font}")
    save_validation_r2_plot(results)
    print_results_summary(results)


if __name__ == "__main__":
    main()
