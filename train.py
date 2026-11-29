"""시간순으로 데이터를 나누어 월세 회귀 알고리즘의 기본 성능을 비교합니다."""

# 실행 시간 측정과 사용하지 않는 데이터 메모리 정리에 사용합니다.
import gc
import time
from pathlib import Path

# 그래프를 화면 대신 PNG 파일로 저장하도록 설정합니다.
import matplotlib

matplotlib.use("Agg")

# 데이터 처리, 수치 계산, 그래프 작성에 필요한 라이브러리를 불러옵니다.
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 학습 파이프라인과 범주형·수치형 데이터 전처리 도구를 불러옵니다.
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# 이 파이썬 파일이 있는 폴더에서 데이터와 결과 폴더를 찾습니다.
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "rent_clean.csv"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"

# 예측에 사용할 입력 변수와 예측할 월세 컬럼입니다.
FEATURE_COLUMNS = [
    "자치구명",
    "법정동명",
    "임대면적",
    "보증금(만원)",
    "건축년도",
    "건물용도",
    "계약연도",
]
TARGET_COLUMN = "임대료(만원)"
DATE_COLUMN = "계약일"
CATEGORICAL_COLUMNS = ["자치구명", "법정동명", "건물용도"]
NUMERIC_COLUMNS = ["임대면적", "보증금(만원)", "건축년도", "계약연도"]

# 시간순 분할 비율입니다. 같은 날짜의 거래는 하나의 묶음으로 나눕니다.
FINAL_TEST_RATIO = 0.20
VALIDATION_RATIO_OF_TRAINING = 0.20


def configure_korean_font() -> str:
    """설치된 한글 글꼴을 찾아 모델 비교 그래프에 적용합니다."""
    # Windows 맑은 고딕을 먼저 확인하고, 대체 한글 글꼴도 차례로 찾습니다.
    korean_font_candidates = [
        "Malgun Gothic",
        "Noto Sans KR",
        "NanumGothic",
        "Gulim",
        "Batang",
    ]
    installed_fonts = {
        font.name for font in font_manager.fontManager.ttflist
    }

    for font_name in korean_font_candidates:
        if font_name in installed_fonts:
            plt.rcParams["font.family"] = font_name
            plt.rcParams["axes.unicode_minus"] = False
            return font_name

    # 한글 글꼴을 찾지 못해도 모델 비교는 계속하고 사용자에게 경고합니다.
    print("경고: 설치된 한글 글꼴을 찾지 못해 그래프의 한글이 깨질 수 있습니다.")
    plt.rcParams["axes.unicode_minus"] = False
    return "기본 글꼴"


def load_data() -> pd.DataFrame:
    """전처리 CSV를 읽고 학습에 필요한 컬럼과 날짜를 확인합니다."""
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"{DATA_FILE.name} 파일을 찾을 수 없습니다. "
            "train.py와 같은 폴더에 rent_clean.csv를 두세요."
        )

    # 계약일은 문자열이 아닌 날짜 자료형으로 읽어 시간순 정렬에 사용합니다.
    data = pd.read_csv(
        DATA_FILE,
        encoding="utf-8-sig",
        parse_dates=[DATE_COLUMN],
        low_memory=False,
    )

    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN, DATE_COLUMN])
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "rent_clean.csv에 필요한 컬럼이 없습니다: "
            + ", ".join(sorted(missing_columns))
        )

    if data.empty:
        raise ValueError("rent_clean.csv에 학습할 데이터가 없습니다.")

    # 날짜가 비어 있으면 시간순 분할을 보장할 수 없으므로 원인을 알립니다.
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN], errors="coerce")
    invalid_date_count = int(data[DATE_COLUMN].isna().sum())
    if invalid_date_count:
        raise ValueError(
            f"계약일을 날짜로 변환하지 못한 행이 {invalid_date_count:,}개 있습니다."
        )

    return data


def nearest_date_boundary(date_counts: pd.Series, target_rows: float) -> int:
    """날짜 그룹을 쪼개지 않으면서 목표 행 수와 가장 가까운 경계를 찾습니다."""
    if len(date_counts) < 2:
        raise ValueError("시간순 데이터 분리를 위해 최소 2개의 계약일이 필요합니다.")

    # 날짜별 누적 거래 건수 중 목표 행 수에 가장 가까운 날짜 경계를 고릅니다.
    cumulative_counts = date_counts.cumsum().to_numpy()
    possible_boundaries = cumulative_counts[:-1]
    boundary_position = int(np.argmin(np.abs(possible_boundaries - target_rows)))

    # 반환값은 경계 앞에 놓일 날짜 그룹의 개수입니다.
    return boundary_position + 1


def split_by_contract_date(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """최근 20% 평가, 나머지 중 최근 20% 검증으로 날짜순 분할합니다."""
    # 정렬 순서가 같은 날짜 안에서 재현되도록 안정 정렬을 사용합니다.
    sorted_data = data.sort_values(DATE_COLUMN, kind="mergesort").reset_index(drop=True)

    # 먼저 전체에서 가장 최근 약 20%를 최종 평가 데이터로 분리합니다.
    all_date_counts = sorted_data.groupby(DATE_COLUMN, sort=True).size()
    test_boundary_position = nearest_date_boundary(
        all_date_counts,
        len(sorted_data) * (1 - FINAL_TEST_RATIO),
    )
    test_start_date = all_date_counts.index[test_boundary_position]
    training_and_validation = sorted_data.loc[
        sorted_data[DATE_COLUMN] < test_start_date
    ].copy()
    final_test = sorted_data.loc[sorted_data[DATE_COLUMN] >= test_start_date].copy()

    # 남은 약 80% 안에서도 최신 약 20%를 검증 데이터로 나눕니다.
    training_date_counts = training_and_validation.groupby(DATE_COLUMN, sort=True).size()
    validation_boundary_position = nearest_date_boundary(
        training_date_counts,
        len(training_and_validation) * (1 - VALIDATION_RATIO_OF_TRAINING),
    )
    validation_start_date = training_date_counts.index[validation_boundary_position]
    training = training_and_validation.loc[
        training_and_validation[DATE_COLUMN] < validation_start_date
    ].copy()
    validation = training_and_validation.loc[
        training_and_validation[DATE_COLUMN] >= validation_start_date
    ].copy()

    return (
        training.reset_index(drop=True),
        validation.reset_index(drop=True),
        final_test.reset_index(drop=True),
    )


def print_partition_summary(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    final_test: pd.DataFrame,
) -> None:
    """각 데이터 집합의 행 수, 비율, 계약일 범위를 출력합니다."""
    total_rows = len(training) + len(validation) + len(final_test)
    print("\n[날짜 기준 데이터 분리]")
    print("동일한 계약일은 서로 다른 데이터 집합으로 나누지 않았습니다.")

    partitions = [
        ("학습", training),
        ("검증", validation),
        ("최종 평가(이번 단계에서는 미사용)", final_test),
    ]
    for name, partition in partitions:
        percentage = len(partition) / total_rows * 100
        first_date = partition[DATE_COLUMN].min().date()
        last_date = partition[DATE_COLUMN].max().date()
        print(
            f"{name}: {len(partition):,}행 ({percentage:.2f}%), "
            f"계약일 {first_date} ~ {last_date}"
        )

    # 분할 경계에서 같은 날짜가 서로 다른 집합에 들어가지 않았는지 확인합니다.
    if training[DATE_COLUMN].max() >= validation[DATE_COLUMN].min():
        raise AssertionError("학습·검증 데이터 사이에 날짜가 겹칩니다.")
    if validation[DATE_COLUMN].max() >= final_test[DATE_COLUMN].min():
        raise AssertionError("검증·최종 평가 데이터 사이에 날짜가 겹칩니다.")


def create_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """학습 데이터에만 맞춰 범주형 인코딩과 수치형 전처리를 수행합니다."""
    # 범주형 값은 희소 원-핫 행렬로 만들고, 처음 보는 값도 오류 없이 처리합니다.
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
    )

    # 선형 모델에는 표준화를, 트리 모델에는 원래 수치 범위를 그대로 적용합니다.
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    # 각 변환기는 Pipeline.fit()이 받은 학습 데이터에서만 학습됩니다.
    return ColumnTransformer(
        transformers=[
            ("범주형", categorical_transformer, CATEGORICAL_COLUMNS),
            ("수치형", numeric_transformer, NUMERIC_COLUMNS),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def build_model_specs() -> list[dict[str, object]]:
    """비교할 7개 회귀 모델과 초기 설정을 목록으로 만듭니다."""
    return [
        {
            "name": "DummyRegressor",
            "label": "단순 평균",
            "estimator": DummyRegressor(strategy="mean"),
            "scale_numeric": False,
            "configuration": "strategy=mean",
        },
        {
            "name": "LinearRegression",
            "label": "선형 회귀",
            "estimator": LinearRegression(),
            "scale_numeric": True,
            "configuration": "기본 설정",
        },
        {
            "name": "Ridge",
            "label": "릿지 회귀",
            "estimator": Ridge(alpha=1.0, solver="lsqr"),
            "scale_numeric": True,
            "configuration": "alpha=1.0, solver=lsqr (희소 행렬 지원)",
        },
        {
            "name": "Lasso",
            "label": "라쏘 회귀",
            "estimator": Lasso(
                alpha=1.0,
                max_iter=500,
                tol=1e-3,
                selection="random",
                random_state=42,
            ),
            "scale_numeric": True,
            "configuration": (
                "alpha=1.0, max_iter=500, tol=0.001, "
                "selection=random (학습 시간과 수렴 허용오차 고려)"
            ),
        },
        {
            "name": "DecisionTreeRegressor",
            "label": "의사결정 트리",
            "estimator": DecisionTreeRegressor(
                random_state=42,
                max_depth=16,
                min_samples_leaf=20,
            ),
            "scale_numeric": False,
            "configuration": (
                "random_state=42, max_depth=16, min_samples_leaf=20 "
                "(깊이·리프 크기를 제한해 과적합과 메모리 사용 완화)"
            ),
        },
        {
            "name": "RandomForestRegressor",
            "label": "랜덤 포레스트",
            "estimator": RandomForestRegressor(
                n_estimators=50,
                random_state=42,
                max_depth=16,
                min_samples_leaf=20,
                max_features=0.5,
                n_jobs=2,
            ),
            "scale_numeric": False,
            "configuration": (
                "n_estimators=50, random_state=42, max_depth=16, "
                "min_samples_leaf=20, max_features=0.5, n_jobs=2 "
                "(트리 수·깊이·병렬 작업을 제한)"
            ),
        },
        {
            "name": "GradientBoostingRegressor",
            "label": "그레이디언트 부스팅",
            "estimator": GradientBoostingRegressor(
                n_estimators=50,
                learning_rate=0.05,
                max_depth=2,
                subsample=0.8,
                max_features=0.5,
                random_state=42,
            ),
            "scale_numeric": False,
            "configuration": (
                "n_estimators=50, learning_rate=0.05, max_depth=2, "
                "subsample=0.8, max_features=0.5, random_state=42 "
                "(작은 트리와 표본 비율로 학습량 제한)"
            ),
        },
    ]


def evaluate_models(
    training_features: pd.DataFrame,
    training_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> pd.DataFrame:
    """같은 학습·검증 데이터를 사용해 각 모델의 지표와 학습 시간을 계산합니다."""
    model_specs = build_model_specs()
    results = []

    for model_number, specification in enumerate(model_specs, start=1):
        model_name = str(specification["name"])
        model_label = str(specification["label"])
        estimator = specification["estimator"]
        scale_numeric = bool(specification["scale_numeric"])
        configuration = str(specification["configuration"])

        print(f"\n[{model_number}/{len(model_specs)}] {model_label} 학습 시작")
        print(f"초기 설정: {configuration}")

        # 전처리기를 모델과 하나의 파이프라인으로 묶어 데이터 누수를 방지합니다.
        pipeline = Pipeline(
            steps=[
                ("전처리", create_preprocessor(scale_numeric=scale_numeric)),
                ("회귀모델", estimator),
            ]
        )

        # 학습 시간에는 파이프라인의 전처리와 회귀 모델 학습이 모두 포함됩니다.
        start_time = time.perf_counter()
        pipeline.fit(training_features, training_target)
        fit_seconds = time.perf_counter() - start_time

        # 학습·검증 예측을 각각 계산하되 최종 평가 데이터는 전달하지 않습니다.
        training_predictions = pipeline.predict(training_features)
        validation_predictions = pipeline.predict(validation_features)
        training_r2 = r2_score(training_target, training_predictions)
        validation_r2 = r2_score(validation_target, validation_predictions)
        validation_mae = mean_absolute_error(
            validation_target, validation_predictions
        )
        validation_mse = mean_squared_error(
            validation_target, validation_predictions
        )
        validation_rmse = float(np.sqrt(validation_mse))

        results.append(
            {
                "모델": model_name,
                "표시명": model_label,
                "초기 설정": configuration,
                "학습 R²": training_r2,
                "검증 R²": validation_r2,
                "검증 MAE": validation_mae,
                "검증 MSE": validation_mse,
                "검증 RMSE": validation_rmse,
                "학습 시간(초)": fit_seconds,
                "학습-검증 R² 차이": training_r2 - validation_r2,
            }
        )

        # 사용자에게 현재 결과를 바로 보여주고 다음 모델로 넘어갑니다.
        print(
            f"완료: 학습 R²={training_r2:.4f}, 검증 R²={validation_r2:.4f}, "
            f"MAE={validation_mae:.2f}, RMSE={validation_rmse:.2f}, "
            f"학습 시간={fit_seconds:.1f}초"
        )

        # 대형 예측 배열과 파이프라인을 다음 모델 전에 해제합니다.
        del pipeline, training_predictions, validation_predictions
        gc.collect()

    # 검증 R²가 높은 모델을 표의 첫 행에 표시합니다.
    comparison = pd.DataFrame(results).sort_values(
        "검증 R²",
        ascending=False,
    )
    return comparison.reset_index(drop=True)


def save_comparison_plot(
    comparison: pd.DataFrame,
    metric_column: str,
    title: str,
    x_label: str,
    file_name: str,
    ascending: bool,
) -> None:
    """성능 지표 하나를 가로 막대그래프로 만들어 PNG로 저장합니다."""
    sorted_results = comparison.sort_values(metric_column, ascending=ascending)
    colors = sns.color_palette("viridis", n_colors=len(sorted_results))

    figure_height = max(5, len(sorted_results) * 0.65)
    figure, axis = plt.subplots(figsize=(11, figure_height))
    bars = axis.barh(
        sorted_results["표시명"],
        sorted_results[metric_column],
        color=colors,
    )
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("회귀 알고리즘")
    axis.axvline(0, color="black", linewidth=0.8)

    # 막대의 양수·음수 방향에 맞춰 성능 수치를 표시합니다.
    value_span = max(
        float(sorted_results[metric_column].max() - sorted_results[metric_column].min()),
        0.01,
    )
    label_padding = value_span * 0.015
    for bar, value in zip(bars, sorted_results[metric_column]):
        if value >= 0:
            axis.text(
                value + label_padding,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}",
                va="center",
                fontsize=9,
            )
        else:
            axis.text(
                value - label_padding,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}",
                va="center",
                ha="right",
                fontsize=9,
            )

    # 결과 폴더는 기존 EDA의 figures 폴더와 함께 사용합니다.
    output_path = FIGURES_DIR / file_name
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"성능 비교 그래프 저장: {output_path}")


def print_overfitting_notes(comparison: pd.DataFrame) -> None:
    """학습 R²와 검증 R²의 차이를 간단한 과대·과소적합 점검으로 설명합니다."""
    print("\n[과대적합·과소적합 참고]")
    for _, row in comparison.iterrows():
        r2_gap = row["학습-검증 R² 차이"]
        training_r2 = row["학습 R²"]
        validation_r2 = row["검증 R²"]

        if r2_gap >= 0.10:
            note = "학습 점수와 검증 점수 차이가 커 과대적합 가능성이 큽니다."
        elif r2_gap >= 0.05:
            note = "학습 점수가 더 높아 약한 과대적합 가능성이 있습니다."
        elif training_r2 < 0.30 and validation_r2 < 0.30:
            note = "두 점수가 모두 낮아 과소적합 또는 입력 정보 부족 가능성이 있습니다."
        else:
            note = "학습·검증 점수 차이만으로 뚜렷한 과대적합을 단정하기 어렵습니다."

        print(
            f"{row['표시명']}: 학습-검증 R² 차이={r2_gap:.4f} — {note}"
        )


def main() -> None:
    """전체 학습 데이터를 시간순으로 분할하고 검증 성능을 비교합니다."""
    # Seaborn 테마를 정한 뒤 한글 글꼴을 지정해 저장 그래프의 한글을 표시합니다.
    sns.set_theme(style="whitegrid")
    selected_font = configure_korean_font()
    plt.rcParams["font.family"] = selected_font
    print(f"모델 비교 그래프 한글 글꼴: {selected_font}")

    data = load_data()
    print(f"불러온 데이터: {len(data):,}행 × {data.shape[1]}열")
    print(f"모델 입력 변수: {FEATURE_COLUMNS}")
    print(f"예측 대상: {TARGET_COLUMN}")
    print(f"분할에만 쓰는 날짜 변수: {DATE_COLUMN} (모델 입력에는 포함하지 않음)")

    # 계약일 순서로 학습·검증·최종 평가 데이터를 나누고 경계를 출력합니다.
    training, validation, final_test = split_by_contract_date(data)
    print_partition_summary(training, validation, final_test)

    # 최종 평가 집합은 개수와 날짜 출력 이후 폐기하며 학습·모델 선정에 쓰지 않습니다.
    del final_test, data
    gc.collect()

    # 정해 둔 입력 컬럼만 분리하여 계약일이 모델 입력에 들어가지 않게 합니다.
    training_features = training[FEATURE_COLUMNS]
    training_target = training[TARGET_COLUMN]
    validation_features = validation[FEATURE_COLUMNS]
    validation_target = validation[TARGET_COLUMN]

    # 특성 분리가 끝났으므로 전체 컬럼을 가진 분할 데이터프레임을 해제합니다.
    del training, validation
    gc.collect()

    print("\n[모델 초기 설정]")
    print(
        "선형 모델은 수치형 StandardScaler와 범주형 OneHotEncoder를 사용합니다. "
        "트리 모델은 수치형 스케일링을 생략하고 원-핫 인코딩 결과의 희소성을 유지합니다."
    )
    print("최종 평가 데이터는 이번 모델 학습·검증·선정에 사용하지 않습니다.")

    # 동일한 학습·검증 데이터로 7개 모델을 차례로 학습하고 비교합니다.
    comparison = evaluate_models(
        training_features,
        training_target,
        validation_features,
        validation_target,
    )

    # 평가 결과 표를 CSV 파일로 저장합니다.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_FILE, index=False, encoding="utf-8-sig")

    print("\n[검증 데이터 기준 모델 비교]")
    display_columns = [
        "모델",
        "학습 R²",
        "검증 R²",
        "검증 MAE",
        "검증 MSE",
        "검증 RMSE",
        "학습 시간(초)",
        "학습-검증 R² 차이",
    ]
    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\n성능 비교표 저장: {COMPARISON_FILE}")

    # 검증 R²와 검증 MAE를 별도의 그래프로 저장합니다.
    save_comparison_plot(
        comparison,
        metric_column="검증 R²",
        title="회귀 알고리즘별 검증 R² 비교",
        x_label="검증 R² (높을수록 좋음)",
        file_name="07_model_validation_r2.png",
        ascending=True,
    )
    save_comparison_plot(
        comparison,
        metric_column="검증 MAE",
        title="회귀 알고리즘별 검증 MAE 비교",
        x_label="검증 MAE(만원, 낮을수록 좋음)",
        file_name="08_model_validation_mae.png",
        ascending=False,
    )

    # 검증 점수만으로 현재 가장 좋은 기본 모델을 안내합니다.
    best_model = comparison.iloc[0]
    print("\n[이번 단계 결과]")
    print(
        f"검증 R²가 가장 높은 기본 모델: {best_model['표시명']} "
        f"(검증 R²={best_model['검증 R²']:.4f}, "
        f"검증 MAE={best_model['검증 MAE']:.2f}만 원)"
    )
    print_overfitting_notes(comparison)
    if best_model["검증 R²"] < 0.8:
        print(
            "검증 R²가 0.8 미만입니다. 현재 점수를 조작하거나 최종 평가 데이터를 "
            "학습에 사용하지 않았습니다. 다음 단계에서 학습 데이터 기반의 시간순 "
            "교차검증과 하이퍼파라미터 튜닝을 검토하세요."
        )
    else:
        print(
            "검증 R²가 0.8 이상이지만, 최종 평가는 아직 수행하지 않았으므로 "
            "일반화 성능 확정으로 해석하지 마세요."
        )


if __name__ == "__main__":
    main()
