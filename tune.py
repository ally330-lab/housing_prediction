"""시간순 교차검증으로 회귀 모델의 하이퍼파라미터를 탐색합니다."""

# 소요 시간 측정과 사용이 끝난 대형 객체의 메모리 해제에 사용합니다.
import gc
import json
import time

# 그래프를 화면 대신 PNG 파일로 저장하도록 설정합니다.
import matplotlib

matplotlib.use("Agg")

# 데이터 처리, 수치 계산, 그래프 작성에 필요한 라이브러리를 불러옵니다.
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 하이퍼파라미터를 무작위로 선택해 교차검증하는 도구입니다.
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

# 기본 학습에서 사용한 데이터 분할과 전처리 코드를 재사용합니다.
from train import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    RESULTS_DIR,
    TARGET_COLUMN,
    create_preprocessor,
    load_data,
    nearest_date_boundary,
    print_partition_summary,
    split_by_contract_date,
)


# 기존 성능 비교 결과는 읽기만 하고, 튜닝 결과는 별도 파일로 저장합니다.
BASELINE_FILE = RESULTS_DIR / "model_comparison.csv"
TUNING_RESULTS_FILE = RESULTS_DIR / "tuning_results.csv"

# 탐색 횟수와 교차검증 횟수는 이 값만 바꾸면 조정할 수 있습니다.
N_ITERATIONS = 6
N_CV_SPLITS = 3
SEARCH_RANDOM_STATE = 42


def configure_korean_font() -> str:
    """설치된 한글 글꼴을 찾아 그래프에 적용합니다."""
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

    # 한글 글꼴을 못 찾더라도 튜닝은 진행하고 경고를 표시합니다.
    print("경고: 설치된 한글 글꼴을 찾지 못해 그래프의 한글이 깨질 수 있습니다.")
    plt.rcParams["axes.unicode_minus"] = False
    return "기본 글꼴"


def make_time_ordered_cv(
    training_data: pd.DataFrame,
    n_splits: int = N_CV_SPLITS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """같은 계약일을 분리하지 않는 확장형 시간순 교차검증 인덱스를 만듭니다."""
    # 학습 자료 안의 날짜별 거래 건수를 세고 날짜를 오름차순으로 정렬합니다.
    date_counts = training_data.groupby(DATE_COLUMN, sort=True).size()
    unique_dates = date_counts.index

    if len(unique_dates) < n_splits + 1:
        raise ValueError(
            f"{n_splits}회 시간순 교차검증에는 최소 {n_splits + 1}개의 "
            "서로 다른 계약일이 필요합니다."
        )

    # 학습 자료를 시간 순서대로 n_splits+1개의 날짜 구간으로 나눕니다.
    # 각 경계는 날짜별 행 수를 고려해 목표 행 수에 가장 가깝게 정합니다.
    boundaries = [0]
    for block_number in range(1, n_splits + 1):
        target_rows = len(training_data) * block_number / (n_splits + 1)
        boundary = nearest_date_boundary(date_counts, target_rows)
        if boundary <= boundaries[-1] or boundary >= len(unique_dates):
            raise ValueError("교차검증 날짜 구간을 서로 겹치지 않게 만들 수 없습니다.")
        boundaries.append(boundary)
    boundaries.append(len(unique_dates))

    # 계약일 배열을 사용해 각 행이 과거 학습 또는 이후 검증에만 들어가게 합니다.
    row_dates = training_data[DATE_COLUMN].to_numpy()
    cv_splits = []
    print("\n[학습 데이터 내부 시간순 교차검증]")

    for fold_number in range(n_splits):
        train_group_end = boundaries[fold_number + 1]
        validation_group_end = boundaries[fold_number + 2]
        validation_start_date = unique_dates[train_group_end]
        validation_end_date = unique_dates[validation_group_end - 1]

        # 검증 날짜보다 과거인 모든 행을 학습하고 다음 날짜 구간으로 검증합니다.
        fold_train_indices = np.flatnonzero(row_dates < validation_start_date)
        fold_validation_indices = np.flatnonzero(
            (row_dates >= validation_start_date)
            & (row_dates <= validation_end_date)
        )

        if len(fold_train_indices) == 0 or len(fold_validation_indices) == 0:
            raise ValueError(f"{fold_number + 1}번째 교차검증 구간이 비어 있습니다.")
        if (
            row_dates[fold_train_indices].max()
            >= row_dates[fold_validation_indices].min()
        ):
            raise AssertionError("교차검증에서 학습일과 검증일이 겹칩니다.")

        cv_splits.append((fold_train_indices, fold_validation_indices))
        print(
            f"Fold {fold_number + 1}/{n_splits}: "
            f"학습 {len(fold_train_indices):,}행 "
            f"({pd.Timestamp(row_dates[fold_train_indices].min()).date()} ~ "
            f"{pd.Timestamp(row_dates[fold_train_indices].max()).date()}), "
            f"검증 {len(fold_validation_indices):,}행 "
            f"({pd.Timestamp(row_dates[fold_validation_indices].min()).date()} ~ "
            f"{pd.Timestamp(row_dates[fold_validation_indices].max()).date()})"
        )

    return cv_splits


def load_baseline_results() -> pd.DataFrame:
    """기존 모델 성능표를 읽어 튜닝 전후 비교에 사용합니다."""
    if not BASELINE_FILE.is_file():
        raise FileNotFoundError(
            f"기존 모델 성능표 {BASELINE_FILE}를 찾을 수 없습니다. "
            "먼저 train.py를 실행해 model_comparison.csv를 생성하세요."
        )

    baseline = pd.read_csv(BASELINE_FILE, encoding="utf-8-sig")
    required_columns = {
        "모델",
        "표시명",
        "학습 R²",
        "검증 R²",
        "검증 MAE",
        "검증 MSE",
        "검증 RMSE",
    }
    missing_columns = required_columns.difference(baseline.columns)
    if missing_columns:
        raise ValueError(
            "기존 성능표에 비교에 필요한 컬럼이 없습니다: "
            + ", ".join(sorted(missing_columns))
        )

    return baseline.set_index("모델")


def get_model_search_spaces() -> list[dict[str, object]]:
    """요청된 세 알고리즘과 각 탐색 범위를 정의합니다."""
    return [
        {
            "name": "RandomForestRegressor",
            "label": "랜덤 포레스트",
            "estimator": RandomForestRegressor(
                random_state=SEARCH_RANDOM_STATE,
                n_jobs=2,
            ),
            "parameters": {
                "n_estimators": [50, 100, 150],
                "max_depth": [16, 24, 32],
                "min_samples_leaf": [3, 5, 10, 20],
                "max_features": [0.5, 0.8, 1.0],
            },
        },
        {
            "name": "DecisionTreeRegressor",
            "label": "의사결정 트리",
            "estimator": DecisionTreeRegressor(
                random_state=SEARCH_RANDOM_STATE,
            ),
            "parameters": {
                "max_depth": [12, 16, 24, 32],
                "min_samples_split": [5, 10, 20],
                "min_samples_leaf": [3, 5, 10, 20],
            },
        },
        {
            "name": "GradientBoostingRegressor",
            "label": "그레이디언트 부스팅",
            "estimator": GradientBoostingRegressor(
                random_state=SEARCH_RANDOM_STATE,
            ),
            "parameters": {
                "n_estimators": [100, 150, 200],
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [3, 4, 5],
                "subsample": [0.8, 1.0],
            },
        },
    ]


def tune_one_model(
    specification: dict[str, object],
    training_features: pd.DataFrame,
    training_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    baseline: pd.DataFrame,
) -> dict[str, object]:
    """모델 하나를 교차검증으로 튜닝하고 별도 검증 데이터 성능을 계산합니다."""
    model_name = str(specification["name"])
    model_label = str(specification["label"])
    estimator = specification["estimator"]
    parameter_values = specification["parameters"]

    # RandomizedSearchCV가 찾을 수 있도록 실제 파라미터 이름을 구성합니다.
    parameter_distributions = {
        f"regressor__{parameter_name}": values
        for parameter_name, values in parameter_values.items()
    }

    # 기존 학습 코드와 같은 원-핫 인코딩 파이프라인을 트리 모델에 적용합니다.
    # 파이프라인이 각 교차검증 학습 구간에서만 인코더를 학습하므로 데이터 누수를 막습니다.
    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(scale_numeric=False)),
            ("regressor", estimator),
        ]
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_distributions,
        n_iter=N_ITERATIONS,
        scoring="r2",
        cv=cv_splits,
        random_state=SEARCH_RANDOM_STATE,
        n_jobs=1,
        pre_dispatch=1,
        refit=True,
        return_train_score=False,
        verbose=1,
        error_score="raise",
    )

    print(f"\n[{model_label}] 하이퍼파라미터 탐색을 시작합니다.")
    print(
        f"무작위 조합 {N_ITERATIONS}개 × 교차검증 {len(cv_splits)}회 "
        f"= 총 {N_ITERATIONS * len(cv_splits)}회 적합"
    )
    print("후보 설정:")
    for parameter_name, values in parameter_values.items():
        print(f"  {parameter_name}: {values}")

    # fit()은 학습 데이터만 받습니다. refit=True는 최적 조합을 전체 학습 자료에 다시 맞춥니다.
    start_time = time.perf_counter()
    search.fit(training_features, training_target)
    tuning_seconds = time.perf_counter() - start_time

    # best_estimator_는 전체 학습 데이터로 다시 학습된 최적 파이프라인입니다.
    best_pipeline = search.best_estimator_
    training_predictions = best_pipeline.predict(training_features)
    validation_predictions = best_pipeline.predict(validation_features)

    tuned_training_r2 = float(r2_score(training_target, training_predictions))
    tuned_validation_r2 = float(r2_score(validation_target, validation_predictions))
    tuned_validation_mae = float(
        mean_absolute_error(validation_target, validation_predictions)
    )
    tuned_validation_mse = float(
        mean_squared_error(validation_target, validation_predictions)
    )
    tuned_validation_rmse = float(np.sqrt(tuned_validation_mse))

    if model_name not in baseline.index:
        raise ValueError(f"기존 성능표에서 {model_name}을 찾을 수 없습니다.")
    baseline_row = baseline.loc[model_name]

    # 검색 과정의 검증 점수와 최적 모델의 별도 검증 점수를 구분해 보관합니다.
    best_cv_index = int(search.best_index_)
    best_cv_mean = float(search.cv_results_["mean_test_score"][best_cv_index])
    best_cv_std = float(search.cv_results_["std_test_score"][best_cv_index])
    best_parameters = {
        name.replace("regressor__", "", 1): value
        for name, value in search.best_params_.items()
    }
    best_parameters_text = json.dumps(
        best_parameters,
        ensure_ascii=False,
        sort_keys=True,
    )

    result = {
        "모델": model_name,
        "표시명": model_label,
        "탐색 조합 수": N_ITERATIONS,
        "교차검증 횟수": len(cv_splits),
        "CV 평균 R²": best_cv_mean,
        "CV R² 표준편차": best_cv_std,
        "최적 하이퍼파라미터": best_parameters_text,
        "기본 학습 R²": float(baseline_row["학습 R²"]),
        "튜닝 학습 R²": tuned_training_r2,
        "기본 검증 R²": float(baseline_row["검증 R²"]),
        "튜닝 검증 R²": tuned_validation_r2,
        "검증 R² 향상": tuned_validation_r2 - float(baseline_row["검증 R²"]),
        "기본 검증 MAE": float(baseline_row["검증 MAE"]),
        "튜닝 검증 MAE": tuned_validation_mae,
        "MAE 개선": float(baseline_row["검증 MAE"]) - tuned_validation_mae,
        "기본 검증 MSE": float(baseline_row["검증 MSE"]),
        "튜닝 검증 MSE": tuned_validation_mse,
        "기본 검증 RMSE": float(baseline_row["검증 RMSE"]),
        "튜닝 검증 RMSE": tuned_validation_rmse,
        "튜닝 소요 시간(초)": tuning_seconds,
        "학습-검증 R² 차이": tuned_training_r2 - tuned_validation_r2,
    }

    print(f"{model_label} 최적 파라미터: {best_parameters_text}")
    print(f"최적 교차검증 평균 R²: {best_cv_mean:.4f} (표준편차 {best_cv_std:.4f})")
    print(
        f"학습 R²={tuned_training_r2:.4f}, 검증 R²={tuned_validation_r2:.4f}, "
        f"MAE={tuned_validation_mae:.4f}, MSE={tuned_validation_mse:.4f}, "
        f"RMSE={tuned_validation_rmse:.4f}"
    )
    print(f"검증 R² 변화={result['검증 R² 향상']:+.4f}, MAE 개선={result['MAE 개선']:+.4f}만 원")
    print(f"튜닝 소요 시간: {tuning_seconds:.1f}초")

    # 다음 모델을 탐색하기 전에 큰 예측 배열과 검색 객체를 해제합니다.
    del search, best_pipeline, training_predictions, validation_predictions
    gc.collect()

    return result


def save_comparison_plot(
    results: pd.DataFrame,
    baseline_column: str,
    tuned_column: str,
    title: str,
    y_label: str,
    file_name: str,
    higher_is_better: bool,
) -> None:
    """기본 모델과 튜닝 모델의 검증 지표를 나란한 막대그래프로 저장합니다."""
    # 성능이 좋은 모델이 먼저 보이도록 두 지표에 맞춰 정렬합니다.
    sorted_results = results.sort_values(
        tuned_column,
        ascending=not higher_is_better,
    ).reset_index(drop=True)
    positions = np.arange(len(sorted_results))
    bar_width = 0.36

    figure, axis = plt.subplots(figsize=(11, 6))
    baseline_bars = axis.bar(
        positions - bar_width / 2,
        sorted_results[baseline_column],
        bar_width,
        label="기본 모델",
        color="#9ECAE1",
    )
    tuned_bars = axis.bar(
        positions + bar_width / 2,
        sorted_results[tuned_column],
        bar_width,
        label="튜닝 모델",
        color="#2171B5",
    )
    axis.set_title(title)
    axis.set_ylabel(y_label)
    axis.set_xlabel("회귀 알고리즘")
    axis.set_xticks(positions, sorted_results["표시명"], rotation=10)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)

    # 각 막대 위에 실제 지표값을 표시합니다.
    for bars in (baseline_bars, tuned_bars):
        for bar in bars:
            value = bar.get_height()
            vertical_offset = 3 if value >= 0 else -12
            axis.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, vertical_offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=8,
            )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURES_DIR / file_name
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"튜닝 비교 그래프 저장: {output_path}")


def print_overfitting_notes(results: pd.DataFrame) -> None:
    """튜닝 후 학습 R²와 검증 R² 차이로 과적합 가능성을 참고용으로 출력합니다."""
    print("\n[튜닝 모델 과대적합·과소적합 참고]")
    for _, row in results.iterrows():
        gap = float(row["학습-검증 R² 차이"])
        if gap >= 0.10:
            note = "학습·검증 차이가 커 과대적합 가능성이 큽니다."
        elif gap >= 0.05:
            note = "학습 점수가 더 높아 약한 과대적합 가능성이 있습니다."
        elif row["튜닝 학습 R²"] < 0.30 and row["튜닝 검증 R²"] < 0.30:
            note = "두 점수가 낮아 과소적합 또는 입력 정보 부족 가능성이 있습니다."
        else:
            note = "점수 차이만으로 뚜렷한 과대적합을 단정하기 어렵습니다."
        print(f"{row['표시명']}: R² 차이={gap:.4f} - {note}")


def main() -> None:
    """기본 분할을 재사용해 3개 모델을 튜닝하고 결과를 별도 저장합니다."""
    # 튜닝 비교 그래프의 한글과 마이너스 기호가 올바르게 보이도록 설정합니다.
    sns.set_theme(style="whitegrid")
    selected_font = configure_korean_font()
    plt.rcParams["font.family"] = selected_font
    print(f"그래프 한글 글꼴: {selected_font}")

    # 기존 train.py와 동일한 날짜 분할을 사용합니다.
    data = load_data()
    training, validation, final_test = split_by_contract_date(data)
    print_partition_summary(training, validation, final_test)

    # 최종 평가 데이터는 크기와 날짜만 확인하고 이후 분석에서 제거합니다.
    print("\n최종 평가 데이터는 이번 탐색과 모델 선정에 사용하지 않습니다.")
    del final_test, data
    gc.collect()

    # 교차검증과 마지막 재학습에는 학습 데이터만 사용합니다.
    training_features = training[FEATURE_COLUMNS]
    training_target = training[TARGET_COLUMN]
    validation_features = validation[FEATURE_COLUMNS]
    validation_target = validation[TARGET_COLUMN]
    cv_splits = make_time_ordered_cv(training, n_splits=N_CV_SPLITS)

    # 원본 데이터프레임 복사본은 더 이상 필요하지 않아 삭제합니다.
    del training, validation
    gc.collect()

    # 기존 비교표를 읽기만 하여 같은 검증 자료 기준으로 전후 점수를 비교합니다.
    baseline = load_baseline_results()
    model_specs = get_model_search_spaces()
    tuning_rows = []
    print(
        f"\n총 {len(model_specs)}개 모델, 모델당 {N_ITERATIONS}개 조합, "
        f"{N_CV_SPLITS}회 시간순 교차검증으로 탐색합니다."
    )

    for model_number, specification in enumerate(model_specs, start=1):
        print(f"\n===== 모델 {model_number}/{len(model_specs)} =====")
        tuning_rows.append(
            tune_one_model(
                specification,
                training_features,
                training_target,
                validation_features,
                validation_target,
                cv_splits,
                baseline,
            )
        )

    # 튜닝 결과만 새 파일로 저장하며 기존 model_comparison.csv는 변경하지 않습니다.
    tuning_results = pd.DataFrame(tuning_rows).sort_values(
        "튜닝 검증 R²",
        ascending=False,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tuning_results.to_csv(
        TUNING_RESULTS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n[튜닝 전후 성능 비교]")
    display_columns = [
        "표시명",
        "CV 평균 R²",
        "기본 검증 R²",
        "튜닝 검증 R²",
        "검증 R² 향상",
        "기본 검증 MAE",
        "튜닝 검증 MAE",
        "MAE 개선",
        "튜닝 검증 RMSE",
        "튜닝 소요 시간(초)",
    ]
    print(
        tuning_results[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\n튜닝 결과 저장: {TUNING_RESULTS_FILE}")

    # R²와 MAE 각각에 대해 튜닝 전후를 비교하는 그래프를 저장합니다.
    save_comparison_plot(
        tuning_results,
        baseline_column="기본 검증 R²",
        tuned_column="튜닝 검증 R²",
        title="튜닝 전후 모델별 검증 R² 비교",
        y_label="검증 R² (높을수록 좋음)",
        file_name="09_tuning_validation_r2.png",
        higher_is_better=True,
    )
    save_comparison_plot(
        tuning_results,
        baseline_column="기본 검증 MAE",
        tuned_column="튜닝 검증 MAE",
        title="튜닝 전후 모델별 검증 MAE 비교",
        y_label="검증 MAE(만원, 낮을수록 좋음)",
        file_name="10_tuning_validation_mae.png",
        higher_is_better=False,
    )

    # 현재 최고 모델은 튜닝 뒤 검증 R²만으로 안내합니다.
    best_model = tuning_results.iloc[0]
    print("\n[이번 단계 결과]")
    print(
        f"튜닝 모델 중 검증 R²가 가장 높은 모델: {best_model['표시명']} "
        f"(검증 R²={best_model['튜닝 검증 R²']:.4f}, "
        f"MAE={best_model['튜닝 검증 MAE']:.4f}만 원)"
    )
    print_overfitting_notes(tuning_results)

    if best_model["튜닝 검증 R²"] < 0.8:
        print(
            "검증 R²가 0.8 미만입니다. 최종 평가 데이터를 학습에 사용하거나 "
            "불리한 관측치를 제거하지 않았습니다. 다음 개선 단계에서 학습 데이터 "
            "기반의 추가 탐색과 피처 엔지니어링을 검토하세요."
        )
    else:
        print(
            "검증 R²가 0.8 이상이지만 최종 평가 데이터는 아직 평가하지 않았으므로 "
            "최종 일반화 성능으로 확정하지 않습니다."
        )


if __name__ == "__main__":
    main()
