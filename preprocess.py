"""서울시 전월세 원본 CSV를 월세 예측용 데이터로 전처리합니다."""

# 파일 경로를 만들고, 사용이 끝난 큰 데이터프레임의 메모리를 회수할 때 씁니다.
import gc
from pathlib import Path

# 표 형식의 데이터를 읽고, 정리하고, CSV로 저장하는 데 사용합니다.
import pandas as pd


# 이 파이썬 파일이 있는 폴더를 기준으로 입력·출력 파일 경로를 정합니다.
BASE_DIR = Path(__file__).resolve().parent
# 두 원본 파일은 이 스크립트와 같은 프로젝트 폴더에 있어야 합니다.
INPUT_FILES = [
    BASE_DIR / "서울특별시_전월세가_2024.csv",
    BASE_DIR / "서울특별시_전월세가_2025.csv",
]
# 전처리가 끝난 데이터를 저장할 파일입니다.
OUTPUT_FILE = BASE_DIR / "rent_clean.csv"

# 모델에 사용할 입력 변수입니다. 계약일은 시각화와 시간순 분리에 쓰되,
# 모델의 입력 변수에는 넣지 않습니다.
FEATURE_COLUMNS = [
    "자치구명",
    "법정동명",
    "임대면적",
    "보증금(만원)",
    "건축년도",
    "건물용도",
    "계약연도",
]
# 모델이 예측할 월세 값입니다.
TARGET_COLUMN = "임대료(만원)"
# 최종 CSV에는 모델 입력 변수와 정답에 더해 실제 계약일도 보존합니다.
OUTPUT_COLUMNS = FEATURE_COLUMNS + ["계약일", TARGET_COLUMN]


def load_csv(file_path: Path) -> tuple[pd.DataFrame, str]:
    """cp949를 먼저 시도하고, 실패하면 UTF-8 인코딩으로 CSV를 읽습니다."""
    for encoding in ("cp949", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(file_path, encoding=encoding, low_memory=False), encoding
        except UnicodeDecodeError:
            continue

    raise UnicodeError(
        f"{file_path.name} 파일을 cp949 또는 UTF-8 인코딩으로 읽을 수 없습니다."
    )


def print_data_summary(title: str, data: pd.DataFrame) -> None:
    """데이터 크기, 컬럼명, 자료형, 기초 통계량을 출력합니다."""
    print(f"\n[{title}]")
    print(f"데이터 크기: {data.shape[0]:,}행 × {data.shape[1]}열")
    print(f"컬럼명: {list(data.columns)}")
    print("자료형:")
    print(data.dtypes.to_string())
    print("기초 통계량:")
    print(data.describe(include="all").transpose().to_string())


def main() -> None:
    """두 원본 파일을 합치고 분석 범위에 맞는 월세 데이터를 저장합니다."""
    missing_files = [path.name for path in INPUT_FILES if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "프로젝트 폴더에서 다음 원본 CSV 파일을 찾을 수 없습니다: "
            + ", ".join(missing_files)
        )

    dataframes = []
    for file_path in INPUT_FILES:
        dataframe, encoding = load_csv(file_path)
        print(f"{file_path.name} 파일을 {encoding} 인코딩으로 읽었습니다.")
        print_data_summary(file_path.name, dataframe)
        dataframes.append(dataframe)

    expected_columns = list(dataframes[0].columns)
    if any(list(dataframe.columns) != expected_columns for dataframe in dataframes[1:]):
        raise ValueError("두 CSV 파일의 컬럼 구성이나 순서가 서로 다릅니다.")

    # 계약연도는 원본 컬럼이 아니라 계약일에서 새로 계산합니다.
    required_columns = set(OUTPUT_COLUMNS + ["전월세구분"])
    # 계약연도는 원본 컬럼이 아니라 실제 계약일에서 계산하는 컬럼입니다.
    required_columns.discard("계약연도")
    missing_columns = required_columns.difference(expected_columns)
    if missing_columns:
        raise ValueError(
            "원본 CSV에 필요한 컬럼이 없습니다: " + ", ".join(sorted(missing_columns))
        )

    # 두 원본의 모든 컬럼을 기준으로 합친 뒤, 모든 값이 같은 행을 제거합니다.
    combined = pd.concat(dataframes, ignore_index=True)
    rows_before_deduplication = len(combined)
    # 통합이 끝났으므로 원본 데이터프레임 목록은 더 이상 보관하지 않습니다.
    del dataframes, dataframe
    gc.collect()

    # 완전히 같은 행의 개수를 먼저 세고, 모든 컬럼을 기준으로 중복을 제거합니다.
    duplicate_count = int(combined.duplicated().sum())
    combined = combined.drop_duplicates()
    rows_after_deduplication = len(combined)

    print("\n[파일 통합 및 중복 제거]")
    print(f"통합 직후 행 수: {rows_before_deduplication:,}")
    print(f"완전 중복으로 제거한 행 수: {duplicate_count:,}")
    print(f"중복 제거 후 행 수: {rows_after_deduplication:,}")

    # 월세 행만 복사한 뒤, 큰 통합 데이터프레임은 삭제해 메모리를 확보합니다.
    monthly = combined.loc[combined["전월세구분"].eq("월세")].copy()
    rows_excluded_as_non_monthly = rows_after_deduplication - len(monthly)
    del combined
    gc.collect()

    # 실제 계약일을 날짜 자료형으로 바꾸고, 그 날짜에서 계약연도를 계산합니다.
    parsed_contract_dates = pd.to_datetime(
        monthly["계약일"].astype("string"),
        format="%Y%m%d",
        errors="coerce",
    )
    monthly["계약일"] = parsed_contract_dates
    monthly["계약연도"] = parsed_contract_dates.dt.year

    # 수치 컬럼은 숫자 자료형으로 바꿉니다. 변환할 수 없는 값은 결측치가 됩니다.
    numeric_columns = [
        "임대면적",
        "보증금(만원)",
        "임대료(만원)",
        "건축년도",
    ]
    for column in numeric_columns:
        monthly[column] = pd.to_numeric(monthly[column], errors="coerce")

    # 분석 범위 필터가 결측 행을 먼저 걸러낼 수 있으므로, 적용 전 결측치를 기록합니다.
    missing_before_scope = monthly[OUTPUT_COLUMNS].isna().sum()
    missing_rows_before_scope = int(monthly[OUTPUT_COLUMNS].isna().any(axis=1).sum())
    missing_cells_before_scope = int(missing_before_scope.sum())

    print("\n[월세 및 계약연도 확인]")
    print(f"중복 제거 후 월세 행 수: {len(monthly):,}")
    print(f"계약일을 날짜로 변환하지 못한 행 수: {parsed_contract_dates.isna().sum():,}")
    print("실제 계약일 기준 계약연도별 행 수:")
    print(monthly["계약연도"].value_counts(dropna=False).sort_index().to_string())
    print("분석 범위 적용 전 선택 컬럼별 결측치 수:")
    print(missing_before_scope.to_string())

    # 아래 조건은 오류 판정이 아니라 자취생 대상 서비스의 분석 범위입니다.
    analysis_scope = (
        monthly["계약연도"].isin([2024, 2025])
        & monthly["임대면적"].between(10, 40)
        & monthly["보증금(만원)"].between(0, 10000)
        & monthly["임대료(만원)"].gt(0)
        & monthly["임대료(만원)"].le(200)
        & monthly["건축년도"].ge(1900)
        & monthly["건축년도"].le(monthly["계약연도"])
        & monthly["건물용도"].isin(
            ["아파트", "연립다세대", "단독다가구", "오피스텔"]
        )
    )
    scoped_data = monthly.loc[analysis_scope, OUTPUT_COLUMNS].copy()
    rows_excluded_by_scope = len(monthly) - len(scoped_data)
    missing_after_scope = scoped_data.isna().sum()
    missing_rows_after_scope = int(scoped_data.isna().any(axis=1).sum())
    missing_cells_after_scope = int(missing_after_scope.sum())
    missing_rows_excluded_by_scope = int(
        monthly.loc[~analysis_scope, OUTPUT_COLUMNS].isna().any(axis=1).sum()
    )

    print("\n[분석 범위 적용]")
    print(
        "이 단계의 제외는 오류 데이터 판정이 아니라 지정한 분석 범위 "
        "(서울 25개 자치구의 원본 자료, 2024~2025년 계약, 면적·보증금·월세(0만원 초과~"
        "200만원 이하)·"
        "건축년도 및 건물용도 조건)에 따른 것입니다."
    )
    print(f"분석 범위 적용 전 월세 데이터 행 수: {len(monthly):,}")
    print(f"분석 범위에 따라 제외된 행 수: {rows_excluded_by_scope:,}")
    print(
        "분석 범위 적용으로 제외된 행 중 결측값이 있던 행 수: "
        f"{missing_rows_excluded_by_scope:,}"
    )
    print(f"분석 범위 적용 후 행 수: {len(scoped_data):,}")
    print(
        f"분석 범위 적용 전 결측값이 있는 행 수: {missing_rows_before_scope:,}"
    )
    print(f"분석 범위 적용 전 결측 셀 수: {missing_cells_before_scope:,}")
    print(
        f"분석 범위 적용 후 결측값이 있는 행 수: {missing_rows_after_scope:,}"
    )
    print(f"분석 범위 적용 후 결측 셀 수: {missing_cells_after_scope:,}")
    print("분석 범위 적용 후 선택 컬럼별 결측치 수:")
    print(missing_after_scope.to_string())

    # 월세만 추린 뒤에는 원본 데이터와 분석용 임시 마스크가 더 이상 필요하지 않습니다.
    del monthly, parsed_contract_dates, analysis_scope
    gc.collect()

    # 분석용 계약일 또는 모델 입력값·정답이 비어 있는 행을 별도로 제거합니다.
    rows_before_missing_removal = len(scoped_data)
    cleaned_data = scoped_data.dropna(subset=OUTPUT_COLUMNS).copy()
    removed_missing_count = rows_before_missing_removal - len(cleaned_data)
    del scoped_data
    gc.collect()

    # 계약연도와 금액은 정수, 면적은 실수, 계약일은 날짜 자료형으로 보관합니다.
    integer_columns = [
        "보증금(만원)",
        "건축년도",
        "계약연도",
        "임대료(만원)",
    ]
    for column in integer_columns:
        cleaned_data[column] = cleaned_data[column].astype("int64")
    cleaned_data["임대면적"] = cleaned_data["임대면적"].astype("float64")

    # 유효한 행이 하나도 없으면 빈 결과 파일을 만들지 않고 원인을 알립니다.
    if cleaned_data.empty:
        raise ValueError("분석 범위를 적용한 뒤 남은 데이터가 없습니다.")

    # 모델용 입력 변수는 그대로 두고, 계약일은 별도 컬럼으로 결과에 보존합니다.
    cleaned_data = cleaned_data[OUTPUT_COLUMNS].reset_index(drop=True)
    cleaned_data.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
    )

    # 전처리 전후 행 수와 제거 사유별 개수를 요약해 출력합니다.
    print("\n[전처리 결과]")
    print(f"전처리 전 전체 데이터 개수: {rows_before_deduplication:,}")
    print(f"전처리 후 전체 데이터 개수: {len(cleaned_data):,}")
    print(f"중복 제거 개수: {duplicate_count:,}")
    print(f"전세·기타 데이터 제외 개수: {rows_excluded_as_non_monthly:,}")
    print(f"분석 범위에 따라 제외된 데이터 개수: {rows_excluded_by_scope:,}")
    print(
        "결측치로 제외된 행 개수(분석 범위 필터 및 명시적 제거 포함): "
        f"{missing_rows_excluded_by_scope + removed_missing_count:,}"
    )
    print(f"분석 범위 적용 후 dropna로 제거한 행 개수: {removed_missing_count:,}")
    print(f"최종 결측치 개수: {int(cleaned_data.isna().sum().sum()):,}")
    print(
        f"최종 데이터 크기: {cleaned_data.shape[0]:,}행 × "
        f"{cleaned_data.shape[1]}열"
    )
    print(f"최종 컬럼명: {list(cleaned_data.columns)}")
    print(
        f"평균 월세: {cleaned_data[TARGET_COLUMN].mean():.2f}만 원, "
        f"중앙값 월세: {cleaned_data[TARGET_COLUMN].median():.2f}만 원"
    )
    print("계약연도별 데이터 개수:")
    print(cleaned_data["계약연도"].value_counts().sort_index().to_string())
    print("자치구별 데이터 개수:")
    print(cleaned_data["자치구명"].value_counts().sort_index().to_string())
    print("건물용도별 데이터 개수:")
    print(cleaned_data["건물용도"].value_counts().sort_index().to_string())
    print("최종 자료형:")
    print(cleaned_data.dtypes.to_string())
    print("최종 수치형 기초 통계량:")
    print(cleaned_data.describe().transpose().to_string())
    print(f"\n전처리 데이터를 저장했습니다: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()