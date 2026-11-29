"""전처리된 서울시 월세 데이터를 탐색하고 그래프 파일로 저장합니다."""

# 파일 경로를 만들고, 저장이 끝난 그래프 메모리를 정리할 때 사용합니다.
from pathlib import Path

# 그래프를 화면 대신 PNG 파일로 저장하는 백엔드를 선택합니다.
import matplotlib

matplotlib.use("Agg")

# 표 데이터 분석과 그래프 작성에 필요한 라이브러리를 불러옵니다.
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# 이 파일이 있는 폴더에서 입력 CSV와 그래프 폴더를 찾습니다.
BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "rent_clean.csv"
FIGURES_DIR = BASE_DIR / "figures"

# 전처리 결과 CSV에서 실제로 사용하는 컬럼 이름입니다.
RENT_COLUMN = "임대료(만원)"
DISTRICT_COLUMN = "자치구명"
AREA_COLUMN = "임대면적"
DEPOSIT_COLUMN = "보증금(만원)"
BUILDING_YEAR_COLUMN = "건축년도"
BUILDING_TYPE_COLUMN = "건물용도"
CONTRACT_YEAR_COLUMN = "계약연도"
DATE_COLUMN = "계약일"

REQUIRED_COLUMNS = [
    DISTRICT_COLUMN,
    AREA_COLUMN,
    DEPOSIT_COLUMN,
    BUILDING_YEAR_COLUMN,
    BUILDING_TYPE_COLUMN,
    CONTRACT_YEAR_COLUMN,
    DATE_COLUMN,
    RENT_COLUMN,
]
CORRELATION_COLUMNS = [
    AREA_COLUMN,
    DEPOSIT_COLUMN,
    BUILDING_YEAR_COLUMN,
    CONTRACT_YEAR_COLUMN,
    RENT_COLUMN,
]
SCATTER_SAMPLE_LIMIT = 10_000


def configure_korean_font() -> str:
    """설치된 한글 글꼴을 찾아 그래프에 적용하고, 선택한 글꼴 이름을 돌려줍니다."""
    # Windows 맑은 고딕을 먼저 찾고, 없으면 다른 한글 글꼴을 차례로 확인합니다.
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

    # 한글 글꼴을 찾지 못했을 때도 그래프 생성을 계속하고 사용자가 알 수 있게 합니다.
    print("경고: 설치된 한글 글꼴을 찾지 못했습니다. 그래프에서 한글이 깨질 수 있습니다.")
    plt.rcParams["axes.unicode_minus"] = False
    return "기본 글꼴"


def load_data() -> pd.DataFrame:
    """전처리된 CSV를 읽고 필요한 컬럼이 있는지 확인합니다."""
    if not CSV_FILE.is_file():
        raise FileNotFoundError(
            f"{CSV_FILE.name} 파일을 찾을 수 없습니다. "
            "visualize.py와 같은 폴더에 rent_clean.csv를 두세요."
        )

    # 전처리 파일은 UTF-8 BOM 형식으로 저장되어 있으며 계약일은 날짜로 읽습니다.
    data = pd.read_csv(
        CSV_FILE,
        encoding="utf-8-sig",
        parse_dates=[DATE_COLUMN],
        low_memory=False,
    )

    # CSV의 컬럼명이 예상과 다르면 잘못된 분석을 하기 전에 원인을 알립니다.
    missing_columns = set(REQUIRED_COLUMNS).difference(data.columns)
    if missing_columns:
        raise ValueError(
            "rent_clean.csv에 필요한 컬럼이 없습니다: "
            + ", ".join(sorted(missing_columns))
        )

    if data.empty:
        raise ValueError("rent_clean.csv에 분석할 데이터가 없습니다.")

    return data


def print_data_summary(data: pd.DataFrame) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, tuple[float, float, int]
]:
    """전체 데이터 통계와 그래프 해석에 필요한 실제 분석 결과를 출력합니다."""
    # 모든 요약 통계는 표본이 아니라 전체 데이터를 사용해 계산합니다.
    rent_values = data[RENT_COLUMN].to_numpy(dtype=np.float64)
    mean_rent = float(np.mean(rent_values))
    median_rent = float(np.median(rent_values))

    print("\n[데이터 기본 정보]")
    print(f"전체 데이터 크기: {data.shape[0]:,}행 × {data.shape[1]}열")
    print(f"컬럼명: {list(data.columns)}")
    print("자료형:")
    print(data.dtypes.to_string())
    print("컬럼별 결측치 개수:")
    print(data.isna().sum().to_string())
    print("수치형 데이터 기초 통계량:")
    print(data.select_dtypes(include=[np.number]).describe().transpose().to_string())

    # 자치구마다 거래 건수와 월세의 평균·중앙값을 집계합니다.
    district_summary = (
        data.groupby(DISTRICT_COLUMN)[RENT_COLUMN]
        .agg(거래건수="size", 평균월세="mean", 중앙값월세="median")
        .sort_values("평균월세", ascending=False)
    )
    print("\n[자치구별 거래 건수와 월세]")
    print(district_summary.to_string(float_format=lambda value: f"{value:,.2f}"))

    # 건물용도별 거래 건수와 월세의 평균·중앙값을 집계합니다.
    building_summary = (
        data.groupby(BUILDING_TYPE_COLUMN)[RENT_COLUMN]
        .agg(거래건수="size", 평균월세="mean", 중앙값월세="median")
        .sort_values("중앙값월세", ascending=False)
    )
    print("\n[건물용도별 거래 건수와 월세]")
    print(building_summary.to_string(float_format=lambda value: f"{value:,.2f}"))

    # 계약연도별 평균 월세를 계산합니다.
    yearly_mean_rent = data.groupby(CONTRACT_YEAR_COLUMN)[RENT_COLUMN].mean()
    print("\n[계약연도별 평균 월세]")
    print(yearly_mean_rent.to_string(float_format=lambda value: f"{value:,.2f}"))

    # 요청된 5개 수치형 변수로 전체 데이터의 피어슨 상관계수를 계산합니다.
    correlation = data[CORRELATION_COLUMNS].corr()
    print("\n[수치형 변수 간 상관계수]")
    print(correlation.to_string(float_format=lambda value: f"{value:.2f}"))

    # 히스토그램과 같은 5만 원 간격으로 거래가 가장 많은 월세 구간을 계산합니다.
    bin_edges = np.arange(0, 205, 5)
    bin_counts, bin_edges = np.histogram(rent_values, bins=bin_edges)
    busiest_bin = int(np.argmax(bin_counts))
    busiest_range = (
        float(bin_edges[busiest_bin]),
        float(bin_edges[busiest_bin + 1]),
        int(bin_counts[busiest_bin]),
    )

    print("\n[월세 분포 요약]")
    print(
        f"거래가 가장 많이 모인 구간: {busiest_range[0]:.0f}~"
        f"{busiest_range[1]:.0f}만 원, {busiest_range[2]:,}건"
    )
    print(
        f"전체 평균 월세: {mean_rent:.2f}만 원, "
        f"전체 중앙값 월세: {median_rent:.2f}만 원"
    )

    return (
        district_summary,
        building_summary,
        yearly_mean_rent,
        correlation,
        busiest_range,
    )


def save_figure(file_name: str) -> None:
    """현재 그래프를 여백을 정리해 300dpi PNG로 저장하고 메모리에서 닫습니다."""
    output_path = FIGURES_DIR / file_name
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"그래프 저장: {output_path}")


def plot_rent_distribution(
    data: pd.DataFrame, mean_rent: float, median_rent: float
) -> None:
    """전체 월세 데이터의 분포와 평균·중앙값을 히스토그램으로 그립니다."""
    plt.figure(figsize=(10, 6))
    axis = plt.gca()
    sns.histplot(
        data=data,
        x=RENT_COLUMN,
        bins=np.arange(0, 205, 5),
        color="#4C78A8",
        edgecolor="white",
    )
    axis.axvline(
        mean_rent,
        color="#E45756",
        linestyle="--",
        linewidth=2,
        label=f"평균 {mean_rent:.2f}만 원",
    )
    axis.axvline(
        median_rent,
        color="#54A24B",
        linestyle="-.",
        linewidth=2,
        label=f"중앙값 {median_rent:.2f}만 원",
    )
    axis.set_title("서울시 월세 분포")
    axis.set_xlabel("임대료(만원)")
    axis.set_ylabel("거래 건수(건)")
    axis.legend()
    save_figure("01_rent_distribution.png")


def plot_district_mean_rent(district_summary: pd.DataFrame) -> None:
    """서울시 25개 자치구의 평균 월세를 높은 순서로 가로 막대그래프에 표시합니다."""
    # barh는 첫 항목을 아래에 그리므로, 오름차순으로 정렬하면 최고값이 위에 놓입니다.
    sorted_means = district_summary["평균월세"].sort_values(ascending=True)
    figure_height = max(8, len(sorted_means) * 0.34)
    plt.figure(figsize=(11, figure_height))
    axis = plt.gca()
    bars = axis.barh(
        sorted_means.index,
        sorted_means.values,
        color="#4C78A8",
        edgecolor="white",
    )
    axis.set_title("서울시 자치구별 평균 월세")
    axis.set_xlabel("평균 월세(만원)")
    axis.set_ylabel("자치구")
    axis.set_xlim(0, sorted_means.max() * 1.15)

    # 각 막대 끝에 평균 월세를 표시해 값을 바로 비교할 수 있게 합니다.
    for bar, value in zip(bars, sorted_means.values):
        axis.text(
            value + sorted_means.max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}",
            va="center",
            fontsize=9,
        )

    save_figure("02_district_mean_rent.png")


def plot_scatter_relationships(data: pd.DataFrame) -> None:
    """재현 가능한 무작위 표본으로 면적·보증금과 월세의 관계를 그립니다."""
    # 산점도와 회귀선은 최대 10,000행만 사용하고 통계 요약은 전체 자료를 유지합니다.
    sample_size = min(SCATTER_SAMPLE_LIMIT, len(data))
    sample = data.sample(n=sample_size, random_state=42)
    sample_label = f"무작위 표본 {sample_size:,}건 (random_state=42)"

    # 임대면적과 월세의 관계 및 표본 기반 선형 추세선을 그립니다.
    plt.figure(figsize=(9, 6))
    axis = plt.gca()
    sns.regplot(
        data=sample,
        x=AREA_COLUMN,
        y=RENT_COLUMN,
        ci=None,
        scatter_kws={"alpha": 0.25, "s": 18, "color": "#4C78A8"},
        line_kws={"color": "#E45756", "linewidth": 2},
        ax=axis,
    )
    axis.set_title(f"임대면적과 월세의 관계\n{sample_label}")
    axis.set_xlabel("임대면적(㎡)")
    axis.set_ylabel("임대료(만원)")
    save_figure("03_area_rent_scatter.png")

    # 보증금과 월세의 관계 및 표본 기반 선형 추세선을 그립니다.
    plt.figure(figsize=(9, 6))
    axis = plt.gca()
    sns.regplot(
        data=sample,
        x=DEPOSIT_COLUMN,
        y=RENT_COLUMN,
        ci=None,
        scatter_kws={"alpha": 0.25, "s": 18, "color": "#4C78A8"},
        line_kws={"color": "#E45756", "linewidth": 2},
        ax=axis,
    )
    axis.set_title(f"보증금과 월세의 관계\n{sample_label}")
    axis.set_xlabel("보증금(만원)")
    axis.set_ylabel("임대료(만원)")
    save_figure("04_deposit_rent_scatter.png")


def plot_building_type_boxplot(
    data: pd.DataFrame, building_summary: pd.DataFrame
) -> None:
    """건물용도별 전체 월세 분포를 상자수염그림으로 비교합니다."""
    # 중앙값이 높은 건물용도를 왼쪽에 오도록 순서를 정합니다.
    category_order = building_summary.index.tolist()
    plt.figure(figsize=(10, 6))
    axis = plt.gca()
    sns.boxplot(
        data=data,
        x=BUILDING_TYPE_COLUMN,
        y=RENT_COLUMN,
        order=category_order,
        color="#72B7B2",
        showfliers=False,
        ax=axis,
    )
    axis.set_title("건물용도별 월세 분포")
    axis.set_xlabel("건물용도")
    axis.set_ylabel("임대료(만원)")
    axis.tick_params(axis="x", rotation=10)
    save_figure("05_building_type_boxplot.png")


def plot_correlation_heatmap(correlation: pd.DataFrame) -> None:
    """수치형 변수의 상관계수를 색과 숫자로 나타내는 히트맵을 그립니다."""
    plt.figure(figsize=(9, 7))
    axis = plt.gca()
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "상관계수"},
        ax=axis,
    )
    axis.set_title("수치형 변수 간 상관관계")
    axis.set_xlabel("변수")
    axis.set_ylabel("변수")
    save_figure("06_correlation_heatmap.png")


def print_interpretation(
    district_summary: pd.DataFrame,
    building_summary: pd.DataFrame,
    correlation: pd.DataFrame,
    busiest_range: tuple[float, float, int],
) -> None:
    """실제 통계 결과를 보고서에 활용할 수 있도록 핵심 해석을 출력합니다."""
    highest_district = district_summary["평균월세"].idxmax()
    lowest_district = district_summary["평균월세"].idxmin()
    area_correlation = correlation.loc[AREA_COLUMN, RENT_COLUMN]
    deposit_correlation = correlation.loc[DEPOSIT_COLUMN, RENT_COLUMN]
    building_year_correlation = correlation.loc[BUILDING_YEAR_COLUMN, RENT_COLUMN]
    strongest_feature = (
        correlation[RENT_COLUMN]
        .drop(labels=[RENT_COLUMN])
        .abs()
        .idxmax()
    )
    strongest_correlation = correlation.loc[strongest_feature, RENT_COLUMN]

    print("\n[보고서용 핵심 해석]")
    print(
        f"월세 거래는 {busiest_range[0]:.0f}~{busiest_range[1]:.0f}만 원 "
        f"구간에서 가장 많이 관찰됩니다."
    )
    print(
        f"평균 월세가 가장 높은 자치구는 {highest_district}"
        f"({district_summary.loc[highest_district, '평균월세']:.2f}만 원), "
        f"가장 낮은 자치구는 {lowest_district}"
        f"({district_summary.loc[lowest_district, '평균월세']:.2f}만 원)입니다."
    )
    print(f"임대면적과 월세의 전체 데이터 상관계수: {area_correlation:.3f}")
    print(f"보증금과 월세의 전체 데이터 상관계수: {deposit_correlation:.3f}")
    print(
        f"건축년도와 월세의 상관계수: {building_year_correlation:.3f}"
    )
    print(
        f"월세와 가장 강한 선형 상관관계를 보이는 변수는 {strongest_feature}"
        f"(상관계수 {strongest_correlation:.3f})입니다."
    )
    print("건물용도별 거래 건수·평균·중앙값은 위 집계표와 상자수염그림에서 비교할 수 있습니다.")
    print(
        "해석 주의: 상관관계는 인과관계를 뜻하지 않습니다. 자치구별 평균 월세도 "
        "면적·보증금·건축년도·건물용도를 통제하지 않은 단순 비교입니다."
    )


def main() -> None:
    """데이터를 읽고 통계를 출력한 뒤 요청된 여섯 그래프를 저장합니다."""
    # 보고서용 그래프 폴더가 없으면 자동으로 새로 만듭니다.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 한글 글꼴을 설정한 다음 전처리된 자료를 불러옵니다.
    selected_font = configure_korean_font()
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = selected_font
    print(f"그래프 한글 글꼴: {selected_font}")
    data = load_data()

    # 전체 자료에서 통계를 계산하고, 각 그래프에 필요한 집계 결과를 받습니다.
    (
        district_summary,
        building_summary,
        _yearly_mean_rent,
        correlation,
        busiest_range,
    ) = print_data_summary(data)

    # 월세 분포 그래프의 기준선에 사용할 값도 전체 자료로 계산합니다.
    rent_values = data[RENT_COLUMN].to_numpy(dtype=np.float64)
    mean_rent = float(np.mean(rent_values))
    median_rent = float(np.median(rent_values))

    # 분포·자치구·표본 산점도·건물용도·상관관계 그래프를 차례로 저장합니다.
    plot_rent_distribution(data, mean_rent, median_rent)
    plot_district_mean_rent(district_summary)
    plot_scatter_relationships(data)
    plot_building_type_boxplot(data, building_summary)
    plot_correlation_heatmap(correlation)

    # 데이터 분석 결과를 바탕으로 보고서에 넣을 해석을 출력합니다.
    print_interpretation(
        district_summary,
        building_summary,
        correlation,
        busiest_range,
    )
    print(f"\n그래프 6개를 저장했습니다: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
