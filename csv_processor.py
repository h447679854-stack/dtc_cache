"""Car Scanner ELM OBD2 CSV 전처리, 비진단 열 제거, 다운샘플링 및 핵심 센서 이상 추출 모듈."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dtc_manager import parse_dtc_codes

HEAD_PRESERVE_ROWS = 40
DEFAULT_MAX_OUTPUT_ROWS = 110

# 비진단 열 필터 (우선 제외)
EXCLUDE_COLUMN_KEYWORDS = [
    "gps",
    "latitude",
    "longitude",
    "altitude",
    "bearing",
    "compass",
    "위도",
    "경도",
    "고도",
    "방위",
    "gyro",
    "accelerometer",
    "accel",
    "g-force",
    "pitch",
    "roll",
    "yaw",
    "자이로",
    "가속도",
    "phone",
    "device battery",
    "휴대폰",
    "스마트폰",
    "trip",
    "odometer",
    "distance",
    "주행거리",
    "적산",
    "fuel cost",
    "연료비",
    "instant fuel",
    "avg speed",
    "평균 속도",
    "gps speed",
    "vehicle speed",
    "차량 속도",
    "차속",
]

# 보존할 진단 핵심 열 패턴 (정규식)
KEEP_COLUMN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("time", re.compile(r"(^seconds?$|^time|timestamp|시간|경과)", re.IGNORECASE)),
    ("rpm", re.compile(r"(rpm|engine\s*speed|엔진\s*회전|회전수)", re.IGNORECASE)),
    ("voltage", re.compile(r"(volt|vbat|전압|제어\s*모듈)", re.IGNORECASE)),
    ("frp", re.compile(r"(rail|frp|fuel\s*(rail)?\s*press|연료\s*레일|레일\s*압력|연료\s*압력)", re.IGNORECASE)),
    ("ect", re.compile(r"(coolant|ect|water\s*temp|냉각수)", re.IGNORECASE)),
    ("iat", re.compile(r"(intake\s*air|iat|흡기\s*온도|흡입\s*공기)", re.IGNORECASE)),
    ("stft", re.compile(r"(stft|short\s*term|단기\s*연료)", re.IGNORECASE)),
    ("ltft", re.compile(r"(ltft|long\s*term|장기\s*연료)", re.IGNORECASE)),
    ("maf_map", re.compile(r"(maf|mass\s*air|air\s*flow|공기\s*유량|map\b|manifold|boost|흡기\s*압력|매니폴드|부스트|과급)", re.IGNORECASE)),
    ("throttle", re.compile(r"(throttle|tps|스로틀)", re.IGNORECASE)),
    ("o2", re.compile(r"(o2|oxygen|lambda|afr|람다|산소)", re.IGNORECASE)),
    ("dtc", re.compile(r"(dtc|trouble|fault\s*code|고장\s*코드|고장코드)", re.IGNORECASE)),
]


@dataclass
class ProcessedCSVResult:
    """전처리된 Car Scanner CSV 데이터 및 결정론적 사전 분석 결과."""

    encoding: str
    delimiter: str
    original_rows: int
    output_rows: int
    preserved_head_rows: int
    kept_columns: list[str]
    dropped_columns: list[str]
    cleaned_full_df: pd.DataFrame
    downsampled_df: pd.DataFrame
    compact_csv_text: str
    diagnostics_summary: dict[str, Any] = field(default_factory=dict)
    extracted_dtcs: list[str] = field(default_factory=list)
    anomaly_flags: list[str] = field(default_factory=list)


def detect_encoding_and_decode(raw_bytes: bytes) -> tuple[str, str]:
    """utf-8-sig, utf-8, cp949, euc-kr 순으로 인코딩을 자동 감지해 디코딩한다."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        try:
            return raw_bytes.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError:
            pass

    for enc in ("utf-8", "cp949", "euc-kr"):
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue

    return raw_bytes.decode("latin-1", errors="replace"), "latin-1"


def detect_delimiter(text: str) -> str:
    """CSV 텍스트에서 구분자(',' 또는 ';')를 자동 감지한다."""
    sample_lines = [line for line in text.splitlines()[:15] if line.strip()]
    sample_text = "\n".join(sample_lines)

    if sample_lines:
        header = sample_lines[0]
        semi_count = header.count(";")
        comma_count = header.count(",")
        if semi_count > 0 and semi_count >= comma_count:
            return ";"
        if comma_count > 0 and comma_count > semi_count:
            return ","

    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;")
        if dialect.delimiter in (",", ";"):
            return dialect.delimiter
    except csv.Error:
        pass

    return ";" if sample_text.count(";") > sample_text.count(",") else ","


def _is_excluded_column(col_name: str) -> bool:
    lowered = col_name.strip().lower()
    return any(kw in lowered for kw in EXCLUDE_COLUMN_KEYWORDS)


def _classify_diagnostic_column(col_name: str) -> str | None:
    if _is_excluded_column(col_name):
        return None
    for category, pattern in KEEP_COLUMN_PATTERNS:
        if pattern.search(col_name):
            return category
    return None


def _to_numeric_series(series: pd.Series, delimiter: str) -> pd.Series:
    """세미콜론 구분 CSV의 소수점 쉼표('12,45')까지 포함해 숫자형으로 변환한다."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip()
    if delimiter == ";":
        cleaned = cleaned.str.replace(",", ".", regex=False)
    cleaned = cleaned.str.replace(r"[^0-9eE+\-.]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _downsample_preserving_head(
    df: pd.DataFrame,
    head_rows: int = HEAD_PRESERVE_ROWS,
    max_total_rows: int = DEFAULT_MAX_OUTPUT_ROWS,
) -> pd.DataFrame:
    """초반 head_rows(기본 40행)는 원본 그대로 보존하고 나머지 구간만 균등 다운샘플링한다."""
    total = len(df)
    if total <= max_total_rows or total <= head_rows:
        return df.copy()

    head_df = df.iloc[:head_rows]
    tail_df = df.iloc[head_rows:]
    tail_budget = max(10, max_total_rows - head_rows)

    if len(tail_df) <= tail_budget:
        return df.copy()

    indices = np.linspace(0, len(tail_df) - 1, num=tail_budget, dtype=int)
    # 중복 인덱스 제거 후 순서 유지
    unique_indices = list(dict.fromkeys(indices.tolist()))
    sampled_tail = tail_df.iloc[unique_indices]
    return pd.concat([head_df, sampled_tail], axis=0)


def _extract_bank_tag(col_name: str) -> str:
    lowered = col_name.lower()
    if "bank 2" in lowered or "b2" in lowered or "뱅크 2" in lowered or "뱅크2" in lowered:
        return "Bank 2"
    if "bank 1" in lowered or "b1" in lowered or "뱅크 1" in lowered or "뱅크1" in lowered:
        return "Bank 1"
    return "Bank 1"


def _analyze_cleaned_dataframe(
    df: pd.DataFrame,
    col_categories: dict[str, str],
    delimiter: str,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """전체 전처리 데이터에서 핵심 진단 수치 및 이상 징후를 사전 계산한다."""
    summary: dict[str, Any] = {}
    flags: list[str] = []
    extracted_dtcs: list[str] = []

    numeric_df = pd.DataFrame(index=df.index)
    for col, cat in col_categories.items():
        if cat == "dtc":
            col_text = " ".join(df[col].dropna().astype(str).tolist())
            for code in parse_dtc_codes(col_text):
                if code not in extracted_dtcs:
                    extracted_dtcs.append(code)
        else:
            numeric_df[col] = _to_numeric_series(df[col], delimiter)

    # 1. 전압 분석 (크랭킹 40행 vs 전체)
    volt_cols = [c for c, cat in col_categories.items() if cat == "voltage"]
    if volt_cols:
        v_col = volt_cols[0]
        v_all = numeric_df[v_col].dropna()
        v_head = numeric_df[v_col].iloc[:HEAD_PRESERVE_ROWS].dropna()
        if not v_all.empty:
            min_v = float(v_all.min())
            max_v = float(v_all.max())
            head_min_v = float(v_head.min()) if not v_head.empty else min_v
            summary["voltage"] = {
                "column": v_col,
                "min_v": round(min_v, 2),
                "max_v": round(max_v, 2),
                "cranking_min_v": round(head_min_v, 2),
            }
            if head_min_v < 9.5 or min_v < 9.5:
                flags.append(
                    f"[저전압 크랭킹 경고] 최소 전압 {min(head_min_v, min_v):.2f}V (< 9.5V): "
                    "ECU 리셋 및 허위 센서/CAN 통신 오류 유발 가능"
                )

    # 2. RPM 및 연료 레일 압력(FRP) 분석
    rpm_cols = [c for c, cat in col_categories.items() if cat == "rpm"]
    if rpm_cols:
        r_col = rpm_cols[0]
        r_all = numeric_df[r_col].dropna()
        if not r_all.empty:
            summary["rpm"] = {
                "column": r_col,
                "min_rpm": round(float(r_all.min()), 1),
                "max_rpm": round(float(r_all.max()), 1),
                "mean_rpm": round(float(r_all.mean()), 1),
            }

    frp_cols = [c for c, cat in col_categories.items() if cat == "frp"]
    if frp_cols:
        f_col = frp_cols[0]
        f_all = numeric_df[f_col].dropna()
        f_head = numeric_df[f_col].iloc[:HEAD_PRESERVE_ROWS].dropna()
        if not f_all.empty:
            f_min = float(f_all.min())
            f_max = float(f_all.max())
            f_start = float(f_head.iloc[0]) if not f_head.empty else f_min
            f_head_max = float(f_head.max()) if not f_head.empty else f_max
            summary["frp"] = {
                "column": f_col,
                "min": round(f_min, 1),
                "max": round(f_max, 1),
                "initial": round(f_start, 1),
                "head_max": round(f_head_max, 1),
            }
            if f_max <= f_start + 50 and f_max < 500:
                flags.append(
                    f"[연료 레일 압력(FRP) 상승 미흡] 초기 {f_start:.1f} → 최대 {f_max:.1f}: "
                    "크랭킹 중 고압/저압 연료압력 형성 여부 우선 점검 필요"
                )

    # 3. 냉각수 온도(ECT) 및 흡기 온도(IAT) 단선/단락 판별
    for cat, label in (("ect", "냉각수 온도(ECT)"), ("iat", "흡기 온도(IAT)")):
        t_cols = [c for c, k in col_categories.items() if k == cat]
        if not t_cols:
            continue
        t_col = t_cols[0]
        t_all = numeric_df[t_col].dropna()
        if t_all.empty:
            continue
        t_min = float(t_all.min())
        t_max = float(t_all.max())
        summary[cat] = {
            "column": t_col,
            "min_c": round(t_min, 1),
            "max_c": round(t_max, 1),
        }
        if t_max <= -39.5:
            flags.append(
                f"[{label} -40°C 고정] 측정치 {t_min:.1f}~{t_max:.1f}°C: 센서 단선(Open Circuit) 또는 커넥터 탈거 판정"
            )
        elif t_min >= 140.0 or t_max >= 140.0:
            flags.append(
                f"[{label} 140°C 이상 이상치] 최대 {t_max:.1f}°C: 센서 접지 단락(Short Circuit) 또는 실제 과열 점검 필요"
            )

    # 4. 단기(STFT) + 장기(LTFT) 연료보정 합산 ±10% 초과 판별
    stft_by_bank: dict[str, str] = {}
    ltft_by_bank: dict[str, str] = {}
    for col, cat in col_categories.items():
        if cat == "stft":
            stft_by_bank.setdefault(_extract_bank_tag(col), col)
        elif cat == "ltft":
            ltft_by_bank.setdefault(_extract_bank_tag(col), col)

    trim_summary: dict[str, Any] = {}
    for bank in sorted(set(stft_by_bank) | set(ltft_by_bank)):
        s_col = stft_by_bank.get(bank)
        l_col = ltft_by_bank.get(bank)
        if s_col and l_col:
            combined = numeric_df[s_col] + numeric_df[l_col]
            valid = combined.dropna()
            if not valid.empty:
                max_pos = float(valid.max())
                min_neg = float(valid.min())
                peak_abs = max_pos if abs(max_pos) >= abs(min_neg) else min_neg
                trim_summary[bank] = {
                    "stft_col": s_col,
                    "ltft_col": l_col,
                    "combined_min_pct": round(min_neg, 2),
                    "combined_max_pct": round(max_pos, 2),
                    "combined_mean_pct": round(float(valid.mean()), 2),
                }
                if abs(peak_abs) > 10.0:
                    direction = "희박 보정(+)" if peak_abs > 0 else "농후 보정(-)"
                    flags.append(
                        f"[{bank} 연료보정(STFT+LTFT) ±10% 초과] 최대 합산 {peak_abs:+.1f}% ({direction}): "
                        "흡기/진공 누설, MAF/MAP 오염, 연료압력, O2 센서 노후화 점검"
                    )
        elif l_col:
            valid = numeric_df[l_col].dropna()
            if not valid.empty:
                peak_abs = float(valid.loc[valid.abs().idxmax()])
                trim_summary[bank] = {
                    "ltft_col": l_col,
                    "ltft_mean_pct": round(float(valid.mean()), 2),
                    "ltft_peak_pct": round(peak_abs, 2),
                }
                if abs(peak_abs) > 10.0:
                    flags.append(
                        f"[{bank} 장기 연료보정(LTFT) ±10% 초과] 피크 {peak_abs:+.1f}%: "
                        "흡기 누설, MAF/MAP, 연료계통 점검"
                    )

    if trim_summary:
        summary["fuel_trim"] = trim_summary

    return summary, extracted_dtcs, flags


def process_car_scanner_csv(
    raw_bytes: bytes,
    max_output_rows: int = DEFAULT_MAX_OUTPUT_ROWS,
) -> ProcessedCSVResult:
    """Car Scanner ELM OBD2 CSV 바이트를 읽어 정제·다운샘플링·사전분석 결과를 반환한다."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("업로드된 CSV 파일이 비어 있습니다.")

    text, encoding = detect_encoding_and_decode(raw_bytes)
    delimiter = detect_delimiter(text)

    df = pd.read_csv(
        io.StringIO(text),
        sep=delimiter,
        engine="python",
        on_bad_lines="skip",
    )

    # 불필요한 Unnamed 빈 열 제거
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed:")]]
    df.columns = [str(c).strip() for c in df.columns]

    if df.empty or len(df.columns) == 0:
        raise ValueError("CSV에서 유효한 데이터 행 또는 열을 파싱하지 못했습니다.")

    kept_columns: list[str] = []
    dropped_columns: list[str] = []
    col_categories: dict[str, str] = {}

    for col in df.columns:
        cat = _classify_diagnostic_column(col)
        if cat is not None:
            kept_columns.append(col)
            col_categories[col] = cat
        else:
            dropped_columns.append(col)

    if not kept_columns:
        raise ValueError(
            "진단에 필요한 OBD-II 센서 열(RPM, 전압, 냉각수, FRP, 연료보정 등)을 찾지 못했습니다."
        )

    cleaned_df = df[kept_columns].copy()
    # 모든 셀이 NaN인 행 제거
    cleaned_df = cleaned_df.dropna(how="all").reset_index(drop=True)

    diagnostics_summary, extracted_dtcs, anomaly_flags = _analyze_cleaned_dataframe(
        cleaned_df, col_categories, delimiter
    )

    downsampled_df = _downsample_preserving_head(
        cleaned_df,
        head_rows=HEAD_PRESERVE_ROWS,
        max_total_rows=max_output_rows,
    )

    compact_csv_text = downsampled_df.to_csv(index=False)

    return ProcessedCSVResult(
        encoding=encoding,
        delimiter=delimiter,
        original_rows=len(cleaned_df),
        output_rows=len(downsampled_df),
        preserved_head_rows=min(HEAD_PRESERVE_ROWS, len(cleaned_df)),
        kept_columns=kept_columns,
        dropped_columns=dropped_columns,
        cleaned_full_df=cleaned_df,
        downsampled_df=downsampled_df,
        compact_csv_text=compact_csv_text,
        diagnostics_summary=diagnostics_summary,
        extracted_dtcs=extracted_dtcs,
        anomaly_flags=anomaly_flags,
    )
