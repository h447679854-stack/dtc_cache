"""벤츠 E클래스(W213) 자동차정비기능장 수준 OBD-II 고장진단 Streamlit 웹 앱."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from csv_processor import ProcessedCSVResult, process_car_scanner_csv
from diagnostics import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    DiagnosisContext,
    get_config_value,
    get_gemini_api_key,
    run_ai_diagnosis,
)
from dtc_manager import (
    DTCDatabaseState,
    load_dtc_database,
    parse_dtc_codes,
    resolve_dtc_list,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = BASE_DIR / "sample_w213_log.csv"

VEHICLE_OPTIONS = [
    "W213 E200 / E300 가솔린 (M274 / M264 2.0 Turbo GDI)",
    "W213 E400 / E450 V6 가솔린 (M276 3.0 Bi-Turbo GDI)",
    "W213 E220d 디젤 (OM654 2.0 CRDi SCR/DPF)",
    "기타 벤츠 / 범용 OBD-II 차량",
]

NO_START_OPTIONS = [
    "시동 가능 (경고등 점등 / 부조 / 출력 저하)",
    "시동 불가 (크랭킹은 되나 시동 안 걸림 - Crank No Start)",
    "시동 불가 (크랭킹 자체 불능 - No Crank)",
]


@st.cache_resource(show_spinner=False)
def get_cached_dtc_db() -> DTCDatabaseState:
    """로컬 캐시(dtc_cache.json) 및 W213 커스텀 DB를 로드한다."""
    return load_dtc_database(force_refresh=False)


def _inject_mobile_friendly_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 820px;
        }
        .diag-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #0f172a;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            margin-bottom: 1rem;
        }
        .dtc-badge-custom {
            display: inline-block;
            background: #fef2f2;
            color: #991b1b;
            border: 1px solid #fecaca;
            border-radius: 6px;
            padding: 2px 8px;
            font-weight: 700;
            font-size: 0.85rem;
            margin-right: 6px;
        }
        .dtc-badge-std {
            display: inline-block;
            background: #eff6ff;
            color: #1e40af;
            border: 1px solid #bfdbfe;
            border-radius: 6px;
            padding: 2px 8px;
            font-weight: 700;
            font-size: 0.85rem;
            margin-right: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(db_state: DTCDatabaseState) -> tuple[DTCDatabaseState, str]:
    try:
        get_gemini_api_key()
        key_ready = True
    except RuntimeError:
        key_ready = False

    with st.sidebar:
        st.header("시스템 설정 및 DB 상태")

        if key_ready:
            st.success("GEMINI_API_KEY 연결됨")
        else:
            st.error("GEMINI_API_KEY 미설정")
            st.caption("로컬 `.env` 또는 Streamlit Cloud `Secrets`에 키를 입력하세요.")

        env_model = get_config_value("GEMINI_MODEL")
        default_idx = (
            SUPPORTED_MODELS.index(env_model)
            if env_model in SUPPORTED_MODELS
            else SUPPORTED_MODELS.index(DEFAULT_MODEL)
        )
        selected_model = st.selectbox(
            "Gemini 진단 모델",
            options=list(SUPPORTED_MODELS),
            index=default_idx,
            help="최신 google-genai 공식 SDK(interactions API)로 호출합니다.",
        )

        st.divider()
        st.subheader("DTC 데이터베이스")
        st.caption(db_state.status_message)
        col1, col2 = st.columns(2)
        col1.metric("표준 코드", f"{db_state.public_count:,}")
        col2.metric("W213 특화", f"{db_state.custom_count:,}")
        if db_state.updated_at:
            st.caption(f"캐시 갱신: {db_state.updated_at}")

        if st.button("GitHub DTC DB 동기화", use_container_width=True):
            with st.spinner("GitHub 공개 DTC 저장소 동기화 중..."):
                refreshed = load_dtc_database(force_refresh=True)
                st.cache_resource.clear()
                st.session_state["dtc_db_override"] = refreshed
                db_state = refreshed
            if refreshed.warnings:
                for w in refreshed.warnings:
                    st.warning(w)
            st.success(refreshed.status_message)

        with st.expander("W213 다빈도 커스텀 코드 검색"):
            q = st.text_input("코드 또는 키워드", placeholder="예: P052E, NOx, 서모스탯")
            custom_entries = [e for e in db_state.entries.values() if e.is_w213_custom]
            if q.strip():
                ql = q.strip().lower()
                custom_entries = [
                    e
                    for e in custom_entries
                    if ql in e.code.lower() or ql in e.custom_description.lower()
                ]
            for e in custom_entries[:15]:
                st.markdown(f"**`{e.code}`** — {e.custom_description}")

    return db_state, selected_model


def _render_csv_summary(csv_res: ProcessedCSVResult) -> None:
    st.subheader("Car Scanner CSV 전처리 요약")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("원본 행", f"{csv_res.original_rows:,}")
    m2.metric("전송 행", f"{csv_res.output_rows:,}")
    m3.metric("초반 보존", f"{csv_res.preserved_head_rows}행")
    m4.metric("유지 열", f"{len(csv_res.kept_columns)}개")

    st.caption(
        f"감지 인코딩: `{csv_res.encoding}` | 구분자: `'{csv_res.delimiter}'` | "
        f"제거된 비진단 열({len(csv_res.dropped_columns)}개): "
        f"{', '.join(csv_res.dropped_columns) if csv_res.dropped_columns else '없음'}"
    )

    # 주요 센서 KPI 카드
    summary = csv_res.diagnostics_summary
    k1, k2, k3, k4 = st.columns(4)

    volt = summary.get("voltage")
    if volt:
        k1.metric(
            "최소 크랭킹 전압",
            f"{volt['cranking_min_v']:.2f} V",
            delta="9.5V 미만 위험" if volt["cranking_min_v"] < 9.5 else "정상 범위",
            delta_color="inverse" if volt["cranking_min_v"] < 9.5 else "normal",
        )

    frp = summary.get("frp")
    if frp:
        k2.metric("연료 레일 압력(최대)", f"{frp['max']:,.0f}")

    ect = summary.get("ect")
    if ect:
        k3.metric("냉각수(ECT)", f"{ect['min_c']:.0f}~{ect['max_c']:.0f} °C")

    trim = summary.get("fuel_trim", {})
    if trim:
        first_bank = next(iter(trim.values()))
        if "combined_max_pct" in first_bank:
            peak = (
                first_bank["combined_max_pct"]
                if abs(first_bank["combined_max_pct"]) >= abs(first_bank["combined_min_pct"])
                else first_bank["combined_min_pct"]
            )
            k4.metric(
                "STFT+LTFT 피크",
                f"{peak:+.1f} %",
                delta="±10% 초과" if abs(peak) > 10 else "정상 범위",
                delta_color="inverse" if abs(peak) > 10 else "normal",
            )

    if csv_res.anomaly_flags:
        for flag in csv_res.anomaly_flags:
            st.warning(flag)
    else:
        st.info("사전 규칙 기준 극단적 센서 이상치(9.5V 미만, ±10% 초과, -40°C/140°C 고정)가 감지되지 않았습니다.")

    with st.expander("전처리·다운샘플링된 CSV 데이터 미리보기"):
        st.dataframe(csv_res.downsampled_df, use_container_width=True, height=260)


def main() -> None:
    st.set_page_config(
        page_title="벤츠 W213 정비기능장 AI 진단",
        page_icon="🔧",
        layout="centered",
    )
    _inject_mobile_friendly_css()

    db_state = st.session_state.get("dtc_db_override") or get_cached_dtc_db()
    db_state, selected_model = _render_sidebar(db_state)

    st.title("🔧 벤츠 E클래스(W213) OBD-II 정밀 진단")
    st.caption("자동차정비기능장 현장 로직 · GitHub/W213 DTC DB · Car Scanner CSV 전처리 · Gemini AI")

    # 1. 차종 및 차량 상태 입력
    with st.container(border=True):
        st.subheader("1. 차종 및 차량 현장 상태")
        vehicle_model = st.selectbox("차종 / 엔진 형식", options=VEHICLE_OPTIONS, index=0)

        c1, c2 = st.columns(2)
        long_term_parked = c1.checkbox("장기 주차 / 방치 이력 (2주 이상)")
        battery_jump_history = c2.checkbox("배터리 방전 / 점프 시동 이력")

        no_start_status = st.radio(
            "시동 및 주행 상태",
            options=NO_START_OPTIONS,
            index=0,
        )

        symptom_notes = st.text_area(
            "추가 현장 증상 메모 (선택)",
            placeholder="예: 아침 냉간 시동 시 2~3초 지연 후 시동, 계기판 엔진체크등 점등, D단 정차 시 간헐적 떨림",
            height=75,
        )

    # 2. 고장코드(DTC) 직접 입력
    with st.container(border=True):
        st.subheader("2. 고장코드(DTC) 입력")
        raw_dtc_input = st.text_input(
            "스캐너 고장코드 (쉼표, 공백, 줄바꿈으로 구분)",
            placeholder="예: P0562, U0100, P052E, P229F",
        )

    # 3. Car Scanner CSV 업로드
    with st.container(border=True):
        st.subheader("3. Car Scanner ELM OBD2 CSV 업로드")
        uploaded_file = st.file_uploader(
            "Car Scanner 로그 CSV 파일 선택 (`,` / `;` 구분자, UTF-8/CP949 자동 감지)",
            type=["csv", "txt"],
        )

        use_sample_csv = False
        if SAMPLE_CSV_PATH.exists():
            use_sample_csv = st.checkbox(
                f"테스트용 W213 샘플 로그(`{SAMPLE_CSV_PATH.name}`) 불러오기",
                value=False,
            )

    csv_result: ProcessedCSVResult | None = None
    raw_csv_bytes: bytes | None = None
    if uploaded_file is not None:
        raw_csv_bytes = uploaded_file.getvalue()
    elif use_sample_csv and SAMPLE_CSV_PATH.exists():
        raw_csv_bytes = SAMPLE_CSV_PATH.read_bytes()

    if raw_csv_bytes is not None:
        try:
            csv_result = process_car_scanner_csv(raw_csv_bytes)
            _render_csv_summary(csv_result)
        except Exception as exc:
            st.error(f"CSV 전처리 오류: {exc}")

    # 직접 입력 DTC + CSV 내 추출 DTC 병합 및 실시간 DB 조회
    manual_codes = parse_dtc_codes(raw_dtc_input)
    csv_codes = csv_result.extracted_dtcs if csv_result else []
    merged_codes = list(dict.fromkeys(manual_codes + csv_codes))
    resolved_dtcs = resolve_dtc_list(merged_codes, db_state)

    if resolved_dtcs:
        with st.container(border=True):
            st.subheader(f"조회된 고장코드 ({len(resolved_dtcs)}건)")
            for item in resolved_dtcs:
                badge = (
                    '<span class="dtc-badge-custom">W213 특화</span>'
                    if item.is_w213_custom
                    else '<span class="dtc-badge-std">OBD-II</span>'
                )
                st.markdown(f"{badge} **{item.code}** — {item.description}", unsafe_allow_html=True)

    # 4. AI 진단 실행
    st.markdown("")
    run_btn = st.button(
        "🔍 자동차정비기능장 AI 정밀 진단 실행",
        type="primary",
        use_container_width=True,
    )

    if run_btn:
        if not resolved_dtcs and csv_result is None and not symptom_notes.strip():
            st.warning("고장코드(DTC)를 입력하거나 Car Scanner CSV 파일(또는 현장 증상)을 제공해 주세요.")
            return

        ctx = DiagnosisContext(
            vehicle_model=vehicle_model,
            long_term_parked=long_term_parked,
            battery_jump_history=battery_jump_history,
            no_start_status=no_start_status,
            symptom_notes=symptom_notes,
            dtc_entries=resolved_dtcs,
            csv_result=csv_result,
        )

        with st.spinner(f"Gemini ({selected_model})가 정비기능장 로직으로 분석 중입니다..."):
            try:
                report_md, usage_info = run_ai_diagnosis(ctx, model_name=selected_model)
                st.session_state["last_report"] = report_md
                st.session_state["last_usage"] = usage_info
            except Exception as exc:
                st.error(f"진단 실행 실패: {exc}")
                return

    if "last_report" in st.session_state:
        st.divider()
        st.subheader("📋 정비기능장 AI 진단 리포트")
        st.markdown(st.session_state["last_report"])

        usage = st.session_state.get("last_usage", {})
        if usage:
            st.caption(
                f"모델: `{usage.get('model')}` | "
                f"입력 토큰: {usage.get('input_tokens', '-')} | "
                f"출력 토큰: {usage.get('output_tokens', '-')}"
            )

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="진단 리포트(.md) 저장",
            data=st.session_state["last_report"].encode("utf-8"),
            file_name=f"w213_diagnosis_{ts}.md",
            mime="text/markdown",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
