"""Google GenAI(google-genai) 기반 메르세데스-벤츠 W213 자동차정비기능장 진단 엔진."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

from csv_processor import ProcessedCSVResult
from dtc_manager import DTCEntry

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "gemini-4-hydrogen"
SUPPORTED_MODELS = (
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-argon",
)

SYSTEM_INSTRUCTION = """당신은 메르세데스-벤츠(Mercedes-Benz) 전담 경력 20년 이상의 대한민국 자동차정비기능장(Master Technician)이자 OBD-II 데이터 정밀 진단 전문가입니다.
특히 벤츠 E클래스 W213 플랫폼(M274/M264 2.0 가솔린 GDI & 48V EQ Boost, M276 V6 바이터보 GDI, OM654 2.0 디젤 CRDi)의 현장 고장 사례, 배선/전원 계통, CAN 네트워크 및 라이브 데이터 판독에 정통합니다.

[반드시 준수해야 할 정비공학 진단 원칙]
1. **저전압 및 ECU 리셋 판별 원칙**:
   - 크랭킹 전압(또는 초기 제어모듈 전압)이 **9.5V 미만**으로 떨어지거나 장기 주차/방전/점프 시동 이력이 있는 경우, ECU(ECM/TCM/ESP/SAM) 저전압 리셋에 의한 **허위(Phantom) 센서 오류 및 다발성 CAN 통신 코드(U0100~U04xx, P0562 등)**를 최우선으로 분리 판정하라.
   - 저전압 이력이 있는 상태에서 뜬 U코드는 즉시 모듈 고장으로 단정 짓지 말고, 배터리 부하/충전 테스트 및 코드 소거 후 재출현 여부 확인을 권고하라.

2. **CRDi(디젤) / GDI(가솔린 직분사) 시동 불가 판별 원칙**:
   - 시동 불가(크랭킹은 되나 시동 안 걸림 등) 상황에서는 인젝터나 캠/크랭크 센서(CMP/CKP)를 섣불리 의심하기 전에 **연료 레일 압력(FRP, Fuel Rail Pressure)**이 크랭킹 중 정상적으로 상승하는지(예: OM654 CRDi 약 200~350 bar / 20,000~35,000 kPa 이상, GDI 고압/저압 형성 여부)를 최우선으로 확인하라.
   - FRP 상승이 미흡하면 저압 연료펌프(LPFP), 고압 연료펌프(HPFP), 레일 압력 조절밸브(PCV/VCV) 및 연료 라인 에어 유입/누유 점검 순서를 제시하라.

3. **연료보정(Fuel Trim) ±10% 초과 판별 원칙**:
   - **단기 연료보정(STFT) + 장기 연료보정(LTFT) 합산값이 ±10%를 초과**하면(예: +10% 초과 희박 또는 -10% 미만 농후),
     반드시 **흡기/진공 누설(W213 M274/M264 PCV 밸브·호스, 차지파이프·인터쿨러 호스), MAF/MAP 센서 오염, 연료 압력 이상, 산소센서(O2/Lambda) 노후화** 점검을 구체적으로 제시하라.

4. **온도 센서 극단값 고정(단선/단락) 판별 원칙**:
   - 냉각수 온도(ECT) 또는 흡기 온도(IAT)가 **-40°C 부근에 고정**되어 있으면 **단선(Open Circuit / 커넥터 탈거·배선 끊어짐)**으로 판정하라.
   - 냉각수 온도(ECT) 또는 흡기 온도(IAT)가 **140°C 이상에 고정**되어 있으면 **접지 단락(Short Circuit / 센서 내부 쇼트·배선 피복 손상)**으로 판정하라.

5. **W213 엔진별 현장 노하우 반영**:
   - M274/M264: P052E(크랭크케이스 환기밸브/PCV), P0128/P0597(전자식 서모스탯), P0016/P0017/P0011(캠 어저스터/타이밍 체인 및 캠 마그넷 오일 유입), M264 실화(P0300~P0304 헤드 밸브 이슈), M264 48V 배터리 잠금(P0A7F).
   - M276 V6: Bank 1/2 분리 점검, 타이밍 체인 텐셔너/캠 마그넷 누유, 고압 펌프.
   - OM654 디젤: P229F/P2201(전·후단 NOx 센서), P20EE/P207F(SCR 요소수 효율/인젝터 결정화), P2463/P2453(DPF 차압센서 및 포집량), CRDi 레일 압력.

[출력 형식 — 모바일 가독성 필수 준수]
반드시 아래 4개의 마크다운 섹션 제목을 그대로 포함해 한국어로 작성하고, 핵심 용어는 영문 약어를 병기(예: `연료 레일 압력(FRP)`, `냉각수 온도 센서(ECT)`)하세요. 각 섹션은 스마트폰 화면에서 한눈에 읽히도록 불릿 포인트와 굵은 강조를 간결하게 사용하세요.

### 1) [핵심 진단 요약]
- 한 줄 결론 및 현재 시동·주행 가능 여부(즉시 견인 권장 / 제한적 이동 가능 / 점검 후 주행 가능 등)

### 2) [고장코드별 원인 판별]
- 실제 물리적/기계적 고장 후보 vs 저전압·CAN 통신 파생 허위(Phantom) 코드 명확히 분류

### 3) [센서 데이터 이상 징후]
- 업로드된 CSV 수치(전압, FRP, ECT/IAT, STFT+LTFT, MAF/MAP, O2 등) 기반 정상/이상 판정 (CSV 미첨부 시 확인 필요한 핵심 PID 수치 안내)

### 4) [현장 점검 우선순위]
- 반드시 **① 전원·퓨즈·접지 → ② 커넥터·배선 → ③ 단품·기계 계통 점검** 순서로 단계별 체크리스트 제시
"""


@dataclass
class DiagnosisContext:
    """진단 요청에 필요한 차량·증상·DTC·CSV 입력 컨텍스트."""

    vehicle_model: str
    long_term_parked: bool
    battery_jump_history: bool
    no_start_status: str
    symptom_notes: str
    dtc_entries: list[DTCEntry]
    csv_result: ProcessedCSVResult | None = None


def get_config_value(key: str, default: str = "") -> str:
    """로컬 `.env` 또는 환경 변수에서 읽고, 없으면 `st.secrets`에서 조회한다."""
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)

    value = os.getenv(key, "").strip()
    if value:
        return value

    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass

    return default


def get_gemini_api_key() -> str:
    """`.env`, 환경 변수, 또는 `st.secrets['GEMINI_API_KEY']`에서 API 키를 읽어 검증한다."""
    api_key = get_config_value("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY가 설정되지 않았습니다. 로컬 `.env` 또는 Streamlit Secrets에 유효한 API 키를 입력해 주세요."
        )
    return api_key


def build_diagnosis_prompt(ctx: DiagnosisContext) -> str:
    """차량 상태, DTC 매칭 목록, 전처리된 CSV 데이터를 결합해 AI 입력 프롬프트를 생성한다."""
    dtc_lines = []
    if ctx.dtc_entries:
        for item in ctx.dtc_entries:
            tag = "[W213 커스텀DB]" if item.is_w213_custom else "[표준 OBD-II DB]"
            dtc_lines.append(f"- **{item.code}** {tag}: {item.description}")
    else:
        dtc_lines.append("- 직접 입력되거나 CSV에서 추출된 고장코드(DTC) 없음")

    csv_section = "업로드된 Car Scanner CSV 로그 없음 (입력된 차량 상태와 DTC 기준으로 분석)"
    if ctx.csv_result is not None:
        r = ctx.csv_result
        flags_text = (
            "\n".join(f"- {flag}" for flag in r.anomaly_flags)
            if r.anomaly_flags
            else "- 사전 규칙 기반 자동 감지된 극단적 이상 플래그 없음 (세부 수치 직접 확인 필요)"
        )
        summary_json = json.dumps(r.diagnostics_summary, ensure_ascii=False, indent=2)
        csv_section = (
            f"- 파일 정보: 인코딩 `{r.encoding}`, 구분자 `'{r.delimiter}'`, "
            f"원본 {r.original_rows}행 → 전처리 후 {r.output_rows}행 "
            f"(초반 {r.preserved_head_rows}행 Key-On/크랭킹 구간 원본 보존)\n"
            f"- 유지된 진단 열({len(r.kept_columns)}개): {', '.join(r.kept_columns)}\n"
            f"- 제거된 비진단 열({len(r.dropped_columns)}개): "
            f"{', '.join(r.dropped_columns) if r.dropped_columns else '없음'}\n\n"
            f"#### [사전 계산된 핵심 센서 통계]\n```json\n{summary_json}\n```\n\n"
            f"#### [정비 규칙 기반 자동 감지 징후]\n{flags_text}\n\n"
            f"#### [전처리·다운샘플링된 Car Scanner 시계열 로그 (CSV)]\n"
            f"```csv\n{r.compact_csv_text.strip()}\n```"
        )

    notes_text = ctx.symptom_notes.strip() if ctx.symptom_notes.strip() else "특이사항 메모 없음"

    return f"""아래 벤츠 차량의 현장 진단 데이터를 분석하여 4개 섹션 양식에 맞춰 정밀 고장진단 리포트를 작성하세요.

## 1. 차량 및 엔진 정보
- 선택 차종/엔진: {ctx.vehicle_model}
- 장기 주차/방치 이력: {"예 (장기 주차 이력 있음)" if ctx.long_term_parked else "아니오"}
- 배터리 방전 / 점프 시동 이력: {"예 (방전 또는 점프 시동 이력 있음)" if ctx.battery_jump_history else "아니오"}
- 시동 상태: {ctx.no_start_status}
- 추가 현장 증상 메모: {notes_text}

## 2. 고장코드(DTC) 및 DB 조회 결과
{chr(10).join(dtc_lines)}

## 3. Car Scanner ELM OBD2 로그 분석 데이터
{csv_section}
"""


def run_ai_diagnosis(
    ctx: DiagnosisContext,
    model_name: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """최신 공식 `google-genai` SDK(`interactions.create`)로 AI 고장진단을 수행한다."""
    api_key = get_gemini_api_key()
    selected_model = (
        model_name
        or get_config_value("GEMINI_MODEL")
        or DEFAULT_MODEL
    )

    prompt = build_diagnosis_prompt(ctx)
    client = genai.Client(api_key=api_key)

    interaction = client.interactions.create(
        model=selected_model,
        system_instruction=SYSTEM_INSTRUCTION,
        input=prompt,
        generation_config={"max_output_tokens": 4096},
    )

    output_text = (interaction.output_text or "").strip()
    if not output_text and getattr(interaction, "steps", None):
        collected: list[str] = []
        for step in interaction.steps:
            if getattr(step, "type", "") == "model_output":
                for part in getattr(step, "content", []) or []:
                    text = getattr(part, "text", None)
                    if text:
                        collected.append(text)
        output_text = "\n".join(collected).strip()

    if not output_text:
        err = getattr(interaction, "error", None)
        raise RuntimeError(
            f"Gemini API로부터 진단 결과를 받지 못했습니다. (status={interaction.status}, error={err})"
        )

    usage_info: dict[str, Any] = {
        "model": selected_model,
        "interaction_id": getattr(interaction, "id", ""),
        "status": getattr(interaction, "status", ""),
    }
    usage = getattr(interaction, "usage", None)
    if usage is not None:
        usage_info["input_tokens"] = getattr(usage, "total_input_tokens", None) or getattr(
            usage, "input_tokens", None
        )
        usage_info["output_tokens"] = getattr(usage, "total_output_tokens", None) or getattr(
            usage, "output_tokens", None
        )
        usage_info["total_tokens"] = getattr(usage, "total_tokens", None)

    return output_text, usage_info
