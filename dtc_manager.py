"""GitHub DTC 데이터베이스 연동, 로컬 캐시(dtc_cache.json) 및 W213 커스텀 DB 병합 모듈."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

BASE_DIR = Path(__file__).resolve().parent
DTC_CACHE_PATH = BASE_DIR / "dtc_cache.json"
W213_CUSTOM_PATH = BASE_DIR / "w213_dtc_custom.json"
LEGACY_MERGED_PATH = BASE_DIR / "merged_dtc_db.json"

MYTRILE_CSV_URL = (
    "https://raw.githubusercontent.com/mytrile/obd-trouble-codes/master/obd-trouble-codes.csv"
)
TODROBBINS_CSV_URL = (
    "https://raw.githubusercontent.com/todrobbins/dtcdb/master/generic.csv"
)

DTC_PATTERN = re.compile(r"\b([PBCU][0-9A-F]{4})\b", re.IGNORECASE)
STRICT_DTC_PATTERN = re.compile(r"^[PBCU][0-9A-F]{4}$", re.IGNORECASE)


@dataclass
class DTCEntry:
    """단일 고장코드 조회 결과."""

    code: str
    description: str
    is_w213_custom: bool = False
    custom_description: str = ""
    standard_description: str = ""


@dataclass
class DTCDatabaseState:
    """병합된 DTC 데이터베이스 및 로드 상태."""

    entries: dict[str, DTCEntry] = field(default_factory=dict)
    public_count: int = 0
    custom_count: int = 0
    source_status: str = "unknown"
    status_message: str = ""
    updated_at: str = ""
    warnings: list[str] = field(default_factory=list)


def normalize_dtc_code(code: str) -> str:
    """DTC 문자열을 대문자 표준 형식으로 정규화한다."""
    return code.strip().upper()


def is_valid_dtc(code: str) -> bool:
    """표준 OBD-II DTC 형식(P/B/C/U + 4자리 16진수) 여부를 검증한다."""
    return bool(STRICT_DTC_PATTERN.match(normalize_dtc_code(code)))


def parse_dtc_codes(raw_text: str) -> list[str]:
    """자유 입력 문자열에서 중복을 제거한 유효 DTC 코드 목록을 순서대로 추출한다."""
    if not raw_text:
        return []
    seen: set[str] = set()
    codes: list[str] = []
    for match in DTC_PATTERN.finditer(raw_text):
        code = match.group(1).upper()
        if code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


def _parse_csv_dtc_rows(csv_text: str) -> dict[str, str]:
    """mytrile 및 todrobbins 형식의 CSV 텍스트에서 유효 DTC 코드와 설명을 추출한다."""
    parsed: dict[str, str] = {}
    reader = csv.reader(io.StringIO(csv_text))
    for row in reader:
        if len(row) < 2:
            continue
        raw_code = normalize_dtc_code(row[0])
        if not is_valid_dtc(raw_code):
            continue
        desc = " ".join(part.strip() for part in row[1:] if part and part.strip()).strip()
        if not desc:
            continue
        existing = parsed.get(raw_code, "")
        if len(desc) > len(existing):
            parsed[raw_code] = desc
    return parsed


def _fetch_github_dtc_sources(timeout: int = 10) -> tuple[dict[str, str], list[str], list[str]]:
    """GitHub 공개 DTC 저장소 2곳에서 데이터를 내려받아 병합한다."""
    merged_public: dict[str, str] = {}
    succeeded_sources: list[str] = []
    warnings: list[str] = []

    sources = [
        ("mytrile/obd-trouble-codes", MYTRILE_CSV_URL),
        ("todrobbins/dtcdb", TODROBBINS_CSV_URL),
    ]

    for repo_name, url in sources:
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            resp.encoding = resp.encoding or "utf-8"
            repo_codes = _parse_csv_dtc_rows(resp.text)
            if repo_codes:
                succeeded_sources.append(repo_name)
                for code, desc in repo_codes.items():
                    prev = merged_public.get(code, "")
                    if len(desc) > len(prev):
                        merged_public[code] = desc
            else:
                warnings.append(f"{repo_name}: 유효한 DTC 레코드를 찾지 못했습니다.")
        except requests.RequestException as exc:
            warnings.append(f"{repo_name} 다운로드 실패: {exc}")

    return merged_public, succeeded_sources, warnings


def _read_json_file(path: Path) -> Any:
    """UTF-8 JSON 파일을 안전하게 읽는다."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_public_cache(cache_path: Path = DTC_CACHE_PATH) -> tuple[dict[str, str], str]:
    """로컬 dtc_cache.json(또는 레거시 병합 파일)에서 공개 DTC 사전을 읽는다."""
    target = cache_path if cache_path.exists() else None
    if target is None and LEGACY_MERGED_PATH.exists():
        target = LEGACY_MERGED_PATH

    if target is None:
        return {}, ""

    try:
        payload = _read_json_file(target)
    except (OSError, json.JSONDecodeError):
        return {}, ""

    updated_at = ""
    raw_codes: dict[str, Any]
    if isinstance(payload, dict) and isinstance(payload.get("codes"), dict):
        raw_codes = payload["codes"]
        meta = payload.get("metadata")
        if isinstance(meta, dict):
            updated_at = str(meta.get("updated_at", ""))
    elif isinstance(payload, dict):
        raw_codes = payload
    else:
        return {}, ""

    codes: dict[str, str] = {}
    for k, v in raw_codes.items():
        norm_k = normalize_dtc_code(str(k))
        if is_valid_dtc(norm_k) and isinstance(v, str) and v.strip():
            codes[norm_k] = v.strip()
    return codes, updated_at


def _save_public_cache(
    codes: dict[str, str],
    sources: list[str],
    cache_path: Path = DTC_CACHE_PATH,
) -> str:
    """병합된 공개 DTC 사전을 dtc_cache.json에 저장한다."""
    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    sorted_codes = dict(sorted(codes.items()))
    payload = {
        "metadata": {
            "updated_at": updated_at,
            "sources": sources,
            "total_codes": len(sorted_codes),
        },
        "codes": sorted_codes,
    }
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return updated_at


def load_w213_custom_dtc(custom_path: Path = W213_CUSTOM_PATH) -> dict[str, str]:
    """W213 다빈도 고장코드 한국어 커스텀 DB를 로드한다."""
    if not custom_path.exists():
        return {}
    try:
        payload = _read_json_file(custom_path)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}

    custom_codes: dict[str, str] = {}
    for k, v in payload.items():
        norm_k = normalize_dtc_code(str(k))
        if is_valid_dtc(norm_k) and isinstance(v, str) and v.strip():
            custom_codes[norm_k] = v.strip()
    return custom_codes


def load_dtc_database(force_refresh: bool = False) -> DTCDatabaseState:
    """GitHub 공개 DTC DB와 로컬 캐시 및 W213 커스텀 DB를 병합해 반환한다.

    - force_refresh=False이고 유효한 dtc_cache.json이 있으면 즉시 로컬 캐시를 사용합니다.
    - dtc_cache.json이 없거나 force_refresh=True이면 GitHub에서 다운로드 후 캐시를 갱신합니다.
    - 네트워크 오류 시 기존 로컬 캐시 또는 W213 커스텀 DB만으로 안전하게 폴백합니다.
    """
    cached_public, cached_updated_at = _load_public_cache()
    warnings: list[str] = []
    source_status = "cache"
    status_message = ""
    updated_at = cached_updated_at
    public_codes = cached_public

    if force_refresh or not cached_public:
        fetched_codes, succeeded_sources, fetch_warnings = _fetch_github_dtc_sources()
        warnings.extend(fetch_warnings)

        if fetched_codes:
            # 기존 캐시와 병합하여 한쪽 소스 실패 시에도 코드 손실을 방지한다.
            merged = dict(cached_public)
            for code, desc in fetched_codes.items():
                prev = merged.get(code, "")
                if len(desc) > len(prev):
                    merged[code] = desc
            public_codes = merged
            updated_at = _save_public_cache(public_codes, succeeded_sources)
            if len(succeeded_sources) == 2:
                source_status = "synced"
                status_message = f"GitHub 2개 저장소 동기화 완료 ({len(public_codes):,}개 코드)"
            else:
                source_status = "partial"
                status_message = (
                    f"일부 저장소만 동기화됨 ({', '.join(succeeded_sources)} / "
                    f"{len(public_codes):,}개 코드)"
                )
        elif cached_public:
            source_status = "offline_fallback"
            status_message = (
                f"네트워크 오류로 로컬 캐시 사용 중 ({len(cached_public):,}개 코드)"
            )
        else:
            source_status = "custom_only"
            status_message = "오프라인 상태: W213 커스텀 DB만 사용 중"
    else:
        source_status = "cache"
        status_message = f"로컬 캐시 로드 완료 ({len(cached_public):,}개 표준 코드)"

    custom_codes = load_w213_custom_dtc()
    entries: dict[str, DTCEntry] = {}

    for code, std_desc in public_codes.items():
        entries[code] = DTCEntry(
            code=code,
            description=std_desc,
            is_w213_custom=False,
            standard_description=std_desc,
        )

    for code, custom_desc in custom_codes.items():
        std_desc = public_codes.get(code, "")
        combined = (
            f"{custom_desc} [표준 정의: {std_desc}]" if std_desc else custom_desc
        )
        entries[code] = DTCEntry(
            code=code,
            description=combined,
            is_w213_custom=True,
            custom_description=custom_desc,
            standard_description=std_desc,
        )

    return DTCDatabaseState(
        entries=entries,
        public_count=len(public_codes),
        custom_count=len(custom_codes),
        source_status=source_status,
        status_message=status_message,
        updated_at=updated_at,
        warnings=warnings,
    )


def resolve_dtc_list(codes: list[str], db: DTCDatabaseState) -> list[DTCEntry]:
    """입력된 고장코드 목록에 대해 DB 설명을 매칭해 반환한다."""
    resolved: list[DTCEntry] = []
    for raw in codes:
        code = normalize_dtc_code(raw)
        if not is_valid_dtc(code):
            continue
        entry = db.entries.get(code)
        if entry is not None:
            resolved.append(entry)
        else:
            resolved.append(
                DTCEntry(
                    code=code,
                    description="로컬/공개 DB 미등록 제조사 확장 코드 (AI 정비 지식 기반 판별 필요)",
                    is_w213_custom=False,
                )
            )
    return resolved


if __name__ == "__main__":
    state = load_dtc_database(force_refresh=True)
    print(f"[{state.source_status}] {state.status_message}")
    print(f"총 병합 코드: {len(state.entries):,}개 (W213 커스텀: {state.custom_count}개)")
    if state.warnings:
        print("경고:", state.warnings)
