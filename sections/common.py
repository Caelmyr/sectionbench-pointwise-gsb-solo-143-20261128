from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any
import hashlib
import json
import re
import secrets
import unicodedata


class Problem(Exception):
    def __init__(self, message: str, status: int = 422, code: str = "invalid"):
        super().__init__(message)
        self.status = status
        self.code = code


def need(condition: Any, message: str, *, status: int = 422, code: str = "invalid"):
    if not condition:
        raise Problem(message, status, code)


def object_of(value: Any, label: str = "参数") -> Mapping:
    need(isinstance(value, Mapping), f"{label}需为对象")
    return value


def list_of(value: Any, label: str, low: int = 0, high: int = 500) -> Sequence:
    need(isinstance(value, (list, tuple)), f"{label}需为列表")
    need(low <= len(value) <= high, f"{label}个数应在 {low} 至 {high} 之间")
    return value


def number(value: Any, label: str, low: float | None = None, high: float | None = None) -> float:
    need(value is not None and not isinstance(value, bool), f"{label}需为数字")
    try:
        shown = float(value)
    except (ValueError, TypeError, OverflowError):
        raise Problem(f"{label}需为数字") from None
    need(isfinite(shown), f"{label}不是有限值")
    if low is not None:
        need(shown >= low, f"{label}不能小于 {low}")
    if high is not None:
        need(shown <= high, f"{label}不能大于 {high}")
    return shown


def whole(value: Any, label: str, low: int, high: int) -> int:
    shown = number(value, label, low, high)
    need(shown.is_integer(), f"{label}需为整数")
    return int(shown)


def string(value: Any, label: str, size: int = 120, required: bool = False) -> str:
    need(value is None or isinstance(value, str), f"{label}需为文本")
    clean = unicodedata.normalize("NFC", (value or "").strip())
    need(len(clean) <= size, f"{label}最多 {size} 个字符")
    need(not required or bool(clean), f"请填写{label}")
    need(all(ord(c) >= 32 or c in "\r\n\t" for c in clean), f"{label}含控制字符")
    return clean


def option(value: Any, label: str, allowed: tuple) -> Any:
    need(value in allowed, f"{label}需选 {'、'.join(map(str,allowed))} 中一项")
    return value


def flag(value: Any, label: str) -> bool:
    need(isinstance(value, bool), f"{label}需为真假选项")
    return value


def nonempty_distinct(items: Sequence, label: str):
    need(bool(items) and len(set(items)) == len(items), f"{label}必填且不能重复")
    return items


def token(prefix: str) -> str:
    return prefix + "-" + secrets.token_hex(9)


def key(value: Any, label: str = "编号") -> str:
    need(isinstance(value, str) and re.fullmatch(r"[a-z]{1,12}-[a-f0-9]{18}", value), f"{label}无效")
    return value


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def valid_digest(value: Any) -> str:
    need(isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value)), "无效摘要")
    return value


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def json_bytes(value: Any) -> bytes:
    return canonical(value).encode("utf-8")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(value: str, fallback: str = "attachment") -> str:
    stem = Path(value.replace("\\", "/")).name
    clean = re.sub(r"[^0-9A-Za-z_.-]+", "-", stem).strip(".-")
    return clean[:100] or fallback


@dataclass(frozen=True)
class Revision:
    number: int

    @classmethod
    def expected(cls, value: Any) -> Revision:
        return cls(whole(value, "版本", 1, 99999999))

    def check(self, current: int):
        need(current == self.number, "所用记录刚被更新，重新打开再保存", status=409, code="stale_revision")


@dataclass(frozen=True)
class Asset:
    digest: str
    mime: str
    name: str
    purpose: str

    def serial(self) -> dict:
        return {"digest":self.digest, "mime":self.mime, "name":self.name, "purpose":self.purpose}

    @classmethod
    def load(cls, raw: dict) -> Asset:
        return cls(valid_digest(raw["digest"]), str(raw["mime"]), str(raw["name"]), str(raw["purpose"]))


@dataclass(frozen=True)
class Page:
    offset: int
    limit: int

    @classmethod
    def read(cls, args: Mapping, maximum: int = 160) -> Page:
        return cls(whole(args.get("offset", 0), "起始位", 0, 1000000),
                   whole(args.get("limit", 60), "每页", 1, maximum))

    def result(self, items: list, total: int) -> dict:
        next_item = self.offset + len(items)
        return {"rows":items, "offset":self.offset, "limit":self.limit,
                "total":total, "next":next_item if next_item < total else None}
