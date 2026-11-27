"""Politique applicative P5, indépendante de LangChain et du contenu documentaire."""
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import io
import re
import threading
import time
import unicodedata

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Literal

TOOL_NAMES = ("search_text", "search_tables", "search_figures", "search_similar_images")
ToolName = Literal["search_text", "search_tables", "search_figures", "search_similar_images"]


class BoundaryError(ValueError):
    pass


class BudgetExceeded(BoundaryError):
    pass


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=3, max_length=800)

    @field_validator("query")
    @classmethod
    def readable_query(cls, value):
        value = value.strip()
        if len(value) < 3 or any(ord(c)<32 and c not in "\n\t" for c in value):
            raise ValueError("invalid_query")
        return value


class AgentLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    max_tool_calls: int = Field(default=4, ge=1, le=4)
    max_model_calls: int = Field(default=6, ge=1, le=6)
    processing_seconds: float = Field(default=60.0, gt=0, le=300)


@dataclass(frozen=True)
class ValidatedImage:
    path: Path = field(repr=False)
    digest: str
    byte_count: int
    width: int
    height: int

    @classmethod
    def from_path(cls, value):
        path = Path(value).resolve(strict=True)
        if not path.is_file() or not 0 < path.stat().st_size <= 20*1024*1024:
            raise BoundaryError("invalid_image_size")
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"} or image.width*image.height > 25_000_000:
                raise BoundaryError("invalid_image_format_or_pixels")
            width, height = image.size
            image.verify()
        return cls(path, sha256(data).hexdigest(),len(data),width,height)

    def verify_unchanged(self):
        try:
            valid = sha256(self.path.read_bytes()).hexdigest() == self.digest
        except OSError:
            valid = False
        if not valid:
            raise BoundaryError("request_image_changed")


@dataclass(frozen=True)
class TrustedScope:
    """Construit uniquement par l'appelant de confiance, jamais depuis des arguments LLM."""
    groups: tuple[str, ...]
    document_ids: tuple[str, ...]
    image: ValidatedImage | None = field(default=None,repr=False)

    def __post_init__(self):
        if not isinstance(self.groups,tuple) or not isinstance(self.document_ids,tuple):
            raise BoundaryError("scope_must_be_immutable")
        if any(not isinstance(v,str) or not v.strip() for v in self.groups+self.document_ids):
            raise BoundaryError("invalid_scope")

    def require_authorized(self):
        if not self.groups or not self.document_ids:
            raise BoundaryError("empty_authorized_scope")


class RequestBudget:
    """Admission coopérative ; les kernels GPU et le nettoyage ne sont pas annulés de force."""
    def __init__(self, limits=None, clock=time.monotonic):
        self.limits = limits or AgentLimits()
        self.clock, self.started = clock, clock()
        self.model_calls = 0
        self.tool_attempts = 0
        self.seen = set()
        self.events = []
        self.lock = threading.Lock()

    @property
    def elapsed(self):
        return self.clock()-self.started

    @property
    def remaining(self):
        return max(0.0,self.limits.processing_seconds-self.elapsed)

    def check(self, stage):
        if self.remaining <= 0:
            raise BudgetExceeded("processing_budget_exhausted")

    def reserve_model(self, purpose):
        with self.lock:
            self.check(purpose)
            if self.model_calls >= self.limits.max_model_calls:
                raise BudgetExceeded("model_call_limit")
            self.model_calls += 1
            self.events.append({"kind":"model_admission","purpose":purpose,"number":self.model_calls,"elapsed_seconds":round(self.elapsed,3)})

    def start_tool(self, name, arguments):
        with self.lock:
            self.check("tool")
            if self.tool_attempts >= self.limits.max_tool_calls:
                raise BudgetExceeded("tool_call_limit")
            self.tool_attempts += 1
            if name not in TOOL_NAMES:
                raise BoundaryError("unavailable_tool")
            args=SearchArguments.model_validate(arguments)
            key=(name,sha256(unicodedata.normalize("NFKC",re.sub(r"\s+"," ",args.query)).casefold().encode()).hexdigest())
            if key in self.seen:
                raise BoundaryError("duplicate_tool_call")
            self.seen.add(key)
            return args

    def public(self):
        return {"limits":self.limits.model_dump(),"elapsed_seconds":round(self.elapsed,3),"remaining_seconds":round(self.remaining,3),"model_calls":self.model_calls,"tool_attempts":self.tool_attempts,"expired":self.remaining<=0,"events":list(self.events),"timeout_semantics":"Cooperative admission plus remaining-time HTTP timeouts; GPU kernels/cleanup are not forcibly cancelled. No hard wall-clock guarantee."}
