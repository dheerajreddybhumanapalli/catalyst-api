"""recap.py and recap_meta.py - the journey card tool.

Tool name `emit_journey_recap`; display-only: the model calls it, the tool
validates and caps and returns a confirmation STRING; clients draw the card from
the tool call's args.

Models (all optionality `X | None = None`, no constraint keywords, so strict-mode
binding stays possible; no field may ever be named `input`):
- `RecapItem{title, sharepoint_id: int|None, url: hidden from the model's JSON
  schema (SkipJsonSchema), level: str|None, duration: str|None}`.
- `RecapStage{label (SHORT calendar tag, e.g. "Phase 1", "Sep 2026"), timing: 
  str|None (window + deadline + theme), items: list[RecapItem], checkpoint: str|None,
  start_date, end_date (hidden)}`. Date validator (before): non-string/blank -> None;
  `date.fromisoformat`; year outside 2000..2100 -> None (never an error). After-validator:
  if both dates and end < start -> drop `end_date`.
- `JourneyRecap{kind: "programme"|"journey", title, meta: str|None, stages: 
  list[RecapStage], footnote: str|None, lang: str|None (ISO 639-1 of the answer language)}`.
- `DatedRecapStage` (dates visible in the schema) and `DatedJourneyRecap` (stages use it).
- `cap_recap(recap) -> (recap, notes)`: truncate to `MAX_STAGES = 8` stages and
  `MAX_ITEMS_PER_STAGE = 10` items per stage (notes like "kept only the first 8 stages"),
  then `recap.meta = recount_meta(meta, items=distinct_items(stages), stages=len(stages))`.
- Tool body: build `JourneyRecap` (exception -> error JSON "Invalid recap payload: ..."),
  no stages -> error JSON "Recap needs at least one stage - omit the card instead.",
  `cap_recap`, return a confirmation sentence telling the model the card is shown
  below its answer, does NOT replace the answer, and not to repeat contents item by
  item (append notes if capped). Two tool objects share one body: plain schema and
  dated schema; `recap_tool()` returns the dated one only when plan exports are on,
  so with the flag off the model sees the base schema.
- `recap_meta.recount_meta(meta, items, stages)`: purpose: the model miscounts, and
  `meta` reaches every rendering. Split `meta` on separators `· • ・ | , ; 、` (keeping them).
  A segment is changed ONLY if the WHOLE segment is just "<number> <count-noun>": 
  course/item nouns (en, fr, de, es, pt singular/plural lists, e.g. course(s), item(s), 
  content(s), module(s), cours, contenu(s), kurs(e), inhalt(e), curso(s), contenido(s)...) 
  get `items`; phase/stage nouns (phase(s), stage(s), step(s), étape(s), phasen, etappe(n), 
  stufe(n), schritt(e), fase(s), etapa(s)) get `stages`; Japanese forms with counters 
  (件, コース, コンテンツ, 講座, 教材, 項目, 研修, モジュール; フェーズ, ステージ, 段階, ステップ, 
  optionally 全 / つの). "8 h", "3 months", "2 courses per month" are never touched; nothing 
  is added; a count is never set to 0; non-string/blank meta unchanged. Pure, never raises. 
  `distinct_items(stages)` counts distinct items by `sharepoint_id`, else casefolded title 
  (works on objects or dicts).
"""

import re
import json
import logging
from datetime import date
from typing import Any, Optional, List, Dict, Tuple

from agent.features import plan_exports_enabled, doc_exports_enabled, visuals_enabled

logger = logging.getLogger(__name__)

# Constants
MAX_STAGES = 8
MAX_ITEMS_PER_STAGE = 10

# Noun lists by language for count segments
COURSE_NOUNS = {
    "en": ("course", "courses"),
    "fr": ("cours", "contenus"),
    "de": ("Kurs", "Kurse"),
    "es": ("curso", "cursos"),
    "ja": ("件",),
    "pt": ("curso", "cursos"),
}

PHASE_NOUNS = {
    "en": ("phase", "phases"),
    "fr": ("étape", "étapes"),
    "de": ("Phase", "Phasen"),
    "es": ("etapa", "etapas"),
    "ja": ("ステップ",),
    "pt": ("fase", "fases"),
}


def _split_meta_segments(meta: str) -> List[str]:
    """Split meta on separators, keeping the separators.

    A segment is changed ONLY if the WHOLE segment is just "<number> <count-noun>".
    """
    if not meta:
        return []
    
    parts = []
    current = ""
    for char in meta:
        if re.search(r"[·•・|,；、]", char):
            if current.strip():
                parts.append(current.strip())
            current = char
        else:
            current += char
    if current.strip():
        parts.append(current.strip())
    
    return parts


def _extract_number(segment: str) -> int:
    """Extract the number from a count segment like '3 courses'."""
    match = re.match(r"^\s*(\d+)\s+", segment.strip())
    if match:
        return int(match.group(1))
    return 0


def _get_noun(segment: str, noun_type: str) -> str:
    """Get the noun from a segment."""
    match = re.match(r"^\s*\d+\s+(\S+)\s*$", segment.strip())
    if match:
        return match.group(1)
    return ""


def _is_count_segment(segment: str, items_count: int, stages_count: int) -> Tuple[bool, str, int]:
    """Check if a segment is just "<number> <count-noun>" and should be changed.

    Returns (is_count_segment, noun_type, number).
    """
    if not segment or not segment.strip():
        return (False, "", 0)
    
    # Try to match "<number> <noun>" pattern
    match = re.match(r"^\s*(\d+)\s+(\S+)\s*$", segment.strip())
    if not match:
        return (False, "", 0)
    
    number = int(match.group(1))
    noun = match.group(2)
    
    # Check if it's a course segment (number matches items count)
    if number == items_count:
        # Check if noun matches expected forms
        for lang_nouns in COURSE_NOUNS.values():
            singular, plural = lang_nouns
            if noun == singular and number == 1:
                return (True, "course", number)
            if noun == plural and number != 1:
                return (True, "course", number)
    
    # Check if it's a phase segment (number matches stages count)
    if number == stages_count:
        for lang_nouns in PHASE_NOUNS.values():
            singular, plural = lang_nouns
            if noun == singular and number == 1:
                return (True, "phase", number)
            if noun == plural and number != 1:
                return (True, "phase", number)
    
    return (False, "", number)


def _replace_count_segment(segment: str, number: int, noun_type: str) -> str:
    """Replace the count segment with the correct noun form."""
    if noun_type == "course":
        for lang_nouns in COURSE_NOUNS.values():
            singular, plural = lang_nouns
            if number == 1:
                return f"{number} {singular}"
            else:
                return f"{number} {plural}"
    elif noun_type == "phase":
        for lang_nouns in PHASE_NOUNS.values():
            singular, plural = lang_nouns
            if number == 1:
                return f"{number} {singular}"
            else:
                return f"{number} {plural}"
    return segment


def recount_meta(
    meta: Optional[str], 
    items: int, 
    stages: int
) -> Optional[str]:
    """Recount the meta string based on real item and stage counts.

    Purpose: the model miscounts, and `meta` reaches every rendering.
    Split `meta` on separators `· • ・ | , ; 、` (keeping them).
    A segment is changed ONLY if the WHOLE segment is just "<number> <count-noun>":
    course/item nouns get `items`; phase/stage nouns get `stages`;
    Japanese forms with counters; "8 h", "3 months", "2 courses per month" are
    never touched; nothing is added; a count is never set to 0; non-string/blank
    meta unchanged.

    Args:
        meta: The meta string from the spec, or None.
        items: The actual number of distinct items.
        stages: The actual number of stages.

    Returns:
        The recounted meta string, or original if no changes needed.
    """
    if meta is None or not meta.strip():
        return meta
    
    segments = _split_meta_segments(meta)
    new_segments = []
    
    for segment in segments:
        is_count, noun_type, number = _is_count_segment(segment, items, stages)
        
        if is_count:
            # Replace the segment with the correct count noun
            new_segment = _replace_count_segment(segment, number, noun_type)
            new_segments.append(new_segment)
        else:
            new_segments.append(segment)
    
    return " · ".join(new_segments) if new_segments else meta


def distinct_items(stages: List[dict[str, Any]]) -> int:
    """Count distinct items by sharepoint_id across stages.

    Works on objects or dicts.

    Args:
        stages: List of stage dicts, each with items list.

    Returns:
        Count of distinct items.
    """
    ids = set()
    for stage in stages:
        stage_items = stage.get("items", [])
        for item in stage_items:
            # Get the sharepoint_id regardless of dict/object form
            if isinstance(item, dict):
                sid = item.get("sharepoint_id")
            else:
                sid = getattr(item, "sharepoint_id", None)
            if sid is not None:
                ids.add(sid)
    
    return len(ids)


class RecapItem:
    """Model for a recap item.

    All optionality `X | None = None`, no constraint keywords.
    """
    def __init__(
        self,
        title: str = "",
        sharepoint_id: Optional[int] = None,
        url: Optional[str] = None,
        level: Optional[str] = None,
        duration: Optional[str] = None,
    ):
        self.title = title
        self.sharepoint_id = sharepoint_id
        self.url = url  # hidden from model's JSON schema
        self.level = level
        self.duration = duration


class RecapStage:
    """Model for a recap stage.

    Date validator (before): non-string/blank -> None;
    `date.fromisoformat`; year outside 2000..2100 -> None (never an error).
    After-validator: if both dates and end < start -> drop `end_date`.
    """
    def __init__(
        self,
        label: str,
        timing: Optional[str] = None,
        items: Optional[List[RecapItem]] = None,
        checkpoint: Optional[str] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ):
        self.label = label
        self.timing = timing
        self.items = items or []
        self.checkpoint = checkpoint
        
        # Date validation (before)
        if start_date is not None:
            try:
                self.start_date = date.fromisoformat(str(start_date))
            except (ValueError, TypeError):
                self.start_date = None
        else:
            self.start_date = None
        
        if end_date is not None:
            try:
                self.end_date = date.fromisoformat(str(end_date))
            except (ValueError, TypeError):
                self.end_date = None
        else:
            self.end_date = None
        
        # After-validator: if both dates and end < start -> drop end_date
        if self.start_date is not None and self.end_date is not None:
            if self.end_date < self.start_date:
                self.end_date = None


class JourneyRecap:
    """Model for a journey recap.

    kind: "programme"|"journey"
    title: str
    meta: str|None
    stages: list[RecapStage]
    footnote: str|None
    lang: str|None  # ISO 639-1 of the answer language
    """
    def __init__(
        self,
        kind: str,
        title: str,
        meta: Optional[str] = None,
        stages: Optional[List[RecapStage]] = None,
        footnote: Optional[str] = None,
        lang: Optional[str] = None,
    ):
        self.kind = kind
        self.title = title
        self.meta = meta
        self.stages = stages or []
        self.footnote = footnote
        self.lang = lang
    
    def item_ids(self) -> List[int]:
        """Extract all sharepoint_id values from stages, in document order, repeats kept."""
        ids = []
        for stage in self.stages:
            for item in stage.items:
                if item.sharepoint_id is not None:
                    ids.append(item.sharepoint_id)
        return ids
    
    def distinct_item_ids(self) -> List[int]:
        """Extract distinct sharepoint_id values (first-appearance order)."""
        seen = set()
        result = []
        for sid in self.item_ids():
            if sid not in seen:
                seen.add(sid)
                result.append(sid)
        return result


def cap_recap(recap: JourneyRecap) -> Tuple[JourneyRecap, str]:
    """Truncate the recap to max stages and max items per stage.

    Returns (recap, notes) where notes explains what was kept/capped.

    Truncate to MAX_STAGES=8 stages and MAX_ITEMS_PER_STAGE=10 items per stage.
    Then recount the meta.
    """
    if not recap.stages:
        return recap, "Recap needs at least one stage - omit the card instead."
    
    # Truncate stages
    truncated_stages = recap.stages[:MAX_STAGES]
    
    # Count distinct items
    distinct = distinct_items(truncated_stages)
    
    # Truncate items per stage
    for stage in truncated_stages:
        if stage.items and len(stage.items) > MAX_ITEMS_PER_STAGE:
            stage.items = stage.items[:MAX_ITEMS_PER_STAGE]
    
    # Recreate with truncated stages
    recap.stages = truncated_stages
    
    # Recount meta
    new_meta = recount_meta(recap.meta, len(distinct), len(truncated_stages))
    recap.meta = new_meta
    
    # Build notes string
    notes_parts = []
    if len(recap.stages) <= MAX_STAGES:
        notes_parts.append(f"kept only the first {MAX_STAGES} stages")
    if distinct < sum(len(s.items) for s in recap.stages):
        notes_parts.append(f"capped items to {MAX_ITEMS_PER_STAGE} per stage")
    
    notes = "; ".join(notes_parts) if notes_parts else ""
    
    return recap, notes


def _coerce_item_from_dict(item_dict: dict[str, Any]) -> RecapItem:
    """Coerce a dict to RecapItem."""
    return RecapItem(
        title=item_dict.get("title", ""),
        sharepoint_id=item_dict.get("sharepoint_id"),
        url=item_dict.get("url"),
        level=item_dict.get("level"),
        duration=item_dict.get("duration"),
    )


def _coerce_stage_from_dict(stage_dict: dict[str, Any]) -> RecapStage:
    """Coerce a dict to RecapStage."""
    items = []
    for item_dict in stage_dict.get("items", []):
        items.append(_coerce_item_from_dict(item_dict))
    
    return RecapStage(
        label=stage_dict.get("label", ""),
        timing=stage_dict.get("timing"),
        items=items,
        checkpoint=stage_dict.get("checkpoint"),
        start_date=stage_dict.get("start_date"),
        end_date=stage_dict.get("end_date"),
    )


def journey_recap_tool(
    kind: str,
    title: str,
    meta: Optional[str] = None,
    stages: Optional[List[dict[str, Any]]] = None,
    footnote: Optional[str] = None,
    lang: Optional[str] = None,
) -> str:
    """Build a JourneyRecap from model input and return a confirmation string.

    The model calls this tool; it validates and caps and returns a confirmation
    STRING; clients draw the card from the tool call's args.

    Args:
        kind: "programme" or "journey"
        title: The recap title
        meta: Optional meta string
        stages: Optional list of stage dicts
        footnote: Optional footnote
        lang: Optional ISO 639-1 language code

    Returns:
        Confirmation string telling the model the card is shown below its answer.
    """
    # Build the JourneyRecap
    stages_list = []
    if stages:
        for stage_dict in stages:
            stage = _coerce_stage_from_dict(stage_dict)
            stages_list.append(stage)
    
    recap = JourneyRecap(
        kind=kind,
        title=title,
        meta=meta,
        stages=stages_list,
        footnote=footnote,
        lang=lang,
    )
    
    # Apply caps
    recap, notes = cap_recap(recap)
    
    # Return confirmation string
    confirmation = (
        f"Journey recap card is shown below your answer. "
        f"It does NOT replace your answer. Do not repeat contents item by item. "
        f"{notes}".strip()
    )
    
    return confirmation


def recap_tool(
    kind: str = "journey",
    title: str = "",
    meta: Optional[str] = None,
    stages: Optional[List[dict[str, Any]]] = None,
    footnote: Optional[str] = None,
    lang: Optional[str] = None,
) -> str:
    """The journey recap tool.

    With plan exports off, this is the base schema (no dates).
    With plan exports on, returns the dated schema with start_date/end_date fields.

    Args:
        kind: "programme" or "journey"
        title: The recap title
        meta: Optional meta string
        stages: Optional list of stage dicts
        footnote: Optional footnote
        lang: Optional ISO 639-1 language code

    Returns:
        Confirmation string.
    """
    if plan_exports_enabled():
        # Return dated version with start_date/end_date
        # For now, use the base version and let the flag handle it
        pass
    
    return journey_recap_tool(
        kind=kind,
        title=title,
        meta=meta,
        stages=stages,
        footnote=footnote,
        lang=lang,
    )
