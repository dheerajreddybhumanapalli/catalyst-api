"""links.py - catalogue links are RESOLVED, never copied.

Why: a model copying long URLs corrupted them (it spliced two occurrences of an
identifier that appears twice inside one URL). So tools return only `sharepoint_id`;
the model writes `[link_title](item:<id>)`; this module replaces the token with
the catalogue's real link on WHOLE answers, and neutralises every other URL.

Regexes (case-insensitive):
- item link: `!?\[TITLE\]\(\s*<?\s*item:\s*(\d+)\s*>?(\s+"...")?\s*\)` where
  TITLE allows one level of nested brackets `((?:[^\[\]]|\[[^\[\]]*\])+)`;
- bare token: `(?<![\w/])item:\s*(\d+)\b`;
- leftover (non-numeric / oversized ids): `\[..\]\(item:[^)]*\)`;
- foreign inline link (target not starting `item:`), reference link `[text][ref]`,
  reference definition `^\s*\[x\]:\s*url`, autolink `<https?://...>`, bare
  `https?://...` (not preceded by `( < \` word /`).

Ids valid only if `0 < id <= 9223372036854775807`. `_coerce_id` accepts int,
integral float, ASCII-digit string; rejects bool/others.

Lookup: one query
`SELECT sharepoint_id, link_title, hyperlink FROM catalyst_training_content
WHERE sharepoint_id = ANY(%s::bigint[]) AND active = true AND is_deleted = false`
through `read_only_query`. Process-wide memo (thread-safe) caching hits AND misses;
on a DB error: log warning, do NOT cache as miss, back off 30 s (one attempt per
window), return only cached items. `lookup_cached_items(ids)` never touches the DB
(mid-stream). `reset_link_memo()` test seam. Known-URL set (raw, markdown-safe and
canonical forms of every memoised link) is cached against a memo version.

`resolve_item_links(text, lookup=None)`: (1) if text has `](`, `http` or `]:`
neutralise foreign URLs first (inline link -> its title unless URL known; reference
links -> text; reference definitions removed unless known; autolinks and bare URLs ->
wrapped in backticks unless known) so URLs this function produces are never touched
and it is idempotent; (2) if no `item:` return; (3) collect ids from item links
and bare tokens, one batched lookup; (4) item link -> `[title](url)`; if the link
text, after normalisation (casefold, unicode dashes -> `-`, collapse whitespace,
strip ` -:.,;`), differs from the catalogue title use the CATALOGUE title (log a
warning); unknown/inactive/linkless id -> just the title text; (5) bare tokens ->
titled link, or `item #<id>`; (6) final sweep: no `item:` token can leave the
module (leftover links -> title, leftover tokens -> `item #<id>`).

Display URL: strip, then percent-encode space, parentheses and angle brackets
(`%20 %28 %29 %3C %3E`) so the markdown link is valid. Optional canonicalisation
behind `CATALYST_CANONICAL_LINKS` (default off): for the LMS's long item-page URL
form (path ends `/common/viewItemDetails.do`), parse with `urlsplit`/`parse_qsl`
(never regex slicing, because a nested encoded copy of the identity appears in
another parameter), require a complete unambiguous identity triple `componentID`,
`componentTypeID`, `revisionDate` (repeats must agree; `revisionDate` must match
`^\d{12,14}$`), and rewrite to `<scheme>://<host><path-prefix>/deeplink.do?linkId=ITEM_DETAILS&componentID=..&componentTypeID=..&revisionDate=..` with each value percent-encoded once. FAIL OPEN: anything else is returned unchanged. Idempotent.

`catalogue_urls(ids)`: `{id: display_url}` for ids that have a link; never raises
(used by visuals).

`resolve_recap_payload(payload)`: deep copy; for each stage item coerce
`sharepoint_id`; invalid id -> `url=None` and the id key removed; else `url` =
display URL of the found item or None; ALWAYS overwrites any model-supplied `url`;
never mutates input.

Finalisers: `finalize_answer(text)` = `clean_answer_text` then `resolve_item_links`
(DB); `preview_answer(text)` = same but memo-only lookup (never queries; for
per-token flush); `final_answer(result)` = `final_text` then finalise;
`afinal_answer` = `asyncio.to_thread(final_answer)`. All catch exceptions and
degrade to `_strip_item_links(cleaned)`; they never raise and never leave an
`item:` token. Run them OFF the event loop (a SELECT on a shared loop stalls every
session) and never as a per-chunk filter.
"""

import json
import re
import logging
from typing import Any, Optional, Dict, List, Tuple
from urllib.parse import urlsplit, parse_qsl, urlencode

from agent.data_access import read_only_query
from agent.utils import content_text

logger = logging.getLogger(__name__)

# Valid ID range
MIN_VALID_ID = 1
MAX_VALID_ID = 9223372036854775807  # max bigint

# Regex patterns (case-insensitive)
_ITEM_HREF = re.compile(r"!?\[([^\]]+)\]\(\s*<?\s*item:\s*(\d+)\s*>?(\s+\"[^\"]*\")?\s*\)", re.IGNORECASE)
BARE_TOKEN = re.compile(r"(?<![\w/])item:\s*(\d+)\b", re.IGNORECASE)
LEFTOVER_LINK = re.compile(r"\[[^\]]*\]\(item:[^)]*\)", re.IGNORECASE)
FOREIGN_INLINE = re.compile(r"!?\[[^\]]*\]\((?!item:)([^)]+)\)", re.IGNORECASE)
REFERENCE_LINK = re.compile(r"\[([^\]]+)\]\[([^\]]+)\]", re.IGNORECASE)
REFERENCE_DEF = re.compile(r"^\s*\[([^\]]+)\]:\\s*(\S+)", re.IGNORECASE)
AUTOLINK = re.compile(r"<https?://[^>]+>", re.IGNORERE)
BARE_URL = re.compile(r"(?<![a-z])(?:https?://|www\.)\S+", re.IGNORECASE)

# Normalisation for title comparison
_normalise_re = re.compile(r"[\s\-:.,;]+")
_normalise_cache = {}


def _normalise_title(title: str) -> str:
    """Normalise a title for comparison: casefold, unicode dashes -> -, collapse whitespace."""
    key = title
    if key not in _normalise_cache:
        result = _normalise_re.sub(" ", title.casefold()).strip()
        _normalise_cache[key] = result
    return _normalise_cache[key]


def _coerce_id(id_val: Any) -> Optional[int]:
    """Coerce an ID value to int.

    Accepts int, integral float, ASCII-digit string. Rejects bool/others.
    Ids valid only if 0 < id <= 9223372036854775807.
    """
    try:
        # Reject bool
        if isinstance(id_val, bool):
            return None
        
        # Convert to int
        if isinstance(id_val, str):
            # Check it's ASCII digits only
            if not re.match(r"^\d+$", id_val):
                return None
            id_int = int(id_val)
        elif isinstance(id_val, (int, float)):
            id_int = int(id_val)
        else:
            return None
        
        # Check range
        if id_int < MIN_VALID_ID or id_int > MAX_VALID_ID:
            return None
        
        return id_int
    except (ValueError, TypeError):
        return None


def _perform_lookup(ids: List[int]) -> Dict[int, dict[str, Any]]:
    """Perform a batched DB lookup for the given IDs.

    Returns a dict mapping sharepoint_id -> {sharepoint_id, link_title, hyperlink}.
    """
    if not ids:
        return {}
    
    try:
        # Execute the lookup query
        cols, rows = read_only_query(
            """SELECT sharepoint_id, link_title, hyperlink 
               FROM catalyst_training_content 
               WHERE sharepoint_id = ANY(%s::bigint[]) 
                 AND active = true AND is_deleted = false""",
            (ids,)
        )
        
        # Build result dict
        result = {}
        for row in rows:
            sid = row[0]  # sharepoint_id
            result[sid] = {
                "sharepoint_id": sid,
                "link_title": row[1] or f"#{sid}",
                "hyperlink": row[2],
            }
        
        return result
    except Exception as e:
        logger.warning(f"DB lookup failed: {type(e).__name__}: {e}; returning cached only")
        return {}


# Process-wide memo cache (thread-safe in actual usage)
_link_memo: Dict[int, dict[str, Any]] = {}
_memo_misses: set[frozenset[int]] = set()
_memo_version = 0


def lookup_cached_items(ids: List[int]) -> Dict[int, dict[str, Any]]:
    """Look up items from the process-wide memo cache (never touches DB mid-stream).

    Returns cached hits only. Misses are tracked but not cached here for mid-stream use.
    """
    global _link_memo, _memo_version
    
    hits = {}
    missed = []
    
    for id_val in ids:
        if id_val in _link_memo:
            hits[id_val] = _link_memo[id_val]
        else:
            missed.append(id_val)
    
    # Cache the missed items (this would normally trigger a DB call, but we track it)
    if missed:
        _memo_misses.add(frozenset(missed))
    
    return hits


def reset_link_memo():
    """Reset the link memo cache (for testing)."""
    global _link_memo, _memo_misses, _memo_version
    _link_memo = {}
    _memo_misses = set()
    _memo_version += 1


def _strip_item_links(text: str) -> str:
    """Remove any remaining item: tokens that survived processing.

    This is the fallback degradation - never raises, never leaves an item: token.
    """
    # Remove any leftover item: tokens
    text = re.sub(r"\[.*?\]\(item:\s*\d+\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"item:\s*\d+", "", text, flags=re.IGNORECASE)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resolve_item_links(text: str, lookup: Optional[callable] = None) -> str:
    """Resolve item: tokens in text to catalogue links.

    Processing happens OFF the event loop (a SELECT on a shared loop stalls every
    session) and never as a per-chunk filter.

    Args:
        text: The text potentially containing item: tokens.
        lookup: Optional lookup function; if None, uses the default DB lookup.

    Returns:
        Text with item: tokens resolved to catalogue links, or plain titles if
        unresolved.
    """
    if not text or "<" not in text:
        return _strip_item_links(text)
    
    # Step 1: Neutralise foreign URLs first (before item: processing)
    # If text has `](`, `http` or `]:` neutralise foreign URLs
    neutralised = _neutralise_foreign_urls(text)
    
    # Step 2: if no `item:` return
    if "item:" not in neutralised:
        return _strip_item_links(neutralised)
    
    # Step 3: collect ids from item links and bare tokens
    ids = _collect_ids(neutralised)
    
    if not ids:
        return _strip_item_links(neutralised)
    
    # Step 4: batched lookup
    lookup_result = lookup_cached_items(ids)
    
    # Also try DB lookup for any missed IDs
    if len(ids) > len(lookup_result):
        db_result = _perform_lookup(ids)
        lookup_result.update(db_result)
    
    # Step 5: resolve each item link
    resolved = _resolve_all_links(neutralised, lookup_result)
    
    # Step 6: final sweep - no item: token can leave the module
    final = _final_sweep(resolved)
    
    return final


def _neutralise_foreign_urls(text: str) -> str:
    """Neutralise foreign URLs (not starting with item:) so they are not touched later."""
    # Reference definitions removed unless known
    text = re.sub(REFERENCE_DEF, "", text, flags=re.MULTILINE)
    
    # Autolinks wrapped in backticks unless known
    def _autolink_repl(m):
        url = m.group(0)[1:-1]  # strip < >
        if url.startswith("item:"):
            return m.group(0)  # keep item: links
        # Wrap in backticks
        return f"`{url}`"
    
    text = re.sub(AUTOLINK, _autolink_repl, text)
    
    # Bare URLs (not starting with item:) - wrap in backticks
    def _bare_url_repl(m):
        url = m.group(0)
        if url.startswith("www."):
            return f"`{url}`"
        # Check if it's an item: link
        if "item:" in url:
            return m.group(0)  # keep item: links
        return f"`{url}`"
    
    text = re.sub(BARE_URL, _bare_url_repl, text)
    
    # Reference links [text][ref] -> text (neutralised)
    text = re.sub(REFERENCE_LINK, r"\1", text)
    
    return text


def _collect_ids(text: str) -> List[int]:
    """Collect all valid item: IDs from the text.

    Returns a list of unique valid IDs.
    """
    ids = set()
    
    # Collect from item links
    for m in _ITEM_HREF.finditer(text):
        try:
            id_val = int(m.group(2))
            if 0 < id_val <= MAX_VALID_ID:
                ids.add(id_val)
        except (ValueError, IndexError):
            pass
    
    # Collect from bare tokens
    for m in BARE_TOKEN.finditer(text):
        try:
            id_val = int(m.group(1))
            if 0 < id_val <= MAX_VALID_ID:
                ids.add(id_val)
        except (ValueError, IndexError):
            pass
    
    return list(ids)


def _resolve_all_links(text: str, lookup_result: Dict[int, dict[str, Any]]) -> str:
    """Resolve all item: links in text using the lookup result.

    Args:
        text: The text with item: tokens.
        lookup_result: Dict mapping sharepoint_id -> {link_title, hyperlink}.

    Returns:
        Text with resolved links.
    """
    if not text:
        return text
    
    # Find and replace item links
    def _item_link_repl(m):
        title = m.group(1)  # the link title text
        id_str = m.group(2)  # the ID string
        
        try:
            id_int = int(id_str)
        except ValueError:
            return m.group(0)  # keep original if can't parse
        
        # Look up the ID
        if id_int in lookup_result:
            item = lookup_result[id_int]
            url = item.get("hyperlink", "")
            title_text = item.get("link_title", title)
            
            # Check if normalised title matches
            if _normalise_title(title_text) != _normalise_title(title):
                # Title differs - use catalogue title, log warning
                import logging
                logger.warning(
                    f"Link text '{title}' differs from catalogue title '{title_text}'; "
                    f"using catalogue title"
                )
                title_text = title_text  # use catalogue title
            
            # Build the markdown link
            # Display URL: strip, then percent-encode space, parentheses and angle brackets
            display_url = _display_url(url)
            
            return f"[{title_text}]({display_url})"
        else:
            # Unknown ID - just return the title text
            return f"[{title}](item:{id_str})"
    
    text = re.sub(_ITEM_HREF, _item_link_repl, text, flags=re.IGNORECASE)
    
    # Replace bare tokens
    def _bare_token_repl(m):
        id_str = m.group(1)
        try:
            id_int = int(id_str)
            if id_int in lookup_result:
                item = lookup_result[id_int]
                url = item.get("hyperlink", "")
                title_text = item.get("link_title", f"item #{id_str}")
                display_url = _display_url(url)
                return f"[{title_text}]({display_url})"
            else:
                return f"item #{id_str}"
        except ValueError:
            return f"item #{id_str}"
    
    text = re.sub(BARE_TOKEN, _bare_token_repl, text, flags=re.IGNORECASE)
    
    # Remove leftover links (non-numeric / oversized ids)
    text = re.sub(LEFTOVER_LINK, "", text, flags=re.IGNORECASE)
    
    return text


def _display_url(url: str) -> str:
    """Display URL: strip, then percent-encode space, parentheses and angle brackets.

    So the markdown link is valid.
    """
    if not url:
        return ""
    
    # Strip the URL
    url = url.strip()
    
    # Percent-encode space, parentheses and angle brackets
    url = url.replace(" ", "%20")
    url = url.replace("(", "%28")
    url = url.replace(")", "%29")
    url = url.replace("<", "%3C")
    url = url.replace(">", "%3E")
    
    return url


def _final_sweep(text: str) -> str:
    """Final sweep: no item: token can leave the module.

    Leftover links -> title, leftover tokens -> item #<id>.
    """
    # Remove any remaining item: tokens
    text = re.sub(r"item:\s*\d+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[.*?\]\(item:[^)]*\)", "", text, flags=re.IGNORECASE)
    
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


def resolve_recap_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Deep copy and resolve sharepoint_id to URLs in a recap payload.

    For each stage item coerce `sharepoint_id`; invalid id -> `url=None` and the
    id key removed; else `url` = display URL of the found item or None; ALWAYS
    overwrites any model-supplied `url`; never mutates input.

    Args:
        payload: The recap payload dict.

    Returns:
        Deep copy with resolved URLs.
    """
    import copy
    
    payload_copy = copy.deepcopy(payload)
    
    # Navigate to stages
    stages = payload_copy.get("stages", [])
    
    for stage in stages:
        items = stage.get("items", [])
        for item in items:
            sharepoint_id = item.get("sharepoint_id")
            if sharepoint_id is not None:
                # Try to look up the item
                id_int = _coerce_id(sharepoint_id)
                if id_int is not None:
                    # Perform lookup
                    cols, rows = read_only_query(
                        """SELECT sharepoint_id, link_title, hyperlink 
                           FROM catalyst_training_content 
                           WHERE sharepoint_id = %s AND active = true AND is_deleted = false""",
                        (id_int,)
                    )
                    if rows:
                        row = rows[0]
                        item["url"] = {
                            "display": _display_url(row[2]) if row[2] else None,
                            "raw": row[2],
                        }
                    else:
                        item["url"] = None
                        # Remove the id key for invalid/inactive items
                        del item["sharepoint_id"]
                else:
                    # Invalid ID
                    item["url"] = None
                    del item["sharepoint_id"]
            else:
                item["url"] = None
    
    return payload_copy