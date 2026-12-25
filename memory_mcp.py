"""Standalone MCP server wrapping a SQLite hybrid-search memory store.

Usage:
    python memory_mcp.py [--db PATH]

The server communicates over stdio using the MCP JSON-RPC protocol.
Default database path: ./memory.db
"""

from __future__ import annotations

import contextvars
import hmac
import ipaddress
import json
import math
import os
import queue
import random
import re
import sqlite3
import string
import struct
import sys
import threading
import time as _time_mod
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np  # vectorised cosine — see requirements.txt

# Reuse multi-format parsing/iteration from batch_import.py.
# We only borrow pure-data helpers; LLM/embedding calls stay on this module's
# functions so they share the same Ollama config.
from batch_import import (
    GEMINI_DEFAULT_MODEL as _BI_GEMINI_DEFAULT_MODEL,
    _call_gemini as _bi_call_gemini,
    _conv_to_text as _bi_conv_to_text,
    _quick_count as _bi_quick_count,
    _raw_items as _bi_raw_items,
    detect_format as _bi_detect_format,
)


def _load_dotenv(root: Path) -> None:
    """Minimal .env loader shared with maintenance scripts. Populates os.environ
    with KEY=VALUE pairs from <root>/.env if present. Existing env vars win."""
    env_path = root / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# Load the script-side .env *before* any module-level os.environ read below, so
# tunables (BREATH_*, DECAY_*, EVENT_*, …) can live in .env. setdefault keeps
# process env vars winning. main() still loads the db-side .env afterwards
# (for keys read lazily at call time, e.g. OPENROUTER_API_KEY).
try:
    _load_dotenv(Path(__file__).resolve().parent)
except Exception as _dotenv_exc:  # never let a bad .env stop the import
    sys.stderr.write(f"[memory-mcp] .env early load skipped: {_dotenv_exc}\n")


# ---------------------------------------------------------------------------
# Ollama configuration (overridable via CLI args / env vars in main())
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")
OLLAMA_TIMEOUT: float = float(os.environ.get("OLLAMA_TIMEOUT", "180"))
OLLAMA_EMBED_MODEL: str = os.environ.get("OLLAMA_EMBED_MODEL", "qwen3-embedding:4b")
# Context window requested for /api/embed. Without it Ollama loads the embed
# model at its global default (32k on this box -> 7.25 GB resident); the input
# is clipped to 2000 chars (~1.4k tokens measured on CJK-heavy text), so 4096
# is plenty and loads at ~3.2 GB. Vectors are identical for inputs that fit.
OLLAMA_EMBED_NUM_CTX: int = int(os.environ.get("OLLAMA_EMBED_NUM_CTX", "4096"))


def _keep_alive_value(raw: str):
    """Parse an Ollama keep_alive knob from the environment.

    Ollama accepts a duration string ("30s", "2h"), a number of seconds, 0 to
    unload right after the call, or a negative number to keep the model loaded
    indefinitely. Numeric strings become ints; "" disables sending the field.
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw[-1:] in ("s", "m", "h"):  # Go durations: 30s, 5m, 2h, 500ms
        return raw
    sys.stderr.write(f"[memory-mcp] keep_alive {raw!r} not understood; not sending it\n")
    return None


# keep_alive for the chat model (emotion pass on every save, summaries, scent).
# Default 0: Ollama unloads it right after each call so the chat model (about
# 6.5 GB of host commit while loaded at Ollama's 32k default) does not stay
# resident; each call then pays a reload (a few seconds, these callers run in
# the background). The embed model defaults to -1 (no idle timeout); note that
# on this box loading the chat model evicts it anyway, so it is reloaded (~2 s)
# on the next embed rather than being truly resident.
OLLAMA_CHAT_KEEP_ALIVE = _keep_alive_value(os.environ.get("OLLAMA_CHAT_KEEP_ALIVE", "0"))
OLLAMA_EMBED_KEEP_ALIVE = _keep_alive_value(os.environ.get("OLLAMA_EMBED_KEEP_ALIVE", "-1"))

# Context window requested for the emotion pass. Its prompt is the first 500
# chars of the memory plus a short instruction (140-470 tokens measured), yet
# without this Ollama loads the chat model at its global default (32k on this
# box -> 12.2 GiB predicted for gemma4:e4b; 2048 -> 9.2 GiB). Sent through the
# native /api/chat endpoint, because /v1/chat/completions has no num_ctx field.
# 0 = don't send (old behaviour: OpenAI-compatible endpoint, global default).
OLLAMA_EMOTION_NUM_CTX: int = int(os.environ.get("OLLAMA_EMOTION_NUM_CTX", "2048"))

# keep_alive for the emotion pass only. Saves tend to come in bursts; with the
# chat default (0) every save in a burst pays a full reload (~9 s, and the
# embed model is evicted and reloaded each time). Letting the model linger a
# few seconds turns a burst into one load: measured 9.0 s cold, 0.4 s for the
# next calls, unloaded by itself ~20 s after the last one. While loaded at
# num_ctx 2048 it holds about 6 GB of host commit. "0" restores unload-at-once;
# "" follows OLLAMA_CHAT_KEEP_ALIVE.
_emotion_keep_raw = os.environ.get("OLLAMA_EMOTION_KEEP_ALIVE", "20s")
OLLAMA_EMOTION_KEEP_ALIVE = (
    _keep_alive_value(_emotion_keep_raw) if _emotion_keep_raw.strip() else OLLAMA_CHAT_KEEP_ALIVE
)

# ---- Import-extraction provider (.env driven; refreshed in main() after _load_dotenv) ----
# Which LLM the /import extraction path talks to. "ollama" (default) keeps the
# historical local-only behaviour; "openrouter"/"gemini" send chunks to the cloud
# and fall back to ollama once per chunk if the cloud call blows up.
IMPORT_PROVIDER: str = os.environ.get("IMPORT_PROVIDER", "ollama")
IMPORT_MODEL: str = os.environ.get("IMPORT_MODEL", "")
_IMPORT_PROVIDERS = ("ollama", "openrouter", "gemini")
OPENROUTER_BASE_URL_DEFAULT = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL_DEFAULT = "google/gemini-3.5-flash-lite"
# Cloud extraction budget — same order of magnitude as batch_import.GEMINI_TIMEOUT.
IMPORT_CLOUD_TIMEOUT: float = float(os.environ.get("IMPORT_CLOUD_TIMEOUT", "180"))

DECAY_LAMBDA: float = float(os.environ.get("DECAY_LAMBDA", "0.05"))
DECAY_THRESHOLD: float = float(os.environ.get("DECAY_THRESHOLD", "0.3"))

# ---- Event down-weighting (consumed by _calc_decay_score in Task B) ----
# category='event' & tier='' rows: full weight for EVENT_FRESH_DAYS after
# created_at, then exp(-(age-fresh)/EVENT_HALF_DAYS), floored at EVENT_FLOOR.
EVENT_FRESH_DAYS: float = float(os.environ.get("EVENT_FRESH_DAYS", "7"))
EVENT_HALF_DAYS: float = float(os.environ.get("EVENT_HALF_DAYS", "10"))
EVENT_FLOOR: float = float(os.environ.get("EVENT_FLOOR", "0.2"))

# ---- next_due overdue grace (WORKING ordering / breath markers) ----
# A WORKING row overdue by MORE than this many days (Toronto dates) loses its
# next_due-first slot and falls back to plain updated_at order; its marker
# flags it as probably done-but-not-closed.
NEXT_DUE_OVERDUE_GRACE_DAYS: float = float(
    os.environ.get("NEXT_DUE_OVERDUE_GRACE_DAYS", "7")
)

# ---- Retrieval quality tuning (env-overridable) ----
SEARCH_ALPHA: float = float(os.environ.get("SEARCH_ALPHA", "0.4"))          # relative threshold: keep rel >= top * α
SEARCH_ABS_FLOOR: float = float(os.environ.get("SEARCH_ABS_FLOOR", "0.15")) # absolute floor applied alongside α
MMR_LAMBDA: float = float(os.environ.get("MMR_LAMBDA", "0.7"))              # MMR weight on relevance vs diversity
MMR_POOL_MULT: int = int(os.environ.get("MMR_POOL_MULT", "4"))              # pool = max(limit * MMR_POOL_MULT, 20)
MMR_MIN_CANDIDATES: int = int(os.environ.get("MMR_MIN_CANDIDATES", "5"))    # below this MMR is skipped
SEARCH_LIVE_BONUS: float = float(os.environ.get("SEARCH_LIVE_BONUS", "0.02"))  # extmcp_search_memory: added to rows in tier working/watch/core

# ---- Keyword matching ----
# FTS5's unicode61 tokenizer makes one token out of an unbroken CJK run, so MATCH
# finds a word only where it stands alone; and its bm25, divided by the best hit,
# gave an English row the full keyword bonus for sharing "what" or "night" with
# an English query. Every query with a usable word is therefore scored by
# MemoryStore._keyword_scan (plain text scan + BM25); FTS is left for the rest.
KW_KEY_BOOST: int = int(os.environ.get("KW_KEY_BOOST", "2"))     # a hit in the key counts this many times
KW_COMMON_SHARE: float = float(os.environ.get("KW_COMMON_SHARE", "0.1"))  # a word in more rows than this (and in over 500) adds nothing next to a rarer one
KW_MAX_TERMS: int = int(os.environ.get("KW_MAX_TERMS", "32"))    # bounds the scan time of very long queries
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
_CJK_RE = re.compile(f"[{_CJK}]")
_KW_RUN_RE = re.compile(f"[{_CJK}]+|[^\\s{_CJK}]+")
_KW_SPLIT_RE = re.compile(r"[\s,，、。；：？！「」『』（）《》【】]+")
# English function words. The store is mostly Chinese, so to BM25 these look rare
# and meaningful. Used only for queries without CJK, and not when typed in
# capitals ("AS", "US", "IT" stay words).
_KW_STOPWORDS = frozenset(
    "a an the and or but nor so if then than that this these those there here "
    "is am are was were be been being do does did done have has had having "
    "i me my we us our you your he him his she her it its they them their "
    "what when where which who whom whose why how "
    "of in on at to for from by with about into onto over under up down out off "
    "as not no can could will would should might must "
    "any some all each every just also very too again ever still yet".split()
)
# Contractions whose part before the apostrophe is not itself in the list.
_KW_NT_FORMS = frozenset(
    "don't doesn't didn't can't couldn't won't wouldn't shouldn't mustn't "
    "isn't aren't wasn't weren't hasn't haven't hadn't ain't".split()
)
_KW_PUNCT = string.punctuation + "\u3000「」『』《》〈〉【】〔〕（）、。，；：？！…—·～“”‘’"

# ---- Public (tunnel) access ----
# The server has no login. Requests that arrive through a Cloudflare tunnel are
# public, so only these networks may use them, and only for the MCP endpoints.
# Default: the addresses Anthropic publishes for claude.ai connectors
# (platform.claude.com/docs/en/api/ip-addresses). "*" turns the check off.
TUNNEL_ALLOW: str = os.environ.get("MEMORY_TUNNEL_ALLOW", "160.79.104.0/21,153.61.216.0/21")
TUNNEL_PATHS = frozenset({"/", "/mcp"})
# With a secret set, the tunnel serves only /mcp/<secret>. Everybody's claude.ai
# shares the addresses above, so this is what tells our connector from a stranger's.
TUNNEL_SECRET: str = os.environ.get("MEMORY_TUNNEL_SECRET", "").strip()


def _via_tunnel(headers: Any) -> bool:
    return any(headers.get(h) for h in ("Cf-Connecting-Ip", "Cf-Connecting-Ipv6", "Cf-Ray", "Cf-Visitor"))


def _tunnel_verdict(headers: Any, path: str, allow: str, secret: str = "") -> str:
    """"" when the request may pass, else a short reason for refusing it.

    Cloudflare sets these headers itself and overwrites any a client sends;
    local and private-network callers never carry them."""
    if not _via_tunnel(headers):
        return ""
    if allow.strip() != "*":
        raw = (headers.get("Cf-Connecting-Ip") or "").strip()
        try:
            ip = ipaddress.ip_address(raw)
            nets = [ipaddress.ip_network(n.strip()) for n in allow.split(",") if n.strip()]
        except ValueError:
            return "unreadable address"
        if not any(ip.version == n.version and ip in n for n in nets):
            return f"address {ip} not allowed"
    path = path.split("?")[0]
    if secret:
        if not hmac.compare_digest(path.encode(), f"/mcp/{secret}".encode()):
            return "path not served through the tunnel"
    elif allow.strip() != "*" and path not in TUNNEL_PATHS:
        return "path not served through the tunnel"
    return ""


# Extra host names this server may be called by, comma-separated. IP addresses,
# names without a dot (localhost, the PC's name), *.ts.net and *.local always work.
LOCAL_HOSTS: str = os.environ.get("MEMORY_LOCAL_HOSTS", "")


def _browser_verdict(headers: Any, extra_hosts: str) -> str:
    """"" when the request may pass, else a short reason for refusing it.

    Keeps web pages open in a browser on this PC or network away from the port.
    Browsers put Origin on every cross-site read and every POST; scripts, hooks
    and phone shortcuts send none. The host check stops DNS rebinding, where a
    page's own domain is pointed at 127.0.0.1 and no longer counts as cross-site."""
    if _via_tunnel(headers):
        return ""   # _tunnel_verdict decides those
    host = (headers.get("Host") or "").strip().lower()
    origin = (headers.get("Origin") or "").strip().lower()
    if origin and origin not in (f"http://{host}", f"https://{host}"):
        return "request from another web page"
    if not host:
        return ""
    try:
        name = (urllib.parse.urlsplit("//" + host).hostname or "").rstrip(".")
    except ValueError:
        return "unreadable host name"
    if "." not in name and ":" not in name:
        return ""
    if name.endswith((".ts.net", ".local")) or name in [h.strip().lower() for h in extra_hosts.split(",")]:
        return ""
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return f"unknown host name {name!r} (MEMORY_LOCAL_HOSTS adds one)"
    return ""


# ---- Digested-row retention ----
DIGESTED_PRUNE_DAYS: int = int(os.environ.get("DIGESTED_PRUNE_DAYS", "0"))                   # hard-delete digested rows older than this; 0 = never
DIGESTED_PRUNE_INTERVAL_HOURS: float = float(os.environ.get("DIGESTED_PRUNE_INTERVAL_HOURS", "24"))  # daemon sweep interval

# ---- Backup & WAL maintenance ----
BACKUP_KEEP: int = int(os.environ.get("BACKUP_KEEP", "7"))                                    # rolling daily backups to retain
BACKUP_KEEP_MONTHS: int = int(os.environ.get("BACKUP_KEEP_MONTHS", "6"))                      # plus the first daily copy of each of the newest N months

# ---- Old versions of replaced text (memory_history) ----
HISTORY_KEEP: int = int(os.environ.get("HISTORY_KEEP", "20"))                 # versions kept per memory; 0 = keep none, store nothing
HISTORY_MAX_CHARS: int = int(os.environ.get("HISTORY_MAX_CHARS", "20000000"))  # cap for all versions together, oldest dropped first
WAL_CHECKPOINT_INTERVAL_HOURS: float = float(os.environ.get("WAL_CHECKPOINT_INTERVAL_HOURS", "1"))  # explicit checkpoint cadence

SUMMARIZE_DRY_RUN: bool = False

# ---- Scent easter egg (嗅觉彩蛋, Sol-designed ambient feature) ----
# On extmcp_random_memories we occasionally let the local gemma "smell" the
# sampled memories into a tiny scent phrase. Scents accumulate in scent_log,
# distil into summaries every 7, and sometimes drift into breath. The failure
# mode is deliberately soft — "smelled nothing today": silent, no retry chains.
SCENT_ENABLED: bool = os.environ.get("SCENT_ENABLED", "1") != "0"
SCENT_PROBABILITY: float = float(os.environ.get("SCENT_PROBABILITY", "0.35"))
SCENT_BREATH_PROBABILITY: float = float(os.environ.get("SCENT_BREATH_PROBABILITY", "0.25"))
SCENT_OLLAMA_TIMEOUT: float = float(os.environ.get("SCENT_OLLAMA_TIMEOUT", "10"))


# ---------------------------------------------------------------------------
# Claude.ai conversation preview (frontstage-facing session list)
# ---------------------------------------------------------------------------

_CLAUDE_API = "https://claude.ai/api"
_CLAUDE_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _get_claude_session_key() -> Optional[str]:
    """Find CLAUDE_SESSION_KEY in env, or walk up the tree for a .env that has it."""
    val = os.environ.get("CLAUDE_SESSION_KEY")
    if val:
        return val.strip()
    here = Path(__file__).resolve().parent
    for root in [here, *here.parents]:
        env_path = root / ".env"
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.startswith("CLAUDE_SESSION_KEY") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _claude_api_get(path: str, session_key: str):
    req = urllib.request.Request(
        f"{_CLAUDE_API}{path}", method="GET",
        headers={
            "Cookie": f"sessionKey={session_key}",
            "User-Agent": _CLAUDE_UA,
            "Accept": "application/json",
            "Referer": "https://claude.ai/",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, str(e)


def fetch_session_preview(limit: int = 10) -> Dict[str, Any]:
    """Fetch a preview of recent Claude.ai conversations (titles + times).

    Frontstage-facing: claude.ai has built-in conversation search but no
    cross-conversation list view, so this gives it the recent-activity overview.
    """
    key = _get_claude_session_key()
    if not key:
        return {"ok": False, "error": "no CLAUDE_SESSION_KEY found"}
    status, orgs = _claude_api_get("/organizations", key)
    if status != 200 or not isinstance(orgs, list):
        return {"ok": False, "error": f"organizations HTTP {status}"}
    chat_orgs = [o for o in orgs if "chat" in (o.get("capabilities") or [])]
    org = chat_orgs[0] if chat_orgs else (orgs[0] if orgs else None)
    if not org:
        return {"ok": False, "error": "no chat-capable organization"}
    status, convs = _claude_api_get(
        f"/organizations/{org['uuid']}/chat_conversations", key)
    if status != 200 or not isinstance(convs, list):
        return {"ok": False, "error": f"conversations HTTP {status}"}
    convs.sort(key=lambda c: c.get("updated_at") or c.get("created_at") or "",
               reverse=True)
    items = []
    for c in convs[:limit]:
        items.append({
            "uuid": c.get("uuid"),
            "title": (c.get("name") or "").strip() or "(untitled)",
            "updated_at": c.get("updated_at") or "",
        })
    return {"ok": True, "total": len(convs), "conversations": items}


def _start_prune_daemon(store: "MemoryStore") -> None:
    """Background sweeper that hard-deletes digested rows past their retention
    window. Sweeps every DIGESTED_PRUNE_INTERVAL_HOURS hours.
    """
    def _loop() -> None:
        while True:
            _time_mod.sleep(DIGESTED_PRUNE_INTERVAL_HOURS * 3600)
            try:
                store.prune_stale_digested(DIGESTED_PRUNE_DAYS)
            except Exception as exc:
                sys.stderr.write(f"[prune-daemon] error: {exc}\n")
                sys.stderr.flush()

    threading.Thread(target=_loop, daemon=True, name="prune-daemon").start()


def _start_maintenance_daemon(store: "MemoryStore", db_path: Path) -> None:
    """WAL checkpointing + rolling daily backups (2026-07-02 audit items).

    Checkpoint: every process keeps one long-lived connection, so SQLite's
    passive autocheckpoint routinely fails to advance and the WAL grows
    without bound (observed: 442MB WAL against a 432MB main db). An explicit
    TRUNCATE checkpoint from the writer connection reclaims whatever other
    processes' snapshots allow; run hourly it keeps the WAL bounded.

    Backup: sqlite3's online backup API is safe against a live database.
    One dated file per day under backups/, keeping the newest BACKUP_KEEP.
    """
    backups_dir = db_path.parent / "backups"

    def _checkpoint() -> None:
        with store._lock:
            row = store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if row and row[0]:
            # busy=1 → another connection's snapshot blocked full truncation
            sys.stderr.write(
                f"[maint] wal_checkpoint incomplete (busy): "
                f"wal_pages={row[1]} checkpointed={row[2]}\n"
            )

    def _backup() -> None:
        backups_dir.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        target = backups_dir / f"memory-{stamp}.db"
        if target.exists():
            return  # today's already done
        part = target.with_suffix(".partial")
        part.unlink(missing_ok=True)
        dst = sqlite3.connect(str(part))
        try:
            with store._lock:
                store.conn.backup(dst)
        finally:
            dst.close()
        os.replace(part, target)   # only a finished copy gets the dated name
        old_files = sorted(backups_dir.glob("memory-????-??-??.db"))
        keep = set(old_files[-BACKUP_KEEP:])
        # Monthly anchors: the earliest dated copy of each of the newest
        # BACKUP_KEEP_MONTHS months stays too, so a migration no longer needs a
        # hand-made "pre-xxx" copy (19 of those had piled up to 7 GB by 2026-11).
        first_of_month = {}
        for f in old_files:
            first_of_month.setdefault(f.name[7:14], f)   # "memory-YYYY-MM-DD.db" → "YYYY-MM"
        for month in sorted(first_of_month)[-BACKUP_KEEP_MONTHS:]:
            keep.add(first_of_month[month])
        for old in old_files:
            if old not in keep:
                old.unlink(missing_ok=True)
        sys.stderr.write(
            f"[maint] daily backup written: {target.name} "
            f"({target.stat().st_size // 1048576}MB, keeping {BACKUP_KEEP} daily "
            f"+ first-of-month for {BACKUP_KEEP_MONTHS} months)\n"
        )

    def _watch_expiry() -> None:
        """Auto-cool expired watch-tier memories down to archive. Runs on the
        (hourly) maintenance tick; idempotent, cheap, indexed by idx_memories_tier."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with store._lock:
            cur = store.conn.execute(
                "UPDATE memories SET tier='archive', tier_until='' "
                "WHERE tier='watch' AND tier_until != '' AND tier_until < ? "
                "AND NOT (resolved=0 AND COALESCE(next_due,'') >= ?)",
                (now_iso, _toronto_today().isoformat()),
            )
            store.conn.commit()
            n = cur.rowcount
        if n > 0:
            sys.stderr.write(f"[maint] watch expiry: {n} memories cooled watch→archive\n")
            sys.stderr.flush()

    def _loop() -> None:
        # Eager pass shortly after startup (inside the thread so a ~400MB
        # backup copy never blocks server startup), then hourly.
        while True:
            try:
                _checkpoint()
            except Exception as exc:
                sys.stderr.write(f"[maint-daemon] checkpoint error: {exc}\n")
            try:
                _backup()  # no-op if today's file exists
            except Exception as exc:
                sys.stderr.write(f"[maint-daemon] backup error: {exc}\n")
            try:
                _watch_expiry()
            except Exception as exc:
                sys.stderr.write(f"[maint-daemon] watch-expiry error: {exc}\n")
            _time_mod.sleep(WAL_CHECKPOINT_INTERVAL_HOURS * 3600)

    threading.Thread(target=_loop, daemon=True, name="maint-daemon").start()


def _call_ollama(prompt: str, *, timeout: Optional[float] = None,
                 model: Optional[str] = None) -> str:
    """Call the local Ollama OpenAI-compatible chat completion endpoint.

    `timeout` overrides the global OLLAMA_TIMEOUT for callers that want a short
    leash (e.g. the scent easter egg wants ~10s, not the 180s summariser budget).
    `model` overrides OLLAMA_MODEL for callers with their own model knob (the
    import path honours IMPORT_MODEL the same way batch_import's CLI does).
    """
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model or OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.3,
    }
    if OLLAMA_CHAT_KEEP_ALIVE is not None:
        # Honoured by Ollama's OpenAI-compatible endpoint (verified 0.40.8).
        payload["keep_alive"] = OLLAMA_CHAT_KEEP_ALIVE
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(
        req, timeout=OLLAMA_TIMEOUT if timeout is None else timeout
    ) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(body)
    return parsed["choices"][0]["message"]["content"]


def _call_ollama_native(prompt: str, *, num_ctx: int,
                        timeout: Optional[float] = None,
                        model: Optional[str] = None,
                        keep_alive: Any = OLLAMA_CHAT_KEEP_ALIVE) -> str:
    """Call Ollama's native /api/chat with an explicit context window.

    Same contract as _call_ollama (one user message in, the reply text out),
    for short prompts that should not load the chat model at the server-wide
    default context. Thinking is switched off so the reply is the answer only.
    """
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model or OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.3, "num_ctx": int(num_ctx)},
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(
        req, timeout=OLLAMA_TIMEOUT if timeout is None else timeout
    ) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(body)
    return parsed["message"]["content"]


def _embed_text(key: str, content: str) -> str:
    """Text a memory row's vector is made from: the key on the first line, then
    the content. Callers search by what the key says (a title such as
    "[todo] return library books"), and a content that never repeats it used to
    leave the row unfindable by the vector half of search. A content that
    already starts with its key is embedded as it is. Rows embedded before this
    change keep their content-only vector until their text is next saved."""
    key = (key or "").strip()
    if not key or content.startswith(key):
        return content
    return f"{key}\n{content}"


def _call_ollama_embedding(text: str, *, timeout: Optional[float] = None) -> list:
    """Embed `text` with the local Ollama embedding model; [] on any failure.

    `timeout` overrides the global OLLAMA_TIMEOUT for callers on a short leash
    (same pattern as _call_ollama above — /associate answers a hook that gives
    up after 5s, so it must not pin a worker thread for the 180s budget).
    Failures stay silent either way: a timeout is just another empty embedding,
    and callers degrade to keyword-only search.
    """
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/embed"
    payload = {"model": OLLAMA_EMBED_MODEL, "input": text[:2000]}
    if OLLAMA_EMBED_NUM_CTX > 0:
        payload["options"] = {"num_ctx": OLLAMA_EMBED_NUM_CTX}
    if OLLAMA_EMBED_KEEP_ALIVE is not None:
        payload["keep_alive"] = OLLAMA_EMBED_KEEP_ALIVE
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(
            req, timeout=OLLAMA_TIMEOUT if timeout is None else timeout
        ) as resp:
            body = resp.read().decode("utf-8")
        parsed = json.loads(body)
        embeddings = parsed.get("embeddings", [])
        return embeddings[0] if embeddings else []
    except Exception:
        return []


# ---- Ollama reachability probe (cached) --------------------------------------
# The import UI polls /stats every 5s; a real ollama round-trip on every poll
# would hammer the local server. Cache the reachability result for a short TTL
# so the status endpoint stays cheap.
_OLLAMA_REACH: Dict[str, float] = {"ts": 0.0, "ok": 0.0}
_OLLAMA_REACH_TTL = 30.0
_OLLAMA_REACH_LOCK = threading.Lock()


def _ollama_reachable() -> bool:
    """True if the ollama server answers /api/tags within a short timeout.

    Result is cached for _OLLAMA_REACH_TTL seconds (thread-safe) so the /stats
    poller doesn't probe ollama on every request."""
    now = _time_mod.monotonic()
    with _OLLAMA_REACH_LOCK:
        if now - _OLLAMA_REACH["ts"] < _OLLAMA_REACH_TTL and _OLLAMA_REACH["ts"] > 0:
            return bool(_OLLAMA_REACH["ok"])
    ok = False
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", method="GET"
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            ok = 200 <= resp.status < 300
    except Exception:
        ok = False
    with _OLLAMA_REACH_LOCK:
        _OLLAMA_REACH["ts"] = now
        _OLLAMA_REACH["ok"] = 1.0 if ok else 0.0
    return ok


# ---------------------------------------------------------------------------
# Import extraction: provider dispatch (.env driven)
# ---------------------------------------------------------------------------
# A misconfigured provider must never take the whole import down, so every
# degradation here is soft: missing key → silently behave like ollama (with one
# warning line), cloud call raised → one ollama retry, ollama raised → the
# caller's existing per-chunk error collection takes over.

_IMPORT_WARNED: Dict[str, bool] = {}
_IMPORT_WARN_LOCK = threading.Lock()


def _import_warn_once(key: str, message: str) -> None:
    """Write *message* to stderr the first time *key* is seen (per process)."""
    with _IMPORT_WARN_LOCK:
        if _IMPORT_WARNED.get(key):
            return
        _IMPORT_WARNED[key] = True
    sys.stderr.write(message)
    try:
        sys.stderr.flush()
    except Exception:
        pass


def _openrouter_import_model() -> str:
    """Model name for openrouter extraction: IMPORT_MODEL wins, else OPENROUTER_MODEL."""
    return (
        IMPORT_MODEL.strip()
        or os.environ.get("OPENROUTER_MODEL", "").strip()
        or OPENROUTER_MODEL_DEFAULT
    )


def _gemini_import_model() -> str:
    """Model name for gemini extraction: IMPORT_MODEL wins, else batch_import's default."""
    return IMPORT_MODEL.strip() or _BI_GEMINI_DEFAULT_MODEL


def _effective_import_provider() -> str:
    """IMPORT_PROVIDER, with unknown values and key-less cloud providers demoted
    to "ollama" (one stderr warning each). Never raises."""
    provider = (IMPORT_PROVIDER or "ollama").strip().lower()
    if provider not in _IMPORT_PROVIDERS:
        _import_warn_once(
            f"bad-provider:{provider}",
            f"[memory-mcp] IMPORT_PROVIDER={provider!r} is not one of "
            f"{'/'.join(_IMPORT_PROVIDERS)} — falling back to ollama\n",
        )
        return "ollama"
    if provider == "openrouter" and not os.environ.get("OPENROUTER_API_KEY", "").strip():
        _import_warn_once(
            "no-openrouter-key",
            "[memory-mcp] IMPORT_PROVIDER=openrouter but OPENROUTER_API_KEY is "
            "missing — import extraction falls back to ollama\n",
        )
        return "ollama"
    if provider == "gemini" and not os.environ.get("GOOGLE_AI_STUDIO_KEY", "").strip():
        _import_warn_once(
            "no-gemini-key",
            "[memory-mcp] IMPORT_PROVIDER=gemini but GOOGLE_AI_STUDIO_KEY is "
            "missing — import extraction falls back to ollama\n",
        )
        return "ollama"
    return provider


def _import_model_name(provider: Optional[str] = None) -> str:
    """Resolved model name actually used by *provider* (default: effective one)."""
    prov = provider or _effective_import_provider()
    if prov == "openrouter":
        return _openrouter_import_model()
    if prov == "gemini":
        return _gemini_import_model()
    return IMPORT_MODEL.strip() or OLLAMA_MODEL


def _call_openrouter(prompt: str, *, model: Optional[str] = None,
                     timeout: Optional[float] = None) -> str:
    """Call OpenRouter's OpenAI-compatible chat/completions endpoint.

    Raises RuntimeError on HTTP errors / empty completions so the caller can log
    and fall back to the local model.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set (env or .env)")
    base = (
        os.environ.get("OPENROUTER_BASE_URL", "").strip() or OPENROUTER_BASE_URL_DEFAULT
    ).rstrip("/")
    payload = {
        "model": model or _openrouter_import_model(),
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.3,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            req, timeout=IMPORT_CLOUD_TIMEOUT if timeout is None else timeout
        ) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {raw}") from None
    parsed = json.loads(body)
    choices = parsed.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {str(parsed)[:300]}")
    text = (choices[0].get("message") or {}).get("content") or ""
    if not text.strip():
        raise RuntimeError("OpenRouter returned empty content")
    return text


def _call_import_llm(prompt: str) -> str:
    """按 IMPORT_PROVIDER 分发提取调用；云端失败降级本地 Ollama 兜底一次。"""
    provider = _effective_import_provider()
    if provider == "ollama":
        # IMPORT_MODEL applies to the local model too, so the /stats line and
        # batch_import --provider ollama agree with what actually runs.
        return _call_ollama(prompt, model=_import_model_name("ollama"))
    try:
        if provider == "openrouter":
            return _call_openrouter(prompt)
        return _bi_call_gemini(
            prompt,
            os.environ.get("GOOGLE_AI_STUDIO_KEY", "").strip(),
            _gemini_import_model(),
        )
    except Exception as exc:
        sys.stderr.write(
            f"[memory-mcp] import extract via {provider} failed ({exc}) — "
            f"falling back to ollama for this chunk\n"
        )
        try:
            sys.stderr.flush()
        except Exception:
            pass
        return _call_ollama(prompt)


_EMOTION_PROMPT = (
    "Analyze the text below and output its emotional coordinates.\n"
    "valence (emotional tone): 0.0~1.0, 0 = extremely negative, 0.5 = neutral, "
    "1.0 = extremely positive\n"
    "arousal (activation level): 0.0~1.0, 0 = very calm, 0.5 = ordinary, "
    "1.0 = very agitated or excited\n"
    "Output pure JSON only, with no explanation:\n"
    '{"valence": 0.7, "arousal": 0.4}\n\n'
    "Text:\n"
)


def _analyze_emotion(content: str) -> tuple:
    try:
        prompt = _EMOTION_PROMPT + content[:500]
        raw = ""
        if OLLAMA_EMOTION_NUM_CTX > 0:
            try:
                raw = _call_ollama_native(
                    prompt, num_ctx=OLLAMA_EMOTION_NUM_CTX,
                    keep_alive=OLLAMA_EMOTION_KEEP_ALIVE,
                )
            except Exception as exc:
                # e.g. a model/server that rejects the native request: fall
                # back to the old path rather than scoring everything neutral.
                sys.stderr.write(
                    f"[memory-mcp] emotion native call failed ({exc}); "
                    "falling back to /v1/chat/completions\n"
                )
        if not raw.strip():
            raw = _call_ollama(prompt)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
        parsed = json.loads(cleaned)
        v = max(0.0, min(1.0, float(parsed.get("valence", 0.5))))
        a = max(0.0, min(1.0, float(parsed.get("arousal", 0.3))))
        return v, a
    except Exception:
        return 0.5, 0.3


def _calc_decay_score(rec) -> float:
    if rec.pinned:
        return 999.0
    importance = max(0.01, rec.importance) * 10.0
    activation_count = max(1.0, rec.activation_count)
    arousal = max(0.0, min(1.0, rec.arousal))
    last_str = (rec.last_active or rec.updated_at or rec.created_at or "").replace("Z", "+00:00")
    try:
        last_dt = datetime.fromisoformat(last_str)
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        days_since = max(0.0, (datetime.now(timezone.utc) - last_dt).total_seconds() / 86400)
    except (ValueError, TypeError):
        days_since = 30.0
    hours = days_since * 24.0
    time_weight = 1.0 + math.exp(-hours / 36.0)
    emotion_weight = 1.0 + arousal * 0.8
    if days_since <= 3.0:
        combined = time_weight * 0.7 + emotion_weight * 0.3
    else:
        combined = emotion_weight * 0.7 + time_weight * 0.3
    base = importance * (activation_count ** 0.3) * math.exp(-DECAY_LAMBDA * days_since) * combined
    if rec.resolved and rec.digested:
        factor = 0.02
    elif rec.resolved:
        factor = 0.05
    else:
        factor = 1.0
    urgency = 1.5 if (arousal > 0.7 and not rec.resolved) else 1.0
    return round(base * factor * urgency * _event_age_factor(rec), 4)


def _event_age_factor(rec) -> float:
    """Down-weight ordinary (tier='') event rows by age since created_at, not
    last_active — surfacing refreshes last_active, so a busy event would never
    age otherwise. Full weight for EVENT_FRESH_DAYS, then
    exp(-(age - fresh) / EVENT_HALF_DAYS), floored at EVENT_FLOOR. Every other
    row (other categories, any tier, pinned) gets 1.0."""
    if (getattr(rec, "category", "") or "") != "event":
        return 1.0
    if (getattr(rec, "tier", "") or "") != "" or getattr(rec, "pinned", False):
        return 1.0
    created = (getattr(rec, "created_at", "") or "").replace("Z", "+00:00")
    try:
        created_dt = datetime.fromisoformat(created)
    except (ValueError, TypeError):
        return 1.0
    if created_dt.tzinfo is None:
        created_dt = created_dt.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - created_dt).total_seconds() / 86400
    if age <= EVENT_FRESH_DAYS:
        return 1.0
    half = EVENT_HALF_DAYS if EVENT_HALF_DAYS > 0 else 1.0
    return max(EVENT_FLOOR, math.exp(-(age - EVENT_FRESH_DAYS) / half))


# ---------------------------------------------------------------------------
# Breath composition (shared by /breath-hook endpoint, extmcp_breath tool, CLI)
# ---------------------------------------------------------------------------

BREATH_TOKEN_BUDGET = int(os.environ.get("BREATH_TOKEN_BUDGET", "3500"))
BREATH_PINNED_QUOTA = int(os.environ.get("BREATH_PINNED_QUOTA", "2"))

# ---- Memory tier (layered-memory architecture) ----
# ''       普通层（默认）
# working  工作记忆：当下正在处理、需要频繁浮现
# watch    观察窗：暂时挂起、到期自动降温到 archive
# core     宪法层：长期不变的核心事实/边界，按日轮换浮现
# archive  传记历史层：已结案/沉淀，不主动浮现但可查
# seabed   海床：批量导入的低价值碎片，永不主动浮现
VALID_TIERS = frozenset({"", "working", "watch", "core", "archive", "seabed"})

# ---- author (who WROTE the entry — the writer, not whose experience it is) ----
# Short free-form tag, e.g. o55 / f51 / o46 / f5 / s55 / h55. Unknown tags are
# accepted (future models will appear); normalisation only strips, lowercases,
# drops characters that would break the bracketed display formats, and caps the
# length. Old rows stay NULL forever — nothing is ever inferred from key text.
AUTHOR_MAX_LEN = 16
_AUTHOR_BAD_CHARS = frozenset("[]|,:\"'`<>")
# Per-request default set by the HTTP transport from the X-Memory-Author
# header (or ?author= query). A ContextVar rather than a global because the
# HTTP server is threaded and shared by many sessions at once.
_REQUEST_AUTHOR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "memory_request_author", default=""
)


def _normalize_author(value: Any) -> str:
    """'  O55 ' → 'o55'; None / '' / junk-only → ''. Never raises."""
    # Only scalar tags make sense; a dict/list/bool would be str()-mangled into
    # junk like '{x1}' or 'true'.
    if value is None or isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    # An unexpanded client-side `${MEMORY_AUTHOR}` header arrives literally;
    # treat it as "no author" instead of storing a junk tag.
    if "${" in str(value):
        return ""
    s = "".join(
        ch for ch in str(value).strip().lower()
        if not ch.isspace() and ch not in _AUTHOR_BAD_CHARS
    )
    return s[:AUTHOR_MAX_LEN]


def _default_author() -> str:
    """Author used when a write call omits `author`: request header (HTTP) →
    MEMORY_AUTHOR env var (mainly for stdio) → '' (stored as NULL)."""
    return (
        _normalize_author(_REQUEST_AUTHOR.get())
        or _normalize_author(os.environ.get("MEMORY_AUTHOR"))
    )


def _explicit_author(args: dict[str, Any]) -> str:
    """Normalised `author` argument if the caller sent a non-empty one, else ''."""
    if "author" not in args or args["author"] is None:
        return ""
    return _normalize_author(args["author"])


def _parse_author_filter(value: Any) -> list[str] | None:
    """'o55' / 'o55,f51' / ['o55','f51'] → ['o55','f51']; empty → None (no filter)."""
    if value is None:
        return None
    raw = value if isinstance(value, (list, tuple)) else str(value).split(",")
    out = [a for a in (_normalize_author(x) for x in raw) if a]
    return list(dict.fromkeys(out)) or None


def _author_tag(rec: Any) -> str:
    """'[o55] ' for display, '' when the row has no author."""
    a = getattr(rec, "author", "") or ""
    return f"[{a}] " if a else ""

# ---- memory_relations (typed edges; see MemoryStore.add_relation) ----
RELATION_TYPES = frozenset({"same_event", "supersedes"})
# same_event members in these tiers are shown as themselves in search results
# instead of being folded into their main (see _fold_search_results).
SEARCH_UNFOLDED_TIERS = frozenset({"working", "watch", "core"})
RELATION_MAX_HOPS = 5
# Ids that ranked breath segments should hide: non-main same_event members
# (any same_event src) and superseded records (any supersedes dst). Constant,
# parameter-free; splice as `AND id NOT IN (<this>)`. Pinned exemption is the
# caller's job.
RELATION_EXCLUDED_IDS_SQL = (
    "SELECT e.src_id FROM memory_relations e "
    "JOIN memories c ON c.id = e.src_id JOIN memories d ON d.id = e.dst_id "
    "WHERE e.rel = 'same_event' "
    # an active member stays visible when its main is closed or in a quieter tier
    "AND NOT (COALESCE(c.tier,'') IN ('working','watch','core') AND "
    "(d.resolved = 1 OR d.digested = 1 "
    "OR COALESCE(d.tier,'') NOT IN ('working','watch','core') "
    "OR (c.tier = 'working' AND d.tier <> 'working'))) "
    # a member that also supersedes its main is the current version: keep it
    "AND NOT EXISTS (SELECT 1 FROM memory_relations s WHERE s.rel = 'supersedes' "
    "AND s.src_id = e.src_id AND s.dst_id = e.dst_id) "
    "UNION SELECT dst_id FROM memory_relations WHERE rel = 'supersedes'"
)


def _parse_next_due(value: Any) -> str:
    """Validate a next_due value. Accepts '' (clear), 'YYYY-MM-DD' or
    'YYYY-MM-DDTHH:MM' — Toronto local time, no timezone suffix. Returns the
    canonical string; raises ValueError on anything else."""
    s = "" if value is None else str(value).strip()
    if not s:
        return ""
    for fmt, length in (("%Y-%m-%d", 10), ("%Y-%m-%dT%H:%M", 16)):
        if len(s) != length:
            continue
        try:
            return datetime.strptime(s, fmt).strftime(fmt)  # noqa: DTZ007 - format check only, value is Toronto-local by contract
        except ValueError:
            pass
    raise ValueError(
        f"invalid next_due: {s!r} (use '', YYYY-MM-DD or YYYY-MM-DDTHH:MM, "
        "Toronto local time, no timezone suffix)"
    )
BREATH_CORE_QUOTA = int(os.environ.get("BREATH_CORE_QUOTA", "2"))
BREATH_WORKING_QUOTA = int(os.environ.get("BREATH_WORKING_QUOTA", "5"))
BREATH_WATCH_QUOTA = int(os.environ.get("BREATH_WATCH_QUOTA", "3"))
WATCH_DEFAULT_DAYS = int(os.environ.get("WATCH_DEFAULT_DAYS", "14"))

# ---- CHRONICLE (编年) — the layered digest strip -------------------------
# digest_rollup.py writes one summary per period under a fixed key prefix.
# breath surfaces the newest day / week / month / year row every single time,
# side by side, so the reader always lands with a sense of where the calendar
# is standing. Rules that make this segment different from the other five:
#   * fetched by key prefix, never by decay — it cannot be starved or ranked out;
#   * never touched (activation_count untouched), so being permanently on screen
#     cannot walk a digest up into TOP UNRESOLVED;
#   * paid for from its own character pot, so the five classic segments keep the
#     exact allowance they had before;
#   * each row is truncated — a month digest runs 1000+ characters and four of
#     those would drown the breath. The [id:...] prefix is the handle: read the
#     full text with extmcp_get_memory.
# [季记] and [半年记] are deliberately absent: they may still surface on their
# own through TOP / search, they are just not part of the fixed strip.
BREATH_CHRONICLE_ENABLED = os.environ.get(
    "BREATH_CHRONICLE_ENABLED", "1"
).strip().lower() not in ("0", "false", "no", "off")
# Order here is the render order: fine grain first, coarse last.
BREATH_CHRONICLE_PREFIXES: tuple[str, ...] = ("[日记] ", "[周记] ", "[月记] ", "[年记] ")
BREATH_CHRONICLE_CATEGORY = os.environ.get("BREATH_CHRONICLE_CATEGORY", "digest")
BREATH_CHRONICLE_SESSION = os.environ.get("BREATH_CHRONICLE_SESSION", "digest_rollup")
# Own pot, added on top of BREATH_TOKEN_BUDGET rather than carved out of it.
# 4 rows x ~415 chars worst case + header ≈ 1700; 1900 leaves headroom.
BREATH_CHRONICLE_BUDGET = int(os.environ.get("BREATH_CHRONICLE_BUDGET", "1900"))
# Per-row content cap. The unlimited (injector) path gets the roomier one — the
# nudge context is read once per wakeup and can afford it — but is still capped,
# because nudge_inject.py renders CHRONICLE uncollapsed on every single cycle.
BREATH_CHRONICLE_ROW_CHARS = int(os.environ.get("BREATH_CHRONICLE_ROW_CHARS", "300"))
BREATH_CHRONICLE_ROW_CHARS_FULL = int(
    os.environ.get("BREATH_CHRONICLE_ROW_CHARS_FULL", "600")
)
# WORKING per-row content cap. Working rows run 270-1900 chars; uncapped, the
# first one ate the tool path's 3500-char pot and WORKING showed 1 of 5 rows.
# Tool path (and CLI, which also runs on the budgeted pot) clips at 300 with
# the same 〔截断…〕 marker CHRONICLE uses; the unlimited /breath-hook path
# (nudge injector, renders WORKING uncollapsed) gets the _FULL value, where
# 0 = no cap.
BREATH_WORKING_ROW_CHARS = int(os.environ.get("BREATH_WORKING_ROW_CHARS", "300"))
BREATH_WORKING_ROW_CHARS_FULL = int(
    os.environ.get("BREATH_WORKING_ROW_CHARS_FULL", "0")
)
# PINNED / CORE per-row content caps (2026-11-17). Both segments rendered
# uncapped; the pinned 入住索引 alone runs ~1,200 chars and a CORE row ~1,000,
# so on a 名册 rotation day the two of them spent most of the 3500-char pot
# before WORKING's seed row and WORKING showed 1 of 5 (seen again 11/17 01:2x).
# Tool path clips with the same 〔截断…〕 marker (full text one get away);
# the unlimited /breath-hook path takes the _FULL value, where 0 = no cap.
# Scratch runs 11/17 20:0x on a copy of the live DB (3500 pot): PINNED 500
# keeps the index's first four pointers and is the 100 chars that let a third
# WORKING row land; CORE 500 still let CORE's second row take what WORKING
# needed, so CORE sits at 300 like the other ranked tiers. Together with the
# deepening order below: WORKING 2 → 3 rows, WATCH 0 → 1, PINNED/CORE clipped.
BREATH_PINNED_ROW_CHARS = int(os.environ.get("BREATH_PINNED_ROW_CHARS", "500"))
BREATH_PINNED_ROW_CHARS_FULL = int(
    os.environ.get("BREATH_PINNED_ROW_CHARS_FULL", "0")
)
BREATH_CORE_ROW_CHARS = int(os.environ.get("BREATH_CORE_ROW_CHARS", "300"))
BREATH_CORE_ROW_CHARS_FULL = int(
    os.environ.get("BREATH_CORE_ROW_CHARS_FULL", "0")
)
# WATCH / TOP UNRESOLVED per-row caps, same reason: on the 11/17 scratch test
# the ~700 chars freed by capping PINNED+CORE went straight into a fatter TOP
# seed row (387 → 971) and WORKING still showed 2 of 5. Any uncapped segment
# can eat the pot, so every ranked segment now clips on the tool path.
BREATH_WATCH_ROW_CHARS = int(os.environ.get("BREATH_WATCH_ROW_CHARS", "350"))
BREATH_WATCH_ROW_CHARS_FULL = int(
    os.environ.get("BREATH_WATCH_ROW_CHARS_FULL", "0")
)
BREATH_TOP_ROW_CHARS = int(os.environ.get("BREATH_TOP_ROW_CHARS", "300"))
BREATH_TOP_ROW_CHARS_FULL = int(os.environ.get("BREATH_TOP_ROW_CHARS_FULL", "0"))
# Pass-2 deepening order (2026-11-17). Pass 1 seeds one row per tier in
# display order; Pass 2 used to spend the rest in that same order, so a second
# PINNED row and CORE's second rotation row always landed before WORKING's
# second row — capping rows only moved the pot to them (scratch runs: WORKING
# stayed at 1 of 5 while PINNED went 1 → 2). The live-promise tiers now deepen
# first. Names, comma-separated; unknown names are ignored, missing ones are
# appended in display order so nothing is silently dropped.
BREATH_DEEPEN_ORDER = os.environ.get(
    "BREATH_DEEPEN_ORDER", "working,watch,pinned,core,top,chronicle"
)
# A fresh digest sits in tier='watch' for a week or two, which means the very row
# CHRONICLE pins would also show up under WATCH — the same memory printed twice
# in one breath. With this on, ids claimed by CHRONICLE are excluded from the
# candidate SQL of the segments below it, so WATCH/TOP hand their slot to a
# non-digest row instead of echoing. Turn it off to get the raw pre-2026-08-30
# behaviour of those segments back.
BREATH_CHRONICLE_DEDUPE = os.environ.get(
    "BREATH_CHRONICLE_DEDUPE", "1"
).strip().lower() not in ("0", "false", "no", "off")


def _fetch_chronicle_recs(store: "MemoryStore", exclude_ids: set[str]) -> list:
    """Newest digest at each chronicle level, in BREATH_CHRONICLE_PREFIXES order.

    One query per level, LIMIT 1. A level with nothing in the store simply
    contributes no row — the day/half-month/year layers were still being built
    when this landed, and a missing layer must never raise.

    Ordering is `key DESC` first, `created_at DESC` only as a tiebreak. Every
    key format the rollup emits sorts lexically in period order ('2026-W34' >
    '2026-W09', '2026-08' > '2026-07'), whereas created_at reflects when the
    summary was *written*: a backfill run filling an old gap today would
    otherwise make a February week look like the newest one.

    No tier / resolved / digested filter on purpose. 「必出」means the newest
    period wins even after a parent rollup has pushed it down to archive; the
    strip is a calendar, not a work queue.

    Matching is a half-open range on `key` rather than LIKE. Every prefix ends
    in a space, so `key >= '[月记] ' AND key < '[月记]!'` selects exactly that
    layer — '[半月记] …' starts with a different character and cannot be caught,
    LIKE's `_` wildcard never gets a chance to misfire, and the comparison is a
    plain BINARY range that idx_memories_key can seek on. (The LIKE form
    measured as a full SCAN + temp b-tree on the 12k-row store.)

    The rollup stamps both category='digest' and session_id='digest_rollup', so
    either one identifies a real digest. The category is tried first and the
    session is a fallback for the miss case: if a future layer ships with a
    different category the strip still finds it, while a hand-written note
    happening to start with '[日记] ' still cannot sneak in.
    """
    sql = (
        "SELECT * FROM memories WHERE memory_kind='long_term' "
        "AND key >= ? AND key < ? AND {} = ? "
        "ORDER BY key DESC, created_at DESC LIMIT 1"
    )
    out: list = []
    for prefix in BREATH_CHRONICLE_PREFIXES:
        lo = prefix
        hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)
        row = None
        for column, value in (
            ("category", BREATH_CHRONICLE_CATEGORY),
            ("session_id", BREATH_CHRONICLE_SESSION),
        ):
            try:
                with store._lock:
                    row = store.conn.execute(
                        sql.format(column), (lo, hi, value)
                    ).fetchone()
            except sqlite3.Error:
                row = None
            if row is not None:
                break
        if row is None:
            continue
        rec = store._row_to_record(row)
        if rec.id in exclude_ids:
            continue          # already on screen higher up (pinned); do not echo
        out.append(rec)
    return out


_TORONTO_TZ: Any = None


def _toronto_today():
    """Today's date in America/Toronto. Falls back to a fixed UTC-5 offset if
    the tz database is missing (Windows without `tzdata`); at date granularity
    that is off by at most one hour around midnight during DST."""
    global _TORONTO_TZ
    if _TORONTO_TZ is None:
        try:
            from zoneinfo import ZoneInfo
            _TORONTO_TZ = ZoneInfo("America/Toronto")
        except Exception as exc:  # noqa: BLE001 - any failure = no tz database
            sys.stderr.write(
                f"[memstore] zoneinfo America/Toronto unavailable ({exc!r}); "
                "next_due markers use fixed UTC-5\n"
            )
            _TORONTO_TZ = timezone(timedelta(hours=-5))
    return datetime.now(_TORONTO_TZ).date()


def _next_due_suffix(next_due: str) -> str:
    """Breath row suffix for a next_due value (Toronto-local 'YYYY-MM-DD' or
    'YYYY-MM-DDTHH:MM'). Not yet due or due today → ' [due MM-DD[ HH:MM]]';
    due on an earlier Toronto date → ' [overdue Nd]'. '' / unparsable → ''."""
    nd = (next_due or "").strip()
    if len(nd) < 10:
        return ""
    try:
        due = datetime.strptime(nd[:10], "%Y-%m-%d").date()  # noqa: DTZ007 - date only, Toronto-local by contract
    except ValueError:
        return ""
    overdue_days = (_toronto_today() - due).days
    if overdue_days > NEXT_DUE_OVERDUE_GRACE_DAYS:
        return f" [overdue {overdue_days}d, probably done but not closed; please check]"
    if overdue_days >= 1:
        return f" [overdue {overdue_days}d]"
    label = nd[5:10]
    if len(nd) >= 16 and nd[10] == "T":
        label += " " + nd[11:16]
    return f" [due {label}]"


def _compose_breath_output(
    store: "MemoryStore",
    *,
    limit: int = 10,
    do_touch: bool = False,
    touch_weight: float = 0.3,
    cooldown_hours: float = 6.0,
    budget: int | None = None,
) -> tuple[str, list[str]]:
    """Build the 'breath' text — a weighted sample of pinned + top-decay unresolved memories.

    Returns (markdown_text, referenced_ids).

    do_touch=True applies a discounted activation: only memories not touched by breath
    in the last `cooldown_hours` get +touch_weight to activation_count and a fresh
    last_breath_at timestamp. Avoids the runaway feedback Gemini & gpt5.4 both flagged.

    `budget` is the character budget for the rendered segments:
      * None (default) — fall back to the module-level BREATH_TOKEN_BUDGET,
        3500 chars, which is what the extmcp_breath tool and the CLI subcommand
        get. 3000 was the historic value; before the per-row caps the five
        tiers needed 3020 just to show one row each, so the heaviest TOP row
        stayed outside the door. With the caps (PINNED 500, WATCH 350,
        WORKING/CORE/TOP 300) 3500 fits every tier's first row and leaves room
        for two or three more, handed out in BREATH_DEEPEN_ORDER (working first).
      * 0 or any negative value — UNLIMITED: no segment header and no row is
        ever dropped. Used by GET /breath-hook, whose consumer (the nudge
        injector) renders memories incrementally and therefore wants the whole
        thing; the budget cap there used to swallow entire segments, leaving a
        header with no rows under it.
      * any positive value — that many characters, same semantics as before.

    The CHRONICLE segment does not draw on `budget` at all; it has its own
    BREATH_CHRONICLE_BUDGET pot and its own per-row truncation, so turning it
    on cannot shrink what the five classic segments used to show.
    """
    effective_budget = BREATH_TOKEN_BUDGET if budget is None else budget
    unlimited = effective_budget <= 0
    # 1) Pinned quota (unchanged — pinned wins regardless of tier)
    with store._lock:
        pinned_rows = store.conn.execute(
            "SELECT * FROM memories WHERE pinned=1 AND memory_kind='long_term' "
            "ORDER BY updated_at DESC LIMIT ?",
            (BREATH_PINNED_QUOTA,),
        ).fetchall()
    pinned_recs = [store._row_to_record(r) for r in pinned_rows]

    # 1.5) CHRONICLE — fixed digest strip, fetched by key prefix. Resolved
    #      before the ranked segments so its ids can be kept out of their
    #      candidate pools (see BREATH_CHRONICLE_DEDUPE).
    chron_recs: list = []
    if BREATH_CHRONICLE_ENABLED:
        chron_recs = _fetch_chronicle_recs(store, {r.id for r in pinned_recs})
    chron_ids = {r.id for r in chron_recs}
    # Fragment + params spliced into the SQL of the segments below. Empty string
    # when there is nothing to exclude, so the queries stay byte-identical to
    # the pre-chronicle ones in that case.
    if chron_ids and BREATH_CHRONICLE_DEDUPE:
        _excl_sql = " AND id NOT IN ({})".format(",".join("?" * len(chron_ids)))
        _excl_params: tuple = tuple(chron_ids)
    else:
        _excl_sql = ""
        _excl_params = ()
    # Relation exclusion (plan §Q4): non-main same_event members and superseded
    # rows stay out of CORE / WORKING / WATCH / TOP. Parameter-free subquery, so
    # _excl_params is unchanged. Pinned rows are exempt (they are already
    # pinned=0-filtered out of these segments; the clause keeps the contract
    # explicit should that filter ever change).
    _rel_sql, _rel_params = store.excluded_ids_sql()
    _excl_sql += f" AND (pinned=1 OR id NOT IN ({_rel_sql}))"
    _excl_params = _excl_params + tuple(_rel_params)

    # 2) CORE tier — constitutional layer, deterministic day-of-year rotation.
    #    Read-only rotation (no DB writes) so the do_touch=False /breath-hook
    #    path rotates identically to the tool path.
    with store._lock:
        core_rows = store.conn.execute(
            "SELECT * FROM memories WHERE tier='core' AND resolved=0 AND digested=0 "
            "AND pinned=0 AND memory_kind='long_term'" + _excl_sql + " ORDER BY id",
            _excl_params,
        ).fetchall()
    core_all = [store._row_to_record(r) for r in core_rows]
    if len(core_all) > BREATH_CORE_QUOTA:
        doy = datetime.now(timezone.utc).timetuple().tm_yday
        offset = doy % len(core_all)
        core_recs = [core_all[(offset + k) % len(core_all)] for k in range(BREATH_CORE_QUOTA)]
    else:
        core_recs = core_all

    # 3) WORKING tier — rows with a next_due first (soonest / most overdue on
    #    top), then undated rows most-recent first. A row overdue by more than
    #    NEXT_DUE_OVERDUE_GRACE_DAYS counts as undated for ordering (stale due
    #    dates must not squat the quota); its marker asks for a check instead.
    _due_cutoff = (
        _toronto_today() - timedelta(days=NEXT_DUE_OVERDUE_GRACE_DAYS)
    ).isoformat()
    _undated = (
        "(COALESCE(next_due,'')='' OR substr(next_due,1,10) < ?)"
    )
    with store._lock:
        working_rows = store.conn.execute(
            "SELECT * FROM memories WHERE tier='working' AND resolved=0 AND digested=0 "
            "AND pinned=0 AND memory_kind='long_term'" + _excl_sql
            + f" ORDER BY CASE WHEN {_undated} THEN 1 ELSE 0 END, "
            f"CASE WHEN {_undated} THEN '' ELSE next_due END ASC, updated_at DESC",
            _excl_params + (_due_cutoff, _due_cutoff),
        ).fetchall()
    working_all = [store._row_to_record(r) for r in working_rows]
    working_total = len(working_all)
    working_recs = working_all[:BREATH_WORKING_QUOTA]

    # 4) WATCH tier — parked-with-expiry, most-recent first.
    with store._lock:
        watch_rows = store.conn.execute(
            "SELECT * FROM memories WHERE tier='watch' AND resolved=0 AND digested=0 "
            "AND pinned=0 AND memory_kind='long_term'" + _excl_sql
            + " ORDER BY updated_at DESC LIMIT ?",
            _excl_params + (BREATH_WATCH_QUOTA,),
        ).fetchall()
    watch_recs = [store._row_to_record(r) for r in watch_rows]

    # 5) TOP UNRESOLVED candidate pool (existing logic). Tier filter added so
    #    working/watch (own segments above) and archive/seabed (never surfaced)
    #    stay out — this is the fix for the "ghost memory" leak.
    with store._lock:
        un_rows = store.conn.execute(
            "SELECT * FROM memories WHERE resolved=0 AND pinned=0 AND digested=0 "
            "AND memory_kind='long_term' AND COALESCE(tier,'')=''" + _excl_sql
            + " ORDER BY updated_at DESC LIMIT 200",
            _excl_params,
        ).fetchall()
    un_recs = [store._row_to_record(r) for r in un_rows]
    for rec in un_recs:
        rec.decay_score = _calc_decay_score(rec)
    un_recs.sort(key=lambda x: x.decay_score, reverse=True)

    # Cheap dedupe: same key+date keeps only highest decay_score
    seen: dict[tuple[str, str], bool] = {}
    deduped: list = []
    for rec in un_recs:
        date_part = (rec.updated_at or rec.created_at or "")[:10]
        sig = (rec.key.strip().lower(), date_part)
        if sig in seen:
            continue
        seen[sig] = True
        deduped.append(rec)

    un_quota = max(1, limit - len(pinned_recs))
    un_pool = deduped[: un_quota * 2]

    # Diversity: top1 fixed, rest shuffled (so the same #2 doesn't always lead)
    if len(un_pool) > 1:
        head, tail = un_pool[:1], un_pool[1:]
        random.shuffle(tail)
        un_picked = head + tail[: un_quota - 1]
    else:
        un_picked = un_pool[:un_quota]

    # 6) Format with token budget (rough: 1 char ≈ 1 token for CJK; whitespace flattened)
    def _fmt(rec, weight_str: str, body_cap: int = 0) -> str:
        # key flattened too: a newline inside it would split the row and orphan
        # the continuation from its [id:...] prefix (breaks per-line consumers).
        flat_key = " ".join((rec.key or "").split())
        flat = " ".join((rec.content or "").split())
        if body_cap > 0 and len(flat) > body_cap:
            # Marker names the id-bearing escape hatch explicitly: a reader who
            # only ever sees the head of a month digest needs to know the rest
            # exists and how to reach it.
            flat = (
                f"{flat[:body_cap]}… [truncated, {len(flat)} chars in full; "
                f"full text via extmcp_get_memory]"
            )
        # Author tag sits AFTER the [id:...] bracket on purpose: nudge_inject.py
        # parses ids with ^\[id:([^\]]+)\], so folding it inside would corrupt
        # every id it extracts. Rows without an author render exactly as before.
        return (
            f"[id:{rec.id}] {_author_tag(rec)}[weight:{weight_str} "
            f"V{rec.valence:.1f}/A{rec.arousal:.1f}] {flat_key}: {flat}"
        )

    def _render(rec, weight_of, suffix_of, body_cap: int = 0) -> str:
        line = _fmt(rec, weight_of(rec), body_cap)
        if suffix_of is not None:
            line += suffix_of(rec)
        return line

    n_lines = 0
    referenced: list[str] = []
    # Segment index of each entry in `referenced`, so the touch pass below can
    # tell a CHRONICLE row (never touched) from an identical id that surfaced
    # through a ranked segment (touched as usual).
    referenced_seg: list[int] = []

    def _decay_w(rec) -> str:
        if rec.decay_score <= 0.0:
            rec.decay_score = _calc_decay_score(rec)
        return f"{rec.decay_score:.2f}"

    def _watch_suffix(rec) -> str:
        tu = rec.tier_until or ""
        base = f" (watch until {tu[5:10]})" if len(tu) >= 10 else ""
        return base + _next_due_suffix(getattr(rec, "next_due", ""))

    def _working_suffix(rec) -> str:
        return _next_due_suffix(getattr(rec, "next_due", ""))

    working_header = "\n=== WORKING ==="
    if working_total > BREATH_WORKING_QUOTA:
        working_header = f"\n=== WORKING ({len(working_recs)}/{working_total}) ==="

    # Header stays ASCII up to the parenthesis on purpose: nudge_inject.py
    # derives a segment name with `split("(")[0].strip().split(" ")[0].upper()`,
    # so this reads as "CHRONICLE" there and can be pinned open by name.
    chron_row_cap = (
        BREATH_CHRONICLE_ROW_CHARS_FULL if unlimited else BREATH_CHRONICLE_ROW_CHARS
    )
    working_row_cap = (
        BREATH_WORKING_ROW_CHARS_FULL if unlimited else BREATH_WORKING_ROW_CHARS
    )
    pinned_row_cap = (
        BREATH_PINNED_ROW_CHARS_FULL if unlimited else BREATH_PINNED_ROW_CHARS
    )
    core_row_cap = BREATH_CORE_ROW_CHARS_FULL if unlimited else BREATH_CORE_ROW_CHARS
    watch_row_cap = (
        BREATH_WATCH_ROW_CHARS_FULL if unlimited else BREATH_WATCH_ROW_CHARS
    )
    top_row_cap = BREATH_TOP_ROW_CHARS_FULL if unlimited else BREATH_TOP_ROW_CHARS

    segments = [
        ("=== PINNED ===", pinned_recs, lambda r: "999.00", None, pinned_row_cap),
        ("\n=== CHRONICLE (day/week/month/year) ===", chron_recs, _decay_w, None, chron_row_cap),
        ("\n=== CORE ===", core_recs, _decay_w, None, core_row_cap),
        (working_header, working_recs, _decay_w, _working_suffix, working_row_cap),
        ("\n=== WATCH ===", watch_recs, _decay_w, _watch_suffix, watch_row_cap),
        ("\n=== TOP UNRESOLVED (by decay) ===", un_picked, _decay_w, None, top_row_cap),
    ]
    CHRON_SEG = 1
    rendered = [
        [_render(rec, weight_of, suffix_of, body_cap) for rec in recs]
        for (_h, recs, weight_of, suffix_of, body_cap) in segments
    ]

    # Two independent character pots: index 0 is the five classic segments and
    # keeps `effective_budget` untouched; index 1 is CHRONICLE's own allowance.
    # <= 0 means unlimited, matching the module's existing budget convention.
    pots = [0, 0]
    caps = [effective_budget, 0 if unlimited else BREATH_CHRONICLE_BUDGET]

    rows_out: list[list[tuple[int, str]]] = [[] for _ in segments]
    header_charged = [False] * len(segments)

    def _try_row(i: int, j: int) -> bool:
        """Place row j of segment i if the budget allows.

        The segment header is charged lazily, on the first row that actually
        lands, so a segment whose rows all get dropped never emits a bare
        header — a headerless tier reads as truncated, whereas an empty-headed
        one reads as "that tier has nothing in it", which was the 2026-08-08 bug.

        `pots[p]` tracks the length of the final "\\n".join(...), separators
        included: every element after the first costs one extra character.
        Charging only the raw text overruns the cap once the budget is actually
        spent to the last row, which the old single-pass version never was.
        CHRONICLE bills its own pot, so it neither starves nor is starved by the
        ranked segments.
        """
        nonlocal n_lines
        p = 1 if i == CHRON_SEG else 0
        add = []
        if not header_charged[i]:
            add.append(segments[i][0])
        add.append(rendered[i][j])
        cost = sum(len(e) for e in add) + (len(add) if n_lines else len(add) - 1)
        if caps[p] > 0 and pots[p] + cost > caps[p]:
            return False
        header_charged[i] = True
        rows_out[i].append((j, rendered[i][j]))
        pots[p] += cost
        n_lines += len(add)
        referenced.append(segments[i][1][j].id)
        referenced_seg.append(i)
        return True

    # Pass 1 — seed every non-empty segment with one row, in segment order.
    # This is the guarantee: a fat leading tier can no longer starve the tiers
    # below it. (Before this, PINNED + CORE alone ran ~2400 of the 3000-char cap
    # and WATCH / TOP never surfaced a single row.) If a segment's top row is
    # itself too fat for what is left, fall through to its next row rather than
    # dropping the whole tier — one row of a tier beats none.
    seeded: list[int] = [-1] * len(segments)
    for i, rows in enumerate(rendered):
        for j in range(len(rows)):
            if _try_row(i, j):
                seeded[i] = j
                break

    # Pass 2 — spend what is left, in BREATH_DEEPEN_ORDER (WORKING and WATCH
    # first by default), so the live-promise tiers deepen before PINNED's and
    # CORE's second rows. Budget freed by a short tier is not wasted; when
    # unlimited, every remaining row lands here. Display order is restored
    # below, so this only decides who gets the budget, not where rows print.
    seg_names = ["pinned", "chronicle", "core", "working", "watch", "top"]
    deepen: list[int] = []
    for name in BREATH_DEEPEN_ORDER.split(","):
        name = name.strip().lower()
        if name in seg_names and seg_names.index(name) not in deepen:
            deepen.append(seg_names.index(name))
    deepen.extend(i for i in range(len(segments)) if i not in deepen)
    for i in deepen:
        rows = rendered[i]
        for j in range(len(rows)):
            if j == seeded[i]:
                continue
            if not _try_row(i, j):
                break

    lines: list[str] = []
    for i, rows in enumerate(rows_out):
        if rows:
            lines.append(segments[i][0])
            # Pass 1 may have seeded a later row than pass 2 back-fills, so
            # restore the tier's own ordering before rendering.
            lines.extend(line for _j, line in sorted(rows, key=lambda t: t[0]))

    text = "\n".join(lines)

    # 6) Discounted touch with cooldown.
    #    CHRONICLE rows are exempt: the strip is on screen unconditionally, so
    #    crediting it with activation would let a digest inflate its own decay
    #    score forever and eventually crowd TOP UNRESOLVED with its own echo.
    #    An id that ALSO surfaced through a ranked segment (only possible with
    #    BREATH_CHRONICLE_DEDUPE off) is still touched, on that segment's behalf.
    touch_ids: list[str] = []
    _seen_touch: set[str] = set()
    for mid, seg_i in zip(referenced, referenced_seg):
        if seg_i == CHRON_SEG or mid in _seen_touch:
            continue
        _seen_touch.add(mid)
        touch_ids.append(mid)

    if do_touch and touch_ids:
        now = datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=cooldown_hours)).isoformat()
        with store._lock:
            for mid in touch_ids:
                row = store.conn.execute(
                    "SELECT last_breath_at FROM memories WHERE id=?", (mid,)
                ).fetchone()
                if row is None:
                    continue
                last_breath = (row["last_breath_at"] if "last_breath_at" in row.keys() else "") or ""
                if last_breath and last_breath > cutoff:
                    continue  # within cooldown, skip
                store.conn.execute(
                    "UPDATE memories SET activation_count = activation_count + ?, "
                    "last_breath_at = ? WHERE id = ?",
                    (touch_weight, now.isoformat(), mid),
                )
            store.conn.commit()

    # ---- Scent easter egg: occasionally drift an ambient scent line into the
    #      breath. This line is pure atmosphere and MUST NOT enter `referenced`
    #      (breath ids <-> memory rows are strictly 1:1). All three breath paths
    #      (tool / REST hook / CLI) only consume `text`, so an extra plain line
    #      is safe downstream (confirmed: nobody parses the format).
    if SCENT_ENABLED and random.random() < SCENT_BREATH_PROBABILITY:
        scent_line = _scent_pick_for_breath(store)
        if scent_line:
            text = f"{text}\n\n{scent_line}" if text else scent_line

    return text, referenced


# ---------------------------------------------------------------------------
# Associative surfacing (联想浮现) — passive RAG behind the CC hook
# ---------------------------------------------------------------------------
#
# GET /associate feeds a UserPromptSubmit hook that silently appends a stray
# memory line to the conversation context. Design constraints that differ from
# breath:
#   * archive / seabed are NOT excluded — old stock is exactly the point.
#   * pinned IS excluded (breath already surfaces those every cycle).
#   * anything created inside the last 48h is excluded (the injector's own
#     "recent memories" segment already carries it).
#   * activation is priced by layer (2026-07-28). The active layers
#     ('' / working / watch / core, plus pinned) keep the original zero-touch
#     rule: an association there is a bystander and must not reshape weights
#     breath already curates (same reasoning as /breath-hook's do_touch=False).
#     The sunken layers (seabed / archive) get a micro-touch instead — breath
#     never serves them and dream never scans them, so this hook is their only
#     searchlight, and "was still in the semantic field on day N" is evidence
#     too cheap to throw away. See ASSOCIATE_SEABED_TOUCH.
#
# The master switch lives here rather than in the hook so that a single source
# of truth (app_config in memory.db) decides, and either Claude — backstage or
# front — can dial it through extmcp_associate_config. Default is off.

ASSOCIATE_RECENT_HOURS: float = float(os.environ.get("ASSOCIATE_RECENT_HOURS", "48"))
ASSOCIATE_COOLDOWN_HOURS: float = float(os.environ.get("ASSOCIATE_COOLDOWN_HOURS", "24"))
ASSOCIATE_MAX_CHARS: int = int(os.environ.get("ASSOCIATE_MAX_CHARS", "400"))
# Short leash on the embedding call. The hook hangs up after 5s, so anything
# longer only leaves a worker thread holding a dead connection; losing the
# vector half of the search is the cheap, silent fallback.
ASSOCIATE_EMBED_TIMEOUT: float = float(
    os.environ.get("ASSOCIATE_EMBED_TIMEOUT", "4")
)

# Layered pricing for association hits. Only rows sitting below the waterline
# are billed; everything the active layers do stays free.
#
# Sizing (derived 2026-07-28). activation_count reaches the rest of the system
# through exactly one door: the (activation ** 0.3) factor in
# _calc_decay_score. Nothing else reads the column — search ranks on
# vector/keyword only — so no amount of it can feed back into who gets
# associated next. That leaves the existing prices as the yardstick: a search
# hit is +1.0 (a person deliberately went looking), a breath surfacing is +0.3
# (it entered someone's context, 6h cooldown). An association is weaker than
# both — a 15% dice roll walked past it and nobody promises it was read — so
# 0.02 prices 50 associations at one deliberate recall. With the 24h ledger
# cooldown a row can bill at most once a day, which caps the effect on its
# decay_score at:
#     7 daily hits  -> +4.0%      30 daily hits -> +15.1%
#     90 daily hits -> +36.2%     365 daily hits -> +88.7%
#     one or two stray hits -> +0.6% / +1.2%, invisible
# The ^0.3 exponent keeps it self-limiting, so even the pathological case
# never runs away. 0 disables the whole thing: not a single extra statement is
# issued and the endpoint behaves byte for byte as it did before.
ASSOCIATE_SEABED_TOUCH: float = float(
    os.environ.get("ASSOCIATE_SEABED_TOUCH", "0.02")
)
# What counts as sunken. Named for the seabed because that is the cohort this
# exists for, but archive rides along: breath skips both, so both would
# otherwise accumulate no evidence at all.
ASSOCIATE_SUNKEN_TIERS = frozenset({"seabed", "archive"})

ASSOCIATE_CFG_ENABLED = "associate.enabled"
ASSOCIATE_CFG_MAX_ITEMS = "associate.max_items"
ASSOCIATE_DEFAULT_ENABLED = False
ASSOCIATE_DEFAULT_MAX_ITEMS = 3
ASSOCIATE_MAX_ITEMS_MIN = 1
ASSOCIATE_MAX_ITEMS_MAX = 6


# Where the hook script lives. The server normally runs on the Windows side,
# so the D:/ spelling comes first; the /mnt/d spelling keeps the check honest
# when the same code runs under WSL. ASSOCIATE_HOOK_PATH overrides both (test
# seam). A missing path simply means "not wired" — never an error.
ASSOCIATE_HOOK_PATHS = (
    "D:/ClaudeExtentions/MCP/nudge-agent/associate_hook.py",
    "/mnt/d/ClaudeExtentions/MCP/nudge-agent/associate_hook.py",
)

# Tools that only make sense when the hook pipeline can actually reach the
# client. Hiding is cosmetic, not a permission: a client that calls one anyway
# still gets served (see _dispatch). The point is to keep kelivo and other
# plain-HTTP front ends from being offered a switch they cannot use.
HOOK_ONLY_TOOLS = frozenset({"extmcp_associate_config"})


def _associate_hook_wired() -> bool:
    override = os.environ.get("ASSOCIATE_HOOK_PATH")
    candidates = (override,) if override else ASSOCIATE_HOOK_PATHS
    for path in candidates:
        try:
            if path and os.path.exists(path):
                return True
        except OSError:
            continue
    return False


def _client_name_from_params(params: Any) -> str:
    """Pull clientInfo.name out of an initialize request; '' when absent."""
    if not isinstance(params, dict):
        return ""
    info = params.get("clientInfo")
    if not isinstance(info, dict):
        return ""
    name = info.get("name")
    return name if isinstance(name, str) else ""


def _is_claude_code_client(client_name: str) -> bool:
    """Loose match on the handshake name: claude-code / claude_code / Claude Code.
    An unknown or missing name is NOT Claude Code — hiding is the safe side."""
    norm = "".join(ch for ch in (client_name or "").lower() if ch.isalnum())
    return "claudecode" in norm


def _visible_tools(client_name: str) -> List[Dict[str, Any]]:
    """TOOLS as advertised to this particular client."""
    if _is_claude_code_client(client_name) and _associate_hook_wired():
        return TOOLS
    return [t for t in TOOLS if t.get("name") not in HOOK_ONLY_TOOLS]


def _associate_clamp_max_items(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return ASSOCIATE_DEFAULT_MAX_ITEMS
    return max(ASSOCIATE_MAX_ITEMS_MIN, min(ASSOCIATE_MAX_ITEMS_MAX, n))


def _associate_get_config(store: "MemoryStore") -> Dict[str, Any]:
    """Read the switch. Any unreadable/garbled value falls back to the default,
    which for `enabled` means off — the safe direction."""
    try:
        raw_enabled = store.get_config(ASSOCIATE_CFG_ENABLED)
        raw_max = store.get_config(ASSOCIATE_CFG_MAX_ITEMS)
    except Exception:
        raw_enabled, raw_max = None, None
    if raw_enabled is None:
        enabled = ASSOCIATE_DEFAULT_ENABLED
    else:
        enabled = str(raw_enabled).strip().lower() in ("1", "true", "yes", "on")
    max_items = (
        ASSOCIATE_DEFAULT_MAX_ITEMS if raw_max is None
        else _associate_clamp_max_items(raw_max)
    )
    return {"enabled": enabled, "max_items": max_items}


def _associate_set_config(
    store: "MemoryStore",
    *,
    enabled: Optional[bool] = None,
    max_items: Optional[Any] = None,
) -> Dict[str, Any]:
    """Update whichever fields were given; return the resulting state."""
    if enabled is not None:
        store.set_config(ASSOCIATE_CFG_ENABLED, "true" if enabled else "false")
    if max_items is not None:
        store.set_config(
            ASSOCIATE_CFG_MAX_ITEMS, str(_associate_clamp_max_items(max_items))
        )
    return _associate_get_config(store)

# memory id -> monotonic-ish wall clock of the last time it was surfaced.
# Process-local on purpose: a server restart clearing it costs at most one
# repeated line, and keeping it out of the db keeps this path write-free.
_associate_cooldown: Dict[str, float] = {}
_associate_cooldown_lock = threading.Lock()


def _associate_flatten(text: str, max_chars: int = ASSOCIATE_MAX_CHARS) -> str:
    """Collapse all whitespace onto one line and clip to max_chars."""
    flat = " ".join((text or "").split())
    if len(flat) > max_chars:
        flat = flat[: max(1, max_chars - 1)] + "…"
    return flat


def _associate_parse_ts(value: str) -> Optional[datetime]:
    """Best-effort ISO parse; returns an aware UTC datetime or None."""
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _associate_effective_ceiling(
    requested: Optional[Any], max_items: int
) -> int:
    """Reconcile a caller's per-request wish with the server-side ceiling.

    Two layers, deliberately: `max_items` is standing policy, `requested` is
    this one call's appetite. Neither can raise the other — the smaller wins.
    A missing, unparseable or non-positive request means "no opinion", which
    falls back to policy rather than to zero.
    """
    if requested is None:
        return max(ASSOCIATE_MAX_ITEMS_MIN,
                   min(ASSOCIATE_MAX_ITEMS_MAX, max_items))
    try:
        wish = int(requested)
    except (TypeError, ValueError):
        wish = 0
    if wish < ASSOCIATE_MAX_ITEMS_MIN:
        wish = max_items
    return max(ASSOCIATE_MAX_ITEMS_MIN,
               min(ASSOCIATE_MAX_ITEMS_MAX, min(wish, max_items)))


def _associate_touch_sunken(
    store: "MemoryStore", records: List[MemoryRecord]
) -> int:
    """Bill the sunken-layer rows among `records`. Returns how many were billed.

    Only rows that actually made it into the reply are passed here, and only
    the ones below the waterline pay. Deliberately narrow: activation_count and
    nothing else. last_active stays untouched, so the decay clock keeps running
    — this is a tally mark on a fossil, not a resurrection, and refreshing the
    clock is what real recall (touch_memory) is for.
    """
    if ASSOCIATE_SEABED_TOUCH <= 0:
        return 0
    ids = [
        rec.id
        for rec in records
        if (rec.tier or "") in ASSOCIATE_SUNKEN_TIERS and not rec.pinned
    ]
    if not ids:
        return 0
    with store._lock:
        store.conn.executemany(
            "UPDATE memories SET "
            "activation_count = COALESCE(activation_count, 1.0) + ? WHERE id = ?",
            [(ASSOCIATE_SEABED_TOUCH, mid) for mid in ids],
        )
        store.conn.commit()
    return len(ids)


def _compose_associate_output(
    store: "MemoryStore",
    *,
    query: str,
    limit: Optional[Any] = None,
) -> str:
    """Return the association lines for `query` (empty string = nothing).

    Reuses MemoryStore.search (BM25 + vector + MMR) verbatim, then applies the
    association-specific filters, the cooldown ledger and the sunken-layer
    micro-activation (_associate_touch_sunken). How many lines come
    back is itself a roll: 1..ceiling, so the texture stays uneven the way a
    stray thought is. Fewer survivors than the roll asked for is fine, zero
    included — a quiet turn is a normal result, not a failure.

    `limit` is the caller's ceiling for this one request; omitted, the server's
    max_items stands in. See _associate_effective_ceiling.
    """
    query = (query or "").strip()
    if not query:
        return ""

    cfg = _associate_get_config(store)
    if not cfg["enabled"]:
        return ""
    ceiling = _associate_effective_ceiling(limit, cfg["max_items"])
    limit = random.randint(1, ceiling)

    try:
        query_embedding = _call_ollama_embedding(
            query, timeout=ASSOCIATE_EMBED_TIMEOUT
        ) or None
    except Exception:  # embedding backend down → degrade to keyword-only
        query_embedding = None

    # Over-fetch: the filters below can eat most of a small result set, and
    # search() already ran MMR against whatever limit it was given.
    pool = store.search(
        query, query_embedding=query_embedding, limit=max(limit * 6, 12)
    )

    now = datetime.now(timezone.utc)
    recent_cutoff = now - timedelta(hours=ASSOCIATE_RECENT_HOURS)
    now_ts = _time_mod.time()
    cold_cutoff = now_ts - ASSOCIATE_COOLDOWN_HOURS * 3600

    picked: List[MemoryRecord] = []
    with _associate_cooldown_lock:
        # Opportunistic prune so the ledger cannot grow without bound.
        for mid, ts in list(_associate_cooldown.items()):
            if ts < cold_cutoff:
                _associate_cooldown.pop(mid, None)
        for rec in pool:
            if len(picked) >= limit:
                break
            if rec.pinned:
                continue
            created = _associate_parse_ts(rec.created_at)
            if created is not None and created >= recent_cutoff:
                continue
            if _associate_cooldown.get(rec.id, 0.0) >= cold_cutoff:
                continue
            picked.append(rec)
        for rec in picked:
            _associate_cooldown[rec.id] = now_ts

    # Layered pricing, best-effort. The hook pipeline outranks the ledger: a
    # locked db or any other surprise costs us the tally mark, never the line
    # Claude was about to read.
    try:
        _associate_touch_sunken(store, picked)
    except Exception as exc:
        sys.stderr.write(
            f"[associate] sunken touch skipped: {type(exc).__name__}: {exc}\n"
        )
        sys.stderr.flush()

    lines = []
    for rec in picked:
        stamp = (rec.created_at or "")[:7] or "?"
        who = f"{rec.author}|" if rec.author else ""
        lines.append(
            f"[assoc|{who}id:{rec.id}|{stamp}] "
            f"{_associate_flatten(rec.key, 60)}: {_associate_flatten(rec.content)}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scent easter egg (嗅觉彩蛋) — helpers
# ---------------------------------------------------------------------------

# Three template families; the code owns the shells, gemma only fills {xx}.
_SCENT_TMPL_SEABED = (
    "这些回忆闻起来像是{xx}被从蒙尘的苔藓里拿出",
    "本次回忆除了湿润的灰尘气息，还闻到了{xx}的味道",
)
_SCENT_TMPL_FRESH = (
    "闻到了那种还带着温度的{xx}气息",
    "似乎埋进了附近熟悉的{xx}气味场里",
)
_SCENT_TMPL_MIDDLE = (
    "本次回忆时似乎闻到了{xx}一样的味道",
    "本次回忆让周围的气息里弥漫着{xx}的味道",
)

_SCENT_XX_PROMPT = (
    "You are a nose with an extremely keen sense of smell. Below is a handful of memory "
    "fragments that have just been dug up.\n"
    "Find the one smell that this whole set of memories gives off, and name it with a "
    "single, very short phrase in Simplified Chinese.\n"
    "Strict requirements:\n"
    "- The form is either \"modifier + noun\" or a single bare noun\n"
    "- At most 7 Chinese characters in total\n"
    "- Absolutely no punctuation, spaces, quotation marks or explanation\n"
    "Good examples: 微凉的铁锈 / 晒过的棉布 / 雾\n"
    "Now output only the Chinese phrase itself, not one word more:\n\n"
    "Memory fragments:\n"
)

_SCENT_SUMMARY_PROMPT = (
    "Below is a list of smell descriptions noticed one after another recently.\n"
    "Distil them into one phrase in Simplified Chinese that names the smell they share, the "
    "one hanging over the memories of this period. Build it from the concrete smells in the "
    "list, not from abstract words about time or memory.\n"
    "Strict requirements:\n"
    "- At most 12 Chinese characters in total\n"
    "- Absolutely no punctuation, spaces, quotation marks or explanation\n"
    "Now output only the Chinese phrase itself, not one word more:\n\n"
    "Smells:\n"
)


def _scent_validate(raw: str, maxlen: int) -> Optional[str]:
    """Enforce the metre: strip quotes/whitespace, length <= maxlen, no
    punctuation and no spaces. Returns the cleaned phrase or None if it fails."""
    import unicodedata

    if not raw:
        return None
    s = raw.strip()
    quote_chars = "\"'`“”‘’「」『』（）()《》〈〉【】[]"
    prev = None
    while s and s != prev:
        prev = s
        s = s.strip().strip(quote_chars).strip()
    if not s or len(s) > maxlen:
        return None
    for ch in s:
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            return None
    return s


def _scent_fragments(records: list, per: int = 60, cap: int = 8) -> str:
    """Compact key + truncated-content lines to feed the nose."""
    parts = []
    for rec in records[:cap]:
        flat = " ".join((rec.content or "").split())
        parts.append(f"- {rec.key}: {flat[:per]}")
    return "\n".join(parts)


def _scent_smell_xx(fragment_text: str) -> Optional[str]:
    """Ask gemma for the {xx} phrase. One retry on a metre failure; any Ollama
    error / timeout gives up immediately and silently (no retry chain)."""
    prompt = _SCENT_XX_PROMPT + fragment_text
    for _ in range(2):  # initial try + one retry, but only on metre failure
        try:
            raw = _call_ollama(prompt, timeout=SCENT_OLLAMA_TIMEOUT)
        except Exception as exc:  # timeout / connection / parse — silent give-up
            sys.stderr.write(f"[scent] smell skipped: {type(exc).__name__}\n")
            return None
        xx = _scent_validate(raw, 7)
        if xx is not None:
            return xx
    return None


def _scent_pick_template(records: list) -> str:
    """Choose a template family from the sample's tier makeup."""
    total = len(records)
    seabed = sum(1 for r in records if (r.tier or "") == "seabed")
    fresh = sum(1 for r in records if (r.tier or "") != "seabed")
    if seabed > total * 2 / 3:
        family = _SCENT_TMPL_SEABED
    elif fresh > total / 2:
        family = _SCENT_TMPL_FRESH
    else:
        family = _SCENT_TMPL_MIDDLE
    return random.choice(family)


def _scent_distil(store: "MemoryStore") -> None:
    """Distil all un-cleared scents into one summary. Silent on any failure —
    the next filled batch retries. On the 4th batch (28 scents) the scent rows
    are wiped and the cycle restarts; summaries are globally capped at 4."""
    with store._lock:
        rows = store.conn.execute(
            "SELECT text FROM scent_log WHERE kind='scent' ORDER BY id"
        ).fetchall()
    scents = [r["text"] for r in rows]
    if not scents:
        return

    prompt = _SCENT_SUMMARY_PROMPT + "\n".join(f"- {s}" for s in scents)
    core = None
    for _ in range(2):  # initial try + one retry on metre failure
        try:
            raw = _call_ollama(prompt, timeout=SCENT_OLLAMA_TIMEOUT)
        except Exception as exc:
            sys.stderr.write(f"[scent] distil skipped: {type(exc).__name__}\n")
            return  # silent; next filled batch retries
        core = _scent_validate(raw, 12)
        if core is not None:
            break
    if core is None:
        return  # metre failed twice — skip, retry next batch

    summary_text = f"最近的回忆弥散着{core}的味觉"
    now = datetime.now(timezone.utc).isoformat()
    with store._lock:
        store.conn.execute(
            "INSERT INTO scent_log(kind, text, created_at) VALUES ('summary', ?, ?)",
            (summary_text, now),
        )
        # 4th batch of the cycle (>=28 accumulated scents) → wipe scents, restart.
        if len(scents) >= 28:
            store.conn.execute("DELETE FROM scent_log WHERE kind='scent'")
        # Global cap: keep only the newest 4 summaries.
        store.conn.execute(
            "DELETE FROM scent_log WHERE kind='summary' AND id NOT IN "
            "(SELECT id FROM scent_log WHERE kind='summary' ORDER BY id DESC LIMIT 4)"
        )
        store.conn.commit()


def _scent_persist(store: "MemoryStore", sentence: str) -> None:
    """Log one finished scent sentence; distil every 7th accumulated scent."""
    now = datetime.now(timezone.utc).isoformat()
    with store._lock:
        store.conn.execute(
            "INSERT INTO scent_log(kind, text, created_at) VALUES ('scent', ?, ?)",
            (sentence, now),
        )
        store.conn.commit()
        scent_count = store.conn.execute(
            "SELECT COUNT(*) FROM scent_log WHERE kind='scent'"
        ).fetchone()[0]
    # 凑满 7/14/21/28 条 — distil the whole un-cleared batch.
    if scent_count and scent_count % 7 == 0:
        _scent_distil(store)


def _maybe_generate_scent(store: "MemoryStore", records: list) -> Optional[str]:
    """Lazy-smell entry point for extmcp_random_memories. Rolls the dice first
    (no roll → zero overhead), then smells + persists. Any failure is silent and
    returns None ("smelled nothing today"). Never raises to the caller."""
    if not SCENT_ENABLED or not records:
        return None
    if random.random() >= SCENT_PROBABILITY:
        return None
    try:
        template = _scent_pick_template(records)
        xx = _scent_smell_xx(_scent_fragments(records))
        if xx is None:
            return None
        sentence = template.format(xx=xx)
        _scent_persist(store, sentence)
        return sentence
    except Exception as exc:  # DB / anything unexpected — stay soft
        sys.stderr.write(f"[scent] generate skipped: {type(exc).__name__}\n")
        return None


def _scent_pick_for_breath(store: "MemoryStore") -> Optional[str]:
    """Newest summary, else newest scent, else nothing. Never raises."""
    try:
        with store._lock:
            row = store.conn.execute(
                "SELECT text FROM scent_log WHERE kind='summary' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                row = store.conn.execute(
                    "SELECT text FROM scent_log WHERE kind='scent' ORDER BY id DESC LIMIT 1"
                ).fetchone()
        return row["text"] if row else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# MemoryStore – pure stdlib + sqlite3
# ---------------------------------------------------------------------------

def _pack_embedding(values: Iterable[float]) -> bytes:
    values = list(values)
    return struct.pack(f"<{len(values)}f", *values) if values else b""


def _unpack_embedding(blob: bytes) -> List[float]:
    if not blob:
        return []
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def _cosine_similarity(left: List[float], right: List[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    ln = math.sqrt(sum(v * v for v in left))
    rn = math.sqrt(sum(v * v for v in right))
    return dot / (ln * rn) if ln and rn else 0.0


@dataclass
class MemoryRecord:
    id: str
    key: str
    content: str
    memory_kind: str
    category: str
    importance: float
    session_id: str
    created_at: str
    updated_at: str
    valence: float = 0.5
    arousal: float = 0.3
    pinned: bool = False
    resolved: bool = False
    digested: bool = False
    activation_count: float = 1.0
    last_active: str = ""
    tier: str = ""
    tier_until: str = ""
    next_due: str = ""          # '' | YYYY-MM-DD | YYYY-MM-DDTHH:MM (Toronto local)
    author: str = ""            # writer tag; '' ⇔ NULL in the db
    final_score: float = 0.0
    vector_score: float = 0.0
    keyword_score: float = 0.0
    decay_score: float = 0.0


class _TxLock:
    """RLock that rolls the shared connection back when its block raises, so a
    failed write never leaves a transaction open on it."""

    def __init__(self, conn: sqlite3.Connection):
        self._rlock = threading.RLock()
        self._conn = conn

    def __enter__(self):
        self._rlock.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None and self._conn.in_transaction:
                self._conn.rollback()
        finally:
            self._rlock.release()
        return False


def _keyword_terms(query: str, any_script: bool = False) -> list[str]:
    """Lower-cased words of a query, split at spaces, punctuation and every
    Chinese/Latin border. [] when the query holds no CJK character at all (unless
    any_script, as search() passes). Single Latin letters and digits are
    dropped; _mixed_words keeps them where they touch Chinese."""
    if not any_script and not _CJK_RE.search(query):
        return []
    out: dict[str, None] = {}
    for chunk in _KW_SPLIT_RE.split(query.lower()):
        for run in _KW_RUN_RE.findall(chunk):
            term = run.strip(_KW_PUNCT)
            if term and (len(term) > 1 or _CJK_RE.match(term)):
                out[term] = None
    return list(out)[:KW_MAX_TERMS]


def _stopwords_in(query: str) -> frozenset[str]:
    """The terms of a query without CJK that are function words: a _KW_STOPWORDS
    word, or a contraction of one ("what's", "it’s", "i'm", "don't"). Words
    typed in capitals ("AS", "US") and names with 's ("f5's") stay words."""
    if _CJK_RE.search(query):
        return frozenset()
    out: set[str] = set()
    for chunk in _KW_SPLIT_RE.split(query):
        for run in _KW_RUN_RE.findall(chunk):
            term = run.strip(_KW_PUNCT)
            if not term or term.isupper():
                continue
            plain = term.lower().replace("\u2019", "'")
            if plain.partition("'")[0] in _KW_STOPWORDS or plain in _KW_NT_FORMS:
                out.add(term.lower())   # as _keyword_terms spells it
    return frozenset(out)


def _mixed_words(query: str) -> list[str]:
    """Short unbroken words that cross a Chinese/Latin border ("b站", "3月",
    "12月23日"). _keyword_terms cuts these up, and the pieces alone are common."""
    out: dict[str, None] = {}
    for chunk in _KW_SPLIT_RE.split(query.lower()):
        word = chunk.strip(_KW_PUNCT)
        if len(word) <= 16 and len(_KW_RUN_RE.findall(word)) > 1:
            out[word] = None
    return list(out)[:4]


def _term_counts(term: str, texts: list[str]) -> np.ndarray:
    """Occurrences of `term` in each text. A Latin word or number must stand
    alone ("f5" is not in "f52"), but may touch Chinese ("吃vyvanse了")."""
    cjk_first, cjk_last = _CJK_RE.match(term), _CJK_RE.match(term[-1])
    if cjk_first and cjk_last:
        return np.fromiter((t.count(term) for t in texts), np.float32, len(texts))
    left = "(?<![a-z0-9])" if term[0].isalnum() and not cjk_first else ""
    right = "(?![a-z0-9])" if term[-1].isalnum() and not cjk_last else ""
    find = re.compile(left + re.escape(term) + right).findall
    return np.fromiter(
        (len(find(t)) if term in t else 0 for t in texts), np.float32, len(texts)
    )


class MemoryStore:
    def __init__(
        self, db_path: Path, vector_weight: float = 0.7, keyword_weight: float = 0.3
    ):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        # timeout=15 gives the connection a 15s busy handler from the very
        # first statement — the maintenance daemon's hourly checkpoint / daily
        # backup briefly locks the db, and a process starting inside that
        # window used to die on the journal_mode pragma (busy_timeout was set
        # too late, after the pragma that needed it).
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False,
                                    timeout=15)
        self.conn.row_factory = sqlite3.Row
        self._lock = _TxLock(self.conn)
        with self._lock:
            self.conn.execute("PRAGMA busy_timeout=15000")
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_db()

        # ---- Embedding index cache ----
        # All long_term embeddings held as a pre-L2-normalised float32 matrix in
        # RAM so search becomes a single `matrix @ q_unit` matmul. Lazy-built on
        # first search; writes (upsert/delete/embed-worker update) set dirty,
        # next search rebuilds. Rebuilds are atomic (replace pointer under lock)
        # so concurrent searches either see the old index or the new one.
        self._emb_matrix: Optional[np.ndarray] = None   # shape (N, D), unit vectors
        self._emb_ids: List[str] = []                   # row-parallel with _emb_matrix
        self._emb_version: int = 0
        self._emb_lock = threading.RLock()
        self._emb_dirty: bool = True

    def _init_db(self) -> None:
        with self._lock:
            self.conn.executescript(
                """
            CREATE TABLE IF NOT EXISTS memories (
              id TEXT PRIMARY KEY,
              key TEXT NOT NULL,
              content TEXT NOT NULL,
              memory_kind TEXT NOT NULL DEFAULT 'long_term',
              category TEXT NOT NULL,
              importance REAL DEFAULT 0.5,
              session_id TEXT DEFAULT '',
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL,
              embedding BLOB DEFAULT X''
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
              key, content, content='memories', content_rowid='rowid'
            );
            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
              INSERT INTO memories_fts(rowid, key, content)
              VALUES (new.rowid, new.key, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
              INSERT INTO memories_fts(memories_fts, rowid, key, content)
              VALUES ('delete', old.rowid, old.key, old.content);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
              INSERT INTO memories_fts(memories_fts, rowid, key, content)
              VALUES ('delete', old.rowid, old.key, old.content);
              INSERT INTO memories_fts(rowid, key, content)
              VALUES (new.rowid, new.key, new.content);
            END;
                """
            )
            columns = {
                str(r["name"])
                for r in self.conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            if "memory_kind" not in columns:
                self.conn.execute(
                    "ALTER TABLE memories ADD COLUMN memory_kind TEXT NOT NULL DEFAULT 'long_term'"
                )
            _NEW_COLS = [
                ("valence",          "REAL DEFAULT 0.5"),
                ("arousal",          "REAL DEFAULT 0.3"),
                ("pinned",           "INTEGER DEFAULT 0"),
                ("resolved",         "INTEGER DEFAULT 0"),
                ("digested",         "INTEGER DEFAULT 0"),
                ("activation_count", "REAL DEFAULT 1.0"),
                ("last_active",      "TEXT DEFAULT ''"),
                ("last_breath_at",   "TEXT DEFAULT ''"),  # cooldown for breath-induced touch
                ("consolidated",     "INTEGER DEFAULT 0"),  # marks merge-products; excluded from future consolidate runs
                ("tier",             "TEXT DEFAULT ''"),   # layered-memory tier (see VALID_TIERS)
                ("tier_until",       "TEXT DEFAULT ''"),   # watch-tier expiry (UTC ISO); empty = no expiry
                ("next_due",         "TEXT DEFAULT ''"),   # '' | YYYY-MM-DD | YYYY-MM-DDTHH:MM, Toronto local
                ("author",           "TEXT"),              # writer tag (o55/f51/...); NULL = unknown, never backfilled
            ]
            for col_name, col_def in _NEW_COLS:
                if col_name not in columns:
                    self.conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")
                    sys.stderr.write(
                        f"[memstore] migration: added column memories.{col_name}\n"
                    )
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS phone_status (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    battery_level INTEGER,
                    battery_charging INTEGER DEFAULT 0,
                    current_app TEXT,
                    screen_time_minutes INTEGER,
                    location TEXT,
                    weather TEXT,
                    temperature REAL,
                    calendar_events TEXT,
                    steps INTEGER,
                    sleep_hours REAL,
                    heart_rate INTEGER,
                    raw_json TEXT
                )
            """)
            # Columns added after the table shipped (same pattern as memories)
            _PHONE_NEW_COLS = [
                ("focus_mode",    "TEXT"),     # 勿扰/睡眠/工作 — nudge timing signal
                ("device_locked", "INTEGER"),  # NULL = not reported
                ("now_playing",   "TEXT"),     # system-wide current track
            ]
            phone_cols = {
                r[1] for r in self.conn.execute("PRAGMA table_info(phone_status)")
            }
            for col_name, col_def in _PHONE_NEW_COLS:
                if col_name not in phone_cols:
                    self.conn.execute(
                        f"ALTER TABLE phone_status ADD COLUMN {col_name} {col_def}"
                    )
            # urgent messages bypass the wakeup cycle: the injector's sleep
            # loop polls for them and tmux-injects straight into CC's chat.
            # NB: the table must be created *before* the PRAGMA/ALTER migration
            # below, otherwise a fresh database dies on "no such table" (the
            # ALTER used to run first — harmless on the production db which
            # already had the table, fatal on any new/test db).
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS backend_inbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT,
                    message TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    seen_at TEXT
                )
            """)
            inbox_cols = {
                r[1] for r in self.conn.execute("PRAGMA table_info(backend_inbox)")
            }
            if "priority" not in inbox_cols:
                self.conn.execute(
                    "ALTER TABLE backend_inbox "
                    "ADD COLUMN priority TEXT DEFAULT 'normal'"
                )
            # Event stream from iOS Shortcuts automations (alarm stopped,
            # sleep focus on/off, wifi join, charging...). Unlike phone_status
            # (a snapshot that answers "how are things now"), each row is a
            # point-in-time "this just happened" marker.
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS phone_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event TEXT NOT NULL,
                    detail TEXT
                )
            """)
            # Scent easter egg log (嗅觉彩蛋): kind='scent' rows hold finished
            # scent sentences; kind='summary' rows hold distilled summaries.
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS scent_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT,
                    text TEXT,
                    created_at TEXT
                )
            """)
            # Small persistent key/value store for server-side settings that a
            # model can dial at runtime (currently the associative-surfacing
            # switch). Values are stored as TEXT and parsed by the caller.
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS app_config (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TEXT
                )
            """)
            # Indexes for the layered-memory architecture: tier-segment queries
            # (breath), and direct id/key/prefix lookups (extmcp_get_memory /
            # extmcp_set_tier bypass semantic search).
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_tier ON memories(tier)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(key)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_next_due ON memories(next_due)"
            )
            # Typed edges between memories (see add_relation):
            #   same_event: src = member (child), dst = main
            #   supersedes: src = newer record,  dst = the record it replaces
            # No FK enforcement in this db — delete_memory / prune clean up
            # edges in code (drop_relations).
            had_rel_table = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='memory_relations'"
            ).fetchone() is not None
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_relations (
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    rel TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_by TEXT DEFAULT '',
                    PRIMARY KEY (src_id, dst_id, rel)
                )
            """)
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rel_dst ON memory_relations(dst_id)"
            )
            if not had_rel_table:
                sys.stderr.write(
                    "[memstore] migration: created table memory_relations\n"
                )
            else:
                # Edges whose row was deleted by code that predates relations
                # (e.g. a rollback window) would leave members hidden from
                # breath under a main that no longer exists. Sweep on startup.
                _dangling = self.conn.execute(
                    "DELETE FROM memory_relations "
                    "WHERE src_id NOT IN (SELECT id FROM memories) "
                    "OR dst_id NOT IN (SELECT id FROM memories)"
                ).rowcount
                if _dangling:
                    sys.stderr.write(
                        f"[memstore] relations: dropped {_dangling} dangling edge(s)\n"
                    )
            # Text that extmcp_save_memory replaced, one row per old version
            # (see _keep_old_version). Nothing else reads this table.
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_history (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    author TEXT,
                    updated_at TEXT,
                    replaced_at TEXT NOT NULL
                )
            """)
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_memory "
                "ON memory_history(memory_id, version_id)"
            )
            # Versions of rows deleted by code that does not know this table.
            self.conn.execute(
                "DELETE FROM memory_history "
                "WHERE memory_id NOT IN (SELECT id FROM memories)"
            )
            self.conn.commit()

    # ------------------------------------------------------------------
    # Embedding index (numpy unit-vector cache)
    # ------------------------------------------------------------------

    def _mark_emb_dirty(self) -> None:
        with self._emb_lock:
            self._emb_dirty = True

    def _rebuild_emb_index(self) -> None:
        """Rebuild the unit-vector matrix from scratch. Called lazily from search().

        Validates each blob (length must be a multiple of 4; all rows must share
        dim; zero-norm vectors skipped). Constructs a new contiguous matrix via
        np.empty pre-allocation and atomically swaps the cached pointer under
        `_emb_lock` so concurrent readers either see the old or the new cache,
        never a half-built one.
        """
        t0 = _time_mod.monotonic()
        with self._emb_lock:
            self._emb_dirty = False   # before the read: a write during the rebuild re-marks it
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, embedding FROM memories "
                "WHERE memory_kind='long_term' AND digested = 0 "
                "AND length(embedding) > 0"
            ).fetchall()

        dim: Optional[int] = None
        blobs: List[tuple[str, bytes]] = []
        for r in rows:
            blob = r["embedding"]
            if not blob or len(blob) % 4 != 0:
                sys.stderr.write(f"[memstore] skip {r['id']}: bad blob len={len(blob) if blob else 0}\n")
                continue
            this_dim = len(blob) // 4
            if dim is None:
                dim = this_dim
            elif this_dim != dim:
                sys.stderr.write(f"[memstore] skip {r['id']}: dim {this_dim} != {dim}\n")
                continue
            blobs.append((r["id"], blob))

        if not blobs or dim is None:
            with self._emb_lock:
                self._emb_matrix = None
                self._emb_ids = []
                self._emb_version += 1
            sys.stderr.write(f"[memstore] rebuild_emb_index: empty ({_time_mod.monotonic()-t0:.3f}s)\n")
            return

        matrix = np.empty((len(blobs), dim), dtype=np.float32)
        ids: List[str] = []
        write_idx = 0
        for mid, blob in blobs:
            vec = np.frombuffer(blob, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm < 1e-9:
                sys.stderr.write(f"[memstore] skip {mid}: zero-norm\n")
                continue
            matrix[write_idx] = vec / norm
            ids.append(mid)
            write_idx += 1

        if write_idx < len(blobs):
            matrix = matrix[:write_idx].copy()   # trim

        with self._emb_lock:
            self._emb_matrix = matrix
            self._emb_ids = ids
            self._emb_version += 1

        sys.stderr.write(
            f"[memstore] rebuild_emb_index: {write_idx} vecs, dim={dim}, "
            f"v{self._emb_version}, {(_time_mod.monotonic()-t0)*1000:.1f}ms\n"
        )

    def _vector_search(
        self, query_embedding: List[float], top_k: int,
    ) -> list[tuple[str, float]]:
        """Return (memory_id, cosine_similarity) top_k most similar."""
        with self._emb_lock:
            if self._emb_dirty or self._emb_matrix is None:
                dirty = True
            else:
                dirty = False
        if dirty:
            try:
                self._rebuild_emb_index()
            except Exception:
                self._mark_emb_dirty()   # the flag was cleared up front; retry on the next search
                raise

        with self._emb_lock:
            matrix = self._emb_matrix
            ids = list(self._emb_ids)

        if matrix is None or not ids:
            return []

        q = np.asarray(query_embedding, dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn < 1e-9:
            return []
        q_unit = q / qn

        sims = matrix @ q_unit   # (N,)
        k = min(top_k, sims.shape[0])
        if k <= 0:
            return []
        if k < sims.shape[0]:
            top_idx = np.argpartition(-sims, k - 1)[:k]
        else:
            top_idx = np.arange(sims.shape[0])
        # argpartition doesn't order the top-k internally — resort.
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(ids[int(i)], float(sims[int(i)])) for i in top_idx]

    def prune_stale_digested(self, threshold_days: int = 90) -> int:
        """Hard-delete digested rows whose last contact (last_active or updated_at)
        is older than threshold_days. Returns number of rows deleted.

        digested rows are merge-source fragments — once they've been kept for
        a sane retention window without any explicit recall (via
        extmcp_recall_session), they can go. Keeping them forever bloats the
        db without helping search (they're filtered out everywhere).
        """
        if threshold_days <= 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=threshold_days)).isoformat()
        with self._lock:
            # Drop relation edges of the rows about to go (both directions),
            # same predicate, same transaction — no dangling edges.
            _victims = (
                "SELECT id FROM memories WHERE digested = 1 "
                "AND COALESCE(NULLIF(last_active, ''), updated_at, created_at) < ?"
            )
            self.conn.execute(
                f"DELETE FROM memory_relations WHERE src_id IN ({_victims}) "
                f"OR dst_id IN ({_victims})",
                (cutoff, cutoff),
            )
            self.conn.execute(
                f"DELETE FROM memory_history WHERE memory_id IN ({_victims})", (cutoff,)
            )
            cur = self.conn.execute(
                "DELETE FROM memories "
                "WHERE digested = 1 "
                "AND COALESCE(NULLIF(last_active, ''), updated_at, created_at) < ?",
                (cutoff,),
            )
            self.conn.commit()
            n = cur.rowcount
        if n > 0:
            sys.stderr.write(
                f"[memstore] pruned {n} stale digested rows "
                f"(>{threshold_days} days since last contact)\n"
            )
            sys.stderr.flush()
            # Embedding cache only contained non-digested rows anyway, but
            # rebuild on next search just to be safe.
            self._mark_emb_dirty()
        return n

    def touch_memory(self, memory_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            # Primary: refresh last_active + activation_count+1.
            # Deliberately does NOT bump updated_at: touch fires on every
            # search hit / recall, and updated_at is the "recent" ordering key
            # for list/dream/summarize — letting reads refresh it made old
            # memories masquerade as new activity (2026-07-02 audit). Decay
            # and digested-pruning both read last_active, which we do update.
            self.conn.execute(
                "UPDATE memories SET last_active=?, activation_count=activation_count+1 WHERE id=?",
                (now, memory_id),
            )
            # Time ripple: neighbours within ±48h get activation_count+0.2
            row = self.conn.execute(
                "SELECT created_at FROM memories WHERE id=?", (memory_id,)
            ).fetchone()
            if row and row[0]:
                created = row[0].replace("Z", "+00:00")
                try:
                    dt = datetime.fromisoformat(created)
                    before = (dt - timedelta(hours=48)).isoformat()
                    after = (dt + timedelta(hours=48)).isoformat()
                    self.conn.execute(
                        "UPDATE memories SET activation_count=activation_count+0.2 "
                        "WHERE id!=? AND created_at BETWEEN ? AND ?",
                        (memory_id, before, after),
                    )
                except (ValueError, TypeError):
                    pass
            self.conn.commit()

    def upsert_memory(
        self,
        *,
        memory_id: str,
        key: str,
        content: str,
        memory_kind: str = "long_term",
        category: str = "other",
        importance: float = 0.5,
        session_id: str = "",
        embedding: Optional[List[float]] = None,
        valence: float = 0.5,
        arousal: float = 0.3,
        pinned: bool = False,
        resolved: bool = False,
        digested: bool = False,
        activation_count: float = 1.0,
        last_active: str = "",
        author: str | None = None,
    ) -> MemoryRecord:
        """Insert or fully rewrite a row. `author` is written on INSERT only:
        the ON CONFLICT branch deliberately leaves it alone, so a rewrite never
        re-attributes an existing entry ('' / None → NULL)."""
        if pinned:
            importance = 1.0
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            existing = self.conn.execute(
                "SELECT created_at FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            if existing:
                self._keep_old_version(memory_id, content)
            self.conn.execute(
                """
            INSERT INTO memories(id,key,content,memory_kind,category,importance,session_id,
                                 created_at,updated_at,embedding,
                                 valence,arousal,pinned,resolved,digested,activation_count,last_active,
                                 author)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET
              key=excluded.key, content=excluded.content, memory_kind=excluded.memory_kind,
              category=excluded.category, importance=excluded.importance,
              session_id=excluded.session_id, updated_at=excluded.updated_at,
              embedding=excluded.embedding,
              valence=excluded.valence, arousal=excluded.arousal,
              pinned=excluded.pinned, resolved=excluded.resolved,
              digested=excluded.digested, activation_count=excluded.activation_count,
              last_active=excluded.last_active
            """,
                (
                    memory_id, key, content, memory_kind, category, importance,
                    session_id, existing[0] if existing else now, now,
                    _pack_embedding(embedding or []),
                    valence, arousal, int(pinned), int(resolved), int(digested),
                    activation_count, last_active or now,
                    (author or None),
                ),
            )
            self.conn.commit()
            row = self.conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
        # Any upsert may add/change an embedding → invalidate cache.
        self._mark_emb_dirty()
        return self._row_to_record(row)

    def _keep_old_version(self, memory_id: str, new_content: str) -> None:
        """Copy a row's key/content/author/updated_at into memory_history when
        `new_content` differs from its text, then trim. Caller holds the lock and
        commits, so the copy and the replacement succeed or fail together."""
        if HISTORY_KEEP <= 0:
            return
        cur = self.conn.execute(
            "INSERT INTO memory_history"
            "(memory_id, key, content, author, updated_at, replaced_at) "
            "SELECT id, key, content, author, updated_at, ? FROM memories "
            "WHERE id = ? AND content IS NOT ?",
            (datetime.now(timezone.utc).isoformat(), memory_id, new_content),
        )
        if cur.rowcount <= 0:
            return
        self.conn.execute(
            "DELETE FROM memory_history WHERE memory_id = ? AND version_id NOT IN "
            "(SELECT version_id FROM memory_history WHERE memory_id = ? "
            "ORDER BY version_id DESC LIMIT ?)",
            (memory_id, memory_id, HISTORY_KEEP),
        )
        self.conn.execute(
            "DELETE FROM memory_history WHERE version_id IN (SELECT version_id FROM "
            "(SELECT version_id, SUM(length(key) + length(content)) "
            "OVER (ORDER BY version_id DESC) AS total FROM memory_history) "
            "WHERE total > ?)",
            (HISTORY_MAX_CHARS,),
        )

    def history_of(self, memory_id: str) -> list[dict[str, Any]]:
        """Kept old versions of one memory, newest first."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT version_id, key, content, author, updated_at, replaced_at "
                "FROM memory_history WHERE memory_id = ? ORDER BY version_id DESC",
                (memory_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def history_count(self, memory_id: str) -> int:
        with self._lock:
            return int(self.conn.execute(
                "SELECT COUNT(*) FROM memory_history WHERE memory_id = ?", (memory_id,)
            ).fetchone()[0])

    def update_memory_fields(self, memory_id: str, fields: Dict[str, Any]) -> None:
        """Narrow UPDATE of just the columns in *fields* (+ updated_at).

        Unlike upsert_memory (which rewrites the whole row and would clobber
        embedding / session_id / activation_count / last_active), this touches
        nothing the caller did not name. Column names come from a fixed
        handler-side whitelist, never from user input, so the f-string carries
        no injection surface; every value is bound as a parameter.
        Deliberately does NOT call _mark_emb_dirty(): the one caller that puts
        embedding in *fields* (save_memory, clearing it when the text changes)
        marks it itself.
        """
        if not fields:
            return
        now = datetime.now(timezone.utc).isoformat()
        cols = list(fields)
        sql = (
            f"UPDATE memories SET {', '.join(c + '=?' for c in cols)}, "
            "updated_at=? WHERE id=?"
        )
        with self._lock:
            if "content" in fields:
                self._keep_old_version(memory_id, fields["content"])
            self.conn.execute(sql, (*[fields[c] for c in cols], now, memory_id))
            self.conn.commit()

    # ---- app_config (small persistent kv for runtime-dialable settings) ----

    def get_config(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            row = self.conn.execute(
                "SELECT value FROM app_config WHERE key = ?", (key,)
            ).fetchone()
        return row["value"] if row is not None else default

    def set_config(self, key: str, value: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self.conn.execute(
                "INSERT INTO app_config(key, value, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, "
                "updated_at=excluded.updated_at",
                (key, value, now),
            )
            self.conn.commit()

    def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def delete_memory(self, memory_id: str) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            if cur.rowcount > 0:
                # children become standalone again (no promotion) — plan §Q2
                self.drop_relations(memory_id, commit=False)
                self.conn.execute(
                    "DELETE FROM memory_history WHERE memory_id = ?", (memory_id,)
                )
            self.conn.commit()
        if cur.rowcount > 0:
            self._mark_emb_dirty()
        return cur.rowcount > 0

    # ---- memory_relations (same_event / supersedes edges) ----

    def _memory_exists(self, memory_id: str) -> bool:
        with self._lock:
            return self.conn.execute(
                "SELECT 1 FROM memories WHERE id = ?", (memory_id,)
            ).fetchone() is not None

    def resolve_main(self, memory_id: str) -> str:
        """Follow same_event edges src→dst up to RELATION_MAX_HOPS; cycle-safe.
        Returns memory_id itself when it is not a member of any group."""
        cur = memory_id
        seen = {memory_id}
        with self._lock:
            for _ in range(RELATION_MAX_HOPS):
                row = self.conn.execute(
                    "SELECT dst_id FROM memory_relations "
                    "WHERE src_id = ? AND rel = 'same_event' "
                    "ORDER BY created_at DESC LIMIT 1",
                    (cur,),
                ).fetchone()
                if row is None:
                    break
                nxt = str(row[0])
                if nxt in seen:
                    break
                seen.add(nxt)
                cur = nxt
        return cur

    def _same_event_members(self, root: str) -> list[str]:
        """All ids whose same_event chain leads to *root* (BFS on incoming
        edges, depth ≤ RELATION_MAX_HOPS), root itself excluded."""
        out: list[str] = []
        seen = {root}
        frontier = [root]
        with self._lock:
            for _ in range(RELATION_MAX_HOPS):
                if not frontier:
                    break
                nxt_frontier: list[str] = []
                for node in frontier:
                    for (src,) in self.conn.execute(
                        "SELECT src_id FROM memory_relations "
                        "WHERE dst_id = ? AND rel = 'same_event' "
                        "ORDER BY created_at, src_id",
                        (node,),
                    ).fetchall():
                        src = str(src)
                        if src not in seen:
                            seen.add(src)
                            out.append(src)
                            nxt_frontier.append(src)
                frontier = nxt_frontier
        return out

    def _supersedes_reaches(self, start: str, target: str) -> bool:
        """True if following supersedes edges src→dst from *start* reaches
        *target* (bounded walk). Used to reject cycles."""
        seen = {start}
        frontier = [start]
        with self._lock:
            while frontier and len(seen) <= 256:
                nxt_frontier: list[str] = []
                for node in frontier:
                    for (dst,) in self.conn.execute(
                        "SELECT dst_id FROM memory_relations "
                        "WHERE src_id = ? AND rel = 'supersedes'",
                        (node,),
                    ).fetchall():
                        dst = str(dst)
                        if dst == target:
                            return True
                        if dst not in seen:
                            seen.add(dst)
                            nxt_frontier.append(dst)
                frontier = nxt_frontier
        return False

    def add_relation(
        self, src_id: str, dst_id: str, rel: str, created_by: str = ""
    ) -> dict[str, Any]:
        """Add one typed edge. Raises ValueError with a readable message on
        bad input (unknown rel, missing id, self-link, cycle); callers turn it
        into an isError result or a save note — never a crash.

        same_event: src=member, dst=main. dst is flattened to its root; a
        member has exactly one main (a previous outgoing same_event edge of
        src is replaced); if src itself had members they are re-pointed to the
        new root so every group stays one level deep.
        supersedes: src=new, dst=old. Chains are allowed, cycles rejected.
        Returns {"src_id","dst_id","rel","created", "flattened_from"?,
        "replaced"?, "repointed"?}.
        """
        src_id = str(src_id or "").strip()
        dst_id = str(dst_id or "").strip()
        rel = str(rel or "").strip()
        if rel not in RELATION_TYPES:
            raise ValueError(
                f"invalid rel: {rel!r} (valid: {sorted(RELATION_TYPES)})"
            )
        if not src_id or not dst_id:
            raise ValueError("src_id and dst_id are required")
        if src_id == dst_id:
            raise ValueError(f"cannot link a memory to itself ({src_id})")
        now = datetime.now(timezone.utc).isoformat()
        info: dict[str, Any] = {"src_id": src_id, "dst_id": dst_id, "rel": rel}
        with self._lock:
            for mid in (src_id, dst_id):
                if not self._memory_exists(mid):
                    raise ValueError(f"memory not found: {mid}")
            if rel == "same_event":
                root = self.resolve_main(dst_id)
                if root != dst_id:
                    info["flattened_from"] = dst_id
                    info["dst_id"] = root
                if root == src_id:
                    raise ValueError(
                        f"same_event cycle: {dst_id} already belongs to the group "
                        f"whose main is {src_id}"
                    )
                prev = [
                    str(r[0]) for r in self.conn.execute(
                        "SELECT dst_id FROM memory_relations "
                        "WHERE src_id = ? AND rel = 'same_event' AND dst_id != ?",
                        (src_id, root),
                    ).fetchall()
                ]
                if prev:
                    self.conn.execute(
                        "DELETE FROM memory_relations "
                        "WHERE src_id = ? AND rel = 'same_event' AND dst_id != ?",
                        (src_id, root),
                    )
                    info["replaced"] = prev
                children = [
                    str(r[0]) for r in self.conn.execute(
                        "SELECT src_id FROM memory_relations "
                        "WHERE dst_id = ? AND rel = 'same_event'",
                        (src_id,),
                    ).fetchall()
                ]
                for child in children:
                    self.conn.execute(
                        "DELETE FROM memory_relations "
                        "WHERE src_id = ? AND dst_id = ? AND rel = 'same_event'",
                        (child, src_id),
                    )
                    if child != root:
                        self.conn.execute(
                            "INSERT OR IGNORE INTO memory_relations"
                            "(src_id, dst_id, rel, created_at, created_by) "
                            "VALUES (?, ?, 'same_event', ?, ?)",
                            (child, root, now, created_by),
                        )
                if children:
                    info["repointed"] = children
                dst_final = root
            else:
                if self._supersedes_reaches(dst_id, src_id):
                    raise ValueError(
                        f"supersedes cycle: {dst_id} already (transitively) "
                        f"supersedes {src_id}"
                    )
                dst_final = dst_id
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO memory_relations"
                "(src_id, dst_id, rel, created_at, created_by) VALUES (?, ?, ?, ?, ?)",
                (src_id, dst_final, rel, now, created_by),
            )
            info["created"] = cur.rowcount > 0
            self.conn.commit()
        return info

    def remove_relation(self, src_id: str, dst_id: str, rel: str) -> bool:
        """Delete exactly one edge. Returns True if a row was removed."""
        with self._lock:
            cur = self.conn.execute(
                "DELETE FROM memory_relations "
                "WHERE src_id = ? AND dst_id = ? AND rel = ?",
                (str(src_id).strip(), str(dst_id).strip(), str(rel).strip()),
            )
            self.conn.commit()
        return cur.rowcount > 0

    def drop_relations(self, memory_id: str, commit: bool = True) -> int:
        """Delete every edge touching *memory_id* (either side)."""
        with self._lock:
            cur = self.conn.execute(
                "DELETE FROM memory_relations WHERE src_id = ? OR dst_id = ?",
                (memory_id, memory_id),
            )
            if commit:
                self.conn.commit()
        return cur.rowcount

    def relations_of(self, memory_id: str) -> dict[str, Any]:
        """Relation summary for one id:
          main               – root id of its same_event group (its own id when
                               it is the main of a non-empty group), None when
                               it is in no group
          same_event_members – every member of that group except the main
          supersedes         – ids this record supersedes (it is newer)
          superseded_by      – ids that supersede this record
        """
        root = self.resolve_main(memory_id)
        members = self._same_event_members(root)
        main: str | None = root if (root != memory_id or members) else None
        with self._lock:
            sup = [
                str(r[0]) for r in self.conn.execute(
                    "SELECT dst_id FROM memory_relations "
                    "WHERE src_id = ? AND rel = 'supersedes' ORDER BY created_at",
                    (memory_id,),
                ).fetchall()
            ]
            sup_by = [
                str(r[0]) for r in self.conn.execute(
                    "SELECT src_id FROM memory_relations "
                    "WHERE dst_id = ? AND rel = 'supersedes' ORDER BY created_at",
                    (memory_id,),
                ).fetchall()
            ]
        return {
            "main": main,
            "same_event_members": members,
            "supersedes": sup,
            "superseded_by": sup_by,
        }

    @staticmethod
    def excluded_ids_sql() -> tuple:
        """(sql, params) selecting ids hidden from ranked breath segments:
        non-main same_event members and superseded records. Splice as
        ``AND id NOT IN (<sql>)``. Pinned rows must be exempted by the caller
        (plan §Q2: pinned is never folded or excluded)."""
        return (RELATION_EXCLUDED_IDS_SQL, ())

    def list_memories(
        self,
        limit: int = 50,
        memory_kind: str = "long_term",
        tier: Optional[str] = None,
        authors: list[str] | None = None,
    ) -> List[MemoryRecord]:
        # digested rows are archived merge-source fragments — they exist for
        # audit/recall_session but should not surface in normal listings.
        sql = "SELECT * FROM memories WHERE memory_kind = ? AND digested = 0"
        params: list[Any] = [memory_kind]
        if tier is not None:
            sql += " AND COALESCE(tier,'') = ?"
            params.append(tier)
        if authors:
            sql += " AND author IN ({})".format(",".join("?" * len(authors)))
            params.extend(authors)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self.conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_record(r) for r in rows]

    def random_memories(self, count: int, memory_kind: str = "long_term") -> List[MemoryRecord]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM memories WHERE memory_kind = ? AND digested = 0 "
                "ORDER BY RANDOM() LIMIT ?",
                (memory_kind, count),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def _keyword_scan(
        self, terms: list[str], memory_kind: str, authors: list[str] | None,
        with_vectors: bool = True, mixed: list[str] | None = None,
        stop: frozenset[str] = frozenset(),
    ) -> dict[str, float]:
        """{memory_id: keyword score 0..1} for every row holding any of `terms`.

        BM25 over the raw text: the rarer a word, the more it weighs, and words
        found in more than KW_COMMON_SHARE of the rows are ignored next to a rarer
        one. A CJK run of three or more characters also matches in part: its
        two-character pieces share the weight of the whole run. Scores are divided
        by the best row or by the weight of the whole query, whichever is larger,
        so a row that matches only a small part of the query stays low.

        `mixed` (see _mixed_words) are extra whole words; one that no row holds
        is ignored, so it never lowers the other scores. Words in `stop` (see
        _stopwords_in) count as common words whatever their share.

        with_vectors=False (nothing else to rank by): common words count too and
        the best row always scores 1, so the search still answers.
        """
        sql = "SELECT id, key, content FROM memories WHERE memory_kind = ? AND digested = 0"
        params: list[Any] = [memory_kind]
        if authors:
            sql += " AND author IN ({})".format(",".join("?" * len(authors)))
            params.extend(authors)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        n = len(rows)
        if not n:
            return {}
        texts = [((r[1] + "\n") * KW_KEY_BOOST + r[2]).lower() for r in rows]
        lengths = np.fromiter((len(t) for t in texts), np.float32, n)
        k1, b = 1.2, 0.75
        norm = k1 * (1.0 - b + b * lengths / float(lengths.mean()))
        common_df = max(n * KW_COMMON_SHARE, 500.0)
        budget = KW_MAX_TERMS

        def _weigh(term: str) -> tuple[float, bool, np.ndarray | None]:
            """(idf, is a common word, BM25 part per row or None if in no row)"""
            nonlocal budget
            budget -= 1
            tf = _term_counts(term, texts)
            df = int(np.count_nonzero(tf))
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            common = df > common_df or term in stop
            return idf, common, (tf * (k1 + 1.0) / (tf + norm) if df else None)

        weighed = [(t, *_weigh(t)) for t in terms[:budget]]
        for word in mixed or []:
            idf, common, part = _weigh(word)
            if part is not None:   # half weight: its pieces are counted above as well
                weighed.append((word, 0.5 * idf, common, part))
        ideal = sum(idf for _, idf, _, _ in weighed)
        # Common words count only when the query has nothing rarer to go by.
        skip_common = with_vectors and not all(common for _, _, common, _ in weighed)
        scores = np.zeros(n, np.float32)
        for term, idf, common, part in weighed:
            if common and skip_common:
                continue
            best = part if part is not None else np.zeros(n, np.float32)
            if len(term) > 2 and not common and all(map(_CJK_RE.match, term)):
                pieces = [
                    _weigh(p)
                    for p in dict.fromkeys(term[i:i + 2] for i in range(len(term) - 1))
                    if budget > 0
                ]
                total = sum(w for w, _, _ in pieces)
                partial = np.zeros(n, np.float32)
                for w, piece_common, piece in pieces:
                    if piece is not None and not (piece_common and skip_common):
                        partial += w / total * piece
                best = np.maximum(best, partial)
            scores += idf * best
        top = max(float(scores.max()), ideal if with_vectors else 0.0)
        return {rows[i][0]: float(scores[i]) / top for i in np.flatnonzero(scores)}

    def _cosines(self, query_embedding: list[float], ids: list[str]) -> dict[str, float]:
        """Cosine similarity of the query to the given rows (rows without a
        vector are left out)."""
        with self._emb_lock:
            matrix, all_ids = self._emb_matrix, self._emb_ids
        q = np.asarray(query_embedding, dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if matrix is None or qn < 1e-9:
            return {}
        wanted = set(ids)
        pos = [i for i, mid in enumerate(all_ids) if mid in wanted]
        sims = matrix[pos] @ (q / qn)
        return {all_ids[i]: float(s) for i, s in zip(pos, sims)}

    def search(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        limit: int = 8,
        memory_kind: str = "long_term",
        authors: list[str] | None = None,
        live_bonus: float = 0.0,
    ) -> List[MemoryRecord]:
        """Hybrid BM25 + vector cosine search with relative-threshold + MMR.

        `authors` (optional) restricts every candidate source to rows whose
        author is in the list; None = no filter (the default everywhere).
        `live_bonus` is added to the score of rows in tier working/watch/core,
        so a live entry beats its own older look-alikes (extmcp_search_memory
        passes SEARCH_LIVE_BONUS; other callers keep 0).

        Pipeline:
          1. Queries with a usable word use _keyword_scan after step 2; the
             rest (a lone letter or digit) use FTS5 BM25 (+ LIKE fallback)
          2. numpy matmul top-k vector hits via _vector_search
          3. Merge, compute relevance_score = vec_w * vec + kw_w * kw
             (+ live_bonus for live tiers)
          4. Apply relative threshold: keep rel >= max(ABS_FLOOR, top_rel * α)
          5. MMR rerank (diversity) on pool of max(limit*MMR_POOL_MULT, 20)
          6. Return top `limit`
        """
        t_total = _time_mod.monotonic()
        timing: Dict[str, float] = {}
        fallback_limit = max(limit * 6, 24)
        tokens = [t.strip() for t in query.replace("\uff0c", " ").replace(",", " ").split() if t.strip()]
        if authors:
            _auth_sql = " AND author IN ({})".format(",".join("?" * len(authors)))
            _auth_params: tuple = tuple(authors)
        else:
            _auth_sql, _auth_params = "", ()

        # ---- 1. Keyword (BM25) ----
        t0 = _time_mod.monotonic()
        keyword_hits: list[MemoryRecord] = []
        terms = _keyword_terms(query, any_script=True)   # empty: FTS; otherwise see step 2b
        if not terms:
            try:
                with self._lock:
                    keyword_rows = self.conn.execute(
                        """
                        SELECT m.*, bm25(memories_fts) AS keyword_score
                        FROM memories_fts
                        JOIN memories m ON m.rowid = memories_fts.rowid
                        WHERE memories_fts MATCH ? AND m.memory_kind = ? AND m.digested = 0
                        """ + _auth_sql.replace("author", "m.author") + """
                        ORDER BY keyword_score LIMIT ?
                        """,
                        (" OR ".join(dict.fromkeys(tokens)) or query, memory_kind,
                         *_auth_params, fallback_limit),
                    ).fetchall()
            except sqlite3.Error:
                keyword_rows = []
                terms = _keyword_terms(query, any_script=True)

            if not keyword_rows and not terms:
                like_clauses: list[str] = []
                params: list[Any] = [memory_kind]
                for token in (tokens or [query])[:8]:
                    like_clauses.append("key LIKE ? OR content LIKE ?")
                    params.extend([f"%{token}%", f"%{token}%"])
                where = " OR ".join(f"({c})" for c in like_clauses)
                params.extend(_auth_params)
                params.append(fallback_limit)
                with self._lock:
                    keyword_rows = self.conn.execute(
                        f"SELECT *, 0.5 AS keyword_score FROM memories WHERE memory_kind = ? AND digested = 0 AND ({where}){_auth_sql} ORDER BY updated_at DESC LIMIT ?",
                        tuple(params),
                    ).fetchall()

            if keyword_rows:
                # sqlite's bm25() is negative and *more negative = more relevant*
                # (that is why the SQL above orders ascending). Taking |bm25| turns
                # it back into a "bigger = better" magnitude, and dividing by the
                # strongest hit puts it on the same 0..1 scale as vector_score so
                # the weighted sum below compares like with like. The LIKE fallback
                # feeds a constant, which flattens to 1.0 for every fallback row —
                # they then rank purely by whatever vector score they carry.
                max_s = max(abs(float(r["keyword_score"])) for r in keyword_rows) or 1.0
                for r in keyword_rows:
                    rec = self._row_to_record(r)
                    rec.keyword_score = min(abs(float(r["keyword_score"])) / max_s, 1.0)
                    keyword_hits.append(rec)
        timing["kw_ms"] = (_time_mod.monotonic() - t0) * 1000

        # ---- 2. Vector (numpy matmul via _vector_search) ----
        t0 = _time_mod.monotonic()
        vector_hits: list[MemoryRecord] = []
        if query_embedding:
            top_k = max(limit * MMR_POOL_MULT, 20)
            if authors:
                # The vector index is author-blind; widen the net so the SQL
                # filter below still has enough survivors to rank.
                top_k = min(max(top_k * 10, 400), 2000)
            id_scores = self._vector_search(query_embedding, top_k=top_k)
            if id_scores:
                id_to_score = {mid: score for mid, score in id_scores}
                placeholders = ",".join("?" * len(id_to_score))
                with self._lock:
                    rows = self.conn.execute(
                        f"SELECT * FROM memories WHERE id IN ({placeholders}) AND memory_kind = ?{_auth_sql}",
                        (*id_to_score.keys(), memory_kind, *_auth_params),
                    ).fetchall()
                for r in rows:
                    s = id_to_score.get(r["id"], 0.0)
                    if s > 0.0:
                        rec = self._row_to_record(r)
                        rec.vector_score = s
                        vector_hits.append(rec)
                vector_hits.sort(key=lambda x: x.vector_score, reverse=True)
        timing["vec_ms"] = (_time_mod.monotonic() - t0) * 1000

        # ---- 2b. Keyword scan (every query with a usable word) ----
        if terms:
            t0 = _time_mod.monotonic()
            kw_scores = self._keyword_scan(terms, memory_kind, authors,
                                           with_vectors=bool(vector_hits),
                                           mixed=_mixed_words(query),
                                           stop=_stopwords_in(query))
            for rec in vector_hits:
                rec.keyword_score = kw_scores.get(rec.id, 0.0)
            best = sorted(kw_scores, key=lambda m: kw_scores[m], reverse=True)[:fallback_limit]
            # Real similarity for keyword hits outside the vector shortlist;
            # without it they could never rank.
            cos = self._cosines(query_embedding, best) if query_embedding else {}
            with self._lock:
                rows = self.conn.execute(
                    f"SELECT * FROM memories WHERE id IN ({','.join('?' * len(best))})", best
                ).fetchall()
            for r in rows:
                rec = self._row_to_record(r)
                rec.keyword_score = kw_scores[rec.id]
                rec.vector_score = max(cos.get(rec.id, 0.0), 0.0)
                keyword_hits.append(rec)
            timing["kw_ms"] = (_time_mod.monotonic() - t0) * 1000

        # ---- 3. Merge + relevance ----
        t0 = _time_mod.monotonic()
        merged: dict[str, MemoryRecord] = {}
        for rec in keyword_hits:
            merged[rec.id] = rec
        for rec in vector_hits:
            if rec.id in merged:
                merged[rec.id].vector_score = max(merged[rec.id].vector_score, rec.vector_score)
            else:
                merged[rec.id] = rec
        items = list(merged.values())
        for rec in items:
            rec.final_score = self.vector_weight * rec.vector_score + self.keyword_weight * rec.keyword_score
            if live_bonus and rec.tier in SEARCH_UNFOLDED_TIERS:
                rec.final_score += live_bonus
        items.sort(key=lambda x: x.final_score, reverse=True)
        timing["merge_ms"] = (_time_mod.monotonic() - t0) * 1000

        # ---- 4. Relative threshold (pre-MMR, so basis is untouched) ----
        before_thr = len(items)
        if items:
            threshold = max(SEARCH_ABS_FLOOR, items[0].final_score * SEARCH_ALPHA)
            items = [r for r in items if r.final_score >= threshold]
        timing["threshold_pruned"] = before_thr - len(items)

        # ---- 5. MMR rerank on expanded pool ----
        t0 = _time_mod.monotonic()
        pool = items[: max(limit * MMR_POOL_MULT, 20)]
        if len(pool) >= MMR_MIN_CANDIDATES:
            pool = self._mmr_rerank(pool, limit)
        final = pool[:limit]
        timing["mmr_ms"] = (_time_mod.monotonic() - t0) * 1000

        timing["total_ms"] = (_time_mod.monotonic() - t_total) * 1000
        sys.stderr.write(
            f"[search] query={query!r:.40s} "
            f"kw={len(keyword_hits)} vec={len(vector_hits)} "
            f"before_thr={before_thr} pruned={int(timing['threshold_pruned'])} "
            f"returned={len(final)} idx_v{self._emb_version} "
            f"kw={timing['kw_ms']:.1f}ms vec={timing['vec_ms']:.1f}ms "
            f"merge={timing['merge_ms']:.1f}ms mmr={timing['mmr_ms']:.1f}ms "
            f"total={timing['total_ms']:.1f}ms\n"
        )
        sys.stderr.flush()
        return final

    def _mmr_rerank(self, items: List[MemoryRecord], limit: int) -> List[MemoryRecord]:
        """MMR diversity rerank. Uses the embedding cache matrix for cosine.

        score(c) = λ · relevance(c) - (1-λ) · max(cos(c, selected), 0)

        Records without embedding fall back to pure relevance (lambda * score).
        Redundancy cos is clamped to non-negative so diagonal-opposite vectors
        don't get a "diversity bonus".
        """
        if len(items) <= 1:
            return items
        with self._emb_lock:
            matrix = self._emb_matrix
            ids_to_idx = {mid: i for i, mid in enumerate(self._emb_ids)} if matrix is not None else {}

        # Map each item to its row in the matrix (may be None for keyword-only hits)
        emb_idx: Dict[str, Optional[int]] = {r.id: ids_to_idx.get(r.id) for r in items}

        selected: List[MemoryRecord] = []
        candidates = list(items)
        while candidates and len(selected) < limit:
            best_i = 0
            best_score = -1e9
            # Pre-fetch selected embedding rows once per outer loop
            sel_rows = [emb_idx[s.id] for s in selected if emb_idx[s.id] is not None]
            sel_matrix = matrix[sel_rows] if (matrix is not None and sel_rows) else None
            for i, c in enumerate(candidates):
                c_idx = emb_idx[c.id]
                if c_idx is None or sel_matrix is None or len(sel_rows) == 0:
                    # No usable embedding pair: degrade to relevance only
                    score = MMR_LAMBDA * c.final_score
                else:
                    sims = sel_matrix @ matrix[c_idx]   # (k,)
                    max_sim = float(sims.max()) if sims.size else 0.0
                    if max_sim < 0.0:
                        max_sim = 0.0
                    score = MMR_LAMBDA * c.final_score - (1.0 - MMR_LAMBDA) * max_sim
                if score > best_score:
                    best_score = score
                    best_i = i
            selected.append(candidates.pop(best_i))
        return selected

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        keys = row.keys()

        def _get(k, default):
            return row[k] if k in keys else default

        return MemoryRecord(
            id=row["id"],
            key=row["key"],
            content=row["content"],
            memory_kind=str(_get("memory_kind", "long_term") or "long_term"),
            category=row["category"],
            importance=float(row["importance"]),
            session_id=str(_get("session_id", "") or ""),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            valence=float(_get("valence", 0.5) or 0.5),
            arousal=float(_get("arousal", 0.3) or 0.3),
            pinned=bool(int(_get("pinned", 0) or 0)),
            resolved=bool(int(_get("resolved", 0) or 0)),
            digested=bool(int(_get("digested", 0) or 0)),
            activation_count=float(_get("activation_count", 1.0) or 1.0),
            last_active=str(_get("last_active", "") or ""),
            tier=str(_get("tier", "") or ""),
            tier_until=str(_get("tier_until", "") or ""),
            next_due=str(_get("next_due", "") or ""),
            author=str(_get("author", "") or ""),
        )


# ---------------------------------------------------------------------------
# MCP stdio transport
# ---------------------------------------------------------------------------

def _read_message(stream) -> Optional[Dict[str, Any]]:
    """Read one JSON-RPC message with Content-Length framing from *stream*."""
    headers: dict[str, str] = {}
    while True:
        line = stream.readline()
        if not line:
            return None
        line_str = line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line_str == "":
            break
        if ":" in line_str:
            k, v = line_str.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    length = int(headers.get("content-length", "0"))
    if length <= 0:
        return None
    body = stream.read(length)
    return json.loads(body.decode("utf-8", errors="replace"))


def _write_message(msg: Dict[str, Any]) -> None:
    body = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    sys.stdout.buffer.write(header + body)
    sys.stdout.buffer.flush()


def _response(request_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


# ---------------------------------------------------------------------------
# Conversation import helpers (shared by web /import endpoint)
# ---------------------------------------------------------------------------

_IMPORT_EXTRACT_TMPL = (
    "Extract 1-3 entries worth remembering from the conversation excerpt below.\n"
    "\n"
    "**Important: prefer continuous narrative, avoid fragmentation**\n"
    "- **Merge** the details around one topic or event **into a single content**, keeping the "
    "order of events, cause and effect, and emotional shifts.\n"
    "- Better few and complete than split into isolated facts.\n"
    "- Bad example (forbidden): three entries, \"went out\", \"got in the car\", "
    "\"arrived at the library\".\n"
    "- Good example (recommended): one full narrative, \"Went out today and took a car to the "
    "library, discussing X on the way\".\n"
    "- content may be long (several hundred characters is fine); completeness comes before "
    "brevity.\n"
    "- Split into several entries only when the topics are truly **unrelated** (for example, "
    "the same conversation covers both a date and work).\n"
    "\n"
    "Write key and content in the language of the excerpt; do not translate (a Chinese "
    "conversation gives Chinese entries).\n"
    "\n"
    "Each entry has:\n"
    "- key: short title (at most 20 characters)\n"
    "- content: the full narrative (may span several turns)\n"
    "- category: one of preference / promise / event / anniversary / emotion / habit / "
    "boundary / other\n"
    "- importance: 0.0~1.0\n"
    "\n"
    "If nothing in this excerpt is worth remembering, return an empty array [].\n"
    "Output a pure JSON array only, with no explanation and no markdown code block:\n"
    '[{{"key":"...","content":"...","category":"...","importance":0.7}}]\n'
    "\n"
    "Conversation excerpt:\n{chunk}"
)

# ---------------------------------------------------------------------------
# Import task registry (background processing for large/Claude-official files)
# ---------------------------------------------------------------------------

_IMPORT_TASKS: Dict[str, Dict[str, Any]] = {}
_IMPORT_TASKS_LOCK = threading.Lock()
_IMPORT_EMBED_QUEUE: "queue.Queue" = queue.Queue()
_IMPORT_EMBED_STARTED = False
_IMPORT_EMBED_LOCK = threading.Lock()
_IMPORT_EMBED_WORKERS = 2


def _ensure_embed_pool(store: "MemoryStore") -> None:
    """Lazy-start a small worker pool that updates embeddings for inserted memories."""
    global _IMPORT_EMBED_STARTED
    with _IMPORT_EMBED_LOCK:
        if _IMPORT_EMBED_STARTED:
            return
        _IMPORT_EMBED_STARTED = True

    def _worker() -> None:
        while True:
            item = _IMPORT_EMBED_QUEUE.get()
            try:
                if item is None:
                    continue
                mid, content = item
                emb = _call_ollama_embedding(content)
                if emb:
                    with store._lock:
                        store.conn.execute(
                            "UPDATE memories SET embedding=? WHERE id=?",
                            (_pack_embedding(emb), mid),
                        )
                        store.conn.commit()
                    store._mark_emb_dirty()
            except Exception as exc:
                sys.stderr.write(f"[memory-mcp] embed worker error: {exc}\n")
            finally:
                _IMPORT_EMBED_QUEUE.task_done()

    for _ in range(_IMPORT_EMBED_WORKERS):
        threading.Thread(target=_worker, daemon=True).start()


def _process_conversations(
    store: "MemoryStore",
    items: Iterable[Dict[str, Any]],
    *,
    task: Optional[Dict[str, Any]] = None,
    session_prefix: str = "import",
) -> Dict[str, Any]:
    """Iterate conversation dicts, chunk per-conversation, extract memories via LLM.

    If *task* is given, mutate task fields under the registry lock for live progress.
    Returns final stats dict.
    """
    _ensure_embed_pool(store)

    created = 0
    skipped = 0
    processed = 0
    errors: List[str] = []

    for raw_idx, item in enumerate(items):
        # _bi_conv_to_text returns (title, text, original_ts) — the third item was
        # added on the batch_import side and this unpack was never widened, so the
        # per-conversation path raised ValueError on its very first conversation.
        # original_ts stays unused here (upsert_memory has no created_at override).
        title, text, _original_ts = _bi_conv_to_text(item)
        label = (title or f"untitled #{raw_idx}")[:60]

        if not text.strip():
            skipped += 1
            processed += 1
            if task is not None:
                with _IMPORT_TASKS_LOCK:
                    task["processed"] = processed
                    task["skipped"] = skipped
                    task["last_title"] = label + " (skipped: empty)"
            continue

        chunks = _chunk_conversation(text)
        session_id = f"{session_prefix}_{raw_idx}"
        conv_created = 0

        for chunk in chunks:
            try:
                raw = _call_import_llm(_IMPORT_EXTRACT_TMPL.format(chunk=chunk))
                ext_items = _parse_json_list(raw)
            except Exception as exc:
                errors.append(f"#{raw_idx} chunk: {exc}")
                continue
            for it in ext_items[:5]:
                if not isinstance(it, dict):
                    continue
                item_content = str(it.get("content", "")).strip()
                if not item_content:
                    continue
                mid = (
                    f"mem_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
                    f"_{random.randint(1000, 9999)}"
                )
                store.upsert_memory(
                    memory_id=mid,
                    key=str(it.get("key", ""))[:60] or "untitled",
                    content=item_content,
                    category=str(it.get("category", "other")),
                    importance=max(0.0, min(1.0, float(it.get("importance", 0.5)))),
                    session_id=session_id,
                )
                _IMPORT_EMBED_QUEUE.put((mid, item_content))
                conv_created += 1

        created += conv_created
        processed += 1
        if task is not None:
            with _IMPORT_TASKS_LOCK:
                task["processed"] = processed
                task["created"] = created
                task["errors"] = errors[-20:]
                task["last_title"] = f"{label} → {conv_created} 条"

    return {
        "processed": processed,
        "skipped": skipped,
        "created": created,
        "errors": errors,
    }


def _start_import_task(store: "MemoryStore", path: Path) -> Dict[str, Any]:
    """Load *path*, register a task, kick off background processing. Returns task snapshot."""
    task_id = f"task_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{random.randint(100, 999)}"
    task: Dict[str, Any] = {
        "id": task_id,
        "path": str(path),
        "format": "loading",
        "total": 0,
        "processed": 0,
        "skipped": 0,
        "created": 0,
        "errors": [],
        "last_title": "",
        "done": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": "",
    }
    with _IMPORT_TASKS_LOCK:
        _IMPORT_TASKS[task_id] = task

    def _runner() -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            fmt = _bi_detect_format(data)
            total = _bi_quick_count(data)
            with _IMPORT_TASKS_LOCK:
                task["format"] = fmt
                task["total"] = total
            sys.stderr.write(
                f"[memory-mcp] import task {task_id}: format={fmt} total={total}\n"
            )
            sys.stderr.flush()

            _process_conversations(
                store,
                _bi_raw_items(data),
                task=task,
                session_prefix=f"import_{path.stem}",
            )
        except Exception as exc:
            with _IMPORT_TASKS_LOCK:
                task["errors"].append(f"fatal: {exc}")
        finally:
            with _IMPORT_TASKS_LOCK:
                task["done"] = True
                task["finished_at"] = datetime.now(timezone.utc).isoformat()
            sys.stderr.write(
                f"[memory-mcp] import task {task_id} done: created={task['created']}\n"
            )
            sys.stderr.flush()

    threading.Thread(target=_runner, daemon=True).start()
    return task


def _start_admin_task(
    store: "MemoryStore",
    kind: str,
    runner_fn,
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Generic launcher for reindex / consolidate. Registers a task in
    _IMPORT_TASKS (reused — the front-end polls /import/status for any task),
    kicks off a background thread, returns the initial task snapshot.
    """
    task_id = f"task_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{random.randint(100, 999)}"
    task: Dict[str, Any] = {
        "id": task_id,
        "kind": kind,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": "",
        "done": False,
        "stage": "starting",
        "processed": 0,
        "total": 0,
        "errors": [],
    }
    with _IMPORT_TASKS_LOCK:
        _IMPORT_TASKS[task_id] = task

    def progress_cb(state: Dict[str, Any]) -> None:
        with _IMPORT_TASKS_LOCK:
            # Overlay state onto the task dict — kind-specific fields land here too.
            for k, v in state.items():
                task[k] = v

    def _runner() -> None:
        try:
            runner_fn(progress_cb=progress_cb, **kwargs)
            # reindex creates new embeddings; consolidate creates new records
            # (with empty embedding but still db rows) — either way, invalidate.
            store._mark_emb_dirty()
        except Exception as exc:
            with _IMPORT_TASKS_LOCK:
                task["errors"].append(f"fatal: {exc}")
                task["stage"] = "error"
            sys.stderr.write(f"[memory-mcp] admin task {task_id} ({kind}) fatal: {exc}\n")
            sys.stderr.flush()
        finally:
            with _IMPORT_TASKS_LOCK:
                task["done"] = True
                task["finished_at"] = datetime.now(timezone.utc).isoformat()
            sys.stderr.write(f"[memory-mcp] admin task {task_id} ({kind}) finished\n")
            sys.stderr.flush()

    threading.Thread(target=_runner, daemon=True).start()
    return task


_IMPORT_HTML = """\
<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Memory Import</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#f5f5f5;--fg:#1a1a1a;--sub:#666;
  --card-bg:#fff;--card-border:#ddd;
  --drop-border:#bbb;--drop-hover-border:#555;--drop-hover-bg:#efefef;
  --label:#555;--label-b:#111;--formats:#999;
  --prog-bg:#e0e0e0;--prog-a:#888;--prog-b:#333;
  --log-bg:#f9f9f9;--log-border:#ddd;
  --ok:#333;--err:#000;--info:#888;--warn:#555;
  --res-bg:#fff;--res-border:#ccc;--res-h:#222;--res-p:#444;--num:#000;
  --ebox-bg:#fff;--ebox-border:#ccc;--ebox-h:#222;--ebox-p:#555;
}
@media(prefers-color-scheme:dark){
  :root{
    --bg:#111;--fg:#e0e0e0;--sub:#888;
    --card-bg:#1a1a1a;--card-border:#333;
    --drop-border:#444;--drop-hover-border:#888;--drop-hover-bg:#222;
    --label:#aaa;--label-b:#e0e0e0;--formats:#666;
    --prog-bg:#2a2a2a;--prog-a:#555;--prog-b:#aaa;
    --log-bg:#0d0d0d;--log-border:#2a2a2a;
    --ok:#c8c8c8;--err:#fff;--info:#777;--warn:#aaa;
    --res-bg:#1a1a1a;--res-border:#333;--res-h:#e0e0e0;--res-p:#b0b0b0;--num:#fff;
    --ebox-bg:#1a1a1a;--ebox-border:#444;--ebox-h:#e0e0e0;--ebox-p:#aaa;
  }
}
body{background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,sans-serif;min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:48px 20px}
h1{color:var(--fg);font-size:28px;margin-bottom:6px}
.sub{color:var(--sub);font-size:14px;margin-bottom:40px}
.card{background:var(--card-bg);border:1px solid var(--card-border);border-radius:14px;padding:32px;width:100%;max-width:580px}
.drop-zone{border:2px dashed var(--drop-border);border-radius:10px;padding:52px 32px;text-align:center;cursor:pointer;transition:all .2s;position:relative}
.drop-zone:hover,.drop-zone.over{border-style:solid;border-color:var(--drop-hover-border);background:var(--drop-hover-bg)}
.drop-zone input{position:absolute;inset:0;opacity:0;cursor:pointer}
.drop-label{color:var(--label);font-size:15px;line-height:1.7}
.drop-label b{color:var(--label-b)}
.formats{color:var(--formats);font-size:12px;margin-top:6px}
#statusSection{margin-top:28px;display:none}
.prog-bar{background:var(--prog-bg);border-radius:6px;height:5px;overflow:hidden;margin-bottom:16px}
.prog-fill{height:100%;background:linear-gradient(90deg,var(--prog-a),var(--prog-b));width:0%;transition:width .4s ease}
.log{background:var(--log-bg);border-radius:8px;padding:14px 16px;font-family:monospace;font-size:13px;line-height:1.8;max-height:260px;overflow-y:auto;border:1px solid var(--log-border)}
.ok{color:var(--ok)}.err{color:var(--err);font-weight:600}.info{color:var(--info)}.warn{color:var(--warn)}
.result-box{margin-top:16px;background:var(--res-bg);border:1px solid var(--res-border);border-radius:8px;padding:16px}
.result-box h3{color:var(--res-h);margin-bottom:10px;font-size:16px}
.result-box p{color:var(--res-p);font-size:14px;line-height:2}
.num{color:var(--num);font-weight:600;font-size:16px}
.err-box{background:var(--ebox-bg);border:1px solid var(--ebox-border);border-radius:8px;padding:16px;margin-top:16px}
.err-box h3{color:var(--ebox-h);margin-bottom:8px}
.err-box p{color:var(--ebox-p);font-size:13px;line-height:1.8}
</style>
</head>
<body>
<h1>Memory Admin</h1>
<p class="sub">导入 · 维护 · 监控</p>

<div class="card" style="margin-bottom:18px;padding:18px 22px">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:18px;flex-wrap:wrap">
    <div id="statsBlock" style="font-family:monospace;font-size:13px;line-height:1.8;color:var(--label)">loading…</div>
    <div style="font-size:12px;color:var(--formats)">每 5s 刷新</div>
  </div>
  <div id="modelLine" style="margin-top:10px;font-family:monospace;font-size:12px;color:var(--formats)">模型: 读取中…</div>
</div>

<div class="card">
  <h2 style="font-size:16px;margin-bottom:14px;color:var(--fg)">导入对话</h2>
  <div class="drop-zone" id="dropZone">
    <input type="file" id="fileInput" accept=".json,.md,.txt">
    <div class="drop-label">
      <b>拖拽小文件到此处</b>，或点击选择
      <div class="formats">≤ 30 MB · .json / .md / .txt</div>
    </div>
  </div>
  <div style="margin-top:18px;display:flex;align-items:center;gap:10px">
    <span style="color:var(--sub);font-size:12px">大文件用本机路径</span>
    <span style="flex:1;height:1px;background:var(--card-border)"></span>
  </div>
  <div style="margin-top:14px">
    <input id="pathInput" type="text" placeholder='C:\\path\\to\\conversations.json'
      style="width:100%;padding:11px 12px;border:1px solid var(--card-border);border-radius:8px;background:var(--card-bg);color:var(--fg);font-family:monospace;font-size:13px">
    <div style="margin-top:8px;display:flex;gap:8px;align-items:center">
      <button id="pathSubmit" style="padding:9px 18px;border:1px solid var(--label-b);border-radius:8px;background:var(--card-bg);color:var(--fg);cursor:pointer;font-size:13px">服务器读取并导入</button>
      <span style="color:var(--formats);font-size:12px">支持 Claude 官方导出 / 插件导出 / ChatGPT mapping</span>
    </div>
  </div>
  <div style="margin-top:22px;display:flex;align-items:center;gap:10px">
    <span style="color:var(--sub);font-size:12px">维护操作</span>
    <span style="flex:1;height:1px;background:var(--card-border)"></span>
  </div>
  <div style="margin-top:14px;display:flex;gap:10px;flex-wrap:wrap">
    <button id="btnReindex" style="padding:11px 18px;border:1px solid var(--card-border);border-radius:8px;background:var(--card-bg);color:var(--fg);cursor:pointer;font-size:13px">补齐 Embedding</button>
    <button id="btnConsolidate" style="padding:11px 18px;border:1px solid var(--card-border);border-radius:8px;background:var(--card-bg);color:var(--fg);cursor:pointer;font-size:13px">合并 Session</button>
    <button id="btnPrune" style="padding:11px 18px;border:1px solid var(--card-border);border-radius:8px;background:var(--card-bg);color:var(--fg);cursor:pointer;font-size:13px">清理过期归档</button>
    <span id="consolidateHint" style="color:var(--formats);font-size:12px;align-self:center"></span>
  </div>
  <div id="statusSection">
    <div class="prog-bar"><div class="prog-fill" id="progFill"></div></div>
    <div id="statusLine" style="font-family:monospace;font-size:13px;color:var(--label);margin-bottom:10px"></div>
    <div class="log" id="log"></div>
    <div id="resultArea"></div>
  </div>
</div>
<script>
const dz=document.getElementById('dropZone'),fi=document.getElementById('fileInput');
const ss=document.getElementById('statusSection'),logEl=document.getElementById('log');
const pf=document.getElementById('progFill'),ra=document.getElementById('resultArea');
const pathIn=document.getElementById('pathInput'),pathBtn=document.getElementById('pathSubmit');
const stLine=document.getElementById('statusLine');
const statsBlock=document.getElementById('statsBlock');
const modelLine=document.getElementById('modelLine');
const btnReindex=document.getElementById('btnReindex'),btnConsolidate=document.getElementById('btnConsolidate'),btnPrune=document.getElementById('btnPrune');
const consolidateHint=document.getElementById('consolidateHint');
const SIZE_LIMIT=30*1024*1024;
// which backend the merge would use: 'cloud' | 'local' | 'none' (updated每次 refreshStats)
let mergeMode='none';

async function refreshStats(){
  try{
    const r=await fetch('/stats');const s=await r.json();
    const cov=(s.embedding_coverage*100).toFixed(1);
    const activeLine=s.active_tasks.length
      ? s.active_tasks.map(t=>`${t.kind} ${t.processed}/${t.total||'?'}`).join(' · ')
      : '空闲';
    statsBlock.innerHTML=
      `记忆总数: <b>${s.long_term_count}</b> · `+
      `embedding: <b>${s.with_embedding}</b> (${cov}%) · `+
      `缺 embedding: <b>${s.missing_embedding}</b><br>`+
      `未合并 session (≥5 条): <b>${s.unconsolidated_sessions_over_5}</b> · `+
      `pinned: <b>${s.pinned_count}</b><br>`+
      `归档碎片: <b>${s.digested_total}</b> (其中 <b>${s.digested_stale}</b> 条超 ${s.prune_days} 天可清理)<br>`+
      `活跃任务: ${activeLine}`;
    btnReindex.disabled=s.missing_embedding===0;
    btnReindex.style.opacity=btnReindex.disabled?'0.4':'1';
    btnPrune.disabled=s.digested_stale===0;
    btnPrune.style.opacity=btnPrune.disabled?'0.4':'1';
    btnPrune.textContent=s.digested_stale>0
      ? `清理过期归档 (${s.digested_stale})`
      : '清理过期归档';
    modelLine.textContent=
      `提取: ${s.import_provider||'?'} / ${s.import_model||'?'}`+
      `  ｜  合并: ${s.consolidate_backend||'?'} / ${s.consolidate_model||'?'}`;
    const mergeReady=(s.consolidate_ready!==undefined)?s.consolidate_ready:s.analysis_ready;
    mergeMode = !mergeReady ? 'none'
      : ((s.openrouter_key_present && s.consolidate_backend!=='ollama') ? 'cloud' : 'local');
    if(mergeMode==='none'){
      // 没有任何解析通道：云端 key 不在，本地 ollama 也不可达
      btnConsolidate.disabled=true;btnConsolidate.style.opacity='0.4';
      consolidateHint.textContent='未配置云端解析通道（.env 里配 OPENROUTER_API_KEY，或启动本地 Ollama）';
    }else if(s.unconsolidated_sessions_over_5===0){
      btnConsolidate.disabled=true;btnConsolidate.style.opacity='0.4';
      consolidateHint.textContent='没有待合并的 session';
    }else{
      // 有通道且有待合并 session：放行。走本地小模型时挂 Sol 的风险提示。
      btnConsolidate.disabled=false;btnConsolidate.style.opacity='1';
      consolidateHint.textContent = mergeMode==='local'
        ? '风险提示：规模较小的小模型合并质量较差，推荐使用更大质量更高的模型保证合并质量，推荐使用云端模型，或者让本记忆库的模型自行获取 session 合并'
        : '';
    }
  }catch(e){
    statsBlock.textContent='stats 加载失败: '+e.message;
  }
}
refreshStats();setInterval(refreshStats,5000);
dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('over')});
dz.addEventListener('dragleave',()=>dz.classList.remove('over'));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('over');if(e.dataTransfer.files[0])run(e.dataTransfer.files[0])});
fi.addEventListener('change',e=>{if(e.target.files[0])run(e.target.files[0])});
pathBtn.addEventListener('click',()=>{const p=pathIn.value.trim().replace(/^["']|["']$/g,'');if(p)runPath(p)});
pathIn.addEventListener('keydown',e=>{if(e.key==='Enter')pathBtn.click()});
function addLog(msg,cls){const d=document.createElement('div');d.className=cls||'info';d.textContent=msg;logEl.appendChild(d);logEl.scrollTop=logEl.scrollHeight}
function setP(p){pf.style.width=p+'%'}
function setStatus(s){stLine.textContent=s}
function resetUI(){ss.style.display='block';logEl.innerHTML='';ra.innerHTML='';stLine.textContent='';setP(0)}
async function run(file){
  resetUI();setP(5);
  const sizeMB=(file.size/1024/1024).toFixed(1);
  addLog(file.name+' ('+sizeMB+' MB)');
  if(file.size>SIZE_LIMIT){
    addLog('文件超过 30 MB，浏览器读不动。','err');
    addLog('请把绝对路径粘到下方输入框，由服务器直接读取处理。','warn');
    pathIn.value=file.name;pathIn.focus();
    setP(0);return;
  }
  let text;
  try{
    text=await new Promise((res,rej)=>{const r=new FileReader();r.onload=e=>res(e.target.result);r.onerror=rej;r.readAsText(file,'utf-8')});
  }catch(e){addLog('读取失败: '+e.message,'err');return}
  addLog('读取完成，'+text.length+' 字符');setP(15);
  addLog('发送至服务器处理，请耐心等待…','warn');
  try{
    const resp=await fetch('/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({content:text,filename:file.name})});
    const data=await resp.json();
    if(data.async){await pollTask(data.task_id);return}
    setP(100);renderSync(data);
  }catch(e){setP(0);addLog('请求失败: '+e.message,'err')}
}
async function startAdminTask(kind, body){
  resetUI();setP(3);
  addLog('启动 '+kind+' 任务…');
  try{
    const resp=await fetch('/admin/'+kind,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
    const data=await resp.json();
    if(!data.ok){addLog('启动失败: '+(data.error||'未知'),'err');return}
    addLog('任务 '+data.task_id+' 启动','ok');
    await pollAdminTask(data.task_id,kind);
    refreshStats();
  }catch(e){addLog('请求失败: '+e.message,'err')}
}
async function pollAdminTask(taskId,kind){
  while(true){
    await new Promise(r=>setTimeout(r,2000));
    let s;
    try{const r=await fetch('/import/status?task_id='+encodeURIComponent(taskId));s=await r.json()}
    catch(e){addLog('状态查询失败: '+e.message,'err');continue}
    if(s.error){addLog('任务错误: '+s.error,'err');return}
    const tot=Math.max(1,s.total||1);
    const proc=s.processed||0;
    setP(Math.round(100*proc/tot));
    const bits=['['+proc+'/'+(s.total||0)+']'];
    if(s.success!=null)bits.push('ok='+s.success);
    if(s.failed)bits.push('fail='+s.failed);
    if(s.skipped)bits.push('skip='+s.skipped);
    if(s.records_out!=null)bits.push('records='+s.records_out);
    if(s.rate_per_s)bits.push(s.rate_per_s.toFixed(2)+'/s');
    if(s.eta_min)bits.push('ETA '+s.eta_min.toFixed(1)+'min');
    setStatus(bits.join(' · '));
    if(s.done){
      setP(100);
      const tag=s.aborted?'任务中止':'任务完成';
      addLog(tag,s.aborted?'err':'ok');
      const extra=kind==='consolidate' && s.records_out
        ? '<br><span style="color:var(--sub);font-size:12px">提示：新合并记忆 embedding 留空，可以再跑一次「补齐 Embedding」</span>'
        : '';
      ra.innerHTML='<div class="result-box"><h3>'+tag+'</h3><p>'+
        '处理：<span class="num">'+(s.processed||0)+'</span><br>'+
        '成功：<span class="num">'+(s.success||0)+'</span> · 失败：<span class="num">'+(s.failed||0)+'</span>'+
        (s.records_out!=null?'<br>新建记忆：<span class="num">'+s.records_out+'</span>':'')+
        (s.aborted_reason?'<br><span style="color:#ef4444">'+s.aborted_reason+'</span>':'')+
        extra+
      '</p></div>';
      return;
    }
  }
}
btnReindex.addEventListener('click',()=>{
  if(!confirm('启动 embedding 补齐任务？会占用 ollama/__EMBED_MODEL__。')) return;
  startAdminTask('reindex',{workers:4,batch:50});
});
btnPrune.addEventListener('click',async()=>{
  const days=prompt('删除超过多少天没被提及的归档碎片？(默认 90)','90');
  if(days===null)return;
  const n=parseInt(days)||90;
  if(!confirm('这是永久删除 (DELETE)，不可逆。确认清理超过 '+n+' 天的归档碎片？')) return;
  resetUI();setP(50);addLog('调用 /admin/prune days='+n);
  try{
    const r=await fetch('/admin/prune',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({days:n})});
    const d=await r.json();
    setP(100);
    if(d.ok){addLog('已删除 '+d.deleted+' 条','ok');refreshStats()}
    else{addLog('错误: '+(d.error||JSON.stringify(d)),'err')}
  }catch(e){addLog('请求失败: '+e.message,'err')}
});
btnConsolidate.addEventListener('click',()=>{
  const maxFrag=prompt('只合并碎片数 ≤ N 的 session（留空=全部；建议第一次填 49 先跑短中 session）：','49');
  if(maxFrag===null)return;
  const n=parseInt(maxFrag)||0;
  // 成本提示按实际后端渲染：本地 ollama 不花钱，云端才报 $。
  const msg = mergeMode==='local'
    ? '启动 session 合并任务？将用本地 Ollama 模型（无云端费用；小模型合并质量偏低）。确定？'
    : '启动 session 合并任务？将调用 OpenRouter（Gemini 3.1 Flash Lite），预计成本 $1-6。';
  if(!confirm(msg)) return;
  startAdminTask('consolidate',{min_fragments:5,max_fragments:n,workers:2});
});

async function runPath(path){
  resetUI();setP(3);
  addLog('提交服务器路径: '+path);
  setStatus('启动后台任务…');
  try{
    const resp=await fetch('/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:path})});
    const data=await resp.json();
    if(!data.ok){addLog('错误: '+(data.error||'未知'),'err');return}
    if(data.async){await pollTask(data.task_id);return}
    setP(100);renderSync(data);
  }catch(e){addLog('请求失败: '+e.message,'err')}
}
async function pollTask(taskId){
  addLog('后台任务 '+taskId+' 启动','ok');
  let lastProcessed=-1;
  while(true){
    await new Promise(r=>setTimeout(r,2500));
    let s;
    try{const r=await fetch('/import/status?task_id='+encodeURIComponent(taskId));s=await r.json()}
    catch(e){addLog('状态查询失败: '+e.message,'err');continue}
    if(s.error){addLog('任务错误: '+s.error,'err');return}
    const tot=Math.max(1,s.total||1);
    setP(Math.round(100*s.processed/tot));
    setStatus('['+s.processed+'/'+s.total+' 对话] 创建记忆 '+s.created+' · 跳过 '+s.skipped+' · 错误 '+(s.errors||[]).length+(s.last_title?' · '+s.last_title:''));
    if(s.processed!==lastProcessed){lastProcessed=s.processed}
    if(s.done){
      setP(100);
      addLog('LLM 提取完成，切换到 embedding 阶段','ok');
      ra.innerHTML='<div class="result-box"><h3>提取完成</h3><p>格式：<span class="num">'+s.format+'</span><br>对话数：<span class="num">'+s.total+'</span><br>创建记忆：<span class="num">'+s.created+'</span><br>跳过空对话：<span class="num">'+s.skipped+'</span><br>错误：<span class="num">'+(s.errors||[]).length+'</span></p></div>';
      await pollEmbedStatus();
      return;
    }
  }
}
async function pollEmbedStatus(){
  let maxPending=0;
  let stableZeroCount=0;
  while(true){
    await new Promise(r=>setTimeout(r,2500));
    let s;
    try{const r=await fetch('/import/embed_status');s=await r.json()}
    catch(e){addLog('embed status 查询失败: '+e.message,'err');continue}
    const pending=s.pending|0;
    if(pending>maxPending) maxPending=pending;
    const done=Math.max(0,maxPending-pending);
    const pct=maxPending>0?Math.round(100*done/maxPending):100;
    setP(pct);
    if(maxPending===0){
      setStatus('embedding 队列已空，无待处理');
    }else{
      setStatus('Embedding 后台生成中：'+done+' / '+maxPending+'（剩余 '+pending+'）');
    }
    if(pending===0){
      stableZeroCount++;
      // 连续两次为 0 才确认完成（避免瞬时空 queue 但还有 task 没塞完）
      if(stableZeroCount>=2){
        addLog('全部 embedding 已生成 ✓','ok');
        setStatus('全部完成');
        return;
      }
    }else{
      stableZeroCount=0;
    }
  }
}
function renderSync(data){
  if(!data.ok){
    addLog('服务器返回错误: '+(data.error||JSON.stringify(data)),'err');
    ra.innerHTML='<div class="err-box"><h3>处理失败</h3><p>'+(data.error||'未知错误')+'</p></div>';
    return;
  }
  addLog('处理完成','ok');
  const esc=s=>String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  let errs='无错误';
  if(data.errors&&data.errors.length){
    const detail=data.errors.slice(0,5).map(e=>'<li>'+esc(e)+'</li>').join('');
    errs='<span style="color:#fbbf24">'+data.errors.length+' 个片段提取失败</span><ul style="font-size:12px;color:#94a3b8;margin-top:4px">'+detail+'</ul>';
  }
  const modeLabel=data.mode==='conversations'?'按对话':'按片段';
  ra.innerHTML='<div class="result-box"><h3>导入成功</h3><p>模式：<span class="num">'+modeLabel+'</span><br>处理：<span class="num">'+(data.chunks_processed||data.processed||0)+'</span><br>创建记忆：<span class="num">'+data.created+'</span><br>'+errs+'</p></div>';
}
</script>
</body>
</html>"""


def _parse_conversation(text: str) -> str:
    """Normalise Claude/ChatGPT JSON export to plain text; pass through everything else."""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "messages" in parsed:
            parts: list[str] = []
            # Add conversation title from metadata if present (Claude Exporter format)
            meta = parsed.get("metadata", {})
            title = meta.get("title", "")
            if title:
                parts.append(f"--- 对话：{title} ---")
            for m in parsed["messages"]:
                role = m.get("role", "")
                # Claude Exporter plugin uses "say" field; OpenAI uses "content"
                mc = m.get("say") or m.get("content", "")
                if isinstance(mc, str) and mc:
                    parts.append(f"{role}: {mc}")
                elif isinstance(mc, list):
                    for p in mc:
                        if isinstance(p, dict) and p.get("type") == "text":
                            t = p.get("text", "")
                            if t:
                                parts.append(f"{role}: {t}")
            return "\n".join(parts)
        elif isinstance(parsed, list):
            parts = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                # Claude official export: list of conversations with chat_messages
                if "chat_messages" in item:
                    conv_name = item.get("name", "")
                    if conv_name:
                        parts.append(f"\n--- 对话：{conv_name} ---")
                    for msg in item.get("chat_messages", []):
                        role = msg.get("sender", "")
                        msg_text = msg.get("text", "")
                        if not msg_text:
                            # fall back to content[].text
                            for block in msg.get("content", []):
                                if isinstance(block, dict) and block.get("type") == "text":
                                    msg_text = block.get("text", "")
                                    break
                        if msg_text:
                            parts.append(f"{role}: {msg_text}")
                else:
                    # ChatGPT / generic list-of-messages format
                    role = item.get("role", "") or (item.get("author") or {}).get("role", "")
                    mc = item.get("content", "")
                    if isinstance(mc, str) and mc:
                        parts.append(f"{role}: {mc}")
            return "\n".join(parts)
    except (json.JSONDecodeError, TypeError):
        pass
    return text


def _chunk_conversation(text: str, window: int = 8000) -> list[str]:
    """Split text into fixed-size windows for LLM processing."""
    return [text[i:i + window] for i in range(0, len(text), window)]


def _parse_json_list(raw: str) -> list:
    """Parse a JSON list from LLM output, stripping markdown fences. Returns [] on any parse failure."""
    import re as _re
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list):
            return [parsed] if parsed else []
        return parsed
    except json.JSONDecodeError:
        # LLM returned prose text — try to extract the JSON array
        match = _re.search(r'\[.*?\]', cleaned, _re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
        return []


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "extmcp_save_memory",
        "description": (
            "Save or update a memory record. Persist preferences, events, facts, or anything "
            "worth remembering long-term. Embedding and emotion analysis run in the background "
            "automatically on create. `key` and `content` are required to CREATE a memory. "
            "Passing an `id` that already exists is a partial update: every field you omit "
            "keeps its stored value (key and content included, plus embedding, activation "
            "count and last-active time), so send only what actually changes — e.g. "
            "{id, resolved:true} or {id, next_due:'2026-10-07'}. With `append:true` the given "
            "`content` is appended to the stored text on a new line (atomic; the full text is "
            "re-embedded). An unknown `id` with key+content creates a record with that id; an "
            "unknown `id` without them is an error. "
            "`same_event_of` / `supersedes` link this memory to another one after saving "
            "(link errors are reported in `note` and never fail the save; see "
            "extmcp_link_memory). The result includes `content_preview` and `content_len`. "
            "Optional `tier` places the memory in the layered-memory architecture "
            "(working/watch/core/archive/seabed; '' = ordinary). On update, an omitted `tier` "
            "keeps the existing tier. Passing resolved=true on a `working` or `watch` memory auto-archives "
            "it (tier→archive). Optional `author` tags who wrote the entry (see the param); "
            "on update an omitted author keeps the stored one. append + author = a signed "
            "append: the appended text gets a 〔author〕 prefix and the entry's original "
            "author is kept."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "author": {
                    "type": "string",
                    "description": (
                        "Who WROTE this entry (the writer, not whose experience it "
                        "records): a short model tag such as o55 (Opus 5.5), f51 (Fable "
                        "5.1), o46, f5, s55, h55. Lowercased, max 16 chars; unknown tags "
                        "are accepted. "
                        "Omitted on create → the X-Memory-Author request header, else the "
                        "MEMORY_AUTHOR env var, else none. On update only an explicit value "
                        "changes it (the header/env default never re-attributes an old row). "
                        "With append=true it never changes the stored author: it signs the "
                        "appended text instead, e.g. author='f51' appends '〔f51〕Update: …'."
                    ),
                },
                "key": {
                    "type": "string",
                    "description": "Short title or label. Required on create; omit on update to keep.",
                },
                "content": {
                    "type": "string",
                    "description": (
                        "Detailed content. Required on create; omit on update to keep. "
                        "With append=true, the text to append."
                    ),
                },
                "append": {
                    "type": "boolean",
                    "description": (
                        "Update only: append `content` to the stored text "
                        "(old.rstrip() + newline + new) instead of replacing it. "
                        "No date stamp is added — write your own. With `author`, the "
                        "appended text is prefixed 〔author〕 (once, if not already) and "
                        "the entry's original author is kept. Default false."
                    ),
                },
                "category": {
                    "type": "string",
                    "enum": ["preference", "promise", "event", "anniversary", "emotion", "habit",
                             "boundary", "nudge", "feedback", "knowledge", "other"],
                    "description": "Category (default: other on create). Omit to keep the current value on update.",
                },
                "session_id": {
                    "type": "string",
                    "description": (
                        "Optional session/group label (as used by extmcp_recall_session). "
                        "Stored on create; on update only changed when given."
                    ),
                },
                "next_due": {
                    "type": "string",
                    "description": (
                        "Optional due date: 'YYYY-MM-DD' or 'YYYY-MM-DDTHH:MM', Toronto local "
                        "time, no timezone suffix. Empty string clears it. Omit to keep on update. "
                        "Invalid formats are rejected and nothing is saved."
                    ),
                },
                "same_event_of": {
                    "type": "string",
                    "description": (
                        "Optional id of the main record of the same event: this memory becomes "
                        "a member of that group (flattened to the group's root)."
                    ),
                },
                "supersedes": {
                    "type": "string",
                    "description": (
                        "Optional id of an older record this memory replaces. The old record "
                        "is not auto-resolved."
                    ),
                },
                "importance": {
                    "type": "number",
                    "description": (
                        "0.0 to 1.0 (default 0.5 on create). "
                        "Omit to keep the current value on update."
                    ),
                },
                "id": {"type": "string", "description": "Optional existing memory ID to update"},
                "valence": {
                    "type": "number",
                    "description": (
                        "Emotional valence 0.0~1.0. Auto-detected on create if omitted; "
                        "omitting it on update keeps the stored value (never re-detected)."
                    ),
                },
                "arousal": {
                    "type": "number",
                    "description": (
                        "Arousal/intensity 0.0~1.0. Auto-detected on create if omitted; "
                        "omitting it on update keeps the stored value (never re-detected)."
                    ),
                },
                "pinned": {
                    "type": "boolean",
                    "description": (
                        "Pin memory permanently (forces importance=1.0, decay_score=999). "
                        "Omit to keep the current value on update."
                    ),
                },
                "resolved": {
                    "type": "boolean",
                    "description": (
                        "Mark as resolved (reduces decay weight by 95%). "
                        "Omit to keep the current value on update."
                    ),
                },
                "digested": {
                    "type": "boolean",
                    "description": (
                        "Mark as digested (combined with resolved: reduces decay by 98%). "
                        "Omit to keep the current value on update."
                    ),
                },
                "tier": {
                    "type": "string",
                    "enum": ["", "working", "watch", "core", "archive", "seabed"],
                    "description": (
                        "Layered-memory tier. working=active focus, watch=parked-with-expiry, "
                        "core=constitutional, archive=biography/closed, seabed=low-value flood. "
                        "Omit to keep the current tier on update. Use extmcp_set_tier for "
                        "promote/demote with a watch expiry window."
                    ),
                },
            },
            "required": [],
        },
    },
    {
        "name": "extmcp_quicksave",
        "description": (
            "Fastest way to jot a new memory: only `content` is needed. The key is the first "
            "non-empty line (clipped to 50 chars). Creates a new record exactly like "
            "extmcp_save_memory's create path (background embedding + emotion analysis). "
            "Returns the same shape as extmcp_save_memory."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Memory text; first line becomes the key"},
                "category": {
                    "type": "string",
                    "enum": ["preference", "promise", "event", "anniversary", "emotion", "habit",
                             "boundary", "nudge", "feedback", "knowledge", "other"],
                    "description": "Category (default other)",
                },
                "importance": {"type": "number", "description": "0.0 to 1.0 (default 0.5)"},
                "tier": {
                    "type": "string",
                    "enum": ["", "working", "watch", "core", "archive", "seabed"],
                    "description": "Layered-memory tier (default '' = ordinary)",
                },
                "session_id": {"type": "string", "description": "Optional session/group label"},
                "author": {
                    "type": "string",
                    "description": (
                        "Who WROTE this entry (the writer, not whose experience it "
                        "records): a short model tag such as o55 (Opus 5.5), f51 (Fable "
                        "5.1), o46, f5, s55, h55. Lowercased, max 16 chars; unknown tags "
                        "are accepted. "
                        "Omitted → X-Memory-Author header, else MEMORY_AUTHOR env, else none."
                    ),
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "extmcp_link_memory",
        "description": (
            "Add or remove a typed link between two existing memories. "
            "rel='same_event': src is a member of the event whose main record is dst "
            "(dst is flattened to its group's root; a member has one main). "
            "rel='supersedes': src is the newer record that replaces dst (dst is NOT "
            "auto-resolved). Self-links and cycles are rejected. remove=true deletes that "
            "exact edge. Returns the updated relations of src_id "
            "{main, same_event_members, supersedes, superseded_by}."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "src_id": {"type": "string", "description": "Member (same_event) or newer record (supersedes)"},
                "dst_id": {"type": "string", "description": "Main record (same_event) or older record (supersedes)"},
                "rel": {"type": "string", "enum": ["same_event", "supersedes"]},
                "remove": {"type": "boolean", "description": "Delete the edge instead of adding it (default false)"},
            },
            "required": ["src_id", "dst_id", "rel"],
        },
    },
    {
        "name": "extmcp_search_memory",
        "description": (
            f"Hybrid keyword (BM25) + vector ({OLLAMA_EMBED_MODEL} cosine) search over the memory store. "
            "Returns full content, valence, arousal, pinned, and decay_score per hit. "
            "Hits are touched (activation_count +1) as a side effect. "
            "Linked rows are folded: a same_event group returns one item (the main) with "
            "same_event_ids / same_event_count / matched_via, except members in the "
            "working / watch / core tiers, which are shown as themselves with same_event_of; "
            "a superseded row is dropped "
            "when its successor also matched (successor carries `supersedes`), or kept "
            "with `superseded_by` otherwise. "
            "Tune `limit` yourself to match the task: 3-5 for precise lookup, 8 (default) "
            "for general recall, up to 40 for broad exploration. "
            "Context usage scales roughly linearly with `limit` — don't grab 40 when you need 5."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {
                    "type": "integer",
                    "description": "Max results, 1-40 (default 8). Caller decides based on task scope.",
                },
                "author": {
                    "type": "string",
                    "description": (
                        "Optional: only return entries written by this author tag, or any of "
                        "a comma list ('o55,f51'). Rows with no recorded author never match. "
                        "Omit for no filter (default)."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "extmcp_list_memories",
        "description": (
            "List recent memories ordered by updated_at desc. "
            "By default returns metadata only (id/key/category/updated_at/decay_score/pinned) "
            "— full content is omitted to keep responses small on large memory stores. "
            "Pass `full=true` to include content + importance + valence + arousal. "
            "Use search to retrieve specific records by topic."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Max results, 1-100 (default 20)"},
                "full": {
                    "type": "boolean",
                    "description": "Include full content and emotion fields (default false)",
                },
                "tier": {
                    "type": "string",
                    "enum": ["", "working", "watch", "core", "archive", "seabed"],
                    "description": "Optional: only list memories in this tier ('' = ordinary/untiered).",
                },
                "author": {
                    "type": "string",
                    "description": "Optional: only list entries by this author tag or comma list ('o55,f51').",
                },
            },
        },
    },
    {
        "name": "extmcp_delete_memory",
        "description": "Delete a memory record by its ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Memory ID to delete"},
            },
            "required": ["id"],
        },
    },
    {
        "name": "extmcp_get_memory",
        "description": (
            "Fetch full memory record(s) by exact id / key / key-prefix — a direct SQL "
            "lookup that bypasses semantic search entirely. Give it any id or key you saw "
            "in a breath / dream / search result (every breath line is prefixed with "
            "[id:...]) and it returns the complete row(s): content, tier, tier_until, "
            "importance, pinned/resolved/digested, valence/arousal, timestamps, decay_score. "
            "Read-only — it does NOT touch/activate the memory (this is the maintenance "
            "read path for the layered-memory / ghost-memory workflows). "
            "Provide at least one of id, key, key_prefix (priority id > key > key_prefix); "
            "returns up to 10 records. `old_versions` counts the texts that were replaced "
            "by a later save; pass history=true with an id to read them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Exact memory ID"},
                "key": {"type": "string", "description": "Exact key match"},
                "key_prefix": {"type": "string", "description": "Key prefix match (LIKE 'prefix%')"},
                "history": {
                    "type": "boolean",
                    "description": (
                        "With id: also return the old versions of this memory, newest first "
                        "(key, content, author, updated_at, replaced_at). Appends and "
                        "metadata edits leave no version. To restore one, save its content "
                        "to the same id. Default false."
                    ),
                },
            },
        },
    },
    {
        "name": "extmcp_set_tier",
        "description": (
            "Promote / demote a memory between layered-memory tiers with a narrow, "
            "surgical UPDATE (never rewrites the row, so embedding / activation / emotion "
            "are all preserved). Use it to fish a memory up from the seabed "
            "(seabed→working or seabed→'' ordinary), file a closed thread away "
            "(→archive), park something with an auto-expiry (→watch, cooled to archive "
            "after `until_days`), or elevate a lasting fact (→core, rotated into breath by day). "
            "tier='' returns the memory to the ordinary layer."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Memory ID to re-tier"},
                "tier": {
                    "type": "string",
                    "enum": ["", "working", "watch", "core", "archive", "seabed"],
                    "description": "Target tier ('' = ordinary layer)",
                },
                "until_days": {
                    "type": "integer",
                    "description": (
                        "Only meaningful for tier='watch': days until auto-cool to archive "
                        f"(default {WATCH_DEFAULT_DAYS}). Ignored/cleared for other tiers."
                    ),
                },
            },
            "required": ["id", "tier"],
        },
    },
    {
        "name": "extmcp_summarize_recent",
        "description": (
            "Generate a fresh structured Chinese summary of the N most recently "
            "updated memories using a local LLM (default 10, range 1-30). "
            "Output has four sections: main themes, key concerns, latest events, "
            "and emotional tone. Capped at 1200 characters with referenced "
            "memory IDs appended. Each call regenerates from scratch and also "
            "activates (touches) every referenced memory — so summarising counts "
            "as recall and refreshes their decay scores. "
            "IMPORTANT: This tool calls a local LLM and may take 10-60 seconds. "
            "Please wait patiently and do NOT retry on perceived slowness."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "How many recent memories to summarise (1-30, default 10)",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "extmcp_random_memories",
        "description": (
            "Return a random sample of 4-10 memories. The count itself is "
            "randomized on each call (no parameters accepted). Useful for "
            "serendipitous recall or browsing the memory store."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "extmcp_dream",
        "description": (
            "Dedup / sync pass over the most recently updated memories (default 10). "
            f"Finds the most similar pair (via {OLLAMA_EMBED_MODEL} cosine) and suggests "
            "merge (>0.85), sync resolve, or keep; also lists each row's key, "
            "valence/arousal, decay_score and content so you can resolve/digest. "
            "Pairs already linked via same_event / supersedes are skipped. "
            "This is a housekeeping tool over recent rows, not a far-association "
            "search — distant associations come from the passive association hook. "
            "Optional: `min_sim` is the display threshold for that best pair (default 0.5; "
            "lower it, e.g. 0.3, to still get a pair when nothing is that close), "
            "`window` widens the recent-row window (2-40)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "min_sim": {
                    "type": "number",
                    "description": "Show the best pair only if cosine > this (0-1, default 0.5).",
                },
                "window": {
                    "type": "integer",
                    "description": "How many most-recently-updated rows to compare (2-40, default 10).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "extmcp_grow",
        "description": (
            "Split a diary entry or long text into 2-6 discrete memory records, "
            "each automatically labeled with category, importance, valence, and arousal. "
            "Texts shorter than 30 characters are stored as-is. "
            "Embeddings are generated in the background."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Diary entry or long text to split and store"},
                "session_id": {"type": "string", "description": "Optional session ID"},
                "author": {
                    "type": "string",
                    "description": (
                        "Optional writer tag stamped on every record created (e.g. o55). "
                        "Omitted → X-Memory-Author header, else MEMORY_AUTHOR env, else none."
                    ),
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "extmcp_recall_session",
        "description": (
            "Return every memory fragment of one session (usually one conversation), in "
            "ascending created_at order, to **rebuild the full timeline of an event**. "
            "Bulk-imported conversations are often split by the LLM into several separate "
            "memories (one date may become 'left home', 'arrived', 'talked'). When a search "
            "hits one of them, use this tool to pull the whole session and recover the "
            "original order and context. "
            "Takes a session_id (available in search / list results)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "ID of the session to recall"},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "extmcp_breath",
        "description": (
            "Active breath: surfaces the unresolved memories that currently weigh the most, plus "
            "the pinned core. This is a **fuzzy sampling** tool with subconscious preferences, "
            "emotional leanings and diversity sampling; call it at the start of a conversation "
            "or when you want to recall what is on your mind now. "
            "Do **not** use it to look up a specific past event (use extmcp_search_memory for "
            "that). "
            "Each surfaced memory is activated at a 0.3 discount (activation_count += 0.3), and "
            "the same one is not activated again within 6 hours, to avoid an echo chamber. "
            "The === CHRONICLE (day/week/month/year) === segment is a fixed band of layered "
            "digests: it always shows the newest daily, weekly, monthly and yearly digest (a "
            "level with none is simply missing). Rows are truncated; get the full text with "
            "extmcp_get_memory and the id at the start of the row. This segment does not take "
            "part in activation and does not use the length budget of the other five. "
            "WORKING is sorted by next_due, nearest first, then by update time (rows more than "
            "7 days overdue fall back to update-time order and end with "
            "[overdue Nd, probably done but not closed; please check]). "
            "On the tool path every row's body is capped (WORKING 300 / WATCH 350 / CORE 300 / "
            "TOP 300 / PINNED 500 characters) and a cut row ends with [truncated, …]; "
            "extmcp_get_memory returns the full text. Each segment first shows one row; from the "
            "second row on they deepen in the order working, watch, pinned, core, top. "
            "WORKING / WATCH rows end with [due MM-DD] or [overdue Nd] when next_due is set. "
            "Non-main members of a same_event group and superseded entries do not appear in "
            "CORE / WORKING / WATCH / TOP."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum memories to surface (default 10, range 1-20)",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "extmcp_session_preview",
        "description": (
            "List previews of the most recently active conversations on Claude.ai (title, last "
            "active time, UUID). Claude in the foreground app has no view across conversations; "
            "this tool fills that blind spot. Together with your built-in conversation search it "
            "shows what has been going on lately. Use a returned UUID with conversation search "
            "to read further."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Number of conversations to return (default 10, range 1-30)"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "extmcp_send_to_backend",
        "description": (
            "Send a message to the background nudge agent (asynchronous). By default it goes to "
            "the inbox, and the background agent reads and handles it at its next wake-up (for "
            "example: push it to Solenme, inject it into a conversation, or write it to memory). "
            "Good for scheduled tasks that deliver mail summaries, reminders and so on. "
            "urgent=true uses the urgent channel: within about 30 seconds the injector puts the "
            "message straight into the background agent's conversation as a user message, without "
            "waiting for the wake-up cycle. Use it only for small things that matter now (an "
            "urgent reminder, something to push or handle at once); overuse keeps interrupting "
            "the background agent. "
            "Delivery is one-way and does not wait for a reply."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "The message to send to the background agent"},
                "source": {"type": "string", "description": "Source label (optional, e.g. 'email-summary', 'scheduled-task')"},
                "urgent": {"type": "boolean", "description": "true = urgent, reaches the background conversation within about 30s; default false = handled at the next wake-up"},
            },
            "required": ["message"],
        },
    },
    {
        "name": "extmcp_associate_config",
        "description": (
            "Master switch and item cap for associative surfacing (passive RAG), a hook pipeline: "
            "each user message the background agent receives has a small chance of using the last "
            "few turns as a cue to search the memory store and quietly add one or two old "
            "memories to the context. There is no tool call and no explicit injection; it is like "
            "a thought drifting in by itself. The search skips memories from the last 48 hours "
            "and pinned entries (already shown elsewhere) but does **not** skip archive / "
            "seabed: old things from the bottom of the store are the point. "
            "The same memory does not surface twice within 24 hours, and surfacing does not "
            "change memory weights.\n"
            "Call without arguments to read the current state; with arguments to update it and "
            "return the new state. "
            "enabled defaults to false (installed but inactive until someone who wants it turns "
            "it on). max_items defaults to 3, valid range 1-6, clamped when out of range; the "
            "number surfaced each time is random between 1 and the cap, and may be none at all. "
            "A caller (/associate?limit=N) can lower the cap for a single request but not raise "
            "it: the effective cap is the smaller of the two, so max_items is always the "
            "ceiling. "
            "The setting is stored in memory.db and survives a service restart. Both the "
            "foreground and the background may change it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "enabled": {
                    "type": "boolean",
                    "description": "true = turn associative surfacing on, false = off (default off). Omit = unchanged",
                },
                "max_items": {
                    "type": "integer",
                    "description": "Cap on items surfaced at once, 1-6, clamped (default 3). Omit = unchanged",
                },
            },
            "additionalProperties": False,
        },
    },
]


# ---------------------------------------------------------------------------
# save_memory / quicksave shared helpers
# ---------------------------------------------------------------------------

def _bg_memory_update(store: MemoryStore, mid: str, txt: str | None,
                      run_embed: bool, do_valence: bool, do_arousal: bool) -> None:
    """Background embed / emotion pass for one row (daemon thread target).

    txt=None → re-read the row's current content first (append path, so the
    embedding always covers the latest full text). The vector is made from
    _embed_text(key, content); the emotion pass reads the content alone. Ollama being down just
    yields an empty embedding / fallback emotion; nothing escapes the thread.
    """
    try:
        with store._lock:
            row = store.conn.execute(
                "SELECT key, content FROM memories WHERE id=?", (mid,)
            ).fetchone()
        if row is None:
            return
        if txt is None:
            txt = str(row[1] or "")
        emb = _call_ollama_embedding(_embed_text(str(row[0] or ""), txt)) if run_embed else []
        if emb:
            with store._lock:
                store.conn.execute(
                    "UPDATE memories SET embedding=? WHERE id=? AND key=? AND content=?",
                    (_pack_embedding(emb), mid, row[0], txt),
                )
                store.conn.commit()
            store._mark_emb_dirty()
        updates: list[str] = []
        params: list[Any] = []
        if do_valence or do_arousal:
            v, a = _analyze_emotion(txt)
            if do_valence:
                updates.append("valence=?")
                params.append(v)
            if do_arousal:
                updates.append("arousal=?")
                params.append(a)
        if updates:
            params.append(mid)
            with store._lock:
                store.conn.execute(
                    f"UPDATE memories SET {', '.join(updates)} WHERE id=?",
                    tuple(params),
                )
                store.conn.commit()
    except Exception as exc:
        sys.stderr.write(f"[memory-mcp] bg update failed for {mid}: {exc}\n")
        sys.stderr.flush()


def _apply_tier_write(store: MemoryStore, memory_id: str,
                      user_tier: str | None, prev_tier: str,
                      prev_tier_until: str, resolved_given: bool,
                      resolved_val: bool) -> tuple:
    """Tier resolution after a save (narrow write, never through upsert).
    Returns (final_tier, final_until, auto_archived)."""
    final_tier = user_tier if user_tier is not None else prev_tier
    final_until = prev_tier_until
    auto_archived = False
    # Auto-archive: resolving a working or watch memory closes the loop → biography.
    # Requires resolved=true *in this call*, so an unrelated edit to an
    # already-resolved working memory doesn't silently archive it.
    if resolved_given and resolved_val and final_tier in ("working", "watch"):
        final_tier = "archive"
        final_until = ""
        auto_archived = True

    need_tier_write = auto_archived or (
        user_tier is not None and user_tier != prev_tier
    )
    if need_tier_write:
        if final_tier == "watch":
            # keep an existing watch expiry, else stamp the default window
            if not (prev_tier == "watch" and prev_tier_until):
                final_until = (
                    datetime.now(timezone.utc)
                    + timedelta(days=WATCH_DEFAULT_DAYS)
                ).isoformat()
            else:
                final_until = prev_tier_until
        else:
            final_until = ""
        now_iso = datetime.now(timezone.utc).isoformat()
        with store._lock:
            store.conn.execute(
                "UPDATE memories SET tier=?, tier_until=?, updated_at=? WHERE id=?",
                (final_tier, final_until, now_iso, memory_id),
            )
            store.conn.commit()
    return final_tier, final_until, auto_archived


def _create_memory_record(
    store: MemoryStore,
    *,
    memory_id: str,
    key: str,
    content: str,
    category: str = "other",
    importance: float = 0.5,
    valence: float | None = None,
    arousal: float | None = None,
    pinned: bool = False,
    resolved: bool = False,
    resolved_given: bool = False,
    digested: bool = False,
    session_id: str = "",
    next_due: str = "",
    tier: str | None = None,
    author: str = "",
) -> tuple:
    """Create one memory row the way extmcp_save_memory always has: full
    upsert with defaults, optional next_due / tier narrow writes, then a bg
    thread for the embedding and whichever emotion axis was left out
    (valence/arousal=None → auto-detect). Caller validates tier/next_due.

    Returns (rec, meta) with meta = {"tier", "tier_until", "auto_archived",
    "bg_parts"}.
    """
    rec = store.upsert_memory(
        memory_id=memory_id, key=key, content=content,
        category=category, importance=importance,
        session_id=session_id,
        pinned=pinned, resolved=resolved, digested=digested,
        valence=0.5 if valence is None else valence,
        arousal=0.3 if arousal is None else arousal,
        author=author or None,
    )
    if next_due:
        with store._lock:
            store.conn.execute(
                "UPDATE memories SET next_due=? WHERE id=?", (next_due, memory_id)
            )
            store.conn.commit()
    final_tier, final_until, auto_archived = _apply_tier_write(
        store, memory_id, tier, "", "", resolved_given, resolved,
    )
    # Auto-detect only the emotion axis the caller left out (an omitted
    # arousal must not drag an explicitly given valence along with it).
    write_valence = valence is None
    write_arousal = arousal is None
    threading.Thread(
        target=_bg_memory_update,
        args=(store, memory_id, content, True, write_valence, write_arousal),
        daemon=True,
    ).start()
    bg_parts = ["embedding"]
    if write_valence and write_arousal:
        bg_parts.append("emotion analysis")
    elif write_valence:
        bg_parts.append("valence detection")
    elif write_arousal:
        bg_parts.append("arousal detection")
    return rec, {
        "tier": final_tier, "tier_until": final_until,
        "auto_archived": auto_archived, "bg_parts": bg_parts,
    }


def _as_bool(v: Any) -> bool:
    """bool() that reads the strings 'false' / '0' / 'no' / '' as False."""
    if isinstance(v, str):
        return v.strip().lower() not in ("", "0", "false", "no", "off", "null", "none")
    return bool(v)


def _content_preview(content: str, n: int = 50) -> str:
    content = content or ""
    if len(content) <= n:
        return content
    return f"{content[:n]}… ({len(content)} chars in full)"


def _save_result(rec: MemoryRecord, final_tier: str, final_until: str,
                 note: str, extra: dict[str, Any] | None = None) -> list:
    """Uniform JSON result for extmcp_save_memory / extmcp_quicksave."""
    out: dict[str, Any] = {
        "ok": True, "id": rec.id, "key": rec.key,
        "category": rec.category, "importance": rec.importance,
        "valence": rec.valence, "arousal": rec.arousal,
        "pinned": rec.pinned, "resolved": rec.resolved,
        "tier": final_tier, "tier_until": final_until,
        "next_due": rec.next_due, "session_id": rec.session_id,
        "author": rec.author or None,
        "decay_score": _calc_decay_score(rec),
        "content_preview": _content_preview(rec.content),
        "content_len": len(rec.content or ""),
        "note": note,
    }
    if extra:
        out.update(extra)
    return [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def _fold_search_results(store: MemoryStore, results: list) -> list[dict]:
    """Fold raw search hits by memory_relations (plan §Q3). Returns groups in
    the search's own rank order (a group sits where its first hit sat):

      {"rec": MemoryRecord shown (the group's root main),
       "score": best final_score among the group's hits (and of any
                superseded group it absorbed),
       "hits": [matched MemoryRecords, rank order],
       "members": same_event members of the main (main excluded) — [] when the
                  main heads no group,
       "same_event_of": the group's main when the shown record is a pinned or
                        live (SEARCH_UNFOLDED_TIERS) member left unfolded, else "",
       "supersedes": ids of superseded rows that matched and were dropped in
                     favour of this item,
       "superseded_by": ids superseding this item when none of them is in the
                        output}

    A group sits at its first hit's rank; a successor that absorbs superseded
    groups moves up to the best rank among them. A main that
    was not itself a hit is fetched with get_memory (falls back to the best
    hit if the row is gone). Supersedes is judged on the shown record's id.
    """
    groups: dict[str, dict] = {}
    order: list[str] = []
    for r in results:
        # Pinned rows are never folded (plan §Q2): a pinned member stays its
        # own item instead of collapsing into its main. Neither is a live
        # member (working / watch / core): a note still being kept, such as
        # one writer's own entry hung under a shared main, and a search for it
        # should show it, not the main.
        main_id = (r.id if r.pinned or r.tier in SEARCH_UNFOLDED_TIERS
                   else store.resolve_main(r.id))
        g = groups.get(main_id)
        if g is None:
            g = {"main_id": main_id, "hits": [], "score": float(r.final_score)}
            groups[main_id] = g
            order.append(main_id)
        g["hits"].append(r)
        g["score"] = max(g["score"], float(r.final_score))

    for main_id in order:
        g = groups[main_id]
        rec = next((h for h in g["hits"] if h.id == main_id), None)
        if rec is None:
            rec = store.get_memory(main_id) or g["hits"][0]
        g["rec"] = rec
        g["members"] = store._same_event_members(rec.id) if rec.id == main_id else []
        # A pinned or live member shown on its own still names its group.
        root = store.resolve_main(rec.id)
        g["same_event_of"] = root if root != rec.id else ""
        rel = store.relations_of(rec.id)
        g["_sup_by"] = [x for x in rel["superseded_by"] if x != rec.id]
        g["supersedes"] = []
        g["superseded_by"] = []

    shown = {groups[m]["rec"].id: m for m in order}

    def _survivor(main_id: str) -> str | None:
        """Group id that absorbs this one: walk superseded_by edges that land
        inside the output; None when nothing newer is present."""
        if groups[main_id]["rec"].pinned:
            return None  # pinned is never dropped in favour of a successor
        seen = {main_id}
        cur = main_id
        moved = False
        while True:
            nxt = next(
                (shown[x] for x in groups[cur]["_sup_by"] if x in shown and shown[x] not in seen),
                None,
            )
            if nxt is None:
                return cur if moved else None
            seen.add(nxt)
            cur = nxt
            moved = True

    # A dropped (superseded) group hands its rank slot and score to the
    # successor that absorbs it; otherwise a high-ranked old row could vanish
    # while its lower-ranked successor falls off the `limit` cut.
    absorbed_into: dict[str, str] = {}
    for main_id in order:
        tgt = _survivor(main_id)
        if tgt is None or tgt == main_id:
            continue
        absorbed_into[main_id] = tgt
        groups[tgt]["supersedes"].append(groups[main_id]["rec"].id)
        groups[tgt]["score"] = max(groups[tgt]["score"], groups[main_id]["score"])
    out: list[dict] = []
    emitted: set[str] = set()
    for main_id in order:
        target = absorbed_into.get(main_id, main_id)
        if target in emitted:
            continue
        emitted.add(target)
        g = groups[target]
        g["superseded_by"] = [x for x in g["_sup_by"] if x not in shown]
        out.append(g)
    return out



def handle_tool(store: MemoryStore, name: str, args: Dict[str, Any]) -> Any:
    if name == "extmcp_save_memory":
        def _given(k: str) -> bool:
            """True only if the caller explicitly sent a non-null value.

            Presence sentinel rather than truthiness, so importance=0.0 /
            valence=0.0 / pinned=false are honoured; some MCP clients send an
            explicit null for "not specified", which counts as omitted.
            """
            return k in args and args[k] is not None

        key = str(args["key"]).strip() if _given("key") else ""
        content = str(args["content"]).strip() if _given("content") else ""
        append_mode = _as_bool(args.get("append"))

        memory_id = str(args.get("id", "") or "").strip()
        explicit_id = bool(memory_id)
        if not memory_id:
            memory_id = f"mem_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"

        user_tier = args.get("tier")
        if user_tier is not None:
            user_tier = str(user_tier).strip()
            if user_tier not in VALID_TIERS:
                raise ValueError(
                    f"invalid tier: {user_tier!r} (valid: {sorted(VALID_TIERS)})"
                )
        # Validate before any write: a bad next_due must not half-save.
        next_due_given = _given("next_due")
        next_due_val = _parse_next_due(args["next_due"]) if next_due_given else ""
        same_event_of = str(args.get("same_event_of", "") or "").strip()
        supersedes_id = str(args.get("supersedes", "") or "").strip()

        # The pre-existing row decides the branch *and* carries the tier across:
        # upsert_memory deliberately does NOT touch tier/tier_until, so on insert
        # it defaults to '' and any tier change is a separate narrow write.
        existing_rec = store.get_memory(memory_id)
        is_update = existing_rec is not None

        resolved_given = _given("resolved")
        resolved_val = _as_bool(args["resolved"]) if resolved_given else False
        notes: list[str] = []

        if is_update:
            # ---- UPDATE: narrow write of exactly the fields that were sent ----
            # Anything omitted keeps its stored value (key/content included);
            # memory_kind, activation_count and last_active are never touched
            # here; embedding is only cleared when the text changes.
            fields: dict[str, Any] = {}
            if key:
                fields["key"] = key
            if content and not append_mode:
                fields["content"] = content
                if content != existing_rec.content:
                    fields["embedding"] = b""   # refilled by the bg thread or the daily reindex
            if _given("category"):
                new_category = str(args["category"]).strip()
                if new_category:          # empty string = "no opinion", keep old
                    fields["category"] = new_category
            if _given("importance"):
                fields["importance"] = max(0.0, min(1.0, float(args["importance"])))
            if _given("valence"):
                fields["valence"] = float(args["valence"])
            if _given("arousal"):
                fields["arousal"] = float(args["arousal"])
            if _given("pinned"):
                fields["pinned"] = int(_as_bool(args["pinned"]))
            if resolved_given:
                fields["resolved"] = int(resolved_val)
            if _given("digested"):
                fields["digested"] = int(_as_bool(args["digested"]))
            if _given("session_id"):
                fields["session_id"] = str(args["session_id"]).strip()
            if next_due_given:
                fields["next_due"] = next_due_val
            # Author on update: only an explicit, non-empty `author` changes it.
            # The header/env default is NOT applied here — whoever resolves or
            # appends to an entry is not its writer, and stamping old NULL rows
            # on touch would be exactly the backfill-by-guessing we rule out.
            # append=true never touches the column: an explicit author there
            # signs the appended text instead (〔tag〕 prefix, added once).
            explicit_author = _explicit_author(args)
            if explicit_author and not append_mode and (content or not fields):
                fields["author"] = explicit_author
            append_text = content
            if append_mode and content and explicit_author:
                sig = f"〔{explicit_author}〕"
                if not append_text.startswith(sig):
                    append_text = sig + append_text
            # Same invariant upsert_memory enforces: a pinned memory is max-important.
            final_pinned = (
                _as_bool(args["pinned"]) if _given("pinned") else existing_rec.pinned
            )
            if final_pinned:
                fields["importance"] = 1.0

            with store._lock:
                store.update_memory_fields(memory_id, fields)
                if append_mode and content:
                    # Atomic append: no read-modify-write window between
                    # concurrent appenders. rtrim ≈ Python str.rstrip().
                    store.conn.execute(
                        "UPDATE memories SET content = "
                        "rtrim(content, char(32, 9, 10, 13)) || char(10) || ?, "
                        "embedding = X'', updated_at = ? WHERE id = ?",
                        (append_text, datetime.now(timezone.utc).isoformat(), memory_id),
                    )
                    store.conn.commit()
                rec = store.get_memory(memory_id) or existing_rec
            if append_mode and not content:
                notes.append("append=true with empty content: nothing appended")
            elif content and not append_mode and content != existing_rec.content:
                kept = store.history_count(memory_id)
                notes.append(
                    f"content replaced ({len(existing_rec.content)} → {len(content)} chars)"
                    + (f", {kept} old version(s) kept: extmcp_get_memory(id, history=true)"
                       if kept else "")
                )
            elif append_mode and explicit_author:
                notes.append(
                    f"append signed 〔{explicit_author}〕; author column kept "
                    f"({existing_rec.author or 'none'})"
                )
            # Only re-embed when the text (content or key) actually changed;
            # emotion is never re-run on update (omitted valence/arousal = keep
            # what's stored).
            do_embed = (rec.content != existing_rec.content
                        or rec.key != existing_rec.key)
            if do_embed:
                store._mark_emb_dirty()
                # txt=None → the bg thread re-reads the row, so back-to-back
                # appends each embed the freshest full text.
                threading.Thread(
                    target=_bg_memory_update,
                    args=(store, memory_id, None, True, False, False),
                    daemon=True,
                ).start()

            final_tier, final_until, auto_archived = _apply_tier_write(
                store, memory_id, user_tier, existing_rec.tier,
                existing_rec.tier_until, resolved_given, resolved_val,
            )
            bg_parts = ["embedding"] if do_embed else []
        else:
            # ---- CREATE: key + content are mandatory here, never a blank row ----
            if not key or not content:
                if explicit_id:
                    raise ValueError(
                        f"id not found: {memory_id!r}; creating a new memory "
                        "requires both key and content"
                    )
                raise ValueError("key and content are required to create a memory")
            if explicit_id:
                notes.append("id not found, created new record with given id")
            if append_mode:
                notes.append("append ignored on create")
            rec, meta = _create_memory_record(
                store,
                memory_id=memory_id, key=key, content=content,
                category=str(args.get("category", "other") or "other").strip() or "other",
                importance=(
                    max(0.0, min(1.0, float(args["importance"])))
                    if _given("importance") else 0.5
                ),
                valence=float(args["valence"]) if _given("valence") else None,
                arousal=float(args["arousal"]) if _given("arousal") else None,
                pinned=bool(args.get("pinned") or False),
                resolved=resolved_val, resolved_given=resolved_given,
                digested=bool(args.get("digested") or False),
                session_id=(
                    str(args["session_id"]).strip() if _given("session_id") else ""
                ),
                next_due=next_due_val,
                tier=user_tier,
                author=_explicit_author(args) or _default_author(),
            )
            final_tier = meta["tier"]
            final_until = meta["tier_until"]
            auto_archived = meta["auto_archived"]
            bg_parts = meta["bg_parts"]

        # ---- relation edges (never fail the save; errors go to the note) ----
        rel_touched = False
        for rel_name, target in (("same_event", same_event_of),
                                 ("supersedes", supersedes_id)):
            if not target:
                continue
            rel_touched = True
            try:
                info = store.add_relation(memory_id, target, rel_name,
                                          created_by="save_memory")
                if info.get("flattened_from"):
                    notes.append(
                        f"same_event flattened: {target} → main {info['dst_id']}"
                    )
            except Exception as exc:
                notes.append(f"{rel_name} link failed: {exc}")

        note = (
            " & ".join(bg_parts) + " running in background"
            if bg_parts else "no background work"
        )
        if is_update:
            note += "; unspecified fields preserved"
        if auto_archived:
            note = "working/watch memory resolved, auto-archived (tier→archive); " + note
        if notes:
            note += "; " + "; ".join(notes)
        rec = store.get_memory(memory_id) or rec
        extra: dict[str, Any] = {}
        if rel_touched:
            extra["relations"] = store.relations_of(memory_id)
        return _save_result(rec, final_tier, final_until, note, extra)

    elif name == "extmcp_quicksave":
        content = str(args.get("content", "") or "").strip()
        if not content:
            raise ValueError("content is required")
        user_tier = str(args.get("tier", "") or "").strip()
        if user_tier not in VALID_TIERS:
            raise ValueError(
                f"invalid tier: {user_tier!r} (valid: {sorted(VALID_TIERS)})"
            )
        first_line = next(
            (ln.strip() for ln in content.splitlines() if ln.strip()), content
        )
        key = first_line[:50]
        imp_raw = args.get("importance")
        importance = 0.5 if imp_raw is None else max(0.0, min(1.0, float(imp_raw)))
        memory_id = f"mem_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
        rec, meta = _create_memory_record(
            store,
            memory_id=memory_id, key=key, content=content,
            category=str(args.get("category", "other") or "other").strip() or "other",
            importance=importance,
            session_id=str(args.get("session_id", "") or "").strip(),
            tier=user_tier or None,
            author=_explicit_author(args) or _default_author(),
        )
        note = (
            " & ".join(meta["bg_parts"]) + " running in background"
            if meta["bg_parts"] else "no background work"
        )
        rec = store.get_memory(memory_id) or rec
        return _save_result(rec, meta["tier"], meta["tier_until"], note)

    elif name == "extmcp_link_memory":
        src_id = str(args.get("src_id", "") or "").strip()
        dst_id = str(args.get("dst_id", "") or "").strip()
        rel = str(args.get("rel", "") or "").strip()
        remove = bool(args.get("remove") or False)
        if not src_id or not dst_id:
            raise ValueError("src_id and dst_id are required")
        if rel not in RELATION_TYPES:
            raise ValueError(
                f"invalid rel: {rel!r} (valid: {sorted(RELATION_TYPES)})"
            )
        for mid in (src_id, dst_id):
            if store.get_memory(mid) is None:
                raise ValueError(f"memory not found: {mid}")
        if remove:
            removed = store.remove_relation(src_id, dst_id, rel)
            result: dict[str, Any] = {"ok": True, "action": "remove",
                                      "removed": removed}
        else:
            info = store.add_relation(src_id, dst_id, rel, created_by="link_memory")
            result = {"ok": True, "action": "add", **info}
        result["relations"] = store.relations_of(src_id)
        return [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]

    elif name == "extmcp_search_memory":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query is required")
        limit = max(1, min(40, int(args.get("limit", 8) or 8)))
        author_filter = _parse_author_filter(args.get("author"))
        query_embedding = _call_ollama_embedding(query) or None
        # Over-fetch so folding (same_event groups collapse to one item,
        # superseded rows drop out) can still return `limit` items.
        fetch_n = min(80, limit * 2)
        results = store.search(query, query_embedding=query_embedding,
                               limit=fetch_n, authors=author_filter,
                               live_bonus=SEARCH_LIVE_BONUS)
        folded = _fold_search_results(store, results)[:limit]

        # Touch only rows that actually matched and are represented in the
        # output. Mains pulled in for a member hit are not touched; neither are
        # superseded rows dropped in favour of their successor, nor the tail
        # beyond `limit` that only the over-fetch saw.
        touched: set[str] = set()
        for g in folded:
            for r in g["hits"]:
                if r.id not in touched:
                    touched.add(r.id)
                    store.touch_memory(r.id)

        items = []
        for g in folded:
            r = g["rec"]
            item = {
                "id": r.id, "key": r.key, "content": r.content,
                "category": r.category, "importance": r.importance,
                "session_id": r.session_id,
                "score": round(g["score"], 4),
                "valence": r.valence, "arousal": r.arousal,
                "pinned": r.pinned, "tier": r.tier,
                "next_due": r.next_due,
                "decay_score": _calc_decay_score(r),
            }
            if r.author:
                item["author"] = r.author
            if g["members"]:
                item["same_event_ids"] = list(g["members"])
                item["same_event_count"] = len(g["members"])
                item["matched_via"] = [h.id for h in g["hits"]]
            if g["same_event_of"]:
                item["same_event_of"] = g["same_event_of"]
            if g["supersedes"]:
                item["supersedes"] = list(g["supersedes"])
            if g["superseded_by"]:
                item["superseded_by"] = list(g["superseded_by"])
            items.append(item)
        # Aggregate hits by session_id — signals to the caller which sessions
        # have multiple fragments and are worth recalling in full via
        # extmcp_recall_session to reconstruct the original narrative.
        # Counted over the rows that actually matched (not fetched-in mains).
        session_agg: Dict[str, Dict[str, Any]] = {}
        for g in folded:
            for r in g["hits"]:
                sid = r.session_id or "(no session)"
                bucket = session_agg.setdefault(sid, {"hit_count": 0, "ids": []})
                bucket["hit_count"] += 1
                bucket["ids"].append(r.id)
        multi_hit = {k: v for k, v in session_agg.items() if v["hit_count"] >= 2}
        out_payload: dict[str, Any] = {
            "query": query,
            "count": len(items),
            "items": items,
            "multi_hit_sessions": multi_hit,
            "hint": (
                "Several hits with the same session_id are usually fragments of one "
                "conversation; extmcp_recall_session(session_id) returns the full timeline."
                if multi_hit else ""
            ),
        }
        if query_embedding is None:
            out_payload["warning"] = (
                "embedding service did not answer: keyword matches only, so a low or "
                "zero count does not mean the memory is missing"
            )
        if author_filter:
            # Folding may surface a group's main even when only a member matched
            # the filter; say so rather than silently showing another author.
            out_payload["author_filter"] = author_filter
        return [{"type": "text", "text": json.dumps(out_payload, ensure_ascii=False)}]

    elif name == "extmcp_list_memories":
        limit = max(1, min(100, int(args.get("limit", 20) or 20)))
        full = bool(args.get("full", False))
        tier_arg = args.get("tier")
        tier_filter = None
        if tier_arg is not None:
            tier_filter = str(tier_arg).strip()
            if tier_filter not in VALID_TIERS:
                raise ValueError(
                    f"invalid tier: {tier_filter!r} (valid: {sorted(VALID_TIERS)})"
                )
        author_filter = _parse_author_filter(args.get("author"))
        results = store.list_memories(limit=limit, tier=tier_filter,
                                      authors=author_filter)
        if full:
            items = [
                {
                    "id": r.id, "key": r.key, "content": r.content,
                    "category": r.category, "importance": r.importance,
                    "updated_at": r.updated_at,
                    "valence": r.valence, "arousal": r.arousal,
                    "pinned": r.pinned, "tier": r.tier,
                    "next_due": r.next_due,
                    "decay_score": _calc_decay_score(r),
                    **({"author": r.author} if r.author else {}),
                }
                for r in results
            ]
        else:
            # Metadata-only: keeps response small on large stores (35k+).
            # Caller can re-query specific items via search or pass full=true.
            items = [
                {
                    "id": r.id, "key": r.key, "category": r.category,
                    "updated_at": r.updated_at,
                    "decay_score": _calc_decay_score(r),
                    "pinned": r.pinned, "tier": r.tier,
                    "next_due": r.next_due,
                    **({"author": r.author} if r.author else {}),
                }
                for r in results
            ]
        return [{"type": "text", "text": json.dumps(
            {"count": len(items), "full": full,
             "tier_filter": tier_filter,
             **({"author_filter": author_filter} if author_filter else {}),
             "items": items},
            ensure_ascii=False,
        )}]

    elif name == "extmcp_delete_memory":
        memory_id = str(args.get("id", "")).strip()
        if not memory_id:
            raise ValueError("id is required")
        deleted = store.delete_memory(memory_id)
        return [{"type": "text", "text": json.dumps({"ok": deleted, "id": memory_id}, ensure_ascii=False)}]

    elif name == "extmcp_get_memory":
        mem_id = str(args.get("id", "") or "").strip()
        key = str(args.get("key", "") or "").strip()
        key_prefix = str(args.get("key_prefix", "") or "").strip()
        if not (mem_id or key or key_prefix):
            raise ValueError("provide at least one of: id, key, key_prefix")
        want_history = _as_bool(args.get("history"))
        if want_history and not mem_id:
            raise ValueError("history=true needs an id")
        # Priority id > key > key_prefix. Direct SQL, no touch/activation.
        if mem_id:
            where, params = "id = ?", (mem_id,)
        elif key:
            where, params = "key = ?", (key,)
        else:
            where, params = "key LIKE ?", (key_prefix + "%",)
        with store._lock:
            rows = store.conn.execute(
                f"SELECT * FROM memories WHERE {where} "
                "ORDER BY updated_at DESC LIMIT 10",
                params,
            ).fetchall()
        recs = [store._row_to_record(r) for r in rows]
        items = [
            {
                "id": r.id, "key": r.key, "content": r.content,
                "category": r.category, "tier": r.tier, "tier_until": r.tier_until,
                "importance": r.importance, "pinned": r.pinned,
                "resolved": r.resolved, "digested": r.digested,
                "valence": r.valence, "arousal": r.arousal,
                "created_at": r.created_at, "updated_at": r.updated_at,
                "next_due": r.next_due,
                "author": r.author or None,
                "decay_score": _calc_decay_score(r),
                "relations": store.relations_of(r.id),
                "old_versions": store.history_count(r.id),
                **({"history": store.history_of(r.id)} if want_history else {}),
            }
            for r in recs
        ]
        return [{"type": "text", "text": json.dumps(
            {"count": len(items), "items": items}, ensure_ascii=False,
        )}]

    elif name == "extmcp_set_tier":
        memory_id = str(args.get("id", "") or "").strip()
        if not memory_id:
            raise ValueError("id is required")
        tier = args.get("tier")
        if tier is None:
            raise ValueError("tier is required")
        tier = str(tier).strip()
        if tier not in VALID_TIERS:
            raise ValueError(
                f"invalid tier: {tier!r} (valid: {sorted(VALID_TIERS)})"
            )
        # tier_until only meaningful for watch; cleared otherwise.
        tier_until = ""
        if tier == "watch":
            until_days = args.get("until_days")
            days = WATCH_DEFAULT_DAYS if until_days is None else int(until_days)
            tier_until = (
                datetime.now(timezone.utc) + timedelta(days=days)
            ).isoformat()
        now_iso = datetime.now(timezone.utc).isoformat()
        # Narrow UPDATE — never through upsert_memory (which overwrites the whole
        # row and would clobber embedding / activation / emotion).
        with store._lock:
            cur = store.conn.execute(
                "UPDATE memories SET tier=?, tier_until=?, updated_at=? WHERE id=?",
                (tier, tier_until, now_iso, memory_id),
            )
            store.conn.commit()
            found = cur.rowcount > 0
        rec = store.get_memory(memory_id)
        if not found or rec is None:
            return [{"type": "text", "text": json.dumps(
                {"ok": False, "error": f"memory not found: {memory_id}"},
                ensure_ascii=False,
            )}]
        return [{"type": "text", "text": json.dumps({
            "ok": True, "id": rec.id, "key": rec.key,
            "tier": rec.tier, "tier_until": rec.tier_until,
        }, ensure_ascii=False)}]

    elif name == "extmcp_summarize_recent":
        import traceback as _tb
        try:
            limit = max(1, min(30, int(args.get("limit", 10) or 10)))
            recent = store.list_memories(limit=limit)
            if not recent:
                return [{"type": "text", "text": json.dumps(
                    {"ok": False, "error": "no memories available to summarize"},
                    ensure_ascii=False,
                )}]

            memory_block = "\n\n".join(
                f"[{i + 1}] category={r.category} | importance={r.importance} | updated={r.updated_at}\n"
                f"  title: {r.key}\n"
                f"  content: {r.content}"
                for i, r in enumerate(recent)
            )

            prompt = (
                "You organize memories. Below is a set of memories recorded by an AI companion "
                "about what happened between it and its user.\n"
                "Turn them into one warm set of notes. Write the output in Chinese "
                "(Simplified), full-width punctuation.\n\n"
                "=== Narration (very important) ===\n"
                "Tell what has already happened in an objective third person, like the summary "
                "of a diary.\n"
                "Right:\n"
                "- \"Solenme 在 4 月 10 号聊到了自己最近在做的项目\"\n"
                "- \"他们讨论了关于记忆系统的设计思路\"\n"
                "- \"对话中能感受到一种轻松愉快的氛围\"\n"
                "Wrong:\n"
                "- \"我最近在研究 AI\" (no first person)\n"
                "- \"这位朋友最近很忙\" (do not call anyone \"这位朋友\")\n"
                "- \"你最近过得怎么样\" (do not address the reader)\n\n"
                "=== Style ===\n"
                "- Warm and relaxed, like leafing through one's own private notes\n"
                "- Everyday spoken wording, nothing bureaucratic\n"
                "- Say directly what happened; do not judge or analyze the people\n\n"
                "=== Output format (follow strictly) ===\n"
                "The output contains exactly the following 4 sections and nothing else. Each "
                "starts with \"## \"; copy the Chinese headings exactly, and replace the line "
                "under each heading with your text:\n\n"
                "## 最近在聊什么\n"
                "(2-3 sentences: the main topics of recent conversations)\n\n"
                "## 比较重要的事\n"
                "(2-3 sentences: things that came up repeatedly or were stressed)\n\n"
                "## 新鲜事\n"
                "(2-3 sentences: what concretely happened recently)\n\n"
                "## 整体氛围\n"
                "(1-2 sentences: the overall feeling these memories give)\n\n"
                "=== Forbidden ===\n"
                "- Do not use \"我\", \"你\", \"这位朋友\" or similar forms of address\n"
                "- Do not output any memory id string\n"
                "- No preamble, explanation or closing summary\n"
                "- The 4 sections together must not exceed 1200 Chinese characters\n\n"
                f"Here are the {len(recent)} most recent memories (newest update first):\n\n"
                f"{memory_block}\n\n"
                "Now write the notes in Simplified Chinese:"
            )

            if SUMMARIZE_DRY_RUN:
                raw = "## 主要主题\n测试摘要内容。\n\n## 重要关注点\n测试关注点。\n\n## 最新事件\n测试事件。\n\n## 情感基调\n测试基调。"
            else:
                try:
                    raw = _call_ollama(prompt)
                except urllib.error.URLError as e:
                    reason = getattr(e, "reason", e)
                    return [{"type": "text", "text": json.dumps(
                        {
                            "ok": False,
                            "error": f"ollama unreachable: {reason}",
                            "model": OLLAMA_MODEL,
                            "base_url": OLLAMA_BASE_URL,
                        },
                        ensure_ascii=False,
                    )}]

            body = (raw or "").strip()
            truncated = False
            if len(body) > 1200:
                body = body[:1200].rstrip() + "…(已截断)"
                truncated = True

            referenced_ids = [r.id for r in recent]
            id_block = "\n".join(f"- {mid}" for mid in referenced_ids)
            final_text = f"{body}\n\n---\n引用记忆 ID:\n{id_block}"

            # Summarising counts as recall — refresh activation + ripple to ±48h neighbours.
            for mid in referenced_ids:
                try:
                    store.touch_memory(mid)
                except Exception as _e:
                    sys.stderr.write(f"[memory-mcp] touch_memory({mid}) failed: {_e}\n")

            return [{"type": "text", "text": json.dumps({
                "ok": True,
                "model": OLLAMA_MODEL,
                "memory_count": len(recent),
                "memory_ids": referenced_ids,
                "char_count": len(body),
                "truncated": truncated,
                "summary": final_text,
                "activated": len(referenced_ids),
            }, ensure_ascii=False)}]

        except Exception as _exc:
            _trace = _tb.format_exc()
            sys.stderr.write(f"[memory-mcp] summarize_recent error:\n{_trace}\n")
            sys.stderr.flush()
            return [{"type": "text", "text": json.dumps({
                "ok": False,
                "error": f"{type(_exc).__name__}: {_exc}",
                "traceback": _trace,
            }, ensure_ascii=False)}]

    elif name == "extmcp_random_memories":
        count = random.randint(4, 10)
        results = store.random_memories(count)
        items = [
            {"id": r.id, "key": r.key, "content": r.content,
             "category": r.category, "importance": r.importance,
             "tier": r.tier, "updated_at": r.updated_at,
             **({"author": r.author} if r.author else {})}
            for r in results
        ]
        payload = {"requested": count, "count": len(items), "items": items}
        # Scent easter egg: lazily rolls the dice inside; adds "scent" only on a
        # successful smell. Missing field == backward-compatible normal output.
        scent = _maybe_generate_scent(store, results)
        if scent:
            payload["scent"] = scent
        return [{"type": "text", "text": json.dumps(
            payload, ensure_ascii=False,
        )}]

    elif name == "extmcp_dream":
        # category='digest' excluded (2026-08-30): the rollup summaries are
        # already surfaced unconditionally by breath's CHRONICLE strip, and they
        # are re-written in batches, so they would otherwise flood the
        # "10 most recently updated" window and drown the raw memories dream
        # exists to look at. They stay reachable through search / get_memory.
        try:
            window = int(args.get("window", 10) if args.get("window") is not None else 10)
        except (TypeError, ValueError):
            raise ValueError("window must be an integer (2-40)") from None
        window = max(2, min(40, window))
        min_sim_arg = args.get("min_sim")
        if min_sim_arg is None:
            min_sim = 0.5
        else:
            try:
                min_sim = float(min_sim_arg)
            except (TypeError, ValueError):
                raise ValueError("min_sim must be a number between 0 and 1") from None
            if not (0.0 <= min_sim <= 1.0):
                raise ValueError("min_sim must be between 0 and 1")
        with store._lock:
            rows = store.conn.execute(
                "SELECT * FROM memories WHERE memory_kind='long_term' AND pinned=0 AND digested=0 "
                "AND COALESCE(category,'') <> ? "
                "ORDER BY updated_at DESC LIMIT ?",
                (BREATH_CHRONICLE_CATEGORY, window),
            ).fetchall()
        recs = [store._row_to_record(r) for r in rows]
        if not recs:
            return [{"type": "text", "text": json.dumps(
                {"ok": False, "error": "no memories available"}, ensure_ascii=False
            )}]

        for rec in recs:
            rec.decay_score = _calc_decay_score(rec)

        # Load embeddings for similarity search
        with store._lock:
            emb_rows = store.conn.execute(
                "SELECT id, embedding FROM memories "
                "WHERE memory_kind='long_term' AND pinned=0 AND digested=0 AND length(embedding)>0 "
                "AND COALESCE(category,'') <> ? "
                "ORDER BY updated_at DESC LIMIT ?",
                (BREATH_CHRONICLE_CATEGORY, window),
            ).fetchall()
        emb_map: dict[str, list] = {r["id"]: _unpack_embedding(r["embedding"]) for r in emb_rows}

        # Pairs already linked in memory_relations (either rel, either
        # direction) are known to belong together — skip them so dream spends
        # its one slot on an unfiled pair.
        linked: set[frozenset] = set()
        if emb_map:
            _ids = list(emb_map.keys())
            _ph = ",".join("?" * len(_ids))
            with store._lock:
                for a, b in store.conn.execute(
                    f"SELECT src_id, dst_id FROM memory_relations "
                    f"WHERE src_id IN ({_ph}) AND dst_id IN ({_ph})",
                    tuple(_ids) + tuple(_ids),
                ).fetchall():
                    linked.add(frozenset((str(a), str(b))))
            # Siblings of one same_event group have no direct edge (both point
            # at the main) but are just as filed — skip them too.
            _root = {mid: store.resolve_main(mid) for mid in _ids}
            for i_, a in enumerate(_ids):
                for b in _ids[i_ + 1:]:
                    if _root[a] == _root[b]:
                        linked.add(frozenset((a, b)))

        best_pair: Optional[tuple] = None
        best_sim = 0.0
        ids_with_emb = list(emb_map.keys())
        skipped_linked = 0
        for i in range(len(ids_with_emb)):
            for j in range(i + 1, len(ids_with_emb)):
                if frozenset((ids_with_emb[i], ids_with_emb[j])) in linked:
                    skipped_linked += 1
                    continue
                sim = _cosine_similarity(emb_map[ids_with_emb[i]], emb_map[ids_with_emb[j]])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (ids_with_emb[i], ids_with_emb[j])

        rec_map = {r.id: r for r in recs}
        lines = [f"# Dream: memory self-review\n\n{len(recs)} memories analyzed\n"]
        if skipped_linked:
            lines.append(f"(skipped {skipped_linked} already linked pairs)\n")

        if best_pair and best_sim > min_sim:
            lines.append(f"## Strongest pair (similarity {best_sim:.3f})\n")
            for mid in best_pair:
                if mid in rec_map:
                    r = rec_map[mid]
                    lines.append(
                        f"**{r.key}** id={r.id} {_author_tag(r)}"
                        f"[V{r.valence:.2f}/A{r.arousal:.2f} decay={r.decay_score:.4f}]"
                    )
                    lines.append(f"> {r.content[:400]}\n")
            # Actionable suggestion for the pair (ids included so it can be acted on)
            r1 = rec_map.get(best_pair[0])
            r2 = rec_map.get(best_pair[1])
            if best_sim > 0.85:
                suggestion = "merge"
            elif r1 and r2 and (r1.resolved != r2.resolved):
                suggestion = "sync resolve"
            else:
                suggestion = "keep"
            lines.append(
                f"→ suggestion: {suggestion} | ids: {best_pair[0]}, {best_pair[1]}\n"
            )
            # Author signal — annotation only, never an automatic link.
            if r1 and r2 and r1.author and r2.author:
                if r1.author != r2.author:
                    lines.append(
                        f"> Different authors ({r1.author} / {r2.author}): two loops may each have "
                        "recorded the same event → if so, use "
                        "extmcp_link_memory(rel='same_event') to attach the non-main entry "
                        "to the main one.\n"
                    )
                else:
                    lines.append(
                        f"> Same author ({r1.author}): more likely a repeat or a continuation by "
                        "one writer → consider merging, or mark old and new with "
                        "supersedes.\n"
                    )
            lines.append(
                "> These two memories are close in meaning. Consider merging them, marking one "
                "resolved, or writing down a new impression with extmcp_save_memory.\n"
            )
        else:
            lines.append(
                f"(no pair with similarity >{min_sim:g} among these memories, or embeddings are not ready yet)\n"
            )

        lines.append("## All memories in this window\n")
        for rec in recs:
            lines.append(
                f"- **[{rec.key}]** id={rec.id} {_author_tag(rec)}"
                f"V{rec.valence:.2f}/A{rec.arousal:.2f} "
                f"decay={rec.decay_score:.4f} "
                f"resolved={rec.resolved} digested={rec.digested}"
            )
            lines.append(f"  {rec.content[:400]}\n")

        lines.append(
            "---\n"
            "- `extmcp_save_memory` with `resolved=true` or `digested=true` greatly lowers the decay weight.\n"
            "- `extmcp_save_memory` with `pinned=true` pins a memory permanently (decay_score=999)."
        )
        return [{"type": "text", "text": "\n".join(lines)}]

    elif name == "extmcp_grow":
        content = str(args.get("content", "")).strip()
        if not content:
            raise ValueError("content is required")
        session_id = str(args.get("session_id", "")).strip()
        grow_author = _explicit_author(args) or _default_author()

        if len(content) < 30:
            memory_id = f"mem_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
            store.upsert_memory(
                memory_id=memory_id,
                key=content[:50],
                content=content,
                session_id=session_id,
                author=grow_author or None,
            )

            def _bg_short(mid: str, txt: str) -> None:
                emb = _call_ollama_embedding(txt)
                v, a = _analyze_emotion(txt)
                with store._lock:
                    store.conn.execute(
                        "UPDATE memories SET embedding=?, valence=?, arousal=? WHERE id=?",
                        (_pack_embedding(emb), v, a, mid),
                    )
                    store.conn.commit()
                if emb:
                    store._mark_emb_dirty()

            threading.Thread(target=_bg_short, args=(memory_id, content), daemon=True).start()
            return [{"type": "text", "text": json.dumps(
                {"ok": True, "mode": "direct", "count": 1, "ids": [memory_id]},
                ensure_ascii=False,
            )}]

        if len(content) > 3000:
            raise ValueError(
                f"grow reads at most 3000 characters and got {len(content)}; nothing was "
                "saved. Send it in parts, or store the full text with extmcp_save_memory."
            )

        split_prompt = (
            "You organize memories. Split the diary entry or long text below into 2-6 "
            "independent memory records.\n"
            "Each record has: key (short title, at most 20 characters), content (the details), "
            "category (one of preference/promise/event/anniversary/emotion/habit/boundary/other), "
            "importance (0.0~1.0), valence (0.0~1.0, emotional tone, 0 = negative, 1 = positive), "
            "arousal (0.0~1.0, activation level, 0 = calm, 1 = agitated or excited).\n"
            "Keep each piece in the source language (key and content); do not translate.\n"
            "Output a pure JSON array only, with no explanation:\n"
            '[{"key":"...","content":"...","category":"...","importance":0.7,"valence":0.6,"arousal":0.4}]\n\n'
            f"Text:\n{content[:3000]}"
        )

        try:
            raw = _call_ollama(split_prompt)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
            items = json.loads(cleaned)
            if not isinstance(items, list):
                items = [items]
        except Exception as e:
            return [{"type": "text", "text": json.dumps(
                {"ok": False, "error": f"split failed, nothing saved: {e}"}, ensure_ascii=False
            )}]
        try:
            items = [i for i in items[:6]
                     if isinstance(i, dict) and str(i.get("content", "")).strip()]
            for i in items:
                for f_, d_ in (("importance", 0.5), ("valence", 0.5), ("arousal", 0.3)):
                    i[f_] = float(d_ if i.get(f_) is None else i[f_])
        except (TypeError, ValueError) as e:
            raise ValueError(f"split returned bad numbers, nothing saved: {e}") from None
        if not items:
            raise ValueError("split returned no usable records; nothing was saved")

        saved_ids: list[str] = []
        for item in items[:6]:
            if not isinstance(item, dict):
                continue
            item_content = str(item.get("content", "")).strip()
            if not item_content:
                continue
            memory_id = f"mem_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}_{random.randint(1000, 9999)}"
            store.upsert_memory(
                memory_id=memory_id,
                key=str(item.get("key", ""))[:60] or "untitled",
                content=item_content,
                category=str(item.get("category", "other")),
                importance=max(0.0, min(1.0, float(item.get("importance", 0.5)))),
                valence=max(0.0, min(1.0, float(item.get("valence", 0.5)))),
                arousal=max(0.0, min(1.0, float(item.get("arousal", 0.3)))),
                session_id=session_id,
                author=grow_author or None,
            )
            saved_ids.append(memory_id)

            def _bg_emb(mid: str, txt: str) -> None:
                emb = _call_ollama_embedding(txt)
                if emb:
                    with store._lock:
                        store.conn.execute(
                            "UPDATE memories SET embedding=? WHERE id=?",
                            (_pack_embedding(emb), mid),
                        )
                        store.conn.commit()
                    store._mark_emb_dirty()

            threading.Thread(target=_bg_emb, args=(memory_id, item_content), daemon=True).start()

        return [{"type": "text", "text": json.dumps(
            {"ok": True, "mode": "split", "count": len(saved_ids), "ids": saved_ids},
            ensure_ascii=False,
        )}]

    elif name == "extmcp_recall_session":
        session_id = str(args.get("session_id", "")).strip()
        if not session_id:
            raise ValueError("session_id is required")
        with store._lock:
            rows = store.conn.execute(
                "SELECT * FROM memories WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        recs = [store._row_to_record(r) for r in rows]
        # Recalling a session counts as touching every fragment in it — keeps
        # them out of the prune-daemon's 90-day cleanup window. Quiet failure
        # tolerated since touch is best-effort here (recall_session itself must
        # always return successfully).
        for rec in recs:
            try:
                store.touch_memory(rec.id)
            except Exception:
                pass
        items = [
            {
                "id": r.id, "key": r.key, "content": r.content,
                "category": r.category, "importance": r.importance,
                "created_at": r.created_at,
                "valence": r.valence, "arousal": r.arousal,
                "pinned": r.pinned, "resolved": r.resolved,
                **({"author": r.author} if r.author else {}),
            }
            for r in recs
        ]
        span = ""
        if items:
            span = f"{items[0]['created_at']} → {items[-1]['created_at']}"
        return [{"type": "text", "text": json.dumps({
            "session_id": session_id,
            "count": len(items),
            "time_span": span,
            "items": items,
        }, ensure_ascii=False)}]

    elif name == "extmcp_breath":
        limit = max(1, min(20, int(args.get("limit", 10) or 10)))
        text, ref_ids = _compose_breath_output(
            store,
            limit=limit,
            do_touch=True,
            touch_weight=0.3,
            cooldown_hours=6.0,
        )
        return [{"type": "text", "text": json.dumps({
            "ok": True,
            "count": len(ref_ids),
            "ids": ref_ids,
            "breath": text,
        }, ensure_ascii=False)}]

    elif name == "extmcp_session_preview":
        limit = max(1, min(30, int(args.get("limit", 10) or 10)))
        result = fetch_session_preview(limit=limit)
        return [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]

    elif name == "extmcp_send_to_backend":
        message = str(args.get("message", "")).strip()
        if not message:
            return [{"type": "text", "text": json.dumps(
                {"ok": False, "error": "message is empty"}, ensure_ascii=False)}]
        source = str(args.get("source", "") or "").strip()
        priority = "urgent" if args.get("urgent") else "normal"
        now_iso = datetime.now(timezone.utc).isoformat()
        with store._lock:
            cur = store.conn.execute(
                "INSERT INTO backend_inbox "
                "(created_at, source, message, status, priority) "
                "VALUES (?, ?, ?, 'pending', ?)",
                (now_iso, source, message, priority),
            )
            store.conn.commit()
            row_id = cur.lastrowid
        return [{"type": "text", "text": json.dumps(
            {"ok": True, "inbox_id": row_id, "status": "pending",
             "priority": priority},
            ensure_ascii=False)}]

    elif name == "extmcp_associate_config":
        # No args → pure read. Anything supplied is clamped, never rejected:
        # a switch that argues back is a switch nobody flips.
        enabled_arg = args.get("enabled")
        max_arg = args.get("max_items")
        enabled = None if enabled_arg is None else bool(enabled_arg)
        changed = enabled is not None or max_arg is not None
        if changed:
            state = _associate_set_config(
                store, enabled=enabled, max_items=max_arg)
        else:
            state = _associate_get_config(store)
        note = (
            "Associative surfacing is on: each background user message has about a 15% chance "
            f"of triggering a search; a hit surfaces a random 1-{state['max_items']} old memories."
            if state["enabled"] else
            "Associative surfacing is off: /associate always answers empty and the hook does nothing."
        )
        return [{"type": "text", "text": json.dumps({
            "ok": True,
            "updated": changed,
            "enabled": state["enabled"],
            "max_items": state["max_items"],
            "max_items_range": [ASSOCIATE_MAX_ITEMS_MIN, ASSOCIATE_MAX_ITEMS_MAX],
            "note": note,
        }, ensure_ascii=False)}]

    else:
        raise ValueError(f"unknown tool: {name}")


# ---------------------------------------------------------------------------
# JSON-RPC dispatch (shared by stdio and HTTP)
# ---------------------------------------------------------------------------

def _dispatch(
    store: MemoryStore,
    msg: Dict[str, Any],
    client_name: str = "",
    author: str = "",
) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC message. Returns a response dict, or None for notifications.

    `author` is the transport-level default writer tag for this request (HTTP:
    X-Memory-Author header / ?author= query). It is exposed to handle_tool via
    the _REQUEST_AUTHOR ContextVar for the duration of the call only; an
    explicit `author` tool argument still wins, MEMORY_AUTHOR env is the
    fallback (see _default_author).

    `client_name` is whatever the client called itself at handshake time; it
    only affects which tools get *advertised* (see _visible_tools). Calls are
    never gated on it — a client that already knows a tool's name may use it.
    """
    method = msg.get("method", "")
    request_id = msg.get("id")
    params = msg.get("params", {})

    if request_id is None:
        return None

    if method == "initialize":
        return _response(request_id, {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "memory-mcp", "version": "0.2.0"},
        })

    elif method == "tools/list":
        return _response(request_id, {"tools": _visible_tools(client_name)})

    elif method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments", {})
        sys.stderr.write(f"[memory-mcp] tools/call: {tool_name} args={tool_args}\n")
        sys.stderr.flush()
        _author_token = _REQUEST_AUTHOR.set(_normalize_author(author))
        try:
            content = handle_tool(store, tool_name, tool_args)
            sys.stderr.write(f"[memory-mcp] tools/call OK: {tool_name}, content_len={len(json.dumps(content, ensure_ascii=False))}\n")
            sys.stderr.flush()
            return _response(request_id, {"content": content})
        except Exception as e:
            import traceback
            sys.stderr.write(f"[memory-mcp] tools/call EXCEPTION: {tool_name}\n{traceback.format_exc()}\n")
            sys.stderr.flush()
            return _response(request_id, {
                "content": [{"type": "text", "text": str(e)}],
                "isError": True,
            })
        finally:
            _REQUEST_AUTHOR.reset(_author_token)

    else:
        return _error(request_id, -32601, f"Method not found: {method}")


# ---------------------------------------------------------------------------
# Stdio transport
# ---------------------------------------------------------------------------

def _run_stdio(store: MemoryStore) -> None:
    client_name = ""  # one connection per process, so one name is enough
    while True:
        msg = _read_message(sys.stdin.buffer)
        if msg is None:
            break
        if msg.get("method") == "initialize":
            client_name = _client_name_from_params(msg.get("params"))
        resp = _dispatch(store, msg, client_name=client_name)
        if resp is not None:
            _write_message(resp)


# ---------------------------------------------------------------------------
# HTTP transport (Streamable HTTP for MCP + legacy JSON-RPC)
# ---------------------------------------------------------------------------

def _run_http(store: MemoryStore, host: str, port: int, open_browser: bool = False) -> None:
    import time as _time
    from http.server import HTTPServer, BaseHTTPRequestHandler
    from socketserver import ThreadingMixIn

    _sessions: Dict[str, float] = {}
    # sid -> clientInfo.name from the handshake. Kept beside _sessions rather
    # than folded into it so the existing float-valued contract stays intact.
    _session_clients: Dict[str, str] = {}
    _sessions_lock = threading.Lock()

    class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    class McpHandler(BaseHTTPRequestHandler):

        def parse_request(self) -> bool:
            """Refuse public and cross-site requests before any handler, whatever the verb."""
            if not super().parse_request():
                return False
            if TUNNEL_SECRET:   # log_request prints this line
                self.requestline = self.requestline.replace(TUNNEL_SECRET, "<secret>")
            why = (_tunnel_verdict(self.headers, self.path, TUNNEL_ALLOW, TUNNEL_SECRET)
                   or _browser_verdict(self.headers, LOCAL_HOSTS))
            if not why:
                if TUNNEL_SECRET and _via_tunnel(self.headers):
                    self.path = self.path.replace(f"/mcp/{TUNNEL_SECRET}", "/mcp", 1)
                return True
            self.close_connection = True
            sys.stderr.write(f"[memory-mcp] refused request: {why}\n")
            # 404 on a wrong path: claude.ai probes /.well-known/ and must read "no sign-in here"
            self._send_json(404 if why.startswith("path ") else 403, {"error": "forbidden"})
            return False

        def _request_author(self) -> str:
            """Per-request default writer tag: X-Memory-Author header, else
            ?author= on the URL (for clients that cannot set headers)."""
            hdr = self.headers.get("X-Memory-Author", "") or ""
            if hdr.strip():
                return _normalize_author(hdr)
            if "?" in self.path:
                qs = urllib.parse.parse_qs(self.path.split("?", 1)[1])
                return _normalize_author((qs.get("author") or [""])[0])
            return ""

        # ---- Streamable HTTP /mcp ----------------------------------------

        def _handle_mcp_post(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
            try:
                msg = json.loads(body.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                err = json.dumps({
                    "jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(err)
                return

            messages = msg if isinstance(msg, list) else [msg]
            has_requests = any(m.get("id") is not None for m in messages)

            sid = self.headers.get("Mcp-Session-Id", "")
            req_author = self._request_author()

            if not has_requests:
                with _sessions_lock:
                    client_name = _session_clients.get(sid, "")
                for m in messages:
                    _dispatch(store, m, client_name=client_name, author=req_author)
                self.send_response(202)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                return

            extra_headers: Dict[str, str] = {"Access-Control-Allow-Origin": "*"}
            responses = []
            for m in messages:
                if m.get("method") == "initialize":
                    sid = os.urandom(16).hex()
                    with _sessions_lock:
                        _sessions[sid] = _time.time()
                        _session_clients[sid] = _client_name_from_params(
                            m.get("params"))
                    extra_headers["Mcp-Session-Id"] = sid
                with _sessions_lock:
                    client_name = _session_clients.get(sid, "")
                resp = _dispatch(store, m, client_name=client_name,
                                 author=req_author)
                if resp is not None:
                    responses.append(resp)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            for k, v in extra_headers.items():
                self.send_header(k, v)
            self.end_headers()

            for resp in responses:
                data = json.dumps(resp, ensure_ascii=False)
                try:
                    self.wfile.write(f"event: message\ndata: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    return

        def _handle_mcp_get(self) -> None:
            """Long-lived SSE stream for server-initiated messages (heartbeat only)."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    _time.sleep(30)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                pass

        def _handle_mcp_delete(self) -> None:
            sid = self.headers.get("Mcp-Session-Id", "")
            if sid:
                with _sessions_lock:
                    _sessions.pop(sid, None)
                    _session_clients.pop(sid, None)
            self.send_response(200)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def _handle_breath_hook(self) -> None:
            """GET /breath-hook — pinned + top unresolved by decay_score.

            Read-only: does NOT touch memories. Auto-trigger (SessionStart) must not
            create a self-amplifying feedback loop. The explicit extmcp_breath tool
            applies a discounted touch instead.
            """
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            limit = 10
            for kv in qs.split("&"):
                if kv.startswith("limit="):
                    try:
                        limit = max(1, min(20, int(kv[6:])))
                    except ValueError:
                        pass
            # budget=0 → unlimited. The injector renders this incrementally
            # (memory_state.json), so a truncated payload would permanently hide
            # whatever fell off the end; the old 3000-char cap also swallowed
            # whole segments (header rendered, rows cut).
            text, _ = _compose_breath_output(
                store, limit=limit, do_touch=False, budget=0)
            body = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _handle_associate(self) -> None:
            """GET /associate?q=<text>[&limit=N] — 联想浮现 (passive RAG).

            Activation-free for the active layers, same reasoning as
            /breath-hook: the consumer is an automatic hook, so surfacing must
            not amplify what breath already curates. Sunken rows (seabed /
            archive) are the exception and pay ASSOCIATE_SEABED_TOUCH — the
            hook is the only light that ever reaches them.
            Returns text/plain, one line per memory; 204 whenever
            nothing comes back — switch off, no survivors, or a bad day for the
            retriever all look identical to the caller, deliberately.

            `limit` is one request's ceiling, not a setting: it can only lower
            the server's max_items, never raise it, and omitting it simply
            defers to policy. The enable switch stays the server's alone.
            """
            qs = urllib.parse.parse_qs(
                self.path.split("?", 1)[1] if "?" in self.path else ""
            )
            query = (qs.get("q", [""])[0] or "").strip()
            raw_limit = qs.get("limit", [None])[0]

            if not query:
                self._send_json(400, {"ok": False, "error": "q is required"})
                return

            try:
                text = _compose_associate_output(
                    store, query=query, limit=raw_limit)
            except Exception as exc:  # never 500 into a hook
                sys.stderr.write(f"[associate] failed: {exc!r}\n")
                sys.stderr.flush()
                text = ""

            if not text:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                return

            body = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

        # ---- Phone status endpoints ------------------------------------------

        # Chinese key → English column mapping for iOS Shortcuts
        _ZH_KEY_MAP = {
            "电量": "battery_level",
            "battery_level": "battery_level",
            "充电中": "battery_charging",
            "battery_charging": "battery_charging",
            "正在使用": "current_app",
            "current_app": "current_app",
            "屏幕使用时间": "screen_time_minutes",
            "screen_time_minutes": "screen_time_minutes",
            "当前位置": "location",
            "location": "location",
            "天气状况": "weather",
            "天气": "weather",
            "weather": "weather",
            "温度": "temperature",
            "temperature": "temperature",
            "日程": "calendar_events",
            "提醒事项": "calendar_events",
            "calendar_events": "calendar_events",
            "步数": "steps",
            "steps": "steps",
            "睡眠": "sleep_hours",
            "sleep_hours": "sleep_hours",
            "心率": "heart_rate",
            "heart_rate": "heart_rate",
            "设备已锁定": "device_locked",
            "device_locked": "device_locked",
            "专注模式": "focus_mode",
            "focus_mode": "focus_mode",
            "当前歌曲": "now_playing",
            "正在播放": "now_playing",
            "now_playing": "now_playing",
            "信息截止时间": "timestamp",
            " battery_charging": "battery_charging",
        }

        def _normalize_phone_data(self, raw: dict) -> dict:
            """Unwrap nested envelope and map Chinese keys to English columns."""
            data = dict(raw)

            # Unwrap nested envelope from iOS Shortcuts.
            # The key varies: "phone-status", "手机状态", or other single-key wrappers.
            _ENVELOPE_KEYS = {"phone-status", "手机状态", "phone_status"}
            for ek in _ENVELOPE_KEYS:
                if ek in data and isinstance(data[ek], str):
                    try:
                        inner = json.loads(data[ek])
                        if isinstance(inner, dict):
                            data = inner
                            break
                    except (json.JSONDecodeError, TypeError):
                        pass
            # Fallback: if there's exactly one key whose value is a JSON string, unwrap it
            if len(data) == 1:
                sole_key = next(iter(data))
                if isinstance(data[sole_key], str):
                    try:
                        inner = json.loads(data[sole_key])
                        if isinstance(inner, dict):
                            data = inner
                    except (json.JSONDecodeError, TypeError):
                        pass

            # Map Chinese/mixed keys to canonical English column names
            norm: dict = {}
            for k, v in data.items():
                eng = self._ZH_KEY_MAP.get(k)
                if eng:
                    norm[eng] = v
                else:
                    norm[k] = v

            # Parse weather string like "17°C and Sunny" into temperature + weather
            wx = norm.get("weather", "")
            if isinstance(wx, str) and "°" in wx and norm.get("temperature") is None:
                import re
                m = re.search(r"(-?\d+(?:\.\d+)?)\s*°", wx)
                if m:
                    norm["temperature"] = float(m.group(1))
                    # strip the temp part from weather description
                    desc = re.sub(r"-?\d+(?:\.\d+)?\s*°\s*C?\s*(and\s*)?", "", wx).strip()
                    if desc:
                        norm["weather"] = desc

            # Shortcut string concat leaves stray leading separators ("，晴")
            if isinstance(norm.get("weather"), str):
                norm["weather"] = norm["weather"].strip().lstrip("，, ").strip()

            # Sanity bounds: shortcut health-sample math sometimes explodes
            # (multi-day sums, duplicate iPhone+Watch sources — 316152 steps
            # has really happened). Garbage is dropped from the structured
            # columns but survives verbatim in raw_json.
            for key, lo, hi in (("steps", 0, 100000), ("heart_rate", 20, 250)):
                v = norm.get(key)
                if v is None:
                    continue
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    norm[key] = None
                    continue
                if not (lo <= f <= hi):
                    norm[key] = None

            # Chinese timestamp ("2026年7月12日 11:40") -> ISO with local tz,
            # so the injector's "N minutes ago" math works.
            ts = norm.get("timestamp")
            if isinstance(ts, str) and "年" in ts:
                import re
                m = re.search(
                    r"(\d{4})年(\d{1,2})月(\d{1,2})日\s*(\d{1,2}):(\d{2})", ts
                )
                if m:
                    y, mo, d, h, mi = (int(g) for g in m.groups())
                    try:
                        norm["timestamp"] = datetime(
                            y, mo, d, h, mi
                        ).astimezone().isoformat()
                    except ValueError:
                        pass

            return norm

        def _handle_phone_status_post(self) -> None:
            """POST /phone-status — receive phone state from iOS Shortcuts.

            Accepts both flat JSON and the nested {"phone-status": "..."} format
            that iOS Shortcuts produces. Keys can be in English or Chinese.
            """
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
            try:
                raw = json.loads(body.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.send_response(400)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(b'{"error":"invalid JSON"}')
                return

            if not isinstance(raw, dict):
                self._send_json(400, {"error": "expected a JSON object"})
                return
            data = {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                for k, v in self._normalize_phone_data(raw).items()
            }
            ts = data.get("timestamp") or datetime.now(timezone.utc).isoformat()

            # Tri-state lock flag: NULL = not reported, else 0/1.
            # Shortcuts may send a bool or a localized string.
            dl_raw = data.get("device_locked")
            if dl_raw is None:
                device_locked = None
            elif isinstance(dl_raw, str):
                device_locked = (
                    0 if dl_raw.strip() in ("", "0", "false", "False", "否", "no")
                    else 1
                )
            else:
                device_locked = 1 if dl_raw else 0

            with store._lock:
                store.conn.execute(
                    """INSERT INTO phone_status
                       (timestamp, battery_level, battery_charging, current_app,
                        screen_time_minutes, location, weather, temperature,
                        calendar_events, steps, sleep_hours, heart_rate,
                        focus_mode, device_locked, now_playing, raw_json)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        ts,
                        data.get("battery_level"),
                        1 if data.get("battery_charging") else 0,
                        data.get("current_app"),
                        data.get("screen_time_minutes"),
                        data.get("location"),
                        data.get("weather"),
                        data.get("temperature"),
                        data.get("calendar_events"),
                        data.get("steps"),
                        data.get("sleep_hours"),
                        data.get("heart_rate"),
                        data.get("focus_mode"),
                        device_locked,
                        (data.get("now_playing") or "").strip() or None,
                        # Wire-format body, pre-normalization: the one place
                        # to see exactly what the shortcut sent (debugging
                        # envelope/key issues). Normalized values live in the
                        # structured columns.
                        body.decode("utf-8", errors="replace"),
                    ),
                )
                store.conn.execute(
                    "DELETE FROM phone_status WHERE id NOT IN "
                    "(SELECT id FROM phone_status ORDER BY id DESC LIMIT 1500)"
                )
                store.conn.commit()

            out = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(out)

        def _handle_phone_status_get(self) -> None:
            """GET /phone-status — return the most recent phone status row."""
            with store._lock:
                row = store.conn.execute(
                    "SELECT * FROM phone_status ORDER BY id DESC LIMIT 1"
                ).fetchone()
            if not row:
                out = b'{"error":"no data"}'
                self.send_response(404)
            else:
                out = json.dumps(
                    {k: row[k] for k in row.keys()},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(out)

        def _handle_phone_event_post(self) -> None:
            """POST /phone-event — one event from an iOS Shortcuts automation.

            Body: JSON {"event": "alarm_stopped", "detail": "..."} (detail
            optional). A bare string body is tolerated and treated as the
            event name. Timestamp is stamped server-side.
            """
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
            try:
                raw = json.loads(body.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Tolerate a plain-text body: treat it as the event name.
                raw = body.decode("utf-8", errors="replace").strip()

            if isinstance(raw, str):
                data = {"event": raw}
            elif isinstance(raw, dict):
                data = raw
            else:
                data = {}

            event = str(data.get("event") or "").strip()
            if not event:
                out = b'{"error":"missing event field"}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(out)
                return

            detail = data.get("detail")
            ts = datetime.now(timezone.utc).isoformat()
            with store._lock:
                store.conn.execute(
                    "INSERT INTO phone_events (timestamp, event, detail) "
                    "VALUES (?,?,?)",
                    # Generous detail cap: screen_share events carry a whole
                    # screen's OCR text, consumed on demand via GET.
                    (ts, event[:100], str(detail)[:2000] if detail else None),
                )
                store.conn.execute(
                    "DELETE FROM phone_events WHERE id NOT IN "
                    "(SELECT id FROM phone_events ORDER BY id DESC LIMIT 500)"
                )
                store.conn.commit()

            out = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(out)

        def _handle_phone_event_get(self) -> None:
            """GET /phone-event?hours=48&limit=20 — recent events, newest first."""
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            try:
                hours = float(qs.get("hours", ["48"])[0])
            except ValueError:
                hours = 48.0
            try:
                limit = int(qs.get("limit", ["20"])[0])
            except ValueError:
                limit = 20
            since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()

            with store._lock:
                rows = store.conn.execute(
                    "SELECT timestamp, event, detail FROM phone_events "
                    "WHERE timestamp >= ? ORDER BY id DESC LIMIT ?",
                    (since, max(1, min(limit, 100))),
                ).fetchall()
            out = json.dumps(
                {"events": [
                    {"timestamp": r["timestamp"], "event": r["event"],
                     "detail": r["detail"]}
                    for r in rows
                ]},
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(out)

        # ---- Screen peek (agent-initiated screenshot) --------------------
        # Reverse channel: the backstage agent sends a trigger mail, Sol's
        # iPhone "on receiving email" automation screenshots and POSTs here.
        # Files are named {ms}_{uuid}.png so lexical order == time order;
        # no metadata file needed.

        _PEEK_DIR = Path(__file__).resolve().parent / "peeks"
        _PEEK_MAX_KEEP = 10
        _PEEK_MAX_BYTES = 30 * 1024 * 1024
        _peek_lock = threading.Lock()

        @classmethod
        def _peek_files(cls) -> list:
            if not cls._PEEK_DIR.exists():
                return []
            return sorted(cls._PEEK_DIR.glob("*.png"))

        def _handle_peek_post(self) -> None:
            """POST /peek — body is the raw screenshot image."""
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > self._PEEK_MAX_BYTES:
                out = b'{"ok":false,"error":"empty or oversized body"}'
                self.send_response(400)
            else:
                body = self.rfile.read(length)
                fname = f"{int(_time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png"
                with self._peek_lock:
                    self._PEEK_DIR.mkdir(exist_ok=True)
                    (self._PEEK_DIR / fname).write_bytes(body)
                    for old in self._peek_files()[:-self._PEEK_MAX_KEEP]:
                        try:
                            old.unlink()
                        except OSError:
                            pass
                out = json.dumps({"ok": True, "file": fname}).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(out)

        def _handle_peek_latest(self) -> None:
            """GET /peek/latest — newest screenshot's paths and freshness."""
            files = self._peek_files()
            if not files:
                out = b'{"error":"no screenshots"}'
                self.send_response(404)
            else:
                newest = files[-1]
                try:
                    ts_ms = int(newest.name.split("_")[0])
                except ValueError:
                    ts_ms = int(newest.stat().st_mtime * 1000)
                win_path = str(newest)
                drive = win_path[0].lower()
                wsl_path = f"/mnt/{drive}{win_path[2:]}".replace("\\", "/")
                out = json.dumps({
                    "file": newest.name,
                    "ts_ms": ts_ms,
                    "age_seconds": round(_time.time() - ts_ms / 1000, 1),
                    "win_path": win_path,
                    "wsl_path": wsl_path,
                }).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(out)

        # ---- Legacy / endpoint (backward compat) -------------------------

        def _handle_legacy_post(self) -> None:
            # No session layer here, so no handshake identity: tools/list over
            # the legacy endpoint always gets the conservative (hidden) view.
            _t0 = _time.monotonic()
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
            try:
                msg = json.loads(body.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"invalid JSON"}')
                return

            req_author = self._request_author()
            if isinstance(msg, list):
                results = []
                for m in msg:
                    r = _dispatch(store, m, author=req_author)
                    if r is not None:
                        results.append(r)
                out = json.dumps(results, ensure_ascii=True).encode("utf-8") if results else b"[]"
            else:
                resp = _dispatch(store, msg, author=req_author)
                if resp is None:
                    self.send_response(204)
                    self.end_headers()
                    return
                out = json.dumps(resp, ensure_ascii=True).encode("utf-8")

            _elapsed = _time.monotonic() - _t0
            sys.stderr.write(f"[memory-mcp] legacy HTTP: {len(out)} bytes in {_elapsed:.1f}s\n")
            sys.stderr.flush()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            try:
                self.wfile.write(out)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError) as e:
                sys.stderr.write(f"[memory-mcp] write failed: {e}\n")
                sys.stderr.flush()

        # ---- Import web UI -----------------------------------------------

        def _handle_import_get(self) -> None:
            body = _IMPORT_HTML.replace("__EMBED_MODEL__", OLLAMA_EMBED_MODEL).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            out = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                self.wfile.write(out)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

        def _handle_import_status(self) -> None:
            """GET /import/status?task_id=... — return current task progress snapshot."""
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            tid = ""
            for kv in qs.split("&"):
                if kv.startswith("task_id="):
                    from urllib.parse import unquote
                    tid = unquote(kv[8:])
                    break
            if not tid:
                self._send_json(400, {"error": "task_id required"})
                return
            with _IMPORT_TASKS_LOCK:
                task = _IMPORT_TASKS.get(tid)
                snapshot = dict(task) if task else None
            if snapshot is None:
                self._send_json(404, {"error": f"unknown task: {tid}"})
                return
            self._send_json(200, snapshot)

        def _handle_embed_status(self) -> None:
            """GET /import/embed_status — global embedding queue depth.

            UI tracks the high-water mark client-side to render a progress bar
            for the post-extraction phase (when LLM extraction is done but
            the embedding model is still chewing through the backlog).
            """
            self._send_json(200, {"pending": _IMPORT_EMBED_QUEUE.qsize()})

        # ---- Admin: DB stats + maintenance tasks ----

        def _handle_stats(self) -> None:
            """GET /stats — quick db rollup for the admin panel header."""
            with store._lock:
                long_term = store.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE memory_kind='long_term'"
                ).fetchone()[0]
                with_emb = store.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE memory_kind='long_term' AND length(embedding) > 0"
                ).fetchone()[0]
                pinned = store.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE pinned=1 AND memory_kind='long_term'"
                ).fetchone()[0]
                missing_emb = store.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE memory_kind='long_term' "
                    "AND digested = 0 AND length(embedding) = 0"
                ).fetchone()[0]
                digested_total = store.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE memory_kind='long_term' AND digested = 1"
                ).fetchone()[0]
                cutoff = (datetime.now(timezone.utc) - timedelta(days=DIGESTED_PRUNE_DAYS)).isoformat()
                digested_stale = 0 if DIGESTED_PRUNE_DAYS <= 0 else store.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE memory_kind='long_term' AND digested = 1 "
                    "AND COALESCE(NULLIF(last_active, ''), updated_at, created_at) < ?",
                    (cutoff,),
                ).fetchone()[0]
                unconsolidated_sessions = store.conn.execute(
                    "SELECT COUNT(*) FROM ("
                    "  SELECT session_id FROM memories"
                    "  WHERE session_id != '' AND digested = 0 AND consolidated = 0"
                    "  AND memory_kind='long_term'"
                    "  GROUP BY session_id HAVING COUNT(*) >= 5"
                    ")"
                ).fetchone()[0]

            with _IMPORT_TASKS_LOCK:
                active = [
                    {
                        "id": t["id"], "kind": t.get("kind", "import"),
                        "done": t.get("done", False), "stage": t.get("stage", ""),
                        "processed": t.get("processed", 0), "total": t.get("total", 0),
                    }
                    for t in _IMPORT_TASKS.values() if not t.get("done")
                ]

            # Readiness signals for the import UI. embedding needs a reachable
            # ollama; extraction follows IMPORT_PROVIDER (see below); the merge
            # button needs *either* a cloud key or a reachable local ollama.
            openrouter_present = bool(os.environ.get("OPENROUTER_API_KEY"))
            gemini_present = bool(os.environ.get("GOOGLE_AI_STUDIO_KEY"))
            ollama_ok = _ollama_reachable()

            # Which LLM each of the two pipelines would actually use right now.
            # _effective_import_provider() already demotes key-less cloud
            # providers to ollama, so these values are what really runs.
            import_provider = _effective_import_provider()
            import_model = _import_model_name(import_provider)
            consolidate_backend = (
                os.environ.get("LLM_BACKEND", "openrouter") or "openrouter"
            ).strip().lower()
            consolidate_model = (
                OLLAMA_MODEL if consolidate_backend == "ollama"
                else (os.environ.get("OPENROUTER_MODEL", "").strip()
                      or OPENROUTER_MODEL_DEFAULT)
            )

            # Extraction readiness follows IMPORT_PROVIDER; cloud providers stay
            # "ready" without their key because they degrade to ollama.
            configured_provider = (IMPORT_PROVIDER or "").strip().lower()
            if configured_provider == "openrouter":
                analysis_ready = openrouter_present or ollama_ok
            elif configured_provider == "gemini":
                analysis_ready = gemini_present or ollama_ok
            else:
                analysis_ready = ollama_ok
            # The merge button has its own channel (openrouter key or ollama) —
            # keep it independent of the extraction provider.
            consolidate_ready = openrouter_present or ollama_ok

            self._send_json(200, {
                "long_term_count": long_term,
                "with_embedding": with_emb,
                "embedding_coverage": round(with_emb / long_term, 4) if long_term else 0.0,
                "missing_embedding": missing_emb,
                "unconsolidated_sessions_over_5": unconsolidated_sessions,
                "pinned_count": pinned,
                "digested_total": digested_total,
                "digested_stale": digested_stale,
                "prune_days": DIGESTED_PRUNE_DAYS,
                "active_tasks": active,
                "openrouter_key_present": openrouter_present,
                "gemini_key_present": gemini_present,
                "import_provider": import_provider,
                "import_model": import_model,
                "consolidate_backend": consolidate_backend,
                "consolidate_model": consolidate_model,
                "analysis_ready": analysis_ready,
                "consolidate_ready": consolidate_ready,
                "embedding_ready": ollama_ok,
            })

        def _handle_admin_reindex(self) -> None:
            """POST /admin/reindex — kick off reindex_embeddings in the background."""
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(body.decode("utf-8", errors="replace") or "{}")
            except json.JSONDecodeError:
                data = {}

            from reindex_embeddings import run_reindex
            kwargs = {
                "db_path": Path(store.db_path),
                "workers": max(1, min(8, int(data.get("workers", 4) or 4))),
                "batch": max(1, min(500, int(data.get("batch", 50) or 50))),
                "limit": max(0, int(data.get("limit", 0) or 0)),
            }
            task = _start_admin_task(store, "reindex", run_reindex, kwargs)
            self._send_json(200, {"ok": True, "async": True, "task_id": task["id"]})

        def _handle_admin_prune(self) -> None:
            """POST /admin/prune — hard-delete digested rows older than threshold_days."""
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(body.decode("utf-8", errors="replace") or "{}")
            except json.JSONDecodeError:
                data = {}
            days = int(data.get("days") or DIGESTED_PRUNE_DAYS)
            n = store.prune_stale_digested(days)
            self._send_json(200, {"ok": True, "deleted": n, "threshold_days": days})

        def _handle_admin_consolidate(self) -> None:
            """POST /admin/consolidate — kick off consolidate_sessions in the background.

            Cloud key present → cloud (with mid-run failover to ollama). No cloud
            key but ollama reachable → run locally on ollama. Neither → 400.
            """
            has_key = bool(os.environ.get("OPENROUTER_API_KEY"))
            if has_key:
                backend = None  # env default (openrouter); call_llm fails over if it dies
            elif _ollama_reachable():
                backend = "ollama"  # no cloud key, but the local model can still merge
            else:
                self._send_json(400, {
                    "ok": False,
                    "error": "没有可用的解析通道：未配置 OPENROUTER_API_KEY，本地 Ollama 也不可达。"
                             "请检查 .env 里的 URL 和 key，或启动 Ollama。",
                })
                return

            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(body.decode("utf-8", errors="replace") or "{}")
            except json.JSONDecodeError:
                data = {}

            from consolidate_sessions import run_consolidate
            kwargs = {
                "db_path": Path(store.db_path),
                "min_fragments": max(2, int(data.get("min_fragments", 5) or 5)),
                "max_fragments": max(0, int(data.get("max_fragments", 0) or 0)),
                "workers": max(1, min(4, int(data.get("workers", 2) or 2))),
                "limit": max(0, int(data.get("limit", 0) or 0)),
                "dry_run": bool(data.get("dry_run", False)),
                "backend": backend,
            }
            task = _start_admin_task(store, "consolidate", run_consolidate, kwargs)
            self._send_json(200, {"ok": True, "async": True, "task_id": task["id"]})

        def _handle_import_post(self) -> None:
            import time as _time
            content_type = self.headers.get("Content-Type", "")
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""

            text = ""
            session_id = ""
            server_path = ""

            if "application/json" in content_type:
                try:
                    data = json.loads(body.decode("utf-8", errors="replace"))
                    text = str(data.get("content", "")).strip()
                    session_id = str(data.get("session_id", "")).strip()
                    server_path = str(data.get("path", "")).strip().strip('"').strip("'")
                except Exception as e:
                    self._send_json(400, {"ok": False, "error": f"JSON parse error: {e}"})
                    return
            elif "multipart/form-data" in content_type:
                boundary = ""
                for param in content_type.split(";"):
                    param = param.strip()
                    if param.startswith("boundary="):
                        boundary = param[9:].strip('"\'')
                if boundary:
                    sep = ("--" + boundary).encode()
                    for part in body.split(sep):
                        if b'name="file"' in part or b'name="content"' in part:
                            if b"\r\n\r\n" in part:
                                raw_content = part.split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n-")
                                text = raw_content.decode("utf-8", errors="replace")
                                break
            else:
                text = body.decode("utf-8", errors="replace")

            # ---- Path mode: server reads the file, runs as background task ----
            if server_path:
                p = Path(server_path)
                if not p.is_absolute():
                    p = (Path.cwd() / p).resolve()
                if not p.exists() or not p.is_file():
                    self._send_json(400, {"ok": False, "error": f"file not found: {p}"})
                    return
                if p.suffix.lower() != ".json":
                    self._send_json(400, {"ok": False, "error": "path mode requires a .json file"})
                    return
                size_mb = p.stat().st_size / 1024 / 1024
                sys.stderr.write(f"[memory-mcp] /import path mode: {p} ({size_mb:.1f} MB)\n")
                sys.stderr.flush()
                task = _start_import_task(store, p)
                self._send_json(200, {
                    "ok": True,
                    "async": True,
                    "task_id": task["id"],
                    "path": str(p),
                    "size_mb": round(size_mb, 1),
                })
                return

            if not text:
                self._send_json(400, {"ok": False, "error": "no content received"})
                return

            # ---- Auto-detect: is the uploaded content a multi-conversation export? ----
            parsed_data: Any = None
            try:
                parsed_data = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                parsed_data = None

            if parsed_data is not None:
                fmt = _bi_detect_format(parsed_data)
                if fmt in {"claude_official", "plugin_list", "wrapped", "chatgpt_list"}:
                    total = _bi_quick_count(parsed_data)
                    sys.stderr.write(
                        f"[memory-mcp] /import: detected {fmt} ({total} conv) — switching to per-conversation mode\n"
                    )
                    sys.stderr.flush()
                    _t0 = _time.monotonic()
                    stats = _process_conversations(
                        store,
                        _bi_raw_items(parsed_data),
                        session_prefix=f"upload_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
                    )
                    elapsed = _time.monotonic() - _t0
                    sys.stderr.write(
                        f"[memory-mcp] /import per-conv done: {stats['created']} memories in {elapsed:.1f}s\n"
                    )
                    sys.stderr.flush()
                    self._send_json(200, {
                        "ok": True,
                        "mode": "conversations",
                        "format": fmt,
                        "processed": stats["processed"],
                        "skipped": stats["skipped"],
                        "created": stats["created"],
                        "errors": stats["errors"],
                    })
                    return

            # ---- Fallback: legacy single-text chunk mode ----
            content_text = _parse_conversation(text)
            chunks = _chunk_conversation(content_text)

            all_ids: list[str] = []
            errors: list[str] = []
            _t0 = _time.monotonic()

            sys.stderr.write(f"[memory-mcp] /import: {len(chunks)} chunks from {len(text)} chars\n")
            sys.stderr.flush()

            for i, chunk in enumerate(chunks):
                try:
                    raw = _call_import_llm(_IMPORT_EXTRACT_TMPL.format(chunk=chunk))
                    items = _parse_json_list(raw)
                except Exception as e:
                    errors.append(f"chunk {i}: {e}")
                    continue
                for item in items[:5]:
                    if not isinstance(item, dict):
                        continue
                    item_content = str(item.get("content", "")).strip()
                    if not item_content:
                        continue
                    memory_id = f"mem_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}_{random.randint(1000, 9999)}"
                    store.upsert_memory(
                        memory_id=memory_id,
                        key=str(item.get("key", ""))[:60] or "untitled",
                        content=item_content,
                        category=str(item.get("category", "other")),
                        importance=max(0.0, min(1.0, float(item.get("importance", 0.5)))),
                        session_id=session_id,
                    )
                    all_ids.append(memory_id)

            _elapsed = _time.monotonic() - _t0
            sys.stderr.write(f"[memory-mcp] /import done: {len(all_ids)} memories in {_elapsed:.1f}s\n")
            sys.stderr.flush()

            self._send_json(200, {
                "ok": True,
                "mode": "chunks",
                "chunks_processed": len(chunks),
                "created": len(all_ids),
                "errors": errors,
            })

        # ---- HTTP verb routing -------------------------------------------

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            if path == "/mcp":
                self._handle_mcp_post()
            elif path == "/import":
                self._handle_import_post()
            elif path == "/admin/reindex":
                self._handle_admin_reindex()
            elif path == "/admin/consolidate":
                self._handle_admin_consolidate()
            elif path == "/admin/prune":
                self._handle_admin_prune()
            elif path == "/phone-status":
                self._handle_phone_status_post()
            elif path == "/phone-event":
                self._handle_phone_event_post()
            elif path == "/peek":
                self._handle_peek_post()
            else:
                self._handle_legacy_post()

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/mcp":
                self._handle_mcp_get()
            elif path == "/breath-hook":
                self._handle_breath_hook()
            elif path == "/associate":
                self._handle_associate()
            elif path == "/import":
                self._handle_import_get()
            elif path == "/import/status":
                self._handle_import_status()
            elif path == "/import/embed_status":
                self._handle_embed_status()
            elif path == "/stats":
                self._handle_stats()
            elif path == "/phone-status":
                self._handle_phone_status_get()
            elif path == "/phone-event":
                self._handle_phone_event_get()
            elif path == "/peek/latest":
                self._handle_peek_latest()
            else:
                info = json.dumps({
                    "name": "memory-mcp",
                    "version": "0.2.0",
                    "transport": "streamable-http",
                    "endpoints": {
                        "streamable_http": "/mcp",
                        "legacy_json_rpc": "/",
                        "breath_hook": "/breath-hook",
                        "associate": "/associate",
                        "import_ui": "/import",
                    },
                }, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(info)))
                self.end_headers()
                self.wfile.write(info)

        def do_DELETE(self) -> None:
            if self.path.split("?")[0] == "/mcp":
                self._handle_mcp_delete()
            else:
                self.send_response(404)
                self.end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Mcp-Session-Id, Accept")
            self.end_headers()

        def log_message(self, fmt: str, *a) -> None:
            sys.stderr.write(f"[memory-mcp] {fmt % a}\n")

    server = ThreadingHTTPServer((host, port), McpHandler)
    sys.stderr.write(f"[memory-mcp] listening on http://{host}:{port}\n")
    sys.stderr.write(f"[memory-mcp]   Streamable HTTP (MCP): POST http://{host}:{port}/mcp\n")
    sys.stderr.write(f"[memory-mcp]   Legacy JSON-RPC:        POST http://{host}:{port}/\n")
    sys.stderr.write(f"[memory-mcp]   Breath hook:            GET  http://{host}:{port}/breath-hook\n")
    sys.stderr.write(f"[memory-mcp]   Associate hook:         GET  http://{host}:{port}/associate?q=...\n")
    sys.stderr.write(f"[memory-mcp]   Import UI:              GET  http://localhost:{port}/import\n")

    # Only auto-open the import page on a genuine first run (the setup wizard
    # dropped a one-shot `.first_run_open` marker next to this script) or when
    # the operator explicitly asks with --open-browser. Every other restart of
    # the 3456 service stays silent — no more surprise tab on every launch.
    _marker = Path(__file__).resolve().parent / ".first_run_open"
    _first_run = _marker.exists()
    if open_browser or _first_run:
        def _open_import_once() -> None:
            try:
                webbrowser.open(f"http://localhost:{port}/import")
            except Exception:
                pass
            finally:
                if _first_run:
                    try:
                        _marker.unlink()
                    except OSError:
                        pass
        threading.Timer(1.0, _open_import_once).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    global OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_EMBED_MODEL, OLLAMA_TIMEOUT, SUMMARIZE_DRY_RUN
    global IMPORT_PROVIDER, IMPORT_MODEL

    # Subcommand mode: `python memory_mcp.py breath [--limit N] [--db PATH]`
    # Used by SessionStart hook as a fallback when HTTP server isn't running.
    # Output goes to stdout; intentionally read-only (no touch).
    if len(sys.argv) >= 2 and sys.argv[1] == "breath":
        sub = argparse.ArgumentParser(prog="memory_mcp.py breath")
        sub.add_argument("--db", default="./memory.db")
        sub.add_argument("--limit", type=int, default=10)
        sub_args = sub.parse_args(sys.argv[2:])
        for s in (sys.stdout, sys.stderr):
            if hasattr(s, "reconfigure"):
                try:
                    s.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass
        store = MemoryStore(Path(sub_args.db).resolve())
        text, _ = _compose_breath_output(store, limit=sub_args.limit, do_touch=False)
        sys.stdout.write(text)
        return

    parser = argparse.ArgumentParser(description="Memory MCP Server")
    parser.add_argument("--db", default="./memory.db", help="SQLite database path (default: ./memory.db)")
    parser.add_argument("--http", action="store_true", help="Run as HTTP server instead of stdio")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP listen host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=3456, help="HTTP listen port (default: 3456)")
    parser.add_argument(
        "--ollama-url", default=OLLAMA_BASE_URL,
        help=f"Ollama base URL (default: {OLLAMA_BASE_URL}; env: OLLAMA_BASE_URL)",
    )
    parser.add_argument(
        "--ollama-model", default=OLLAMA_MODEL,
        help=f"Ollama model name (default: {OLLAMA_MODEL}; env: OLLAMA_MODEL)",
    )
    parser.add_argument(
        "--ollama-timeout", type=float, default=OLLAMA_TIMEOUT,
        help=f"Ollama request timeout in seconds (default: {OLLAMA_TIMEOUT}; env: OLLAMA_TIMEOUT)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", default=False,
        help="Summarize tool returns fake data instantly (for debugging)",
    )
    parser.add_argument(
        "--open-browser", action="store_true", default=False,
        help="Open the import page in a browser on startup (HTTP mode). "
             "Off by default; the first-run wizard triggers it once via a marker file.",
    )
    args = parser.parse_args()

    OLLAMA_BASE_URL = args.ollama_url
    OLLAMA_MODEL = args.ollama_model
    OLLAMA_TIMEOUT = args.ollama_timeout
    SUMMARIZE_DRY_RUN = args.dry_run

    db_path = Path(args.db).resolve()
    # Load .env sitting next to the db (or the script if db is elsewhere).
    # Populates OPENROUTER_API_KEY etc. for the consolidate path.
    _load_dotenv(db_path.parent)
    _load_dotenv(Path(__file__).parent)

    # CLI flags win; otherwise let the .env just loaded refresh the module
    # globals — they were frozen at import time, before .env existed in the
    # environment, so without this the HTTP server never sees .env overrides.
    if args.ollama_url == parser.get_default("ollama_url"):
        OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
    if args.ollama_model == parser.get_default("ollama_model"):
        OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", OLLAMA_MODEL)
    if args.ollama_timeout == parser.get_default("ollama_timeout"):
        OLLAMA_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", OLLAMA_TIMEOUT))
    # No CLI flag for the embedding model, so no default-guard — always let .env
    # win. Otherwise the wizard's non-default OLLAMA_EMBED_MODEL is ignored by the
    # server and the embed worker mixes dimensions with reindex.
    OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", OLLAMA_EMBED_MODEL)
    # Same story for the import-extraction provider — no CLI flag, so .env always
    # wins over the import-time snapshot. This block runs before the stdio/http
    # branch below, so both transports see identical .env-driven config.
    IMPORT_PROVIDER = os.environ.get("IMPORT_PROVIDER", IMPORT_PROVIDER)
    IMPORT_MODEL = os.environ.get("IMPORT_MODEL", IMPORT_MODEL)
    # Emit the demotion warning (if any) once at startup rather than mid-import.
    _eff_provider = _effective_import_provider()
    sys.stderr.write(
        f"[memory-mcp] import extraction: provider={_eff_provider} "
        f"model={_import_model_name(_eff_provider)}\n"
    )

    store = MemoryStore(db_path)

    # One eager prune at startup so users see immediate effect after raising
    # DIGESTED_PRUNE_DAYS or after a long downtime; then schedule the daemon.
    try:
        store.prune_stale_digested(DIGESTED_PRUNE_DAYS)
    except Exception as exc:
        sys.stderr.write(f"[prune-startup] error: {exc}\n")
    _start_prune_daemon(store)
    _start_maintenance_daemon(store, db_path)

    if args.http:
        _run_http(store, args.host, args.port, open_browser=args.open_browser)
    else:
        _run_stdio(store)


if __name__ == "__main__":
    main()
