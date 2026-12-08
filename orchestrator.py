#!/usr/bin/env python3
import re
import argparse
from pathlib import Path
import json
import hashlib
import subprocess
import tempfile
import sys
import time
import threading
import os
import fcntl
import traceback
from queue import Queue, Empty
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from topic_selector import select_topic
from research.creator_intelligence import refresh_creator_intelligence as _refresh_creator_intelligence
from activity_monitor import (
    CycleActivity,
    CycleResumeActivity,
    build_report,
    safe_text,
)
from cycle_recovery import CycleRecovery, atomic_json, sha256_file
from publishing_metadata import metadata_defects
from production.footage_manager import ffprobe as probe_footage
from production.storage_cleanup import cleanup_old_storage
import agent_runtime

BASE_DIR = Path(__file__).resolve().parent
HERMES_PYTHON = Path(sys.executable)
LOG_DIR = BASE_DIR / "logs"
MEMORY_DIR = BASE_DIR / "memory"
WORKSPACE = BASE_DIR / "growth_workspace"
SCHEDULER_CONFIG = WORKSPACE / "scheduler.json"
LOG_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_DIR.mkdir(parents=True, exist_ok=True)
ACTIVE_ACTIVITY = None
LAST_HERMES_FAILURE_KIND = None
MAX_VIDEO_DURATION_SECONDS = 15.0


def activity(stage, action, status, details=None, *, source="orchestrator", duration_s=None, error=None):
    """Record an actual orchestrator event when a production cycle is active."""
    recorder = ACTIVE_ACTIVITY
    if recorder is None:
        return None
    return recorder.emit(stage, action, status, details or {}, source=source,
                         duration_s=duration_s, error=error)


def _restore_canonical_manifest_fields(project, *, cycle_id, selected_topic,
                                       script_path, narration_path, output_path):
    """Restore orchestrator-owned identity and artifact paths after creative edits."""
    if not isinstance(project, dict):
        raise ValueError("canonical manifest must remain a JSON object")
    project.update({
        "cycle_id": str(cycle_id),
        "selected_topic": str(selected_topic),
        "script_path": str(script_path),
        "narration": str(narration_path),
        "output": str(output_path),
    })
    return project


def _canonical_publish_environment(manifest_path, cycle_id, base_environment=None):
    """Pass cycle identity to the shared scheduler's canonical artifact guard."""
    environment = dict(os.environ if base_environment is None else base_environment)
    environment["HERMES_YOUTUBE_CANONICAL_MANIFEST"] = str(Path(manifest_path).resolve())
    environment["HERMES_YOUTUBE_CYCLE_ID"] = str(cycle_id)
    return environment


def _recent_cycle_titles(limit=6):
    """Return titles from recent generated cycles, including unpublished ones."""
    rows = []
    for path in (WORKSPACE / "cycles").glob("*/project.json"):
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
            metadata = project.get("publishing_metadata") or {}
            title = str(metadata.get("title") or "").strip()
            if title:
                rows.append((path.stat().st_mtime, title))
        except (OSError, ValueError, TypeError):
            continue
    rows.sort(reverse=True)
    return [title for _, title in rows[:limit]]


def _recent_cycle_topics(limit=6):
    """Return selected topics from recent cycles, including incomplete cycles."""
    rows = []
    for path in (WORKSPACE / "cycles").glob("*/project.json"):
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
            topic = str(project.get("selected_topic") or "").strip()
            if topic:
                rows.append((path.stat().st_mtime, topic))
        except (OSError, ValueError, TypeError):
            continue
    rows.sort(reverse=True)
    return [topic for _, topic in rows[:limit]]


def _title_similarity(left, right):
    ignored = {"the", "and", "for", "with", "why", "how", "what", "when", "people"}
    words = lambda value: {word for word in re.findall(r"[a-z0-9]+", str(value).lower())
                           if len(word) > 2 and word not in ignored}
    a, b = words(left), words(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def _avoid_recent_title_reuse(metadata, recent_titles):
    """Choose the highest-scored provided candidate that is distinct from recent titles."""
    if not isinstance(metadata, dict) or not recent_titles:
        return metadata
    candidates = metadata.get("title_candidates")
    if not isinstance(candidates, list):
        return metadata
    def is_recent(title):
        return any(str(title).strip().casefold() == old.casefold()
                   or _title_similarity(title, old) >= 0.72 for old in recent_titles)
    selected = str(metadata.get("title") or "").strip()
    if not is_recent(selected):
        return metadata
    choices = [item for item in candidates if isinstance(item, dict)
               and str(item.get("title") or "").strip()
               and not is_recent(item.get("title"))]
    if not choices:
        return metadata
    choice = max(choices, key=lambda item: float(item.get("score") or 0))
    metadata = dict(metadata)
    metadata["title"] = str(choice["title"]).strip()
    metadata["selected_title_score"] = choice.get("score")
    metadata["selected_title_trigger"] = choice.get("trigger") or "Distinct from titles used in recent cycles"
    return metadata


def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {safe_text(message, 4000)}"
    print(line, flush=True)
    with open(LOG_DIR / "orchestrator.log", "a") as f:
        f.write(line + "\n")


def load_state():
    state_file = WORKSPACE / "state.json"
    if state_file.exists():
        try:
            return json.loads(state_file.read_text())
        except Exception:
            pass
    legacy_file = MEMORY_DIR / "state.json"
    if legacy_file.exists():
        try:
            return json.loads(legacy_file.read_text())
        except Exception:
            pass
    return {"videos_created": 0, "videos_uploaded": 0, "last_run": None, "last_cycle": None}


def save_state(state):
    serialized = json.dumps(state, indent=2)
    (WORKSPACE / "state.json").write_text(serialized)
    (MEMORY_DIR / "state.json").write_text(serialized)


def check_system():
    required = [BASE_DIR / "audio", BASE_DIR / "generators", BASE_DIR / "production",
                BASE_DIR / "youtube", BASE_DIR / "learning", BASE_DIR / "assets", WORKSPACE]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        log("Missing directories:")
        for path in missing:
            log(f"  {path}")
        return False
    return True


def run_hermes(prompt):
    """Run a bounded project-owned tool-calling session against NVIDIA Nemotron."""
    global LAST_HERMES_FAILURE_KIND
    LAST_HERMES_FAILURE_KIND = None
    log("Calling the lightweight NVIDIA production agent.")
    activity("agent", "execution", "STARTED", {"component": "agent_runtime"})
    try:
        output = agent_runtime.run_agent(prompt)
    except Exception as exc:
        LAST_HERMES_FAILURE_KIND = "execution"
        activity("agent", "execution", "FAILED", error=f"{type(exc).__name__}: {exc}")
        log(f"AI_AGENT_STATUS=FAILED; {type(exc).__name__}.")
        return None
    if not output:
        LAST_HERMES_FAILURE_KIND = "provider"
        error = safe_text(agent_runtime.LAST_AGENT_ERROR or "lightweight agent returned no response", 500)
        activity("agent", "execution", "FAILED", error=error)
        log(f"AI_AGENT_STATUS=FAILED; {error}")
        return None
    activity("agent", "execution", "SUCCESS", {"response_chars": len(output)})
    return safe_text(output, 1_000_000)


def next_available_publish_time():
    try:
        config = json.loads(SCHEDULER_CONFIG.read_text(encoding="utf-8"))
        zone = ZoneInfo(str(config.get("timezone", "Asia/Kathmandu")))
        slot_values = config.get("publish_times_local", ["20:45"])
        if not isinstance(slot_values, list) or not slot_values:
            slot_values = ["20:45"]
        slot_times = sorted(datetime.strptime(str(value), "%H:%M").time()
                            for value in slot_values)
        now = datetime.now(zone)
        earliest = now + timedelta(minutes=30)
        for offset in range(366):
            candidate_date = now.date() + timedelta(days=offset)
            for slot in slot_times:
                candidate = datetime.combine(candidate_date, slot, tzinfo=zone)
                if candidate <= earliest:
                    continue
                return candidate.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        fallback = datetime.now(timezone.utc) + timedelta(days=1)
        return fallback.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    fallback = datetime.now(timezone.utc) + timedelta(days=1)
    return fallback.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def bounded_provider_call(operation, *, max_attempts=3, base_delay_s=2.0,
                          max_delay_s=8.0, sleeper=time.sleep):
    """Retry only classified provider failures, with finite exponential backoff."""
    global LAST_HERMES_FAILURE_KIND
    for attempt in range(1, max_attempts + 1):
        result = operation()
        if result is not None:
            return result
        if LAST_HERMES_FAILURE_KIND != "provider" or attempt == max_attempts:
            return None
        delay = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
        activity("model", "provider_retry_wait", "INFO", {
            "attempt": attempt,
            "max_attempts": max_attempts,
            "delay_seconds": delay,
        }, error="retrying provider failure")
        sleeper(delay)
    return None


def _run_cycle_stage(stage, prompt, expected_paths=()):
    """Run a creative stage once normally, retrying provider-empty failures."""
    started = time.monotonic()
    activity("production", f"{stage}_stage", "STARTED", {"expected_outputs": [str(p) for p in expected_paths]})

    response = bounded_provider_call(lambda: run_hermes(prompt), max_attempts=3,
                                     base_delay_s=2.0, max_delay_s=8.0)
    if response is None:
        activity("production", f"{stage}_stage", "FAILED",
                 error=f"{stage} model stage failed after provider retries")
        return None

    missing = [str(path) for path in expected_paths if not Path(path).is_file()]
    if missing:
        activity("production", f"{stage}_stage", "FAILED", {"missing_outputs": missing},
                 duration_s=time.monotonic() - started,
                 error=f"{stage} stage did not create all required handoff files")
        log(f"STAGE_FAILED={stage}; missing required output(s): {', '.join(missing)}")
        return None

    activity("production", f"{stage}_stage", "SUCCESS", {
        "outputs": [str(p) for p in expected_paths], "response_chars": len(response),
    }, duration_s=time.monotonic() - started)
    return response

# The remainder of this file is intentionally kept in repository sync.
