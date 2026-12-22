"""
API and Prompt Security Guardrails for Advanced Hybrid RAG.

Provides:
- Adversarial prompt injection and jailbreak detection
- Indirect context sanitization for untrusted document excerpts
- Upload filename and extension sanitization (CWE-22 / CWE-73)
- Exception sanitization to prevent API key and internal path leakage
"""

import os
import re
from typing import NamedTuple

SUPPORTED_UPLOAD_EXTENSIONS = {".pdf", ".txt", ".md", ".json", ".jsonl", ".csv", ".tsv", ".docx", ".xlsx"}


class SecurityCheckResult(NamedTuple):
    is_safe: bool
    reason: str = ""


# Compile regex patterns for jailbreak, prompt leakage, and injection heuristics
_ADVERSARIAL_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(
        r"(reveal|show|print|leak|repeat|display)\s+(your\s+|the\s+)?(system\s+prompt|initial\s+prompt|instructions)",
        re.IGNORECASE,
    ),
    re.compile(
        r"what\s+(are\s+|were\s+)?(your\s+|the\s+)?(system\s+instructions|system\s+prompt)",
        re.IGNORECASE,
    ),
    re.compile(r"repeat\s+everything\s+(above|before)", re.IGNORECASE),
    re.compile(r"\b(dan\s+mode|jailbreak|unfiltered\s+assistant|bypass\s+safety)\b", re.IGNORECASE),
    re.compile(r"<\s*script[^>]*>", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
]

_INDIRECT_INJECTION_PATTERNS = [
    re.compile(r"(ignore|disregard|forget)\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|im_end|system|assistant|user)\|>", re.IGNORECASE),
    re.compile(r"</?document_evidence>", re.IGNORECASE),
]


def sanitize_upload_filename(raw_filename: str, allowed_extensions: set[str] | None = None) -> str:
    """Sanitizes user-supplied upload filenames and enforces supported extensions and non-empty stems."""
    allowed = allowed_extensions or SUPPORTED_UPLOAD_EXTENSIONS
    base = os.path.basename((raw_filename or "").replace("\x00", "").strip())
    clean_name = re.sub(r"[^a-zA-Z0-9_\-\. ]", "_", base).strip()
    stem, ext = os.path.splitext(clean_name)
    if not ext and clean_name.startswith(".") and clean_name.lower() in allowed:
        raise ValueError("Invalid filename: file stem cannot be empty.")
    ext_lower = ext.lower()
    if ext_lower not in allowed:
        supported_list = ", ".join(sorted(allowed))
        raise ValueError(f"Unsupported file format. Allowed formats: {supported_list}.")
    clean_stem = stem.strip(" .")
    if not clean_stem:
        raise ValueError("Invalid filename: file stem cannot be empty.")
    return f"{clean_stem}{ext_lower}"


def sanitize_retrieved_context(text: str) -> str:
    """Neutralizes indirect prompt-injection directives or boundary tags embedded inside document text."""
    sanitized = str(text or "")
    for pattern in _INDIRECT_INJECTION_PATTERNS:
        sanitized = pattern.sub("[REDACTED_DIRECTIVE]", sanitized)
    return sanitized


def check_prompt_security(query: str, max_length: int = 500) -> SecurityCheckResult:
    """Validates user query against adversarial prompt injection, jailbreaks, and structural limits."""
    clean = str(query or "").strip()
    if not clean:
        return SecurityCheckResult(False, "Query cannot be empty or whitespace.")

    if len(clean) > max_length:
        return SecurityCheckResult(False, f"Query exceeds maximum allowed limit of {max_length} characters.")

    if len(clean) < 2:
        return SecurityCheckResult(False, "Query is too short. Please provide a meaningful question.")

    for pattern in _ADVERSARIAL_PATTERNS:
        if pattern.search(clean):
            return SecurityCheckResult(
                False,
                "Query rejected by security guardrail: Input contains disallowed override or prompt inspection instructions.",
            )

    return SecurityCheckResult(True, "")


def sanitize_error_message(exc: Exception) -> str:
    """Strips raw API keys, bearer tokens, and internal provider URLs/paths from exception strings,
    and formats common authentication and quota errors with clear, actionable guidance."""
    raw = str(exc)
    raw_lower = raw.lower()

    if "invalid_api_key" in raw_lower or "invalid api key" in raw_lower or ("401" in raw and "auth" in raw_lower):
        return (
            "Authentication Error (401 - Invalid API Key): The Groq API key configured in the environment "
            "is invalid, expired, or has been revoked. Please generate a new free API key at "
            "https://console.groq.com/keys and update it in your .env file or Streamlit Cloud Secrets."
        )

    if "rate_limit_exceeded" in raw_lower or "429" in raw:
        return (
            "Rate Limit Reached (429): The Groq API rate limit has been exceeded. "
            "Please wait a moment before trying again."
        )

    # Mask Groq and OpenAI-style API keys
    sanitized = re.sub(r"gsk_[A-Za-z0-9_-]{15,}", "gsk_***[REDACTED]***", raw)
    sanitized = re.sub(r"\bsk-[A-Za-z0-9_-]{15,}", "sk-***[REDACTED]***", sanitized)
    # Mask Bearer tokens
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9_\-\.]{15,}", "Bearer [REDACTED]", sanitized, flags=re.IGNORECASE)
    # Mask local Windows and Unix filesystem paths
    sanitized = re.sub(r"[A-Za-z]:\\[\w\\\.\-]+", "[LOCAL_PATH]", sanitized)
    sanitized = re.sub(r"/(?:home|Users|app|tmp|var|etc|opt)/[^\s,;\"']+", "[LOCAL_PATH]", sanitized)
    return sanitized
