#!/usr/bin/env python3
"""
Track B — Quality & Hygiene Scorer (Deterministic + OpenAI + Streamlit)
A Streamlit app that reads a QC workbook (Excel), uploads Node JSONs, 
scores items with the Track B rubric (via OpenAI or deterministic fallback), and exports reports.
"""

import os
import re
import json
import glob
import tempfile
import zipfile
import time
import hashlib
import io
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from itertools import islice
import concurrent.futures
from threading import Lock

import streamlit as st
import pandas as pd
import numpy as np
from openai import OpenAI

# =============== Configuration ===============
OPENAI_TIMEOUT = 60.0
OPENAI_MAX_RETRIES = 5
OPENAI_BACKOFF = 1.5
AI_BATCH_SIZE = 4
MAX_STEM_CHARS = 300
MAX_OPTIONS = 6
CACHE_DIR = ".cache_trackb"
DEFAULT_MODEL = "gpt-4o"
FALLBACK_BATCH_SIZE = 1
MAX_PARALLEL_WORKERS = 3

# Track B Configuration
CONFIG = {
    "vocabulary": {
        "advanced_terms": ["algorithm", "processor", "database", "spreadsheet", "hyperlink"],
        "whitelist": ["mouse", "keyboard", "monitor", "screen", "button", "click", "drag", "open", "close", "save", "type"],
        "thresholds": {"avg_len": [6, 8], "adv_count": [1, 3]}
    },
    "spelling": {
        "brands": ["cpu", "rom", "usb", "cd", "dvd", "ram", "ssd", "hdd"]
    },
    "punctuation": {
        "sentence_endings": [".", "?", "!"],
        "disallowed": ["!!", "??", "...", "…."]
    },
    "readability": {
        "word_count": [12, 25],
        "sentence_len_threshold": 10,
        "short_threshold": 18
    },
    "positive": {
        "negatives": ["don't", "do not", "cannot", "can't", "wrong", "bad", "fail", "error", "stop", "never"]
    },
    "cultural": {
        "india_cues": ["rupee", "rs", "₹", "teacher", "classroom", "notebook", "bus", "diwali", "holi", "market", "rainy season"],
        "alien_cues": ["dollar", "$", "baseball", "snowman", "thanksgiving", "4th of july"],
        "requirement_hints": [
            "₹", "rs", "rupee", "price", "cost", "budget", "interest", "market", "festival", "holiday", "local",
            "compare currency", "indian context", "use local context"
        ]
    }
}

# Column mappings for Excel
CANON_COLS = {
    "chapter": ["chapter"],
    "stage": ["stage/topic", "stage", "topic"],
    "node_id": ["node id", "node", "id"],
    "eol": ["learning outcomes - questions", "learning outcome", "eol", "lo"],
}

# Track B System Prompt
TRACKB_SYSTEM_PROMPT = """
You are "Track B Quality & Hygiene evaluator", an assistant that scores K–12 questions using the Track B rubric.

DO NOT write prose. Respond ONLY with a JSON list (or a JSON object containing that list as `results`). No commentary outside JSON.

Input per request:
- node_meta: { node_id }
- items: list of question objects with fields like { question_text, format, options, eol, doc_id, ... }

Score each question on 6 dimensions (1-3 scale):

1) B_Vocabulary: Average token length + advanced terms detection
   - Advanced: algorithm, processor, database, spreadsheet, hyperlink + ALL-CAPS words (>1 char)
   - Whitelist: mouse, keyboard, monitor, screen, button, click, drag, open, close, save, type
   - Score: 3 if avg≤6 & adv≤1; 2 if avg≤8 or adv≤3; else 1

2) B_Spelling: Detect typos, grammar issues, duplicated words
   - Whitelist brands: CPU, ROM, USB, CD
   - Score: 3 if none; 2 if one; 1 if ≥2 issues

3) B_Punctuation: Start capital, end with .?!, no !!/??/...
   - Score: 3 if none; 2 if one; 1 if ≥2 issues

4) B_Readability: Word count + sentence length
   - Score: 3 if wc≤12; 2 if 13-25; 1 if >25; upweight to 3 if avg_sentence_len≤10 & wc≤18

5) B_Positive: Detect negatives (don't, do not, cannot, can't, wrong, bad, fail, error, stop, never)
   - Score: 3 if zero; 2 if one; 1 if ≥2

6) B_Cultural: India vs alien cultural references (non-punitive unless required)
   - Alien cues (dollar, $, baseball, snowman, thanksgiving, 4th of july) → 1
   - Otherwise: 3 if culture not required OR India cues present; 2 if culture required but missing India cues

Output JSON (list; same order as `items`):
[
  {
    "question_index": 1,
    "B_Vocabulary": 1|2|3,
    "B_Spelling": 1|2|3,
    "B_Punctuation": 1|2|3,
    "B_Readability": 1|2|3,
    "B_Positive": 1|2|3,
    "B_Cultural": 1|2|3,
    "B_Total": 6-18,
    "flags": ["vocab_adv", "grammar_tweak", "punct_missing_end", "not_capitalized", "negative_word", "alien_ref", "long_wload", "non_en", "culture_required"],
    "reason": "ai"
  }
]

Guardrails:
- If an item is malformed, still return a conservative record; never crash.
- B_Total = sum of 6 dimension scores
- No text outside JSON.
"""

# =============== Utility Functions ===============

def strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", " ", s or "").strip()

def normalize_text(text: str) -> str:
    """Track B text normalization"""
    if not text:
        return ""
    text = strip_html(text)
    text = re.sub(r"&nbsp;?", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"…", ".", text)  # Replace ellipses
    return text

def get_format_norm(question: Dict[str, Any]) -> str:
    """Determine format_norm based on options"""
    options = []
    for field in ["options", "distractor_value", "step_value", "eaValue"]:
        if field in question and isinstance(question[field], list):
            options.extend([str(opt).strip() for opt in question[field] if str(opt).strip()])
    
    return "mcq" if len(options) >= 2 else "constructed"

def get_options_count(question: Dict[str, Any]) -> int:
    """Count non-empty options"""
    options = []
    for field in ["options", "distractor_value", "step_value", "eaValue"]:
        if field in question and isinstance(question[field], list):
            options.extend([str(opt).strip() for opt in question[field] if str(opt).strip()])
    return len(options)

def detect_language(text: str) -> bool:
    """Return True if non-English detected"""
    # Simple heuristic: check for non-Latin characters
    return bool(re.search(r'[^\x00-\x7F]', text)) and not re.search(r'[₹]', text)

# =============== Track B Scoring Functions ===============

def is_culture_required(text: str, stage: str = "", eol: str = "", doc_id: str = "") -> bool:
    """Check if cultural context is required"""
    blob = " ".join([text or "", stage or "", eol or "", doc_id or ""]).lower()
    for kw in CONFIG["cultural"]["requirement_hints"]:
        if kw in blob:
            return True
    # If any currency token is present, treat culture as required
    if any(tok in blob for tok in ["₹", "rs", "rupee", "$", "dollar"]):
        return True
    return False

def score_vocabulary(text: str) -> Tuple[int, List[str]]:
    """Score vocabulary complexity"""
    flags = []
    words = re.findall(r'\b\w+\b', text.lower())
    if not words:
        return 1, flags
    
    avg_len = sum(len(w) for w in words) / len(words)
    
    # Count advanced terms
    adv_count = 0
    for term in CONFIG["vocabulary"]["advanced_terms"]:
        if term in text.lower():
            adv_count += 1
    
    # Count ALL-CAPS words (>1 char) not in whitelist
    caps_words = re.findall(r'\b[A-Z]{2,}\b', text)
    for word in caps_words:
        if word.lower() not in CONFIG["vocabulary"]["whitelist"]:
            adv_count += 1
    
    if adv_count > 0:
        flags.append("vocab_adv")
    
    # Scoring logic
    if avg_len <= 6 and adv_count <= 1:
        return 3, flags
    elif avg_len <= 8 or adv_count <= 3:
        return 2, flags
    else:
        return 1, flags

def score_spelling_grammar(text: str) -> Tuple[int, List[str]]:
    """Score spelling and grammar"""
    flags = []
    issues = 0
    
    # Check for elongated words (cooool)
    if re.search(r'\b\w*(.)\1{2,}\w*\b', text):
        issues += 1
    
    # Check for lowercase "i" when it should be "I"
    if re.search(r'\bi\b', text):
        issues += 1
    
    # Check for "a apple" pattern
    if re.search(r'\ba\s+[aeiou]', text.lower()):
        issues += 1
    
    # Check for duplicated words
    words = re.findall(r'\b\w+\b', text.lower())
    for i in range(len(words) - 1):
        if words[i] == words[i + 1]:
            issues += 1
            break
    
    # Check for digits in words (excluding brands)
    digit_words = re.findall(r'\b\w*\d\w*\b', text.lower())
    for word in digit_words:
        if word not in CONFIG["spelling"]["brands"]:
            issues += 1
            break
    
    # Check for basic verb agreement (simplified)
    if re.search(r'\bhe do\b|\bshe do\b|\bit do\b|\bthey is\b', text.lower()):
        issues += 1
    
    if issues > 0:
        flags.append("grammar_tweak")
    
    if issues == 0:
        return 3, flags
    elif issues == 1:
        return 2, flags
    else:
        return 1, flags

def score_punctuation(text: str) -> Tuple[int, List[str]]:
    """Score punctuation and capitalization"""
    flags = []
    issues = 0
    
    if not text:
        return 1, ["punct_missing_end", "not_capitalized"]
    
    # Check start capitalization
    if not text[0].isupper():
        issues += 1
        flags.append("not_capitalized")
    
    # Check ending punctuation
    if not any(text.rstrip().endswith(end) for end in CONFIG["punctuation"]["sentence_endings"]):
        issues += 1
        flags.append("punct_missing_end")
    
    # Check for disallowed punctuation
    for disallowed in CONFIG["punctuation"]["disallowed"]:
        if disallowed in text:
            issues += 1
            break
    
    # Multi-sentence check
    sentences = re.split(r'[.!?]+', text.strip())
    if len(sentences) > 1:
        for sentence in sentences[:-1]:  # Exclude last empty split
            if sentence.strip() and not sentence.strip()[0].isupper():
                issues += 1
                break
    
    if issues == 0:
        return 3, flags
    elif issues == 1:
        return 2, flags
    else:
        return 1, flags

def score_readability(text: str) -> Tuple[int, List[str]]:
    """Score readability and layout"""
    flags = []
    
    if not text:
        return 1, ["long_wload"]
    
    words = text.split()
    word_count = len(words)
    
    # Count sentences
    sentences = re.split(r'[.!?]+', text.strip())
    sentence_count = len([s for s in sentences if s.strip()])
    avg_sentence_len = word_count / max(sentence_count, 1)
    
    if word_count > 25:
        flags.append("long_wload")
    
    # Scoring logic
    if word_count <= 12:
        return 3, flags
    elif word_count <= 25:
        return 2, flags
    else:
        # Upweight condition
        if avg_sentence_len <= 10 and word_count <= 18:
            return 3, flags
        return 1, flags

def score_positive_phrasing(text: str) -> Tuple[int, List[str]]:
    """Score positive phrasing"""
    flags = []
    negative_count = 0
    
    text_lower = text.lower()
    for negative in CONFIG["positive"]["negatives"]:
        if negative in text_lower:
            negative_count += 1
    
    if negative_count > 0:
        flags.append("negative_word")
    
    if negative_count == 0:
        return 3, flags
    elif negative_count == 1:
        return 2, flags
    else:
        return 1, flags

def score_cultural_familiarity(text: str, stage: str = "", eol: str = "", doc_id: str = "") -> Tuple[int, List[str]]:
    """Score cultural familiarity (non-punitive unless required)"""
    flags = []
    text_lower = text.lower()
    
    # Check for alien cues
    alien_hit = any(alien in text_lower for alien in CONFIG["cultural"]["alien_cues"])
    india_hit = any(india in text_lower for india in CONFIG["cultural"]["india_cues"])
    required = is_culture_required(text, stage, eol, doc_id)
    
    if required:
        flags.append("culture_required")
    
    if alien_hit:
        flags.append("alien_ref")
        return 1, flags
    else:
        if not required:
            return 3, flags  # Don't penalize when culture isn't needed
        else:
            return 3 if india_hit else 2, flags  # Gentle nudge if missing Indian cues

def score_question(text: str, eol: str = "", stage: str = "", doc_id: str = "") -> Tuple[int, int, int, int, int, int, int, List[str]]:
    """Score a single question on all Track B dimensions"""
    text = normalize_text(text)
    all_flags = []
    
    vocab_score, vocab_flags = score_vocabulary(text)
    all_flags.extend(vocab_flags)
    
    spelling_score, spelling_flags = score_spelling_grammar(text)
    all_flags.extend(spelling_flags)
    
    punct_score, punct_flags = score_punctuation(text)
    all_flags.extend(punct_flags)
    
    readability_score, readability_flags = score_readability(text)
    all_flags.extend(readability_flags)
    
    positive_score, positive_flags = score_positive_phrasing(text)
    all_flags.extend(positive_flags)
    
    cultural_score, cultural_flags = score_cultural_familiarity(text, stage, eol, doc_id)
    all_flags.extend(cultural_flags)
    
    # Detect non-English
    if detect_language(text):
        all_flags.append("non_en")
    
    total_score = vocab_score + spelling_score + punct_score + readability_score + positive_score + cultural_score
    
    return vocab_score, spelling_score, punct_score, readability_score, positive_score, cultural_score, total_score, all_flags

# =============== OpenAI Integration ===============

@dataclass
class OpenAIConfig:
    use_openai: bool
    api_key: str = ""
    model: str = "gpt-4o"
    temperature: float = 0.0
    max_retries: int = 2

def _ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)

def _cache_key(model: str, node_id: str, items: list) -> str:
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(node_id.encode("utf-8"))
    h.update(json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()

def cache_get(model: str, node_id: str, items: list):
    _ensure_cache_dir()
    key = _cache_key(model, node_id, items)
    path = os.path.join(CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def cache_put(model: str, node_id: str, items: list, data):
    _ensure_cache_dir()
    key = _cache_key(model, node_id, items)
    path = os.path.join(CACHE_DIR, f"{key}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

def call_openai_trackb_node(
    config: OpenAIConfig,
    node_id: str,
    questions: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Call OpenAI for Track B scoring"""
    if not config.use_openai or not config.api_key:
        return None

    client = OpenAI(api_key=config.api_key, timeout=OPENAI_TIMEOUT)
    
    # Minimize items for API call
    min_items = []
    for i, q in enumerate(questions):
        min_items.append({
            "question_index": i + 1,
            "question_text": normalize_text(q.get("question_text", ""))[:MAX_STEM_CHARS],
            "format": get_format_norm(q),
            "options": q.get("options", [])[:MAX_OPTIONS] if isinstance(q.get("options"), list) else [],
            "eol": q.get("eol", ""),
            "doc_id": q.get("doc_id", "")
        })

    # Check cache first
    cached = cache_get(config.model, node_id, min_items)
    if cached is not None:
        return cached

    def call_with_retries(payload: dict, retry_count: int = OPENAI_MAX_RETRIES) -> List[Dict[str, Any]]:
        last_err: Optional[Exception] = None
        
        for attempt in range(retry_count):
            try:
                resp = client.chat.completions.create(
                    model=config.model,
                    temperature=config.temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": TRACKB_SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                )
                
                content = resp.choices[0].message.content
                if not content or not content.strip():
                    raise ValueError("Empty content from model")
                
                try:
                    data = json.loads(content)
                except json.JSONDecodeError as e:
                    import re
                    json_match = re.search(r'\[.*\]', content, re.DOTALL)
                    if json_match:
                        data = json.loads(json_match.group())
                    else:
                        raise ValueError(f"Could not extract valid JSON: {e}")
                
                # Extract results
                if isinstance(data, dict) and "results" in data and isinstance(data["results"], list):
                    return data["results"]
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and "items" in data and isinstance(data["items"], list):
                    return data["items"]
                
                # Try to find any list in the response
                for key, value in (data.items() if isinstance(data, dict) else []):
                    if isinstance(value, list) and value:
                        return value
                
                raise ValueError(f"Unexpected JSON shape: {type(data)}")
                
            except Exception as e:
                last_err = e
                if attempt < retry_count - 1:
                    sleep_time = OPENAI_BACKOFF ** attempt + (0.1 * attempt)
                    time.sleep(sleep_time)
                continue
        
        raise last_err or Exception("Unknown error in OpenAI call")

    try:
        payload = {"node_meta": {"node_id": node_id}, "items": min_items}
        results = call_with_retries(payload)
        
        if results:
            cache_put(config.model, node_id, min_items, results)
            return {"results": results}
    except Exception as e:
        st.warning(f"OpenAI failed for node {node_id}: {e}")
        return None

    return None

# =============== Fallback Scoring ===============

def fallback_score_trackb_node(node_id: str, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fallback deterministic scoring for Track B"""
    results = []
    
    for i, q in enumerate(questions):
        text = normalize_text(q.get("question_text", ""))
        eol = q.get("eol", "")
        doc_id = q.get("doc_id", "")
        
        vocab, spelling, punct, readability, positive, cultural, total, flags = score_question(
            text, eol=eol, doc_id=doc_id
        )
        
        results.append({
            "question_index": i + 1,
            "B_Vocabulary": vocab,
            "B_Spelling": spelling,
            "B_Punctuation": punct,
            "B_Readability": readability,
            "B_Positive": positive,
            "B_Cultural": cultural,
            "B_Total": total,
            "flags": flags,
            "reason": "heuristic"
        })
    
    return {"results": results}

# =============== Data Loading Functions ===============

def normalize_questions(raw: Any) -> List[Dict[str, Any]]:
    """Return a list of question dicts regardless of container shape"""
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        for key in ("items", "questions", "data", "results"):
            val = raw.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        # fall back: first list-of-dicts value
        for v in raw.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
    return []

def canon_col(df: pd.DataFrame, key: str) -> str:
    """Find canonical column name"""
    low = {c.lower(): c for c in df.columns}
    for alias in CANON_COLS[key]:
        if alias in low:
            return low[alias]
    # fuzzy fallback
    for c in df.columns:
        if key in c.lower():
            return c
    raise KeyError(f"Could not find column for '{key}'. Columns: {list(df.columns)}")

def load_qc(qc_path) -> pd.DataFrame:
    """Load QC Excel file"""
    xls = pd.ExcelFile(qc_path)
    sheet = xls.sheet_names[0]  # Use first sheet
    df = pd.read_excel(qc_path, sheet_name=sheet)
    
    try:
        c_ch = canon_col(df, "chapter")
        c_st = canon_col(df, "stage")
        c_id = canon_col(df, "node_id")
        c_eo = canon_col(df, "eol")
    except KeyError as e:
        st.error(f"Missing required column: {e}")
        return pd.DataFrame()
    
    out = df[[c_ch, c_st, c_id, c_eo]].copy()
    out.columns = ["Chapter", "Stage", "Node_ID", "EOL"]
    out = out[out["Node_ID"].notna()]
    out["Node_ID"] = out["Node_ID"].astype(str).str.strip()
    
    # Remove duplicates by first occurrence
    out = out.drop_duplicates(subset=["Node_ID"], keep="first")
    
    return out

def find_node_json(questions_dir: str, node_id: str) -> Optional[str]:
    """Find JSON file for node"""
    pats = [
        os.path.join(questions_dir, f"{node_id}.json"),
        os.path.join(questions_dir, f"{node_id}-*.json"),
        os.path.join(questions_dir, f"*{node_id}*.json"),
        os.path.join(questions_dir, node_id, "*.json"),
        os.path.join(questions_dir, node_id, f"{node_id}.json"),
        os.path.join(questions_dir, "**", f"{node_id}.json"),
        os.path.join(questions_dir, "**", f"*{node_id}*.json"),
    ]
    
    for p in pats:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    return None

# =============== Processing Functions ===============

def process_node_trackb(node_info, questions_dir, use_ai, api_key, model):
    """Process a single node with Track B scoring"""
    node_id = node_info['node_id']
    chapter = node_info['chapter']
    stage = node_info['stage']
    
    try:
        # Find JSON file
        node_path = find_node_json(questions_dir, node_id)
        if not node_path:
            return None
        
        # Load questions
        with open(node_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        
        questions = normalize_questions(raw_data)
        if not questions:
            return None
        
        # Filter out empty questions
        questions = [q for q in questions if normalize_text(q.get("question_text", "")).strip()]
        if not questions:
            return None
        
        # Score with AI or fallback
        if use_ai and api_key:
            config = OpenAIConfig(
                use_openai=use_ai,
                api_key=api_key,
                model=model,
                temperature=0.0,
                max_retries=3
            )
            data = call_openai_trackb_node(config, node_id, questions)
            if not data:
                data = fallback_score_trackb_node(node_id, questions)
        else:
            data = fallback_score_trackb_node(node_id, questions)
        
        if not data or "results" not in data:
            return None
        
        # Process results
        results = data["results"]
        per_question = []
        
        for i, (result, question) in enumerate(zip(results, questions)):
            question_text = normalize_text(question.get("question_text", ""))
            format_norm = get_format_norm(question)
            options_count = get_options_count(question)
            
            per_question.append({
                "chapter": chapter,
                "stage": stage,
                "node_id": node_id,
                "question_index": i + 1,
                "question_text": question_text,
                "format_norm": format_norm,
                "options_norm_count": options_count,
                "B_Vocabulary": result.get("B_Vocabulary", 1),
                "B_Spelling": result.get("B_Spelling", 1),
                "B_Punctuation": result.get("B_Punctuation", 1),
                "B_Readability": result.get("B_Readability", 1),
                "B_Positive": result.get("B_Positive", 1),
                "B_Cultural": result.get("B_Cultural", 1),
                "B_Total": result.get("B_Total", 6),
                "flags_json": json.dumps(result.get("flags", [])),
            })
        
        # Aggregate node-level metrics
        df = pd.DataFrame(per_question)
        num_qs = len(df)
        
        node_summary = {
            "node_id": node_id,
            "stage": stage,
            "Num_Qs": num_qs,
            "Vocabulary": round(df["B_Vocabulary"].mean(), 2),
            "Spelling": round(df["B_Spelling"].mean(), 2),
            "Punctuation": round(df["B_Punctuation"].mean(), 2),
            "Readability": round(df["B_Readability"].mean(), 2),
            "Positive": round(df["B_Positive"].mean(), 2),
            "Cultural": round(df["B_Cultural"].mean(), 2),
            "Total_mean": round(df["B_Total"].mean(), 2),
            "pct_punct_issue": round((df["flags_json"].str.contains("punct_missing_end").sum() / num_qs * 100), 1),
            "pct_negative": round((df["flags_json"].str.contains("negative_word").sum() / num_qs * 100), 1),
            "pct_over_wload": round((df["flags_json"].str.contains("long_wload").sum() / num_qs * 100), 1),
            "pct_alien": round((df["flags_json"].str.contains("alien_ref").sum() / num_qs * 100), 1),
            "Comment": generate_node_comment(df),
            "_per_question": per_question,
        }
        
        return node_summary
        
    except Exception as e:
        st.warning(f"Error processing node {node_id}: {e}")
        return None

def generate_node_comment(df: pd.DataFrame) -> str:
    """Generate node-level comment (≤140 chars)"""
    issues = []
    
    # Check for top issues
    if df["B_Punctuation"].mean() < 2.5:
        issues.append("punctuation")
    if df["B_Spelling"].mean() < 2.5:
        issues.append("spelling")
    if df["B_Positive"].mean() < 2.5:
        issues.append("tone")
    if df["B_Vocabulary"].mean() < 2.5:
        issues.append("vocab")
    if df["B_Cultural"].mean() < 2.5:
        issues.append("cultural")
    if df["B_Readability"].mean() < 2.5:
        issues.append("readability")
    
    if not issues:
        return "Good quality across all dimensions."
    
    comment = f"Address: {', '.join(issues[:3])}"
    if len(comment) <= 140:
        return comment
    else:
        return f"Address: {', '.join(issues[:2])}"

# =============== Export Functions ===============

def export_trackb_data(all_questions: List[Dict], all_nodes: List[Dict], all_stages: List[Dict]) -> Tuple[bytes, str, str]:
    """Export Track B data to Excel and generate reports"""
    
    # Create Excel file
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        # Questions sheet
        if all_questions:
            questions_df = pd.DataFrame(all_questions)
            questions_df.to_excel(writer, sheet_name="TrackB_Questions", index=False)
        
        # Nodes sheet
        if all_nodes:
            nodes_df = pd.DataFrame(all_nodes)
            nodes_df.to_excel(writer, sheet_name="TrackB_Nodes", index=False)
        
        # Stages sheet
        if all_stages:
            stages_df = pd.DataFrame(all_stages)
            stages_df.to_excel(writer, sheet_name="TrackB_Stages", index=False)
    
    excel_bytes = output.getvalue()
    
    # Generate Markdown report
    markdown = generate_markdown_report(all_nodes, all_stages)
    
    # Generate CSV for clipboard
    csv_data = ""
    if all_nodes:
        nodes_df = pd.DataFrame(all_nodes)
        csv_data = nodes_df.to_csv(index=False, sep='\t')
    
    return excel_bytes, markdown, csv_data

def generate_markdown_report(all_nodes: List[Dict], all_stages: List[Dict]) -> str:
    """Generate Track B Markdown report"""
    markdown = "# Track B Quality & Hygiene Report\n\n"
    
    # Node blocks
    markdown += "## Node Analysis\n\n"
    markdown += "| Node ID | Num Qs | Vocabulary | Spelling | Punctuation | Readability | Positive | Cultural | Total | Comment |\n"
    markdown += "|---------|--------|------------|----------|-------------|-------------|----------|----------|-------|----------|\n"
    
    for node in all_nodes:
        markdown += f"| {node['node_id']} | {node['Num_Qs']} | {node['Vocabulary']} | {node['Spelling']} | {node['Punctuation']} | {node['Readability']} | {node['Positive']} | {node['Cultural']} | {node['Total_mean']} | {node['Comment'][:50]}... |\n"
    
    # Stage summary
    if all_stages:
        markdown += "\n## Stage Summary\n\n"
        markdown += "| Stage | Num Qs | Vocabulary | Spelling | Punctuation | Readability | Positive | Cultural | Total | Comment |\n"
        markdown += "|-------|--------|------------|----------|-------------|-------------|----------|----------|-------|----------|\n"
        
        for stage in all_stages:
            markdown += f"| {stage['stage']} | {stage['Num_Qs']} | {stage['Vocabulary']} | {stage['Spelling']} | {stage['Punctuation']} | {stage['Readability']} | {stage['Positive']} | {stage['Cultural']} | {stage['Total_mean']} | {stage['Comment'][:50]}... |\n"
    
    return markdown

# =============== Streamlit App ===============

def main():
    st.set_page_config(
        page_title="Track B — Quality & Hygiene Scorer",
        page_icon="📋",
        layout="wide"
    )
    
    st.title("📋 Track B — Quality & Hygiene Scorer")
    st.markdown("Upload your QC Excel file and Node JSONs to get Track B quality scores.")
    
    # Sidebar configuration
    with st.sidebar:
        st.subheader("🤖 OpenAI Configuration")

        api_default = ""
        used_source = None

        # Try secrets.toml
        try:
            if "OPENAI_API_KEY" in st.secrets:
                api_default = st.secrets["OPENAI_API_KEY"]
                used_source = "Streamlit Secrets"
        except Exception:
            pass

        # Fallback: environment variable
        if not api_default:
            env_val = os.getenv("OPENAI_API_KEY", "")
            if env_val:
                api_default = env_val
                used_source = "Environment variable"

        api_key = st.text_input(
            "OpenAI API key",
            value="",
            type="password",
            help="Paste your OpenAI API key, or leave blank to use environment/secrets."
        )
        if not api_key and api_default:
            api_key = api_default

        if used_source:
            st.caption(f"Using OPENAI_API_KEY from **{used_source}**.")

        model = st.selectbox("Model", [
            "gpt-4o",
            "gpt-4o-mini", 
            "o1-mini"
        ], index=0, help="gpt-4o recommended for best Track B scoring accuracy.")
        
        use_ai = st.checkbox("Use AI Scoring", value=True, help="Use OpenAI for scoring (recommended). Unchecked = deterministic fallback only.")
        
        if use_ai and not api_key:
            st.warning("⚠️ OpenAI API key required for AI scoring")
        elif use_ai and api_key:
            try:
                client = OpenAI(api_key=api_key, timeout=OPENAI_TIMEOUT)
                client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": "Please reply with a JSON object: {\"ok\": true}"}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0,
                    max_tokens=5,
                )
                st.success("✅ OpenAI API key is valid")
            except Exception as e:
                st.error(f"❌ OpenAI API key test failed: {e}")
    
    # Initialize session state
    if 'qc_data' not in st.session_state:
        st.session_state.qc_data = None
    if 'questions_dir' not in st.session_state:
        st.session_state.questions_dir = None
    
    # File upload section
    st.header("📁 Upload Files")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("1. QC Excel File")
        qc_file = st.file_uploader(
            "Upload QC Excel file",
            type=['xlsx', 'xls'],
            help="Excel file with Chapter, Stage, Node ID, and EOL columns"
        )
        
        if qc_file is not None:
            try:
                file_buffer = io.BytesIO(qc_file.getvalue())
                qc_data = load_qc(file_buffer)
                if not qc_data.empty:
                    st.session_state.qc_data = qc_data
                    st.success(f"✅ Loaded QC data: {len(qc_data)} rows")
                    st.dataframe(qc_data.head())
                else:
                    st.error("❌ Could not load QC data - check column names")
                
            except Exception as e:
                st.error(f"❌ Error loading QC file: {str(e)}")
    
    with col2:
        st.subheader("2. Node JSONs")

        # Upload method selection
        upload_method = st.radio(
            "Choose upload method:",
            ["Individual JSON files", "ZIP file"],
            horizontal=True
        )

        if upload_method == "Individual JSON files":
            json_files = st.file_uploader(
                "Upload Node JSON files",
                type=['json'],
                accept_multiple_files=True,
                help="Upload multiple JSON files containing question arrays"
            )

            if json_files:
                try:
                    tmp_dir = tempfile.mkdtemp()
                    node_folders = {}
                    for json_file in json_files:
                        # Extract node ID from filename or path
                        path_parts = json_file.name.replace('\\', '/').split('/')
                        if len(path_parts) > 1:
                            node_id = path_parts[-2]
                            filename = path_parts[-1]
                        else:
                            node_id = os.path.splitext(json_file.name)[0]
                            filename = json_file.name
                        
                        if node_id not in node_folders:
                            node_folders[node_id] = 0
                        
                        node_dir = os.path.join(tmp_dir, node_id)
                        os.makedirs(node_dir, exist_ok=True)
                        file_path = os.path.join(node_dir, filename)
                        with open(file_path, 'wb') as f:
                            f.write(json_file.getvalue())
                        node_folders[node_id] += 1

                    st.session_state.questions_dir = tmp_dir
                    json_file_list = glob.glob(os.path.join(tmp_dir, "**/*.json"), recursive=True)
                    st.success(f"✅ Uploaded {len(json_file_list)} JSON files across {len(node_folders)} nodes")
                except Exception as e:
                    st.error(f"❌ Error uploading JSON files: {str(e)}")
        else:
            json_zip = st.file_uploader(
                "Upload Node JSONs as ZIP file",
                type=['zip'],
                help="ZIP containing JSON files or folders with JSON files"
            )
            if json_zip is not None:
                try:
                    tmp_dir = tempfile.mkdtemp()
                    with zipfile.ZipFile(json_zip, 'r') as zip_ref:
                        zip_ref.extractall(tmp_dir)
                    st.session_state.questions_dir = tmp_dir
                    json_files = glob.glob(os.path.join(tmp_dir, "**/*.json"), recursive=True)
                    node_dirs = {os.path.basename(os.path.dirname(p)) for p in json_files}
                    st.success(f"✅ Extracted {len(json_files)} JSON files across {len(node_dirs)} nodes")
                except Exception as e:
                    st.error(f"❌ Error extracting ZIP file: {str(e)}")
    
    # Analysis section
    if st.session_state.qc_data is not None and st.session_state.questions_dir is not None:
        st.header("🎯 Track B Analysis")
        
        # Analysis mode selection
        analysis_mode = st.radio(
            "Choose analysis mode:",
            ["Single Chapter", "Complete Analysis"],
            horizontal=True,
            help="Single Chapter: Analyze one chapter. Complete Analysis: Process all data."
        )
        
        if analysis_mode == "Complete Analysis":
            st.subheader("📊 Complete Track B Analysis")
            
            if st.button("🚀 Start Complete Analysis", type="primary"):
                # Get all unique chapters and nodes
                all_chapters = st.session_state.qc_data['Chapter'].unique()
                
                # Prepare all nodes for processing
                all_nodes_info = []
                for _, row in st.session_state.qc_data.iterrows():
                    node_id = str(row["Node_ID"]).strip()
                    chapter = row["Chapter"]
                    stage = row["Stage"]
                    all_nodes_info.append({
                        'node_id': node_id,
                        'chapter': chapter,
                        'stage': stage
                    })
                
                total_nodes = len(all_nodes_info)
                st.write(f"Processing {total_nodes} nodes across {len(all_chapters)} chapters...")
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Process nodes in parallel
                start_time = time.time()
                all_results = []
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALLEL_WORKERS) as executor:
                    future_to_node = {
                        executor.submit(
                            process_node_trackb, 
                            node_info, 
                            st.session_state.questions_dir,
                            use_ai,
                            api_key,
                            model
                        ): node_info for node_info in all_nodes_info
                    }
                    
                    completed = 0
                    for future in concurrent.futures.as_completed(future_to_node):
                        result = future.result()
                        if result:
                            all_results.append(result)
                        
                        completed += 1
                        progress_bar.progress(completed / total_nodes)
                        
                        elapsed = time.time() - start_time
                        remaining = (elapsed / completed) * (total_nodes - completed) if completed > 0 else 0
                        status_text.text(f"Processed {completed}/{total_nodes} nodes - Est. {int(remaining)}s remaining")
                
                elapsed_time = time.time() - start_time
                
                # Display results
                if all_results:
                    st.success(f"✅ Analysis complete! Processed {len(all_results)} nodes in {elapsed_time:.1f}s")
                    
                    # Prepare data for export
                    all_questions = []
                    all_nodes = []
                    
                    for result in all_results:
                        all_questions.extend(result["_per_question"])
                        node_data = {k: v for k, v in result.items() if k != "_per_question"}
                        all_nodes.append(node_data)
                    
                    # Generate stage aggregations
                    all_stages = []
                    stages_df = pd.DataFrame(all_nodes)
                    for stage in stages_df['stage'].unique():
                        stage_data = stages_df[stages_df['stage'] == stage]
                        stage_summary = {
                            'stage': stage,
                            'Num_Qs': stage_data['Num_Qs'].sum(),
                            'Vocabulary': round(stage_data['Vocabulary'].mean(), 2),
                            'Spelling': round(stage_data['Spelling'].mean(), 2),
                            'Punctuation': round(stage_data['Punctuation'].mean(), 2),
                            'Readability': round(stage_data['Readability'].mean(), 2),
                            'Positive': round(stage_data['Positive'].mean(), 2),
                            'Cultural': round(stage_data['Cultural'].mean(), 2),
                            'Total_mean': round(stage_data['Total_mean'].mean(), 2),
                            'Comment': f"Stage average across {len(stage_data)} nodes"
                        }
                        all_stages.append(stage_summary)
                    
                    # Export data
                    excel_bytes, markdown_report, csv_data = export_trackb_data(all_questions, all_nodes, all_stages)
                    
                    # Display summary
                    st.subheader("📊 Track B Results")
                    display_df = pd.DataFrame(all_nodes)
                    st.dataframe(display_df, use_container_width=True)
                    
                    # Export options
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.download_button(
                            label="📥 Download Excel Report",
                            data=excel_bytes,
                            file_name="TrackB_Complete_Analysis.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    
                    with col2:
                        st.download_button(
                            label="📄 Download Markdown Report",
                            data=markdown_report,
                            file_name="TrackB_Report.md",
                            mime="text/markdown"
                        )
                    
                    with col3:
                        st.text_area(
                            "📋 Copy for Excel:",
                            value=csv_data,
                            height=200,
                            help="Select all and copy to paste into Excel"
                        )
                    
                    # Show markdown preview
                    with st.expander("📄 Markdown Report Preview"):
                        st.markdown(markdown_report)
                
                else:
                    st.warning("No results generated. Check your files and try again.")
        
        else:
            # Single chapter analysis
            st.subheader("🎯 Select Chapter to Analyze")
            
            chapters = sorted(st.session_state.qc_data["Chapter"].dropna().unique())
            selected_chapter = st.selectbox("Choose a chapter:", chapters)
            
            if selected_chapter and st.button("🚀 Start Chapter Analysis", type="primary"):
                # Filter data for selected chapter
                chapter_data = st.session_state.qc_data[st.session_state.qc_data["Chapter"] == selected_chapter]
                
                nodes_info = []
                for _, row in chapter_data.iterrows():
                    node_id = str(row["Node_ID"]).strip()
                    stage = row["Stage"]
                    nodes_info.append({
                        'node_id': node_id,
                        'chapter': selected_chapter,
                        'stage': stage
                    })
                
                st.write(f"Processing {len(nodes_info)} nodes in chapter: {selected_chapter}")
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                results = []
                for i, node_info in enumerate(nodes_info):
                    status_text.text(f"Processing node {i+1}/{len(nodes_info)}: {node_info['node_id']}")
                    
                    result = process_node_trackb(
                        node_info,
                        st.session_state.questions_dir,
                        use_ai,
                        api_key,
                        model
                    )
                    
                    if result:
                        results.append(result)
                    
                    progress_bar.progress((i + 1) / len(nodes_info))
                
                status_text.text("✅ Chapter analysis complete!")
                
                # Display results
                if results:
                    st.header("📊 Chapter Results")
                    
                    # Prepare data
                    all_questions = []
                    all_nodes = []
                    
                    for result in results:
                        all_questions.extend(result["_per_question"])
                        node_data = {k: v for k, v in result.items() if k != "_per_question"}
                        all_nodes.append(node_data)
                    
                    # Display summary
                    display_df = pd.DataFrame(all_nodes)
                    st.dataframe(display_df, use_container_width=True)
                    
                    # Export chapter data
                    excel_bytes, markdown_report, csv_data = export_trackb_data(all_questions, all_nodes, [])
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.download_button(
                            label="📥 Download Chapter Excel",
                            data=excel_bytes,
                            file_name=f"TrackB_{selected_chapter.replace(' ', '_')}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    
                    with col2:
                        st.text_area(
                            "📋 Copy for Excel:",
                            value=csv_data,
                            height=200,
                            help="Select all and copy to paste into Excel"
                        )
                
                else:
                    st.warning("No results generated for this chapter.")

if __name__ == "__main__":
    main()
