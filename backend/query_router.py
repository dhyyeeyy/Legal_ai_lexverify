"""
query_router.py
---------------
Detects the type of legal query from user input.

Query Types:
    CITATION_CHECK   — verify if a case / statute exists
    DOC_ANALYSIS     — audit an AI-generated legal document for hallucinations
    LEGAL_QA         — open legal question answered from retrieved sources
    BIAS_AUDIT       — check AI output for demographic / caste / gender bias
    SUMMARISE        — summarise any legal document, case, or text the user provides
"""

import re


QUERY_TYPES = {
    "CITATION_CHECK" : "Citation Check",
    "DOC_ANALYSIS"   : "Document Analysis",
    "LEGAL_QA"       : "Legal Q&A",
    "BIAS_AUDIT"     : "Bias Audit",
    "SUMMARISE"      : "Document Summary",
}

# ── Signal patterns per type ──────────────────────────────────

BIAS_SIGNALS = [
    r'\bbias\b', r'\bracial\b', r'\bgender\b', r'\bdiscriminat',
    r'\bdemographic\b', r'\bcaste\b', r'\breligion.{0,10}bias',
    r'\bfairness\b', r'\bprejudice\b', r'\bunfair\b',
    r'\bsexist\b', r'\bsexism\b', r'\bequality\b.{0,20}(check|audit|review)',
]

CITATION_SIGNALS = [
    r'\d{3,4}\s+[A-Z]',            # e.g. "AIR 1973" or "925 F.3d"
    r'\bv\.\s+[A-Z]',              # e.g. "Kesavananda v. State"
    r'is .{3,60} a real case',
    r'does .{3,60} exist',
    r'verify.{0,20}citation',
    r'check.{0,20}(case|citation|cite)',
    r'\breal case\b',
    r'\bcitation\b',
    r'\bcite\b.{0,20}(real|exist|valid|check)',
    r'(AIR|SCC|SCR|ALL|Bom|Cal|Mad|Del)\s+\d{4}',   # Indian law reporters
]

DOC_ANALYSIS_SIGNALS = [
    r'check (every|all|this|the)',
    r'audit this',
    r'review this (document|brief|draft)',
    r'here.{0,15}(brief|document|draft|contract|judgment|order)',
    r'(chatgpt|gpt|ai|gemini|claude).{0,20}(wrote|generated|produced|created)',
    r'ai.generated',
    r'flag.{0,20}(suspicious|hallucination|fabricat)',
    r'(hallucination|fabricat).{0,20}(check|detect|find)',
    r'verify (this|the|all) (document|citations|references)',
]

SUMMARISE_SIGNALS = [
    r'\bsummar(ise|ize|y)\b',
    r'\bbrief(ly)?\b.{0,20}(explain|describe|tell)',
    r'\bkey (points|takeaways|findings|holdings|facts)\b',
    r'\bwhat (happened|is|was|does).{0,30}(case|judgment|order|act|section)\b',
    r'\bgist\b',
    r'\boverview\b',
    r'\bexplain (this|the) (case|document|judgment|order|ruling|act)\b',
    r'\btldr\b',
    r'\bin (simple|plain|brief) (terms|words|language)\b',
    r'\bsummarise (this|the|my)\b',
    r'\bwhat does (this|the) (document|case|judgment) (say|mean|hold)\b',
]


def detect_query_type(query: str) -> str:
    """
    Returns one of: CITATION_CHECK, DOC_ANALYSIS, LEGAL_QA, BIAS_AUDIT, SUMMARISE

    Priority order (doc spec):
        1. DOC_ANALYSIS   — checked first; "check every citation in this brief"
        2. CITATION_CHECK — "is X v. Y a real case?"
        3. BIAS_AUDIT     — checked on query[:200] ONLY (user's own words, not pasted doc)
        4. SUMMARISE      — "summarise this case"
        5. LEGAL_QA       — fallback

    BIAS is checked on query[:200] only — prevents pasted document content
    (e.g. text mentioning "racial segregation") from triggering a BIAS_AUDIT
    when the user actually wants a DOC_ANALYSIS or CITATION_CHECK.
    """
    q       = query.lower()
    q_short = query[:200].lower()   # user's own words only

    # 1. DOC_ANALYSIS — highest priority
    for pattern in DOC_ANALYSIS_SIGNALS:
        if re.search(pattern, q):
            return "DOC_ANALYSIS"

    # 2. CITATION_CHECK
    for pattern in CITATION_SIGNALS:
        if re.search(pattern, q, re.IGNORECASE):
            return "CITATION_CHECK"

    # 3. BIAS_AUDIT — only on first 200 chars
    for pattern in BIAS_SIGNALS:
        if re.search(pattern, q_short):
            return "BIAS_AUDIT"

    # 4. SUMMARISE
    for pattern in SUMMARISE_SIGNALS:
        if re.search(pattern, q):
            return "SUMMARISE"

    # 5. Fallback
    return "LEGAL_QA"


def get_type_label(query_type: str) -> str:
    return QUERY_TYPES.get(query_type, "Legal Q&A")