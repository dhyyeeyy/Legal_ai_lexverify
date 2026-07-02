"""
trust_score.py
--------------
Computes Red / Amber / Green trust score from:
    - LLM response flags (UNVERIFIED, FABRICATED, INACCURATE)
    - Retrieval quality (cosine distance)
    - Live verification results from legislative.gov.in

Score is NEVER shown to user — it drives tone_instruction() and closing_note()
which shape the final answer's confidence level naturally.
"""

from dataclasses import dataclass, field
from typing import List
from retriever import RetrievedChunk


@dataclass
class TrustScore:
    level   : str
    score   : int
    reasons : List[str] = field(default_factory=list)

    def tone_instruction(self) -> str:
        if self.level == "GREEN":
            return (
                "The retrieved sources strongly support this answer. "
                "Present the response with confidence and authority. "
                "No caveats needed unless the LLM itself flagged uncertainty."
            )
        elif self.level == "AMBER":
            return (
                "The retrieved sources partially support this answer. "
                "Weave in measured, natural language that signals the user "
                "should treat this as a helpful starting point rather than "
                "a definitive ruling — for example: 'based on the sources "
                "available', 'it would be worth confirming this with a "
                "qualified lawyer', or 'the available records suggest...'. "
                "Do not be alarmist — just measured."
            )
        else:
            return (
                "The retrieved sources do not strongly support this answer, "
                "or potential fabrication / inaccuracy was detected. "
                "Frame the response cautiously throughout — use language like "
                "'the information available on this is limited', 'independent "
                "verification is strongly recommended before relying on this', "
                "or 'this could not be fully confirmed from the legal database'. "
                "Be helpful but make it clear the user should not rely on this "
                "without consulting a qualified legal professional."
            )

    def closing_note(self) -> str:
        if self.level == "GREEN":
            return ""
        elif self.level == "AMBER":
            return (
                "\n\nThe sources consulted provide a solid basis for this response, "
                "though for matters with significant legal consequence, "
                "it is always advisable to verify with an authorised legal professional."
            )
        else:
            return (
                "\n\n⚠️ This response could not be fully verified against the available "
                "legal database. Some information may be incomplete or require "
                "independent confirmation. Please consult a qualified lawyer before "
                "relying on this for any legal decision."
            )


def compute_trust_score(
    response_text : str,
    chunks        : List[RetrievedChunk],
    query_type    : str,
    verifications : list = None,
) -> TrustScore:
    text    = response_text.upper()
    reasons : List[str] = []
    score   = 100

    # ── LLM response flags ────────────────────────────────────
    unverified_count = text.count("[UNVERIFIED]")
    fabricated_count = text.count("FABRICATED")
    inaccurate_count = text.count("INACCURATE")

    if fabricated_count > 0:
        score -= 40 * min(fabricated_count, 2)
        reasons.append(f"{fabricated_count} fabricated citation(s) detected")

    if inaccurate_count > 0:
        score -= 20 * min(inaccurate_count, 2)
        reasons.append(f"{inaccurate_count} inaccurate claim(s) found")

    if unverified_count > 0:
        score -= 15 * min(unverified_count, 3)
        reasons.append(f"{unverified_count} unverified claim(s) flagged")

    # ── Verdict keywords ──────────────────────────────────────
    if "HALLUCINATION RISK: HIGH" in text:
        score -= 35
        reasons.append("High hallucination risk")
    elif "HALLUCINATION RISK: MEDIUM" in text:
        score -= 20
        reasons.append("Medium hallucination risk")

    if "BIAS DETECTED" in text and "NO BIAS DETECTED" not in text:
        score -= 30
        reasons.append("Bias detected in content")

    if "NOT FOUND IN RETRIEVED SOURCES" in text:
        score -= 15
        reasons.append("Some claims not found in legal database")

    # ── Retrieval quality ─────────────────────────────────────
    if chunks:
        top  = chunks[:3]
        avg  = sum(c.distance for c in top) / len(top)
        if avg > 0.7:
            score -= 15
            reasons.append("Low retrieval confidence")

    # ── Live verification signal ──────────────────────────────
    # Confirmed statutes boost score; unconfirmed reduce it
    if verifications:
        confirmed   = sum(1 for v in verifications if v.get("found"))
        unconfirmed = len(verifications) - confirmed

        if confirmed > 0:
            boost = min(confirmed * 8, 20)   # max +20
            score += boost
            reasons.append(f"{confirmed} statute(s) confirmed on legislative.gov.in")

        if unconfirmed > 0:
            score -= unconfirmed * 10
            reasons.append(f"{unconfirmed} statute(s) not found on legislative.gov.in")

    # ── Clamp and classify ────────────────────────────────────
    score = max(0, min(100, score))

    if score >= 75:
        return TrustScore("GREEN", score, reasons)
    elif score >= 45:
        return TrustScore("AMBER", score, reasons)
    else:
        return TrustScore("RED",   score, reasons)