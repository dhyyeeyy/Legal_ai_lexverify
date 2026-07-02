"""
rag_pipeline.py
---------------
Core RAG pipeline with jurisdiction-aware routing.

Step 0  — gemini-2.5-flash-lite classifies jurisdiction (INDIA/US/BOTH/GENERAL)
Step 1  — Detect query type
Step 2  — Route sources:
            INDIA   → ChromaDB only
            US      → CourtListener only
            BOTH    → ChromaDB + CourtListener
            GENERAL → Google Search grounding (no ChromaDB, no CourtListener)
            INDIA (weak retrieval) → Google Search grounding fallback
Step 3  — Build prompt with correct system prompt + context
Step 4  — gemini-2.5-flash generates answer (with retry on overload)
Step 5  — Trust score
Step 6  — Tone reshaping
Step 7  — Closing note
Step 8  — Build sources list

Jurisdiction routing:
    INDIA   — Indian Constitution, SC judgments, Indian statutes
    US      — US federal/state case law, US Constitution
    BOTH    — Comparative or cross-jurisdiction queries
    GENERAL — Everything else: legal concepts, international law,
              general legal knowledge, procedural questions,
              or when INDIA/US retrieval confidence is too low
"""

import concurrent.futures
import os
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

from google.genai import Client, types
from openai import OpenAI

from query_router   import detect_query_type, get_type_label
from retriever      import LegalRetriever, RetrievedChunk
from prompt_builder import (
    build_prompt,
    get_system_prompt,
    JURISDICTION_CLASSIFIER_PROMPT,
    FOLLOWUP_SYSTEM_PROMPT,
    FOLLOWUP_CLASSIFIER_PROMPT,
    build_conversational_prompt,
    SYSTEM_PROMPT_GENERAL,
)
from trust_score            import TrustScore, compute_trust_score
from courtlistener_verifier import CourtListenerVerifier


# ── Model strings ─────────────────────────────────────────────
CLASSIFIER_MODEL  = "gemini-2.5-flash-lite"
GENERATOR_MODEL   = "gemini-2.5-flash"
GROQ_PRIMARY      = "llama-3.3-70b-versatile"        # 128K context, fast
GROQ_LARGE        = "meta-llama/llama-4-scout-17b-16e-instruct"  # 10M context, for big docs
OPENROUTER_BACKUP = "meta-llama/llama-3.3-70b-instruct:free"     # OpenRouter fallback

# ── Retry config ──────────────────────────────────────────────
MAX_RETRIES  = 3
RETRY_DELAYS = [5, 15, 30]

# ── Retrieval quality threshold ───────────────────────────────
# Cosine distance above this = weak retrieval → fall back to Google Search
WEAK_RETRIEVAL_THRESHOLD = 0.65

# ── Context size threshold ────────────────────────────────────
# Estimated tokens above this → route to large-context model (Llama 4 Scout)
# Covers DOC_ANALYSIS where user pastes a full judgment (50–100 pages)
LARGE_CONTEXT_TOKEN_THRESHOLD = 50_000

groq_api_keys = []
with open("groq_api_keys.txt", "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()   # strips \r, \n, and stray whitespace — not just \n
        if line:               # skip blank lines instead of adding "" as a fake key
            groq_api_keys.append(line)
            

courtlistener_api_keys = []
with open("courtlistener_api_keys.txt", "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()   # strips \r, \n, and stray whitespace — not just \n
        if line:               # skip blank lines instead of adding "" as a fake key
            courtlistener_api_keys.append(line)
# ── Response dataclass ────────────────────────────────────────

@dataclass
class LegalResponse:
    answer        : str
    sources       : List[str]
    query_type    : str
    jurisdiction  : str   = "INDIA"
    is_followup   : bool  = False
    elapsed_sec   : float = 0.0
    used_search   : bool  = False    # True when Google Search grounding was used
    _trust        : TrustScore = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "answer"      : self.answer,
            "query_type"  : self.query_type,
            "jurisdiction": self.jurisdiction,
            "is_followup" : self.is_followup,
            "used_search" : self.used_search,
        }


# ── US citation extractor ─────────────────────────────────────

US_CITATION_PATTERN = re.compile(
    r'\d+\s+[A-Z][A-Za-z.]+\s+\d+'
    r'|[A-Z][a-z]+\s+v\.\s+[A-Z][a-z]+'
)

def extract_us_citations(text: str) -> List[str]:
    return list(dict.fromkeys(
        m.group().strip()
        for m in US_CITATION_PATTERN.finditer(text)
    ))[:5]


# ── Pipeline ──────────────────────────────────────────────────

class LegalRAGPipeline:

    def __init__(
        self,
        chroma_path      : str,
        gemini_api_keys  : list,
        embed_model      : str = "all-MiniLM-L6-v2",
        device           : str = "cpu",
    ):
        self.api_keys          = gemini_api_keys if isinstance(gemini_api_keys, list) else [gemini_api_keys]
        self.current_key_index = 0
        self.client            = Client(api_key=self.api_keys[self.current_key_index])

        # ── Secondary generators (Groq + OpenRouter) ──────────
        # Used when Gemini returns 503 overloaded / quota exhausted.
        # Groq is tried first (faster, LPU hardware).
        # OpenRouter is the final non-Gemini fallback.

        # Groq — supports multiple keys via GROQ_API_KEYS (comma-separated)
        # Falls back to GROQ_API_KEY (single key) for backwards compatibility
        groq_keys_env = os.getenv("GROQ_API_KEYS", os.getenv("GROQ_API_KEY", ""))
        self.groq_keys = [k.strip() for k in groq_keys_env.split(",") if k.strip()]
        self.groq_keys = self.groq_keys + groq_api_keys
        self.groq_key_index = 0
        self.groq_client = OpenAI(
            base_url = "https://api.groq.com/openai/v1",
            api_key  = self.groq_keys[0],
        ) if self.groq_keys else None

        or_key = os.getenv("OPENROUTER_API_KEY", "")
        self.openrouter_client = OpenAI(
            base_url = "https://openrouter.ai/api/v1",
            api_key  = or_key,
        ) if or_key else None

        self.retriever = LegalRetriever(
            chroma_path = chroma_path,
            embed_model = embed_model,
            device      = device,
        )

        cl_token = os.getenv("COURTLISTENER_API_TOKEN", "").strip()
        if not cl_token and courtlistener_api_keys:
            cl_token = courtlistener_api_keys[0].strip()

        self.cl_verifier = CourtListenerVerifier(api_token=cl_token) if cl_token else None

        print(f"✅ Pipeline ready")
        print(f"   Classifier    : {CLASSIFIER_MODEL}")
        print(f"   Generator     : {GENERATOR_MODEL} (primary)")
        print(f"   Groq fallback : {'✅ enabled — ' + str(len(self.groq_keys)) + ' key(s) (' + GROQ_PRIMARY + ')' if self.groq_client else '⚠️  disabled (no GROQ_API_KEYS)'}")
        print(f"   OR fallback   : {'✅ enabled (' + OPENROUTER_BACKUP + ')' if self.openrouter_client else '⚠️  disabled (no OPENROUTER_API_KEY)'}")
        print(f"   Gemini keys   : {len(self.api_keys)} key(s) (current: key {self.current_key_index + 1})")
        print(f"   ChromaDB      : {chroma_path}")
        print(f"   CourtListener : {'enabled' if cl_token else '⚠️  disabled (no token)'}")
        print(f"   Google Search : enabled (GENERAL jurisdiction + weak retrieval fallback)")

    def _rotate_api_key(self):
        self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
        self.client = Client(api_key=self.api_keys[self.current_key_index])
        print(f"⚠️  Rotated to Gemini key {self.current_key_index + 1}/{len(self.api_keys)}")

    def _rotate_groq_key(self):
        self.groq_key_index = (self.groq_key_index + 1) % len(self.groq_keys)
        self.groq_client = OpenAI(
            base_url = "https://api.groq.com/openai/v1",
            api_key  = self.groq_keys[self.groq_key_index],
        )
        print(f"⚠️  Rotated to Groq key {self.groq_key_index + 1}/{len(self.groq_keys)}")

    # ── Public entry point ────────────────────────────────────

    def ask(self, query: str, history: list = None, attachments: list = None) -> LegalResponse:
        t0          = time.time()
        history     = history or []
        attachments = attachments or []

        # If files are attached, skip follow-up check and go straight to full pipeline
        # Files always need the full RAG + Gemini vision path
        if not attachments and history:
            if self._is_followup(query, history):
                return self._chat_reply(query, history, t0)

        jurisdiction = self._classify_jurisdiction(query)
        return self._full_pipeline(query, history, t0, jurisdiction, attachments)

    # ── Follow-up detection ───────────────────────────────────

    def _is_followup(self, query: str, history: list) -> bool:
        history_text = ""
        for msg in history[-4:]:
            role    = "User" if msg["role"] == "user" else "Assistant"
            content = msg["content"][:300]
            history_text += f"{role}: {content}\n"

        prompt = FOLLOWUP_CLASSIFIER_PROMPT.format(
            history = history_text,
            query   = query,
        )

        try:
            response = self.client.models.generate_content(
                model    = CLASSIFIER_MODEL,
                contents = prompt,
                config   = types.GenerateContentConfig(
                    temperature       = 0.0,
                    max_output_tokens = 5,
                ),
            )
            result = response.text.strip().upper()
            print(f"  [FollowUp] Classifier: '{result}'")
            return "FOLLOWUP" in result

        except Exception as e:
            print(f"  [FollowUp] Classifier failed: {e} — defaulting to full pipeline")
            return False

    def _chat_reply(self, query: str, history: list, t0: float) -> LegalResponse:
        print("  [Pipeline] Follow-up detected — using conversational reply")
        prompt = build_conversational_prompt(query, history)

        try:
            reply = self._generate(prompt, FOLLOWUP_SYSTEM_PROMPT)

            if "REQUIRES_FULL_PIPELINE" in reply:
                print("  [Pipeline] Follow-up escalated to full pipeline")
                return self._full_pipeline(query, history, t0)

            return LegalResponse(
                answer       = reply,
                sources      = [],
                query_type   = "Follow-up",
                jurisdiction = "GENERAL",
                is_followup  = True,
                elapsed_sec  = round(time.time() - t0, 2),
            )

        except Exception as e:
            print(f"  [Pipeline] Chat reply failed: {e} — falling back to full pipeline")
            return self._full_pipeline(query, [], t0)

    # ── Full pipeline ─────────────────────────────────────────

    def _full_pipeline(
        self,
        query        : str,
        history      : list,
        t0           : float,
        jurisdiction : str  = None,
        attachments  : list = None,
    ) -> LegalResponse:

        attachments = attachments or []
        has_files   = len(attachments) > 0

        if jurisdiction is None:
            jurisdiction = self._classify_jurisdiction(query)
        print(f"  [Pipeline] Jurisdiction : {jurisdiction}")
        if has_files:
            names = [a["name"] for a in attachments]
            print(f"  [Pipeline] Attachments  : {len(attachments)} file(s) — {names}")

        # Step 1 — Query type
        query_type = detect_query_type(query)
        print(f"  [Pipeline] Query type   : {query_type}")

        # Step 2 — Route data sources
        chunks        = []
        verifications = []
        used_search   = False

        if jurisdiction == "GENERAL":
            print(f"  [Pipeline] GENERAL query — routing to Google Search grounding")
            used_search = True

        elif jurisdiction == "INDIA":
            chunks = self.retriever.retrieve(query, query_type)
            print(f"  [Pipeline] ChromaDB     : {len(chunks)} chunks")
            if self._retrieval_is_weak(chunks):
                print(f"  [Pipeline] Retrieval weak — adding Google Search grounding")
                used_search = True

        elif jurisdiction == "US":
            print(f"  [Pipeline] ChromaDB     : SKIPPED (US query)")
            verifications = self._run_courtlistener(query, query_type)
            print(f"  [Pipeline] CourtListener: {len(verifications)} result(s)")
            if not verifications:
                print(f"  [Pipeline] CourtListener returned nothing — adding Google Search grounding")
                used_search = True

        elif jurisdiction == "BOTH":
            chunks = self.retriever.retrieve(query, query_type, k_override=3)
            print(f"  [Pipeline] ChromaDB     : {len(chunks)} chunks (capped)")
            verifications = self._run_courtlistener(query, query_type)
            print(f"  [Pipeline] CourtListener: {len(verifications)} result(s)")
            if self._retrieval_is_weak(chunks) and not verifications:
                print(f"  [Pipeline] Both sources weak — adding Google Search grounding")
                used_search = True

        # Step 3 — Build prompt
        system_prompt = get_system_prompt(jurisdiction)
        prompt = build_prompt(
            query         = query,
            query_type    = query_type,
            chunks        = chunks,
            verifications = verifications,
            jurisdiction  = jurisdiction,
            history       = history,
        )

        # Step 4 — Generate answer
        # Files present → Gemini multimodal (Groq/OpenRouter have no vision support)
        # No files → normal fallback chain
        if has_files:
            print(f"  [Pipeline] Multimodal generation (Gemini vision)")
            raw_text = self._generate_multimodal(prompt, system_prompt, attachments)
        elif used_search:
            raw_text = self._generate_with_search(prompt, system_prompt, history=history)
        else:
            raw_text = self._generate(prompt, system_prompt, history=history)

        # Step 5 — Trust score
        trust = compute_trust_score(
            response_text = raw_text,
            chunks        = chunks,
            query_type    = query_type,
            verifications = verifications,
        )

        # Boost trust slightly when Google Search grounding was used and
        # no red flags appear in the response — search grounding reduces hallucination
        if used_search and trust.level == "AMBER":
            print(f"  [Trust] Search grounding used — holding AMBER (not auto-upgrading)")

        # Step 6 — Tone reshape for AMBER/RED
        if trust.level in ("AMBER", "RED"):
            final_text = self._generate(
                self._tone_reshape_prompt(raw_text, trust.tone_instruction()),
                system_prompt,
                history=history,
            )
        else:
            final_text = raw_text

        # Step 7 — Closing note
        final_text += trust.closing_note()

        # Step 8 — Sources
        sources = self._build_sources(chunks, verifications, used_search)

        return LegalResponse(
            answer       = final_text,
            sources      = sources,
            query_type   = get_type_label(query_type),
            jurisdiction = jurisdiction,
            is_followup  = False,
            elapsed_sec  = round(time.time() - t0, 2),
            used_search  = used_search,
            _trust       = trust,
        )

    # ── Retrieval quality check ───────────────────────────────

    def _retrieval_is_weak(self, chunks: List[RetrievedChunk]) -> bool:
        """
        Returns True if ChromaDB retrieval confidence is too low to be useful.
        Cosine distance: 0.0 = identical, 1.0 = completely unrelated.
        Threshold of 0.65 means the top chunks are loosely related at best.
        """
        if not chunks:
            return True
        top = chunks[:3]
        avg = sum(c.distance for c in top) / len(top)
        print(f"  [Retrieval] Avg cosine distance (top 3): {avg:.3f} — threshold: {WEAK_RETRIEVAL_THRESHOLD}")
        return avg > WEAK_RETRIEVAL_THRESHOLD

    # ── Jurisdiction classifier ───────────────────────────────

    def _classify_jurisdiction(self, query: str) -> str:
        """
        Classify query into one of four jurisdictions:
            INDIA   — Indian law (Constitution, SC judgments, Indian statutes)
            US      — US law (federal/state cases, US Constitution)
            BOTH    — Comparative or cross-jurisdiction
            GENERAL — General legal knowledge, international law,
                      legal concepts, or ambiguous queries

        Flow:
            1. Keyword pre-check — strong signals skip the LLM call entirely
            2. LLM classifier (Flash-Lite) — handles ambiguous cases
            3. Keyword fallback — if LLM fails, use keyword detection
        """
        keyword_result = self._keyword_jurisdiction(query)

        # Strong unambiguous keyword signal — skip LLM
        if keyword_result in ("US", "INDIA"):
            print(f"  [Classifier] Strong keyword → {keyword_result} (skipping LLM)")
            return keyword_result

        # LLM classifier for ambiguous cases (now includes GENERAL)
        prompt = JURISDICTION_CLASSIFIER_PROMPT.format(query=query)

        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.models.generate_content(
                    model    = CLASSIFIER_MODEL,
                    contents = prompt,
                    config   = types.GenerateContentConfig(
                        temperature       = 0.0,
                        max_output_tokens = 10,
                    ),
                )
                result = response.text.strip().upper()
                print(f"  [Classifier] LLM response: '{result}'")

                for word in ("BOTH", "US", "INDIA", "GENERAL"):
                    if word in result:
                        return word

                print(f"  [Classifier] Unexpected '{result}' — using keyword fallback")
                return keyword_result

            except Exception as e:
                err_str = str(e).lower()
                is_quota  = any(x in err_str for x in ["429", "quota", "rate limit", "resource exhausted"])
                is_overload = any(x in err_str for x in ["503", "overloaded", "unavailable"])

                print(f"  [Classifier] Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")

                if is_quota and self.current_key_index < len(self.api_keys) - 1:
                    self._rotate_api_key()
                    continue

                if (is_overload or is_quota) and attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAYS[attempt])
                elif attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAYS[attempt])

        print(f"  [Classifier] All retries failed — using keyword fallback: {keyword_result}")
        return keyword_result

    def _keyword_jurisdiction(self, query: str) -> str:
        """
        Fast keyword-based jurisdiction detection.
        Returns INDIA, US, BOTH, or GENERAL.
        GENERAL is the new default for queries with no legal jurisdiction signals.
        """
        q = query.lower()

        # Strong US signals
        us_strong = [
            r'\d+\s+u\.s\.\s+\d+',
            r'\d+\s+f\.\d[a-z]+\s+\d+',
            r'\d+\s+s\.ct\.\s+\d+',
            r'\d+\s+f\.supp',
            r'\b(1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th|11th)\s+cir',
            r'\bscotus\b',
            r'\bsupreme court of the united states\b',
        ]

        # Strong India signals
        india_strong = [
            r'\d+\s+scc\s+\d+',
            r'\bair\s+\d{4}\s+sc\b',
            r'\bair\s+\d{4}\b',
            r'\bsupreme court of india\b',
            r'\bconstitution of india\b',
            r'\b(ipc|crpc|iea|pocso|ndps)\b',
            r'\bhigh court of (kerala|gujarat|bombay|madras|calcutta|delhi|allahabad)\b',
        ]

        # Weak signals — only as tiebreaker
        us_weak = [
            r'\bfirst amendment\b', r'\bfourth amendment\b',
            r'\bfifth amendment\b', r'\bfourteenth amendment\b',
            r'\bdue process\b',
        ]
        india_weak = [
            r'\barticle\s+\d+\b',
            r'\bfundamental rights\b',
            r'\bwrit petition\b',
            r'\bbasic structure\b',
        ]

        us_s    = sum(1 for p in us_strong    if re.search(p, q))
        india_s = sum(1 for p in india_strong if re.search(p, q))
        us_w    = sum(1 for p in us_weak      if re.search(p, q))
        india_w = sum(1 for p in india_weak   if re.search(p, q))

        print(f"  [Jurisdiction] US strong={us_s} weak={us_w} | India strong={india_s} weak={india_w}")

        if us_s > 0 and india_s > 0:  return "BOTH"
        if us_s > 0:                   return "US"
        if india_s > 0:                return "INDIA"
        if us_w > 0 and india_w == 0:  return "US"
        if india_w > 0 and us_w == 0:  return "INDIA"

        # No jurisdiction signals at all → GENERAL
        # The LLM classifier will make the final call; this is just the keyword fallback
        return "GENERAL"

    # ── CourtListener ─────────────────────────────────────────

    def _run_courtlistener(self, query: str, query_type: str) -> list:
        if not self.cl_verifier:
            print("  [Pipeline] CourtListener disabled — no token")
            return []
        try:
            if query_type in ("CITATION_CHECK", "DOC_ANALYSIS"):
                results = self.cl_verifier.verify_citations(query)
                return [r.to_dict() for r in results]
            else:
                citations = extract_us_citations(query)
                if not citations:
                    return []
                return [self.cl_verifier.verify(c) for c in citations[:3]]
        except Exception as e:
            print(f"  [CourtListener] Error: {e}")
            return []

    # ── Token estimation ──────────────────────────────────────

    def _estimate_tokens(self, prompt: str, system_prompt: str, history: list) -> int:
        """
        Rough estimate: 1 token ≈ 4 characters.
        Includes prompt + system prompt + full conversation history.
        Used to decide whether to route DOC_ANALYSIS pastes to a
        large-context model (Llama 4 Scout, 10M) instead of the default.
        """
        total_chars = len(prompt) + len(system_prompt)
        for msg in history:
            total_chars += len(msg.get("content", ""))
        return total_chars // 4

    def _needs_large_context(self, prompt: str, system_prompt: str, history: list) -> bool:
        estimated = self._estimate_tokens(prompt, system_prompt, history)
        print(f"  [Context] Estimated tokens: ~{estimated:,}")
        return estimated > LARGE_CONTEXT_TOKEN_THRESHOLD

    # ── Multimodal generation (Gemini vision — PDFs and images) ──

    def _generate_multimodal(
        self,
        prompt       : str,
        system_prompt: str,
        attachments  : list,
    ) -> str:
        """
        Build a Gemini multimodal request with attached files (PDF or images).

        Gemini natively reads the file content — no OCR library needed.
        Groq and OpenRouter have no vision support, so there is NO fallback
        here if Gemini fails. If Gemini is down, the user gets a clear error.

        content order: [file_part, file_part, ..., text_prompt]
        Gemini processes files first, then the prompt that refers to them.
        """
        import base64

        content_parts = []

        for att in attachments:
            try:
                raw_bytes = base64.b64decode(att["base64_data"])
                content_parts.append(
                    types.Part.from_bytes(
                        data      = raw_bytes,
                        mime_type = att["mime_type"],
                    )
                )
                print(f"  [Multimodal] Attached: {att['name']} ({att['mime_type']}, {len(raw_bytes)//1024}KB)")
            except Exception as e:
                print(f"  [Multimodal] Failed to decode {att['name']}: {e}")

        # Append the text prompt after all files
        content_parts.append(types.Part.from_text(text=prompt))

        if len(content_parts) == 1:
            # Every attachment failed to decode — only the text prompt survived
            raise RuntimeError("All attached files failed to decode. Please try re-uploading.")

        last_error = "Unknown error"
        for attempt in range(MAX_RETRIES):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    future = ex.submit(
                        self.client.models.generate_content,
                        model    = GENERATOR_MODEL,
                        contents = types.Content(role="user", parts=content_parts),
                        config   = types.GenerateContentConfig(
                            system_instruction = system_prompt,
                            temperature        = 0.2,
                        ),
                    )
                    response = future.result(timeout=60)  # longer timeout for large files
                print(f"  [Multimodal] ✅ Success")
                return response.text.strip()

            except concurrent.futures.TimeoutError:
                print(f"  [Multimodal] ⏱ Timed out (attempt {attempt+1}/{MAX_RETRIES})")
                last_error = "Request timed out"

            except Exception as e:
                err = str(e).lower()
                is_quota    = any(x in err for x in ["429", "quota", "rate limit", "resource exhausted"])
                is_overload = any(x in err for x in ["503", "overloaded", "unavailable"])
                print(f"  [Multimodal] Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
                last_error = str(e)

                if is_quota and self.current_key_index < len(self.api_keys) - 1:
                    self._rotate_api_key()
                    continue

                if (is_overload or is_quota) and attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAYS[attempt])
                    continue

                if not (is_overload or is_quota):
                    break

        raise RuntimeError(
            "Gemini vision failed while analysing the attached file(s). "
            f"Underlying error: {last_error}"
        )

    # ── Standard generation (Gemini → Groq → OpenRouter) ─────

    def _generate(self, prompt: str, system_prompt: str, history: list = None) -> str:
        """
        Generation priority for INDIA / US / BOTH queries:

            1. Gemini 2.5 Flash  — primary (best legal reasoning + citation quality)
               ↓ 503 overloaded / quota exhausted / timeout
            2. Groq Llama 3.3 70B — secondary (fast LPU, 128K context, free)
               ↓ rate limited or unavailable
            3. OpenRouter Llama 3.3 70B — tertiary fallback (free tier)
               ↓ all fail
            RuntimeError raised — caller surfaces error to user

        For DOC_ANALYSIS with large pasted documents (>50K estimated tokens),
        Groq routes to Llama 4 Scout (10M context) instead of Llama 3.3 70B.

        NOTE: GENERAL jurisdiction always calls _generate_with_search instead,
        so this method never receives GENERAL queries.
        """
        history = history or []
        large   = self._needs_large_context(prompt, system_prompt, history)

        # ── 1. Gemini 2.5 Flash ───────────────────────────────
        for attempt in range(MAX_RETRIES):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    future = ex.submit(
                        self.client.models.generate_content,
                        model    = GENERATOR_MODEL,
                        contents = prompt,
                        config   = types.GenerateContentConfig(
                            system_instruction = system_prompt,
                            temperature        = 0.2,
                        ),
                    )
                    response = future.result(timeout=25)   # hard timeout — prevents socket hang
                print(f"  [Gemini] ✅ Success")
                return response.text.strip()

            except concurrent.futures.TimeoutError:
                print(f"  [Gemini] ⏱ Timed out after 25s (attempt {attempt+1}/{MAX_RETRIES})")

            except Exception as e:
                err = str(e).lower()
                is_quota    = any(x in err for x in ["429", "quota", "rate limit", "resource exhausted"])
                is_overload = any(x in err for x in ["503", "overloaded", "unavailable"])
                print(f"  [Gemini] Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")

                # Rotate Gemini key on quota before retrying
                if is_quota and self.current_key_index < len(self.api_keys) - 1:
                    self._rotate_api_key()
                    continue  # retry immediately with new key

                # On overload/quota with no more keys — short wait then retry
                if (is_overload or is_quota) and attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAYS[attempt])
                    continue

                # Non-transient error — break immediately to Groq
                if not (is_overload or is_quota):
                    print(f"  [Gemini] Non-transient error — skipping remaining retries")
                    break

        # ── 2. Groq ───────────────────────────────────────────
        if self.groq_client:
            # Large doc → Llama 4 Scout (10M context); normal → Llama 3.3 70B (128K)
            groq_model = GROQ_LARGE if large else GROQ_PRIMARY
            print(f"  [Groq] Trying {groq_model}{'  (large context)' if large else ''}…")

            for attempt in range(MAX_RETRIES):
                try:
                    response = self.groq_client.chat.completions.create(
                        model       = groq_model,
                        messages    = [
                            {"role": "system", "content": system_prompt},
                            {"role": "user",   "content": prompt},
                        ],
                        temperature = 0.2,
                        max_tokens  = 2048,
                        timeout     = 30,
                    )
                    print(f"  [Groq] ✅ Success (key {self.groq_key_index + 1}/{len(self.groq_keys)})")
                    return response.choices[0].message.content.strip()

                except Exception as e:
                    err = str(e).lower()
                    is_quota = "429" in err or "rate limit" in err or "quota" in err
                    print(f"  [Groq] Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")

                    # Rotate to next Groq key on quota, same as Gemini rotation
                    if is_quota and self.groq_key_index < len(self.groq_keys) - 1:
                        self._rotate_groq_key()
                        continue  # retry immediately with next key

                    # No more Groq keys and still rate limited → skip to OpenRouter
                    if is_quota:
                        print(f"  [Groq] All {len(self.groq_keys)} key(s) exhausted — skipping to OpenRouter")
                        break

                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_DELAYS[attempt])

        # ── 3. OpenRouter ─────────────────────────────────────
        if self.openrouter_client:
            # For large context on OpenRouter, use Llama 4 Scout too
            or_model = "meta-llama/llama-4-scout:free" if large else OPENROUTER_BACKUP
            print(f"  [OpenRouter] Trying {or_model}…")

            for attempt in range(MAX_RETRIES):
                try:
                    response = self.openrouter_client.chat.completions.create(
                        model       = or_model,
                        messages    = [
                            {"role": "system", "content": system_prompt},
                            {"role": "user",   "content": prompt},
                        ],
                        temperature = 0.2,
                        max_tokens  = 2048,
                        timeout     = 45,
                    )
                    print(f"  [OpenRouter] ✅ Success")
                    return response.choices[0].message.content.strip()

                except Exception as e:
                    print(f"  [OpenRouter] Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_DELAYS[attempt])

        raise RuntimeError(
            "All generation backends failed (Gemini overloaded, Groq and OpenRouter unavailable). "
            "Please try again in a moment."
        )

    # ── Google Search grounding (GENERAL + weak retrieval) ────

    def _generate_with_search(self, prompt: str, system_prompt: str, history: list = None) -> str:
        """
        Generate with Gemini's native Google Search grounding.
        Used for GENERAL jurisdiction and weak-retrieval fallback.
        History is already baked into the prompt via build_prompt,
        but we keep the parameter for the Groq/OpenRouter fallback call.
        """
        history = history or []
        google_search_tool = types.Tool(
            google_search=types.GoogleSearch()
        )

        for attempt in range(MAX_RETRIES):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    future = ex.submit(
                        self.client.models.generate_content,
                        model    = GENERATOR_MODEL,
                        contents = prompt,
                        config   = types.GenerateContentConfig(
                            system_instruction = system_prompt,
                            temperature        = 0.1,
                            tools              = [google_search_tool],
                        ),
                    )
                    response = future.result(timeout=25)
                text = response.text.strip()
                print(f"  [GoogleSearch] ✅ Grounded response ({len(text)} chars)")
                return text

            except concurrent.futures.TimeoutError:
                print(f"  [GoogleSearch] ⏱ Timed out (attempt {attempt+1}/{MAX_RETRIES})")

            except Exception as e:
                err = str(e).lower()
                is_quota    = any(x in err for x in ["429", "quota", "rate limit", "resource exhausted"])
                is_overload = any(x in err for x in ["503", "overloaded", "unavailable"])
                print(f"  [GoogleSearch] Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")

                if is_quota and self.current_key_index < len(self.api_keys) - 1:
                    self._rotate_api_key()
                    continue

                if (is_overload or is_quota) and attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAYS[attempt])
                    continue

                if not (is_overload or is_quota):
                    break

        # Search grounding failed — try Gemini without search before going to Groq
        print(f"  [GoogleSearch] All attempts failed — trying Gemini without search grounding")
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(
                    self.client.models.generate_content,
                    model    = GENERATOR_MODEL,
                    contents = prompt,
                    config   = types.GenerateContentConfig(
                        system_instruction = system_prompt,
                        temperature        = 0.2,
                    ),
                )
                response = future.result(timeout=25)
            print(f"  [Gemini] ✅ Success (no search grounding)")
            return response.text.strip()
        except Exception as e:
            print(f"  [Gemini] Also failed: {e} — falling through to Groq/OpenRouter")

        # Last resort — Groq/OpenRouter (no search grounding, but better than nothing)
        print(f"  [GoogleSearch] Falling back to Groq/OpenRouter (no search grounding)")
        return self._generate(prompt, system_prompt, history=history)

    # ── Tone reshape ──────────────────────────────────────────

    def _tone_reshape_prompt(self, original: str, instruction: str) -> str:
        return (
            "You wrote the following legal answer:\n\n"
            f"{original}\n\n"
            "Rewrite it with this tone adjustment. Keep all facts and citations "
            "exactly the same — only change the confidence framing:\n\n"
            f"{instruction}\n\n"
            "Rewritten answer:"
        )

    # ── Sources builder ───────────────────────────────────────

    def _build_sources(
        self,
        chunks        : List[RetrievedChunk],
        verifications : list,
        used_search   : bool = False,
    ) -> List[str]:
        sources = []
        seen    = set()

        # Indian sources — ChromaDB
        for i, chunk in enumerate(chunks, 1):
            label = chunk.citation_label()
            if label in seen:
                continue
            seen.add(label)
            if chunk.source == "Constitution of India":
                snippet = chunk.text[:80].strip().replace("\n", " ")
                sources.append(f"[{i}] {label} — \"{snippet}…\"")
            else:
                sources.append(f"[{i}] {label}")

        # US sources — CourtListener (verified only)
        offset = len(sources) + 1
        for i, v in enumerate(verifications, offset):
            if not v.get("found"):
                continue
            case_name = v.get("case_name") or v.get("citation", "Unknown")
            url       = v.get("url", "")
            label     = f"[{i}] CourtListener — {case_name}"
            if url:
                label += f" ({url})"
            if label not in seen:
                sources.append(label)
                seen.add(label)

        # Google Search grounding note
        if used_search and not sources:
            sources.append("Sources: Google Search grounding (Gemini retrieved live web sources)")
        elif used_search:
            sources.append(f"[{len(sources)+1}] Additional sources: Google Search grounding")

        return sources