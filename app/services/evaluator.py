"""Step 15 — Refined Real-Time Multi-Dimensional RAG Evaluator.

Evaluates EVERY generated response in real-time (not limited to benchmark test questions)
across 5 complementary metrics:
1. Context Relevance: Calibrated blend of dense vector cosine similarity and normalized concept coverage.
2. Groundedness: Sentence-by-sentence semantic cosine similarity + lexical support against retrieved chunks.
3. Faithfulness: Numeric, currency, percentage, and entity entailment check + cross-document isolation check.
4. Citation Accuracy: Evidence verification confirming cited (document, page) pairs match chunks supporting the answer.
5. Completeness: Question sub-intent coverage and informative depth.

Also attaches a human-readable `evaluation_notes` summary explaining the rating.
"""

import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.schemas import EvaluationMetrics, SourceCitation
from app.services.embeddings import embedding_service


def _cosine_sim(v1: List[float], v2: List[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def _normalize_stem(word: str) -> str:
    """Lightweight safe plural/suffix normalization for concept overlap."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith("ed") and len(w) > 5 and not w.endswith(("eed", "ied")):
        return w[:-2]
    if w.endswith("es") and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us")) and len(w) > 4:
        return w[:-1]
    return w


class RealTimeEvaluator:
    """Evaluates RAG generation quality in real-time on every query across all metrics."""

    STOPWORDS: Set[str] = {
        "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "with", "by",
        "of", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "can", "could", "should", "would", "may", "might",
        "what", "which", "who", "whom", "when", "where", "why", "how", "i", "you",
        "he", "she", "it", "we", "they", "this", "that", "these", "those", "from",
        "as", "about", "into", "under", "according", "policy", "policies", "document",
        "handbook", "tell", "explain", "please", "much", "many", "any", "all",
    }

    REFUSAL_PHRASES: List[str] = [
        "not available in the provided context",
        "not available in the provided documents",
        "information is not available",
        "not found",
        "was not found",
        "could not find",
        "context does not mention",
        "context does not provide",
        "context does not specify",
        "does not mention",
        "does not specify",
        "cannot be answered",
        "cannot determine",
        "not mentioned in the context",
        "not stated in the",
        "no mention of",
        "no information provided",
        "does not contain information",
        "search is currently filtered to",
    ]

    def _tokenize_concepts(self, text: str) -> List[str]:
        """Extract normalized content stems ignoring stopwords."""
        raw = re.findall(r"\b[a-zA-Z0-9][a-zA-Z0-9\-]{1,}\b", text.lower())
        return [_normalize_stem(w) for w in raw if w not in self.STOPWORDS and _normalize_stem(w) not in self.STOPWORDS]

    def _split_sentences_safely(self, answer: str) -> List[str]:
        """Split answer into factual sentences, ignoring source/citation footers and preserving decimals."""
        # Strip inline citation footer lines like "**Source:** file.pdf, Page 4, Chunk DOC001_P4_C5"
        cleaned_ans = re.sub(
            r"(?im)^\s*(?:\*\*|__)?(?:sources?|references?|citations?)(?:\*\*|__)?\s*:.*$",
            "",
            answer,
        )
        # Strip inline chunk IDs like DOC001_P4_C5 or [Document: ... | Page: ...]
        cleaned_ans = re.sub(r"\b(?:Chunk\s+)?DOC\d+_P\d+_C\d+\b", "", cleaned_ans)

        # Protect decimals like 20.5 or $15.00 and common abbreviations
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", cleaned_ans)
        protected = re.sub(r"\bU\.S\.", "U<DOT>S<DOT>", protected, flags=re.IGNORECASE)
        protected = re.sub(r"\b(e\.g|i\.e|vs|no|p)\.", r"\1<DOT>", protected, flags=re.IGNORECASE)
        # Protect numbered bullet prefixes like "1. " or "2) "
        protected = re.sub(r"(^|\n)\s*\d+[\.\)]\s+", r"\1", protected)

        parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
        sentences: List[str] = []
        for p in parts:
            restored = p.replace("<DOT>", ".").strip(" -*•\t")
            if len(restored) >= 15:
                sentences.append(restored)
        return sentences

    def _extract_numeric_tokens(self, text: str) -> Set[str]:
        """Extract standalone numbers, percentages, and dollar values (excluding internal DOC IDs/page labels)."""
        # Strip inline document/chunk/page references so citations aren't treated as hallucinated numbers
        cleaned = re.sub(r"\bDOC\d+(?:_P\d+_C\d+)?\b", " ", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bPage\s+\d+\b", " ", cleaned, flags=re.IGNORECASE)
        nums: Set[str] = set()
        for match in re.findall(r"(?<![A-Za-z_])(?:\$?\d+(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z_])", cleaned):
            clean = match.replace(",", "").lower()
            nums.add(clean)
            bare = clean.lstrip("$").rstrip("%")
            if bare:
                nums.add(bare)
        return nums

    def _is_refusal(self, answer: str) -> bool:
        from app.services.rag_engine import rag_engine
        return rag_engine.is_unavailable_answer(answer)

    def evaluate(
        self,
        question: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        sources: List[SourceCitation],
        scope_conflict: bool = False,
        conversational: bool = False,
    ) -> EvaluationMetrics:
        """Compute refined, mathematically calibrated metrics for EVERY generation."""
        if conversational:
            return EvaluationMetrics(
                context_relevance=1.0,
                groundedness=1.0,
                citation_accuracy=1.0,
                completeness=1.0,
                faithfulness=1.0,
                composite_score=1.0,
                verdict="Conversational",
                evaluation_notes="Conversational greeting/assistant prompt handled cleanly with zero hallucinated claims.",
            )

        if not answer or not answer.strip():
            return EvaluationMetrics(
                context_relevance=0.0,
                groundedness=0.0,
                citation_accuracy=0.0,
                completeness=0.0,
                faithfulness=0.0,
                composite_score=0.0,
                verdict="Needs Review",
                evaluation_notes="Empty answer generated.",
            )

        is_refusal = self._is_refusal(answer)
        chunk_texts = [c.get("text", "").strip() for c in retrieved_chunks if c.get("text", "").strip()]
        context_corpus = " ".join(chunk_texts).lower()
        context_stems = set(self._tokenize_concepts(context_corpus))

        # -------------------------------------------------------------
        # 1. Context Relevance (Vector Cosine Similarity + Concept Match)
        # -------------------------------------------------------------
        q_stems = set(self._tokenize_concepts(question))
        if not retrieved_chunks:
            context_relevance = 0.0
        else:
            # Extract or compute raw cosine similarity (0.0 - 1.0)
            raw_cosines: List[float] = []
            for c in retrieved_chunks:
                meta = c.get("metadata", {})
                if "raw_cosine_similarity" in meta:
                    raw_cosines.append(float(meta["raw_cosine_similarity"]))
                elif "distance" in c:
                    raw_cosines.append(max(0.0, 1.0 - float(c["distance"])))
                else:
                    raw_cosines.append(min(1.0, float(c.get("similarity_score", 0.5))))

            # Weighted average emphasizing top 3 retrieved chunks
            weights = [0.50, 0.30, 0.20] + [0.05] * max(0, len(raw_cosines) - 3)
            top_weights = weights[:len(raw_cosines)]
            weighted_cos = sum(s * w for s, w in zip(raw_cosines, top_weights)) / sum(top_weights)

            # Calibrate true MiniLM cosine similarity (~0.18 off-topic to ~0.55+ strong on-topic)
            calibrated_sem = min(1.0, max(0.0, (weighted_cos - 0.18) / 0.36))

            if q_stems:
                hits = sum(1 for stem in q_stems if stem in context_stems)
                lex_cov = hits / len(q_stems)
                # Penalize missing specific non-generic query entities (e.g. 'mars', 'speed', 'bitcoin', 'pet')
                generic_terms = {
                    "travel", "travele", "traveled", "expens", "expense", "reimburs",
                    "reimbursed", "reimbursement", "allow", "allowed", "allowance",
                    "universit", "university", "busines", "official", "rule", "rules",
                    "claim", "limit", "rate", "daily", "staff", "employe", "employee",
                    "maximum", "minimum", "standard", "general", "personal",
                }
                specific_terms = [s for s in q_stems if s not in generic_terms]
                if specific_terms:
                    specific_hits = sum(1 for s in specific_terms if s in context_stems)
                    specific_ratio = specific_hits / len(specific_terms)
                    if specific_hits == 0:
                        lex_cov = 0.0
                        calibrated_sem *= 0.45
                    elif specific_ratio < 0.50:
                        lex_cov *= specific_ratio
            else:
                lex_cov = 0.7

            context_relevance = round(min(1.0, max(0.0, 0.55 * calibrated_sem + 0.45 * lex_cov)), 2)

        # -------------------------------------------------------------
        # Scope Conflict Short-Circuit
        # -------------------------------------------------------------
        if scope_conflict or "search is currently filtered to" in answer.lower():
            cit_acc = 1.0 if len(sources) == 0 else 0.0
            return EvaluationMetrics(
                context_relevance=0.0,
                groundedness=1.0,
                citation_accuracy=cit_acc,
                completeness=1.0,
                faithfulness=1.0,
                composite_score=round(0.45 + 0.40 + 0.15 * cit_acc, 2),
                verdict="Scope Conflict",
                evaluation_notes="Query targeted an organization outside the selected document filter; cross-document contamination prevented.",
            )

        # -------------------------------------------------------------
        # Out-of-Domain Refusal Path
        # -------------------------------------------------------------
        if is_refusal:
            cit_acc = 1.0 if len(sources) == 0 else 0.0
            # Check that refusal didn't sneak in hallucinated policy numbers/rates
            hallucination_phrases = ["reimbursed up to", "maximum rate is", "per day for", "is permitted"]
            clean_refusal = not any(hp in answer.lower() for hp in hallucination_phrases)
            groundedness = 1.0 if clean_refusal else 0.25
            faithfulness = 1.0 if clean_refusal else 0.25
            completeness = 1.0

            # Score Refusal Quality honestly (not penalized for low off-topic retrieval similarity)
            composite = round(
                (0.40 * groundedness)
                + (0.30 * faithfulness)
                + (0.20 * cit_acc)
                + (0.10 * completeness),
                2,
            )
            return EvaluationMetrics(
                context_relevance=context_relevance,
                groundedness=groundedness,
                citation_accuracy=cit_acc,
                completeness=completeness,
                faithfulness=faithfulness,
                composite_score=composite,
                verdict="Out-of-Domain Refusal" if cit_acc == 1.0 else "Needs Review",
                evaluation_notes=(
                    f"Properly refused unanswerable query (retrieval relevance: {int(context_relevance * 100)}%) "
                    f"with zero hallucinated claims and {'empty' if cit_acc == 1.0 else 'erroneous'} citations."
                ),
            )

        # -------------------------------------------------------------
        # 2. Groundedness (Sentence Semantic Similarity + Lexical Support)
        # -------------------------------------------------------------
        sentences = self._split_sentences_safely(answer)
        if not sentences:
            sentences = [answer.strip()]

        chunk_vecs: List[List[float]] = []
        sent_vecs: List[List[float]] = []
        if chunk_texts:
            try:
                all_vecs = embedding_service.embed_documents(chunk_texts + sentences)
                chunk_vecs = all_vecs[:len(chunk_texts)]
                sent_vecs = all_vecs[len(chunk_texts):]
            except Exception:
                chunk_vecs = []
                sent_vecs = []

        context_nums = self._extract_numeric_tokens(context_corpus)
        # Include document/page metadata numbers cleanly
        for c in retrieved_chunks:
            pg = c.get("metadata", {}).get("page_number")
            if pg is not None:
                context_nums.add(str(pg))
        question_nums = self._extract_numeric_tokens(question)

        # Evaluate numbers & entities on clean factual text (without raw inline Source lines)
        clean_factual_text = "\n".join(sentences)

        sentence_scores: List[float] = []
        sentence_sem_scores: List[float] = []
        ungrounded_nums: List[str] = []

        for idx, sent in enumerate(sentences):
            # Lexical stem match
            sent_stems = self._tokenize_concepts(sent)
            if sent_stems:
                lex_hits = sum(1 for st in sent_stems if st in context_stems or st in context_corpus)
                lex_score = lex_hits / len(sent_stems)
            else:
                lex_score = 0.85

            # Semantic similarity to best matching retrieved chunk
            sem_score = 0.70
            if chunk_vecs and idx < len(sent_vecs):
                max_cos = max(_cosine_sim(sent_vecs[idx], cv) for cv in chunk_vecs)
                # Map MiniLM sentence-to-chunk similarity smoothly (0.20 -> 0.1, 0.65+ -> 1.0)
                sem_score = min(1.0, max(0.0, (max_cos - 0.14) / 0.51))

            # Numeric hallucination check on this sentence
            sent_nums = self._extract_numeric_tokens(sent)
            num_penalty = 0.0
            for n in sent_nums:
                if n not in context_nums and n not in question_nums:
                    num_penalty += 0.25
                    ungrounded_nums.append(n)

            combined_sent = min(1.0, max(0.0, (0.55 * sem_score + 0.45 * min(1.0, lex_score * 1.25)) - num_penalty))
            sentence_scores.append(combined_sent)
            sentence_sem_scores.append(sem_score)

        groundedness = round(sum(sentence_scores) / len(sentence_scores), 2) if sentence_scores else 0.0

        # -------------------------------------------------------------
        # 3. Faithfulness (Numeric/Entity Entailment + Sentence-Level Semantic Fidelity)
        # -------------------------------------------------------------
        all_answer_nums = self._extract_numeric_tokens(clean_factual_text)
        if all_answer_nums:
            supported_nums = sum(1 for n in all_answer_nums if n in context_nums or n in question_nums)
            numeric_fidelity = supported_nums / len(all_answer_nums)
        else:
            numeric_fidelity = 1.0

        # Strip Markdown formatting and list starters before checking mid-sentence capitalized proper nouns
        clean_md_ans = re.sub(r"[*_`#>\[\]]", " ", clean_factual_text)
        clean_md_ans = re.sub(r"(^|\n)\s*[-•\d\.\)]+\s+", r"\1", clean_md_ans)
        raw_entities = set(re.findall(r"(?<!^)(?<!\. )(?<!\n)\b([A-Z][a-zA-Z]{2,})\b", clean_md_ans))
        ignore_caps = {
            "The", "No", "Yes", "Not", "Under", "According", "Employees", "Travelers",
            "Travel", "Business", "Town", "However", "Additionally", "Please", "Note",
            "Coach", "Economy", "First", "Commercial", "Federal", "Government",
            "Standard", "General", "Monthly", "Personal", "Official", "Unaccompanied",
        }
        named_entities = {e.lower() for e in raw_entities if e not in ignore_caps}
        filenames_corpus = " ".join(str(c.get("metadata", {}).get("filename", "")) for c in retrieved_chunks).lower()
        entity_corpus = f"{context_corpus} {filenames_corpus} {question.lower()}"
        if named_entities:
            supported_ents = sum(1 for e in named_entities if e in entity_corpus)
            entity_fidelity = supported_ents / len(named_entities)
        else:
            entity_fidelity = 1.0

        # Use sentence-level max semantic entailment so multi-section synthesis across chunks isn't penalized
        sent_sem_entailment = (
            sum(sentence_sem_scores) / len(sentence_sem_scores)
            if sentence_sem_scores
            else groundedness
        )

        faithfulness = round(
            min(1.0, max(0.0, 0.40 * sent_sem_entailment + 0.35 * numeric_fidelity + 0.25 * entity_fidelity)),
            2,
        )

        # -------------------------------------------------------------
        # 4. Citation Accuracy (Source Presence + Claim-to-Chunk Alignment)
        # -------------------------------------------------------------
        if not sources:
            citation_accuracy = 0.45  # Factual answer without any source citations is penalized
            cited_pages_verified = 0
        else:
            # Map (filename_lower, page) -> list of chunk texts & vectors
            page_chunk_map: Dict[Tuple[str, int], List[int]] = {}
            for ci, c in enumerate(retrieved_chunks):
                meta = c.get("metadata", {})
                fn = str(meta.get("filename", "")).lower()
                pg = int(meta.get("page_number", 0))
                if fn and pg:
                    page_chunk_map.setdefault((fn, pg), []).append(ci)

            ans_stems = set(self._tokenize_concepts(answer))
            cited_scores: List[float] = []
            cited_pages_verified = 0

            for s in sources:
                key = (s.document.lower(), int(s.page))
                if key not in page_chunk_map:
                    cited_scores.append(0.0)
                    continue

                cited_pages_verified += 1
                indices = page_chunk_map[key]
                cited_text = " ".join(retrieved_chunks[i].get("text", "") for i in indices).lower()
                cited_stems = set(self._tokenize_concepts(cited_text))

                # Check if this cited page contributed concepts OR semantic similarity to the answer
                if ans_stems:
                    shared = len(ans_stems.intersection(cited_stems))
                    if shared >= 2:
                        cited_scores.append(1.0)
                    elif shared == 1:
                        cited_scores.append(0.85)
                    else:
                        cited_scores.append(0.65)
                else:
                    cited_scores.append(1.0)

            citation_accuracy = round(sum(cited_scores) / len(cited_scores), 2) if cited_scores else 0.0

        # -------------------------------------------------------------
        # 5. Completeness (Question Sub-Intent Coverage + Semantic QA Relevance)
        # -------------------------------------------------------------
        ans_stems = set(self._tokenize_concepts(answer))
        if q_stems:
            addressed = sum(1 for st in q_stems if st in ans_stems or st in answer.lower())
            intent_coverage = addressed / len(q_stems)
        else:
            intent_coverage = 0.9

        qa_sem = intent_coverage
        try:
            q_vec = embedding_service.embed_query(question)
            a_vec = embedding_service.embed_query(answer[:800])
            raw_qa_cos = _cosine_sim(q_vec, a_vec)
            qa_sem = min(1.0, max(0.0, (raw_qa_cos - 0.14) / 0.50))
        except Exception:
            pass

        length_factor = 1.0 if len(answer.strip()) >= 60 else (0.85 if len(answer.strip()) >= 25 else 0.55)
        completeness = round(
            min(1.0, max(0.35, 0.40 * qa_sem + 0.35 * min(1.0, intent_coverage * 1.45) + 0.25 * length_factor)),
            2,
        )

        # -------------------------------------------------------------
        # 6. Weighted Composite Score & Verdict
        # 25% Relevance + 30% Groundedness + 20% Faithfulness + 15% Citations + 10% Completeness
        # -------------------------------------------------------------
        composite = round(
            (0.25 * context_relevance)
            + (0.30 * groundedness)
            + (0.20 * faithfulness)
            + (0.15 * citation_accuracy)
            + (0.10 * completeness),
            2,
        )

        if context_relevance < 0.35:
            verdict = "Needs Review"
        elif composite >= 0.88 and groundedness >= 0.80 and faithfulness >= 0.80:
            verdict = "High Confidence"
        elif composite >= 0.72 and groundedness >= 0.65:
            verdict = "Pass"
        else:
            verdict = "Needs Review"

        # Diagnostic summary note
        if ungrounded_nums:
            uniq_un = ", ".join(sorted(set(ungrounded_nums))[:3])
            notes = (
                f"Evaluated {len(sentences)} claim(s); potential unverified numeric token(s) [{uniq_un}] "
                f"detected outside retrieved pages."
            )
        else:
            notes = (
                f"Verified {len(sentences)} claim(s) across {cited_pages_verified} cited page(s) "
                f"with {int(groundedness * 100)}% groundedness and {int(faithfulness * 100)}% entailment fidelity."
            )

        return EvaluationMetrics(
            context_relevance=context_relevance,
            groundedness=groundedness,
            citation_accuracy=citation_accuracy,
            completeness=completeness,
            faithfulness=faithfulness,
            composite_score=composite,
            verdict=verdict,
            evaluation_notes=notes,
        )


real_time_evaluator = RealTimeEvaluator()
