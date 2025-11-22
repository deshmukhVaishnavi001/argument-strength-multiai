# app.py
"""
Argument Strength Analyzer - Streamlit single-file app
Run: pip install streamlit
Optional (better AI): pip install sentence-transformers
Start: streamlit run app.py
"""

import streamlit as st
import math
import re

st.set_page_config(page_title="Argument Strength Analyzer", layout="centered")

# ---------------------------
# Helper - text preprocessing
# ---------------------------
def clean_text(s: str) -> str:
    return " ".join(s.strip().split())

# ---------------------------
# Rule-based scoring logic
# ---------------------------
CAUSAL_WORDS = {"because", "therefore", "thus", "hence", "so", "consequently", "as a result", "leads to", "due to"}
EVIDENCE_WORDS = {"study", "research", "data", "survey", "statistics", "report", "percent", "%", "according to", "found"}
HEDGING_WORDS = {"maybe", "might", "could", "possibly", "perhaps", "seems", "appears", "likely", "unlikely"}
NUMERAL_PATTERN = re.compile(r"\d+(\.\d+)?")

def rule_based_score(claim: str, reasons: list[str]) -> dict:
    """
    Returns a detailed analysis dict:
    - score: 0-100
    - components: breakdown used to compute score
    - explanation: list of human-readable points
    """
    claim = clean_text(claim)
    reasons = [clean_text(r) for r in reasons if r.strip()]
    # base score from presence and length of claim
    score = 0
    components = {}
    explanation = []

    # 1) Claim clarity (length & punctuation)
    cl_len = len(claim.split())
    if cl_len == 0:
        components['claim_clarity'] = 0
        explanation.append("Claim is empty — no score for clarity.")
    else:
        clarity = min(20, cl_len * 2)  # up to 20 points for reasonable length
        components['claim_clarity'] = clarity
        explanation.append(f"Claim clarity: {cl_len} words → +{clarity:.0f} pts")

    # 2) Supporting reasons count
    n_reasons = len(reasons)
    reasons_pts = min(30, n_reasons * 8)  # up to 30 points
    components['reasons_count'] = reasons_pts
    explanation.append(f"Supporting reasons: {n_reasons} → +{reasons_pts:.0f} pts")

    # 3) Evidence signals (numbers, study words)
    evidence_count = 0
    numerals_total = 0
    evidence_hits = 0
    for r in reasons:
        if NUMERAL_PATTERN.search(r):
            numerals_total += 1
        # any evidence words
        for w in EVIDENCE_WORDS:
            if w in r.lower():
                evidence_hits += 1
    evidence_pts = min(25, (numerals_total * 6) + (evidence_hits * 4))
    components['evidence'] = evidence_pts
    explanation.append(f"Evidence signals: numbers={numerals_total}, keywords={evidence_hits} → +{evidence_pts:.0f} pts")

    # 4) Causality / logical connectors
    causal_hits = 0
    for text in [claim] + reasons:
        low = text.lower()
        for cw in CAUSAL_WORDS:
            if cw in low:
                causal_hits += 1
    causal_pts = min(15, causal_hits * 3)  # up to 15
    components['causality'] = causal_pts
    explanation.append(f"Causality connectors found: {causal_hits} → +{causal_pts:.0f} pts")

    # 5) Hedging penalties
    hedges = 0
    for text in [claim] + reasons:
        lw = text.lower()
        for hw in HEDGING_WORDS:
            if hw in lw:
                hedges += 1
    hedge_penalty = min(20, hedges * 4)  # subtract up to 20
    components['hedging_penalty'] = -hedge_penalty
    if hedges:
        explanation.append(f"Hedging/uncertain words: {hedges} → -{hedge_penalty:.0f} pts")

    # Combine
    raw = components.get('claim_clarity',0) + components.get('reasons_count',0) + components.get('evidence',0) + components.get('causality',0) + components.get('hedging_penalty',0)
    # Normalize to 0-100 (raw max possible approx 90); scale safely
    score = max(0, min(100, int(round((raw / 90.0) * 100))))
    # Final label
    if score >= 75:
        label = "Strong"
    elif score >= 45:
        label = "Moderate"
    else:
        label = "Weak"

    # Suggestions to improve
    suggestions = []
    if cl_len < 6:
        suggestions.append("Claim is short — make it more specific and focused.")
    if n_reasons == 0:
        suggestions.append("Add at least 1–2 supporting reasons or evidence.")
    if numerals_total == 0 and evidence_hits == 0:
        suggestions.append("Support with concrete numbers, studies, or sources (e.g., 'According to X study...').")
    if hedges > 0:
        suggestions.append("Avoid hedging words ('maybe', 'might') if you want to present a stronger claim.")
    if causal_hits == 0:
        suggestions.append("Show causal links (why the reasons lead to the claim) using words like 'because', 'therefore'.")

    return {
        "score": score,
        "label": label,
        "components": components,
        "explanation": explanation,
        "suggestions": suggestions
    }

# ---------------------------
# Optional transformer-based semantic similarity
# ---------------------------
def transformer_similarity_score(claim: str, reasons: list[str]):
    """
    If sentence-transformers is installed and a model is available,
    compute average cosine similarity between claim and each reason
    and map to 0-100 score.
    This function tries to import models and gives an informative error if not present.
    """
    try:
        from sentence_transformers import SentenceTransformer, util
    except Exception as e:
        raise RuntimeError("sentence-transformers not installed. Install via: pip install sentence-transformers") from e

    model = SentenceTransformer('all-MiniLM-L6-v2')  # small, fast local model
    texts = [claim] + reasons
    embeddings = model.encode(texts, convert_to_tensor=True)
    claim_emb = embeddings[0]
    reason_embs = embeddings[1:]
    if len(reason_embs) == 0:
        avg_sim = 0.0
    else:
        sims = util.cos_sim(claim_emb, reason_embs)[0].cpu().tolist()
        # average similarity
        avg_sim = float(sum(sims) / len(sims))
    # map cosine ([-1,1]) to 0-100 realistically similarities will be in [0,1]
    mapped = int(max(0, min(100, round((avg_sim) * 100))))
    return {"avg_similarity": avg_sim, "score": mapped}

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("Argument Strength Analyzer")
st.write("Simple tool to evaluate how strong an argument (claim + reasons) is. Runs locally — no server required.")

mode = st.selectbox("Choose method:", ["Rule-based (fast, no extra install)", "Transformer (better semantic match — optional)"])

st.subheader("Enter claim")
claim_input = st.text_area("Claim (one sentence or short paragraph)", height=80, value="")

st.subheader("Enter supporting reasons (one per line)")
reasons_raw = st.text_area("Each reason on a new line", height=160, value="")

if st.button("Analyze"):
    claim = clean_text(claim_input)
    reasons = [r.strip() for r in reasons_raw.splitlines() if r.strip()]
    if not claim:
        st.error("Please enter a claim.")
    else:
        if mode.startswith("Rule"):
            result = rule_based_score(claim, reasons)
            st.metric("Strength score", f"{result['score']}/100", delta=None)
            st.info(f"Label: {result['label']}")
            st.markdown("**Breakdown & explanation:**")
            for e in result['explanation']:
                st.write("- " + e)
            st.markdown("**Suggestions to improve:**")
            if result['suggestions']:
                for s in result['suggestions']:
                    st.write("• " + s)
            else:
                st.write("• Looks good — provide more high-quality evidence if possible.")
            # show component numbers (for debugging/learning)
            st.write("---")
            st.write("Internal components (debug):", result['components'])
        else:
            # Transformer mode
            try:
                with st.spinner("Computing semantic similarity (local model)..."):
                    tresult = transformer_similarity_score(claim, reasons)
                # combine transformer score with a lighter rule-based check for hedging and evidence
                rb = rule_based_score(claim, reasons)
                # weighted average: transformer 70%, rule-based 30%
                combined_score = int(round(0.7 * tresult['score'] + 0.3 * rb['score']))
                if combined_score >= 75:
                    label = "Strong"
                elif combined_score >= 45:
                    label = "Moderate"
                else:
                    label = "Weak"
                st.metric("Semantic avg similarity (0-1)", f"{tresult['avg_similarity']:.3f}")
                st.metric("Transformer-only score", f"{tresult['score']}/100")
                st.metric("Combined strength score", f"{combined_score}/100")
                st.info(f"Label: {label}")
                st.markdown("**Rule-based suggestions:**")
                for s in rb['suggestions'] or ["No immediate suggestions"]:
                    st.write("• " + s)
            except Exception as e:
                st.error(str(e))
                st.info("Transformer mode requires: pip install sentence-transformers (and model will be downloaded locally).")

st.write("---")
st.markdown("**Notes:**\n- This tool is an assistant: it gives approximations and suggestions. Use external sources for final judgments.\n- Transformer option downloads a local model (~10–100 MB depending on model) the first time.")
