"""
ats_analyzer.py
Rule-based + ML-assisted resume scoring engine.

Produces:
 - an overall ATS-friendliness score (0-100)
 - sub-scores for structure, keywords, achievements, formatting
 - a list of concrete, actionable suggestions
 - (optional) keyword match % against a pasted job description, using
   TF-IDF + cosine similarity (this is the "ML" matching piece)
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.skills_data import ALL_SKILLS, STRONG_ACTION_VERBS, WEAK_PHRASES, SECTION_KEYWORDS
from src.resume_parser import split_into_bullets, get_word_count


def check_sections(raw_text_lower: str):
    found = {}
    for section, keywords in SECTION_KEYWORDS.items():
        found[section] = any(k in raw_text_lower for k in keywords)
    return found


def find_matched_skills(raw_text_lower: str):
    """Word-boundary matching so short skill names (e.g. 'c', 'r') don't
    false-positive match inside unrelated words like 'classification'."""
    matched = set()
    for skill in ALL_SKILLS:
        pattern = r"(?<![a-zA-Z0-9])" + re.escape(skill) + r"(?![a-zA-Z0-9])"
        if re.search(pattern, raw_text_lower):
            matched.add(skill)
    return sorted(matched)


def count_quantified_bullets(bullets):
    """Bullets containing a number, %, or metric read as 'quantified achievements'."""
    pattern = re.compile(r"(\d+(\.\d+)?\s?(%|x|percent)?)")
    count = 0
    for b in bullets:
        if pattern.search(b):
            count += 1
    return count


def count_action_verb_bullets(bullets):
    count = 0
    for b in bullets:
        first_word = re.sub(r"[^a-zA-Z]", "", b.strip().split(" ")[0]).lower()
        if first_word in STRONG_ACTION_VERBS:
            count += 1
    return count


def count_weak_phrases(raw_text_lower: str):
    return sum(raw_text_lower.count(p) for p in WEAK_PHRASES)


def keyword_match_score(resume_text: str, job_description: str):
    """
    Uses TF-IDF vectorization + cosine similarity between the resume and a
    pasted job description to estimate keyword/content alignment.
    Returns a 0-100 score and the top missing JD keywords.
    """
    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_description])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    score = round(similarity * 100, 1)

    # Find important JD terms missing from the resume
    feature_names = vectorizer.get_feature_names_out()
    jd_vector = tfidf_matrix[1].toarray()[0]
    resume_vector = tfidf_matrix[0].toarray()[0]

    missing = []
    for idx in jd_vector.argsort()[::-1]:
        if jd_vector[idx] > 0 and resume_vector[idx] == 0:
            missing.append(feature_names[idx])
        if len(missing) >= 12:
            break

    return score, missing


def analyze_resume(raw_text: str, job_description: str = None):
    raw_text_lower = raw_text.lower()
    bullets = split_into_bullets(raw_text)
    word_count = get_word_count(raw_text)

    sections = check_sections(raw_text_lower)
    matched_skills = find_matched_skills(raw_text_lower)
    quantified = count_quantified_bullets(bullets)
    action_verb_bullets = count_action_verb_bullets(bullets)
    weak_phrase_hits = count_weak_phrases(raw_text_lower)

    suggestions = []
    scores = {}

    # --- Structure score (sections present) ---
    missing_sections = [s for s, present in sections.items() if not present]
    structure_score = round(100 * (len(sections) - len(missing_sections)) / len(sections))
    scores["Structure"] = structure_score
    if missing_sections:
        suggestions.append(
            f"Add or clarify these missing sections: {', '.join(missing_sections)}."
        )

    # --- Length score ---
    if word_count < 250:
        scores["Length"] = 50
        suggestions.append("Your resume looks thin (under 250 words). Add more detail to projects/experience.")
    elif word_count > 900:
        scores["Length"] = 60
        suggestions.append("Your resume is quite long. For freshers, aim for a focused single page (~450-650 words).")
    else:
        scores["Length"] = 100

    # --- Achievements / quantification score ---
    if bullets:
        quant_ratio = quantified / len(bullets)
    else:
        quant_ratio = 0
    scores["Quantified Impact"] = round(quant_ratio * 100)
    if quant_ratio < 0.4:
        suggestions.append(
            "Add more numbers to your bullet points (%, counts, time saved, accuracy, dataset size) "
            "-- quantified impact is one of the strongest ATS and recruiter signals."
        )

    # --- Action verb score ---
    if bullets:
        verb_ratio = action_verb_bullets / len(bullets)
    else:
        verb_ratio = 0
    scores["Strong Action Verbs"] = round(verb_ratio * 100)
    if verb_ratio < 0.5:
        suggestions.append(
            "Start more bullet points with strong action verbs (e.g. 'Built', 'Optimized', 'Deployed') "
            "instead of passive phrasing."
        )

    # --- Weak phrase penalty ---
    if weak_phrase_hits > 0:
        suggestions.append(
            f"Found {weak_phrase_hits} weak/passive phrase(s) like 'responsible for' or 'worked on' -- "
            "replace with a specific action verb and outcome."
        )
    scores["Avoids Weak Phrasing"] = max(0, 100 - weak_phrase_hits * 20)

    # --- Skill keyword coverage ---
    scores["Skill Keywords Found"] = min(100, len(matched_skills) * 5)
    if len(matched_skills) < 8:
        suggestions.append(
            "Your resume mentions relatively few recognizable technical skills. "
            "List specific tools/libraries (e.g. scikit-learn, TensorFlow, Docker) rather than generic terms."
        )

    # --- Contact info check ---
    if not sections.get("contact"):
        suggestions.append("Make sure email, phone, and LinkedIn/GitHub links are clearly visible near the top.")

    overall_score = round(sum(scores.values()) / len(scores))

    result = {
        "overall_score": overall_score,
        "sub_scores": scores,
        "matched_skills": matched_skills,
        "missing_sections": missing_sections,
        "suggestions": suggestions,
        "word_count": word_count,
        "bullet_count": len(bullets),
        "quantified_bullets": quantified,
    }

    if job_description:
        jd_score, missing_keywords = keyword_match_score(raw_text_lower, job_description.lower())
        result["jd_match_score"] = jd_score
        result["missing_jd_keywords"] = missing_keywords
        if jd_score < 50:
            suggestions.append(
                f"Your resume matches only {jd_score}% of this job description's content. "
                "Mirror more of its key terms naturally in your skills/projects sections."
            )

    return result
