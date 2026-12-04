from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.snowball import SnowballStemmer

WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
PDF_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Þ0-9“\"(])")
PDF_ABBREVIATION_RE = re.compile(r"\b(?:et\s+al|e\.g|i\.e|etc|Dr|Prof|Sr|Sra|p|pp|n|v|ed|no|art|ibid)\.", re.I)
REF_HEADING_RE = re.compile(r"^\s*(refer[eê]ncias|bibliografia|references|works cited)\b.*$", re.I)
QUOTE_RE = re.compile(r"[“\"]([^“”\"]{35,})[”\"]|‘([^‘’]{35,})’")

FUNCTION_WORDS = set("a ao aos as à às o os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre entre e ou mas se que como quando porque embora também já ainda não sim ser estar ter haver fazer seu sua seus suas este esta isso esse essa aquele aquela quem qual onde cujo lhe lhes me te nos vos eu tu ele ela nós vocês eles elas".split())
PT_STEMMER = SnowballStemmer("portuguese")


@dataclass
class Segment:
    text: str
    paragraph_index: int
    start_char: int
    end_char: int
    quoted: bool = False
    indented: bool = False


def split_pdf_sentences(text: str) -> list[str]:
    """Split extracted PDF text without treating common academic abbreviations as sentence ends."""
    protected = PDF_ABBREVIATION_RE.sub(lambda m: m.group(0).replace(".", "\uE000"), text)
    parts = [p.replace("\uE000", ".").strip() for p in PDF_SENTENCE_BOUNDARY_RE.split(protected)]
    return [p for p in parts if p]


def extract_document(path: str | Path) -> list[tuple[str, bool]]:
    """Return paragraphs and whether a DOCX paragraph is visibly indented."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [(p, False) for p in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    if suffix == ".docx":
        from docx import Document

        doc = Document(path)
        result = []
        for p in doc.paragraphs:
            ind = p.paragraph_format.left_indent
            first = p.paragraph_format.first_line_indent
            is_indented = bool((ind and ind.pt and ind.pt >= 18) or (first and first.pt and first.pt >= 18))
            result.append((p.text, is_indented))
        return result
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        # Layout mode preserves paragraph gaps/indentation that default extraction
        # often discards, which is essential for segment-level comparisons.
        text = "\n".join(page.extract_text(extraction_mode="layout") or "" for page in reader.pages)
        text = re.sub(r"(?m)^\s*\d+\s*$", "", text)  # remove standalone page numbers
        result = []
        for block in re.split(r"\n[ \t]*\n+", text):
            first_line = block.splitlines()[0] if block.splitlines() else ""
            indented = len(first_line) - len(first_line.lstrip()) >= 6
            paragraph = re.sub(r"\s+", " ", block).strip()
            if paragraph:
                # Many journal PDFs provide line breaks but no blank paragraph gap.
                # Sentence segmentation keeps comparisons and highlighted matches local.
                sentences = split_pdf_sentences(paragraph)
                result.extend((sentence, indented) for sentence in sentences)
        return result
    raise ValueError(f"Formato não suportado: {suffix}. Use PDF, DOCX ou TXT.")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def words(text: str, *, remove_stopwords: bool = False) -> list[str]:
    toks = [normalize(t) for t in WORD_RE.findall(text)]
    if remove_stopwords:
        return [t for t in toks if t not in FUNCTION_WORDS]
    return toks


def char_ngrams(text: str, n: int = 5) -> set[str]:
    compact = re.sub(r"\s+", " ", normalize(text))
    return {compact[i:i+n] for i in range(max(0, len(compact)-n+1))}


def word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = words(text)
    return {tuple(toks[i:i+n]) for i in range(max(0, len(toks)-n+1))}


def winnowed_fingerprints(text: str, n: int = 5, window: int = 4) -> set[int]:
    """Deterministic winnowing over token n-grams for compact overlap detection."""
    toks = words(text)
    grams = [" ".join(toks[i:i+n]) for i in range(max(0, len(toks)-n+1))]
    if not grams:
        return set()
    hashes = [int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "big") for g in grams]
    if len(hashes) <= window:
        return {min(hashes)}
    chosen = set()
    for start in range(len(hashes) - window + 1):
        # Rightmost minimum makes ties deterministic and follows standard winnowing practice.
        frame = hashes[start:start+window]
        min_value = min(frame)
        min_index = len(frame) - 1 - frame[::-1].index(min_value)
        chosen.add(frame[min_index])
    return chosen


def stemmed_word_jaccard(a: str, b: str) -> float:
    stems_a = {PT_STEMMER.stem(t) for t in words(a, remove_stopwords=True)}
    stems_b = {PT_STEMMER.stem(t) for t in words(b, remove_stopwords=True)}
    return jaccard(stems_a, stems_b)


def jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def levenshtein_similarity(a: str, b: str) -> float:
    """Normalized edit similarity using a memory-efficient dynamic program."""
    a, b = normalize(a), normalize(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    # Bound work for unusually long paragraphs; compare normalized token text.
    if len(a) > 3000:
        a = a[:3000]
    if len(b) > 3000:
        b = b[:3000]
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return max(0.0, 1.0 - prev[-1] / max(len(a), len(b)))


def distribution(text: str) -> Counter[str]:
    return Counter(words(text))


def js_similarity(a: str, b: str) -> float:
    ca, cb = distribution(a), distribution(b)
    vocab = sorted(ca.keys() | cb.keys())
    if not vocab:
        return 0.0
    pa = np.array([ca[t] for t in vocab], dtype=float) + 1e-9
    pb = np.array([cb[t] for t in vocab], dtype=float) + 1e-9
    pa /= pa.sum()
    pb /= pb.sum()
    # scipy returns the square root of Jensen-Shannon divergence.
    distance = float(jensenshannon(pa, pb, base=2))
    return max(0.0, 1.0 - distance)


def entropy_bits(text: str) -> float:
    counts = distribution(text)
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum((n/total) * math.log2(n/total) for n in counts.values())


def style_features(text: str) -> dict[str, float]:
    toks = words(text)
    sentences = [words(s) for s in SENTENCE_RE.split(text) if words(s)]
    lengths = [len(s) for s in sentences]
    total = max(1, len(toks))
    counts = Counter(toks)
    return {
        "type_token_ratio": len(counts) / total,
        "mean_sentence_words": float(statistics.mean(lengths)) if lengths else 0.0,
        "sentence_length_sd": float(statistics.pstdev(lengths)) if len(lengths) > 1 else 0.0,
        "function_word_rate": sum(counts[w] for w in FUNCTION_WORDS) / total,
        "mean_word_chars": float(statistics.mean(map(len, toks))) if toks else 0.0,
        "entropy_bits_per_token": entropy_bits(text),
    }


def build_segments(paragraphs: list[tuple[str, bool]]) -> tuple[list[Segment], dict[str, int]]:
    segments: list[Segment] = []
    excluded = {"references_section": 0, "quoted_or_indented": 0, "empty": 0}
    in_refs = False
    offset = 0
    for i, (raw, indented) in enumerate(paragraphs):
        raw = raw.strip()
        if not raw:
            excluded["empty"] += 1
            continue
        if REF_HEADING_RE.match(raw):
            in_refs = True
            excluded["references_section"] += 1
            continue
        if in_refs:
            excluded["references_section"] += 1
            continue
        quoted = bool(QUOTE_RE.search(raw))
        # Very long quotations and visibly indented block quotations are excluded conservatively.
        quoted = quoted or (indented and len(words(raw)) >= 18)
        if quoted:
            excluded["quoted_or_indented"] += 1
            continue
        segments.append(Segment(raw, i, offset, offset + len(raw), quoted, indented))
        offset += len(raw) + 1
    return segments, excluded


def bm25_score(query: str, document: str, avgdl: float, idf: dict[str, float], k1: float = 1.5, b: float = 0.75) -> float:
    qterms = Counter(words(query, remove_stopwords=True))
    dterms = Counter(words(document, remove_stopwords=True))
    dl = sum(dterms.values())
    if not qterms or not dterms:
        return 0.0
    score = 0.0
    for term, qf in qterms.items():
        f = dterms[term]
        if f:
            denom = f + k1 * (1 - b + b * dl / max(avgdl, 1.0))
            score += idf.get(term, 0.0) * ((f * (k1 + 1)) / denom) * min(qf, 3)
    # Saturate to [0, 1] for an interpretable feature; still corpus-dependent.
    return score / (score + 8.0)


def _bm25_idf(texts: list[str]) -> tuple[dict[str, float], float]:
    df = Counter()
    lengths = []
    for text in texts:
        ts = words(text, remove_stopwords=True)
        lengths.append(len(ts))
        df.update(set(ts))
    n = max(1, len(texts))
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return idf, statistics.mean(lengths) if lengths else 1.0


def _semantic_scores(suspect: str, sources: list[str], enabled: bool) -> list[float] | None:
    if not enabled:
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Instale a dependência opcional: pip install -e '.[embeddings]'") from exc
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    vectors = model.encode([suspect, *sources], normalize_embeddings=True)
    return [max(0.0, float(np.dot(vectors[0], v))) for v in vectors[1:]]


def analyze_texts(suspect_text: str, reference_texts: dict[str, str], *, semantic: bool = False) -> dict[str, Any]:
    if not reference_texts:
        raise ValueError("Informe ao menos um documento de referência.")
    suspect_parts, suspect_excluded = build_segments([(p, False) for p in re.split(r"\n\s*\n", suspect_text)])
    refs = {name: build_segments([(p, False) for p in re.split(r"\n\s*\n", text)]) for name, text in reference_texts.items()}
    suspect_segments = [s for s in suspect_parts if len(words(s.text)) >= 5]
    ref_segments: list[tuple[str, Segment]] = []
    excluded_by_source: dict[str, dict[str, int]] = {}
    for name, (segments, excluded) in refs.items():
        excluded_by_source[name] = excluded
        ref_segments.extend((name, s) for s in segments if len(words(s.text)) >= 5)
    if not suspect_segments or not ref_segments:
        raise ValueError("Não há texto suficiente para comparar após a segmentação.")

    all_texts = [s.text for s in suspect_segments] + [s.text for _, s in ref_segments]
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    matrix = vectorizer.fit_transform(all_texts)
    n_sus = len(suspect_segments)
    tfidf_matrix = matrix[:n_sus]
    ref_matrix = matrix[n_sus:]
    idf, avgdl = _bm25_idf(all_texts)
    cosine_matrix = cosine_similarity(tfidf_matrix, ref_matrix)
    semantic_matrix: dict[int, list[float]] = {}
    if semantic:
        for i, seg in enumerate(suspect_segments):
            semantic_matrix[i] = _semantic_scores(seg.text, [s.text for _, s in ref_segments], True) or []

    # Document-level style reference baseline: compare non-overlapping blocks against the full suspect document.
    style_alerts = _style_alerts([s.text for s in suspect_segments])
    pairs: list[dict[str, Any]] = []
    features_by_segment: list[dict[str, float]] = []
    for i, query in enumerate(suspect_segments):
        best: dict[str, Any] | None = None
        # Retrieve a bounded candidate set before expensive character/edit metrics.
        # Union TF-IDF neighbors with BM25 neighbors so rare shared terms remain discoverable.
        candidate_count = min(20, len(ref_segments))
        cosine_ids = np.argpartition(cosine_matrix[i], -candidate_count)[-candidate_count:]
        bm25_values = [bm25_score(query.text, source.text, avgdl, idf) for _, source in ref_segments]
        bm25_ids = np.argsort(bm25_values)[-min(8, len(ref_segments)):]
        candidate_ids = sorted(set(map(int, cosine_ids)) | set(map(int, bm25_ids)))
        for j in candidate_ids:
            source_name, source = ref_segments[j]
            cosine = float(cosine_matrix[i, j])
            feat = {
                "word_ngram_jaccard": jaccard(word_ngrams(query.text), word_ngrams(source.text)),
                "winnowing_fingerprint_jaccard": jaccard(winnowed_fingerprints(query.text), winnowed_fingerprints(source.text)),
                "character_ngram_jaccard": jaccard(char_ngrams(query.text), char_ngrams(source.text)),
                "stemmed_word_jaccard": stemmed_word_jaccard(query.text, source.text),
                "levenshtein_similarity": levenshtein_similarity(query.text, source.text),
                "tfidf_cosine": cosine,
                "bm25_normalized": bm25_values[j],
                "jensen_shannon_similarity": js_similarity(query.text, source.text),
            }
            if semantic:
                feat["embedding_cosine"] = semantic_matrix[i][j]
            score, parts, direct_score, structural_score = risk_score(feat)
            if best is None or score > best["risk_score"]:
                best = {
                    "source_document": source_name,
                    "source_paragraph": source.paragraph_index,
                    "suspect_paragraph": query.paragraph_index,
                    "suspect_excerpt": query.text,
                    "source_excerpt": source.text,
                    "metrics": feat,
                    "risk_score": score,
                    "direct_similarity_score": direct_score,
                    "structural_semantic_score": structural_score,
                    "score_components": parts,
                }
        if best:
            pairs.append(best)
            features_by_segment.append(best["metrics"])
    pairs.sort(key=lambda p: p["risk_score"], reverse=True)

    # Source-level aggregation avoids a single short phrase dominating the whole document.
    selected = pairs[: min(10, max(3, math.ceil(len(pairs) * 0.2)))]
    global_score = float(np.mean([p["risk_score"] for p in selected])) if selected else 0.0
    direct_global = float(np.mean([p["direct_similarity_score"] for p in selected])) if selected else 0.0
    structural_global = float(np.mean([p["structural_semantic_score"] for p in selected])) if selected else 0.0
    classification = "baixo" if global_score < 25 else (
        "alta_similaridade_direta" if global_score >= 65 and direct_global >= 55
        else "suspeita_parafrase_ou_reaproveitamento"
    )
    metric_summary = {
        key: float(np.mean([p["metrics"].get(key, 0.0) for p in selected]))
        for key in sorted({k for p in selected for k in p["metrics"]})
    }
    return {
        "schema_version": "1.0",
        "analyzer": "PlagioLab MVP 0.1.0",
        "global_risk_score": round(global_score, 2),
        "direct_similarity_score": round(direct_global, 2),
        "structural_semantic_score": round(structural_global, 2),
        "calibrated_plagiarism_probability": None,
        "probability_note": "Não há corpus rotulado nem modelo calibrado; o índice é heurístico e não deve ser lido como probabilidade de plágio.",
        "risk_class": classification,
        "thresholds": {"baixo": "0-24.99", "suspeita_parafrase_ou_reaproveitamento": "25-64.99", "alta_similaridade_direta": "65-100"},
        "metrics_mean_top_matches": metric_summary,
        "text_statistics": {
            "suspect_words_analyzed": sum(len(words(s.text)) for s in suspect_segments),
            "reference_documents": len(reference_texts),
            "suspect_segments_analyzed": len(suspect_segments),
            "reference_segments_analyzed": len(ref_segments),
            "segmentation_unit": "sentences for PDF; paragraphs for DOCX/TXT",
            "suspect_entropy_bits_per_token": entropy_bits(suspect_text),
            "suspect_unigram_perplexity_diagnostic": round(2 ** entropy_bits(suspect_text), 3),
            "exclusions": {"suspect": suspect_excluded, "references": excluded_by_source},
        },
        "aligned_passages": pairs[:20],
        "internal_style_alerts": style_alerts,
        "limitations": [
            "A saída mede similaridade entre o suspeito e as fontes fornecidas; não cobre fontes ausentes da base.",
            "Citações, fórmulas, linguagem comum e trechos curtos podem gerar coincidências.",
            "A pontuação não substitui julgamento humano nem decisão acadêmica.",
            "A heurística de citações não reconhece todas as variações ABNT/APA e perde formatação em PDF/TXT.",
        ],
    }


def risk_score(metrics: dict[str, float]) -> tuple[float, dict[str, float], float, float]:
    weights = {
        "word_ngram_jaccard": 0.22,
        "winnowing_fingerprint_jaccard": 0.10,
        "character_ngram_jaccard": 0.12,
        "stemmed_word_jaccard": 0.08,
        "levenshtein_similarity": 0.12,
        "tfidf_cosine": 0.18,
        "bm25_normalized": 0.10,
        "jensen_shannon_similarity": 0.07,
        "embedding_cosine": 0.15,
    }
    active = {k: w for k, w in weights.items() if k in metrics}
    total_weight = sum(active.values()) or 1.0
    parts = {k: metrics[k] * w / total_weight * 100 for k, w in active.items()}
    score = max(0.0, min(100.0, sum(parts.values())))
    direct_keys = ["word_ngram_jaccard", "winnowing_fingerprint_jaccard", "character_ngram_jaccard", "levenshtein_similarity"]
    structural_keys = ["stemmed_word_jaccard", "tfidf_cosine", "bm25_normalized", "jensen_shannon_similarity", "embedding_cosine"]
    def weighted_group(keys: list[str]) -> float:
        group = [(metrics[k], weights[k]) for k in keys if k in metrics]
        return 100 * sum(v*w for v, w in group) / max(sum(w for _, w in group), 1e-9)
    return score, {k: round(v, 3) for k, v in parts.items()}, weighted_group(direct_keys), weighted_group(structural_keys)


def _style_alerts(paragraphs: list[str], block_size: int = 4) -> list[dict[str, Any]]:
    blocks = [paragraphs[i:i+block_size] for i in range(0, len(paragraphs), block_size)]
    blocks = [b for b in blocks if sum(len(words(x)) for x in b) >= 80]
    if len(blocks) < 3:
        return [{"type": "amostra_insuficiente", "message": "São necessários pelo menos três blocos com aproximadamente 80 palavras para alertas estilométricos mais úteis."}]
    feats = [style_features("\n".join(b)) for b in blocks]
    keys = list(feats[0])
    means = {k: statistics.mean(f[k] for f in feats) for k in keys}
    sds = {k: statistics.pstdev(f[k] for f in feats) for k in keys}
    alerts = []
    for idx, f in enumerate(feats):
        deviations = {k: (f[k]-means[k])/sds[k] for k in keys if sds[k] > 1e-9}
        unusual = {k: round(v, 2) for k, v in deviations.items() if abs(v) >= 2.0}
        if unusual:
            alerts.append({
                "block_index": idx,
                "segment_range": [idx*block_size, min((idx+1)*block_size-1, len(paragraphs)-1)],
                "type": "desvio_estilometrico",
                "z_scores": unusual,
                "block_metrics": f,
                "interpretation": "Mudança de estilo é apenas um sinal para revisão; não identifica autoria nem comprova plágio ou geração automatizada.",
            })
    return alerts


def analyze_files(suspect_path: str | Path, reference_paths: Iterable[str | Path], *, semantic: bool = False) -> dict[str, Any]:
    suspect_parts = extract_document(suspect_path)
    def preserve_block_quote(text: str, indented: bool) -> str:
        return f'“{text}”' if indented and len(words(text)) >= 18 else text
    refs = {Path(p).name: "\n\n".join(preserve_block_quote(text, ind) for text, ind in extract_document(p)) for p in reference_paths}
    suspect_text = "\n\n".join(preserve_block_quote(text, ind) for text, ind in suspect_parts)
    report = analyze_texts(suspect_text, refs, semantic=semantic)
    report["input"] = {"suspect": str(Path(suspect_path).name), "references": list(refs), "semantic_embeddings_enabled": semantic}
    return report


def write_report(report: dict[str, Any], output: str | Path) -> None:
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


