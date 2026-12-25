use jieba_rs::Jieba;
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

static LATIN_TOKEN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*[A-Za-z0-9]|[A-Za-z0-9]+").unwrap());
static MULTIWORD_CAP_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b([A-Z][a-zA-Z0-9\-]*(?:\s+(?:[A-Z][a-zA-Z0-9\-]*|[0-9]+(?:\.[0-9]+)?)){1,5})\b")
        .unwrap()
});

static STOPWORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have",
        "had", "he", "her", "his", "if", "in", "into", "is", "it", "its", "of", "on", "or",
        "our", "she", "so", "such", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who",
        "will", "with", "would", "you", "your", "can", "could", "should", "may", "might",
        "about", "above", "after", "all", "also", "any", "because", "been", "before", "between",
        "both", "do", "does", "did", "each", "more", "most", "no", "not", "only", "other",
        "out", "over", "same", "some", "than", "through", "under", "up", "very", "while",
        // Common CJK stopwords
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上",
        "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这",
    ]
    .into_iter()
    .collect()
});

pub struct Tokenizer {
    jieba: Jieba,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    pub fn new() -> Self {
        Self {
            jieba: Jieba::new(),
        }
    }

    /// Fold Unicode accents (e.g., café -> cafe) and lowercase for lexical repair.
    pub fn fold_accents(input: &str) -> String {
        input
            .nfd()
            .filter(|c| !('\u{0300}'..='\u{036F}').contains(c))
            .collect::<String>()
            .to_lowercase()
    }

    pub fn is_cjk(c: char) -> bool {
        matches!(
            c as u32,
            0x4E00..=0x9FFF
                | 0x3400..=0x4DBF
                | 0x20000..=0x2A6DF
                | 0xF900..=0xFAFF
                | 0x3040..=0x309F
                | 0x30A0..=0x30FF
        )
    }

    /// Tokenize mixed Latin + CJK text, filtering stopwords.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let has_cjk = text.chars().any(Self::is_cjk);

        if has_cjk {
            for word in self.jieba.cut(text, false) {
                let trimmed = word.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.chars().any(Self::is_cjk) {
                    if !STOPWORDS.contains(trimmed) {
                        tokens.push(trimmed.to_string());
                    }
                } else {
                    for m in LATIN_TOKEN_RE.find_iter(trimmed) {
                        let norm = Self::fold_accents(m.as_str());
                        if norm.len() > 1 && !STOPWORDS.contains(norm.as_str()) {
                            tokens.push(norm);
                        }
                    }
                }
            }
        } else {
            for m in LATIN_TOKEN_RE.find_iter(text) {
                let norm = Self::fold_accents(m.as_str());
                if norm.len() > 1 && !STOPWORDS.contains(norm.as_str()) {
                    tokens.push(norm);
                }
            }
        }

        tokens
    }

    /// Return distinct normalized tokens up to `limit`, preserving order of appearance.
    pub fn distinct_tokens(&self, text: &str, limit: usize) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for t in self.tokenize(text) {
            if seen.insert(t.clone()) {
                out.push(t);
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    /// Extract preserved multi-word capitalized phrases as lexical aliases (no NER).
    pub fn extract_lexical_aliases(&self, text: &str) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut aliases = Vec::new();
        for cap in MULTIWORD_CAP_RE.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                let phrase = m.as_str().trim().to_string();
                let key = phrase.to_lowercase();
                if phrase.len() >= 4 && seen.insert(key) {
                    aliases.push(phrase);
                }
            }
        }
        aliases
    }

    /// Compute term frequency map for a passage.
    pub fn term_frequencies(&self, text: &str) -> HashMap<String, usize> {
        let mut tf = HashMap::new();
        for t in self.tokenize(text) {
            *tf.entry(t).or_insert(0) += 1;
        }
        tf
    }

    /// Split a `heading_lineage` breadcrumb (`A > B > C`) into ancestor segments.
    pub fn split_lineage(lineage: &str) -> Vec<String> {
        lineage
            .split('>')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// Return parent lineage prefix (e.g., `Policy Manual > 2026 Updates > Risk` -> `Policy Manual > 2026 Updates`).
    pub fn parent_lineage_prefix(lineage: &str) -> Option<String> {
        let parts = Self::split_lineage(lineage);
        if parts.len() <= 1 {
            return None;
        }
        Some(parts[..parts.len() - 1].join(" > "))
    }

    /// Return grandparent lineage prefix if depth >= 3.
    pub fn grandparent_lineage_prefix(lineage: &str) -> Option<String> {
        let parts = Self::split_lineage(lineage);
        if parts.len() <= 2 {
            return None;
        }
        Some(parts[..parts.len() - 2].join(" > "))
    }

    /// Escape a token for safe inclusion in an FTS5 MATCH expression.
    pub fn fts5_escape(term: &str) -> String {
        let cleaned = term.replace('"', "");
        format!("\"{}\"", cleaned)
    }
}
