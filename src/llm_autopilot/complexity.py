"""
LLM Autopilot - Complexity Feature Extraction V3
"""

import re
from dataclasses import dataclass
from enum import IntEnum


class ComplexityTier(IntEnum):
    TIER_1_SIMPLE = 1
    TIER_2_MODERATE = 2
    TIER_3_COMPLEX = 3


ANALYSIS_KEYWORDS = [
    "analyze", "analysis", "compare", "evaluate", "assess", "critique",
    "recommend", "argue", "justify", "design", "architect", "architecture",
    "trade-off", "tradeoff", "pros and cons", "investigate", "examine",
    "diagnose", "review", "why", "root cause",
    # Added after testing against real held-out failures: these prompts
    # ("propose a schema", "how would you shard", "deciding between")
    # got ZERO complexity signal at all -- not a data-volume problem,
    # a genuine gap in what the feature extractor could even detect.
    "propose", "shard", "deciding between", "decide between",
    "which is better", "best approach", "should we", "weigh the",
    "migrate", "migration", "isolation strategy",
]

CREATIVE_KEYWORDS = [
    "write a story", "write a poem", "creative", "imagine", "brainstorm",
    "draft", "compose", "fiction", "slogan", "lyrics", "character",
    # Found via real testing: "write a story" as an exact substring
    # misses "write a SHORT story" -- any adjective inserted breaks the
    # match entirely. Added common variants rather than a fragile regex.
    "write a short story", "write a poem about", "short story about",
]

STRUCTURED_KEYWORDS = [
    "summarize", "summary", "classify", "categorize", "extract",
    "label", "sentiment", "entities", "action items", "key points",
]

DEBUGGING_KEYWORDS = [
    "debug", "debugging", "bug", "error", "fix", "failure", "crash",
    "exception", "traceback", "stack trace", "broken", "not working",
    "doesn't work", "does not work", "issue", "problem", "root cause",
    "regression", "incident", "failure",
]

REASONING_KEYWORDS = [
    "reason", "reasoning", "explain why", "derive", "prove", "proof",
    "step by step", "step-by-step", "solve", "logic", "deduce",
    "infer", "hypothesis", "justify", "tradeoff",
]

FORMAT_KEYWORDS = [
    "json", "table", "bullet", "bullets", "list", "csv", "yaml", "xml",
    "markdown", "html", "xml", "format as", "schema", "structured output",
]

CONSTRAINT_MARKERS = [
    "must", "should", "at least", "no more than", "exactly", "only",
    "in under", "within", "constraint", "maximum", "minimum", "limit",
    "less than", "more than", "under", "over", "deadline", "budget",
    "latency", "availability", "throughput",
]

TECHNICAL_KEYWORDS = [
    "api", "sdk", "database", "server", "client", "backend", "frontend",
    "python", "javascript", "typescript", "java", "go", "rust", "c++",
    "react", "node", "fastapi", "django", "flask", "docker", "kubernetes",
    "aws", "azure", "gcp", "sql", "postgres", "mysql", "mongodb", "redis",
    "kafka", "graphql", "rest", "grpc", "microservice", "linux", "nginx",
    "terraform", "git", "deployment", "cloud",
]

MULTILINGUAL_ANALYSIS = [
    "分析", "比较", "评估", "解释", "为什么", "设计", "诊断", "调查",
    "分析", "比較", "評価", "説明", "なぜ", "設計", "診断",
    "분석", "비교", "평가", "설명", "왜", "설계", "진단",
    "विश्लेषण", "तुलना", "मूल्यांकन", "समझाएं", "क्यों", "डिज़ाइन",
    "تحليل", "قارن", "تقييم", "اشرح", "لماذا", "تصميم",
    "analiza", "comparar", "evaluar", "explica", "por qué", "diseña",
    "analyser", "comparer", "évaluer", "expliquer", "pourquoi", "concevoir",
    "analysieren", "vergleichen", "bewerten", "erklären", "warum", "entwerfen",
]


@dataclass
class PromptFeatures:
    token_count: int
    character_count: int
    has_analysis_keyword: bool
    has_creative_keyword: bool
    has_structured_keyword: bool
    has_debugging_keyword: bool
    has_reasoning_keyword: bool
    num_constraints: int
    context_provided: bool
    context_lines: int
    has_code: bool
    code_lines: int
    has_stack_trace: bool
    has_sql: bool
    has_json: bool
    has_yaml: bool
    has_diff: bool
    num_questions: int
    num_files: int
    num_functions: int
    num_classes: int
    has_error_signal: bool
    has_technical_signal: bool
    output_format_complexity: int

    def to_vector(self) -> list[float]:
        return [
            self.token_count, self.character_count,
            float(self.has_analysis_keyword), float(self.has_creative_keyword),
            float(self.has_structured_keyword), float(self.has_debugging_keyword),
            float(self.has_reasoning_keyword), float(self.num_constraints),
            float(self.context_provided), float(self.context_lines),
            float(self.has_code), float(self.code_lines), float(self.has_stack_trace),
            float(self.has_sql), float(self.has_json), float(self.has_yaml),
            float(self.has_diff), float(self.num_questions), float(self.num_files),
            float(self.num_functions), float(self.num_classes),
            float(self.has_error_signal), float(self.has_technical_signal),
            float(self.output_format_complexity),
        ]


FEATURE_NAMES = [
    "token_count", "character_count", "has_analysis_keyword", "has_creative_keyword",
    "has_structured_keyword", "has_debugging_keyword", "has_reasoning_keyword",
    "num_constraints", "context_provided", "context_lines", "has_code", "code_lines",
    "has_stack_trace", "has_sql", "has_json", "has_yaml", "has_diff", "num_questions",
    "num_files", "num_functions", "num_classes", "has_error_signal",
    "has_technical_signal", "output_format_complexity",
]


def _contains_any(text, keywords):
    return any(keyword in text for keyword in keywords)

def _count_keywords(text, keywords):
    return sum(text.count(keyword) for keyword in keywords)

def _count_lines(text):
    if not text.strip():
        return 0
    return len(text.splitlines())

def _detect_code(text):
    code_patterns = [
        r"```", r"\bdef\s+\w+\s*\(", r"\bclass\s+\w+", r"\bfunction\s+\w+\s*\(",
        r"\bimport\s+\w+", r"\bfrom\s+\w+\s+import\b", r"\bpublic\s+(static\s+)?\w+",
        r"\bconst\s+\w+\s*=", r"\bSELECT\s+.+\s+FROM\b", r"\bif\s*\(.+\)",
        r"=>", r"\{\s*\n", r";\s*$",
    ]
    return any(re.search(p, text, re.IGNORECASE | re.MULTILINE) for p in code_patterns)

def _count_code_lines(text):
    lines = text.splitlines()
    code_patterns = [
        r"^\s*(def|class|function)\s+", r"^\s*(import|from)\s+",
        r"^\s*(if|else|elif|for|while|try|except)\b", r"^\s*(const|let|var)\s+",
        r"^\s*(return|await|yield)\b", r"^\s*[{}\[\]();]", r"^\s*[+-]\s+",
    ]
    count = 0
    in_code_block = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            count += 1
            continue
        if any(re.search(p, line, re.IGNORECASE) for p in code_patterns):
            count += 1
    return count

def _detect_stack_trace(text):
    patterns = [
        r"traceback \(most recent call last\)", r"stack trace", r"^\s*at\s+[\w.$]+\(",
        r"\b[A-Za-z]+Error\b", r"\b[A-Za-z]+Exception\b", r"line\s+\d+",
    ]
    return any(re.search(p, text, re.IGNORECASE | re.MULTILINE) for p in patterns)

def _detect_sql(text):
    sql_patterns = [
        r"\bSELECT\b.+\bFROM\b", r"\bINSERT\s+INTO\b", r"\bUPDATE\s+\w+\s+SET\b",
        r"\bDELETE\s+FROM\b", r"\bCREATE\s+TABLE\b", r"\bALTER\s+TABLE\b", r"\bJOIN\b.+\bON\b",
    ]
    return any(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in sql_patterns)

def _detect_json(text):
    if re.search(r"```json", text, re.IGNORECASE):
        return True
    return bool(re.search(r'"\w+"\s*:\s*(".*?"|\d+|true|false|null|\[|\{)', text, re.IGNORECASE))

def _detect_yaml(text):
    if re.search(r"```ya?ml", text, re.IGNORECASE):
        return True
    return bool(re.search(r"^\s*[A-Za-z_][\w-]*\s*:\s*.+$", text, re.MULTILINE))

def _detect_diff(text):
    return bool(re.search(r"^[+-]\s+.+$", text, re.MULTILINE)) or "```diff" in text.lower()

def _count_files(text):
    patterns = [
        r"\b[\w.-]+\.(?:py|js|ts|tsx|jsx|java|go|rs|cpp|c|h|cs|php|rb)\b",
        r"\b[\w.-]+\.(?:json|yaml|yml|xml|toml|ini|env|sql|md|txt|csv)\b",
        r"\b(?:src|app|lib|tests?|config|components?)/[\w./-]+",
    ]
    found = set()
    for pattern in patterns:
        found.update(m.group(0) for m in re.finditer(pattern, text, re.IGNORECASE))
    return len(found)

def _count_functions(text):
    patterns = [
        r"\bdef\s+\w+\s*\(", r"\bfunction\s+\w+\s*\(", r"\basync\s+def\s+\w+\s*\(",
        r"\bfunc\s+\w+\s*\(", r"\b\w+\s*=\s*\([^)]*\)\s*=>",
    ]
    return sum(len(re.findall(p, text, re.IGNORECASE)) for p in patterns)

def _count_classes(text):
    return len(re.findall(r"\bclass\s+\w+", text, re.IGNORECASE))

def _detect_error(text):
    patterns = [
        r"\berror\b", r"\bexception\b", r"\bfailed\b", r"\bfailure\b", r"\bcrash(?:ed)?\b",
        r"\btimeout\b", r"\b500\b", r"\b404\b", r"\b503\b", r"\bconnection reset\b",
        r"\bsegmentation fault\b", r"\bnullpointer\b", r"\bkeyerror\b", r"\btypeerror\b", r"\bvalueerror\b",
    ]
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def extract_features(prompt) -> PromptFeatures:
    if not isinstance(prompt, str):
        prompt = str(prompt)
    text = prompt.strip()
    lower = text.lower()
    token_count = len(text.split())
    character_count = len(text)
    has_analysis = _contains_any(lower, ANALYSIS_KEYWORDS) or _contains_any(text, MULTILINGUAL_ANALYSIS)
    has_creative = _contains_any(lower, CREATIVE_KEYWORDS)
    has_structured = _contains_any(lower, STRUCTURED_KEYWORDS)
    has_debugging = _contains_any(lower, DEBUGGING_KEYWORDS)
    has_reasoning = _contains_any(lower, REASONING_KEYWORDS)
    num_constraints = _count_keywords(lower, CONSTRAINT_MARKERS)
    context_lines = _count_lines(text)
    context_provided = context_lines >= 3 or token_count >= 80 or bool(re.search(r"```.+?```", text, re.DOTALL))
    has_code = _detect_code(text)
    code_lines = _count_code_lines(text)
    has_stack_trace = _detect_stack_trace(text)
    has_sql = _detect_sql(text)
    has_json = _detect_json(text)
    has_yaml = _detect_yaml(text)
    has_diff = _detect_diff(text)
    num_questions = text.count("?") + len(re.findall(r"[؟。]\s*$", text, re.MULTILINE))
    num_files = _count_files(text)
    num_functions = _count_functions(text)
    num_classes = _count_classes(text)
    has_error_signal = _detect_error(text)
    has_technical_signal = _contains_any(lower, TECHNICAL_KEYWORDS)
    output_format_complexity = _count_keywords(lower, FORMAT_KEYWORDS)

    return PromptFeatures(
        token_count=token_count, character_count=character_count,
        has_analysis_keyword=has_analysis, has_creative_keyword=has_creative,
        has_structured_keyword=has_structured, has_debugging_keyword=has_debugging,
        has_reasoning_keyword=has_reasoning, num_constraints=num_constraints,
        context_provided=context_provided, context_lines=context_lines,
        has_code=has_code, code_lines=code_lines, has_stack_trace=has_stack_trace,
        has_sql=has_sql, has_json=has_json, has_yaml=has_yaml, has_diff=has_diff,
        num_questions=num_questions, num_files=num_files, num_functions=num_functions,
        num_classes=num_classes, has_error_signal=has_error_signal,
        has_technical_signal=has_technical_signal, output_format_complexity=output_format_complexity,
    )