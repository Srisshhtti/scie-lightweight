"""Shared constants and paths. Everything that should be the same across scripts lives here."""
from pathlib import Path

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "scierc"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

ENTITY_TYPES = ["Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"]
RELATION_TYPES = [
    "USED-FOR", "FEATURE-OF", "HYPONYM-OF", "PART-OF",
    "COMPARE", "CONJUNCTION", "EVALUATE-FOR",
]
NOT_ENTITY = "NOT-ENTITY"
NO_RELATION = "NONE"

SPLITS = ("train", "dev", "test")

# Candidate span generation
MAX_WINDOW = 6           # token windows of 1..MAX_WINDOW tokens (spec)
MAX_SPAN_TOKENS = 15     # hard upper bound for any candidate (noun chunks can be longer than windows)
NEG_PER_POS = 10         # NOT-ENTITY training candidates kept per gold entity (documented subsampling)

# Demo / pipeline input limits
MAX_INPUT_CHARS = 5000
MAX_SENTENCES = 60
MAX_TOKENS_PER_SENTENCE = 150
