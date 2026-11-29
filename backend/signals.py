from backend.schemas import ExtractedSignals
from xcommit_core.features import raw_features


def extract_signals(title: str, description: str) -> ExtractedSignals:
    features = raw_features(title, description)
    return ExtractedSignals(
        has_code_block=bool(features["has_code_block"]),
        has_stack_trace=bool(features["has_stack_trace"]),
        desc_word_count=int(features["desc_word_count"]),
        num_links=int(features["num_links"]),
    )
