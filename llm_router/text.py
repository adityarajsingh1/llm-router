import re

_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lower case with runs of whitespace collapsed, for spotting the same prompt written twice."""
    return _SPACE.sub(" ", text).strip().lower()
