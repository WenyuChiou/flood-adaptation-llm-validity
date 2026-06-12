import re

def extract_json_block(text):
    """Extract the first {...} block from an LLM response."""
    match = re.search(r"\{[\s\S]*\}", text or "")
    return match.group(0) if match else "{}"

def _parse_csv_ratings(raw_text, keys):
    """Parse the prompted comma-separated format: a run of EXACTLY len(keys)
    integers in 1-5, mapped positionally to `keys`. Returns (ratings, ok).

    The exact-count guard means a wrong-length reply is never silently
    misaligned (we never take the first k of k+1), and an incidental digit
    pair in prose can't satisfy a 3+-item construct."""
    n = len(keys)
    matches = []
    for chunk in re.findall(r"[1-5](?:\s*,\s*[1-5])+", raw_text or ""):
        vals = [int(x) for x in re.split(r"\s*,\s*", chunk.strip())]
        if len(vals) == n:
            matches.append(vals)
    if matches:
        # take the LAST exact-N run (robust to any preamble before the answer line).
        vals = matches[-1]
        return {keys[i]: vals[i] for i in range(n)}, True
    return {}, False

def _parse_itemwise_ratings(raw_text, keys):
    """Parse the per-item 'ITEM <n> | think: <reasoning> | score: <1-5>' format
    (itemwise variant). Greedy pre-score match anchors to the LAST 'score:' on each
    line (so a 'risk score:' inside the reasoning is never grabbed); (?!\\d) rejects
    malformed two-digit scores; the len==n guard fails (-> retry) rather than returning
    a partial/wrong mapping. Fast-exits on any text without an ITEM token."""
    if not raw_text or not re.search(r'\bITEM\s*\d', raw_text, re.I):
        return {}, {}, False
    n = len(keys)
    rat, rea = {}, {}
    for m in re.finditer(r'ITEM\s*(\d+)\b([^\n]*)\bscore\s*[:=]\s*([1-5])(?!\d)', raw_text or "", re.I):
        i = int(m.group(1))
        if 1 <= i <= n and i not in rat:
            rat[i] = int(m.group(3))
            rea[i] = re.sub(r'.*think\s*[:=]?\s*', '', m.group(2), flags=re.I).strip(' |')
    if len(rat) == n:
        return ({keys[i - 1]: rat[i] for i in range(1, n + 1)},
                {keys[i - 1]: rea.get(i, "") for i in range(1, n + 1)}, True)
    return {}, {}, False

def parse_rating_response(raw_text, columns):
    """Parse an itemwise construct response ('ITEM n | [think: ...] | score: N')
    into dicts keyed by the construct's COLUMN names (in order). The measurement
    arm is always itemwise; a malformed reply returns parse_success=False so the
    caller retries. Returns (ratings_by_col, reasons_by_col, parse_success).
    """
    ir, irea, iok = _parse_itemwise_ratings(raw_text, columns)
    return (ir, irea, True) if iok else ({}, {}, False)
