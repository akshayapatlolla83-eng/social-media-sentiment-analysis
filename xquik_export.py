TEXT_COLUMNS = (
    "text",
    "tweet_text",
    "full_text",
    "content",
    "body",
    "message",
    "comment",
)
ID_COLUMNS = ("id", "tweet_id", "comment_id", "conversation_id")


def _lookup(columns):
    return {str(column).lstrip("\ufeff").strip().lower(): column for column in columns}


def _matching_columns(columns, aliases):
    lookup = _lookup(columns)
    return [lookup[alias] for alias in aliases if alias in lookup]


def _clean(value):
    text = str(value).strip()
    if text.lower() in {"", "<na>", "nan", "none", "nat"}:
        return ""
    return text


def _first_value(row, columns):
    for column in columns:
        value = _clean(row.get(column, ""))
        if value:
            return value
    return ""


def normalize_xquik_rows(frame):
    text_columns = _matching_columns(frame.columns, TEXT_COLUMNS)
    if not text_columns:
        return []

    id_columns = _matching_columns(frame.columns, ID_COLUMNS)
    rows = []
    for index, row in enumerate(frame.to_dict("records"), start=1):
        text = _first_value(row, text_columns)
        if not text:
            continue
        source_id = _first_value(row, id_columns)
        rows.append({"source_id": source_id or f"row-{index}", "text": text})
    return rows
