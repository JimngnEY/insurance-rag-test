import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.search.documents import SearchClient
from openai import OpenAI


# ============================================================
# Load environment variables
# ============================================================

load_dotenv()

AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_ADMIN_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")
AZURE_SEARCH_INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME")

AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
AZURE_DOCUMENT_INTELLIGENCE_KEY = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

SOURCE_FILE = os.getenv("SOURCE_FILE", "insurance_test.pdf")


# ============================================================
# Document-specific settings
# ============================================================

# Your document:
# - Pages 1-36 are pure table of contents.
# - Page 37 is mixed: TOC plus the real "CHAPTER 1: UNDERWRITING POLICY" heading.
PURE_TOC_END_PAGE = int(os.getenv("PURE_TOC_END_PAGE", "36"))
CONTENT_START_PAGE = int(os.getenv("CONTENT_START_PAGE", "37"))

# Keep debug output small for large PDFs.
DEBUG_CONTEXT_PAGES = int(os.getenv("DEBUG_CONTEXT_PAGES", "8"))

# Usually we do not want TOC paragraphs indexed as searchable narrative.
SKIP_TOC_NARRATIVE = os.getenv("SKIP_TOC_NARRATIVE", "true").lower() == "true"

# Embedding batch size.
# Keep this conservative. You can increase later if everything works.
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# Upload batch size for Azure AI Search.
SEARCH_UPLOAD_BATCH_SIZE = int(os.getenv("SEARCH_UPLOAD_BATCH_SIZE", "100"))


# ============================================================
# Validate required environment variables
# ============================================================

REQUIRED_ENV_VARS = {
    "AZURE_SEARCH_ENDPOINT": AZURE_SEARCH_ENDPOINT,
    "AZURE_SEARCH_ADMIN_KEY": AZURE_SEARCH_ADMIN_KEY,
    "AZURE_SEARCH_INDEX_NAME": AZURE_SEARCH_INDEX_NAME,
    "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT": AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT,
    "AZURE_DOCUMENT_INTELLIGENCE_KEY": AZURE_DOCUMENT_INTELLIGENCE_KEY,
    "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
    "AZURE_OPENAI_KEY": AZURE_OPENAI_KEY,
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
}

missing_env_vars = [name for name, value in REQUIRED_ENV_VARS.items() if not value]

if missing_env_vars:
    raise ValueError(
        "Missing required environment variables: "
        + ", ".join(missing_env_vars)
    )


# ============================================================
# Debug config
# ============================================================

print("DEBUG CONFIG")
print("AZURE_SEARCH_ENDPOINT:", AZURE_SEARCH_ENDPOINT)
print("AZURE_SEARCH_INDEX_NAME:", AZURE_SEARCH_INDEX_NAME)
print("AZURE_OPENAI_ENDPOINT:", AZURE_OPENAI_ENDPOINT)
print("AZURE_OPENAI_EMBEDDING_DEPLOYMENT:", AZURE_OPENAI_EMBEDDING_DEPLOYMENT)
print("SOURCE_FILE:", SOURCE_FILE)
print("PURE_TOC_END_PAGE:", PURE_TOC_END_PAGE)
print("CONTENT_START_PAGE:", CONTENT_START_PAGE)
print("EMBEDDING_BATCH_SIZE:", EMBEDDING_BATCH_SIZE)
print("SEARCH_UPLOAD_BATCH_SIZE:", SEARCH_UPLOAD_BATCH_SIZE)


# ============================================================
# Clients
# ============================================================

document_client = DocumentIntelligenceClient(
    endpoint=AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT,
    credential=AzureKeyCredential(AZURE_DOCUMENT_INTELLIGENCE_KEY),
)

search_client = SearchClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    index_name=AZURE_SEARCH_INDEX_NAME,
    credential=AzureKeyCredential(AZURE_SEARCH_ADMIN_KEY),
)

openai_client = OpenAI(
    base_url=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
)


# ============================================================
# Constants
# ============================================================

KNOWN_EXPOSURE_TYPES = [
    "Fire",
    "Flood",
    "Cyber",
    "Liability",
    "Earthquake",
    "Windstorm",
]

KNOWN_SECTION_HEADINGS = [
    "Overview",
    "Coverage",
    "Exclusions",
    "Limits & Deductibles",
    "Limits &amp; Deductibles",
    "Conditions",
]

TARGET_TABLE_COLUMNS = [
    "Coverage",
    "Limit",
    "Deductible",
]


# ============================================================
# General helper functions
# ============================================================

def clean_text(value: Optional[str]) -> str:
    """
    Normalizes whitespace but does not rewrite actual content values.
    """
    if value is None:
        return ""

    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_html_entities(value: Optional[str]) -> str:
    """
    Normalizes the one entity we expect in headings.
    """
    text = clean_text(value)
    return text.replace("&amp;", "&")


def make_safe_id(prefix: str) -> str:
    """
    Creates a stable Azure AI Search document key.

    Step 13 change:
    This no longer appends a UUID. Re-running ingestion for the same source file
    and same detected record positions will produce the same document IDs.
    That helps prevent accidental duplicates when testing v2 ingestion.
    """
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", clean_text(prefix)).strip("_")

    if not safe_prefix:
        safe_prefix = "doc"

    # Azure AI Search keys have a size limit, so keep IDs reasonably short.
    return safe_prefix[:512]


def normalize_for_id(value: Optional[str]) -> str:
    """
    Normalizes text for stable IDs.
    """
    text = clean_text(value)
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return text or "unknown"


def normalize_coverage_type(value: Optional[str]) -> str:
    """
    Normalizes coverage values for exact filtering in v2.

    Examples:
    Fire -> fire
    Flood -> flood
    """
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def get_answer_priority(record_type: str) -> int:
    """
    v2 answer priority convention:
    table_row = 100
    table_block = 50
    narrative = 10
    """
    if record_type == "table_row":
        return 100
    if record_type == "table_block":
        return 50
    return 10


def parse_money_to_number(value: Optional[str]) -> Optional[float]:
    """
    Converts explicit numeric money text into a float.

    Examples:
    "$11,443,439" -> 11443439.0
    "$48,233" -> 48233.0
    "11443439" -> 11443439.0
    "N/A" -> None
    "" -> None

    Important:
    This does not infer missing values.
    It only parses numbers explicitly present in the cell text.
    """
    if not value:
        return None

    text = clean_text(value)

    match = re.search(r"\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)", text)

    if not match:
        return None

    number_text = match.group(1).replace(",", "")

    try:
        return float(number_text)
    except ValueError:
        return None


# ============================================================
# TOC and heading detection
# ============================================================

def is_pure_toc_page(page_number: Optional[int]) -> bool:
    """
    Pages 1-36 are pure table of contents.

    Page 37 is NOT pure TOC because it contains the real:
    CHAPTER 1: UNDERWRITING POLICY
    heading at the end.
    """
    return page_number is not None and page_number <= PURE_TOC_END_PAGE


def is_probable_toc_line(text: Optional[str]) -> bool:
    """
    Detects TOC-looking lines such as:

    CHAPTER 30: UNDERWRITING POLICY ........ 421
    CHAPTER 30: UNDERWRITING POLICY 421
    Overview 422
    Coverage 423
    Exclusions 424
    Limits & Deductibles 425
    Conditions 426

    But it should NOT classify this as TOC:

    CHAPTER 1: UNDERWRITING POLICY
    """
    if not text:
        return False

    t = clean_text(text)

    # Dotted leader followed by a page number.
    if re.search(r"\.{3,}\s*\d{1,5}$", t):
        return True

    # Strict TOC-style line ending with a page number.
    # Keep this anchored to avoid skipping normal paragraphs that merely
    # contain words like "Coverage" and end with a number.
    toc_patterns = [
        r"^\s*CHAPTER\s+\d+\s*:\s*UNDERWRITING POLICY\s+\d{1,5}\s*$",
        r"^\s*Overview\s+\d{1,5}\s*$",
        r"^\s*Coverage\s+\d{1,5}\s*$",
        r"^\s*Exclusions\s+\d{1,5}\s*$",
        r"^\s*Limits\s*&\s*Deductibles\s+\d{1,5}\s*$",
        r"^\s*Limits\s*&amp;\s*Deductibles\s+\d{1,5}\s*$",
        r"^\s*Conditions\s+\d{1,5}\s*$",
    ]

    for pattern in toc_patterns:
        if re.search(pattern, t, re.IGNORECASE):
            return True

    return False


def is_real_chapter_heading(text: Optional[str]) -> bool:
    """
    Accepts real body chapter headings.

    Good:
    CHAPTER 1: UNDERWRITING POLICY
    CHAPTER 30: UNDERWRITING POLICY
    CHAPTER 30

    Bad:
    CHAPTER 30: UNDERWRITING POLICY ........ 421
    CHAPTER 30: UNDERWRITING POLICY 421
    """
    if not text:
        return False

    t = clean_text(text)

    if is_probable_toc_line(t):
        return False

    # Real heading should start with CHAPTER N.
    if not re.search(r"^\s*CHAPTER\s+\d+\b", t, re.IGNORECASE):
        return False

    # Avoid accidentally treating long paragraphs as headings.
    if len(t) > 150:
        return False

    return True


def extract_chapter_number_from_real_heading(text: Optional[str]) -> Optional[int]:
    """
    Extracts chapter number only from real chapter headings.
    """
    if not is_real_chapter_heading(text):
        return None

    match = re.search(r"CHAPTER\s+(\d+)", clean_text(text), re.IGNORECASE)

    if match:
        return int(match.group(1))

    return None


def extract_chapter_title_from_real_heading(text: Optional[str]) -> str:
    """
    Extracts chapter title from real heading text.

    If the heading is only "CHAPTER 30", synthesize the consistent title.
    """
    if not is_real_chapter_heading(text):
        return ""

    t = clean_text(text)

    if re.search(r"UNDERWRITING POLICY", t, re.IGNORECASE):
        return t

    chapter_number = extract_chapter_number_from_real_heading(t)

    if chapter_number is not None:
        return f"CHAPTER {chapter_number}: UNDERWRITING POLICY"

    return t


def extract_section_heading_from_context_text(text: Optional[str]) -> Optional[str]:
    """
    Extracts section heading only from heading-like text.

    This is intentionally stricter than searching anywhere in a paragraph.
    It avoids setting section_heading to "Coverage" just because a normal
    sentence contains the word coverage.
    """
    if not text:
        return None

    t = normalize_html_entities(text)

    if len(t) > 100:
        return None

    section_patterns = [
        (r"^\s*Overview\s*:?\s*$", "Overview"),
        (r"^\s*Coverage\s*:?\s*$", "Coverage"),
        (r"^\s*Exclusions\s*:?\s*$", "Exclusions"),
        (r"^\s*Limits\s*&\s*Deductibles\s*:?\s*$", "Limits & Deductibles"),
        (r"^\s*Conditions\s*:?\s*$", "Conditions"),
    ]

    for pattern, canonical_value in section_patterns:
        if re.search(pattern, t, re.IGNORECASE):
            return canonical_value

    return None


def extract_exposure_type_from_context_text(text: Optional[str]) -> Optional[str]:
    """
    Extracts exposure type from heading-like/context-like text.

    Important:
    We do NOT want table rows like:
    Flood | $11,000,000 | $100,000
    to overwrite the page/chapter exposure context.

    This function is therefore conservative.
    """
    if not text:
        return None

    t = clean_text(text)

    # Do not use obvious table/money lines as exposure context.
    if "$" in t or "|" in t:
        return None

    # Avoid very long paragraphs.
    if len(t) > 120:
        return None

    matches = []

    for exposure in KNOWN_EXPOSURE_TYPES:
        if re.search(rf"\b{re.escape(exposure)}\b", t, re.IGNORECASE):
            matches.append(exposure)

    # If multiple exposure words appear, this is likely not a clean context heading.
    if len(matches) != 1:
        return None

    exposure = matches[0]

    # Accept clean headings like "Flood" or "Flood Exposure".
    acceptable_patterns = [
        rf"^\s*{re.escape(exposure)}\s*$",
        rf"^\s*{re.escape(exposure)}\s+Exposure\s*$",
        rf"^\s*Exposure\s*:\s*{re.escape(exposure)}\s*$",
    ]

    for pattern in acceptable_patterns:
        if re.search(pattern, t, re.IGNORECASE):
            return exposure

    return None


# ============================================================
# Document Intelligence helper functions
# ============================================================

def get_span_text(result, span) -> str:
    """
    Extracts text from result.content using a span.
    """
    if not span:
        return ""

    content = getattr(result, "content", "") or ""
    offset = getattr(span, "offset", None)
    length = getattr(span, "length", None)

    if offset is None or length is None:
        return ""

    return clean_text(content[offset: offset + length])


def get_paragraph_text(result, paragraph) -> str:
    """
    Gets paragraph text.

    Prefer paragraph.content.
    Fall back to spans.
    """
    content = clean_text(getattr(paragraph, "content", "") or "")

    if content:
        return content

    spans = getattr(paragraph, "spans", None) or []
    parts = [get_span_text(result, span) for span in spans]

    return clean_text(" ".join(parts))


def get_paragraph_page_number(paragraph) -> Optional[int]:
    """
    Gets paragraph page number from bounding regions.
    """
    bounding_regions = getattr(paragraph, "bounding_regions", None) or []

    if not bounding_regions:
        return None

    return getattr(bounding_regions[0], "page_number", None)


def get_paragraph_offset(paragraph) -> int:
    """
    Gets the first span offset for reading order.
    """
    spans = getattr(paragraph, "spans", None) or []

    if not spans:
        return 0

    return getattr(spans[0], "offset", 0) or 0


def get_table_page_number(table) -> Optional[int]:
    """
    Gets table page number from bounding regions.
    """
    bounding_regions = getattr(table, "bounding_regions", None) or []

    if not bounding_regions:
        return None

    return getattr(bounding_regions[0], "page_number", None)


def get_table_offset(table) -> int:
    """
    Gets the first table span offset if available.
    This is useful for ordering/debugging.
    """
    spans = getattr(table, "spans", None) or []

    if not spans:
        return 0

    return getattr(spans[0], "offset", 0) or 0


def get_cell_text(cell) -> str:
    """
    Gets table cell text safely.
    """
    return clean_text(getattr(cell, "content", "") or "")


# ============================================================
# Azure AI Document Intelligence analysis
# ============================================================

def analyze_pdf(file_path: str):
    """
    Runs Azure AI Document Intelligence prebuilt-layout model.
    """
    print(f"Analyzing PDF with Document Intelligence: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find SOURCE_FILE: {file_path}")

    with open(file_path, "rb") as file:
        # For azure-ai-documentintelligence 1.x, body=file is the common pattern.
        # content_type helps the service understand the local file stream.
        poller = document_client.begin_analyze_document(
            "prebuilt-layout",
            body=file,
            content_type="application/pdf",
        )

    result = poller.result()

    page_count = len(getattr(result, "pages", None) or [])
    paragraph_count = len(getattr(result, "paragraphs", None) or [])
    table_count = len(getattr(result, "tables", None) or [])

    print("Analysis complete.")
    print(f"Pages detected: {page_count}")
    print(f"Paragraphs detected: {paragraph_count}")
    print(f"Tables detected: {table_count}")

    return result


# ============================================================
# Page context map
# ============================================================

def build_page_context_map(result) -> Dict[int, Dict[str, Any]]:
    """
    Builds a page-level context map:

    page_number -> latest known:
    - chapter_number
    - chapter_title
    - exposure_type
    - section_heading

    Special logic for your document:
    - Pages 1-36 are pure TOC and are ignored for context.
    - Page 37 is mixed and may contain the real CHAPTER 1 heading.
    - TOC-looking lines are skipped everywhere.
    - Context carries forward page by page.
    """
    page_context: Dict[int, Dict[str, Any]] = {}

    latest_context: Dict[str, Any] = {
        "chapter_number": None,
        "chapter_title": "",
        "exposure_type": "",
        "section_heading": "",
    }

    paragraphs = getattr(result, "paragraphs", None) or []

    paragraph_items: List[Tuple[int, int, str]] = []

    for paragraph in paragraphs:
        page_number = get_paragraph_page_number(paragraph)
        text = get_paragraph_text(result, paragraph)
        offset = get_paragraph_offset(paragraph)

        if page_number is None or not text:
            continue

        paragraph_items.append((page_number, offset, text))

    paragraph_items.sort(key=lambda item: (item[0], item[1]))

    for page_number, _, text in paragraph_items:
        # Pages 1-36 are pure TOC.
        if is_pure_toc_page(page_number):
            page_context[page_number] = {
                "chapter_number": None,
                "chapter_title": "",
                "exposure_type": "",
                "section_heading": "",
            }
            continue

        # Page 37 and later:
        # skip TOC-looking lines, but allow real chapter headings.
        if is_probable_toc_line(text):
            continue

        chapter_number = extract_chapter_number_from_real_heading(text)

        if chapter_number is not None:
            latest_context["chapter_number"] = chapter_number

            chapter_title = extract_chapter_title_from_real_heading(text)
            latest_context["chapter_title"] = chapter_title

            # New chapter means reset lower-level context.
            latest_context["exposure_type"] = ""
            latest_context["section_heading"] = ""

        section_heading = extract_section_heading_from_context_text(text)

        if section_heading:
            latest_context["section_heading"] = section_heading

        exposure_type = extract_exposure_type_from_context_text(text)

        if exposure_type:
            latest_context["exposure_type"] = exposure_type

        page_context[page_number] = dict(latest_context)

    # Carry context forward for every page.
    pages = getattr(result, "pages", None) or []
    max_page = len(pages)

    carry_context: Dict[str, Any] = {
        "chapter_number": None,
        "chapter_title": "",
        "exposure_type": "",
        "section_heading": "",
    }

    for page_number in range(1, max_page + 1):
        if is_pure_toc_page(page_number):
            page_context[page_number] = {
                "chapter_number": None,
                "chapter_title": "",
                "exposure_type": "",
                "section_heading": "",
            }
            continue

        if page_number in page_context:
            carry_context = dict(page_context[page_number])
        else:
            page_context[page_number] = dict(carry_context)

    print(f"Built page context for {len(page_context)} pages.")
    print(f"Pure TOC pages ignored for context: pages 1-{PURE_TOC_END_PAGE}")
    print(f"Mixed/content begins at page: {CONTENT_START_PAGE}")

    print("Context samples from beginning of real content:")
    sample_start = CONTENT_START_PAGE
    sample_end = min(max_page, CONTENT_START_PAGE + DEBUG_CONTEXT_PAGES - 1)

    for page_number in range(sample_start, sample_end + 1):
        print(f"Page {page_number} context: {page_context.get(page_number)}")

    print("Context map complete.")
    print("If output appears to pause after this, the script is probably building records or generating embeddings.")

    return page_context


# ============================================================
# Narrative records
# ============================================================

def build_narrative_records(
    result,
    source_file: str,
    page_context: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Builds one narrative record per paragraph.

    Narrative records are useful for:
    - Overview
    - Coverage explanations
    - Exclusions
    - Conditions
    - Underwriting considerations
    - Other non-table text

    This function does NOT create embeddings.
    Embeddings are added later in batches.
    """
    records: List[Dict[str, Any]] = []

    source_file_name = os.path.basename(source_file)
    source_file_id_prefix = normalize_for_id(source_file_name)

    paragraphs = getattr(result, "paragraphs", None) or []

    current_chapter_number: Optional[int] = None
    current_chapter_title = ""
    current_section_heading = ""
    current_exposure_type = ""

    paragraph_items = []

    for paragraph_index, paragraph in enumerate(paragraphs):
        page_number = get_paragraph_page_number(paragraph)
        offset = get_paragraph_offset(paragraph)
        text = get_paragraph_text(result, paragraph)

        if page_number is None or not text:
            continue

        paragraph_items.append((page_number, offset, paragraph_index, text))

    paragraph_items.sort(key=lambda item: (item[0], item[1]))

    for page_number, _, paragraph_index, text in paragraph_items:
        # Skip pure TOC narrative.
        if SKIP_TOC_NARRATIVE and is_pure_toc_page(page_number):
            continue

        # Skip TOC-looking lines on page 37 and later.
        if is_probable_toc_line(text):
            continue

        # Use real headings to update narrative context.
        detected_chapter_number = extract_chapter_number_from_real_heading(text)

        if detected_chapter_number is not None:
            current_chapter_number = detected_chapter_number
            current_chapter_title = extract_chapter_title_from_real_heading(text)
            current_section_heading = ""
            current_exposure_type = ""

        detected_section = extract_section_heading_from_context_text(text)

        if detected_section:
            current_section_heading = detected_section

        detected_exposure = extract_exposure_type_from_context_text(text)

        if detected_exposure:
            current_exposure_type = detected_exposure

        # If paragraph-level context is missing, fall back to page context.
        page_ctx = page_context.get(page_number, {})

        chapter_number = current_chapter_number
        if chapter_number is None:
            chapter_number = page_ctx.get("chapter_number")

        chapter_title = current_chapter_title or page_ctx.get("chapter_title", "")
        section_heading = current_section_heading or page_ctx.get("section_heading", "")
        exposure_type = current_exposure_type or page_ctx.get("exposure_type", "")

        record = {
            "id": make_safe_id(f"{source_file_id_prefix}_narrative_p{page_number}_para{paragraph_index}"),
            "source_file": source_file_name,
            "source_url": "",
            "page_number": page_number,
            "chapter_number": chapter_number,
            "policy_number": chapter_number,
            "chapter_title": chapter_title,
            "section_heading": section_heading,
            "record_type": "narrative",
            "exposure_type": exposure_type,
            "coverage_type": "",
            "coverage_type_normalized": "",
            "limit_amount_text": "",
            "limit_amount_number": None,
            "deductible_amount_text": "",
            "deductible_amount_number": None,
            "row_index": None,
            "answer_priority": get_answer_priority("narrative"),
            "table_markdown": "",
            "content": text,
            # Filled later by add_embeddings_to_records().
            "content_vector": [],
        }

        records.append(record)

        if len(records) % 100 == 0:
            print(f"Built {len(records)} narrative records so far...")

    print(f"Built {len(records)} narrative records.")
    return records


# ============================================================
# Table helpers
# ============================================================

def table_to_matrix(table) -> List[List[str]]:
    """
    Converts a Document Intelligence table into a row/column matrix.

    This preserves row boundaries by using row_index and column_index.
    """
    row_count = getattr(table, "row_count", 0) or 0
    column_count = getattr(table, "column_count", 0) or 0

    matrix = [["" for _ in range(column_count)] for _ in range(row_count)]

    cells = getattr(table, "cells", None) or []

    for cell in cells:
        row_index = getattr(cell, "row_index", None)
        column_index = getattr(cell, "column_index", None)

        if row_index is None or column_index is None:
            continue

        if row_index < 0 or column_index < 0:
            continue

        if row_index >= row_count or column_index >= column_count:
            continue

        matrix[row_index][column_index] = get_cell_text(cell)

    return matrix


def table_matrix_to_markdown(matrix: List[List[str]]) -> str:
    """
    Builds markdown representation for a table block.
    """
    if not matrix:
        return ""

    lines = []

    header = matrix[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")

    for row in matrix[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def normalize_header_cell(value: str) -> str:
    """
    Normalizes table header text for matching.
    """
    text = normalize_html_entities(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return clean_text(text)


def find_header_indexes(header_row: List[str]) -> Optional[Dict[str, int]]:
    """
    Identifies Coverage, Limit, and Deductible columns.

    Returns:
    {
        "coverage": 0,
        "limit": 1,
        "deductible": 2
    }

    Returns None if this table does not match the target schema.
    """
    normalized = [normalize_header_cell(cell) for cell in header_row]

    coverage_idx = None
    limit_idx = None
    deductible_idx = None

    for index, value in enumerate(normalized):
        if value in ["coverage", "coverage type"]:
            coverage_idx = index

        if value in ["limit", "limits", "policy limit", "coverage limit"]:
            limit_idx = index

        if value in ["deductible", "deductibles"]:
            deductible_idx = index

    if coverage_idx is None or limit_idx is None or deductible_idx is None:
        return None

    return {
        "coverage": coverage_idx,
        "limit": limit_idx,
        "deductible": deductible_idx,
    }


# ============================================================
# Table records
# ============================================================

def build_table_records(
    result,
    source_file: str,
    page_context: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Builds:
    1. table_block records:
       - one per Coverage | Limit | Deductible table
       - stores full table markdown

    2. table_row records:
       - one per physical table row
       - preserves row boundaries
       - extracts Coverage, Limit, Deductible fields
       - inherits chapter/page context

    This function does NOT create embeddings.
    Embeddings are added later in batches.
    """
    records: List[Dict[str, Any]] = []

    source_file_name = os.path.basename(source_file)
    source_file_id_prefix = normalize_for_id(source_file_name)

    tables = getattr(result, "tables", None) or []

    print(f"Processing {len(tables)} tables...")

    for table_index, table in enumerate(tables):
        if table_index % 25 == 0:
            print(f"Processing table {table_index + 1}/{len(tables)}...")

        page_number = get_table_page_number(table)

        # Skip pure TOC pages.
        if is_pure_toc_page(page_number):
            continue

        matrix = table_to_matrix(table)

        if not matrix or len(matrix) < 2:
            continue

        header_indexes = find_header_indexes(matrix[0])

        # Skip non-target tables.
        if header_indexes is None:
            continue

        context = page_context.get(page_number, {}) if page_number is not None else {}

        table_chapter_number = context.get("chapter_number")
        table_chapter_title = context.get("chapter_title", "")
        table_exposure_type = context.get("exposure_type", "")
        table_section_heading = context.get("section_heading", "")

        # Since this table schema is specifically Coverage | Limit | Deductible,
        # the safest section fallback is Limits & Deductibles.
        if not table_section_heading:
            table_section_heading = "Limits & Deductibles"

        table_markdown = table_matrix_to_markdown(matrix)

        table_block_content = (
            f"{table_chapter_title}\n"
            f"Section: {table_section_heading}\n"
            f"Exposure: {table_exposure_type}\n"
            f"Page: {page_number}\n\n"
            f"{table_markdown}"
        ).strip()

        table_block_record = {
            "id": make_safe_id(f"{source_file_id_prefix}_table_block_p{page_number}_t{table_index}"),
            "source_file": source_file_name,
            "source_url": "",
            "page_number": page_number,
            "chapter_number": table_chapter_number,
            "policy_number": table_chapter_number,
            "chapter_title": table_chapter_title,
            "section_heading": table_section_heading,
            "record_type": "table_block",
            "exposure_type": table_exposure_type,
            "coverage_type": "",
            "coverage_type_normalized": "",
            "limit_amount_text": "",
            "limit_amount_number": None,
            "deductible_amount_text": "",
            "deductible_amount_number": None,
            "row_index": None,
            "answer_priority": get_answer_priority("table_block"),
            "table_markdown": table_markdown,
            "content": table_block_content,
            # Filled later by add_embeddings_to_records().
            "content_vector": [],
        }

        records.append(table_block_record)

        for row_index, row in enumerate(matrix[1:], start=1):
            coverage_col = header_indexes["coverage"]
            limit_col = header_indexes["limit"]
            deductible_col = header_indexes["deductible"]

            coverage_text = clean_text(row[coverage_col]) if coverage_col < len(row) else ""
            limit_text = clean_text(row[limit_col]) if limit_col < len(row) else ""
            deductible_text = clean_text(row[deductible_col]) if deductible_col < len(row) else ""

            # Skip completely empty rows.
            if not coverage_text and not limit_text and not deductible_text:
                continue

            limit_number = parse_money_to_number(limit_text)
            deductible_number = parse_money_to_number(deductible_text)

            row_content = (
                f"{table_chapter_title}\n"
                f"Section: {table_section_heading}\n"
                f"Exposure: {table_exposure_type}\n"
                f"Page: {page_number}\n"
                f"Table row {row_index}: "
                f"Coverage: {coverage_text} | "
                f"Limit: {limit_text} | "
                f"Deductible: {deductible_text}"
            ).strip()

            table_row_record = {
                "id": make_safe_id(f"{source_file_id_prefix}_table_row_p{page_number}_t{table_index}_r{row_index}"),
                "source_file": source_file_name,
                "source_url": "",
                "page_number": page_number,
                "chapter_number": table_chapter_number,
                "policy_number": table_chapter_number,
                "chapter_title": table_chapter_title,
                "section_heading": table_section_heading,
                "record_type": "table_row",
                "exposure_type": table_exposure_type,
                "coverage_type": coverage_text,
                "coverage_type_normalized": normalize_coverage_type(coverage_text),
                "limit_amount_text": limit_text,
                "limit_amount_number": limit_number,
                "deductible_amount_text": deductible_text,
                "deductible_amount_number": deductible_number,
                "row_index": row_index,
                "answer_priority": get_answer_priority("table_row"),
                "table_markdown": "",
                "content": row_content,
                # Filled later by add_embeddings_to_records().
                "content_vector": [],
            }

            records.append(table_row_record)

    table_block_count = sum(1 for record in records if record["record_type"] == "table_block")
    table_row_count = sum(1 for record in records if record["record_type"] == "table_row")

    print(f"Built {table_block_count} table block records.")
    print(f"Built {table_row_count} table row records.")
    print(f"Built {len(records)} total table records.")

    return records


# ============================================================
# Local audit outputs
# ============================================================

def write_prepared_records_no_vectors(records: List[Dict[str, Any]]) -> None:
    """
    Writes all prepared records before embeddings, excluding content_vector.

    Output:
    prepared_records_no_vectors.jsonl
    """
    output_path = "prepared_records_no_vectors.jsonl"

    with open(output_path, "w", encoding="utf-8") as output_file:
        for record in records:
            record_without_vector = {
                key: value
                for key, value in record.items()
                if key != "content_vector"
            }
            output_file.write(json.dumps(record_without_vector, ensure_ascii=False) + "\n")

    print(f"Wrote audit file: {output_path}")


def write_table_rows_by_chapter(records: List[Dict[str, Any]]) -> None:
    """
    Writes a human-readable audit of table rows grouped by chapter/policy.

    Output:
    table_rows_by_chapter.txt
    """
    output_path = "table_rows_by_chapter.txt"

    table_rows = [
        record
        for record in records
        if record.get("record_type") == "table_row"
    ]

    table_rows.sort(
        key=lambda record: (
            record.get("policy_number") or record.get("chapter_number") or 0,
            record.get("page_number") or 0,
            record.get("row_index") or 0,
        )
    )

    sentinel = object()
    current_policy_number = sentinel

    with open(output_path, "w", encoding="utf-8") as output_file:
        for row in table_rows:
            policy_number = row.get("policy_number") or row.get("chapter_number")

            if policy_number != current_policy_number:
                if current_policy_number is not sentinel:
                    output_file.write("\n")
                output_file.write(f"Chapter/Policy {policy_number}\n")
                current_policy_number = policy_number

            output_file.write(
                f"- Page {row.get('page_number')} "
                f"| Row {row.get('row_index')} "
                f"| Coverage {row.get('coverage_type')} "
                f"| Normalized {row.get('coverage_type_normalized')} "
                f"| Limit {row.get('limit_amount_text')} "
                f"| Deductible {row.get('deductible_amount_text')}\n"
            )

    print(f"Wrote audit file: {output_path}")


# ============================================================
# Embeddings
# ============================================================

def add_embeddings_to_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Adds content_vector to each record in batches.

    This avoids making one embedding request per record, which can make
    a 2,000-page PDF look stuck.
    """
    if not records:
        print("No records to embed.")
        return records

    total = len(records)

    print(f"Generating embeddings for {total} records...")
    print(f"Embedding batch size: {EMBEDDING_BATCH_SIZE}")

    for start in range(0, total, EMBEDDING_BATCH_SIZE):
        end = min(start + EMBEDDING_BATCH_SIZE, total)
        batch = records[start:end]

        inputs = []

        for record in batch:
            content = clean_text(record.get("content", ""))

            if not content:
                content = "empty"

            inputs.append(content)

        response = openai_client.embeddings.create(
            model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            input=inputs,
        )

        # OpenAI-compatible embeddings return data items with index.
        vectors_by_index: Dict[int, List[float]] = {}

        for item in response.data:
            item_index = getattr(item, "index", None)

            if item_index is None:
                # Fallback if index is not present.
                item_index = len(vectors_by_index)

            vectors_by_index[item_index] = item.embedding

        for local_index, record in enumerate(batch):
            vector = vectors_by_index.get(local_index)

            if vector is None:
                raise ValueError(
                    f"Missing embedding vector for record at batch local index {local_index}"
                )

            record["content_vector"] = vector

        print(f"Embedded records {start + 1}-{end} of {total}")

    print("Embedding generation complete.")

    return records


# ============================================================
# Upload to Azure AI Search
# ============================================================

def upload_records(records: List[Dict[str, Any]]) -> None:
    """
    Uploads records to Azure AI Search in batches.
    """
    if not records:
        print("No records to upload.")
        return

    print(f"Uploading {len(records)} records to Azure AI Search...")

    for start in range(0, len(records), SEARCH_UPLOAD_BATCH_SIZE):
        end = min(start + SEARCH_UPLOAD_BATCH_SIZE, len(records))
        batch = records[start:end]

        results = search_client.upload_documents(documents=batch)

        succeeded = sum(1 for result in results if result.succeeded)
        failed = len(batch) - succeeded

        print(
            f"Uploaded batch {(start // SEARCH_UPLOAD_BATCH_SIZE) + 1}: "
            f"{succeeded}/{len(batch)} succeeded"
        )

        if failed:
            print(f"WARNING: {failed} documents failed in this batch.")
            for result in results:
                if not result.succeeded:
                    print(result)

    print("Upload complete.")


# ============================================================
# Main
# ============================================================

def main() -> None:
    result = analyze_pdf(SOURCE_FILE)

    page_context = build_page_context_map(result)

    narrative_records = build_narrative_records(
        result=result,
        source_file=SOURCE_FILE,
        page_context=page_context,
    )

    table_records = build_table_records(
        result=result,
        source_file=SOURCE_FILE,
        page_context=page_context,
    )

    records = narrative_records + table_records

    print(f"Total records prepared before embeddings: {len(records)}")

    write_prepared_records_no_vectors(records)
    write_table_rows_by_chapter(records)

    records = add_embeddings_to_records(records)

    print(f"Total records prepared for upload: {len(records)}")

    upload_records(records)


if __name__ == "__main__":
    main()