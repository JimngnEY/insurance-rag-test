# Insurance RAG Test

This repository contains a prototype Retrieval-Augmented Generation (RAG) pipeline for querying a large insurance underwriting policy PDF. The system uses Azure Document Intelligence to extract PDF layout, paragraphs, and tables; Azure AI Foundry embeddings to vectorize records; and Azure AI Search to retrieve policy-specific evidence. Structured insurance table questions are answered deterministically from retrieved Search rows, while narrative questions use an LLM for grounded summary synthesis.

Repository: [insurance-rag-test](https://github.com/JimngnEY/insurance-rag-test)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Source Document Structure](#source-document-structure)
4. [Architecture](#architecture)
5. [Tech Stack](#tech-stack)
6. [Repository Structure](#repository-structure)
7. [Environment Variables](#environment-variables)
8. [Azure Resources](#azure-resources)
9. [Azure AI Search Index Design](#azure-ai-search-index-design)
10. [v2 Index Improvements](#v2-index-improvements)
11. [Ingestion Pipeline](#ingestion-pipeline)
12. [PDF Extraction Strategy](#pdf-extraction-strategy)
13. [Table Extraction and Calculation Strategy](#table-extraction-and-calculation-strategy)
14. [Chunking Strategy](#chunking-strategy)
15. [Page Split and Page Overlap Strategy](#page-split-and-page-overlap-strategy)
16. [Embeddings](#embeddings)
17. [Indexer / Ingestion Record Design](#indexer--ingestion-record-design)
18. [Query Pipeline](#query-pipeline)
19. [Search Types Used](#search-types-used)
20. [Efficient Querying and Weighting Strategy](#efficient-querying-and-weighting-strategy)
21. [Deterministic Table Answers](#deterministic-table-answers)
22. [Narrative RAG Answers](#narrative-rag-answers)
23. [Validation](#validation)
24. [Issues Encountered and Fixes](#issues-encountered-and-fixes)
25. [Lessons Learned](#lessons-learned)
26. [Security Notes](#security-notes)
27. [Current Status](#current-status)
28. [Future Improvements](#future-improvements)
29. [Useful Commands](#useful-commands)
30. [Demo Plan](#demo-plan)
31. [Glossary](#glossary)

---

## Project Overview

The goal of this project is to build a reliable RAG system for an insurance underwriting PDF. The document contains many repeated policy chapters and recurring insurance tables. The most important recurring table schema is:

```text
Coverage | Limit | Deductible
```

The project is not just a generic "chat with a PDF" demo. The main goal is to retrieve exact, source-grounded insurance facts such as limits, deductibles, coverage rows, chapter/policy context, and page numbers.

Example questions supported by the system:

```text
What are the Flood limits and deductibles for policy 10?
List all Cyber coverage rows in policy 3.
Compare Fire deductibles across policies 1, 5, and 10.
Which coverage type has the largest limit in policy 7?
Summarize underwriting considerations for Flood exposure.
Extract all Coverage, Limit, Deductible rows from Chapter 1.
```

The most important design rule is:

> The system should not infer values that are not explicitly present in retrieved chunks or table rows.

For structured table questions, the system retrieves exact table rows and formats the answer in Python instead of asking the LLM to reason over the rows. This reduces hallucination and avoids the LLM incorrectly summarizing structured data.

---

## Problem Statement

Insurance underwriting PDFs can be difficult to query reliably because they often contain:

- Long repeated sections.
- Similar wording across many policies.
- Large tables with important numeric values.
- Repeated coverage types such as Fire, Flood, Cyber, Liability, Earthquake, and Windstorm.
- Dollar values that must be preserved exactly.
- A table of contents that can pollute chapter detection.
- Policy-specific facts that must not be mixed across chapters.

A naive chunking approach can fail because it may:

- Split a table row across chunks.
- Lose page or chapter metadata.
- Merge facts from different policies.
- Retrieve a broad narrative chunk when the user needs a specific table row.
- Let the LLM infer missing values or collapse multiple rows into one answer.

This project solves those issues by separating narrative text, full table blocks, and individual table rows into different indexed record types.

---

## Source Document Structure

The source document is an insurance underwriting policy PDF.

The full target document is approximately:

```text
2,000 pages
~300 chapters/policies
```

The trial PDF used during development went up to approximately chapter 6.

The document has repeated chapter headings like:

```text
CHAPTER N: UNDERWRITING POLICY
```

Examples:

```text
CHAPTER 1: UNDERWRITING POLICY
CHAPTER 6: UNDERWRITING POLICY
CHAPTER 30: UNDERWRITING POLICY
```

Each chapter commonly contains repeated sections:

```text
Overview
Coverage
Exclusions
Limits & Deductibles
Conditions
```

The most important recurring tables use this schema:

```text
Coverage | Limit | Deductible
```

Example row shape:

```text
Flood | $11,483,442 | $140,539
Cyber | $5,500,000 | $75,000
Fire  | $16,679,007 | $10,817
```

The system preserves both text and numeric versions of money fields:

```text
limit_amount_text
limit_amount_number
deductible_amount_text
deductible_amount_number
```

This makes it possible to answer both exact display questions and numeric ranking questions such as "Which coverage type has the largest limit?"

---

## Architecture

The project has two major phases:

1. Ingestion
2. Querying

### Ingestion Architecture

```text
+-----------------------------+
| Insurance PDF               |
| insurance_test_50_pages.pdf |
+--------------+--------------+
               |
               v
+-----------------------------+
| Azure Document Intelligence |
| prebuilt-layout             |
| paragraphs + tables + pages |
+--------------+--------------+
               |
               v
+-----------------------------+
| Python Ingestion Pipeline   |
| - page context map          |
| - narrative records         |
| - table block records       |
| - table row records         |
| - money parsing             |
| - metadata enrichment       |
+--------------+--------------+
               |
               v
+-----------------------------+
| Azure AI Foundry Embeddings |
| text-embedding-3-small      |
| 1536-dimensional vectors    |
+--------------+--------------+
               |
               v
+-----------------------------+
| Azure AI Search             |
| insurance-policy-index-v2   |
| keyword + filters + vectors |
+--------------+--------------+
               |
               v
+-----------------------------+
| Query Layer                 |
| deterministic table answers |
| narrative RAG summaries     |
+-----------------------------+
```

### Query Architecture

```text
User question
    |
    v
Question classifier
    |
    +--> structured table question
    |       |
    |       v
    |   Azure AI Search filters
    |       |
    |       v
    |   Python deterministic formatter
    |
    +--> narrative summary question
            |
            v
        hybrid/vector retrieval
            |
            v
        Foundry chat model synthesis
```

---

## Tech Stack

- Azure AI Foundry
- Azure Document Intelligence
- Azure AI Search
- Azure Blob Storage
- Python
- OpenAI Python SDK
- Azure Search Documents SDK
- `python-dotenv`
- `text-embedding-3-small`
- `gpt-oss-120b`

Python dependencies:

```txt
azure-ai-documentintelligence
azure-search-documents
openai
python-dotenv
```

---

## Repository Structure

The project started with this structure:

```text
insurance-rag-ingestion/
├── .env
├── ingest_insurance_pdf.py
├── query_insurance_policy.py
├── test_embedding.py
├── test_chat.py
├── delete_all_docs.py
├── requirements.txt
└── insurance_test_50_pages.pdf
```

Later v2 files were added:

```text
insurance-rag-ingestion/
├── .env
├── create_index_v2.py
├── ingest_insurance_pdf_v2.py
├── query_insurance_policy.py
├── test_queries.py
├── demo_queries.py
├── validate_v2_counts.py
├── delete_all_docs.py
├── requirements.txt
├── prepared_records_no_vectors.jsonl
├── table_rows_by_chapter.txt
└── insurance_test_50_pages.pdf
```

Recommended note: `.env`, real PDFs, and generated audit files may need to be excluded from source control depending on sensitivity and repository size.

---

## Environment Variables

Create a `.env` file like this:

```env
AZURE_SEARCH_ENDPOINT=<azure-ai-search-endpoint>
AZURE_SEARCH_ADMIN_KEY=<azure-ai-search-admin-key>
AZURE_SEARCH_INDEX_NAME=insurance-policy-index-v2

AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=<document-intelligence-endpoint>
AZURE_DOCUMENT_INTELLIGENCE_KEY=<document-intelligence-key>

AZURE_OPENAI_ENDPOINT=<foundry-base-endpoint>/openai/v1
AZURE_OPENAI_KEY=<foundry-key>
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-oss-120b

SOURCE_FILE=<pdf-file-name>
```

Important endpoint lesson:

```text
<foundry-base-endpoint>/api/projects/proj-default
```

is not the endpoint used by the OpenAI-compatible SDK calls.

The working OpenAI-compatible endpoint shape is:

```text
<foundry-base-endpoint>/openai/v1
```

Working SDK client pattern:

```python
from openai import OpenAI

client = OpenAI(
    base_url=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
)
```

---

## Azure Resources

Resources used during development:

```text
Azure AI Foundry project
Azure Document Intelligence resource
Azure Storage account
Blob container: insurance-policies
Azure AI Search service
Azure AI Search index
```

Known names from the prototype:

```text
Azure AI Search service: srch-insurance-rag-dev
Original index: insurance-policy-index
v2 index: insurance-policy-index-v2
Embedding deployment: text-embedding-3-small
Chat deployment: gpt-oss-120b
```

### Document Intelligence Tier Issue

Document Intelligence initially used the F0 Free tier. During testing, only pages 1 and 2 were analyzed. Switching to S0 Standard fixed this and allowed more complete PDF analysis.

### Azure AI Search Quota Issue

Full ingestion later hit an Azure AI Search storage quota error:

```text
Storage quota has been exceeded for this service. You must either delete documents first, or use a higher SKU for additional quota.
```

The practical fix was to create or use another Azure AI Search service with enough available capacity, recreate the v2 index, update the Search endpoint/key in `.env`, and re-upload.

---

## Azure AI Search Index Design

The original v1 index was:

```text
insurance-policy-index
```

Core fields:

```text
id
source_file
source_url
page_number
chapter_number
chapter_title
section_heading
record_type
exposure_type
coverage_type
limit_amount_text
limit_amount_number
deductible_amount_text
deductible_amount_number
row_index
table_markdown
content
content_vector
```

Vector settings:

```text
content_vector dimensions: 1536
algorithm: HNSW
metric: cosine
```

Semantic configuration:

```text
title field: chapter_title
content fields: content, table_markdown
keyword fields: coverage_type, exposure_type, section_heading
```

### Why these fields exist

| Field | Why it exists |
|---|---|
| `id` | Unique Azure AI Search document key. |
| `source_file` | Lets answers cite which PDF/file produced the result. |
| `source_url` | Reserved for linking back to blob/source location. |
| `page_number` | Allows page-level citation and validation. |
| `chapter_number` | Allows policy/chapter-specific filtering. |
| `chapter_title` | Human-readable chapter heading and semantic title. |
| `section_heading` | Helps identify whether content came from Overview, Coverage, Exclusions, Limits & Deductibles, or Conditions. |
| `record_type` | Separates narrative chunks, table blocks, and table rows. |
| `exposure_type` | Captures insurance exposure context where detectable. |
| `coverage_type` | Raw coverage value extracted from a table row. |
| `limit_amount_text` | Exact original limit value for display. |
| `limit_amount_number` | Numeric limit value for sorting and comparison. |
| `deductible_amount_text` | Exact original deductible value for display. |
| `deductible_amount_number` | Numeric deductible value for sorting and comparison. |
| `row_index` | Helps preserve table row order. |
| `table_markdown` | Stores the full table for table-block context. |
| `content` | Main searchable text body. |
| `content_vector` | Embedding vector for semantic/vector retrieval. |

### Redundant or partially overlapping fields

Some fields intentionally overlap:

- `chapter_number` and `policy_number` in v2 represent similar information.
- `coverage_type` and `coverage_type_normalized` in v2 store raw and normalized coverage values.
- `content` may include values also stored in structured fields such as `limit_amount_text` and `deductible_amount_text`.
- `table_markdown` may repeat row data already present in individual `table_row` records.

This redundancy is intentional because different query types need different access patterns:

- Exact filters need structured fields.
- Semantic retrieval needs searchable text.
- Citations and debugging need raw values.
- Table comparisons need numeric fields.
- Full table context needs `table_markdown`.

---

## v2 Index Improvements

A v2 index was created:

```text
insurance-policy-index-v2
```

v2 added these fields:

```text
policy_number
coverage_type_normalized
answer_priority
```

| Field | Purpose |
|---|---|
| `policy_number` | Business-facing alias for `chapter_number`. Users ask about policy numbers, while the document uses chapters. |
| `coverage_type_normalized` | Lowercase normalized coverage value for exact filtering. Example: `Fire` becomes `fire`. |
| `answer_priority` | Numeric priority indicating how useful a record is for answering. |

Answer priority values:

| Record type | Priority | Meaning |
|---|---:|---|
| `table_row` | 100 | Highest priority for exact table answers. |
| `table_block` | 50 | Useful for whole-table context and comparison. |
| `narrative` | 10 | Useful for explanatory/narrative answers. |

These fields improved retrieval reliability because the query layer can filter directly on the fields that matter most.

---

## Ingestion Pipeline

Run ingestion with:

```bash
python ingest_insurance_pdf_v2.py
```

The ingestion script performs these steps:

1. Load environment variables.
2. Analyze the PDF with Azure Document Intelligence `prebuilt-layout`.
3. Build a page-level context map.
4. Extract narrative paragraph records.
5. Extract table block records.
6. Extract individual table row records.
7. Add v2 metadata fields:
   - `policy_number`
   - `coverage_type_normalized`
   - `answer_priority`
8. Write local audit files.
9. Generate embeddings in batches.
10. Upload records to Azure AI Search.

Earlier successful ingestion output looked like:

```text
Analyzing PDF with Document Intelligence: insurance_test.pdf
Analysis complete.
Built 106 narrative records.
Built 144 table records.
Total records prepared: 250
Uploading 250 records to Azure AI Search...
Uploaded batch 1: 100/100 succeeded
Uploaded batch 2: 100/100 succeeded
Uploaded batch 3: 50/50 succeeded
Upload complete.
```

The final v2/full-document state reached:

```text
Upload complete.
```

---

## PDF Extraction Strategy

Azure Document Intelligence extracts layout data from the PDF, including paragraphs, tables, page numbers, and bounding-region metadata.

The ingestion script then converts this raw extraction into three logical record types:

```text
narrative
table_block
table_row
```

### Page Context Map

Document Intelligence returns paragraphs and tables separately. A table may not contain the chapter heading directly, so table records need to inherit context from nearby headings.

The ingestion script builds a page context map:

```text
page_number -> chapter_number, chapter_title, exposure_type, section_heading
```

This lets table rows inherit the correct policy/chapter context.

### TOC Handling

A major document-specific issue was the table of contents:

```text
Pages 1-36: pure table of contents
Page 37: mixed page containing TOC content and the real CHAPTER 1 heading
```

The ingestion script handles this by:

```text
Ignoring pages 1-36 for body context.
Treating page 37 as mixed/content.
Skipping TOC-looking lines.
Allowing clean real chapter headings.
Carrying chapter context forward across pages.
```

A successful validation line was:

```text
Page 37 context: {'chapter_number': 1, 'chapter_title': 'CHAPTER 1: UNDERWRITING POLICY', 'exposure_type': '', 'section_heading': ''}
```

The blank `exposure_type` and `section_heading` at the exact chapter heading are expected.

---

## Table Extraction and Calculation Strategy

The most important structured data comes from tables with this schema:

```text
Coverage | Limit | Deductible
```

The extraction logic identifies target tables by detecting headers such as:

```text
Coverage
Coverage Type
Limit
Limits
Policy Limit
Coverage Limit
Deductible
Deductibles
```

For each target table, the pipeline creates:

1. One `table_block` record for the full table.
2. One `table_row` record for each physical row.

### Why each row becomes its own record

A table row is an atomic insurance fact. For example:

```text
Flood | $11,483,442 | $140,539
```

If this row is merged with other rows or split across chunks, retrieval can become ambiguous. By indexing one row at a time, the query layer can return exact rows for exact questions.

### Money parsing

Money values are stored in both text and numeric forms:

```text
$11,443,439 -> limit_amount_text = "$11,443,439"
$11,443,439 -> limit_amount_number = 11443439.0
```

Examples:

```text
"$11,443,439" -> 11443439.0
"$48,233" -> 48233.0
"N/A" -> None
"" -> None
```

The parser does not infer missing values. If no explicit numeric value exists in the PDF cell, the numeric field remains null.

### Why numeric fields matter

Text fields are useful for display and citation. Numeric fields are necessary for operations such as:

```text
Sort limits descending.
Find largest limit in a policy.
Compare deductibles across policies.
Filter rows with numeric limits.
```

Example largest-limit retrieval:

```text
record_type eq 'table_row'
and policy_number eq 6
and limit_amount_number ne null
```

with:

```python
order_by=["limit_amount_number desc"]
```

---

## Chunking Strategy

The pipeline uses different chunking strategies for different content types.

### Narrative chunks

Recommended narrative settings:

```text
Chunk size: approximately 600-900 tokens
Overlap: approximately 80-150 tokens
Do not cross chapter boundaries
Prefer section boundaries
```

Why:

- Narrative underwriting text often spans multiple paragraphs.
- A small overlap helps preserve context across boundaries.
- Chapter boundaries must not be crossed because each policy/chapter has distinct facts.
- Section boundaries improve retrieval because questions often target a section like Coverage or Exclusions.

### Table row chunks

Recommended table row settings:

```text
Chunk size: 1 physical table row
Overlap: 0
```

Why:

- Each row is an atomic fact.
- Overlap can duplicate values.
- Duplicate row text can make the model or retrieval layer think a row appears multiple times.
- Exact table answers should list the exact retrieved rows.

### Table block chunks

Recommended table block settings:

```text
Chunk size: 1 full table
Overlap: 0
```

Why:

- Full tables are useful for comparison questions.
- They preserve row relationships within the same table.
- They help when a query asks for all coverages in a policy.

### Why the best chunking strategy was split by record type

The best chunking strategy was not one global chunk size. Instead, the system improved when each content type was handled differently:

- Narrative text needs moderate chunks with overlap.
- Table rows need atomic no-overlap chunks.
- Full tables need block-level records for broader context.

This design gives both precision and context.

---

## Page Split and Page Overlap Strategy

The system always preserves `page_number` metadata.

Page-level splitting matters because insurance questions often need citations back to a specific page. However, a page is not always the best chunk boundary by itself.

### Narrative page handling

For narrative text:

```text
Use small overlap if content continues across page boundaries.
Preserve page_number.
Avoid crossing chapter boundaries.
Prefer section boundaries.
```

Recommended overlap:

```text
1-3 sentences or approximately 80-150 tokens
```

### Table page handling

For tables:

```text
Do not split physical table rows.
Use 0 overlap.
Preserve page_number.
```

If a table spans pages, the pipeline should preserve row-level page metadata and avoid merging unrelated rows.

### Why page split configuration is important

Page split and overlap settings affect:

- Citation accuracy.
- Retrieval precision.
- Whether facts from different policies are mixed.
- Whether table rows are duplicated.
- Whether narrative summaries have enough context.

For this project, preserving page metadata was more important than treating pages as the only chunk unit.

---

## Embeddings

The embedding deployment is:

```text
text-embedding-3-small
```

Embedding vector length:

```text
1536
```

The Azure AI Search vector field is configured for:

```text
1536 dimensions
```

A successful embedding test returned:

```text
Embedding generated successfully.
Vector length: 1536
First 5 numbers: [0.02447509765625, 0.045806884765625, 0.052520751953125, 0.03277587890625, -0.028564453125]
```

Embeddings are generated in batches in v2. This reduced overhead compared with one embedding request per record.

---

## Indexer / Ingestion Record Design

This project mainly uses a custom Python ingestion pipeline rather than relying on an Azure AI Search built-in indexer for the core PDF-to-record transformation.

In this README, "indexer" refers to the indexing process that prepares records and uploads them into Azure AI Search.

The ingestion/indexing process does the following:

```text
Reads PDF extraction output.
Builds page/chapter context.
Creates narrative records.
Creates full table block records.
Creates individual table row records.
Parses money fields.
Normalizes coverage type.
Assigns answer priority.
Generates embeddings.
Uploads documents into Azure AI Search.
```

### Record types

| Record type | Purpose | Priority |
|---|---|---:|
| `narrative` | Stores explanatory policy text. | 10 |
| `table_block` | Stores full markdown table context. | 50 |
| `table_row` | Stores one exact table row. | 100 |

### Why records are kept this way

The index separates data by retrieval need:

- `table_row` is used for exact limits, deductibles, and comparison answers.
- `table_block` is used when the entire table context matters.
- `narrative` is used for explanatory summary questions.

This prevents a single generic chunk from trying to serve all purposes.

### Stable IDs

Originally, records used UUID-based IDs. This caused duplicates when ingestion was rerun.

v2 introduced stable IDs based on fields like:

```text
source file
page number
paragraph index
table index
row index
```

Example stable ID shape:

```text
insurance_test_50_pages_pdf_table_row_p47_t12_r3
```

Stable IDs make reruns repeatable because the same logical record gets the same ID.

---

## Query Pipeline

Run the interactive query tool:

```bash
python query_insurance_policy.py
```

The query script performs:

```text
question classification
policy number extraction
coverage type extraction
Azure AI Search retrieval
deterministic table answer formatting
LLM narrative answer synthesis
```

Supported question types:

| Type | Example | Answer method |
|---|---|---|
| `coverage_in_policy` | What are the Flood limits and deductibles for policy 6? | Deterministic Python |
| `compare_coverage` | Compare Fire deductibles across policies 1, 5, and 6. | Deterministic Python |
| `largest_limit` | Which coverage type has the largest limit in policy 6? | Deterministic Python |
| `narrative_summary` | Summarize underwriting considerations for Flood exposure. | LLM synthesis |

### Classification rules

The classifier uses rules like:

```text
largest/highest/maximum/biggest + limit -> largest_limit
compare + deductible/limit -> compare_coverage
list all/show all/coverage rows -> coverage_in_policy
limit + deductible + policy + coverage -> coverage_in_policy
deductible + policy + coverage -> coverage_in_policy
summarize/underwriting considerations/explain -> narrative_summary
```

---

## Search Types Used

The system uses different search modes depending on the question.

### Keyword search

Keyword search is useful for exact terms:

```text
Policy 10
CHAPTER 30
Flood
Cyber
$140,539
```

### Filtered structured search

Exact table questions use filters over structured fields:

```text
record_type eq 'table_row'
and answer_priority eq 100
and policy_number eq 6
and coverage_type_normalized eq 'flood'
```

This is the most reliable retrieval mode for table facts.

### Vector search

Vector search is useful for semantic similarity questions, such as:

```text
underwriting considerations
regional exposure
historical claims
portfolio risk balancing
```

Vector search uses `content_vector` embeddings.

### Hybrid search

Hybrid search combines keyword matching and vector similarity. It is useful when a question includes both exact terms and semantic intent.

Example:

```text
Summarize underwriting considerations for Flood exposure.
```

This contains an exact term (`Flood`) and a semantic intent (`underwriting considerations`).

### Semantic ranking

Semantic ranking can rerank initially retrieved results based on content fields and keyword fields. The index semantic configuration prioritizes:

```text
chapter_title
content
table_markdown
coverage_type
exposure_type
section_heading
```

### RAG

RAG stands for Retrieval-Augmented Generation. In this project:

1. The query layer retrieves relevant records from Azure AI Search.
2. The retrieved evidence is passed to the LLM only for narrative questions.
3. The LLM is instructed to answer only from retrieved evidence.
4. Exact table questions bypass the LLM and use deterministic formatting.

---

## Efficient Querying and Weighting Strategy

The query pipeline is optimized by routing questions to the cheapest and most precise retrieval method.

### Efficiency choices

1. **Use filters for table questions**  
   Table questions do not need broad semantic search. They need exact records.

2. **Use normalized fields**  
   `coverage_type_normalized` avoids missing rows due to raw text variants.

3. **Use numeric fields for numeric operations**  
   `limit_amount_number` and `deductible_amount_number` allow sorting and comparison.

4. **Use `answer_priority`**  
   `table_row` records are prioritized for exact answers, while narrative records are used for summaries.

5. **Use deterministic formatting for structured answers**  
   This avoids expensive and error-prone LLM reasoning where Python can produce a more reliable answer.

6. **Use hybrid/vector retrieval only when needed**  
   Narrative summary questions benefit from semantic retrieval, but exact table lookups do not require it.

### Weighting strategy

The main weighting field is:

```text
answer_priority
```

Priority values:

```text
table_row   -> 100
table_block -> 50
narrative   -> 10
```

This weighting reflects answer usefulness:

- A table row is the best evidence for limits and deductibles.
- A table block is useful for context.
- Narrative text is useful for explanations.

### Why this matters

Without explicit weighting and routing, the system could retrieve a narrative paragraph when the user asked for a deductible. By prioritizing table rows for structured questions, the system gets more reliable results and avoids unnecessary LLM synthesis.

---

## Deterministic Table Answers

A key reliability improvement was making table-style answers deterministic.

Originally, Azure AI Search retrieved the correct rows for a comparison question, but the LLM summarized them incorrectly.

Observed issue:

```text
Question:
Compare Fire deductibles across policies 1, 5, and 6.

Retrieved rows:
Policy 5 rows were found.
Policy 6 rows were found.
Policy 1 had no retrieved rows.

LLM answer:
Incorrectly said none of the rows were identified by policies 1, 5, or 6.
```

Conclusion:

```text
Retrieval was correct.
LLM synthesis was wrong for structured table comparison.
```

Fix:

```text
Use Python deterministic formatting for exact table-style questions.
Only use the LLM for narrative summaries.
```

Deterministic formatter functions:

```python
format_coverage_in_policy_answer(...)
format_compare_coverage_answer(...)
format_largest_limit_answer(...)
```

These functions:

```text
List all retrieved matching rows.
Include limit amount text.
Include deductible amount text.
Include page number.
Include source file.
Explicitly say when no rows were retrieved.
Never infer missing values.
```

---

## Narrative RAG Answers

Narrative summary questions still use the LLM.

Example:

```text
Summarize underwriting considerations for Flood exposure.
```

The narrative path:

1. Retrieves narrative records from Azure AI Search.
2. Uses semantic/vector or hybrid retrieval.
3. Sends retrieved context to the chat model.
4. Produces a grounded narrative answer.

The chat deployment used during development:

```text
gpt-oss-120b
```

The LLM is not used for:

```text
coverage limits
deductibles
coverage row listings
comparisons
largest-limit lookups
```

---

## Validation

### Embedding validation

Run:

```bash
python test_embedding.py
```

Expected result:

```text
Embedding generated successfully.
Vector length: 1536
```

### Chat validation

Run:

```bash
python test_chat.py
```

This verifies that the chat deployment can be called through the configured Foundry OpenAI-compatible endpoint.

### Syntax validation

Run:

```bash
python -m py_compile ingest_insurance_pdf_v2.py query_insurance_policy.py test_queries.py
```

### Count validation

Run:

```bash
python validate_v2_counts.py
```

Suggested checks:

```text
All records
Narrative records
Table block records
Table row records
Priority 100 records
Priority 50 records
Priority 10 records
Table rows with policy_number
Table rows with normalized coverage
Table rows with numeric limits
Table rows with numeric deductibles
```

### Query regression tests

Run:

```bash
python test_queries.py
```

Test questions:

```text
What are the Flood limits and deductibles for policy 6?
List all Cyber coverage rows in policy 3.
Compare Fire deductibles across policies 1, 5, and 6.
Which coverage type has the largest limit in policy 6?
Summarize underwriting considerations for Flood exposure.
```

Expected behavior:

| Question | Expected answer method |
|---|---|
| Flood limits/deductibles for policy 6 | Deterministic Python |
| List Cyber rows in policy 3 | Deterministic Python |
| Compare Fire deductibles across 1, 5, 6 | Deterministic Python |
| Largest limit in policy 6 | Deterministic Python |
| Summarize Flood underwriting considerations | LLM synthesis |

### Azure AI Search Explorer validation

Use JSON query editor.

Basic query:

```json
{
  "search": "*",
  "top": 5,
  "select": "id,record_type,source_file,page_number,coverage_type,content",
  "count": true
}
```

Table rows:

```json
{
  "search": "*",
  "filter": "record_type eq 'table_row'",
  "top": 10,
  "select": "id,record_type,page_number,coverage_type,limit_amount_text,deductible_amount_text,content",
  "count": true
}
```

v2 Flood rows for a policy:

```json
{
  "search": "*",
  "filter": "record_type eq 'table_row' and policy_number eq 6 and coverage_type_normalized eq 'flood'",
  "top": 10,
  "select": "policy_number,page_number,coverage_type,coverage_type_normalized,limit_amount_text,deductible_amount_text,content",
  "count": true
}
```

Largest limit:

```json
{
  "search": "*",
  "filter": "record_type eq 'table_row' and policy_number eq 6 and limit_amount_number ne null",
  "orderby": "limit_amount_number desc",
  "top": 5,
  "select": "policy_number,page_number,coverage_type,limit_amount_text,limit_amount_number,deductible_amount_text,content",
  "count": true
}
```

Answer priority checks:

```text
record_type eq 'table_row' and answer_priority eq 100
record_type eq 'table_block' and answer_priority eq 50
record_type eq 'narrative' and answer_priority eq 10
```

---

## Issues Encountered and Fixes

| Issue | Cause | Fix |
|---|---|---|
| Document Intelligence only analyzed pages 1-2 | F0 Free tier limitation during testing | Switched to S0 Standard |
| Foundry embedding call failed | Used Foundry project endpoint instead of OpenAI-compatible endpoint | Used `<foundry-base-endpoint>/openai/v1` |
| API version error | Used AzureOpenAI-style dated API version against `/openai/v1` endpoint | Used `OpenAI(base_url=..., api_key=...)` pattern |
| Search Explorer returned 0 results | Wrong Search Explorer query mode | Switched to JSON query editor |
| Table rows had null chapter metadata | Tables were extracted separately from paragraphs | Added page context map and enriched table records |
| TOC polluted chapter context | Pages 1-36 were table of contents, page 37 was mixed | Ignored pure TOC pages and skipped TOC-looking lines |
| Page context appeared wrong at first | Debug output did not show the relevant later page | Validated page 37 context directly |
| Embedding process appeared slow | One embedding request per record | Switched to batched embeddings |
| Duplicate records on reingestion | UUID-based IDs | Added stable IDs in v2 |
| `search.in` failed on chapter number | `chapter_number` is numeric but `search.in` expects strings | Replaced with numeric OR filters |
| LLM misread structured rows | LLM synthesized incorrectly from correct retrieved evidence | Used deterministic Python answers for table questions |
| Search storage quota exceeded | Full ingestion exceeded service quota | Recreated/moved Search service with enough capacity and re-uploaded |

---

## Lessons Learned

- Exact structured data should not rely on LLM synthesis when deterministic formatting is possible.
- The best chunking strategy depends on content type.
- Table rows should be atomic records with zero overlap.
- Narrative chunks benefit from moderate size and small overlap.
- Chapter boundaries must be preserved to avoid mixing policy-specific facts.
- Azure AI Search filters should use normalized fields for reliable exact matching.
- Numeric fields need numeric OData filters, not string-based `search.in`.
- Stable IDs are important for repeatable ingestion and avoiding duplicate records.
- Audit files are valuable for inspecting extracted records before upload.
- Foundry OpenAI-compatible SDK calls require the `/openai/v1` endpoint shape.
- Large PDFs with embeddings can exceed lower-tier Azure AI Search storage limits.
- Search Explorer should be used in JSON query editor mode for these validation queries.

---

## Security Notes

Do not commit secrets or sensitive files.

Recommended practices:

```text
Do not commit .env.
Do not paste API keys into chats, logs, screenshots, or README files.
Rotate any key that was accidentally exposed.
Use managed identities or RBAC for production where possible.
Use least privilege for Azure AI Search, Storage, and Foundry access.
Avoid recording Azure key pages or billing pages in demos.
```

Add `.env` to `.gitignore`:

```gitignore
.env
*.key
*.pem
prepared_records_no_vectors.jsonl
table_rows_by_chapter.txt
```

Depending on the source PDF sensitivity, also consider excluding local PDFs:

```gitignore
*.pdf
```

---

## Current Status

At the end of development notes, the system had:

```text
v2 Azure AI Search index created
v2 ingestion script created
v2 query script created
full upload completed
deterministic table answers implemented
narrative LLM summary path implemented
audit files generated
test harness created
Search quota issue resolved by recreating/moving Search service
```

Remaining work:

```text
Validate full ingestion counts.
Run query regression tests.
Archive audit outputs.
Create a detailed README.
Record a quick demo video.
```

---

## Future Improvements

Potential next steps:

- Add retry/backoff for Document Intelligence, embeddings, and Search upload.
- Add duplicate ID validation.
- Add a coverage distribution report by policy.
- Add command-line arguments for source file and index name.
- Add a small expected-answer evaluation set.
- Add more demo questions across high-numbered policies.
- Add logging to a file.
- Add optional reduced-ingestion modes for lower Search SKUs.
- Add a UI after retrieval quality is validated.
- Add more robust fuzzy table header detection.
- Add stronger source citation formatting.
- Add automated checks for null `policy_number`, null `coverage_type_normalized`, and missing numeric values.

---

## Useful Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Test embeddings:

```bash
python test_embedding.py
```

Test chat model:

```bash
python test_chat.py
```

Create v2 index:

```bash
python create_index_v2.py
```

Delete existing indexed docs:

```bash
python delete_all_docs.py
```

Run ingestion:

```bash
python ingest_insurance_pdf_v2.py
```

Run interactive query tool:

```bash
python query_insurance_policy.py
```

Run query regression tests:

```bash
python test_queries.py
```

Run demo queries:

```bash
python demo_queries.py
```

Run count validation:

```bash
python validate_v2_counts.py
```

Run syntax checks:

```bash
python -m py_compile ingest_insurance_pdf_v2.py query_insurance_policy.py test_queries.py
```

---

## Demo Plan

Recommended demo flow:

1. Show the GitHub repo.
2. Show main files:
   - `ingest_insurance_pdf_v2.py`
   - `query_insurance_policy.py`
   - `test_queries.py`
   - `validate_v2_counts.py`
3. Show `table_rows_by_chapter.txt`.
4. Show Azure AI Search Explorer filters.
5. Run `validate_v2_counts.py`.
6. Run `demo_queries.py`.
7. Explain deterministic table answers vs LLM narrative summaries.

Do not show:

```text
.env
API keys
admin keys
full sensitive endpoints
Azure key pages
billing/subscription pages
```

Demo script:

```text
I built a RAG prototype for the insurance underwriting PDF using Azure AI Foundry, Azure Document Intelligence, Azure AI Search, embeddings, and Python.

The ingestion pipeline extracts both narrative text and structured Coverage | Limit | Deductible tables. Each table row is preserved as its own searchable record with metadata like policy number, page number, coverage type, limit, deductible, source file, and normalized coverage type.

I created a v2 Azure AI Search index with fields like policy_number, coverage_type_normalized, and answer_priority. This makes exact table retrieval more reliable.

For structured questions, the system does not rely on the LLM for the final answer. Instead, it retrieves exact rows from Azure AI Search and formats the response deterministically in Python. This supports questions about limits, deductibles, coverage rows, comparisons across policies, and largest-limit lookups.

The LLM is only used for narrative summary questions, where summarization is actually needed.

I also added validation scripts and audit outputs so we can inspect indexed records and verify the pipeline after upload.
```

---

## Glossary

**RAG**  
Retrieval-Augmented Generation. A pattern where relevant source records are retrieved first, then used to generate or format an answer.

**Chunk**  
A searchable unit of content. In this project, chunks are separated into narrative records, table block records, and table row records.

**Embedding**  
A numeric vector representation of text used for semantic similarity search.

**Azure AI Search index**  
The searchable store containing text fields, metadata fields, numeric fields, and vector fields.

**Indexer / ingestion pipeline**  
The process that extracts PDF content, creates records, generates embeddings, and uploads records to Azure AI Search.

**Semantic search**  
Search that considers meaning and relevance rather than only exact keyword matches.

**Hybrid search**  
A retrieval approach that combines keyword search and vector search.

**Table row record**  
One indexed document representing exactly one `Coverage | Limit | Deductible` table row.

**Table block record**  
One indexed document representing an entire extracted table.

**Narrative record**  
One indexed document representing explanatory policy prose.

**Deterministic answer**  
An answer generated by Python formatting logic from retrieved records, rather than by LLM synthesis.

---

## One-Sentence Summary

This project is an Azure AI Foundry + Azure AI Search RAG prototype that ingests a large insurance underwriting PDF, preserves structured `Coverage | Limit | Deductible` table rows, supports deterministic policy-specific table answers, and uses the LLM only for narrative summaries.
