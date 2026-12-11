# PAP rental collector

`fetch_pap(settings, *, page=None)` returns a pandas DataFrame of residential advertisements.
It can run in a normal synchronous Python process. The ingestion layer owns snapshot storage
and chooses when to use a frozen CSV or run a permitted live acquisition.

## Run and test

Install the project's locked Python dependencies and run the offline tests:

```console
uv sync --locked
uv run pytest tests/test_pap_config.py tests/test_pap_listing.py tests/test_pap.py
```

The tests use synthetic HTML and simulated navigation. They work without a Chromium installation.
For a separately authorized live run, install the browser with
`uv run playwright install chromium`. On an approved Linux runner the equivalent installation
including system dependencies is `uv run playwright install --with-deps chromium`.

```python
from rentalmarketmarseille.config import load_pap_config
from rentalmarketmarseille.sources.pap import fetch_pap

settings = load_pap_config()
frame = fetch_pap(settings)  # Live acquisition requires permission from the source.
```

Each call opens one Chromium context and closes it on success or error. Callers can inject
their own synchronous Playwright page via `page=`; they retain ownership of it. The historical
notebook needed a worker process because synchronous Playwright conflicted with Jupyter's
running event loop on Windows.

## Configuration

[PAP settings](config/sources/pap.toml) are read alongside the geography in
[the shared configuration](config.toml). Paths default to the project root and work from
another working directory. To use a configuration profile, pass a shared TOML path to
`load_pap_config(shared_path, source_path=...)`. Relative source paths resolve from its parent.

| Section | Settings and effect |
|---|---|
| Shared geography and bounds | `city` supplies the search slug. `postal_code_prefix` supplies the two-digit department and the prefix used to recognize printed postcodes. The shared city postcode and arrondissement list are validated. PAP's original search covers the whole city. |
| PAP search | `base_url`, `search_path_template`, `transaction` and the site-specific `location_id` construct the search path. When changing city, verify its PAP identifier. `property_types` selects residential categories from detail-page titles; the original search URL contains no property-type or price query parameter. |
| PAP pagination | `first_page` labels the unsuffixed search page; later pages use a numeric path suffix. `max_pages` bounds discovery. `max_listings` caps accepted residential rows, so the browser may visit additional commercial candidates. The defaults use the notebook's 20-page limit and the worker CLI's finite 10-listing limit. |
| PAP requests | `search_timeout_seconds`, `listing_timeout_seconds` and `selector_timeout_seconds` bound navigation and rendering. The settings convert these to Playwright milliseconds. `search_delay_seconds` and `listing_delay_seconds` pace consecutive requests of the same kind. |
| PAP browser | `headless`, `viewport_width` and `viewport_height` configure Chromium. The default headless mode suits a runner. |
| PAP parsing | `max_text_length` caps the saved text excerpt. `amount_search_window` limits the distance between a monetary label and its value. `listing_path_prefix` identifies advertisement URLs on the configured origin. |
| Parsing categories and aliases | `residential` describes the categories the parser recognizes. `search.property_types` selects which of those categories to collect. `non_residential` rejects a category encountered before a residential one, and `title_exclusions` veto matching titles regardless of token order. `aliases` maps title tokens such as `villa` to a recognized category. |
| Parsing selectors and patterns | Selectors locate listing titles, search cards, links and access notices. Regexes match amounts, labels, size, rooms, postcodes, energy ratings, furnishing, equipment and page states. |

`load_pap_config()` prepares the parsing patterns once per configuration. TOML literal strings
preserve regex backslashes. Financial patterns require two capture groups for whole units and
optional cents. Surface, room, bedroom and energy patterns require one capture group with a
value in the field's expected format. Charge and deposit expressions use their configured
labels, the money-label boundary, the search window and the shared euro expression. Equipment
templates use `{equipment}` and the postcode template uses `{prefix}` from shared geography.
The empty-search prefix must also use syntax supported by Playwright's JavaScript regex engine.

## Collection functions

| Function | Responsibility |
|---|---|
| `build_pap_search_url(settings, page_number) → str` | Encode the location and transaction and build the requested page path. |
| `fetch_page_html(page, url, settings, *, search=False) → str` | Navigate, check status, origin and access restrictions, wait for the relevant content and return rendered HTML. |
| `extract_pap_listing_urls(html, settings) → list[str]` | Resolve advertisement links inside PAP result cards, ignore off-origin/unrelated links, and skip duplicate URLs and fragments. |
| `collect_pap_listing_urls(page, settings) → list[str]` | Read bounded search pages, detect a repeated page, and return unique URLs in sorted order, as in the worker. |
| `parse_pap_listing(html, url, settings) → dict or None` | Parse one detail page. A title outside the selected residential categories yields `None`; a missing title raises `PapCollectionError`. |
| `collect_pap_listings(page, urls, settings) → list[dict]` | Visit sorted candidates, skip excluded titles, and stop at the residential limit. |
| `fetch_pap(settings, *, page=None) → DataFrame` | Manage browser ownership, run discovery and extraction, reject an empty refresh, and return the ordered frame. |

The configuration and parsing helpers support these functions:

| Helper | Responsibility |
|---|---|
| `load_pap_config(shared_path=None, *, source_path=None) → PapSettings` | Read the two TOML files with the existing shared `_read_fields` utility and construct immutable settings. |
| `PapSettings.__post_init__(self)` | Validate source settings and the selected property types, and prepare the postcode expression using shared geography. `PapParsingSettings` validates selectors, categories, aliases and pattern capture groups, then prepares reusable patterns. |
| `PapSettings` properties | `department → str` and `arrondissement_postcodes → tuple[str, ...]` describe the configured geography. `search_timeout_ms`, `listing_timeout_ms` and `selector_timeout_ms` return the corresponding numerical timeout in milliseconds. |
| `_same_origin(url, base) → bool`, `_listing_url(href, settings) → str or None` | Check scheme, host and port, then resolve and normalize a candidate advertisement URL. |
| `_checked_document(page, settings, search) → (html, soup)` | Inspect the current URL and rendered document for redirects, missing-page notices or access challenges. |
| `_is_ready(soup, search, parsing) → bool`, `_empty_search(soup, parsing) → bool` | Check for linked cards, a detail heading or an explicit empty-results message and exclude hidden placeholders. |
| `_property_type(title, parsing) → str or None` | Identify the first residential category in the title subject to the configured exclusions. |
| `_euro_value(match) → float or None` | Convert one matched French currency amount, retaining cents. |
| `_furnished(text, parsing) → str or None`, `_equipment_flags(text, parsing) → tuple` | Interpret furnishing phrases and return the elevator and balcony/terrace flags. |

## RAW data contract

The returned columns are:

```text
source_site, url, title, property_type, price_total_eur, surface_m2, rooms,
bedrooms, zipcode, charges_eur, depot_garantie_eur, dpe_class, ges_class,
is_furnished, has_elevator, has_balcony_terrace, raw_text, honoraires_eur
```

- The URL is the source identifier. The notebook supplied no separate listing ID. Identical
  URLs are visited once; distinct URLs can produce rows with identical content.
- The parser reads the first explicit property category in the `h1`, with the worker's commercial
  exclusions and `villa` mapped to `maison`. It reads the first euro amount as advertised rent.
  French thousands separators and decimal commas are supported. Charges and deposit require
  their own nearby labels; reaching a different monetary label ends the match. DPE and GES
  use the printed letter grades.
- Postcodes stay strings. A printed postcode matching the shared prefix is retained even
  outside the selected arrondissements. A downstream validation step can flag it.
- Furnishing and equipment values are `Oui`, `Non`, or missing. Silence about an amenity
  is unknown. A balcony or terrace makes the outdoor flag positive; a negative requires
  explicit absence of both. The parser retains the worker's historical `honoraires_eur = 0`
  assumption for compatibility. A future data-contract change should represent unobserved fees
  as missing and apply any justified fee assumption downstream.
- `raw_text` defaults to the first 2,000 characters of flattened page text, including the description.
  The historical CSV also contained calculated `price_per_m2`; that calculation belongs
  to downstream transformation. Missing source fields remain missing in the RAW frame.

## Failures and future scheduled use

Search discovery uses the worker's `div` card classes containing `search-list-item` or
`annonce-item` and their first linked advertisement. An explicit French zero-results message
can terminate pagination. An unrecognized layout, a page that adds no new URLs, an HTTP
denial, a CAPTCHA, or a detail-page failure raises `PapCollectionError`. An empty initial
search or a search with only excluded categories cannot replace a successful snapshot.
The historical worker could return partial data after such failures. The new collector
stops and propagates the failure. Access checks are never solved or retried.

The caller can record the UTC acquisition interval from `frame.attrs["acquisition_started_at"]`
and `frame.attrs["acquisition_finished_at"]` alongside the stored snapshot. These timestamps
describe this collection and should be persisted separately from workflow start or publication
time. On an authorized scheduled run, install the locked dependencies and Chromium, use headless
mode and bounded collection limits, and publish only after successful collection and downstream
validation. Runner storage is temporary. Keep the last published snapshot on failure; avoid
packing browser caches or generated listings into source control.

The selectors, empty-result wording, and browser behavior have been tested offline. Current
PAP markup, access terms and permission for automated refresh require separate verification.
