# Hand-off prompt: true duplicates within a brand

Paste everything below the line into a Claude session that has read access to Snowflake and to the production audit
tables, and that can build and run `record-similarity` from a checkout of its repository.

This is the third brief of its kind. `docs/data-request-prompt.md` collected labeled edits for the first goal (an edit
that turns one brand product into a different one), `docs/review-prompt.md` says how its review sheet is decided, and
`docs/import-prompt.md` loads the catalog into a running service. This one collects labeled data for the second goal:
telling, when a brand product is created, whether the brand already has that same product.

---

I need your help assembling a labeled dataset of brand products that duplicate, or nearly duplicate, another product
of the same brand. You will be working inside our environment with read access to Snowflake and to the production
audit tables. Nothing you read or write leaves it.

## Scope

This is about **brand products**: the catalog entries a brand owns and maintains. Retailers' menu items are not part
of it. They are a separate thing, and about three in four links between a menu item and a brand product are made by a
machine-learning matching job, so they say little about what a product is. Ghost products, which the matching job
creates for menu items it cannot match and which our curation team then reviews, appear below only where a curation
decision about one is evidence about brand products.

Wherever this says "product" it means a brand product, and wherever it says "brand" it means the brand that owns one.

## Why

`record-similarity` embeds each text field of a product with a small sentence-embedding model and compares products
field by field. Its `FindSimilar` call takes a product that is not stored yet, the brand's id, and a minimum
similarity, and returns the brand's stored products that come closest. We want to call it whenever a product is
created and flag a likely duplicate. Two things are unknown, and this dataset is what will measure them: where the
minimum similarity belongs, and whether the model can tell a true duplicate from a sibling product of the same line
(another flavor, strain, or size), which will often score just as high.

## What counts as a duplicate

A **duplicate** is a product that is the same physical product as one the brand already had: the same brand, the same
product line, the same flavor or strain, the same size, the same pack count, and the same potency apart from batch
variation. The wording may differ completely.

Everything else is not a duplicate. A product that differs from an existing one only in flavor, strain, size, pack
count, or potency is a **variant**: label it as one and say which kind, because a later project ("universal
products") may treat variants together, but for this dataset a variant is not a duplicate. Decide size and potency
from what the product is, not from the quantity columns alone: a potency that moved from 21.3% to 22.8% is a batch,
and a 3.5 g jar beside a 28 g jar of the same strain is a `size` variant.

## Start by finding out what exists

Before pulling anything at scale, find out and tell me:

- **How products are created**, and whether the audit records say by whom: the brand's own admin, our curation team,
  an import, a ghost product being promoted, or something else. Since 2026-01-16 the audit records carry a `source`
  for links (`(ML) Product Matching v...`, `(Curation) Retail Matching`, and others); find out whether products have
  the same, and what it holds for a product's creation.
- **How a duplicate is handled today.** Whether the curation team ever merges, archives, or deletes a product because
  it duplicates another, and how that is recorded: a status, a reason, a column naming the product it was merged
  into, an audit entry. This is the strongest evidence there can be. If it is not recorded anywhere, say so.
- **How ghost products are stored and decided.** Where they live, whether one carries a brand, what its text is made
  from, and how a curation decision is recorded: promoted to a new brand product, or dismissed with its menu items
  moved to an existing brand product (the link source `(System) Ghost Product Dismissed - Menu Items Promoted to Brand
  Product` suggests the second is recorded). Counts of each per month.
- **Identifiers.** Which of `sku`, `external_id`, a barcode, a lab or registration id, and `strain_id` exist on
  products, how often each is filled in, and how often two products of one brand share a value.
- **Product statuses** (`active`, `discontinued`, `archived`, `draft`, and any others), what each means, and which
  should count as a product the brand "already has" when a new one is created.
- **Volume.** How many brand products were created per month since the history begins (2025-04-23), across how many
  brands, and how concentrated the creations are in a few brands.

If you cannot find where something lives, ask me rather than guessing. If reaching a source needs access you do not
have, stop and tell me; do not work around it.

## Labels

Labels must come from evidence that is independent of how alike two products' texts look. If you label by reading two
products and judging how similar they are, the measurement becomes circular. Acceptable evidence, roughly from
strongest to weakest:

| Code | Evidence | Label it supports |
|---|---|---|
| `merged_as_duplicate` | The curation team merged, archived, or deleted a product as a duplicate of a named other product. | `duplicate`, `high` |
| `ghost_dismissed_into` | A ghost product was dismissed and its menu items moved by the curation team to an existing brand product, so the team judged that the ghost was that product. | `duplicate`, `high` for the pair (ghost, product) |
| `ghost_promoted` | The curation team reviewed a ghost product and made it a new brand product, so the team judged that the brand had no such product. | `distinct` or `variant`, `medium`, for the new product and the brand's products closest to it |
| `shared_identifier` | Two products of one brand share a barcode, SKU, or registration id. | `duplicate`, `medium`; say which identifier |
| `strain_differs` | The two products carry different `strain_id` values. | `variant` with `strain` |
| `identifier_differs` | The two products carry different barcodes or registration ids. | `distinct` or `variant`, `low` |

A ghost product's text is built by the matching job from retailers' menu items, not written by a brand, so pairs
whose `new` side is a ghost do not read like a brand's own new product. Keep them, mark them (`"new_is_ghost": true`),
and count them separately in the report.

Record the evidence in `label_source` and its strength in `label_confidence` (`high`, `medium`, `low`). If the
evidence is absent or conflicting, set `label` to `unsure`. Never guess, never decide a label by reading the texts,
and never invent or synthesize pairs to fill a quota.

## Finding the candidates

Most new products have no evidence either way, and the cases that matter are the ones where the brand has a product
close to the new one. Find those with the service itself, the way it will be used:

1. Build `record-similarity` and fetch and export its model as its README says (`just fetch-model`, then
   `just export-onnx`), and run a server with an in-memory store: `just serve-in-memory config.example.toml`.
2. Write an import export (the format in `docs/import-prompt.md`: `{"id", "brand_id", "record"}`) of the current
   record of every product of every brand that created a product in the window, and load it with
   `just client import export.jsonl`. Real ids are fine here: the server runs locally and keeps no text, and the
   export file is deleted afterwards.
3. For each new product, call `FindSimilar` with the product **as it was first created** as `record` (carrying its
   own `id`, which excludes it from the results), its `brand_id`, and a `limit` of 10, with `grpcurl` or any gRPC
   client (the README has an example). Keep the candidates that were created before the new product.

The index holds each existing product as it is now, while the new product is compared as it was when created, and
the pairs you write must use the existing product as it was at that moment (see below). Say in the report how often
an existing product's text changed between the two.

Do not let the scores choose any label. They choose which pairs are worth looking at, and nothing else.

## What I need

Write everything into one new directory outside any git repository.

### 1. `duplicates.full.jsonl`: labeled pairs

One JSON object per line, one line per pair of a new product and an existing product of the same brand:

```json
{"pair_id": "d000123", "brand_id": "<pseudonym>", "new_product": "<pseudonym>", "existing_product": "<pseudonym>",
 "new_created_at": "2026-03-14T17:02:11Z", "new_created_by": "brand_admin", "new_is_ghost": false,
 "label": "variant", "variant_change": "flavor", "label_source": "ghost_promoted", "label_confidence": "medium",
 "candidate_rank": 2, "candidate_similarity": 0.913, "split": "calibrate",
 "new": {"name": "...", "category": "Edibles > Gummies", "brand": "...", "description": "...",
         "weight_per_item": {"value": 40, "unit": "g"}},
 "existing": {"name": "...", "category": "Edibles > Gummies", "brand": "...", "description": "...",
              "weight_per_item": {"value": 40, "unit": "g"}}}
```

- `new` is the new product as it was first created, which is what a check at creation would see. `existing` is the
  existing product as it was at that same moment.
- Both records follow every rule of file 1 in `docs/data-request-prompt.md`: the same field names, `category` as the
  display path root first, `brand` as the brand's name, quantities as objects under `weight_per_item`,
  `volume_per_item`, `thc_per_item`, and `cbd_per_item` and never as text, other descriptive fields (strain, genetics,
  flavor) with their ids under an `_id` key, no empty fields, and **no cleaning of the text**.
- `label` is `duplicate`, `variant`, `distinct`, or `unsure`. `variant_change` is `flavor`, `strain`, `size`,
  `count`, or `potency` for a `variant`, and `null` otherwise.
- `new_created_by` is what the audit records say created the new product (`brand_admin`, `curation`, `import`,
  `ghost_promotion`, `unknown`, or another value you find, listed in the report).
- `candidate_rank` and `candidate_similarity` are where `FindSimilar` put the existing product for the new one (rank
  from 1), or `null` if it did not return it in the first 10. A pair found from evidence alone keeps them `null` when
  the search missed it, which is exactly what I need to know.
- Ids are salted hashes, stable across all files, with the same key as the earlier files if it is still at hand, so
  that a brand has the same pseudonym everywhere. Do not write the key into any output.

### 2. `duplicates-review.csv` and `duplicates-review-key.csv`: a blind review sheet

Most pairs will be `unsure`, and the review is how they get labels. Build a sheet of 600 pairs the way
`production-audits/review.csv` was built:

- 200 new products drawn uniformly from all the new products of the window, each with its top candidate. These give
  the base rate: how often a new product duplicates an existing one.
- 400 drawn from the pairs whose top candidate scored highest, spread evenly across three score bands, because that
  is where duplicates and variants sit and where the minimum similarity will be chosen.
- One row per pair, showing both products side by side: name, category, strain, genetics, quantities, description,
  status, and when each was created, and a link to each product's page. Columns `decision`, `reason`, and `reviewer`
  are left empty, with `decision` one of `duplicate`, `variant` (kind first in `reason`), `distinct`, or `unsure`.
- The sheet shows no score. `duplicates-review-key.csv` holds each row's real ids, score, band, and sampling weight,
  so the base rate can be estimated from the review afterwards. Rows are in an order that tells nothing about score.

The sheet holds real ids and text, so it is not part of the pseudonymized output: write it to a separate local
directory, as `production-audits/` was.

### 3. `REPORT-DUPLICATES.md`

- What you found in "Start by finding out what exists", with the queries you ran.
- Counts by label, label source, confidence, kind of variant, `new_created_by`, top-level category, and split, with
  ghost pairs counted separately.
- How many products were created in the window, and how many had a candidate in the first 10 at all.
- **How many evidence-labeled duplicates `FindSimilar` ranked first, in the first 10, and not at all.** This is the
  one measurement here that does not depend on the review, so give it by label source.
- The scores of the top candidates by label, as a few percentiles, without choosing any threshold from them.
- How often a new product was sparse when created (no description, no category) and filled in later.
- Known biases, what you excluded and why, and the decisions you need from me.

## Sampling

- Products created from 2025-04-23 to now, with any status, since an archived duplicate is exactly what is wanted.
- Take every pair that `merged_as_duplicate`, `ghost_dismissed_into`, or `shared_identifier` supports, up to about
  2,000. No brand may supply more than about 5% of the pairs of one label; if that leaves too few, relax it only as
  far as you must and say what cap you used.
- From `ghost_promoted` products, take up to 1,000, each with its top three candidates.
- Assign `split` by a hash of the brand, so that no brand is in two splits: 80% `calibrate` and 20% `holdout`. Use
  the same key and salt as `pairs.full.jsonl` so that a brand held out there is held out here. Check that the holdout
  has at least 40 duplicates; if one large brand's hash tipped the balance, change the salt and say so. Leave
  `validation` to `record-similarity pairs carve`, which moves whole brands.

## Handling

- Read-only. Do not write to Snowflake, to the audit tables, or to any production system. The only service you
  write to is the local `record-similarity` server you started, and only through its import.
- Keep the data inside this environment. Do not send product text to any external service, API, or tool.
- No customer names, emails, or other personal data in any file.
- Delete the import export and stop the local server when you are done.
- If anything here conflicts with our data-handling policy, follow the policy and tell me what you changed.

## Before you finish

- Check that every line of `duplicates.full.jsonl` parses and has exactly the keys specified, that both records
  follow the field rules, and that no brand appears in two splits.
- Check that the review sheet has 600 rows, no score, and every row in the key file.
- Finish with a short summary: what you produced, the counts, what fell short, and the decisions you need from me.
