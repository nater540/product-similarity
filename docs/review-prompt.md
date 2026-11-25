# Hand-off prompt: deciding the rows of the product edit review

Paste everything below the line into a Claude session that has read access to Snowflake and to the production audit
tables, and that can read the `production-audits/` directory built by `docs/data-request-prompt.md`'s session.

The labeled pairs that brief produced have recycles from one brand only (PAX, mostly one bulk import), so no
threshold can be chosen for any model from them. The review sheet is the way to get recycles from other brands. This
brief says how its rows are to be decided, what may count as evidence, and what the finished file must look like, so
that it can be turned into labeled pairs without guessing what anyone meant.

---

I need your help deciding the rows of a review sheet of edits to our brand products. You will be working inside our
environment with read access to Snowflake and to the production audit tables. Nothing you read or write leaves it.

## What the sheet is

`production-audits/review.csv` holds 600 edits to brand products made between 2025-04-23 and 2026-11-23, one row per
edit and one edit per product, with PAX's products left out because they are labeled already. Each row shows the
product just before the edit and as the edit left it: name, category, strain, genetics, quantities, and description,
plus up to five names of retailer menu items that were linked to the product at the moment of the edit and the
product's page today (`product_url`). `production-audits/README.md` is the reviewers' guide; this brief adds to it
and wins where the two differ.

The rows were drawn evenly across the similarity scores our service gives these edits (200 from each third), and
within each third half come from edits that changed the product's strain and half from edits that changed its name.
They are not a random sample of edits, which is why `review_key.csv` keeps a sampling weight for each row.

## The question

**After this edit, does the entry still describe the same physical product?** Judge what the product is, not how
much the wording changed. A full rewrite of the description can be the same product, and a one-word change of flavor
or strain can be a different one.

## Stay blind to the score

The sheet exists to measure our similarity model, so nothing about how the model scored a row may reach the decision.

- `review_key.csv` holds each row's score and score band. You need its product and brand ids to look rows up, so read
  only its first four columns (`review_id`, `product_id`, `brand_id`, `edited_at`), for example with
  `cut -d, -f1-4 production-audits/review_key.csv`, and never the `band` or `similarity` columns or anything derived
  from them.
- Do not run `record-similarity`, or any embedding or similarity tool, on these rows, and do not compare the two
  texts with a string-distance measure to decide a row. If a measure would make the decision, the decision is circular.

## What counts as evidence

A decision must rest on evidence that is independent of how different the two texts look. Look for these, roughly
from strongest to weakest, and record every one you used in `evidence` with its code:

| Code | Evidence | Notes |
|---|---|---|
| `moderation` | A moderator or support action on the product around the edit: a revert, a flag, a removal, a ticket that names it. | The strongest evidence. Say what the action was in `reason`. |
| `identity_changed`, `identity_unchanged` | Whether identifiers changed in the same edit or soon after: barcode, SKU, `external_id`, lab batch or registration id, product type. | `external_id` changes on about 1,700 edits a year and never on PAX's recycles, so on its own it is weak. |
| `menu_items_curation` | The curation team linked the product's menu items to another product, or removed their links, after the edit. | Context only: it may support a decision that rests on other evidence, and never decides a row by itself. See below. |
| `reviews_or_tickets` | Customer or retailer reviews or tickets after the edit saying the product is not what it was. | Use the text as evidence and never copy it into the sheet. |
| `orders_price_photos` | A break around the edit in orders, price, or the product's photos. | Say which in `reason`. |
| `editor` | Who made the edit, from the audit tables: the brand's own user, our staff, an import, or an automated job. | Context, not evidence of either answer. A bulk import that renamed many products on one day is worth saying, since that is what PAX's recycles looked like. |
| `reverted` | A later version restored the earlier text. | Say by whom. A revert by our staff is `moderation`. |
| `text_only` | The row's own text and nothing else. | See "Decisions from the text alone". |

The question is about the product, so judge it from the product: its own fields before and after, its identifiers,
its history, and what was done to it. Retailers' menu items are a separate thing and are context at most. About three
in four links between a menu item and a brand product are made by a machine-learning matching job, and only about one
in twenty by our curation team, so whether menu items stayed linked mostly says what that job thought. The names in
`menu_item_names_at_edit` may help you understand what a product is, but a decision must not rest on them. Use
`menu_items_curation` only for a link the curation team made or removed: since 2026-01-16 the production audit records
say who made each link (`audits.source`, where `(ML) Product Matching v...` is the matching job and `(Curation) Retail
Matching` and `(Curation) Brand Matching` are the curation team), and `EDW_DB.DATAMART.FACT_PQP_MENU_ITEM_SNAPSHOT`
copies it as `LINKING_SOURCE`. A link older than that, or one whose source reads `Unknown`, has no known maker and is
not evidence. Count a link, an unlink, or
a link that stayed as evidence only when the curation team made it or reviewed it. One the matching job made or kept
is another model's decision, and is no evidence of what the product is.

Before deciding any row, find out what the audit tables actually record (which table, which columns, who counts as
staff, whether bulk imports and automated jobs are marked) and write that down for the report. If a source in the
table above does not exist, say so; do not stand something else in for it without telling me.

## Decisions from the text alone

Many rows will have no evidence beyond their own text, since there is no moderation log and identifiers rarely change.
A decision you make by reading the two versions is a judgment by another language model, and its mistakes may
fall where our model's do, so it cannot become a label by itself. Make the judgment anyway, record `text_only` as its
evidence, and set `confidence` to `low`. Those rows go to a person to decide again, and become labels only where the
person agrees.

## Filling in the sheet

Do not edit `review.csv` in place. Write a copy, `production-audits/review.claude.csv`, with every row of the
original in the same order and every original column unchanged, and fill in these columns:

- `decision`, exactly one of:
  - `same`: the same physical product (reworded, corrected, reformatted, more detail, potency or batch updated);
  - `different`: a different product now uses this entry (one product's page became another's);
  - `variant`: the same product line, but a different flavor, strain, size, pack count, or potency;
  - `unsure`: the evidence is absent or conflicting.
- `reason`: for `variant`, the kind first (`flavor`, `strain`, `size`, `count`, or `potency`), then a short
  explanation; for every other decision, one or two sentences saying what the evidence showed, with dates and counts
  (`external_id changed in the same edit; edit made by a bulk import that renamed 212 products that day`). No
  customer names, emails, or quoted review or ticket text.
- `reviewer`: `claude`.

And add two columns at the end, after `after_description`:

- `evidence`: the codes from the table above that the decision rests on, separated by `;` (`moderation;editor`).
  `unsure` rows list what was looked at and found nothing (`identity_unchanged;editor`).
- `confidence`: `high` when the decision rests on `moderation` or on an identity change that agrees with another
  source, `medium` when it rests on two or more weaker sources that agree, and `low` for one weak source or
  `text_only`.

Some rules for every row:

- Decide every row. `unsure` with a reason is an answer; a blank is not. Never drop or reorder a row.
- Decide `variant` the way `docs/data-request-prompt.md` does: from what the product is, not from the quantity
  columns alone. A potency that moved from 21.3% to 22.8% is a batch update (`same`); a 3.5 g product becoming a 28 g
  product is a `size` variant. A strain change is `variant` with `strain` unless the evidence shows a different
  product altogether, which is `different`.
- `variant` rows stay unlabeled until there is a written policy for each kind, so decide them carefully but do not
  agonize over whether a variant is "really" a recycle. That is a policy question for me, and the `reason` column is
  what will answer it.
- Write the file with a CSV library in UTF-8, quoting as the original does. Do not open and save it in a
  spreadsheet program, which rewrites dates and can change the text.

## Second reviewers

A person reviews by making their own copy, `production-audits/review.<name>.csv`, and filling in the same columns
with their name as `reviewer`. They may look at `review.claude.csv` only after finishing their own, so that the two
reviews are independent. When the reviews are combined, a row on which two reviewers agree becomes a `high`
confidence label, a row with one reviewer and evidence beyond the text becomes `medium`, and a `text_only` row needs
a person who agrees. Rows on which reviewers disagree stay `unsure`, and I want a list of them.

## Handling

- Read-only. Do not write to Snowflake, to the audit tables, or to any production system.
- Do not send product text, ids, or anything from the sheet to any service, API, or tool outside our environment.
- The sheet holds real product ids and text. It stays in `production-audits/`, which no repository tracks.
- If anything here conflicts with our data-handling policy, follow the policy and tell me what you changed.

## Before you finish

- Check that `review.claude.csv` has 600 rows in the original order, that every original column is byte for byte
  what it was, and that every row has a `decision`, `reason`, `reviewer`, `evidence`, and `confidence` from the
  values above.
- Report, in `production-audits/REVIEW-REPORT.md`:
  - what the audit tables record and the queries you ran against them and Snowflake;
  - counts by decision, by confidence, by evidence code, and by kind of variant;
  - the `different` rows, each with its `review_id` and the evidence, since these are the recycles we have none of;
  - every row decided on `text_only`, for a person to review first;
  - anything in the table of evidence that did not exist or could not be reached, and the decisions you need from me.

Do not open the score columns of `review_key.csv` to see how your decisions line up with the model. That comparison
is the point of the review, and it is made once, after the people have reviewed too.
