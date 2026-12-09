# Taxonomy preparation

Read this in steps 1 and 2 when the taxonomy is not a plain table, when the user
names a public standard, or when the ingest profile shows a thin taxonomy.

## Contents

- [What the engine needs](#what-the-engine-needs)
- [Getting the taxonomy into a file](#getting-the-taxonomy-into-a-file): tables, URLs, text lists, databases, APIs, SKOS / RDF / OWL
- [Public standards](#public-standards)
- [Table shapes ingest understands](#table-shapes-ingest-understands)
- [Hierarchy](#hierarchy)
- [Thin taxonomies: enrichment](#thin-taxonomies-enrichment)
- [Several languages](#several-languages)
- [Cleaning before ingest](#cleaning-before-ingest)
- [When the taxonomy changes](#when-the-taxonomy-changes)

## What the engine needs

`taxomap.py ingest` converts any supported source into `taxonomy.jsonl`, one concept
per line:

| Field | Required | Why it matters |
|---|---|---|
| `id` | recommended | The stable code written into the user's data. Generated from the label when missing, which breaks if labels are ever edited |
| `label` | yes | The preferred name |
| `synonyms` | no | Other names. The single most effective way to improve matching |
| `definition` | no | Lets the model, the reranker and the judge tell similar labels apart |
| `parent_id` / `path` | no | Hierarchy: disambiguates short labels and enables error analysis by level |

Only `label` is strictly required. Quality rises with each of the others.

## Getting the taxonomy into a file

**Tables.** CSV, TSV, Excel (`.xlsx`; `--sheet` picks a sheet), JSON, JSONL and
Parquet are read directly. For nested JSON, `--records-path data.items` points at
the list of records.

**URLs.** Pass an `http(s)` URL wherever a file is expected. `ingest` downloads it
once into `sources/` inside the project. `inspect <url> -c <project>` keeps its
download there too, so `ingest` does not fetch it again; without `-c`, `inspect`
uses a temporary folder and leaves the working directory alone.

**Plain text lists.** A `.txt` file is read one entry per line. Leading `#` comment
lines are skipped. A bare list becomes one column named `text` (`--label-col text`;
ids are generated from the labels, so prefer a source with real codes when one
exists). Lines shaped like `<code> - <name>` (also `<code>: <name>` or
tab-separated) are split into `id` and `label`, or `id` and `path` when the names
contain ` > ` hierarchies. Example, the Google product taxonomy:

```bash
taxomap.py ingest -c <project> \
  --source https://www.google.com/basepages/producttype/taxonomy-with-ids.en-US.txt \
  --id-col id --path-col path --path-sep ">"
```

**Databases.** Export the table or query to CSV with the database's own tool, then
ingest the CSV. The user runs the export so that credentials stay with them:

```bash
psql "$DATABASE_URL" -c "\copy (SELECT code, name, description, parent_code FROM taxonomy) TO 'taxonomy.csv' CSV HEADER"
sqlite3 -header -csv app.db "SELECT code, name, parent_code FROM categories" > taxonomy.csv
bq query --format=csv --max_rows=1000000 'SELECT code, name FROM ds.taxonomy' > taxonomy.csv
```

Synonyms often live in a second table. Export one row per (concept, synonym) pair:
ingest merges rows that share an id and treats the extra names as synonyms.

**APIs.** Write a short script that pages through the API and writes one JSON object
per concept to a `.jsonl` file. Keep it in the project folder so the export can be
repeated when the taxonomy is updated.

**SKOS, RDF, OWL.** Use the bundled converter (needs `rdflib`; `uv run` installs it):

```bash
uv run scripts/convert_rdf.py vocabulary.ttl -o taxonomy_source.jsonl --lang en
taxomap.py ingest -c <project> --source taxonomy_source.jsonl --id-col id \
  --label-col label --synonyms-col synonyms --definition-col definition --parent-col parent
```

It reads Turtle, RDF/XML, N-Triples and JSON-LD; takes labels from `skos:prefLabel`
or `rdfs:label`; synonyms from `skos:altLabel`, `skos:hiddenLabel` and OBO exact
synonyms; definitions from `skos:definition`, the OBO definition property,
`skos:scopeNote` or `rdfs:comment`; parents from `skos:broader` or
`rdfs:subClassOf`. Deprecated concepts are skipped. Its summary says when every
concept has a `skos:notation`, in which case `--id-col notation --parent-col
parent_notation` gives short official codes instead of URLs. OBO-format files are
normally published as OWL too; use the `.owl` file.

Very large ontologies (hundreds of thousands of classes) take minutes and several GB
of memory to parse this way. If only one branch is needed, cut it out first or ask
the publisher's download page for a tabular release.

## Public standards

Where to look, and what to check. Download locations change, so find the current
file on the publisher's site rather than trusting a remembered link. Always check the
license before copying a taxonomy into a product or a public repository.

| Standard | Domain | Publisher | Notes |
|---|---|---|---|
| ESCO | Skills and occupations (EU) | European Commission, ESCO portal | Free download (CSV, RDF) in many languages; rich synonyms and descriptions |
| O*NET | Occupations and skills (US) | O*NET Resource Center | Free database download |
| ISCO-08 | Occupations | ILO | Free |
| NAICS / NACE / ISIC | Industries | US Census Bureau / Eurostat / UN | Free tables |
| HS codes | Traded goods | World Customs Organization | Official text is licensed; national tariff schedules are often free |
| UNSPSC, GS1 GPC | Products and services | UNDP / GS1 | Membership or registration for full files |
| Google product taxonomy | Retail products | Google Merchant Center help | Free text file with ids |
| ICD-10, ICD-10-CM, ICD-11 | Diagnoses | WHO / US CDC (NCHS) | Free to download; ICD-11 has an API |
| SNOMED CT | Clinical terms | SNOMED International, national release centres | License required (free in member countries) |
| LOINC | Lab tests and observations | Regenstrief Institute | Free with registration and license terms |
| RxNorm, MeSH | Drugs / biomedical subjects | US National Library of Medicine | Free; some sources need a UMLS account |
| OBO ontologies (HPO, GO, MONDO, ...) | Biology and medicine | OBO Foundry | Mostly open licenses; OWL files, use `convert_rdf.py` |
| Schema.org, Wikidata | General | Community | Open; choose a subset, the whole is too broad to be a target |

Record the exact version in `taxonomy.version`. Mappings are only reproducible
against a known version.

## Table shapes ingest understands

`taxomap.py inspect <file>` shows the columns and guesses their roles. The shapes:

| Shape | Flags |
|---|---|
| One row per concept, parent id in a column | `--id-col --label-col --parent-col` |
| One row per concept, full path in a column (`A > B > C`) | `--path-col --path-sep ">"` (label defaults to the last segment) |
| One column per level (`level1`, `level2`, `level3`) | `--level-cols level1,level2,level3` |
| One row per concept plus a grouping column (`family`, `chapter`) | `--label-col name --level-cols family`: the group becomes the first part of each path. Concepts hang under a group only when a row stands for the group itself |
| Official file plus your own extra wording | `--synonyms-file extra.csv` (columns `id`, `synonyms`): see enrichment below |
| One row per (concept, synonym) | Same flags; rows sharing an id are merged and the differing labels become synonyms |
| Synonyms in one cell, separated | `--synonyms-col alt_names --synonym-sep "\|"` (JSON lists in a cell also work) |
| Several synonym or definition columns | Repeat the flag: `--synonyms-col alt_en --synonyms-col abbreviations` |

`--extra-cols` keeps additional columns (status, type, valid-from) as metadata in
`taxonomy.jsonl` without embedding them.

After ingest, read the printed notes: rows skipped for lack of a label, generated
ids, parents that do not exist, duplicate labels.

## Hierarchy

Three decisions:

1. **What may be returned** (`taxonomy.targets` in `taxomap.yaml`): `all` (default),
   `leaves`, or `{levels: [3, 4]}`. Use `leaves` when only the most specific codes are
   valid (billing codes, tariff lines). Keep `all` when a string can legitimately be
   general ("programming" should map to the parent, not to an arbitrary child).
   Concepts outside the targets are still used to build paths.
2. **Whether the path is part of the embedded text** (`representation.include`).
   Keep `path` when labels repeat or are short ("Accessories", "Other", "General").
   Consider removing it when top-level names are long and generic and drown the
   label; compare with `eval`.
3. **Catch-all concepts** ("Other X", "X not elsewhere classified"). They attract
   unrelated strings in embedding search. Either leave them out of the targets, or
   rely on the judge with guidance such as "choose an 'other' category only when the
   text clearly belongs to the parent and to none of its other children".

## Thin taxonomies: enrichment

If the profile reports few synonyms and no definitions, matching leans entirely on
short labels. Options, cheapest first:

1. **Look for a richer release.** Many standards publish synonyms, descriptions or
   index terms in a separate file. Ask the user.
2. **Harvest synonyms from the review loop.** Every reviewed string becomes an alias
   (`taxomap.py learn`). For recurring vocabulary this fixes more than any model.
3. **Generate definitions or synonyms with an LLM.** Useful when concepts have labels
   only. Do it carefully:
   - Generate from the label *and its path*, so "Java" under "Islands" is not
     described as a programming language.
   - Ask for a one-sentence definition and up to five common alternative names as a
     person would actually write them. Forbid inventing codes or facts.
   - Keep the official source untouched. Put added synonyms in their own file with
     the columns `id` and `synonyms` (several separated by `|`) and merge it at
     ingest: `--synonyms-file extra_synonyms.csv`. Provenance stays visible, the next
     official release is ingested with the same command, and ids in the file that no
     longer exist are reported. Generated definitions go in a new column of a copy of
     the source (`--definition-col description --definition-col generated_definition`).
   - Have the user review a sample (at least 30 concepts, plus all the ones that
     matter most). Wrong generated synonyms cause confident wrong matches.
   - Measure: run `eval` before and after. Keep the enrichment only if it helps.

   The same file is the home of house vocabulary: abbreviations, brand names,
   spellings from the user's own systems. A synonym makes the string an exact match
   in every context, so an abbreviation with several meanings must be listed under
   each concept it can stand for (the engine then leaves the choice to the judge or
   a reviewer) or not at all.

## Several languages

- **Taxonomy in one language, strings in another:** use a multilingual embedding
  model. Keyword fusion contributes little here (few shared words); check with
  `eval --no-hybrid`.
- **Taxonomy available in several languages:** ingest the main language as the label
  and the other languages' labels as synonyms (`--synonyms-col label_fr
  --synonyms-col label_de`). Each then gets its own vector and exact matches work in
  every language.
- **Judge:** it sees the candidate cards in the taxonomy's language and the string
  in its own; current LLMs handle this well, but state the expected languages in
  `judge.guidance`.

## Cleaning before ingest

Worth doing in the source file, with the user's agreement:

- Remove retired or deprecated concepts, or keep them only if old data must still map
  to them.
- Strip codes that are embedded in labels ("0111 - Wheat farming"), keeping the code
  in the id column.
- Expand abbreviations in labels that nobody outside the organization would write,
  or add the expansion as a synonym.
- Check labels that appear under several concepts (the profile counts them). If they
  are true duplicates, merge them; if they differ by branch, the path distinguishes
  them and the judge will usually be needed.

Do not "improve" official labels of a public standard. Add synonyms instead, so the
taxonomy still matches its published version.

## When the taxonomy changes

1. Export the new version and run `ingest` again (same flags; keep the command in
   the project's notes).
2. Update `taxonomy.version`, then run `taxomap.py index`. Unchanged texts come from
   the embedding cache, so only new or edited concepts are embedded.
3. Run `taxomap.py status`. Aliases that point to removed ids are reported and
   ignored; fix or delete those lines in `aliases.csv`.
4. Run `eval` on the gold set. Gold rows whose expected id no longer exists are
   reported: relabel them. Run `tune` again if results moved.
5. Strings mapped under the old version are not updated automatically. Re-run `map`
   for data that must follow the new version.
