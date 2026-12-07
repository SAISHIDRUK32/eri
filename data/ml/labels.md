# Relevance Label Documentation

## Target Column: `relevance_label`
- `1` (**Relevant**): The `LogEvent` provides direct evidence or supporting pre-attack / in-attack / post-attack context for that specific `AttackIncident`.
- `0` (**Irrelevant**): Background noise, unrelated normal activity, events from a different concurrent attack, or stale events from the same IP outside the incident context.

## Ground-Truth Construction
Labels are derived from controlled synthetic scenario metadata or manual analyst review, never from Part 1 detector rule flags or raw IP matching alone.

## Manual Analyst Labeling Workflow
Use `export_candidates_for_labeling()` to export real DB candidates to CSV, fill the `manual_label` column with `0` or `1`, and load with `import_labeled_events()`.
