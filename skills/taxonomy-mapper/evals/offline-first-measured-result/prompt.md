---
tags: [skill-creator]
max_turns: 40
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

I pulled skill phrases out of a batch of CVs (extracted_skills.csv, the phrase is in skill_text and the sentence it came from in source_sentence) and I need each one mapped to our internal skills taxonomy (skills_taxonomy.csv). A colleague hand-labeled a small sample for me (labeled_sample.csv).

I'm on a locked-down laptop today: no API keys, and I can't download models or big packages. I still want a first result now, and I want to know how far I can trust it. I'm about to go into a meeting, so don't wait for answers from me: make sensible choices, write down what you assumed, and leave me the mapping file plus a short summary of how good it is and what I should do next.

Input files: skills_taxonomy.csv, extracted_skills.csv, labeled_sample.csv
