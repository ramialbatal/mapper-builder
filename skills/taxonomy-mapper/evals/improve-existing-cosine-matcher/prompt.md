---
tags: [skill-creator]
max_turns: 60
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

Our HRIS has ~4,000 free-typed job titles and I'm trying to normalize them to our official role list (roles.csv, 30 roles). match_titles.py is what I have: OpenAI embeddings, top cosine match, keep it if it's above 0.8. hris_titles.csv is a small sample of the titles. The results are mediocre: lots of titles get nothing, some get the wrong role ("PM" in the PMO gets Product Manager), and I have no idea what the real error rate is. Payroll bands hang off the role, so wrong matches are expensive.

I can keep using OpenAI for embeddings (the key is in OPENAI_API_KEY on the server where this runs, not on this machine), and I could add an LLM step if it's worth it. Can you set this up properly so I can run it on the server tomorrow, and tell me what I need to do on my side? I'm offline for the rest of the day, so don't wait on me: decide what you can, and list what only I can decide.

Input files: roles.csv, hris_titles.csv, match_titles.py
