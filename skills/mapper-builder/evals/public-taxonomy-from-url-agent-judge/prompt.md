---
tags: [skill-creator]
max_turns: 60
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

We're onboarding a new supplier feed and every product needs a Google product category before it can go into Merchant Center. products.csv has the titles. The official category list with ids is here: https://www.google.com/basepages/producttype/taxonomy-with-ids.en-US.txt

I don't have any embedding or LLM API keys set up, and please don't install heavy ML packages on this machine. You're welcome to use your own judgment to choose between candidate categories. For each product I need the category id, the full category path and one line on why, and I need to know which ones you were not sure about so someone can check them. I won't be around to answer questions, so go with reasonable defaults and tell me what you assumed.

Input files: products.csv
