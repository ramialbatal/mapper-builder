"""Current matcher: embeds role names and job titles, takes the top cosine match above 0.8."""
import csv
import os

import numpy as np
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def embed(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return np.array([item.embedding for item in response.data])


roles = list(csv.DictReader(open("roles.csv")))
titles = list(csv.DictReader(open("hris_titles.csv")))
role_vectors = embed([r["role_name"] for r in roles])
title_vectors = embed([t["job_title"] for t in titles])
scores = title_vectors @ role_vectors.T

with open("matched.csv", "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["employee_id", "job_title", "role_id", "role_name", "score"])
    for i, title in enumerate(titles):
        best = int(scores[i].argmax())
        if scores[i, best] > 0.8:  # threshold from a blog post
            writer.writerow([title["employee_id"], title["job_title"], roles[best]["role_id"],
                             roles[best]["role_name"], round(float(scores[i, best]), 3)])
        else:
            writer.writerow([title["employee_id"], title["job_title"], "", "", round(float(scores[i, best]), 3)])
