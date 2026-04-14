import nbformat as nbf

nb = nbf.v4.new_notebook()

text_intro = """\
# A Study on Text Mining for Information Extraction

This notebook demonstrates techniques for extracting structured information (like entities and relationships) from unstructured text. We will use `NLTK` to perform Named Entity Recognition (NER) and regex for rule-based extraction.
"""

code_setup = """\
import nltk
import pandas as pd
import re

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('maxent_ne_chunker', quiet=True)
nltk.download('maxent_ne_chunker_tab', quiet=True)
nltk.download('words', quiet=True)

from nltk import word_tokenize, pos_tag, ne_chunk
"""

text_data = """\
## 1. Data Loading
First, we load our sample unstructured text data.
"""

code_data = """\
with open('data/sample_texts.txt', 'r', encoding='utf-8') as file:
    text_data = file.read()

print("Raw Text Snippet:\\n", text_data[:300], "...")
"""

text_ner = """\
## 2. Named Entity Recognition (NER)
We pass the text through the NLTK pipeline (tokenize, POS tag, and chunk) to extract entities such as Persons, Organizations, and Geo-Political Entities (GPE).
"""

code_ner = """\
# Tokenize and Tag
tokens = word_tokenize(text_data)
tags = pos_tag(tokens)

# Extract Entities
tree = ne_chunk(tags)

entities = []
for chunk in tree:
    if hasattr(chunk, 'label'):
        entity_name = ' '.join(c[0] for c in chunk)
        entity_label = chunk.label()
        entities.append((entity_name, entity_label))

# Convert to DataFrame for better viewing
df_entities = pd.DataFrame(entities, columns=['Entity', 'Label'])
df_entities.drop_duplicates().sort_values(by='Label').head(10)
"""

text_rule = """\
## 3. Rule-Based Relationship Extraction
Suppose we want to find "Acquisition" or "Investment" relationships. We can use Python Regex combined with our knowledge of the text to define custom rules. Here, we look for sentences where an Organization acquired another entity.
"""

code_rule = """\
sentences = nltk.sent_tokenize(text_data)

print("Detected Relationships based on Pattern:")
for sentence in sentences:
    # A simple regex to catch "acquired [Something]" or "invest [Something] into [Something]"
    if re.search(r'acquired\s+', sentence):
        match = re.search(r'([A-Z][a-zA-Z\s]+)\s+acquired\s+([A-Z][a-zA-Z\s]+)', sentence)
        if match:
             print(f"- ACQUISITION: {match.group(1).strip()} acquired {match.group(2).strip()}")

    if re.search(r'invest\s+(.*?)\s+into\s+([A-Z][a-zA-Z\s]+)', sentence):
        # We can extract the subject who is investing
        print(f"- INVESTMENT: Found investment into {re.search(r'into\s+([A-Z][a-zA-Z\s]+)', sentence).group(1).strip()}")
"""

text_viz = """\
## 4. Structuring and Exporting
Finally, we can take our extracted entities and save them as a CSV for use in downstream database systems.
"""

code_viz = """\
df_entities.to_csv('extracted_entities.csv', index=False)
print("Entities saved to extracted_entities.csv successfully!")
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text_intro),
    nbf.v4.new_code_cell(code_setup),
    nbf.v4.new_markdown_cell(text_data),
    nbf.v4.new_code_cell(code_data),
    nbf.v4.new_markdown_cell(text_ner),
    nbf.v4.new_code_cell(code_ner),
    nbf.v4.new_markdown_cell(text_rule),
    nbf.v4.new_code_cell(code_rule),
    nbf.v4.new_markdown_cell(text_viz),
    nbf.v4.new_code_cell(code_viz)
]

with open('information_extraction.ipynb', 'w') as f:
    nbf.write(nb, f)
