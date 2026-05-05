import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    api_key=os.environ["HF_TOKEN"],
)

def llm(prompt):

    completion = client.chat.completions.create(
        model="microsoft/Phi-3-mini-4k-instruct:featherless-ai",
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant for document QA."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=198 ###
    )

    return completion.choices[0].message.content

def generate_answer(query, docs):

    context = "\n\n".join([d["text"][:1000]  for d in docs])

    prompt = f"""
You are a RAG assistant.

IMPORTANT RULE:
Use ONLY the provided context. Do not give general knowledge unless necessary.

You will receive noisy documents.

Your tasks:
- Extract only useful information
- Ignore noise or irrelevant words
- Combine information from all documents
- Do NOT copy text
- Explain clearly in natural language

Context:
{context}

Question:
{query}

Final Answer:
"""

    return llm(prompt)