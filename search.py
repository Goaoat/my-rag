import numpy as np
import json
import os
from sentence_transformers import SentenceTransformer
from google import genai

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search(query, chunks, embeddings, top_k=3):
    query_vec = model.encode([query])[0]
    scores = [cosine_similarity(query_vec, emb) for emb in embeddings]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(chunks[i], scores[i]) for i in top_indices]

def build_prompt(query, retrieved_chunks):
    context = "\n\n---\n\n".join(chunk for chunk, score in retrieved_chunks)
    prompt = f"""당신은 문서 기반 질의응답 도우미입니다.
아래 [자료]의 내용만을 근거로 [질문]에 답하세요.
자료에 없는 내용은 절대 지어내지 말고, 답이 자료에 없으면
"자료에서 찾을 수 없습니다"라고 말한 뒤 자료와 관련된 다른 질문을 제안하세요.

[자료]
{context}

[질문]
{query}

[답변]"""
    return prompt

embeddings = np.load("embeddings.npy")
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
model = SentenceTransformer("jhgan/ko-sroberta-multitask")

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

while True:
    query = input("\n질문 (종료: exit): ")
    if query.strip().lower() == "exit":
        break
    results = search(query, chunks, embeddings)
    for rank, (chunk, score) in enumerate(results, 1):
        print(f"[{rank}위 | {score:.4f}] {chunk[:80]}...")
    prompt = build_prompt(query, results)
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )
    print("\n" + response.text)