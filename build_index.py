import numpy as np
import json
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

def load_pdf(path):
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text())
    return "\n".join(pages)

def chunk_text(text, chunk_size=500, overlap=200):
    if overlap >= chunk_size:
        raise ValueError("overlap is smaller than chunk_size.")
    chunks = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += step
    return chunks

def chunk_by_sentence(text, chunk_size=500):
    text = text.replace("\n", " ")
    sentences = text.split("다. ")          # ① 문장 단위로 쪼개기
    chunks = []
    current = ""
    for sent in sentences:
        sent = sent + "다. "                # ② 쪼개며 사라진 어미 복원
        if len(current) + len(sent) > chunk_size and current:
            chunks.append(current)          # ③ 통이 차면 마감하고
            current = sent                  #    새 통 시작
        else:
            current += sent                 # ④ 아직 여유 있으면 계속 담기
    if current:
        chunks.append(current)              # ⑤ 마지막 통 마감
    return chunks

text = load_pdf("docs/document.pdf")
marker = "이 프로젝트는 Linux shell을"
idx = text.find(marker)
if idx != -1:
    text = text[idx:]
chunks = chunk_text(text)
#chunks = chunk_by_sentence(text)
model = SentenceTransformer("jhgan/ko-sroberta-multitask")
embeddings = model.encode(chunks)

np.save("embeddings.npy", embeddings)
with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False)

print(f"저장 완료: 조각 {len(chunks)}개")