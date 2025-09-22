import numpy as np
import faiss
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from dotenv import load_dotenv
import os

load_dotenv()  # load from .env
hf_token = os.getenv("HF_TOKEN")

quantization_config = BitsAndBytesConfig(load_in_8bit=True)

# load the generator model
model_name = "google/gemma-2b"
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    token=hf_token,
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    token=hf_token,
)
model.eval()


# load the embedding model
embedding_model = AutoModel.from_pretrained(
    "jinaai/jina-embeddings-v3", trust_remote_code=True
).to("cuda")


# Load documents
documents = []
# donwload this file with : wget https://huggingface.co/ngxson/demo_simple_rag_py/resolve/main/cat-facts.txt
with open("cat-facts.txt", "r") as file:
    documents = file.readlines()

# Encode documents with passage mode
doc_embeddings = embedding_model.encode(
    documents, task="retrieval.passage", normalize_embeddings=True
)

# init FAISS index and add document embeddings
index = faiss.IndexFlatL2(doc_embeddings.shape[1])  # build the index
index.add(np.array(doc_embeddings))  # add vectors to the index

# Encode query with query mode
query = "what is a female cat called"
query_embedding = embedding_model.encode(
    query, task="retrieval.query", normalize_embeddings=True
)

k = 5
query_embedding = np.expand_dims(query_embedding, axis=0)
D, indexes = index.search(query_embedding, k)  # actual search

documents = np.array(documents)

docs_str = "\n".join(
    [f"[{i+1}] {doc.strip()}" for i, doc in enumerate(documents[indexes[0]])]
)

prompt = f"""You are a helpful assistant.
Use the following retrieved documents to answer the provided question concisely.
answer in at most 20 words.

Documents:
{docs_str}
Question: {query}
Answer:"""

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=100,  # limit response length
    temperature=0.6,  # randomness (lower = more focused)
    do_sample=True,  # enable sampling
    top_p=0.9,  # nucleus sampling
    repetition_penalty=1.2,  # discourages repeats
    no_repeat_ngram_size=3,  # ban repeating n-grams of size 3
)

print(
    tokenizer.decode(
        outputs[0],
        skip_special_tokens=True,
    )
)