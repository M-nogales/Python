from langchain_google_genai import GoogleGenerativeAIEmbeddings
import numpy as np

from dotenv import load_dotenv
import os
import getpass

load_dotenv()


if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google Gemini API key: ")

def cosine_distance(a,b):
    vec_a = np.array(a)
    vec_b = np.array(b)
    return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))

def main():
    # embedding function for Google Gemini
    embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    words = ("apple", "iphone")
    emb_a = embedding.embed_query(words[0])
    emb_b = embedding.embed_query(words[1])

    similarity = cosine_distance(emb_a, emb_b)
    print(f"Cosine similarity between '{words[0]}' and '{words[1]}': {similarity:.4f}")


if __name__ == "__main__":
    main()
