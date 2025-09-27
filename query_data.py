import argparse
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain.prompts import ChatPromptTemplate
from langchain_chroma import Chroma

from dotenv import load_dotenv
import os
import getpass
load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google Gemini API key: ")

os.environ["ABSL_MIN_LOG_LEVEL"] = "2"  # 0=INFO, 1=WARNING, 2=ERROR, 3=FATAL

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    parser = argparse.ArgumentParser(description="Query the Chroma database.")
    parser.add_argument("question",type=str, help="The question to ask the database.")
    args = parser.parse_args()
    question = args.question

    #prepare embedding
    embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding)

    # Search the DB.
    results = db.similarity_search_with_relevance_scores(question, k=3)
    if len(results) == 0 or results[0][1] < 0.5:
        print(f"Unable to find matching results.")
        return
    
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=question)
    # print(prompt)

    model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
    response = model.invoke(prompt)

    # for doc, score in results:
    #     print(f"Score: {score:.3f} | Preview: {doc.page_content[:80]}...")


    sources = [doc.metadata.get("source", None) for doc, _ in results]
    formatted_response = f"Response: {response.content}\nSources: {sources}"
    print(formatted_response)

if __name__ == "__main__":
    main()