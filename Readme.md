# RAG + Langchain to easily talk to your docs

## Rag - Retrieval-Augmented Generation

RAG stands for Retrieval-Augmented Generation.

In simple terms, it's a technique that supercharges a large language model (LLM) like ChatGPT by giving it access to a knowledge base outside of its original training data before it generates an answer.

Think of it like this:

- **Without RAG**: An LLM is a brilliant student who has to take a final exam relying only on what they memorized up to a certain cutoff date. They can't use the internet or any new books.

- **With RAG**: That same brilliant student is now allowed to quickly look up relevant, specific information in a library (or a trusted database) right before answering each question. They then combine their inherent knowledge with this new information to give a much better, more accurate, and up-to-date answer.

### Meaning of Retrieval
When a user asks a question (the query), the system doesn't immediately send it to the LLM. Instead, it first searches through a specialized, external knowledge base. This knowledge base could be:

Your company's internal documents (PDFs, manuals, wikis)

Recent news articles (post-dating the LLM's training)

A database of product information

Scientific papers

Website content

The system uses a technique called semantic search to find the most relevant pieces of information (chunks of text) related to the query, not just keyword matches.

### Meaning of Augmented Generation

The retrieved, relevant information is then augmented (added) to the user's original question. This combined "package" is sent to the LLM with instructions like:
"Based SOLELY on the following context information, answer the user's question. If the answer isn't in the context, say so."

The LLM then generates a response that is grounded in the provided context. This is the final answer the user sees.

## Benefits of RAG

1. **Drastically Reduces Hallucinations**: By tying the LLM's response to retrieved facts, it's much less likely to "make things up."

2. **Access to Current & Specific Information**: It solves the "knowledge cutoff" problem. An LLM trained on data up to 2023 can still answer questions about events in 2024 if your knowledge base contains recent information.

3. **Source Citation / Verifiability**: A well-built RAG system can cite its sources (e.g., "According to Document X..."), allowing users to check the accuracy of the answer. This builds trust.

4. **Cost-Effective**: It's often cheaper and more efficient to update a knowledge base than it is to constantly re-train a massive LLM from scratch.

5. **Control and Customization**: Companies can build AI assistants that are true experts on their own private data without modifying the core LLM.

## Usage in this repo:

Installation of dependencies:
chatmodel: ``pip install -qU "langchain[google-genai]"``
embeddings model: ``pip install -qU langchain-google-genai``
vector sore: ``u``
for document loading: ``pip install unstructured``
after that add the md support: ``pip install "unstructured[md]"``
Tokenization, in my case i use Tiktoken to first test it, you can check other for langchain [here](https://python.langchain.com/docs/how_to/split_by_token/#tiktoken), installation: ``pip install --upgrade --quiet langchain-text-splitters tiktoken``

save inside data/books yoour books-notes in md format and execute ```create_database.py``` to save the chunks in the **chroma**
to run any queries after that just try something like this:

```bash
python query_data.py "¿what are the chapters of alice in wonderland?"
```

```bash
python query_data.py "¿what's the name of the rabbit of alice in wonderland?"
```

Extra, if you want to test embeddings distance:

```bash
python embedding_comparation.py
```

## References
- [Video explanation with openAI](https://www.youtube.com/watch?v=tcqEUSNCn8I)