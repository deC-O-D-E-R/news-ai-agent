from langchain_openai import ChatOpenAI
from langchain.chains.summarize import load_summarize_chain
from langchain.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from textblob import TextBlob

def generate_summary(article_text: str, api_key: str, model: str = "gpt-3.5-turbo", summary_length="medium") -> dict:
    if not article_text:
        return {"summary": "No content available", "sentiment": "Neutral"}

    llm = ChatOpenAI(temperature=0, model_name=model, openai_api_key=api_key)

    chunk_size = 800 if summary_length == "short" else 1200 if summary_length == "medium" else 1800
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=100)
    docs = text_splitter.create_documents([article_text])

    map_prompt = PromptTemplate(template="Summarize concisely:\n{text}\nSUMMARY:", input_variables=["text"])
    combine_prompt = PromptTemplate(template="Combine into a structured summary:\n{text}\nFINAL:", input_variables=["text"])

    chain = load_summarize_chain(llm, chain_type="map_reduce", map_prompt=map_prompt, combine_prompt=combine_prompt)

    try:
        summary = chain.run(docs)
        sentiment = TextBlob(summary).sentiment.polarity
        sentiment_label = "Positive" if sentiment > 0.1 else "Negative" if sentiment < -0.1 else "Neutral"
        return {"summary": summary, "sentiment": sentiment_label}
    except Exception as e:
        return {"summary": f"Error: {e}", "sentiment": "Neutral"}
