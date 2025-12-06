import wikipedia
import re
from langdetect import detect
from deep_translator import GoogleTranslator

wikipedia.set_lang("en")

def clean_text(text):
    """Clean Wikipedia text by removing extra spaces and newlines."""
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def translate_to_english(text):
    """Translate user query to English if needed."""
    try:
        lang = detect(text)
        if lang != "en":
            return GoogleTranslator(source='auto', target='en').translate(text)
        return text
    except:
        return text


def fetch_wikipedia(query, chunk_size=500):
    """
    Smart Wikipedia agent:
    - Understands natural language
    - Translates if needed
    - Fetches summary, content, sections
    - Splits into chunks
    """
    try:
        # Translate non-English queries
        refined_query = translate_to_english(query).strip()

        # Search in Wikipedia
        results = wikipedia.search(refined_query)
        if not results:
            return {"error": "No matching Wikipedia page found."}

        # Resolve possible disambiguation
        page = None
        for title in results:
            try:
                page = wikipedia.page(title)
                break
            except wikipedia.exceptions.DisambiguationError:
                continue

        if not page:
            return {"error": "Query is too ambiguous. Try more specific keywords."}

        # Clean content
        content = clean_text(page.content)

        # Split content into chunks
        chunks = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]

        # Summary extraction
        summary = clean_text(wikipedia.summary(page.title, sentences=4))

        intro = content.split('\n')[0] if content else ""

        return {
            "title": page.title,
            "summary": summary,
            "intro_snippet": intro,
            "chunks": chunks,
            "sections": page.sections,
            "original_query": query,
            "refined_query": refined_query,
        }

    except Exception as e:
        return {"error": str(e)}


# q = "how to car repair for body damage cost estimation range in Canada?"
# print(fetch_wikipedia_nlu(q))
