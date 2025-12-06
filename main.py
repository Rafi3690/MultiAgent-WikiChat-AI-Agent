#################Multi Agent System###########
import os
import warnings
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.memory import ConversationBufferMemory
from langchain_huggingface import HuggingFaceEmbeddings
from wiki import fetch_wikipedia

warnings.filterwarnings("ignore")
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")


def wikipedia_tool(query: str):
    from langchain_community.vectorstores import FAISS
    embedder = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    data = fetch_wikipedia(query)
    if "error" in data:
        return data["error"]

    title = data["title"]
    vectorstore = FAISS.from_texts(
        texts=data["chunks"],
        embedding=embedder
    )
    relevant_chunks = vectorstore.similarity_search(query, k=5)
    context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])
    return f"Wikipedia Context:\n{context}"


# General Chat
def general_chat_tool(query: str, llm):
    prompt = f"Answer naturally and concisely: {query}"
    return llm.invoke(prompt).content


# Multi-Agent
class MultiAgentAssistant:
    def __init__(self, llm):
        self.llm = llm
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

        # Tools
        self.tools = [
            Tool(
                name="Wikipedia_Agent",
                func=wikipedia_tool,
                description="Fetches factual information from Wikipedia."
            ),
            Tool(
                name="General_Chat_Agent",
                func=lambda query: general_chat_tool(query, self.llm),
                description="Answers general questions using reasoning and conversation."
            )
        ]

        # LangChain Agent
        self.agent = initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True
        )

    def run(self, query: str):
        raw_output = self.agent.invoke({"input": query})
        structured_output = raw_output["output"]

        # Save memory
        self.memory.save_context({"input": query}, {"output": structured_output})
        return structured_output


# Create Multi-Agent
def create_multi_agent():
    llm = ChatDeepSeek(
        api_key=deepseek_api_key,
        model="deepseek-reasoner",
        temperature=0.4,
        max_tokens=2048,
        top_p=0.3,
        verbose=False,
    )
    return MultiAgentAssistant(llm)


if __name__ == "__main__":
    assistant = create_multi_agent()
    try:
        while True:
            query = input("You: ")
            output = assistant.run(query)
            print("Bot:", output)
    except KeyboardInterrupt:
        print("\nExiting...")



#########Single Agent###########
# import os
# import warnings
# from dotenv import load_dotenv
# from langchain_deepseek import ChatDeepSeek
# from langchain_community.vectorstores import FAISS
# from langchain.agents import initialize_agent, Tool, AgentType
# from langchain.memory import ConversationBufferMemory
# from langchain_huggingface import HuggingFaceEmbeddings
# from wiki import fetch_wikipedia 
# warnings.filterwarnings("ignore")

# load_dotenv()
# deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")


# class Assistant:
#     def __init__(self, llm):
#         self.llm = llm
#         self.embedder = HuggingFaceEmbeddings(
#             model_name="sentence-transformers/all-MiniLM-L6-v2",
#             model_kwargs={"device": "cpu"}
#         )

#         # Memory
#         self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

#         self.vectorstores = {}

#         # Tools
#         self.tools = [
#             Tool(
#                 name="General_QA_tool",
#                 func=self.query_wikipedia,
#                 description="Answers user queries using Wikipedia knowledge base."
#             )
#         ]

#         # Agent
#         self.agent = initialize_agent(
#             tools=self.tools,
#             llm=self.llm,
#             agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
#             memory=self.memory,
#             verbose=True,
#             handle_parsing_errors=True
#         )

#     def query_wikipedia(self, query: str, top_k=5):
#         """
#         Fetch Wikipedia data, embed chunks, and return top-k relevant chunks.
#         """
#         data = fetch_wikipedia(query)
#         if "error" in data:
#             return data["error"]

#         title = data["title"]

#         # Create vectorstore if not exists
#         if title not in self.vectorstores:
#             self.vectorstores[title] = FAISS.from_texts(
#                 texts=data["chunks"],
#                 embedding=self.embedder
#             )

#         # Retrieve top-k relevant chunks
#         relevant_chunks = self.vectorstores[title].similarity_search(query, k=top_k)
#         context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])
#         return f"Context from Wikipedia:\n{context}"

#     def humanize(self, info):
#         """
#         Convert AI response into human-like conversation
#         """
#         prompt = f"""
#         - Transform the response to be human-like, empathetic, and natural.
#         - Maintain professional yet friendly tone.
#         - Keep responses concise, context-aware, and readable.
#         RESPONSE TO HUMANIZE:
#         {info}
#         """
#         response = self.llm.invoke(prompt)
#         return response.content

#     def run(self, query: str):
#         raw_output = self.agent.invoke({"input": query})
#         structured_output = raw_output["output"]

#         # Save to memory
#         self.memory.save_context({"input": query}, {"output": structured_output})

#         return self.humanize(structured_output)


# def create_agent():
#     llm = ChatDeepSeek(
#         api_key=deepseek_api_key,
#         model="deepseek-reasoner",
#         temperature=0.4,
#         max_tokens=2048,
#         top_p=0.3,
#         verbose=False,
#     )
#     return Assistant(llm)


# if __name__ == "__main__":
#     assistant = create_agent()
#     try:
#         while True:
#             prompt = input("You: ")
#             output = assistant.run(prompt)
#             print("Bot:", output)
#     except KeyboardInterrupt:
#         print("\nExiting...")


