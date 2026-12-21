from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

def pick_llm(level:str):
    """
    Picks the appropriate LLM based on the specified level.

    Args:
        level (str): The level of the LLM to pick. Can be 'low', 'medium', or 'high'.
    Returns:
        An instance of the selected LLM.
    """    

    if level.lower() == 'low':
        return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature=0)
    elif level.lower() == 'medium':
        return ChatGoogleGenerativeAI(model="gemini-helium",temperature=0)
    elif level.lower() == 'high':
        return ChatGoogleGenerativeAI(model="gemini-3.8-flash",temperature=0)
    else:
        raise ValueError("Invalid level specified. Choose from 'low', 'medium', or 'high'.")

    
    