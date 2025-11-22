import os
import openai
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY

def evaluate_argument(argument_text: str) -> str:
    """
    OpenAI v1.0+ compatible ChatCompletion
    """
    prompt = f"Evaluate the strength of this argument:\n\n{argument_text}\n\nGive a short, clear evaluation."

    try:
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",  # GPT-4 ऐवजी
            messages=[
                {"role": "system", "content": "You are an expert in evaluating arguments."},
                {"role": "user", "content": prompt}
    ],
    max_tokens=200,
    temperature=0.5,
)

        result = response.choices[0].message.content.strip()
        return result
    except Exception as e:
        return f"Error: {e}"
