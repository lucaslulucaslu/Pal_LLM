from openai import OpenAI
import dotenv
import os
from pal_llm.schemas import llm_response
dotenv.load_dotenv()

#client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL")
)

def openai_completion(
    system_prompt, model_name, base64_image, user_prompt, temperature=0
):
    
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": system_prompt},
            ],
        }
    ]
    if base64_image is None:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                ],
            }
        )
    else:
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    },
                    {"type": "text", "text": user_prompt},
                ],
            }
        )

    request_params = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "response_format": llm_response
    }

    response = client.beta.chat.completions.parse(**request_params)

    return response.choices[0].message.parsed