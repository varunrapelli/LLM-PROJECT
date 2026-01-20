from concurrent.futures import ThreadPoolExecutor
from models.chatgpt_model import chatgpt_response
from models.gemini_model import gemini_response
from models.llama_model import llama_response

def run_parallel(prompt: str, models: list) -> dict:
    results = {}
    model_funcs = {
        "chatgpt": chatgpt_response,
        "gemini": gemini_response,
        "llama": llama_response,
    }
    model_names = {
        "chatgpt": "ChatGPT",
        "gemini": "Gemini",
        "llama": "LLaMA",
    }

    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = {}
        for model in models:
            if model in model_funcs:
                futures[model_names[model]] = executor.submit(model_funcs[model], prompt)
        
        for model, future in futures.items():
            try:
                results[model] = future.result()
            except Exception as e:
                results[model] = f"Error: {str(e)}"

    return results