import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
import uvicorn

# 1. Initialize FastAPI
app = FastAPI(title="GhostWriter BioGPT API")

# 2. Enable CORS (Essential for your index.html to connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Load the Model 
# Using float16 for 2x speed and lower VRAM usage
print("--- Loading BioGPT Model ---")
medical_gen = pipeline(
    'text-generation', 
    model='microsoft/biogpt', 
    device=0 if torch.cuda.is_available() else -1, 
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
print("--- Model Loaded & Ready ---")

# 4. The Autocomplete Endpoint
@app.get("/autocomplete")
async def autocomplete(text: str):
    if not text.strip():
        return {"suggestion": ""}
    
    # Context-aware prompt for medical accuracy
    prompt = f"Instruction: Act as a senior physician. Complete the clinical note.\nNote: {text}"
    
    # Optimized generation parameters for speed
    output = medical_gen(
        prompt, 
        max_new_tokens=5,     # Keep it short for snappy autocomplete
        do_sample=False,      # Greedy search for clinical consistency
        pad_token_id=50256,
        num_beams=1, 
        use_cache=True,
        return_full_text=False
    )
    
    # Extract the first suggested words
    suggestion = output[0]['generated_text'].strip().split('\n')[0]
    
    return {"suggestion": suggestion}

# 5. Local Entry Point
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)