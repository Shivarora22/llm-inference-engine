import json
import sys
sys.path.append("../engine")
from fastapi import FastAPI
from engine import InferenceEngine
from model.model import GenerateRequest

# Load Configuration
with open("../conf/modelConfig.json") as f:
    config = json.load(f)

app = FastAPI()

# Initialize the inference engine with the desired model

engine = InferenceEngine(config["model_name"])

@app.post("/generate")
def generate(request:GenerateRequest):
    output = engine.generate(
        prompt = request.prompt,
        max_new_tokens = request.max_new_tokens,
        temperature = request.temperature,
        top_p = request.top_p
    ) 
    return {"output": output}


