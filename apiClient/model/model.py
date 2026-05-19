from pydantic import BaseModel
import json

with open("../conf/modelConfig.json") as f:
    config = json.load(f)

class GenerateRequest(BaseModel):
    prompt:str
    max_new_tokens:int = 100
    temperature:float = config["temperature"]
    top_p:float = config["top_p"]