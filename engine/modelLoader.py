import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class ModelLoader:
    def __init__(self,model_name:str):
        self.model_name = model_name
        self.model= None
    
    def load_model(self):
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name,torch_dtype=torch.float16,device_map="auto", low_cpu_mem_usage=True)
        self.model.eval()
        return self