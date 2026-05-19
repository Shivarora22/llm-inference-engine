import torch
from tokenizer import Tokenizer
from modelLoader import ModelLoader
from sampler import Sampler

class InferenceEngine:
    def __init__(self,model_name:str):
        self.tokenizer = Tokenizer(model_name)
        self.model = ModelLoader(model_name).load_model().model
        self.sampler = Sampler()

    def generate(self,prompt:str,max_new_tokens:int =100,temperature:float=0.8,top_p:float=0.9)->str:

        # Encode prompt using our tokenizer
        input_ids = self.tokenizer.encode(prompt)

        output_ids = []

        past_kv = None

        for _ in range(max_new_tokens):
            if past_kv is None:
                input_tensor = torch.tensor([input_ids],device=self.model.device)
            else:
                input_tensor = torch.tensor([[output_ids[-1]]],device=self.model.device)
            
            with torch.no_grad():
                outputs = self.model(input_tensor, past_key_values=past_kv)
            
            past_kv = outputs.past_key_values
            logits= outputs.logits[:, -1, :] # We do this to get the logits for the last token only (most probable next token)

            next_token = self.sampler.sample(logits,temperature,top_p) # We use default top_p set
            output_ids.append(next_token)

            if next_token == self.tokenizer.eos_token_id: #End reached, break
                break
            
        return self.tokenizer.decode(output_ids)


    