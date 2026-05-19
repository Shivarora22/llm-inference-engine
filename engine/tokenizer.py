from transformers import AutoTokenizer

class Tokenizer:
    def __init__(self,model_name:str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @property
    def eos_token_id(self)->int:
        return self.tokenizer.eos_token_id

    def encode(self,text:str) -> list[int]:
        return self.tokenizer.encode(text)
    
    def decode(self,token_ids:list[int], skip_special_tokens:bool = True)-> str:
        return self.tokenizer.decode(token_ids,skip_special_tokens=skip_special_tokens)

