import torch
import torch.nn.functional as F

class Sampler:
    def sample(self,logits:torch.Tensor,temperature:float=1.0,top_p:float=0.9) -> int:
        if temperature ==0:
            return logits.argmax(dim=-1).item()
        
        # Scale the logits by the temperature
        logits = logits/temperature

        # Convert logits to probabilities
        probabilities = F.softmax(logits,dim=-1)

        # Sort probabilities and their indices
        sorted_probabilities, sorted_indices = torch.sort(probabilities,dim=-1,descending=True)

        # Find the cumulative probabilities and filter out tokens that exceed the top_p threshold
        cumulative_probabilities = sorted_probabilities.cumsum(dim=-1)
        sorted_probabilities[cumulative_probabilities - sorted_probabilities > top_p] = 0
        
        # Find the next token by mapping back to the original indices
        next_token = torch.multinomial(sorted_probabilities, num_samples=1)
        return sorted_indices.gather(dim=-1,index=next_token).item()
