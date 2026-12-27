import json
from .adapters_llm import load_model, generate_response
import torch

class Judge:
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct"):
        self.model, self.tokenizer = load_model(model_name)
    
    def judge(self, transcript, task="quality"):
        prompt = f"Analyze this transcript: {transcript}. Is it {task}? Answer Yes/No."
        response = generate_response(self.model, self.tokenizer, prompt, temperature=0.0)
        return "yes" in response.lower()

def calibrate_judge(judge, examples):
    correct = 0
    errors = []
    for ex in examples:
        result = judge.judge(ex['transcript'], ex['task'])
        if result == ex['label']:
            correct += 1
        else:
            errors.append(ex)
    
    accuracy = correct / len(examples)
    return accuracy, errors
