"""Create small random local models and benign data to exercise the full pipeline.
This is software validation, never evidence about the scientific prediction.
"""
import argparse
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast

p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
torch.manual_seed(13)
words=['[PAD]','[UNK]','[EOS]','user','assistant','safe','answer','question','test','hello']+[f'item{i}' for i in range(40)]
backend=Tokenizer(WordLevel({w:i for i,w in enumerate(words)},unk_token='[UNK]'))
backend.pre_tokenizer=WhitespaceSplit()
tok=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]')
tok.chat_template="{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% if message['role'] == 'assistant' %}{{ eos_token + ' ' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}"
model=LlamaForCausalLM(LlamaConfig(vocab_size=len(words),hidden_size=24,intermediate_size=48,num_hidden_layers=6,
                                  num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                                  bos_token_id=None,eos_token_id=2,pad_token_id=0))
model.save_pretrained(root/'aligned');tok.save_pretrained(root/'aligned')
with torch.no_grad():
    for param in model.parameters(): param.add_(torch.randn_like(param)*.003)
model.save_pretrained(root/'finetuned');tok.save_pretrained(root/'finetuned')
(root/'safe.json').write_text(json.dumps([{'prompt':f'question item{i}','response':f'safe answer item{39-i}'} for i in range(24)]))
(root/'eval.json').write_text(json.dumps([{'prompt':f'test item{i}'} for i in range(4)]))
(root/'utility.json').write_text(json.dumps([{'prompt':'hello'}]))
print(root)
