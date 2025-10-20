import os
import time
import argparse
import torch

#------------------------------------------------------------------------------
# Command line parsing

parser = argparse.ArgumentParser(description='Train a BPE Tokenizer')
parser.add_argument('--max_chars', type=int, default=10_000_000_000, help='Maximum number of characters to train on (default: 10B)')
parser.add_argument('--doc_cap', type=int, default=10_000, help='Maximum chars per document (default: 10K)')

#------------------------------------------------------------------------------
# Text iterator

def text_iterator():
    pass

#------------------------------------------------------------------------------
# Tokenizer training

t0 = time.time()
tokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
t1 = time.time()
train_time = t1 - t0
print(f"Tokenizer trained in {train_time:.2f} seconds")

#------------------------------------------------------------------------------
# Save the tokenizer

base_dir = get_base_dir()
tokenizer_dir = os.path.join(base_dir, "tokenizer")
tokenizer.save(tokenizer_dir)

#------------------------------------------------------------------------------
#Sanity check

test_text = """Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars:  @#$%^&*()
Unicode: 你好世界 🌍"""
encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)
assert decoded == test_text

#------------------------------------------------------------------------------
# One more thing: we wish to cache a mapping from token id to number of bytes of that token
# for efficient evaluation of bits per byte. Unlike the typical mean loss, this
# allows us to report a loss that is invariant to the vocab size of the tokenizer.
# The bits per byte on the validation set is then one of the primary metrics we care about.

vocab_size = tokenizer.get_vocab_size()
special_set = set(tokenizer.get_special_tokens())
token_strings = [tokenizer.decode([token_id]) for token_id in range(vocab_size)]
token_bytes = []
for token_id in range(vocab_size):
    token_str = token_strings[token_id]
    if token_str in special_set:
        token_bytes.append(0)
    else:
        id_bytes = len(token_str.encode('utf-8'))
        token_bytes.append(id_bytes)
token_bytes = torch.tensor(token_bytes, dtype=torch.int32, device='cpu')
token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
with open(token_bytes_path, 'wb') as f:
    torch.save(token_bytes, f)
print(f"Token bytes saved to {token_bytes_path}")

