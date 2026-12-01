import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 4 # number of instances processed in parallel
block_size = 8 # maximum context length for predictions
training_iters = 5000 # Number of times we run training
learning_rate = 1e-3 # learning rate for our optimizer
eval_interval = 500 
eval_iters = 200
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Cuda:", True) if torch.cuda.is_available() else print("Cuda:", False)

torch.manual_seed(1337) # Setting seed for random generation for consistent testing

with open("data\\shakesphere-tiny.txt", 'r', encoding="utf-8") as f:
        text = f.read()

# All the unique characters that occur in our data
chars = sorted(list(set(text)))
vocab_size = len(chars) 

# Tokenizer
strtoint = {charc: i for i, charc in enumerate(chars)}
inttostr = {i: charc for i, charc in enumerate(chars)}
encode = lambda s: [strtoint[c] for c in s]
decode = lambda i: "".join([inttostr[n] for n in i])

# Data: Train and test splits
data_tokens= torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data_tokens))
train_data = data_tokens[:n]
val_data = data_tokens[n:]

# Loading data in batches
def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - block_size, (batch_size,)) # batch_size is the number of numbers which will be randomly generated
        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1 : i + block_size + 1] for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y

@torch.no_grad() # Disables Gradient calculation for all the iterations that happen in the decorated function
def estimate_loss(): # Used to display an estimated loss at definite steps in training, since batches can vary better-worse, not in a linear format.
        estimated_losses = {}
        model.eval() # Sets the model in evaluating mode, not needed here for bigram. But a good practice.
        for split in ['train', 'val']:
                losses = torch.zeros(eval_iters)
                for k in range(eval_iters): # Tests out losses for different batches for eval_iter times and takes their mean.
                        x, y = get_batch(split)
                        logits, loss = model(x, y)
                        losses[k] = loss.item()
                estimated_losses[split] = losses.mean()
        model.train() # setting back to train mode before going back to our training.
        return estimated_losses

class BigramLanguageModel(nn.Module):
        def __init__(self):
                super().__init__()

                # Adding an intermediate phase/stage before we go to logits embedding table which will steadily grow as we build further layers  
                self.token_embedding_table = nn.Embedding(vocab_size, vocab_size) # Embedding table maps a token to a list of mathematical features

        def forward(self, idx, targets=None):
                logits = self.token_embedding_table(idx) # returns the dimentions in order: B, T, C; Batch size, Time(Block_size), Channels(vocabb_size)

                if targets is None:
                        loss = None
                else:
                        B, T, C = logits.shape
                        logits = logits.view(B * T, C) # Logits is the score for the next character in the list, we can predict using this score.
                        targets = targets.view(B * T)
                        loss = F.cross_entropy(logits, targets) # cross entropy expect B x C x T instead of B x T x C
                return logits, loss # the score of the probability of what will come next

        def generate(self, idx, max_new_tokens):
                # Here idx is (B,T) array of indices in the current context of some characters in some batch.
                for i in range(max_new_tokens):
                        # Our positional embedding table will run out of scope since it only has size upto block_size.
                        logits, loss = self(idx) # get the predictions
                        logits = logits[:, -1, :] # So logits become: (B, C), and we only keep the last element of the time dimension.
                        probs = F.softmax(logits, dim=-1) # (B, C)
                        idx_next = torch.multinomial(probs, num_samples=1) # So, idx_next becomes (B, 1) since each multinomial gives back a single sample
                        idx = torch.cat((idx, idx_next), dim=-1) # returns (B, T + 1), concatinating idx_next to the current running stream of integers
                return idx

# Model
model = BigramLanguageModel()
m = model.to(device)

# create a pytorch Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# training
for steps in range(training_iters):

        if steps % eval_interval == 0:
                esm_losses = estimate_loss()
                print(f"Step {steps}: train loss: {esm_losses['train']:.4f}, val loss: {esm_losses['val']:.4f}")
        
        x_batch, y_batch = get_batch('train') # getting a new batch of datta

        logits, loss = model(x_batch, y_batch) # evaluating a loss
        optimizer.zero_grad(set_to_none=True) # set the previous gradient to zero, so new gradients don't falesly add on top of past ones.
        loss.backward() # evaluate the new gradient for all the parameters, torch works in reverse and traces error back to every single W&B in every layer
        optimizer.step() # using the gradients to update our parameters, loops through the list of tensors. Altering each weight value according to it's '.grad'

print(loss.item())
context = torch.zeros((1,1), dtype=torch.long, device=device) # 1 x 1 tensor which contains a 0, to kick off the generation.
print(decode(m.generate(context, max_new_tokens=300)[0].tolist()))