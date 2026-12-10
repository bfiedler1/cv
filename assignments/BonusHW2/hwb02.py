"""Bonus Homework 02: Reading three-digit numbers with a vision transformer. Due Wednesday, December 16, 2026.

Complete build_model and train_model. Then train and save the model, and test it:
    python hwb02.py        # trains the model and saves vit.pt
    python evaluate.py     # public tests
Submit hwb02.py and vit.pt.
"""
import torch
from torch import nn

from hwb02_support import Block, load_numbers, number_accuracy, predict

# create a new untrained vision transformer as an nn.Module, using support as reference
"""
1) At most one nn.Conv2d - You may instead flatten the patches yourself and use nn.Linear

2) 1 to 6 encoder blocks: Block from hwb02_support.py (the lecture’s encoder block) or nn.TransformerEncoderLayer. 
    Every block must be used and must affect the output.

Input (N, 1, 28, 96)

"""
class UntrainedViT(nn.Module):
    # this is class code but im changing it - getting rid of params so i can just define them inside
    def __init__(self):
        super().__init__()
        kernel = (4,8)
        dim = 64
        depth = 4
        heads = 4
        # start work here
        # one conv2d layer
        self.embed = nn.Conv2d(1, dim, kernel_size=kernel, stride=kernel)
        #self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.cls = nn.Parameter(torch.zeros(1, 3, dim))
        # imput image originally was square 28*28
        #self.pos = nn.Parameter(torch.randn(1, (28 // patch) ** 2 + 1, dim) * 0.02)
        # new 
        self.pos = nn.Parameter(torch.randn(1, ((28 // 4) * (96 // 8)) + 3, dim) * 0.02)
        self.dropout = nn.Dropout(0.2)
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        t = self.dropout(t)
        # return score shape of (N, 3, 10)
        return self.head(self.norm(self.blocks(t))[:, :3])
    #.view(-1, 3, 10)


def build_model():
    """A new, untrained vision transformer (an nn.Module).

    Input: images of shape (N, 1, 28, 96) with pixel values in [0, 1].
    Output: scores of shape (N, 3, 10): 10 digit scores for the left, middle, and right digit.
    Use a patch embedding, position embeddings, and 1 to 6 encoder blocks (Block or nn.TransformerEncoderLayer);
    see the handout for all rules.
    """
    # TODO: define your ViT class (e.g., class NumberViT(nn.Module)) above, and return a new instance here.
    return UntrainedViT()
    


def train_model(model, X_train, y_train, X_val, y_val, epochs):
    """Train `model` for `epochs` epochs on the training images, and return the trained model.

    X_train, X_val: float32 tensors of shape (N, 1, 28, 96) with values in [0, 1].
    y_train, y_val: int64 tensors of shape (N, 3) with the digits, left to right.
    Train only on the training images; use the validation images to choose settings and to monitor training.

    epochs, batch = 10, 64
    steps = epochs * ((len(X_train) + batch - 1) // batch)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, t0 = 0, time.perf_counter()
    for epoch in range(epochs):
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch):
            b = perm[i:i + batch]
            loss = loss_fn(model(X_train[b]), y_train[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()                              # the learning rate decays every step
        val_acc = accuracy(model, X_val, y_val)
        print(f"epoch {epoch + 1}: validation accuracy {100 * val_acc:.1f}%")
        if val_acc > best_acc:
            best_acc, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
    train_time = time.perf_counter() - t0


    """
    batch = 64
    steps = epochs * ((len(X_train) + batch - 1) // batch)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    best_acc = 0
    best_state = None
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch):
            b = perm[i:i + batch]
            #loss = loss_fn(model(X_train[b]), y_train[b])
            loss = loss_fn(model(X_train[b]).reshape(-1, 10), y_train[b].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()  
        model.eval()     
        with torch.no_grad():
            val_acc = number_accuracy(predict(model, X_val), y_val)   
            print(f"epoch {epoch + 1}: validation accuracy {100 * val_acc:.1f}%")
        #val_acc = accuracy(model, X_val, y_val)
        if val_acc > best_acc:
            best_acc, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}


    model.load_state_dict(best_state)
    return model
    # TODO: mini-batches, a loss, an optimizer, and the training loop.


if __name__ == "__main__":
    EPOCHS = 20                              # choose the number of epochs
    torch.manual_seed(0)
    X_train, y_train, X_val, y_val, _, _ = load_numbers()      # the test images are for evaluate.py only

    model = train_model(build_model(), X_train, y_train, X_val, y_val, EPOCHS)
    torch.save(model.state_dict(), "vit.pt")
    print(f"Validation number accuracy {100 * number_accuracy(predict(model, X_val), y_val):.1f}%, saved vit.pt")
