import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from dataset import sign_data
from model import signCNN

train_tf = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.4, contrast=0.4),
    transforms.ToTensor(),
    transforms.Normalize((0.5,)*3, (0.5,)*3),
])

tf = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

def run_epoch(model, loader, lossfn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = lossfn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss/n, correct/n

def track_split(df, val_frac=0.2, seed=0):
    track = df['Path'].str.split('/').str[-1].str.split('_').str[:2].str.join('_')
    tracks = track.unique()
    rng = np.random.default_rng(seed)
    val_tracks = set(map(str, rng.choice(tracks, size=int(val_frac * len(tracks)), replace=False)))
    is_val = track.isin(val_tracks).to_numpy()
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)

if __name__ == '__main__':
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'  # type: ignore
    print(f'using {device}')
    root = 'data'

    train_data = sign_data(root, 'Train.csv', transform=train_tf)
    val_data = sign_data(root, 'Train.csv', transform=tf)
    train_idx, val_idx = track_split(train_data.df)
    train_loader = DataLoader(Subset(train_data, train_idx), batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(Subset(val_data, val_idx), batch_size=256, num_workers=4)
    test_loader = DataLoader(sign_data(root, 'Test.csv', transform=tf), batch_size=256, num_workers=4)

    model = signCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    hist = {'tr_loss': [], 'va_loss': [], 'tr_acc': [], 'va_acc': []}
    best_acc = 0.0
    for epoch in range(30):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        for k, v in zip(hist, (tr_loss, va_loss, tr_acc, va_acc)):
            hist[k].append(v)
        print(f'epoch {epoch+1:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | val loss {va_loss:.3f} acc {va_acc:.3f}')
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), 'best.pt')
        scheduler.step()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist['tr_loss'], label='train'); ax[0].plot(hist['va_loss'], label='val')
    ax[0].set_title('cross-entropy loss'); ax[0].set_xlabel('epoch'); ax[0].legend()
    ax[1].plot(hist['tr_acc'], label='train'); ax[1].plot(hist['va_acc'], label='val')
    ax[1].set_title('accuracy'); ax[1].set_xlabel('epoch'); ax[1].legend()
    fig.savefig('plots/curves.png', dpi=150)
    plt.close(fig)

    model.load_state_dict(torch.load('best.pt'))
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            preds.append(model(X.to(device)).argmax(1).cpu())
            labels.append(y)
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    print('test accuracy:', (preds == labels).mean())

    cm = np.bincount(labels * 43 + preds, minlength=43 * 43).reshape(43, 43)
    plt.figure(figsize=(9, 8))
    plt.imshow(np.log1p(cm), cmap='Blues')
    plt.colorbar(label='log(1 + count)')
    plt.xlabel('predicted class'); plt.ylabel('true class')
    plt.savefig('plots/confusion_matrix.png', dpi=150)
