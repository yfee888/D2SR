import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from math import sqrt


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)
        outputs += inputs
        return outputs


class Contrastive_Loss2(nn.Module):
    def __init__(self, tau=1) -> None:
        super().__init__()
        self.temperature = tau

    def forward(self, X, Y):
        logits = (X @ Y.T) / self.temperature
        X_similarity = Y @ Y.T
        Y_similarity = X @ X.T
        targets = F.softmax((X_similarity + Y_similarity) / 2 * self.temperature, dim=-1)
        X_loss = self.cross_entropy(logits, targets, reduction='none')
        Y_loss = self.cross_entropy(logits.T, targets.T, reduction='none')
        loss = (Y_loss + X_loss) / 2.0
        return loss.mean()

    def cross_entropy(self, preds, targets, reduction='none'):
        log_softmax = nn.LogSoftmax(dim=-1)
        loss = (-targets * log_softmax(preds)).sum(1)
        if reduction == "none":
            return loss
        elif reduction == "mean":
            return loss.mean()


class CalculateAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask):
        attention = torch.matmul(Q, torch.transpose(K, -1, -2))
        attention = attention.masked_fill_(mask, -1e9)
        attention = torch.softmax(attention / sqrt(Q.size(-1)), dim=-1)
        attention = torch.matmul(attention, V)
        return attention


class Multi_CrossAttention(nn.Module):
    def __init__(self, hidden_size, all_head_size, head_num):
        super().__init__()
        self.hidden_size = hidden_size
        self.all_head_size = all_head_size
        self.num_heads = head_num
        self.h_size = all_head_size // head_num
        assert all_head_size % head_num == 0
        self.linear_q = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_k = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_v = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_output = nn.Linear(all_head_size, hidden_size)
        self.norm = sqrt(all_head_size)

    def print(self):
        print(self.hidden_size, self.all_head_size)
        print(self.linear_k, self.linear_q, self.linear_v)

    def forward(self, x, y, log_seqs):
        batch_size = x.size(0)
        q_s = self.linear_q(x).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)
        k_s = self.linear_k(y).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)
        v_s = self.linear_v(y).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)
        attention_mask = (log_seqs == 0).unsqueeze(1).repeat(1, log_seqs.size(1), 1).unsqueeze(1)
        attention = CalculateAttention()(q_s, k_s, v_s, attention_mask)
        attention = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.h_size)
        output = self.linear_output(attention)
        return output


class BidirectionalContrastiveAlignment(nn.Module):
    def __init__(
        self,
        hidden_size=64,
        projection_size=32,
        temperature=0.2,
        lamda=0.1,
        grad_clip_val=1.0
    ):
        super().__init__()
        self.temperature = temperature
        self.lamda = lamda
        self.grad_clip_val = grad_clip_val
        self.semantic_projector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, projection_size)
        )
        self.collaborative_projector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, projection_size)
        )

    def info_nce(self, sem_proj, col_proj, valid_mask):
        B, L, D = sem_proj.shape
        valid_mask = valid_mask.reshape(-1)
        sem_flat = sem_proj.reshape(B * L, D)[valid_mask]
        col_flat = col_proj.reshape(B * L, D)[valid_mask]
        sem_norm = F.normalize(sem_flat, p=2, eps=1e-8)
        col_norm = F.normalize(col_flat, p=2, eps=1e-8)
        logits = torch.matmul(sem_norm, col_norm.T) / self.temperature
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_s2c = F.cross_entropy(logits, labels)
        loss_c2s = F.cross_entropy(logits.T, labels)
        total_loss = (loss_s2c + loss_c2s) / 2.0
        return total_loss, loss_s2c, loss_c2s

    def forward(self, semantic_emb, collaborative_emb, log_seqs):
        if not self.training:
            return semantic_emb, collaborative_emb, torch.tensor(0.0, device=semantic_emb.device)
        B, L, _ = semantic_emb.shape
        valid_mask = (log_seqs > 0).bool()
        sem_proj = self.semantic_projector(semantic_emb)
        col_proj = self.collaborative_projector(collaborative_emb)
        total_cl_loss, loss_s2c, loss_c2s = self.info_nce(sem_proj, col_proj, valid_mask)
        sem_grad = torch.autograd.grad(
            loss_s2c, semantic_emb, retain_graph=True, create_graph=False
        )[0]
        col_grad = torch.autograd.grad(
            loss_c2s, collaborative_emb, retain_graph=True, create_graph=False
        )[0]
        sem_grad = torch.clamp(sem_grad, min=-self.grad_clip_val, max=self.grad_clip_val)
        col_grad = torch.clamp(col_grad, min=-self.grad_clip_val, max=self.grad_clip_val)
        deb_sem = semantic_emb - self.lamda * sem_grad
        deb_col = collaborative_emb - self.lamda * col_grad
        return deb_sem, deb_col, total_cl_loss