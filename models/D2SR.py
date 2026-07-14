import torch
import torch.nn as nn
from models.DualLLMSRS import DualLLMSASRec, DualLLMGRU4Rec, DualLLMBert4Rec
from models.utils import Contrastive_Loss2


class D2SR_SASRec(DualLLMSASRec):
    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.auxiliary_weight = args.auxiliary_weight
        self.user_sim_func = args.user_sim_func
        if self.bid_cl:
            self.contrast_weight = args.contrast_weight

        if self.user_sim_func == "cl":
            self.align = Contrastive_Loss2()
        elif self.user_sim_func == "kd":
            self.align = nn.MSELoss()
        else:
            raise ValueError("user_sim_func only support cl / kd")

        self.projector1 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)
        self.projector2 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)

        self._init_weights()

    def _get_item_align_loss(self, seq, sim_items):
        bs, max_len, sim_item_num = sim_items.shape
        seq_emb = self._get_embedding(seq)
        sim_items_flat = sim_items.reshape(-1)
        sim_items_emb_flat = self._get_embedding(sim_items_flat)
        sim_items_emb = sim_items_emb_flat.reshape(bs, max_len, sim_item_num, -1)
        sim_items_pool_emb = torch.mean(sim_items_emb, dim=2)
        valid_mask = (seq > 0)
        valid_mask_flat = valid_mask.reshape(-1)
        seq_emb_flat = seq_emb.reshape(-1, seq_emb.size(-1))
        sim_emb_flat = sim_items_pool_emb.reshape(-1, sim_items_pool_emb.size(-1))
        seq_emb_valid = seq_emb_flat[valid_mask_flat]
        sim_emb_valid = sim_emb_flat[valid_mask_flat]
        if seq_emb_valid.size(0) == 0:
            return torch.tensor(0.0, device=self.dev)
        item_align_loss = self.align(seq_emb_valid, sim_emb_valid)
        return item_align_loss

    def forward(self, seq, pos, neg, positions,** kwargs):
        loss = super().forward(seq, pos, neg, positions, **kwargs)
        if self.bid_cl:
            loss += self.contrast_weight * self.contrast_loss

        log_feats = self.log2feats(seq, positions)[:, -1, :]
        sim_seq, sim_positions = kwargs["sim_seq"].view(-1, seq.shape[1]), kwargs["sim_positions"].view(-1, seq.shape[1])
        sim_num = kwargs["sim_seq"].shape[1]
        sim_log_feats = self.log2feats(sim_seq, sim_positions)[:, -1, :]
        sim_log_feats = sim_log_feats.detach().view(seq.shape[0], sim_num, -1)
        sim_log_feats = torch.mean(sim_log_feats, dim=1)

        if self.user_sim_func in ("cl", "kd"):
            user_align_loss = self.align(log_feats, sim_log_feats)
        else:
            user_align_loss = torch.tensor(0.0, device=self.dev)

        sim_items = kwargs["sim_items"]
        item_align_loss = self._get_item_align_loss(seq, sim_items)
        total_align_loss = (user_align_loss + item_align_loss) / 2.0
        loss += self.auxiliary_weight * total_align_loss

        return loss


class D2SR_GRU4Rec(DualLLMGRU4Rec):
    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.auxiliary_weight = args.auxiliary_weight
        self.user_sim_func = args.user_sim_func
        if self.bid_cl:
            self.contrast_weight = args.contrast_weight

        if self.user_sim_func == "cl":
            self.align = Contrastive_Loss2()
        elif self.user_sim_func == "kd":
            self.align = nn.MSELoss()
        else:
            raise ValueError("user_sim_func only support cl / kd")

        self.projector1 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)
        self.projector2 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)

        self._init_weights()

    def _get_item_align_loss(self, seq, sim_items):
        bs, max_len, sim_item_num = sim_items.shape
        seq_emb = self._get_embedding(seq)
        sim_items_flat = sim_items.reshape(-1)
        sim_items_emb_flat = self._get_embedding(sim_items_flat)
        sim_items_emb = sim_items_emb_flat.reshape(bs, max_len, sim_item_num, -1)
        sim_items_pool_emb = torch.mean(sim_items_emb, dim=2)
        valid_mask = (seq > 0)
        valid_mask_flat = valid_mask.reshape(-1)
        seq_emb_flat = seq_emb.reshape(-1, seq_emb.size(-1))
        sim_emb_flat = sim_items_pool_emb.reshape(-1, sim_items_pool_emb.size(-1))
        seq_emb_valid = seq_emb_flat[valid_mask_flat]
        sim_emb_valid = sim_emb_flat[valid_mask_flat]
        if seq_emb_valid.size(0) == 0:
            return torch.tensor(0.0, device=self.dev)
        item_align_loss = self.align(seq_emb_valid, sim_emb_valid)
        return item_align_loss

    def forward(self, seq, pos, neg, positions,** kwargs):
        loss = super().forward(seq, pos, neg, positions, **kwargs)
        if self.bid_cl:
            loss += self.contrast_weight * self.contrast_loss

        log_feats = self.log2feats(seq)[:, -1, :]
        sim_seq, sim_positions = kwargs["sim_seq"].view(-1, seq.shape[1]), kwargs["sim_positions"].view(-1, seq.shape[1])
        sim_num = kwargs["sim_seq"].shape[1]
        sim_log_feats = self.log2feats(sim_seq)[:, -1, :]
        sim_log_feats = sim_log_feats.detach().view(seq.shape[0], sim_num, -1)
        sim_log_feats = torch.mean(sim_log_feats, dim=1)

        if self.user_sim_func in ("cl", "kd"):
            user_align_loss = self.align(log_feats, sim_log_feats)
        else:
            user_align_loss = torch.tensor(0.0, device=self.dev)

        sim_items = kwargs["sim_items"]
        item_align_loss = self._get_item_align_loss(seq, sim_items)
        total_align_loss = (user_align_loss + item_align_loss) / 2.0
        loss += self.auxiliary_weight * total_align_loss

        return loss


class D2SR_Bert4Rec(DualLLMBert4Rec):
    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.auxiliary_weight = args.auxiliary_weight
        self.user_sim_func = args.user_sim_func
        if self.bid_cl:
            self.contrast_weight = args.contrast_weight

        if self.user_sim_func == "cl":
            self.align = Contrastive_Loss2()
        elif self.user_sim_func == "kd":
            self.align = nn.MSELoss()
        else:
            raise ValueError("user_sim_func only support cl / kd")

        self.projector1 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)
        self.projector2 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)

        self._init_weights()

    def _get_item_align_loss(self, seq, sim_items):
        bs, max_len, sim_item_num = sim_items.shape
        seq_emb = self._get_embedding(seq)
        sim_items_flat = sim_items.reshape(-1)
        sim_items_emb_flat = self._get_embedding(sim_items_flat)
        sim_items_emb = sim_items_emb_flat.reshape(bs, max_len, sim_item_num, -1)
        sim_items_pool_emb = torch.mean(sim_items_emb, dim=2)
        valid_mask = (seq > 0)
        valid_mask_flat = valid_mask.reshape(-1)
        seq_emb_flat = seq_emb.reshape(-1, seq_emb.size(-1))
        sim_emb_flat = sim_items_pool_emb.reshape(-1, sim_items_pool_emb.size(-1))
        seq_emb_valid = seq_emb_flat[valid_mask_flat]
        sim_emb_valid = sim_emb_flat[valid_mask_flat]
        if seq_emb_valid.size(0) == 0:
            return torch.tensor(0.0, device=self.dev)
        item_align_loss = self.align(seq_emb_valid, sim_emb_valid)
        return item_align_loss

    def forward(self, seq, pos, neg, positions,** kwargs):
        loss = super().forward(seq, pos, neg, positions, **kwargs)
        if self.bid_cl:
            loss += self.contrast_weight * self.contrast_loss

        log_feats = self.log2feats(seq, positions)[:, -1, :]
        sim_seq, sim_positions = kwargs["sim_seq"].view(-1, seq.shape[1]), kwargs["sim_positions"].view(-1, seq.shape[1])
        sim_num = kwargs["sim_seq"].shape[1]
        sim_log_feats = self.log2feats(sim_seq, sim_positions)[:, -1, :]
        sim_log_feats = sim_log_feats.detach().view(seq.shape[0], sim_num, -1)
        sim_log_feats = torch.mean(sim_log_feats, dim=1)

        if self.user_sim_func in ("cl", "kd"):
            user_align_loss = self.align(log_feats, sim_log_feats)
        else:
            user_align_loss = torch.tensor(0.0, device=self.dev)

        sim_items = kwargs["sim_items"]
        item_align_loss = self._get_item_align_loss(seq, sim_items)
        total_align_loss = (user_align_loss + item_align_loss) / 2.0
        loss += self.auxiliary_weight * total_align_loss

        return loss