import os
import pandas as pd
import torch
import torch.nn as nn
import os
import pandas as pd
import numpy as np
import math
import torch.nn.functional as F
from tqdm import tqdm

import lightning as L
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, precision_score, recall_score, fbeta_score
from sklearn.preprocessing import label_binarize

from utils.config import config_parser
from utils.schedulers import WarmupCosineSchedule
from models.framework import Framework
from utils.loss import FocalLoss, Multiclass_FocalLoss
from momentfm import MOMENTPipeline
from utils.backbone_network import Chronos, Moirai, TimeMoE, TSTEncoder, TS2VecEncoder, TimeSeriesMLP, TimeSeriesLSTM, TimeSeriesResNet, TimesNet, TimeMAE, TSTCCEncoder
from models.PatchTST import PatchTST

fix_seed = 2025
# Datasets with multi-class targets (softmax head + multi-class metrics).
# Everything else is treated as binary.
MULTICLASS_DATASETS = ('ptb', 'sleepedf', 'openpack')
torch.set_float32_matmul_precision('high')
import warnings
warnings.filterwarnings('ignore')

class Pretrain_Module(L.LightningModule):
    def __init__(self, args, idx_container):
        super().__init__()

        self.model = Framework(args, tst_flag=True, idx_container=idx_container, uni=args.uni)
        self.lr = args.tst_lr
        self.tmax = args.tst_epochs
        self.eta_min = 5e-7
        self.data = args.data
        self.uni = args.uni
        self.backbone_name = args.backbone_network
    
    def training_step(self, batch, batch_idx):
        if self.backbone_name == 'patchtst':
            seq, k_mask, embd_ids, group_id, y= batch
            seq = seq.float()
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,seq.shape[1],-1)
        else:
            seq, k_mask, embd_ids, group_id, y = batch
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,-1)

        loss = self.model(None, seq, None, k_mask, embd_ids, y)
        self.log(f'{self.data}/Pretrain train loss', loss)

        return loss

    def validation_step(self, batch, batch_idx):
        if self.backbone_name == 'patchtst':
            seq, k_mask, embd_ids, group_id, y = batch
            seq = seq.float()
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,seq.shape[1],-1)
        else:
            seq, k_mask, embd_ids, group_id, y = batch
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,-1)

        loss = self.model(None, seq, None, k_mask, embd_ids, y)
        self.log(f'{self.data}/Pretrain validation loss', loss, on_epoch=True)
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            params=[p for p in self.model.parameters() if p.requires_grad], 
            lr=self.lr
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": WarmupCosineSchedule(
                    optimizer, 
                    warmup_steps=3,
                    start_lr=1e-5,
                    ref_lr=self.lr,
                    T_max=self.tmax
                    ),
                "interval": "epoch"
            }
        }



class Stage1_Module(L.LightningModule):
    '''
    Pretrain module for Stage 1
    For variable embeddings
    '''
    def __init__(self, args, expname, idx_container):
        super().__init__()

        self.data = args.data
        args.task = 'pretrain'
        self.model = Framework(args, idx_container=idx_container, uni=args.uni)
        if args.backbone_network in ['ts2vec', 'tst', 'patchtst', 'timemae', 'ts-tcc']:
            model_dict = torch.load(f'ckpts/{args.data}/TS-C3/{expname}/pretrain/best.ckpt')['state_dict']
            variable_weights = {k.replace('model.', '', 1): v for k, v in model_dict.items() if k.startswith('model.')}

            if variable_weights:
                self.model.load_state_dict(variable_weights, strict=False)
            else:
                print("Warning: Cannot find 'variable' weights")

            self.embedder = self.model.embedder
            self.embedder.requires_grad_(False)  


        self.backbone = args.backbone_network
        num_patch = args.max_length // args.patch_len
        mask_ratio = 0
        
        self.tmax = args.var_epochs
        self.eta_min = 5e-7

        self.lr = args.lr
    
    def training_step(self, batch, batch_idx):
        seq, k_mask, embd_ids, group_id, y = batch
        seq = seq.float()

        loss = self.model(None, seq, None, k_mask, embd_ids, y)
        
        self.log(f'{self.data}/Stage 1 train loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        seq, k_mask, embd_ids, group_id, y = batch
        seq = seq.float()
        
        loss = self.model(None, seq, None, k_mask, embd_ids, y)

        self.log(f'{self.data}/Stage 1 validation loss', loss, on_epoch=True)
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            params=[p for p in self.model.parameters() if p.requires_grad], 
            lr=self.lr
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": WarmupCosineSchedule(
                    optimizer, 
                    warmup_steps=2,
                    start_lr=1e-5,
                    ref_lr=self.lr,
                    T_max=self.tmax
                    ),
                "interval": "epoch"
            }
        }


class Stage2_Module(L.LightningModule):
    '''
    Group Delta Training
    '''
    def __init__(self, args, expname, idx_container, seed=2025):
        super().__init__()

        self.data = args.data
        self.seed = seed
        args.task = 'delta'
        self.model = Framework(args, idx_container=idx_container, uni=args.uni)
        model_dict = torch.load(f'ckpts/{args.data}/TS-C3/{expname}/variable/best.ckpt')['state_dict']
        variable_weights = {k.replace('model.', '', 1): v for k, v in model_dict.items() if k.startswith('model.')}

        if variable_weights:
            self.model.load_state_dict(variable_weights, strict=False)
        else:
            print("Warning: Cannot find 'variable' weights")

        self.embedder = self.model.embedder
        self.embedder.requires_grad_(False)    
        
        self.tmax = args.var_epochs
        self.eta_min = 5e-7

        self.lr = args.lr
    
    def training_step(self, batch, batch_idx):
        seq, k_mask, embd_ids, group_id, y = batch
        seq = seq.float()

        if len(torch.unique(y)) == 1:
            return None

        loss = self.model(None, seq, None, k_mask, embd_ids, y)
        
        self.log(f'{self.data}/Stage 2 train loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        seq, k_mask, embd_ids, group_id, y = batch
        seq = seq.float()
        
        loss = self.model(None, seq, None, k_mask, embd_ids, y)

        self.log(f'{self.data}/Stage 2 validation loss', loss, on_epoch=True)
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            params=[p for p in self.model.parameters() if p.requires_grad], 
            lr=self.lr
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": WarmupCosineSchedule(
                    optimizer, 
                    warmup_steps=2,
                    start_lr=1e-5,
                    ref_lr=self.lr,
                    T_max=self.tmax
                    ),
                "interval": "epoch"
            }
        }
    
    def on_train_end(self):
        gen_data = self.model.generator_sample(self.trainer.train_dataloader, self.device)
        args.num_gen = int(gen_data['generated_samples'].shape[0])
        torch.save(gen_data, f'{self.data}_seed{self.seed}_gen_data.pt')


class Stage3_Module(L.LightningModule):
    def __init__(self, args, expname, idx_container, alpha, syn_data_path, visualize_flag=False):
        super().__init__()

        if args.data in MULTICLASS_DATASETS:
            self.loss_fn = Multiclass_FocalLoss(alpha)
        else:
            self.loss_fn = FocalLoss(alpha)
        self.threshold = args.threshold
        self.data = args.data
        self.inf_data = args.inf_data
        self.expname = expname
        self.syn_data_path = syn_data_path
        self.generated_samples, self.generated_y, self.generated_k_mask, self.generated_embd_ids = None, None, None, None
        self.backbone = args.backbone_network

        args.task = 'classification'
        self.model = Framework(args, idx_container=idx_container, uni=args.uni)
        model_dict = torch.load(f'ckpts/{args.data}/TS-C3/{expname}/variable_v2/best.ckpt')['state_dict']
        variable_weights = {k.replace('model.', '', 1): v for k, v in model_dict.items() if k.startswith('model.')}

        if variable_weights:
            self.model.load_state_dict(variable_weights, strict=False)
        else:
            print("Warning: Cannot find 'variable' weights")

        self.model.variable.requires_grad_(False)
        self.embedder = self.model.embedder
        self.embedder.requires_grad_(False)        
        
        self.tmax = args.cls_epochs
        self.eta_min = 5e-7
        self.lr = args.lr
        self.uni = args.uni

        self.local_tp = [[], []]
        self.local_tn = [[], []]
        self.local_fp = [[], []]
        self.local_fn = [[], []]

        self.local_probs = [[], []]
        self.local_targets = [[], []]

        self.visualize_flag = visualize_flag
        if visualize_flag:
            self.local_label = []
            self.local_idx = []

            if self.global_rank == 0:
                self.master_container = []
    
    def sync_and_clear(self, idx, true_len=-1, visualize_flag=False):
        if self.data not in MULTICLASS_DATASETS:
        
            all_probs = torch.cat([t.flatten() for t in self.all_gather(self.local_probs[idx])])[:true_len]
            all_targets = torch.cat([t.flatten() for t in self.all_gather(self.local_targets[idx])])[:true_len]

            probs_np = all_probs.cpu().numpy()
            targets_np = all_targets.cpu().numpy()

            try:
                auroc = roc_auc_score(targets_np, probs_np)
            except ValueError:
                auroc = 0.0
            
            try:
                auprc = average_precision_score(targets_np, probs_np)
            except ValueError:
                auprc = 0.0        
            
            tp = torch.cat([t.flatten() for t in self.all_gather(self.local_tp[idx])])[:true_len].sum().item()
            fp = torch.cat([t.flatten() for t in self.all_gather(self.local_fp[idx])])[:true_len].sum().item()
            fn = torch.cat([t.flatten() for t in self.all_gather(self.local_fn[idx])])[:true_len].sum().item()
            tn = torch.cat([t.flatten() for t in self.all_gather(self.local_tn[idx])])[:true_len].sum().item()

            self.local_tp[idx].clear()
            self.local_fp[idx].clear()
            self.local_fn[idx].clear()
            self.local_tn[idx].clear()

            accuracy = (tp+tn)/(tp+tn+fp+fn)
            if tp + fn == 0:
                recall = 0
            else:
                recall = tp / (tp + fn)

            if tp + fp == 0:
                precision = 0
            else:
                precision = tp / (tp + fp)

            if precision + recall == 0:
                f1 = 0
            else:
                f1 = 2*recall*precision/(precision+recall)

            if 4*precision+recall == 0:
                f2_score = 0
            else:
                f2_score = 5*recall*precision/(4*precision+recall)
        else:
            gathered_probs = self.all_gather(self.local_probs[idx])
            all_probs = torch.cat(gathered_probs)[:true_len] 
            
            gathered_targets = self.all_gather(self.local_targets[idx])
            all_targets = torch.cat([t.flatten() for t in gathered_targets])[:true_len]

            probs_np = all_probs.cpu().numpy()     # shape: (N, 5)
            targets_np = all_targets.cpu().numpy() # shape: (N,)
            
            preds_np = np.argmax(probs_np, axis=1)

            try:
                auroc = roc_auc_score(targets_np, probs_np, multi_class='ovr', average='macro')
            except ValueError:
                auroc = 0.0
            
            try:
                y_true_onehot = label_binarize(targets_np, classes=list(range(probs_np.shape[1])))
                auprc = average_precision_score(y_true_onehot, probs_np, average='macro')
            except ValueError:
                auprc = 0.0        
            
            accuracy = accuracy_score(targets_np, preds_np)
            
            precision = precision_score(targets_np, preds_np, average='macro', zero_division=0)
            recall = recall_score(targets_np, preds_np, average='macro', zero_division=0)
            f1 = f1_score(targets_np, preds_np, average='macro', zero_division=0)
            
            f2_score = fbeta_score(targets_np, preds_np, beta=2, average='macro', zero_division=0)

            self.local_probs[idx].clear()
            self.local_targets[idx].clear()
            
            if hasattr(self, 'local_tp'): self.local_tp[idx].clear()
            if hasattr(self, 'local_fp'): self.local_fp[idx].clear()
            if hasattr(self, 'local_fn'): self.local_fn[idx].clear()
            if hasattr(self, 'local_tn'): self.local_tn[idx].clear()

        return accuracy, recall, precision, f1, f2_score, auroc, auprc
    
    def setup(self, stage=None):
        if stage=='fit' and os.path.exists(self.syn_data_path):
            print(f"Loading generated data!")
            data = torch.load(self.syn_data_path)

            self.generated_samples = data["generated_samples"]
            self.generated_y = data["generated_y"]
            self.generated_k_mask = data["generated_k_mask"]
            self.generated_embd_ids = data["generated_embd_ids"]
        else:
            print("No generated data file found.")

    def on_train_epoch_start(self):
        if hasattr(self, 'generated_samples') and self.generated_samples is not None and len(self.generated_samples)>0:
            self.num_syn_samples = len(self.generated_samples)
            self.syn_perm_indices = torch.randperm(self.num_syn_samples, device=self.device)
            self.num_real_batches = len(self.trainer.train_dataloader)
            self.syn_batch_size = math.ceil(self.num_syn_samples / self.num_real_batches)
    
    def training_step(self, batch, batch_idx):
        seq, k_mask, embd_ids, group_id, y = batch

        if self.backbone == 'patchtst':
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,seq.shape[1],-1)
        else:
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,-1)

        self.embedder.to(seq.device)
        if self.backbone == 'moment':
            embed = self.embedder(x_enc=seq, input_mask=k_mask).embeddings
        elif self.backbone in ['chronos', 'moirai', 'timemoe']:
            embed = self.embedder(seq, mask=k_mask)
        elif self.backbone in ['ts2vec', 'ts-tcc']:
            loss, embed, z = self.embedder(seq, k_mask)
        elif self.backbone in ['tst', 'patchtst', 'timemae']:
            embed, z, mask = self.embedder(seq, k_mask)

        embed = F.normalize(embed, p=2, dim=1)

        if hasattr(self, 'generated_samples') and self.generated_samples is not None and len(self.generated_samples)>0:
            start_idx = batch_idx * self.syn_batch_size
            end_idx = min(start_idx + self.syn_batch_size, self.num_syn_samples)

            if start_idx < self.num_syn_samples:
                current_indices = self.syn_perm_indices[start_idx:end_idx]
                syn_embed = self.generated_samples[current_indices].to(seq.device)
                syn_y = self.generated_y[current_indices].to(seq.device)
                syn_k_mask = self.generated_k_mask[current_indices].to(seq.device)
                syn_embd_ids = self.generated_embd_ids[current_indices].to(seq.device)

                embed = torch.cat([embed, syn_embed], dim=0)
                y = torch.cat([y, syn_y], dim=0)
                k_mask = torch.cat([k_mask, syn_k_mask], dim=0)
                embd_ids = torch.cat([embd_ids, syn_embd_ids], dim=0)

                perm = torch.randperm(embed.size(0), device=seq.device)
                embed, y, k_mask, embd_ids = embed[perm], y[perm], k_mask[perm], embd_ids[perm]
            else:
                pass
        else:
            pass

        logits = self.model(self.embedder, seq, embed, k_mask, embd_ids, y)
        if self.data in MULTICLASS_DATASETS:
            prob = F.softmax(logits, dim=1)
            loss = self.loss_fn(prob, y)
            y_hat = torch.argmax(prob, dim=1)
            self.local_probs[0].append(prob.detach())
            self.local_targets[0].append(y.detach())
        else:
            logits = logits.reshape(-1)
            loss = self.loss_fn(logits, y)
            
            probs = torch.sigmoid(logits)
            y_hat = (torch.sigmoid(logits) >= self.threshold).squeeze()

            self.local_probs[0].append(probs.detach())
            self.local_targets[0].append(y.detach())

            self.local_tp[0].append(((y_hat == 1) & (y == 1)).detach())
            self.local_fp[0].append(((y_hat == 1) & (y == 0)).detach())
            self.local_fn[0].append(((y_hat == 0) & (y == 1)).detach())
            self.local_tn[0].append(((y_hat == 0) & (y == 0)).detach())

        self.log(f'{self.data}/Classification train loss', loss)

        return loss

    def validation_step(self, batch, batch_idx):
        seq, k_mask, embd_ids, group_id, y = batch

        if self.backbone == 'patchtst':
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,seq.shape[1],-1)
        else:
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,-1)

        self.embedder.to(seq.device)
        if self.backbone == 'moment':
            embed = self.embedder(x_enc=seq, input_mask=k_mask).embeddings
        elif self.backbone in ['chronos', 'moirai', 'timemoe']:
            embed = self.embedder(seq, mask=k_mask)
        elif self.backbone in ['ts2vec', 'ts-tcc']:
            loss, embed, z = self.embedder(seq, k_mask)
        elif self.backbone in ['tst', 'patchtst', 'timemae']:
            embed, z, mask = self.embedder(seq, k_mask)
        
        embed = F.normalize(embed, p=2, dim=1)

        logits = self.model(self.embedder, seq, embed, k_mask, embd_ids, y)

        if self.data in MULTICLASS_DATASETS:
            prob = F.softmax(logits, dim=1)
            y_hat = torch.argmax(prob, dim=1)
            self.local_probs[1].append(prob.detach())
            self.local_targets[1].append(y.detach())
        else:
            logits = logits.reshape(-1)
            probs = torch.sigmoid(logits)
            y_hat = (torch.sigmoid(logits) >= self.threshold).squeeze()

            self.local_probs[1].append(probs.detach())
            self.local_targets[1].append(y.detach())

            self.local_tp[1].append(((y_hat == 1) & (y == 1)).detach())
            self.local_fp[1].append(((y_hat == 1) & (y == 0)).detach())
            self.local_fn[1].append(((y_hat == 0) & (y == 1)).detach())
            self.local_tn[1].append(((y_hat == 0) & (y == 0)).detach())
    
    def test_step(self, batch, batch_idx):
        seq, k_mask, embd_ids, group_id, y = batch
        if self.backbone == 'patchtst':
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,seq.shape[1],-1)
        else:
            if self.uni:
                seq = seq.reshape(seq.shape[0],1,-1)

        self.embedder.to(seq.device)
        if self.backbone == 'moment':
            embed = self.embedder(x_enc=seq, input_mask=k_mask).embeddings
        elif self.backbone in ['chronos', 'moirai', 'timemoe']:
            embed = self.embedder(seq, mask=k_mask)
        elif self.backbone in ['ts2vec', 'ts-tcc']:
            loss, embed, z = self.embedder(seq, k_mask)
        elif self.backbone in ['tst', 'patchtst', 'timemae']:
            embed, z, mask = self.embedder(seq, k_mask)

        embed = F.normalize(embed, p=2, dim=1)

        logits = self.model(self.embedder, seq, embed, k_mask, embd_ids, y)

        if self.data in MULTICLASS_DATASETS:
            prob = F.softmax(logits, dim=1)
            y_hat = torch.argmax(prob, dim=1)
            self.local_probs[1].append(prob.detach())
            self.local_targets[1].append(y.detach())
        else:
            logits = logits.reshape(-1)
            probs = torch.sigmoid(logits)
            y_hat = (torch.sigmoid(logits) >= self.threshold).squeeze()

            self.local_probs[1].append(probs.detach())
            self.local_targets[1].append(y.detach())

            self.local_tp[1].append(((y_hat == 1) & (y == 1)).detach())
            self.local_fp[1].append(((y_hat == 1) & (y == 0)).detach())
            self.local_fn[1].append(((y_hat == 0) & (y == 1)).detach())
            self.local_tn[1].append(((y_hat == 0) & (y == 0)).detach())

    def on_train_epoch_end(self):
        accuracy, recall, precision, f1_score, f2_score, auroc, auprc = self.sync_and_clear(0)

        self.log(f'{self.data}/Classification train accuracy', accuracy, on_epoch=True)
        self.log(f'{self.data}/Classification train recall', recall, on_epoch=True)
        self.log(f'{self.data}/Classification train precision', precision, on_epoch=True)
        self.log(f'{self.data}/Classification train F1-score', f1_score, on_epoch=True)
        self.log(f'{self.data}/Classification train AUROC', auroc, on_epoch=True)
        self.log(f'{self.data}/Classification train AUPRC', auprc, on_epoch=True)


    def on_validation_epoch_end(self):
        accuracy, recall, precision, f1_score, f2_score, auroc, auprc = self.sync_and_clear(1, len(self.trainer.val_dataloaders.dataset))

        self.log(f'{self.data}/Classification validation accuracy', accuracy, on_epoch=True)
        self.log(f'{self.data}/Classification validation recall', recall, on_epoch=True)
        self.log(f'{self.data}/Classification validation precision', precision, on_epoch=True)
        self.log(f'{self.data}/Classification validation F1-score', f1_score, on_epoch=True)
        self.log(f'{self.data}/Classification validation AUROC', auroc, on_epoch=True)
        self.log(f'{self.data}/Classification validation AUPRC', auprc, on_epoch=True)


    def on_test_epoch_end(self):
        accuracy, recall, precision, f1_score, f2_score, auroc, auprc = self.sync_and_clear(1, len(self.trainer.test_dataloaders.dataset), self.visualize_flag)

        self.log(f'{self.data}/Classification test accuracy', accuracy, on_epoch=True)
        self.log(f'{self.data}/Classification test recall', recall, on_epoch=True)
        self.log(f'{self.data}/Classification test precision', precision, on_epoch=True)
        self.log(f'{self.data}/Classification test F1-score', f1_score, on_epoch=True)
        self.log(f'{self.data}/Classification test AUROC', auroc, on_epoch=True)
        self.log(f'{self.data}/Classification test AUPRC', auprc, on_epoch=True)
        

        print(f'Classification accuracy: {accuracy}')
        print(f'Classification recall: {recall}')
        print(f'Classification precision: {precision}')
        print(f'Classification F1-score: {f1_score}')
        print(f'Classification auroc: {auroc}')
        print(f'Classification auprc: {auprc}')

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            params=[p for p in self.model.parameters() if p.requires_grad], 
            lr=self.lr
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": WarmupCosineSchedule(
                    optimizer, 
                    warmup_steps=3,
                    start_lr=5e-5,
                    ref_lr=self.lr,
                    T_max=self.tmax
                    ),
                "interval": "epoch"
            }
        }
    


if __name__ == '__main__':
    parser = config_parser()
    args = parser.parse_args()
    fix_seed = args.seed
    seed_everything(fix_seed, workers=True)
    torch.set_num_threads(8)
    gpus = [int(n) for n in args.gpus.split(',')]
    
    if not hasattr(args, 'inf_batch_size'):
        args.inf_batch_size = args.batch_size
    if not hasattr(args, 'inf_data'):
        args.inf_data = args.data
    if not hasattr(args, 'inf_only'):
        args.inf_only = False
    if not hasattr(args, 'num_gen'):
        args.num_gen = 0
    if not hasattr(args, 'freq_module'):
        args.freq_module = False

    config=args.config_file.split("/", 1)[1]
    expname = f'{config[:-4]}/seed_{fix_seed}'

    if args.data == 'industry':
        from utils.industry_datamodule import DataModule, GroupDataModule
    elif args.data == 'credit':
        from utils.credit_datamodule import DataModule, GroupDataModule
    elif args.data in ['mimic', 'mimic_v2']:
        from utils.mimic_datamodule import DataModule, GroupDataModule
    elif args.data == 'ptb':
        from utils.ptb_datamodule import DataModule, GroupDataModule
    elif args.data == 'sleepedf':
        from utils.sleepedf_datamodule import DataModule, GroupDataModule
    elif args.data == 'openpack':
        from utils.openpack_datamodule import DataModule, GroupDataModule

    if args.backbone_network in ['ts2vec', 'tst', 'patchtst', 'timemae', 'ts-tcc']:
        args.task = 'pretrain'
        pretrain_datamodule = DataModule(args, num_gen=0, label_flag=True)
        idx_container = pretrain_datamodule.idx_container
        pretrain_module = Pretrain_Module(args, idx_container)
        pretrain_callback = ModelCheckpoint(
            dirpath=f'ckpts/{args.data}/TS-C3/{expname}/pretrain',
            monitor=f'{args.data}/Pretrain validation loss',
            mode='min',
            filename='best',
            save_last=True
        )
        pretrain_trainer = Trainer(
            accelerator="gpu",
            devices=gpus,
            max_epochs=args.tst_epochs,
            callbacks=[pretrain_callback]
        )
        pretrain_trainer.fit(pretrain_module, datamodule=pretrain_datamodule)
        print('Pre-training finished')



    s1_datamodule = DataModule(args, 0, label_flag=True, step1_flag=True)
    idx_container = s1_datamodule.idx_container

    s1_module = Stage1_Module(args, expname, idx_container)
    s1_callback = ModelCheckpoint(
        dirpath=f'ckpts/{args.data}/TS-C3/{expname}/variable',
        monitor=f'{args.data}/Stage 1 validation loss',
        mode='min',
        filename='best',
        save_last=True
    )
    s1_trainer = Trainer(
        accelerator="gpu",
        devices=gpus,
        max_epochs=args.var_epochs,
        callbacks=[s1_callback]
    )
    s1_trainer.fit(s1_module, datamodule=s1_datamodule)

    s2_datamodule = GroupDataModule(args, 0, label_flag=True, step1_flag=True)
    idx_container = s2_datamodule.idx_container

    s2_module = Stage2_Module(args, expname, idx_container, seed=fix_seed)
    s2_callback = ModelCheckpoint(
        dirpath=f'ckpts/{args.data}/TS-C3/{expname}/variable_v2',
        monitor=f'{args.data}/Stage 2 validation loss',
        mode='min',
        filename='best',
        save_last=True
    )
    s2_trainer = Trainer(
        accelerator="gpu",
        devices=gpus,
        max_epochs=args.var_epochs,
        callbacks=[s2_callback]
    )
    s2_trainer.fit(s2_module, datamodule=s2_datamodule)

    datamodule = DataModule(args, args.num_gen, label_flag=True)
    idx_container = datamodule.idx_container
    alpha = datamodule.focal_loss_alpha
    syn_data_path = f"{args.data}_seed{fix_seed}_gen_data.pt"

    args.task = 'classification'
    module = Stage3_Module(args, expname, idx_container, alpha, syn_data_path, visualize_flag=False)
    callback = ModelCheckpoint(
        dirpath=f'ckpts/{args.data}/TS-C3/{expname}/classification',
        monitor=f'{args.data}/Classification validation F1-score',
        mode='max',
        filename='best',
        save_last=True
    )
    trainer = Trainer(
        accelerator="gpu",
        devices=gpus,
        max_epochs=args.cls_epochs,
        callbacks=[callback]
    )
    trainer.fit(module, datamodule=datamodule)
    trainer.test(module, datamodule=datamodule, ckpt_path='best')
