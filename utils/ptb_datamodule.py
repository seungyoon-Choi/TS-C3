import os
import ast
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
from collections import defaultdict

import lightning as L
import numpy as np
import pandas as pd
import csv
from tqdm import tqdm

fix_seed = 2025

class GroupBatchSampler(Sampler):
    def __init__(self, data_source, batch_size, drop_last=False, shuffle=True, seed=0):
        self.data_source = data_source
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        
        all_group_ids = data_source.group_id 
        
        self.group_to_indices = defaultdict(list)
        for idx, gid in enumerate(all_group_ids):
            self.group_to_indices[gid].append(idx)
            
        self.groups = list(self.group_to_indices.keys())
        self._batches = self._form_batches()

    def _form_batches(self):
        batches = []
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.groups), generator=g).tolist()
            group_order = [self.groups[i] for i in indices]
        else:
            group_order = self.groups

        for gid in group_order:
            idxs = self.group_to_indices[gid]
            
            for i in range(0, len(idxs), self.batch_size):
                batch = idxs[i : i + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)
        return batches

    def __iter__(self):
        self._batches = self._form_batches()
        for batch in self._batches:
            yield batch

    def __len__(self):
        return len(self._batches)

    def set_epoch(self, epoch):
        self.epoch = epoch

class GroupDataModule(L.LightningDataModule):
    def __init__(self, args, num_gen, tst_flag=False, label_flag=False, step1_flag=False):
        super().__init__()
        self.multi_gpu = True if len([int(n) for n in args.gpus.split(',')]) > 1 else False
        
        if tst_flag:
            self.min_length = args.min_length
        else:
            self.min_length = 1
        self.patch_len = args.patch_len
        self.max_length = args.max_length + args.max_length % self.patch_len
        self.batch_size = args.batch_size
        self.inf_batch_size = args.inf_batch_size
        self.label_flag = label_flag
        self.step1_flag = step1_flag
        self.num_gen = num_gen

        self._prepare_dataset(args.datapath, args.data, args.inf_data)

    def collator(self, batch):
        # PTB Collator (12 channels)
        seq = [torch.Tensor(sample[0]) for sample in batch]
        embd_ids = [torch.tensor(sample[1]) for sample in batch]
        group_id = [torch.tensor(sample[2]) for sample in batch]
        
        if self.label_flag:
            label = [torch.tensor(sample[3], dtype=torch.long) for sample in batch]

        padding_masks = []
        padded_seq = []

        for tensor in seq:
            # tensor: (12, L)
            curr_len = tensor.shape[-1]
            dup_pad_len = (self.patch_len - curr_len % self.patch_len) % self.patch_len

            if dup_pad_len > 0:
                last_step = tensor[..., -1:]
                # repeats: (1, dup_pad_len) for 2D tensor
                repeats = [1] * (tensor.dim() - 1) + [dup_pad_len]
                dup_pad = last_step.repeat(*repeats)
                tensor = torch.cat([tensor, dup_pad], dim=-1)

            curr_len = tensor.shape[-1]
            zero_pad_len = self.max_length - curr_len

            padding_mask = torch.zeros(self.max_length, dtype=torch.bool, device=tensor.device)

            if zero_pad_len > 0:
                pad_shape = list(tensor.shape)
                pad_shape[-1] = zero_pad_len 
                zero_pad = torch.zeros(pad_shape, device=tensor.device)
                tensor = torch.cat([tensor, zero_pad], dim=-1)
                padding_mask[-zero_pad_len:] = 1

            padded_seq.append(tensor)
            padding_masks.append(~padding_mask)

        collated_seq = torch.stack(padded_seq)
        collated_embd_ids = torch.utils.data.default_collate(embd_ids)
        collated_padding_masks = torch.stack(padding_masks)
        collated_group_id = torch.utils.data.default_collate(group_id)

        if self.label_flag:
            collated_label = torch.utils.data.default_collate(label)
            return collated_seq, collated_padding_masks, collated_embd_ids, collated_group_id, collated_label
        else: 
            return collated_seq, collated_padding_masks, collated_embd_ids, collated_group_id
    
    def train_dataloader(self):
        batch_sampler = GroupBatchSampler(
            data_source=self.train_set, 
            batch_size=self.batch_size, 
            drop_last=False, 
            shuffle=True, 
            seed=fix_seed
        )
        return DataLoader(
            self.train_set, 
            batch_sampler=batch_sampler, 
            num_workers=0, 
            collate_fn=self.collator
        )

    def val_dataloader(self):
        if self.multi_gpu:
            sampler = DistributedSampler(self.val_set, shuffle=False, drop_last=False)
        else:
            sampler = None
        return DataLoader(self.val_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)

    def test_dataloader(self):
        if self.multi_gpu:
            sampler = DistributedSampler(self.test_set, shuffle=False, drop_last=False)
        else:
            sampler = None
        return DataLoader(self.test_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)
    
    def _prepare_dataset(self, datapath, data, inf_data):
        # PTB uses predefined splits (0:Train, 1:Val, 2:Test)
        self.train_set = PTB(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train', 
            target_split=0, num_gen=self.num_gen
        )
        self.idx_container = self.train_set.idx_list
        group_stats = self.train_set.group_stats

        if self.label_flag:
            self.focal_loss_alpha = self.train_set.focal_loss_alpha

        self.val_set = PTB(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train', 
            target_split=1, group_stats=group_stats, num_gen=self.num_gen
        )

        self.test_set = PTB(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Test', 
            target_split=2, group_stats=group_stats, num_gen=self.num_gen
        )


class DataModule(L.LightningDataModule):
    def __init__(self, args, num_gen, tst_flag=False, label_flag=False, step1_flag=False):
        super().__init__()
        self.multi_gpu = True if len([int(n) for n in args.gpus.split(',')]) > 1 else False
        
        if tst_flag:
            self.min_length = args.min_length
        else:
            self.min_length = 1
        self.patch_len = args.patch_len
        self.max_length = args.max_length + args.max_length % self.patch_len
        self.batch_size = args.batch_size
        self.inf_batch_size = args.inf_batch_size
        self.label_flag = label_flag
        self.step1_flag = step1_flag
        self.num_gen = num_gen

        self._prepare_dataset(args.datapath, args.data, args.inf_data)

    def collator(self, batch):
        # Same PTB Collator (12 channels)
        seq = [torch.Tensor(sample[0]) for sample in batch]
        embd_ids = [torch.tensor(sample[1]) for sample in batch]
        group_id = [torch.tensor(sample[2]) for sample in batch]
        
        if self.label_flag:
            label = [torch.tensor(sample[3], dtype=torch.long) for sample in batch]

        padding_masks = []
        padded_seq = []

        for tensor in seq:
            curr_len = tensor.shape[-1]
            dup_pad_len = (self.patch_len - curr_len % self.patch_len) % self.patch_len

            if dup_pad_len > 0:
                last_step = tensor[..., -1:]
                repeats = [1] * (tensor.dim() - 1) + [dup_pad_len]
                dup_pad = last_step.repeat(*repeats)
                tensor = torch.cat([tensor, dup_pad], dim=-1)

            curr_len = tensor.shape[-1]
            zero_pad_len = self.max_length - curr_len

            padding_mask = torch.zeros(self.max_length, dtype=torch.bool, device=tensor.device)

            if zero_pad_len > 0:
                pad_shape = list(tensor.shape)
                pad_shape[-1] = zero_pad_len 
                zero_pad = torch.zeros(pad_shape, device=tensor.device)
                tensor = torch.cat([tensor, zero_pad], dim=-1)
                padding_mask[-zero_pad_len:] = 1

            padded_seq.append(tensor)
            padding_masks.append(~padding_mask)

        collated_seq = torch.stack(padded_seq)
        collated_embd_ids = torch.utils.data.default_collate(embd_ids)
        collated_padding_masks = torch.stack(padding_masks)
        collated_group_id = torch.utils.data.default_collate(group_id)

        if self.label_flag:
            collated_label = torch.utils.data.default_collate(label)
            return collated_seq, collated_padding_masks, collated_embd_ids, collated_group_id, collated_label
        else: 
            return collated_seq, collated_padding_masks, collated_embd_ids, collated_group_id
    
    def train_dataloader(self):
        return DataLoader(
            self.train_set, 
            batch_size=self.batch_size, 
            num_workers=0, 
            collate_fn=self.collator, 
            shuffle=True, 
            drop_last=True
        )

    def val_dataloader(self):
        if self.multi_gpu:
            sampler = DistributedSampler(self.val_set, shuffle=False, drop_last=False)
        else:
            sampler = None
        return DataLoader(self.val_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)

    def test_dataloader(self):
        if self.multi_gpu:
            sampler = DistributedSampler(self.test_set, shuffle=False, drop_last=False)
        else:
            sampler = None
        return DataLoader(self.test_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)
    
    def _prepare_dataset(self, datapath, data, inf_data):
        # PTB uses predefined splits
        self.train_set = PTB(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train', 
            target_split=0, num_gen=self.num_gen
        )
        self.idx_container = self.train_set.idx_list
        group_stats = self.train_set.group_stats

        if self.label_flag:
            self.focal_loss_alpha = self.train_set.focal_loss_alpha

        self.val_set = PTB(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train', 
            target_split=1, group_stats=group_stats, num_gen=self.num_gen
        )

        self.test_set = PTB(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Test', 
            target_split=2, group_stats=group_stats, num_gen=self.num_gen
        )


class PTB(Dataset):
    def __init__(self, datapath, data, min_length, max_length, label_flag, step1_flag, task, target_split=None, group_stats=None, num_gen=0):
        self.task = task
        if self.task == 'Train':
            self.datapath = os.path.join(datapath, data, 'reference.csv') 
        else:
            self.datapath = os.path.join(datapath, data, 'target.csv')

        self.label_flag = label_flag
        self.step1_flag = step1_flag
        self.group_stats = group_stats
        self.leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.cat_cols = ['age_category', 'sex', 'site']
        self.downsample_rate = 2
        self.target_split = target_split
        self.num_gen = num_gen

        self.__read_data__(min_length, max_length)

    def __read_data__(self, min_length, max_length):
        df = pd.read_csv(self.datapath)
        
        # Filter by split (0:Train, 1:Val, 2:Test)
        if self.target_split is not None:
            df = df[df['split'] == self.target_split].copy()
            print(f"Filtered split {self.target_split}: {len(df)} samples")

        if self.task == 'Train':
            self.idx_list = []
            for col in self.cat_cols:
                self.idx_list.append(list(df[col].unique()))

        ##### Config for PTB ##### 
        group_id_name = 'group_id'
        label_col_name = 'final_label'
        ##########################

        print(f"Parsing 12 leads and filtering length ({min_length} ~ {max_length})...")

        def fast_parse_and_slice(s):
            return np.fromstring(s.replace('[', '').replace(']', ''), sep=',', dtype=np.float32)[::self.downsample_rate]
        
        for col in tqdm(self.leads, desc="Parsing Leads"):
            df[col] = df[col].apply(fast_parse_and_slice)

        # Length Filtering
        df['seq_len'] = df[self.leads[0]].apply(len)
        initial_count = len(df)
        df = df[(df['seq_len'] >= min_length) & (df['seq_len'] <= max_length)].copy()
        print(f"Length Filtering: {initial_count} -> {len(df)} (Dropped {initial_count - len(df)})")

        # Stack into (N, 12, L)
        self.seq = np.stack([np.stack(df[lead].values) for lead in self.leads], axis=1)

        if self.task == 'Train':
            self.group_stats = {}
            unique_groups = df[group_id_name].unique()
            group_ids_np = df[group_id_name].values
            
            for gid in tqdm(unique_groups, desc="Group Stats"):
                mask = (group_ids_np == gid)
                if not np.any(mask): continue
                
                group_stack = self.seq[mask]
                mean = np.mean(group_stack, axis=(0, 2), keepdims=True)
                std = np.std(group_stack, axis=(0, 2), keepdims=True)
                std = np.maximum(std, 1e-2)
                self.group_stats[gid] = (mean, std)

        if hasattr(self, 'group_stats') and self.group_stats is not None:
            print("Applying Standardization...")
            group_ids_np = df[group_id_name].values
            
            for gid, (mean, std) in self.group_stats.items():
                mask = (group_ids_np == gid)
                if not np.any(mask): continue
                self.seq[mask] = (self.seq[mask] - mean) / std

        if self.label_flag:
            if self.step1_flag:
                df[label_col_name].fillna(-1, inplace=True)
            else:
                df = df[df[label_col_name].notna()]
            
            self.y = df[label_col_name].astype(int).values
            df[label_col_name] = self.y

            # Multi-class Statistics
            counts = {i: (self.y == i).sum() for i in range(5)}
            print(f"({self.task}) Classes: {counts}")

            if self.task == 'Train':
                # Focal Loss Alpha for 5 classes
                counts_arr = df[label_col_name].value_counts().reindex(range(5), fill_value=0).values
                safe_counts = np.maximum(counts_arr, 1)
                
                inverse_weights = 1.0 / safe_counts
                alpha = (inverse_weights / inverse_weights.sum()) * 5
                self.focal_loss_alpha = torch.tensor(alpha, dtype=torch.float32)
                
        self.embd_ids = df[self.cat_cols].values.tolist()
        self.group_id = df[group_id_name].values 
        
    def __getitem__(self, index):
        seq_data = self.seq[index]
        if seq_data.dtype != np.float32:
            seq_data = seq_data.astype(np.float32)

        if self.label_flag:
            return seq_data, self.embd_ids[index], self.group_id[index], self.y[index], index
        else:
            return seq_data, self.embd_ids[index], self.group_id[index]

    def __len__(self):
        return len(self.seq)