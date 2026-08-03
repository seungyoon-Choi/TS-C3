import os
import ast
import numpy as np
import torch
from torch.utils.data import random_split, Dataset, DataLoader, Sampler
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
        
        indices = data_source.indices 
        all_group_ids = data_source.dataset.group_id
        
        self.group_to_indices = defaultdict(list)
        for subset_idx, original_idx in enumerate(indices):
            gid = all_group_ids[original_idx]
            self.group_to_indices[gid].append(subset_idx)
            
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
        # MIMIC 17-channel Collator
        seq = [torch.Tensor(sample[0]) for sample in batch]
        embd_ids = [torch.tensor(sample[1]) for sample in batch]
        group_id = [torch.tensor(sample[2]) for sample in batch]
        
        if self.label_flag:
            label = [torch.tensor(sample[3], dtype=torch.float32) for sample in batch]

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
        train_val = MIMIC(datapath, data, self.min_length, self.max_length,
                                     self.label_flag, self.step1_flag, 'Train', self.num_gen)
        
        self.train_set, self.val_set = random_split(
            train_val, [0.8, 0.2], generator=torch.Generator().manual_seed(fix_seed)
        )
        # Compute standardization stats from the train split only, then apply to
        # train+val. This prevents validation data from leaking into the statistics.
        group_stats = train_val.compute_group_stats(self.train_set.indices)
        train_val.apply_standardization()
        self.idx_container = train_val.idx_list

        if self.label_flag:
            self.focal_loss_alpha = train_val.focal_loss_alpha
            test_max_length = self.max_length
        else:
            test_max_length = self.max_length

        self.test_set = MIMIC(datapath, data, self.min_length, test_max_length, self.label_flag, self.step1_flag, 'Test', self.num_gen, group_stats) 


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
        seq = [torch.Tensor(sample[0]) for sample in batch]
        embd_ids = [torch.tensor(sample[1]) for sample in batch]
        group_id = [torch.tensor(sample[2]) for sample in batch]
        
        if self.label_flag:
            label = [torch.tensor(sample[3], dtype=torch.float32) for sample in batch]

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
        train_val = MIMIC(datapath, data, self.min_length, self.max_length,
                                     self.label_flag, self.step1_flag, 'Train', self.num_gen)
        
        self.train_set, self.val_set = random_split(
            train_val, [0.8, 0.2], generator=torch.Generator().manual_seed(fix_seed)
        )
        # Compute standardization stats from the train split only, then apply to
        # train+val. This prevents validation data from leaking into the statistics.
        group_stats = train_val.compute_group_stats(self.train_set.indices)
        train_val.apply_standardization()
        self.idx_container = train_val.idx_list

        if self.label_flag:
            self.focal_loss_alpha = train_val.focal_loss_alpha
            test_max_length = self.max_length
        else:
            test_max_length = self.max_length

        self.test_set = MIMIC(datapath, data, self.min_length, test_max_length, self.label_flag, self.step1_flag, 'Test', self.num_gen, group_stats) 


class MIMIC(Dataset):
    def __init__(self, datapath, data, min_length, max_length, label_flag, step1_flag, task, num_gen, group_stats=None):
        self.task = task
        if self.task == 'Train':
            self.datapath = os.path.join(datapath, data, 'reference.csv') 
        else:
            self.datapath = os.path.join(datapath, data, 'target.csv')

        self.label_flag = label_flag
        self.step1_flag = step1_flag
        self.group_stats = group_stats
        self._standardized = False

        # MIMIC Leads
        self.leads = ['ts_Capillary Refill Rate', 'ts_Diastolic BP', 'ts_FiO2', 'ts_GCS - Eye', 'ts_GCS - Motor', 'ts_GCS - Verbal', 'ts_GCS - Total', 'ts_Glucose', 'ts_Heart Rate', 'ts_Height', 'ts_Mean BP', 'ts_SpO2', 'ts_Respiratory Rate', 'ts_Systolic BP', 'ts_Temperature', 'ts_Weight', 'ts_pH']
        self.cat_cols = ['GENDER', 'ADMISSION_TYPE', 'INSURANCE', 'ETHNICITY', 'MARITAL_STATUS']
        self.downsample_rate = 1
        self.num_gen = num_gen

        self.__read_data__(min_length, max_length)

    def __read_data__(self, min_length, max_length):
        df = pd.read_csv(self.datapath)

        if self.task == 'Train':
            self.idx_list = []
            for col in self.cat_cols:
                self.idx_list.append(list(df[col].unique()))

        ##### Config ##### 
        group_id_name = 'group_id'
        label_col_name = 'TARGET'
        ##################

        print(f"[{self.task}] Parsing 17 leads and filtering length ({min_length} ~ {max_length})...")

        def fast_parse_and_slice(s):
            return np.fromstring(s.replace('[', '').replace(']', ''), sep=',', dtype=np.float32)[::self.downsample_rate]
        
        for col in tqdm(self.leads, desc="Parsing Leads"):
            df[col] = df[col].apply(fast_parse_and_slice)

        # Length Filtering
        df['seq_len'] = df[self.leads[0]].apply(len)
        initial_count = len(df)
        df = df[(df['seq_len'] >= min_length) & (df['seq_len'] <= max_length)].copy()
        print(f"Length Filtering: {initial_count} -> {len(df)} (Dropped {initial_count - len(df)})")

        # Stack into (N, 17, L)
        self.seq = np.stack([np.stack(df[lead].values) for lead in self.leads], axis=1)

        # Standardization statistics must come from the train split only (see
        # compute_group_stats/apply_standardization, called after random_split).
        # For the Test set the train-derived group_stats are passed in and applied here.
        if self.task != 'Train' and self.group_stats is not None:
            print("Applying Standardization...")
            group_ids_np = df[group_id_name].values
            for gid, (mean, std) in self.group_stats.items():
                mask = (group_ids_np == gid)
                if not np.any(mask): continue
                self.seq[mask] = (self.seq[mask] - mean) / std
            self._standardized = True

        # Label Handling
        if self.label_flag:
            if self.step1_flag:
                df[label_col_name].fillna(-1, inplace=True)
            else:
                df = df[df[label_col_name].notna()]
            
            temp_y = df[label_col_name].astype(int).values
            self.y = np.where(temp_y>0, 1, 0)
            df[label_col_name] = self.y

            n_ones  = (df[label_col_name] == 1).sum()
            n_zeros = (df[label_col_name] == 0).sum()

            print(f"({self.task}) # of Abnormals: {n_ones},  # of Normals: {n_zeros}")

            if self.task == 'Train':
                self.focal_loss_alpha = n_zeros/(n_zeros+n_ones+self.num_gen+1) * 0.25 

        self.embd_ids = df[self.cat_cols].values.tolist()
        self.group_id = df[group_id_name].values

    def compute_group_stats(self, indices):
        """Compute channel-wise (mean, std) per group using only the given indices (train split)."""
        sub_seq = self.seq[indices]
        sub_gids = self.group_id[indices]

        self.group_stats = {}
        for gid in tqdm(np.unique(sub_gids), desc="Group Stats (train-only)"):
            mask = (sub_gids == gid)
            if not np.any(mask):
                continue
            group_stack = sub_seq[mask]
            mean = np.mean(group_stack, axis=(0, 2), keepdims=True)
            std = np.std(group_stack, axis=(0, 2), keepdims=True)
            std = np.maximum(std, 1e-2)
            self.group_stats[gid] = (mean, std)
        return self.group_stats

    def apply_standardization(self):
        """Standardize every sequence in place using the current group_stats."""
        if self._standardized:
            return
        print("Applying Standardization...")
        for gid, (mean, std) in self.group_stats.items():
            mask = (self.group_id == gid)
            if not np.any(mask):
                continue
            self.seq[mask] = (self.seq[mask] - mean) / std
        self._standardized = True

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