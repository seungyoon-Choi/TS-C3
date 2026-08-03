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

def standardize_seq(seq, group, gid):
    if gid in group.keys():
        mu, sig = group[gid]
    else: 
        mu = np.array(seq).mean()
        sig = np.maximum(np.array(seq).std(ddof=0), 1e-2)

    l = []
    for x in seq:
        y = (x-mu)/sig
        if y >= 6:
            y = 6
        elif y <= -6:
            y = -6
        l.append(y)
    return l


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
        
        if isinstance(all_group_ids, pd.Series):
            all_group_ids = all_group_ids.values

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
        self.max_length = args.max_length + (self.patch_len - args.max_length % self.patch_len) % self.patch_len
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
            curr_len = tensor.shape[0]
            zero_pad_len = self.max_length - curr_len
            
            padding_mask = torch.zeros(self.max_length, dtype=torch.bool, device=tensor.device)
            padding_mask[:curr_len] = True 

            if zero_pad_len > 0:
                zero_pad = torch.zeros(zero_pad_len, device=tensor.device)
                tensor = torch.cat([tensor, zero_pad])
            
            padded_seq.append(tensor)
            padding_masks.append(padding_mask)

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
        return DataLoader(self.train_set, batch_sampler=batch_sampler, num_workers=0, collate_fn=self.collator)

    def val_dataloader(self):
        sampler = DistributedSampler(self.val_set, shuffle=False, drop_last=False) if self.multi_gpu else None
        return DataLoader(self.val_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)

    def test_dataloader(self):
        sampler = DistributedSampler(self.test_set, shuffle=False, drop_last=False) if self.multi_gpu else None
        return DataLoader(self.test_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)
    
    def _prepare_dataset(self, datapath, data, inf_data):
        train_val = Credit(datapath, data, self.min_length, self.max_length,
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

        self.test_set = Credit(datapath, data, self.min_length, test_max_length, self.label_flag, self.step1_flag, 'Test', self.num_gen, group_stats) 


class DataModule(L.LightningDataModule):
    def __init__(self, args, num_gen, tst_flag=False, label_flag=False, step1_flag=False):
        super().__init__()
        self.multi_gpu = True if len([int(n) for n in args.gpus.split(',')]) > 1 else False
        
        if tst_flag:
            self.min_length = args.min_length
        else:
            self.min_length = 1
        self.patch_len = args.patch_len
        self.max_length = args.max_length + (self.patch_len - args.max_length % self.patch_len) % self.patch_len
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
            curr_len = tensor.shape[0]
            zero_pad_len = self.max_length - curr_len
            
            padding_mask = torch.zeros(self.max_length, dtype=torch.bool, device=tensor.device)
            padding_mask[:curr_len] = True 

            if zero_pad_len > 0:
                zero_pad = torch.zeros(zero_pad_len, device=tensor.device)
                tensor = torch.cat([tensor, zero_pad])
            
            padded_seq.append(tensor)
            padding_masks.append(padding_mask)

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
        return DataLoader(self.train_set, batch_size=self.batch_size, num_workers=0, collate_fn=self.collator, shuffle=True, drop_last=True)

    def val_dataloader(self):
        sampler = DistributedSampler(self.val_set, shuffle=False, drop_last=False) if self.multi_gpu else None
        return DataLoader(self.val_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)

    def test_dataloader(self):
        sampler = DistributedSampler(self.test_set, shuffle=False, drop_last=False) if self.multi_gpu else None
        return DataLoader(self.test_set, batch_size=self.batch_size, sampler=sampler, num_workers=0, collate_fn=self.collator)
    
    def _prepare_dataset(self, datapath, data, inf_data):
        train_val = Credit(datapath, data, self.min_length, self.max_length,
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

        self.test_set = Credit(datapath, data, self.min_length, test_max_length, self.label_flag, self.step1_flag, 'Test', self.num_gen, group_stats) 


class Credit(Dataset):
    def __init__(self, datapath, data, min_length, max_length, label_flag, step1_flag, task, num_gen, group_stats=None):
        self.task = task
        if self.task == 'Train':
            self.datapath = os.path.join(datapath, data, 'reference.csv') 
        else:
            self.datapath = os.path.join(datapath, data, 'target.csv')

        self.label_flag = label_flag
        self.step1_flag = step1_flag
        self.group_stats = group_stats
        self.num_gen = num_gen
        self._standardized = False

        self.__read_data__(min_length, max_length)

    def __read_data__(self, min_length, max_length):
        df = pd.read_csv(self.datapath)

        if self.task == 'Train':
            self.idx_list = []
            for _, col in df.iloc[:, 1:9].items():
                self.idx_list.append(list(col.unique()))

        ##### Config #####
        seq_col_name = 'time_series_str'
        group_id_name = 'group_id'
        label_col_name = 'TARGET'
        ##################

        df[seq_col_name] = df[seq_col_name].apply(lambda s: np.array(ast.literal_eval(s.replace('i', 'e')), dtype=np.float64))

        df['seq_len'] = df[seq_col_name].apply(lambda x: len(x))
        df = df[(df['seq_len'] >= min_length) & (df['seq_len'] <= max_length)]

        # Standardization statistics must come from the train split only (see
        # compute_group_stats/apply_standardization, called after random_split).
        # For the Test set the train-derived group_stats are passed in and applied here.
        if self.task != 'Train' and self.group_stats is not None:
            df[seq_col_name] = df.apply(lambda row: standardize_seq(row[seq_col_name], self.group_stats, row[group_id_name]), axis=1)
            self._standardized = True

        if self.label_flag:
            if self.step1_flag:
                df[label_col_name].fillna(-1, inplace=True)
            else:
                df = df[df[label_col_name].notna()]
            
            self.y = df[label_col_name]
            n_ones  = (df[label_col_name] == 1).sum()
            n_zeros = (df[label_col_name] == 0).sum()
            print(f"({self.task}) # of Abnormals: {n_ones},  # of Normals: {n_zeros}")

            if self.task == 'Train':
                self.focal_loss_alpha = n_zeros/(n_zeros+n_ones+self.num_gen+1) * 0.25 

        self.seq = df[seq_col_name]
        self.embd_ids = df.iloc[:, 1:9].apply(list, axis=1)
        self.group_id = df[group_id_name]
        
    def compute_group_stats(self, indices):
        """Compute group-level (mean, std) using only the given row indices (train split)."""
        sub_seqs = self.seq.iloc[indices]
        sub_gids = self.group_id.iloc[indices]

        groups = {}
        for gid, seq in zip(sub_gids, sub_seqs):
            groups.setdefault(gid, []).append(np.array(seq))

        self.group_stats = {
            gid: (np.concatenate(arrs).mean(),
                  np.maximum(np.concatenate(arrs).std(ddof=0), 1e-2))
            for gid, arrs in groups.items()
        }
        return self.group_stats

    def apply_standardization(self):
        """Standardize every sequence in place using the current group_stats."""
        if self._standardized:
            return
        self.seq = pd.Series(
            [standardize_seq(seq, self.group_stats, gid)
             for seq, gid in zip(self.seq, self.group_id)],
            index=self.seq.index
        )
        self._standardized = True

    def __getitem__(self, index):
        if self.label_flag:
            return self.seq.iloc[index], self.embd_ids.iloc[index], self.group_id.iloc[index], self.y.iloc[index], index
        else:
            return self.seq.iloc[index], self.embd_ids.iloc[index], self.group_id.iloc[index]

    def __len__(self):
        return len(self.seq)