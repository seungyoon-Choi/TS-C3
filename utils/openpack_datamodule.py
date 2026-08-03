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

# ==============================================================================
# OpenPack datamodule.
#   x in R^{T x 6}, channels = acc_x/y/z, gyro_x/y/z (wrist IMU).
#   10-class work-operation recognition. Sequences are variable-length and are
#   padded to max_length by the collator (padding mask returned).
#   Predefined splits (0:Train, 1:Val, 2:Test): reference.csv holds split 0+1,
#   target.csv holds split 2. Standardization statistics are computed on the
#   train split only (split 0) and reused for val/test -> no split leakage.
# ==============================================================================
LEADS = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
CAT_COLS = ['scenario', 'subject_age_group', 'sex', 'dominant_hand',
            'experience_group', 'item_count_group']
LABEL_COL = 'label'
GROUP_ID_COL = 'group_id'
NUM_CLASSES = 10
DOWNSAMPLE_RATE = 1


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
        seq = [torch.Tensor(sample[0]) for sample in batch]
        embd_ids = [torch.tensor(sample[1]) for sample in batch]
        group_id = [torch.tensor(sample[2]) for sample in batch]

        if self.label_flag:
            label = [torch.tensor(sample[3], dtype=torch.long) for sample in batch]

        padding_masks = []
        padded_seq = []

        for tensor in seq:
            # tensor: (C, L)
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
        # Predefined splits (0:Train, 1:Val, 2:Test). Stats come from train only.
        self.train_set = OpenPack(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train',
            target_split=0, num_gen=self.num_gen
        )
        self.idx_container = self.train_set.idx_list
        group_stats = self.train_set.group_stats

        if self.label_flag:
            self.focal_loss_alpha = self.train_set.focal_loss_alpha

        self.val_set = OpenPack(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train',
            target_split=1, group_stats=group_stats, num_gen=self.num_gen
        )

        self.test_set = OpenPack(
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
        self.train_set = OpenPack(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train',
            target_split=0, num_gen=self.num_gen
        )
        self.idx_container = self.train_set.idx_list
        group_stats = self.train_set.group_stats

        if self.label_flag:
            self.focal_loss_alpha = self.train_set.focal_loss_alpha

        self.val_set = OpenPack(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Train',
            target_split=1, group_stats=group_stats, num_gen=self.num_gen
        )

        self.test_set = OpenPack(
            datapath=datapath, data=data, min_length=self.min_length, max_length=self.max_length,
            label_flag=self.label_flag, step1_flag=self.step1_flag, task='Test',
            target_split=2, group_stats=group_stats, num_gen=self.num_gen
        )


class OpenPack(Dataset):
    def __init__(self, datapath, data, min_length, max_length, label_flag, step1_flag, task, target_split=None, group_stats=None, num_gen=0):
        self.task = task
        if self.task == 'Train':
            self.datapath = os.path.join(datapath, data, 'reference.csv')
        else:
            self.datapath = os.path.join(datapath, data, 'target.csv')

        self.label_flag = label_flag
        self.step1_flag = step1_flag
        self.group_stats = group_stats
        self.leads = LEADS
        self.cat_cols = CAT_COLS
        self.num_classes = NUM_CLASSES
        self.downsample_rate = DOWNSAMPLE_RATE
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

        ##### Config for OpenPack #####
        group_id_name = GROUP_ID_COL
        label_col_name = LABEL_COL
        ################################

        print(f"Parsing {len(self.leads)} channels and filtering length ({min_length} ~ {max_length})...")

        def fast_parse_and_slice(s):
            return np.fromstring(s.replace('[', '').replace(']', ''), sep=',', dtype=np.float32)[::self.downsample_rate]

        for col in tqdm(self.leads, desc="Parsing Channels"):
            df[col] = df[col].apply(fast_parse_and_slice)

        # Length Filtering
        df['seq_len'] = df[self.leads[0]].apply(len)
        initial_count = len(df)
        df = df[(df['seq_len'] >= min_length) & (df['seq_len'] <= max_length)].copy()
        print(f"Length Filtering: {initial_count} -> {len(df)} (Dropped {initial_count - len(df)})")

        # OpenPack sequences are variable-length, so we keep a list of (C, L_i)
        # arrays rather than a single (N, C, L) tensor. The collator pads each
        # sample to max_length at batch time.
        seqs = [np.stack([row[c] for c in self.leads], axis=0) for _, row in df.iterrows()]
        group_ids_np = df[group_id_name].values

        # Per-group, per-channel (mean, std) over the concatenated time axis.
        def group_channel_stats(gids, arrs):
            by = {}
            for g, a in zip(gids, arrs):
                by.setdefault(g, []).append(a)
            out = {}
            for g, lst in by.items():
                cat = np.concatenate(lst, axis=1)                       # (C, sum L)
                mean = cat.mean(axis=1).astype(np.float32)
                std = np.maximum(cat.std(axis=1), 1e-2).astype(np.float32)
                out[g] = (mean, std)
            return out

        # Train computes stats from split-0 only; val/test receive them via
        # group_stats.
        if self.task == 'Train' and self.group_stats is None:
            self.group_stats = group_channel_stats(group_ids_np, seqs)
        stats = dict(self.group_stats) if self.group_stats is not None else {}

        print("Applying Standardization (per group, per channel)...")
        norm = []
        n_unseen = 0
        for a, g in zip(seqs, group_ids_np):
            if g in stats:
                mean, std = stats[g]
            else:
                # Group unseen in train (val/test only) has no train statistics;
                # standardize this sample by its own per-channel mean/std so no
                # information is shared across samples.
                mean = a.mean(axis=1).astype(np.float32)
                std = np.maximum(a.std(axis=1), 1e-2).astype(np.float32)
                n_unseen += 1
            z = (a - mean[:, None]) / std[:, None]
            norm.append(np.clip(z, -6.0, 6.0).astype(np.float32))
        if n_unseen:
            print(f"  {n_unseen} sample(s) in unseen group(s) -> per-instance standardization")
        self.seq = norm                                                 # list of (C, L_i)

        if self.label_flag:
            if self.step1_flag:
                df[label_col_name] = df[label_col_name].fillna(-1)
            else:
                keep = df[label_col_name].notna().values
                if not keep.all():
                    self.seq = [s for s, k in zip(self.seq, keep) if k]
                    df = df[keep].copy()

            self.y = df[label_col_name].astype(int).values
            df[label_col_name] = self.y

            # Multi-class statistics
            counts = {i: int((self.y == i).sum()) for i in range(self.num_classes)}
            print(f"({self.task}) Classes: {counts}")

            if self.task == 'Train':
                # Focal-loss alpha across classes (inverse-frequency, normalized)
                counts_arr = np.array([counts[i] for i in range(self.num_classes)])
                inverse_weights = 1.0 / np.maximum(counts_arr, 1)
                alpha = (inverse_weights / inverse_weights.sum()) * self.num_classes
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
