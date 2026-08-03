import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from tqdm import tqdm

from .variable import Variable
from .PatchTST import PatchTST
from .classifier import ClassificationHead
from momentfm import MOMENTPipeline
from utils.backbone_network import Chronos, Moirai, TimeMoE, TSTEncoder, TS2VecEncoder, TimeSeriesMLP, TimeSeriesLSTM, TimeSeriesResNet, TimesNet, TimeMAE, TSTCCEncoder
from utils.loss import RankingLoss
from .delta import DeltaModel

# Datasets with multi-class targets (softmax head sized by num_classes).
# Everything else uses a single-logit binary head.
MULTICLASS_DATASETS = ('ptb', 'sleepedf', 'openpack')

class Framework(nn.Module):
    def __init__(self, args, tst_flag=False, idx_container=None, uni=False):
        super().__init__()

        self.task = args.task
        self.tst_flag = tst_flag

        num_patch = args.max_length // args.patch_len
        mask_ratio = args.mask_ratio if tst_flag else 0.

        # ==============================================================================
        # 1. Backbone Initialization
        # ==============================================================================
        if args.backbone_network == 'moment':
            self.embedder = MOMENTPipeline.from_pretrained(
                "AutonLab/MOMENT-1-base"
            )
            self.embedder.task_name = 'embedding'
            self.embedder.requires_grad_(False)
            d_layer = 768

        elif args.backbone_network == 'chronos':
            self.embedder = Chronos("amazon/chronos-t5-base")
            self.embedder.requires_grad_(False)
            d_layer=768

        elif args.backbone_network == 'moirai':
            self.embedder = Moirai(model_name="Salesforce/moirai-1.0-R-base", patch_size=args.patch_len)
            self.embedder.requires_grad_(False)
            d_layer = self.embedder.d_model

        elif args.backbone_network == 'timemoe':
            self.embedder = TimeMoE(
                model_name="Maple728/TimeMoE-50M",   
                device_map="cpu",                    
                torch_dtype=torch.float32            
            )
            self.embedder.requires_grad_(False)
            d_layer = self.embedder.d_model

        elif args.backbone_network == 'patchtst':
            self.embedder = PatchTST(num_patch, args.patch_len, False, args.mask_scheme, mask_ratio,
                                     args.d_model, args.pn_layers, args.pn_heads, args.use_rope, args.pd_ff)
        elif args.backbone_network == 'tst':
            self.embedder = TSTEncoder(c_in=args.num_variable, d_model=args.d_model, max_len = args.max_length, n_heads=args.pn_heads, d_ff=args.pd_ff, n_layers=args.pn_layers, mask_ratio=mask_ratio)
        elif args.backbone_network == 'ts2vec':
            self.embedder = TS2VecEncoder(c_in=args.num_variable, d_model=args.d_model, hidden_dim=64, n_layers=10, kernel_size=3, dropout=0.1, mask_ratio = mask_ratio)
        elif args.backbone_network == 'timemae':
            self.embedder = TimeMAE(input_dim=args.num_variable, seq_len=args.max_length, patch_size=args.patch_len, mask_ratio=args.mask_ratio, embed_dim=args.d_model)
        elif args.backbone_network == 'ts-tcc':
            self.embedder = TSTCCEncoder(c_in=args.num_variable, d_model=args.d_model, seq_len=args.max_length, tc_hidden=args.d_model)
        
        if args.freq_module:
            raise NotImplementedError
        
        # ==============================================================================
        # 2. Variable Embedding & Heads
        # ==============================================================================
        if self.tst_flag == False:
            self.variable = Variable(args.n_levels, idx_container, args.d_model, args.vn_layers,
                                     args.vn_heads, args.vd_ff, args.pool_layers)
            if self.task == 'classification':
                import copy
                cls_args = copy.copy(args)
                if args.data not in MULTICLASS_DATASETS:
                    cls_args.num_classes = 1
                self.head = ClassificationHead(cls_args)
            elif self.task == 'delta':
                #self.loss_fn = nn.MSELoss()
                self.loss_fn = lambda x, y: 1.0 - F.cosine_similarity(x, y).mean()
            else:
                self.loss_fn = RankingLoss(margin=sqrt(args.d_model)*0.5)
        else:
            self.loss_fn = nn.MSELoss()

        self.num_neg = args.num_neg
        self.idx_container = idx_container
        self.uni = uni
        self.d_model = args.d_model
        self.backbone = args.backbone_network
        self.inf_only = args.inf_only
        
        if args.data in MULTICLASS_DATASETS:
            self.num_classes = args.num_classes
        else:
            self.num_classes = 2

        # [NEW] Class Look-up Embedding
        # Embeddings for each class to condition the Delta Model
        self.tail_class_embedding = nn.Embedding(self.num_classes, self.d_model)

        # [NEW] DeltaModel with class_dim
        # Passing class_dim = args.d_model
        self.abnorm_generator = DeltaModel(args.d_model, args.d_model, args.d_model, args.d_model)


    def forward(self, embedder, seq, embedded, k_mask, embd_ids=None, y=None):
        """
        seq: [bs, num_patch, patch_len], padded sensor values
        k_mask: [bs, 1+num_patch], key padding mask
        embd_ids: [bs, n_levels], embedding indices
        y: [bs], labels
        """
        def negative_sampling(bs, n_levels):
            level_samples = []
            for l in range(n_levels):
                population = torch.tensor(self.idx_container[l])
                num_choices = population.shape[0]
                
                rand_indices = torch.randint(0, num_choices, (bs, self.num_neg))
                level_sample = population[rand_indices]
                
                level_samples.append(level_sample)

            samples = torch.stack(level_samples, dim=1)
            return samples
        

        def abnormal_negative_samples(target_embed_ids, bs, n_levels):
            device = target_embed_ids.device
            
            level_populations = [torch.tensor(level_ids) for level_ids in self.idx_container]
            
            identical_negative = target_embed_ids.unsqueeze(1)

            if self.num_neg == 1:
                return identical_negative

            num_modified_neg = self.num_neg - 1
            modified_negatives = target_embed_ids.unsqueeze(1).repeat(1, num_modified_neg, 1)

            for b in range(bs):
                for j in range(num_modified_neg):
                    num_to_change = torch.randint(1, n_levels + 1, (1,)).item()
                    levels_to_change = torch.randperm(n_levels, device=device)[:num_to_change]

                    for l_idx in levels_to_change:
                        level = l_idx.item()
                        population = level_populations[level].to(device)
                        num_choices = len(population)
                        
                        original_value = modified_negatives[b, j, level]
                        new_value = original_value
                        while torch.equal(new_value, original_value):
                            rand_idx = torch.randint(0, num_choices, (1,), device=device)
                            new_value = population[rand_idx]
                        
                        modified_negatives[b, j, level] = new_value

            all_samples = torch.cat([identical_negative, modified_negatives], dim=1)
            all_samples = all_samples.permute(0,2,1)
            return all_samples

        if self.task == 'classification':
            pass
        else:
            if self.backbone == 'patchtst':
                if self.uni:
                    seq = seq.reshape(seq.shape[0], 1, seq.shape[1], -1)
            else:
                if self.uni:
                    seq = seq.reshape(seq.shape[0], 1, -1)
            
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
        
        if self.task == 'pretrain':
            if self.tst_flag:
                if self.backbone in ['ts2vec', 'ts-tcc']:
                    pass
                else:
                    loss = self.loss_fn(z[mask], seq[mask])
            else:
                if self.backbone == 'patchtst':
                    seq_embds = torch.cat([embed.unsqueeze(1), z], dim=1)
                else:
                    seq_embds = embed.reshape(embed.shape[0],1,-1)
                
                v_embd = self.variable(embd_ids, seq_embds, None)
                ab_mask = (y==1) # Note: For pretraining, we might need adjustments if Multi-class
                v_embd[ab_mask] = seq_embds.squeeze(1)[ab_mask]

                neg_ids = negative_sampling(embd_ids.size(0), embd_ids.size(1)).to(v_embd.device)
                if torch.any(y==1):
                    target_ids = embd_ids[y==1,:]
                    ab_neg_ids = abnormal_negative_samples(target_ids, target_ids.size(0), target_ids.size(1)).to(v_embd.device)
                    neg_ids[y==1] = ab_neg_ids
                
                v_neg_embds = self.variable.negative_forward(neg_ids, seq_embds, None)
                loss = self.loss_fn(seq_embds.squeeze(1), v_embd, v_neg_embds)
            

        elif self.task == 'delta':
            # 1. Identify Head (Class 0) and Tail (Class 1~N)
            head_mask = (y == 0)
            tail_mask = (y > 0) # Supports Multi-class (1, 2, 3...)

            head_emb = embed[head_mask]
            tail_emb = embed[tail_mask]
            tail_y = y[tail_mask] # Needed for Class Embedding

            # Skip if batch is missing either Head or Tail samples
            if head_emb.size(0) == 0 or tail_emb.size(0) == 0:
                return torch.tensor(0.0, device=embed.device, requires_grad=True)

            seq_embds = embed.reshape(embed.shape[0],1,-1)
            v_embd = self.variable(embd_ids, seq_embds, None)

            # 2. Create Pairs
            pair_ratio = 10
            
            # Repeat Tail samples
            tail_indices = torch.arange(tail_emb.size(0), device=head_emb.device)
            tail_indices = tail_indices.repeat_interleave(pair_ratio)
            total_pairs = len(tail_indices)
            
            # Randomly select Head samples (Canvas)
            head_indices = torch.randint(low=0, high=head_emb.size(0), size=(total_pairs,), device=head_emb.device)

            batch_z_head = head_emb[head_indices]
            batch_z_tail = tail_emb[tail_indices]
            batch_y_tail = tail_y[tail_indices] # Class labels for matched tail samples

            # Context Prompt (Using the first sample's context in batch for simplicity, or gather per sample)
            # Assuming batch shares context or variable embedding handles it
            batch_z_cat = v_embd[0].unsqueeze(0).expand(total_pairs, -1)

            # [NEW] Get Class Embedding
            batch_z_class = self.tail_class_embedding(batch_y_tail.long())
            #batch_z_class = F.normalize(batch_z_class, p=2, dim=1)

            # 3. Forward Delta Model
            z_tail_hat, delta = self.abnorm_generator(batch_z_head, batch_z_tail, batch_z_cat, batch_z_class)
            
            batch_z_tail = F.normalize(batch_z_tail, p=2, dim=1)
            recon_loss = self.loss_fn(z_tail_hat, batch_z_tail)
            #reg_loss = torch.mean(torch.norm(delta, p=2, dim=1))*0.01

            loss = recon_loss

        else:
            # per_level = [
            #     self.variable.embd_list[i].codebook(embd_ids[:,i]) for i in range(embd_ids.shape[1])
            # ]
            # v_embd = torch.stack(per_level, dim=1)

            v_embd = self.variable(embd_ids, None, None)

            logits = self.head(v_embd, embedded, k_mask)
            return logits
        
        return loss
    
    def calculate_adaptive_threshold(self, variable_emb_matrix, available_indices, alpha=2.0):
        
        norm_emb = F.normalize(variable_emb_matrix, p=2, dim=1)
        available_emb = norm_emb[available_indices]
        sim_matrix = torch.mm(norm_emb, available_emb.t())
        
        valid_sims = sim_matrix.view(-1)
        valid_sims = valid_sims[valid_sims < 0.9999] 
        mean_sim = valid_sims.mean().item()
        std_sim = valid_sims.std().item()
        
        adaptive_tau = mean_sim + (alpha * std_sim)
        adaptive_tau = max(0.0, min(adaptive_tau, 0.99))
        
        return adaptive_tau

    def create_augmentation_plan(self, target_group_id, target_normal_count, variable_emb_matrix, available_indices, adaptive_tau):
        
        target_vec = variable_emb_matrix[target_group_id]
        candidate_vecs = variable_emb_matrix[available_indices]
        
        sim_scores = F.cosine_similarity(target_vec.unsqueeze(0), candidate_vecs, dim=1)
        valid_mask = sim_scores > adaptive_tau
        
        if not valid_mask.any():
            return []

        valid_indices = torch.nonzero(valid_mask).squeeze(1)
        candidate_scores = sim_scores[valid_indices]
        
        best_score = candidate_scores.max().item()
        
        confidence = (best_score - adaptive_tau) / (1.0 - adaptive_tau + 1e-6)
        confidence = max(0.0, min(confidence, 1.0)) 
        
        total_gen_count = int(target_normal_count * confidence)
        
        if total_gen_count == 0:
            return []

        weights = F.softmax(candidate_scores / 0.1, dim=0)
        allocations = (weights * total_gen_count).long()
        
        diff = total_gen_count - allocations.sum().item()
        if diff > 0:
            best_idx_local = torch.argmax(candidate_scores)
            allocations[best_idx_local] += diff
            
        plan = []
        for i, count in enumerate(allocations):
            if count > 0:
                source_idx_in_available = valid_indices[i]
                real_source_id = available_indices[source_idx_in_available].item()
                plan.append((real_source_id, count.item()))
                
        return plan

    def generator_sample(self, dataloader, device):
        self.abnorm_generator.eval()
        generated_samples, generated_group_id, generated_embd_ids, generated_y, generated_k_mask = [], [], [], [], []
        
        num_groups = 100000
        embedding_matrix = torch.zeros(num_groups, self.d_model, dtype=torch.float32, device=device)
        
        # [NEW] Multi-class Bank: {GroupID: {ClassID: Embeddings}}
        global_tail_bank = {}
        max_group = 0
        
        # ==============================================================================
        # [Pass 1] Build Context Bank and Class-wise Tail Bank
        # ==============================================================================
        with torch.no_grad():
            print("[Info] Pass 1: Building Context Bank and Class-wise Tail Bank...")
            for seq, k_mask, embd_ids, group_id, y in tqdm(dataloader):
                seq, k_mask, embd_ids, group_id, y = seq.to(device), k_mask.to(device), embd_ids.to(device), group_id.to(device), y.to(device)

                if self.backbone == 'patchtst':
                    if self.uni:
                        seq = seq.reshape(seq.shape[0], 1, seq.shape[1], -1)
                else:
                    if self.uni:
                        seq = seq.reshape(seq.shape[0], 1, -1)
                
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

                # Get Context Embedding (Prompt p_l)
                seq_embds = embed.reshape(embed.shape[0], 1, -1)
                v_embd = self.variable(embd_ids, seq_embds, None)
                
                curr_gid = group_id[0].item()
                embedding_matrix[curr_gid] = v_embd[0]

                if curr_gid > max_group:
                    max_group = curr_gid

                # Save Tail Samples by Class
                tail_mask = (y > 0)
                if torch.sum(tail_mask) > 0:
                    tail_emb = embed[tail_mask]
                    tail_labels = y[tail_mask]
                    
                    if curr_gid not in global_tail_bank:
                        global_tail_bank[curr_gid] = {}
                    
                    unique_classes = torch.unique(tail_labels)
                    for c in unique_classes:
                        c_item = c.item()
                        c_emb = tail_emb[tail_labels == c]
                        
                        if c_item not in global_tail_bank[curr_gid]:
                            global_tail_bank[curr_gid][c_item] = c_emb
                        else:
                            global_tail_bank[curr_gid][c_item] = torch.cat([global_tail_bank[curr_gid][c_item], c_emb], dim=0)

            embedding_matrix = embedding_matrix[:max_group+1, :]

            # ==============================================================================
            # [Step 2] Calculate Adaptive Threshold (tau)
            # ==============================================================================
            print("[Info] Calculating Adaptive Threshold...")
            available_indices = torch.tensor(list(global_tail_bank.keys()), device=device)
            
            if len(available_indices) > 0:
                adaptive_tau = self.calculate_adaptive_threshold(embedding_matrix, available_indices, alpha=2.0)
            else:
                adaptive_tau = 0.0 
            
            print(f"[Info] Adaptive Threshold (tau): {adaptive_tau:.4f}")

            # ==============================================================================
            # [Pass 2] Multi-class Generation
            # ==============================================================================
            print("[Info] Pass 2: Generating Multi-class Synthetic Data...")
            
            for seq, k_mask, embd_ids, group_id, y in tqdm(dataloader):
                seq, k_mask, embd_ids, group_id, y = seq.to(device), k_mask.to(device), embd_ids.to(device), group_id.to(device), y.to(device)
                
                # Head (Class 0) samples are used as Canvas
                head_mask = (y == 0)

                if self.backbone == 'patchtst':
                    if self.uni:
                        seq = seq.reshape(seq.shape[0], 1, seq.shape[1], -1)
                else:
                    if self.uni:
                        seq = seq.reshape(seq.shape[0], 1, -1)
                
                if self.backbone == 'moment':
                    embed = self.embedder(x_enc=seq, input_mask=k_mask).embeddings
                elif self.backbone in ['chronos', 'moirai', 'timemoe']:
                    embed = self.embedder(seq, mask=k_mask)
                elif self.backbone in ['ts2vec', 'ts-tcc']:
                    loss, embed, z = self.embedder(seq, k_mask)
                elif self.backbone in ['tst', 'patchtst', 'timemae']:
                    embed, z, mask = self.embedder(seq, k_mask)
                
                embed = F.normalize(embed, p=2, dim=1)

                head_emb = embed[head_mask]
                N_head = head_emb.size(0)
                curr_gid = group_id[0].item()
                
                # If we have Head samples and global bank is not empty
                if N_head > 0 and len(available_indices) > 0:
                    
                    # [General Logic] Iterate over all Tail Classes
                    # Binary: range(1, 2) -> Class 1
                    # Multi: range(1, 5) -> Class 1, 2, 3, 4
                    for target_class in range(1, self.num_classes):
                        
                        # Filter groups that possess this specific target class
                        class_available_indices = [
                            gid for gid in global_tail_bank.keys() 
                            if target_class in global_tail_bank[gid]
                        ]
                        class_available_indices = torch.tensor(class_available_indices, device=device)
                        
                        if len(class_available_indices) == 0:
                            continue

                        # 1. Create Augmentation Plan for this Class
                        plan = self.create_augmentation_plan(
                            target_group_id=curr_gid,
                            target_normal_count=N_head, 
                            variable_emb_matrix=embedding_matrix,
                            available_indices=class_available_indices,
                            adaptive_tau=adaptive_tau
                        )
                        
                        if not plan:
                            continue

                        # 2. Execute Generation
                        for source_gid, count in plan:
                            # A. Source Tail Samples (Specific Class)
                            source_tail_emb = global_tail_bank[source_gid][target_class].to(device)
                            
                            src_indices = torch.randint(0, source_tail_emb.size(0), (count,), device=device)
                            batch_z_tail_source = source_tail_emb[src_indices]
                            
                            # B. Target Head Samples (Canvas & Reference)
                            head_indices = torch.randint(0, N_head, (count,), device=device)
                            batch_z_head_canvas = head_emb[head_indices]
                            batch_z_head_ref = head_emb[torch.randperm(N_head)[:count]]
                            
                            # Metadata
                            batch_k_mask = k_mask[head_indices] if k_mask is not None else None
                            batch_embd_ids = embd_ids[head_indices] if embd_ids is not None else None
                            
                            # C. Prompts
                            source_prompt = embedding_matrix[source_gid].unsqueeze(0).expand(count, -1)
                            target_prompt = embedding_matrix[curr_gid].unsqueeze(0).expand(count, -1)
                            
                            # D. Class Embedding Injection
                            batch_target_class = torch.full((count,), target_class, dtype=torch.long, device=device)
                            batch_z_class = self.tail_class_embedding(batch_target_class)
                            #batch_z_class = F.normalize(batch_z_class, p=2, dim=1)
                            
                            # E. Inference
                            delta = self.abnorm_generator.encoder(batch_z_head_ref, batch_z_tail_source, source_prompt, batch_z_class)
                            syn_emb = self.abnorm_generator.decoder(batch_z_head_canvas, delta, target_prompt, batch_z_class)
                            
                            # F. Store
                            generated_samples.append(syn_emb)
                            generated_group_id.append(torch.full((count,), curr_gid, device=device))
                            generated_y.append(batch_target_class) 
                            generated_k_mask.append(batch_k_mask)
                            generated_embd_ids.append(batch_embd_ids)

            # ==============================================================================
            # [Final Step] Aggregate and Return
            # ==============================================================================
            if len(generated_samples) > 0:
                generated_samples = torch.cat(generated_samples, dim=0)
                generated_group_id = torch.cat(generated_group_id, dim=0)
                generated_embd_ids = torch.cat(generated_embd_ids, dim=0)
                generated_y = torch.cat(generated_y, dim=0)
                generated_k_mask = torch.cat(generated_k_mask, dim=0)
                
                print(f"[Info] Total Generated Samples: {generated_samples.size(0)}")
                
                return {
                    'generated_samples': generated_samples, 
                    'generated_y': generated_y, 
                    'generated_k_mask': generated_k_mask, 
                    'generated_embd_ids': generated_embd_ids
                }
            else:
                print("[Info] No samples generated.")
                return {}