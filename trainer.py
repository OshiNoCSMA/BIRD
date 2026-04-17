import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils import EarlyStopping, hr_k, ndcg_k, set_color

class Trainer:
    def __init__(self, model, train_dataloader, valid_dataloader, test_dataloader, config):
        self.config = config
        self.main_config = config['Main']
        self.model_config = config['Model']
        self.train_config = config['Train']
        self.opt_config = config['Optimizer']
        self.sche_config = config['Scheduler']

        self.user_num = config['user_num']
        self.item_num = config['item_num']
        self.behavior_types = config['behavior_types']
        self.maxlen = self.model_config['maxlen']
        self.hidden_dims = self.model_config['hidden_dims']
        self.mask_id = 0

        self.cuda_condition = self.train_config['cuda_condition']
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model
        self.backbone = self.model_config['backbone']
        if self.cuda_condition:
            self.model.cuda()
        self.load = self.train_config['load']
        self.output_path = model.save_path
        self.best_model_output_path = model.best_model_save_path

        self.batch_size = self.train_config['batch_size']
        self.max_epochs = self.train_config['max_epochs']
        self.log_freq = self.train_config['log_freq']
        self.eval_freq = self.train_config['eval_freq']
        self.train_dataloader = train_dataloader
        self.valid_dataloader = valid_dataloader
        self.test_dataloader = test_dataloader

        betas = (self.opt_config['adam_beta1'], self.opt_config['adam_beta2'])
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.train_config['lr'],
                                          betas=betas, weight_decay=self.opt_config['weight_decay'])
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min',
                                                                    factor=self.sche_config['decay_factor'],
                                                                    verbose=True,
                                                                    min_lr=self.sche_config['min_lr'],
                                                                    # be careful not to confuse it with the 'patience' parameter in early stopping
                                                                    patience=self.sche_config['patience'])

        self.tau = self.train_config['tau']
        self.aug_type = self.train_config['aug_type']

        self.SSL = False
        if self.aug_type == 'BIRD':
            self.bird_config = config['BIRD']

            self.SSL = self.bird_config['SSL']
            self.mode = self.bird_config['mode']

            ## Perturbation NCE Loss
            self.wo_warm_up = self.bird_config['wo_warm_up']
            self.ratio = self.bird_config['ratio']
            self.bird_ptb_cl_type = self.bird_config['bird_ptb_cl_type']
            self.perturb_coef = self.bird_config['perturb_coef']
            self.ptb_tau = self.bird_config['bird_ptb_tau']
            self.perturb_nce_func = nn.CrossEntropyLoss()

            ## Behavior-Prob Aug NCE Loss
            self.bird_prob_cl_type = self.bird_config['bird_prob_cl_type']
            self.diffu_coef = self.bird_config['diffu_coef']
            self.prob_cl_coef = self.bird_config['prob_cl_coef']
            self.prob_tau = self.bird_config['bird_prob_aug_tau']

            self.beh_prob_nce_func = nn.CrossEntropyLoss()
        elif self.aug_type is not None:
            raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

        self.mask_default = self.mask_correlated_samples(self.batch_size)

        self.loss_type = self.train_config['loss_type']
        if self.loss_type == 'BCE':
            self.loss = self.BCELoss
        elif self.loss_type == 'CE':
            self.loss = nn.CrossEntropyLoss(ignore_index=0)
        else:
            raise NotImplementedError

        self.tensorboard_on = self.train_config['tensorboard_on']
        self.writer = None
        if self.tensorboard_on:
            self.writer = SummaryWriter(os.path.join(self.train_config['run_dir'],
                                                     f"{self.model.backbone_model_name}_{self.model.no}"))
            self._create_model_training_folder(self.writer)
        self.eval_item_mask = self.generate_eval_item_mask()
        self.test_item_mask = self.generate_test_item_mask()
        self.print_out_epoch = 0

    def _create_model_training_folder(self, writer):
        model_checkpoints_folder = os.path.join(writer.log_dir, 'checkpoints')
        if not os.path.exists(model_checkpoints_folder):
            os.makedirs(model_checkpoints_folder)

    def generate_eval_item_mask(self):
        row = []
        col = []
        data = []
        for _, id_tensors in enumerate(self.valid_dataloader):
            uid, input_item = id_tensors['user_id'], id_tensors['input_item']
            uid = uid.numpy()
            input_item = input_item.numpy()
            for idx, u in enumerate(uid):
                row.append(u)
                col.append(0)
                data.append(1)
                for i in input_item[idx]:
                    row.append(u)
                    col.append(i)
                    data.append(1)

        row = np.array(row)
        col = np.array(col)
        data = np.array(data)
        eval_item_mask = csr_matrix((data, (row, col)),
                                    shape=(self.user_num + 1, self.item_num + 1))

        return eval_item_mask

    def generate_test_item_mask(self):
        row = []
        col = []
        data = []
        for _, id_tensors in enumerate(self.test_dataloader):
            uid, input_item = id_tensors['user_id'], id_tensors['input_item']
            uid = uid.numpy()
            input_item = input_item.numpy()
            for idx, u in enumerate(uid):
                row.append(u)
                col.append(0)
                data.append(1)
                for i in input_item[idx]:
                    row.append(u)
                    col.append(i)
                    data.append(1)

        row = np.array(row)
        col = np.array(col)
        data = np.array(data)
        test_item_mask = csr_matrix((data, (row, col)),
                                    shape=(self.user_num + 1, self.item_num + 1))

        return test_item_mask

    def train(self):
        self.fit(self.train_dataloader)

    def valid(self):
        return self.fit(self.valid_dataloader, mode="eval")

    def test(self, record=True):
        return self.fit(self.test_dataloader, mode="test", record=record)

    def fit(self, dataloader, mode="train", record=True):
        raise NotImplementedError

    def load_model(self):
        checkpoint = torch.load(self.best_model_output_path)
        self.model.load_state_dict(checkpoint['model'])

    def calculate_rec_loss(self, seq_output, pos_ids, neg_ids=None, last_step=False):
        L, d = seq_output.size(-2), seq_output.size(-1)
        pos_ids = pos_ids.view(-1)
        valid_idx = pos_ids.nonzero().squeeze()

        if last_step:
            seq_output = seq_output[:, -1, :]
        reshape_seq_output = seq_output.view(-1, d)
        valid_seq_output = reshape_seq_output[valid_idx]

        if neg_ids is not None:
            pos_emb = self.model.item_emb(pos_ids)
            pos_item_emb = pos_emb.view(-1, d)
            valid_pos = pos_item_emb[valid_idx]
            pos_item_logits = torch.sum(valid_seq_output * valid_pos, -1)

            neg_emb = self.model.item_emb(neg_ids)
            neg_item_emb = neg_emb.view(-1, d)
            valid_neg = neg_item_emb[valid_idx]
            neg_item_logits = torch.sum(valid_seq_output * valid_neg, -1)

            loss = self.loss(pos_item_logits, neg_item_logits)

        else:
            valid_labels = pos_ids[valid_idx]
            all_item_embs = self.model.item_emb.weight
            valid_logits = torch.matmul(valid_seq_output, all_item_embs.transpose(0, 1))

            loss = self.loss(valid_logits, valid_labels)

        return loss


    def calculate_bird_perturb_cl_loss(self, seq_output, input_item, bbone_id_tensors, aug_id_tensors):
        avg_ptb_nce_loss = torch.tensor(0.0).to(self.device)

        if self.SSL:
            ptb_seq_output = self.model(input_item, bbone_id_tensors, aug_id_tensors) # (b, L, d)

            # within each batch, align the context of the last time step.
            if self.bird_ptb_cl_type == 'last':
                final_seq_output = seq_output[:, -1, :] # (b, d)
                final_ptb_seq_output = ptb_seq_output[:, -1, :] # (b, d)

            elif self.bird_ptb_cl_type == 'mean':
                final_seq_output = torch.mean(seq_output, dim=1) # (b, d)
                final_ptb_seq_output = torch.mean(ptb_seq_output, dim=1) # (b, d)

            elif self.bird_ptb_cl_type == 'cat':
                final_seq_output = seq_output.view(input_item.shape[0], -1) # (b, L*d)
                final_ptb_seq_output = ptb_seq_output.view(input_item.shape[0], -1)  # (b, L*d)

            else:
                raise NotImplementedError

            ptb_nce_logits, ptb_nce_labels = self.info_nce(
                final_seq_output,
                final_ptb_seq_output,
                temp=self.ptb_tau,
                sim='dot'
            )

            avg_ptb_nce_loss = self.perturb_nce_func(ptb_nce_logits, ptb_nce_labels)

        return avg_ptb_nce_loss

    def calculate_bird_beh_prob_cl_loss(self, aug_id_tensors, masks, bbone_id_tensors):
        '''
        Item representation diffusion with BIRD
        :param aug_id_tensors: id_tensors dict
            'mode': ['SR', 'MBSR', 'BSSR'],
            'aug_item_list': (B, L),
            'aug_bt_list': (B, L),
            'aug_bs_list': (B, L, bt),
            :param masks: [batch1_mask, batch2_mask], i.e., (B, L), where B = 2b
                For the remove operator, the mask elements corresponding to the idx are all 0;
                For the mask operator, the masked elements corresponding to the idx are mask_id, i.e., 0
                For the diffusion operator, the mask elements that need regeneration will be the ground truth item id of the position.
            :param bbone_id_tensors: dict of id tensors used for the backbone model forward phase
        :return:
        '''
        mode = aug_id_tensors['mode']
        aug_item_list = aug_id_tensors['aug_item_list']
        aug_bt_list = aug_id_tensors['aug_bt_list']
        aug_bs_list = aug_id_tensors['aug_bs_list']

        aug_item_batches = torch.cat(aug_item_list, dim=0).to(self.device)  # (B, L)
        if mode == 'SR':
            aug_b_batches = None
        elif mode == 'MBSR':
            aug_b_batches = torch.cat(aug_bt_list, dim=0).to(self.device)  # (B, L)
        elif mode == 'BSSR':
            aug_b_batches = torch.cat(aug_bs_list, dim=0).to(self.device)  # (B, L, bt)
        else:
            raise NotImplementedError("'mode' only available for ['SR', 'MBSR', 'BSSR']")

        masks = torch.cat(masks, dim=0).to(self.device)  # (B, L)
        tgt_item_batches = torch.where(
            (masks > 0) & (masks != self.mask_id), aug_item_batches, 0
        ).to(self.device) # (B, L), mask records the original item tokens used for cloze task with DM
        aug_seq_output = self.model(aug_item_batches, bbone_id_tensors)  # (B, L, d)

        updated_aug_id_tensors = {
            'mode': aug_id_tensors['mode'],
            'aug_item_batches': aug_item_batches,
            'tgt_item_batches': tgt_item_batches,
            'aug_b_batches': aug_b_batches,
        }
        Lt_term_loss, nll_loss, diffu_seq_output = self.model.BIRD_diffusion(updated_aug_id_tensors, aug_seq_output, masks)

        if self.bird_prob_cl_type == 'last':
            diffu_seq_output = diffu_seq_output[:, -1, :]  # (B, d)

        elif self.bird_prob_cl_type == 'mean':
            diffu_seq_output = torch.mean(diffu_seq_output, dim=1)  # (B, d)

        elif self.bird_prob_cl_type == 'cat':
            diffu_seq_output = diffu_seq_output.view(aug_item_batches.shape[0], -1) # (B, L*d)

        else:
            raise NotImplementedError

        batch_size = aug_item_batches.shape[0] // 2
        cl_output_slice = torch.split(diffu_seq_output, batch_size)

        # NCELoss
        nce_logits, nce_labels = self.info_nce(
            cl_output_slice[0], cl_output_slice[1],
            temp=self.prob_tau,
            sim='dot'
        )
        cl_loss = self.beh_prob_nce_func(nce_logits, nce_labels)

        return Lt_term_loss, nll_loss, cl_loss

    def BCELoss(self, pos_logits, neg_logits):
        '''
        Binary Cross Entropy Loss
        '''
        loss = torch.mean(
            -torch.log(torch.sigmoid(pos_logits) + 1e-24)
            - torch.log(1 - torch.sigmoid(neg_logits) + 1e-24)
        )
        return loss

    def calculate_all_item_scores(self, output):
        if output.size(-1) != self.hidden_dims: # (b, |I|+1)
            return output

        item_emb_weight = self.model.item_emb.weight # (|I|+1, d)
        # item side prob, (b, d) * (d, |I|+1) --> (b, |I|+1)
        item_scores = torch.matmul(output, item_emb_weight.transpose(0, 1))
        return item_scores

    def calculate_eval_metrics(self, mode, print_out_epoch, pred_item_list, ground_truth_list, record=True):
        NDCG_n_list, HR_n_list = [], []
        for k in [5, 10, 20]:
            NDCG_n_list.append(ndcg_k(pred_item_list, ground_truth_list, k))
            HR_n_list.append(hr_k(pred_item_list, ground_truth_list, k))

        eval_metrics_info = {
            "Epoch": print_out_epoch,
            "HR@5": "{:.4f}".format(HR_n_list[0]),
            "NDCG@5": "{:.4f}".format(NDCG_n_list[0]),
            "HR@10": "{:.4f}".format(HR_n_list[1]),
            "NDCG@10": "{:.4f}".format(NDCG_n_list[1]),
            "HR@20": "{:.4f}".format(HR_n_list[2]),
            "NDCG@20": "{:.4f}".format(NDCG_n_list[2]),
        }

        if self.writer is not None and record:
            if mode == 'eval':
                self.writer.add_scalars('NDCG@10', {'Valid': NDCG_n_list[1]}, print_out_epoch)
                self.writer.add_scalars('HR@10', {'Valid': HR_n_list[1]}, print_out_epoch)
            else:
                self.writer.add_scalars('NDCG@10', {'Test': NDCG_n_list[1]}, print_out_epoch)
                self.writer.add_scalars('HR@10', {'Test': HR_n_list[1]}, print_out_epoch)

        if mode == 'eval':
            print(set_color(str(eval_metrics_info), "cyan"))
        return [HR_n_list[0], NDCG_n_list[0], HR_n_list[1],
                NDCG_n_list[1], HR_n_list[2], NDCG_n_list[2]], str(eval_metrics_info)

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N)).bool()
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def info_nce(self, z_i, z_j, temp, sim='dot'):
        """
        :param: z_i: (b, d)
        :param: z_j: (b, d)
        :param: temp: temperature coefficient, tau
        :param: sim: similarity measurement, ['cos', 'dot']
        We do not sample negative examples explicitly. Instead, given a positive pair, similar to (Chen et al., 2017),
        the remaining samples in the minibatch are treated as negatives.
        """
        batch_size = z_i.shape[0]
        N = 2 * batch_size

        z = torch.cat((z_i, z_j), dim=0) # (2b, d)

        if sim == 'cos':
            sim = nn.functional.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / temp
        elif sim == 'dot':
            sim = torch.mm(z, z.T) / temp # (2b, 2b)

        sim_i_j = torch.diag(sim, batch_size) # (b,)
        sim_j_i = torch.diag(sim, -batch_size) # (b,)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1) # (2b, 1)
        if batch_size != self.batch_size:
            mask = self.mask_correlated_samples(batch_size)
        else:
            mask = self.mask_default
        negative_samples = sim[mask].reshape(N, -1) # (2b, 2b-2)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1) # (2b, 2b-1)
        return logits, labels

    def timestep_wise_info_nce(self, z_i, z_j, padding_mask, temp, sim='dot'):
        '''
        Computes timestep-wise InfoNCE over sequence representations with shape (b, L, d),
        i.e., for two (b, d) tensors at the \ell-th step.
        :param: z_i: (b, L, d)
        :param: z_j: (b, L, d)
        :param: padding_mask: (b, L)
        :param: temp: temperature coefficient, tau
        :param: sim: similarity measurement, ['cos', 'dot']
        '''
        B, L = z_i.shape[0], z_i.shape[1]
        N = 2*B

        z = torch.cat((z_i, z_j), dim=0)  # (2b, L, d)

        if sim == 'cos':
            z_norm = F.normalize(z, p=2, dim=-1) # (2b, L, d)

            z_i_expanded = z_norm.permute(1, 0, 2).unsqueeze(2) # (L, 2b, 1, d)
            z_j_expanded = z_norm.permute(1, 0, 2).unsqueeze(1) # (L, 1, 2b, d)

            sim = torch.sum(z_i_expanded * z_j_expanded, dim=-1) / temp # (L, 2b, 2b)

        elif sim == 'dot':
            sim = torch.einsum('bld,cld->lbc', z, z) / temp  # (L, 2b, 2b)

        z_padding_mask = torch.cat((padding_mask, padding_mask), dim=0) # (2b, L)
        sim_padding_mask = torch.einsum('bl,cl->lbc', z_padding_mask, z_padding_mask) # (L, 2b, 2b)
        sim = torch.where(sim_padding_mask, sim, -1e5) # set the logits at padding positions to a large negative value, (L, 2b, 2b)

        # extract sim_i_j and sim_j_i once
        positive_samples = sim[:, torch.arange(N).to(self.device),
                           torch.cat([torch.arange(B, N), torch.arange(0, B)]).to(self.device)] # (L, 2b)

        if B != self.batch_size:
            sim_diag_mask = self.mask_correlated_samples(B)
        else:
            sim_diag_mask = self.mask_default

        diag_mask_indices = torch.nonzero(sim_diag_mask, as_tuple=True)
        rows, cols = diag_mask_indices
        negative_samples = sim[:, rows, cols].reshape(L, N, -1) # (L, 2b, 2b-2)
        positive_samples = positive_samples.unsqueeze(-1) # (L, 2b, 1)

        logits = torch.cat((positive_samples, negative_samples), dim=-1) # (L, 2b, 2b-1)
        logits = logits.reshape(-1, logits.size(-1)) # (L*2b, 2b-1)
        labels = torch.zeros(logits.size(0)).to(self.device).long()

        # (2b, L) --> (L, 2b) --> (L*2b), pay attention to the consistency of the order
        logits_mask = torch.cat((padding_mask, padding_mask), dim=0).permute(-1, 0).flatten()
        return logits[logits_mask], labels[logits_mask]

class CustomizedTrainer(Trainer):
    def __init__(self, model, train_dataloader, valid_dataloader, test_dataloader, config):
        super(CustomizedTrainer, self).__init__(
            model, train_dataloader, valid_dataloader, test_dataloader, config
        )

    def load_checkpoint(self):
        if self.load:
            print('Load training config from checkpoint file...\n')
            checkpoint = torch.load(self.output_path)
            self.model.load_state_dict(checkpoint['model'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.scheduler.load_state_dict(checkpoint['scheduler'])
            self.current_epoch = checkpoint['epoch']
            self.early_stopping = checkpoint['early_stop']

            torch.set_rng_state(checkpoint['rng_state'])
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])
            np.random.set_state(checkpoint['numpy_rng_state'])
            random.setstate(checkpoint['python_rng_state'])

            if checkpoint['dataloader_rng_state'] is not None:
                self.dataloader.generator.set_state(checkpoint['dataloader_rng_state'])

        else:
            self.current_epoch = 0
            self.early_stopping = EarlyStopping(
                save_path=self.output_path,
                best_model_save_path=self.best_model_output_path
            )

    def customize_pre_settings(self, epoch):
        self.total_rec_loss = 0.0
        self.total_joint_loss = 0.0

        if self.aug_type == 'BIRD':
            self.total_bird_perturb_loss = 0.0
            self.total_bird_diffu_loss = 0.0
            self.total_bird_beh_prob_cl_loss = 0.0

            current_perturb_coef = (epoch / (self.max_epochs * self.ratio)) * self.perturb_coef \
                if not self.wo_warm_up else self.perturb_coef
            self.warming_perturb_coef = min(current_perturb_coef, self.perturb_coef)

        else:
            self.warming_perturb_coef = 0.0

    def customize_bbone_id_tensors(self, id_tensors):
        # Build the backbone-specific side inputs.
        # `input_item` is passed separately to `self.model(...)`, so only extra keys are stored here.
        if self.backbone in ['SA', 'GRU']:
            self.bbone_id_tensors = {}

        elif self.backbone in ['CNN']:
            user_id = id_tensors['user_id'].to(self.device)
            self.bbone_id_tensors = {'user_id': user_id}

        else:
            raise NotImplementedError(
                'Backbone model only available for ["SA", "GRU", and "CNN"]'
            )

    def customize_aug_id_tensors(self, id_tensors):
        # Customized param dict for different augmentation techniques...
        if self.aug_type == 'BIRD':
            input_bt = id_tensors['input_bt'].to(self.device)
            input_bs = id_tensors['input_bs'].to(self.device)

            self.aug_id_tensors = {
                'perturb': True,
                'mode': self.mode,
                'input_bt': input_bt,
                'input_bs': input_bs
            }

        else:
            self.aug_id_tensors = {}

    def customize_trn(self, id_tensors):
        '''
        user_id: (b,)
        input_item: (b, L)
        input_bt: (b, L)
        input_bs: (b, L, bt)
        target_item: (b, L)
        target_bt: (b, L)
        target_bs: (b, L, bt)
        target_neg: (b, L)
        ground_truth: (b, 1)

        Notes:
        - `input_item` is always passed to `self.model(...)` as a standalone argument.
        - `self.bbone_id_tensors` only stores additional backbone-specific inputs such as `user_id` for Caser.
        '''
        input_item = id_tensors['input_item'].to(self.device)
        target_item = id_tensors['target_item'].to(self.device)
        target_neg = id_tensors['target_neg'].to(self.device)

        self.customize_bbone_id_tensors(id_tensors)
        self.customize_aug_id_tensors(id_tensors)

        seq_output = self.model(input_item, self.bbone_id_tensors)

        if self.loss_type == 'BCE':
            rec_loss = self.calculate_rec_loss(seq_output, target_item, target_neg)
        elif self.loss_type == 'CE':
            rec_loss = self.calculate_rec_loss(seq_output, target_item)
        else:
            raise NotImplementedError

        self.joint_loss = rec_loss
        self.total_rec_loss += rec_loss.item()

        return rec_loss, seq_output

    def custom_aux_trn_loss(self, id_tensors, seq_output):
        input_item = id_tensors['input_item'].to(self.device)

        if self.aug_type == 'BIRD':
            # Perturbation emb level cl loss
            perturb_loss = self.calculate_bird_perturb_cl_loss(
                seq_output,
                input_item,
                self.bbone_id_tensors,
                self.aug_id_tensors
            )

            self.total_bird_perturb_loss += perturb_loss.item()
            self.joint_loss += self.warming_perturb_coef * perturb_loss

            # Behavior-prob seq-aug level cl loss
            masks_list = id_tensors['masks_list']
            self.aug_id_tensors2 = {
                'mode': self.mode,
                'aug_item_list': id_tensors['aug_item_list'],
                'aug_bt_list': id_tensors['aug_bt_list'],
                'aug_bs_list': id_tensors['aug_bs_list']
            }

            bird_Lt_loss, bird_nll_loss, beh_prob_cl_loss = self.calculate_bird_beh_prob_cl_loss(
                self.aug_id_tensors2,
                masks_list,
                self.bbone_id_tensors
            )
            bird_diffu_loss = bird_Lt_loss + bird_nll_loss
            self.total_bird_diffu_loss += bird_diffu_loss.item()
            self.total_bird_beh_prob_cl_loss += beh_prob_cl_loss.item()
            self.joint_loss += (self.diffu_coef * bird_diffu_loss + self.prob_cl_coef * beh_prob_cl_loss)

    def update_params(self):
        self.optimizer.zero_grad()
        self.joint_loss.backward()
        self.optimizer.step()
        self.total_joint_loss += self.joint_loss.item()

    def scheduler_step(self, iter_data_len):
        self.avg_rec_loss = self.total_rec_loss / iter_data_len
        self.avg_joint_loss = self.total_joint_loss / iter_data_len
        self.scheduler.step(self.avg_joint_loss)

    def customize_loss_info(self, epoch, iter_data_len):
        if self.writer is not None:
            self.writer.add_scalars('Loss', {f'Rec {self.loss_type} Loss': self.avg_rec_loss}, epoch)
            self.writer.add_scalars('Loss', {'Joint Loss': self.avg_joint_loss}, epoch)

        if self.aug_type == 'BIRD':
            avg_bird_perturb_loss = self.total_bird_perturb_loss / iter_data_len
            avg_bird_diffu_loss = self.total_bird_diffu_loss / iter_data_len
            avg_bird_beh_prob_cl_loss = self.total_bird_beh_prob_cl_loss / iter_data_len

            if self.writer is not None:
                self.writer.add_scalars('Loss', {'Ptb Loss': avg_bird_perturb_loss}, epoch)
                self.writer.add_scalars('Loss', {'Diffu Loss': avg_bird_diffu_loss}, epoch)
                self.writer.add_scalars('Loss', {'Beh-prob CL Loss': avg_bird_beh_prob_cl_loss}, epoch)

            loss_info = {
                "Epoch": epoch + 1,
                f"Rec {self.loss_type} Loss": "{:.6f}".format(self.avg_rec_loss),
                f"Ptb Loss": "{:.6f}".format(avg_bird_perturb_loss),
                f"Diffu Loss": "{:.6f}".format(avg_bird_diffu_loss),
                f"Beh-prob CL Loss": "{:.6f}".format(avg_bird_beh_prob_cl_loss),
                "Joint Loss": "{:.6f}".format(self.avg_joint_loss)
            }
        else:
            loss_info = {
                "Epoch": epoch + 1,
                f"Rec {self.loss_type} Loss": "{:.6f}".format(self.avg_rec_loss),
                "Joint Loss": "{:.6f}".format(self.avg_joint_loss)
            }

        if (epoch + 1) % self.log_freq == 0:
            print(set_color(str(loss_info), "yellow"))

    def pack_customized_checkpoint(self):
        return {
            'model': self.model,
            'generator': self.dataloader.generator,
            'optimizer': self.optimizer,
            'scheduler': self.scheduler
        }

    def early_stop_info_printout(self, early_stopping, max_epochs=False):
        if max_epochs:
            print("Reach the max number of epochs!")
        else:
            print("Early Stopping")

        best_scores_info = {
            "HR@5": "{:.4f}".format(early_stopping.best_scores[0]),
            "NDCG@5": "{:.4f}".format(early_stopping.best_scores[1]),
            "HR@10": "{:.4f}".format(early_stopping.best_scores[2]),
            "NDCG@10": "{:.4f}".format(early_stopping.best_scores[3]),
            "HR@20": "{:.4f}".format(early_stopping.best_scores[4]),
            "NDCG@20": "{:.4f}".format(early_stopping.best_scores[5]),
        }

        print(set_color(f'\nBest Valid (' +
                        str(early_stopping.best_valid_epoch) +
                        ') Scores: ' +
                        str(best_scores_info) + '\n', 'cyan'))

    def customize_eval(self, id_tensors):
        self.customize_bbone_id_tensors(id_tensors)
        input_item = id_tensors['input_item'].to(self.device)

        seq_output = self.model(input_item, self.bbone_id_tensors)
        last_step_output = seq_output[:, -1, :]

        # batch of recommendation results, (b, |I|+1)
        item_scores = self.calculate_all_item_scores(last_step_output).cpu().data.numpy().copy()
        return item_scores

    def fit(self, dataloader, mode="train", record=True):
        assert mode in {"train", "eval", "test"}
        print(set_color("Rec Model mode: " + mode, "green"))

        if mode == "train":
            self.dataloader = dataloader
            print(set_color(f"Rec dataset Num of batch: {len(self.dataloader)}", "white"))

            self.load_checkpoint()
            self.model.train()
            for epoch in range(self.current_epoch, self.max_epochs):
                self.customize_pre_settings(epoch)

                iter_data = tqdm(enumerate(self.dataloader), total=len(self.dataloader))
                for i, id_tensors in iter_data:
                    rec_loss, seq_output = self.customize_trn(id_tensors)
                    self.custom_aux_trn_loss(id_tensors, seq_output)
                    self.update_params()

                self.scheduler_step(len(iter_data))
                self.customize_loss_info(epoch, len(iter_data))

                if (epoch+1) % self.eval_freq == 0:
                    self.print_out_epoch = epoch + 1
                    scores, _ = self.valid()
                    # _, _ = self.test()
                    checkpoint_dict = self.pack_customized_checkpoint()
                    self.early_stopping(scores, epoch+1, checkpoint_dict)
                    if self.early_stopping.early_stop:
                        self.early_stop_info_printout(self.early_stopping, max_epochs=False)
                        break

                    self.model.train()

            if not self.early_stopping.early_stop:
                self.early_stop_info_printout(self.early_stopping, max_epochs=True)

            # test phase
            self.model.load_state_dict(torch.load(self.best_model_output_path)['model'])
            _, test_info = self.test(record=False)
            print(set_color(f'\nFinal Test Metrics: ' +
                            test_info + '\n', 'pink'))

        else:
            self.model.eval()
            # bcov_info = torch.mean(self.model.bsem4item.weight[1:] ** 2, dim=1)
            # print(bcov_info)

            # # save item embedding weights for 2D T-SNE visualization
            # item_embs = self.model.item_emb.weight.detach()
            # item_embs_npy = item_embs.cpu().numpy()
            # np.save(f'{self.main_config["dataset"].lower()}_{self.aug_type}_item_embs.npy', item_embs_npy)

            iter_data = tqdm(enumerate(dataloader), total=len(dataloader))
            pred_item_list = None
            ground_truth_list = None

            with torch.no_grad():
                for i, id_tensors in iter_data:
                    ground_truth = id_tensors['ground_truth'].to(self.device)
                    item_scores = self.customize_eval(id_tensors)

                    # extract top-20 prob of item idx
                    top_idx = np.argpartition(item_scores, -20)[:, -20:]
                    topn_scores = item_scores[np.arange(len(top_idx))[:, None], top_idx] # (b, 20)
                    # from large to small prob
                    topn_idx = np.argsort(topn_scores)[:, ::-1] # (b, 20)
                    batch_pred_item_list = top_idx[np.arange(len(top_idx))[:, None], topn_idx] # (b, 20)

                    if i == 0:
                        pred_item_list = batch_pred_item_list
                        ground_truth_list = ground_truth.cpu().data.numpy()
                    else:
                        pred_item_list = np.append(pred_item_list, batch_pred_item_list, axis=0)
                        ground_truth_list = np.append(ground_truth_list, ground_truth.cpu().data.numpy(), axis=0)

            return self.calculate_eval_metrics(mode, self.print_out_epoch,
                                               pred_item_list, ground_truth_list, record=record)

        if self.writer is not None:
            self.writer.close()
