import random

import numpy as np
import torch
from torch.utils.data import Dataset

from augmentation import (
    BIRD_Copy,
    BIRD_Diffusion,
    BIRD_Mask,
    BIRD_Prob_Random,
    BIRD_Random,
    BIRD_Remove,
    Prob_Diffusion,
    Prob_Mask,
    Prob_Remove,
)


def neg_sample(seq_item, itemset):
    seq_item_set = set(seq_item)
    neg_item_idx = random.randint(0, len(itemset) - 1)
    neg_item = itemset[neg_item_idx]
    while neg_item in seq_item_set:
        neg_item_idx = random.randint(0, len(itemset) - 1)
        neg_item = itemset[neg_item_idx]
    return neg_item


class AbstractDataset(Dataset):
    def __init__(self, config, data, data_type='train'):
        self.config = config
        (
            self.train_data,
            self.valid_data,
            self.bvt_data,
            self.test_data,
            userset,
            itemset,
            self.all_behavior_type,
        ) = data

        self.itemset = list(itemset)
        self.userset = list(userset)
        self.item_num = config['item_num']
        self.data_type = data_type

        model_config = config['Model']
        train_config = config['Train']
        self.maxlen = model_config['maxlen']
        self.aug_type = train_config['aug_type']
        self.usage_of_data = train_config['usage_of_data']


class AbstractAugRecDataset(AbstractDataset):
    def __init__(self, config, data, data_type='train'):
        super().__init__(config=config, data=data, data_type=data_type)
        self.base_transform = None
        self.SSL = False

        if self.aug_type is None:
            return

        if self.aug_type != 'BIRD':
            raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

        bird_config = config['BIRD']
        self.SSL = bird_config['SSL']
        self.mode = bird_config['mode']
        self.mask_id = bird_config['mask_id']

        if self.data_type == 'train' and self.SSL:
            self.bird_aug_type = bird_config['bird_aug_type']
            if bird_config['mode'] == 'SR':
                self.seq_augs = {
                    'remove': BIRD_Remove(tao=bird_config['bird_tao']),
                    'mask': BIRD_Mask(gamma=bird_config['bird_gamma']),
                    'diffusion': BIRD_Diffusion(beta=bird_config['bird_beta']),
                    'copy': BIRD_Copy(),
                    'random': BIRD_Random(
                        tao=bird_config['bird_tao'],
                        gamma=bird_config['bird_gamma'],
                        beta=bird_config['bird_beta'],
                        mask_id=self.mask_id,
                    ),
                }
            else:
                self.seq_augs = {
                    'remove': Prob_Remove(tao=bird_config['bird_tao']),
                    'mask': Prob_Mask(gamma=bird_config['bird_gamma']),
                    'diffusion': Prob_Diffusion(beta=bird_config['bird_beta']),
                    'copy': BIRD_Copy(),
                    'random': BIRD_Prob_Random(
                        tao=bird_config['bird_tao'],
                        gamma=bird_config['bird_gamma'],
                        beta=bird_config['bird_beta'],
                        mask_id=self.mask_id,
                    ),
                }
            self.base_transform = self.seq_augs[self.bird_aug_type]

    def bird_aug(self, ori_item_seq, cur_tensors, **kwargs):
        aug_seqs = []
        aug_bt_seqs = []
        aug_bs_seqs = []
        masks = []

        for _ in range(2):
            if self.mode == 'SR':
                sub_aug_input_seq, sub_mask = self.base_transform(ori_item_seq)

            elif self.mode == 'MBSR':
                ori_input_bt = kwargs['input_bt']
                sub_aug_input_seq, sub_aug_bt_seq, sub_mask = self.base_transform(
                    ori_item_seq,
                    ori_input_bt,
                    beh_intensity=ori_input_bt,
                )

                pad_len = self.maxlen - len(sub_aug_input_seq)
                aug_bt_seq = [0] * pad_len + sub_aug_bt_seq
                aug_bt_seq = aug_bt_seq[-self.maxlen:]
                aug_bt_seqs.append(torch.tensor(aug_bt_seq, dtype=torch.long))

            elif self.mode == 'BSSR':
                ori_input_bs = kwargs['input_bs']
                bs_intensity = (np.array(ori_input_bs) * (2 ** np.arange(self.all_behavior_type))).sum(axis=1)
                sub_aug_input_seq, sub_aug_bs_seq, sub_mask = self.base_transform(
                    ori_item_seq,
                    ori_input_bs,
                    beh_intensity=bs_intensity,
                )

                pad_len = self.maxlen - len(sub_aug_input_seq)
                aug_bs_seq = [[0] * self.all_behavior_type] * pad_len + sub_aug_bs_seq
                aug_bs_seq = aug_bs_seq[-self.maxlen:]
                aug_bs_seqs.append(torch.tensor(aug_bs_seq, dtype=torch.long))

            else:
                raise ValueError("'mode' value should be 'SR', 'MBSR' or 'BSSR'!")

            pad_len = self.maxlen - len(sub_aug_input_seq)
            auged_input_seq = [0] * pad_len + sub_aug_input_seq
            mask = [0] * pad_len + sub_mask
            auged_input_seq = auged_input_seq[-self.maxlen:]
            mask = mask[-self.maxlen:]

            aug_seqs.append(torch.tensor(auged_input_seq, dtype=torch.long))
            masks.append(torch.tensor(mask, dtype=torch.bool))

        cur_tensors.update({
            'aug_item_list': aug_seqs,
            'aug_bt_list': aug_bt_seqs,
            'aug_bs_list': aug_bs_seqs,
            'masks_list': masks,
        })
        return cur_tensors


class SRecDataset(AbstractAugRecDataset):
    def __init__(self, config, data, data_type='train'):
        super().__init__(config=config, data=data, data_type=data_type)

    def _pack_up_data_to_tensor(self, user_id, term_seq, lack=False):
        seq_item = [term for term in term_seq]
        ori_item_seq, target_item = seq_item[:-1], seq_item[1:]

        ground_truth = [0] if lack else [seq_item[-1]]
        target_neg = [neg_sample(seq_item, self.itemset) for _ in target_item]

        pad_len = self.maxlen - len(ori_item_seq)
        input_item = [0] * pad_len + ori_item_seq
        target_item = [0] * pad_len + target_item
        target_neg = [0] * pad_len + target_neg

        if self.data_type != 'train' or self.usage_of_data == 'Truncated' or len(input_item) <= self.maxlen:
            input_item = input_item[-self.maxlen:]
            target_item = target_item[-self.maxlen:]
            target_neg = target_neg[-self.maxlen:]
        else:
            begin_idx = np.random.randint(0, len(input_item) - self.maxlen + 1)
            input_item = input_item[begin_idx:begin_idx + self.maxlen]
            target_item = target_item[begin_idx:begin_idx + self.maxlen]
            target_neg = target_neg[begin_idx:begin_idx + self.maxlen]

        return {
            'user_id': torch.tensor(user_id, dtype=torch.long),
            'input_item': torch.tensor(input_item, dtype=torch.long),
            'target_item': torch.tensor(target_item, dtype=torch.long),
            'target_neg': torch.tensor(target_neg, dtype=torch.long),
            'ground_truth': torch.tensor(ground_truth, dtype=torch.long),
        }

    def __getitem__(self, index):
        user_id = index + 1
        assert self.data_type in {'train', 'valid', 'test'}

        if self.data_type == 'train':
            term_list = self.train_data[user_id]
            return self._pack_up_data_to_tensor(user_id, term_list, lack=False)
        if self.data_type == 'valid':
            term_list = self.train_data[user_id] + self.valid_data[user_id]
            lack = len(self.valid_data[user_id]) == 0
            return self._pack_up_data_to_tensor(user_id, term_list, lack=lack)

        term_list = self.train_data[user_id] + self.valid_data[user_id] + self.bvt_data[user_id] + self.test_data[user_id]
        lack = len(self.test_data[user_id]) == 0
        return self._pack_up_data_to_tensor(user_id, term_list, lack=lack)

    def __len__(self):
        return len(self.train_data)


class BSSRecDataset(AbstractAugRecDataset):
    def __init__(self, config, data, data_type='train'):
        super().__init__(config=config, data=data, data_type=data_type)

    def _pack_up_data_to_tensor(self, user_id, term_seq, lack=False):
        seq_item = [term[0] for term in term_seq]
        seq_bt = [term[1] for term in term_seq]
        seq_bs = [term[2] for term in term_seq]

        ori_item_seq, target_item = seq_item[:-1], seq_item[1:]
        ori_input_bt, target_bt = seq_bt[:-1], seq_bt[1:]
        ori_input_bs, target_bs = seq_bs[:-1], seq_bs[1:]

        ground_truth = [0] if lack else [seq_item[-1]]
        target_neg = [neg_sample(seq_item, self.itemset) for _ in target_item]

        pad_len = self.maxlen - len(ori_item_seq)
        input_item = [0] * pad_len + ori_item_seq
        input_bt = [0] * pad_len + ori_input_bt
        input_bs = [[0] * self.all_behavior_type] * pad_len + ori_input_bs
        target_item = [0] * pad_len + target_item
        target_bt = [0] * pad_len + target_bt
        target_bs = [[0] * self.all_behavior_type] * pad_len + target_bs
        target_neg = [0] * pad_len + target_neg

        if self.data_type != 'train' or self.usage_of_data == 'Truncated' or len(input_item) <= self.maxlen:
            input_item = input_item[-self.maxlen:]
            input_bt = input_bt[-self.maxlen:]
            input_bs = input_bs[-self.maxlen:]
            target_item = target_item[-self.maxlen:]
            target_bt = target_bt[-self.maxlen:]
            target_bs = target_bs[-self.maxlen:]
            target_neg = target_neg[-self.maxlen:]
        else:
            begin_idx = np.random.randint(0, len(input_item) - self.maxlen + 1)
            input_item = input_item[begin_idx:begin_idx + self.maxlen]
            input_bt = input_bt[begin_idx:begin_idx + self.maxlen]
            input_bs = input_bs[begin_idx:begin_idx + self.maxlen]
            target_item = target_item[begin_idx:begin_idx + self.maxlen]
            target_bt = target_bt[begin_idx:begin_idx + self.maxlen]
            target_bs = target_bs[begin_idx:begin_idx + self.maxlen]
            target_neg = target_neg[begin_idx:begin_idx + self.maxlen]

        one_id_tensors = {
            'user_id': torch.tensor(user_id, dtype=torch.long),
            'input_item': torch.tensor(input_item, dtype=torch.long),
            'input_bt': torch.tensor(input_bt, dtype=torch.long),
            'input_bs': torch.tensor(input_bs, dtype=torch.long),
            'target_item': torch.tensor(target_item, dtype=torch.long),
            'target_bt': torch.tensor(target_bt, dtype=torch.long),
            'target_bs': torch.tensor(target_bs, dtype=torch.long),
            'target_neg': torch.tensor(target_neg, dtype=torch.long),
            'ground_truth': torch.tensor(ground_truth, dtype=torch.long),
        }

        if self.data_type == 'train' and self.aug_type == 'BIRD' and self.SSL:
            bird_params_dict = {'input_bt': ori_input_bt, 'input_bs': ori_input_bs}
            one_id_tensors = self.bird_aug(ori_item_seq, one_id_tensors, **bird_params_dict)

        return one_id_tensors

    def __getitem__(self, index):
        user_id = index + 1
        assert self.data_type in {'train', 'valid', 'test'}

        if self.data_type == 'train':
            term_list = self.train_data[user_id]
            return self._pack_up_data_to_tensor(user_id, term_list, lack=False)
        if self.data_type == 'valid':
            term_list = self.train_data[user_id] + self.valid_data[user_id]
            lack = len(self.valid_data[user_id]) == 0
            return self._pack_up_data_to_tensor(user_id, term_list, lack=lack)

        term_list = self.train_data[user_id] + self.valid_data[user_id] + self.bvt_data[user_id] + self.test_data[user_id]
        lack = len(self.test_data[user_id]) == 0
        return self._pack_up_data_to_tensor(user_id, term_list, lack=lack)

    def __len__(self):
        return len(self.train_data)