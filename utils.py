import os
import math
import yaml
import torch
import random
import numpy as np
from collections import defaultdict

from datasets import SRecDataset, BSSRecDataset
from datafactory.SequentialDataset import SequentialDataset
from datafactory.NaturalBehaviorSetDataset import NaturalBehaviorSetDataset
from datafactory.MultiBehaviorSequentialDataset import MultiBehaviorSequentialDataset
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

main_args_list = [
    'dataset',
    'config_files',
    'output_dir',
    'do_eval'
]

train_args_list = [
    'lr',
    'batch_size',
    'max_epochs',
    'log_freq',
    'eval_freq',
    'load',
    'seed',
    'no_cuda',
    'cuda_condition',
    'tensorboard_on',
    'run_dir',
    'usage_of_data',
    'loss_type',
    'aug_type',
    'tau',
]

model_args_list = [
    'backbone',
    'init_std',
    'pert_init_std',
    'hidden_dims',
    'maxlen',
    'no'
]

########## For 'SA' backbone ##########
SASRec_args_list = [
    'sals',
    'sal_heads',
    'sal_dropout'
]

########## For 'GRU' backbone ##########
GRU4Rec_args_list = [
    'hidden_states',
    'num_layers',
    'gru_dropout'
]

########## For 'CNN' backbone ##########
Caser_args_list = [
    'nv',
    'nh',
    'conv_h_maxlen',
    'caser_dropout'
]

########## For 'BIRD' Aug ##########
BIRD_args_list = [
    'SSL',
    'mode',
    'pretrained',
    'wo_warm_up',
    'cov_acti',
    'ratio',
    'bird_ptb_cl_type',
    'bird_ptb_tau',
    'perturb_coef',
    'bird_aug_type',
    'bird_tao',
    'bird_gamma',
    'bird_beta',
    'rescale_timesteps',
    'timesteps',
    'sche_name',
    'scale',
    'beta_start',
    'beta_end',
    'hidden_dropout_prob',
    'diffu_loss_type',
    'btenc_num_blocks',
    'btenc_heads',
    'attn_dropout_prob',
    'bidirectional',
    'diffu_coef',
    'ddim_step',
    'bird_prob_cl_type',
    'bird_prob_aug_tau',
    'prob_cl_coef'
]

optimizer_args_list = [
    'weight_decay',
    'adam_beta1',
    'adam_beta2'
]

scheduler_args_list = [
    'decay_factor',
    'min_lr',
    'patience'
]

def clear_dict(d):
    if d is None:
        return None
    elif isinstance(d, list):
        return list(filter(lambda x: x is not None, map(clear_dict, d)))
    elif not isinstance(d, dict):
        return d
    else:
        r = dict(
                filter(lambda x: x[1] is not None,
                    map(lambda x: (x[0], clear_dict(x[1])),
                        d.items())))
        if not bool(r):
            return None
        return r

def setup_global_seed(SEED):
    print(f'Global SEED is setup as {SEED}.')

    os.environ["PYTHONHASHSEED"] = str(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True

def load_config_files(base_path, args):
    backbone = args.backbone
    aug_type = args.aug_type

    base_path = base_path + f'{args.dataset}/'
    file_name_prefix = f'{args.dataset}_'

    # backbone prefix
    if backbone in ['SA', 'GRU', 'CNN']:
        base_path += f'{args.backbone}/'
        file_name_prefix += f'{args.backbone}'
    else:
        raise NotImplementedError(
            'Backbone model only available for ["SA", "GRU", and "CNN"]'
        )

    # augmentation prefix
    if aug_type == None:
        file_name = file_name_prefix + f'.yaml'
    elif aug_type == 'BIRD':
        file_name = file_name_prefix + f'_BIRD_{args.SSL}_{args.mode}.yaml'
    else:
        raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

    file_path = base_path + file_name
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            yaml_config = yaml.load(f.read(), Loader=yaml.FullLoader)
    except:
        raise ValueError(
            f"Parameters not implemented within dataset: {args.dataset}, "
            f"backbone: {args.backbone} "
            f"and aug_type: {args.aug_type}"
        )

    clean_cmd_args = clear_dict(vars(args))
    yaml_config['Main'].update({k: v for k, v in clean_cmd_args.items() if k in main_args_list})
    yaml_config['Train'].update({k: v for k, v in clean_cmd_args.items() if k in train_args_list})
    yaml_config['Model'].update({k: v for k, v in clean_cmd_args.items() if k in model_args_list})

    if backbone == 'SA':
        yaml_config['SASRec'].update({k: v for k, v in clean_cmd_args.items() if k in SASRec_args_list})
    elif backbone == 'GRU':
        yaml_config['GRU4Rec'].update({k: v for k, v in clean_cmd_args.items() if k in GRU4Rec_args_list})
    elif backbone == 'CNN':
        yaml_config['Caser'].update({k: v for k, v in clean_cmd_args.items() if k in Caser_args_list})
    else:
        raise NotImplementedError(
            'Backbone model only available for ["SA", "GRU", and "CNN"]'
        )

    if aug_type == None:
        yaml_config['Train'].update({'aug_type': None})
    elif aug_type == 'BIRD':
        yaml_config['BIRD'].update({k: v for k, v in clean_cmd_args.items() if k in BIRD_args_list})
    else:
        raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

    return yaml_config

def show_args_info(args):
    pad = 26
    category_list = ['Main', 'Train', 'Model', 'Optimizer', 'Scheduler']
    whole_args_list = dict()
    whole_args_list['Main'] = main_args_list
    whole_args_list['Train'] = train_args_list
    whole_args_list['Model'] = model_args_list
    whole_args_list['Optimizer'] = optimizer_args_list
    whole_args_list['Scheduler'] = scheduler_args_list

    backbone = args.Model['backbone']
    if backbone == 'SA':
        category_list.append('SASRec')
        whole_args_list['SASRec'] = SASRec_args_list
    elif backbone == 'GRU':
        category_list.append('GRU4Rec')
        whole_args_list['GRU4Rec'] = GRU4Rec_args_list
    elif backbone == 'CNN':
        category_list.append('Caser')
        whole_args_list['Caser'] = Caser_args_list
    else:
        raise NotImplementedError(
            'Backbone model only available for ["SA", "GRU", and "CNN"]'
        )

    aug_type = args.Train['aug_type']
    if aug_type == None:
        pass
    elif aug_type == 'BIRD':
        category_list.append(aug_type)
        whole_args_list[aug_type] = BIRD_args_list
    else:
        raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

    args_info = set_color("*" * pad + f" Configure Info: " + f"*" * (pad+1) + '\n', 'red')
    for category in category_list:
        args_info += set_color(category + ' Hyper Parameters:\n', 'pink')
        args_info += '\n'.join([(set_color("{:<32}", 'cyan') + ' : ' + set_color("{:>35}", 'yellow')).format(
            arg_name, str(arg_value) if arg_value is None else arg_value)
            for arg_name, arg_value in vars(args)[category].items() if arg_name in whole_args_list[category]])
        args_info += '\n'
    print(args_info)

def check_output_path(output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"{output_dir} has been automatically created..." )

def set_color(log, color, highlight=True):
    color_set = ['black', 'red', 'green', 'yellow', 'blue', 'pink', 'cyan', 'white']
    try:
        index = color_set.index(color)
    except:
        index = len(color_set) - 1
    prev_log = '\033['
    if highlight:
        prev_log += '1;3'
    else:
        prev_log += '0;3'
    prev_log += str(index) + 'm'
    return prev_log + log + '\033[0m'

def determine_behavior_type(l):
    idx = len(l)
    while(idx):
        if int(l[idx-1]) == 1:
            return idx
        idx -= 1
    return idx

def prepare_data_aug(user_train, config):
    '''user_train: <dict>'''
    train_config = config['Train']
    model_config = config['Model']

    if train_config['usage_of_data'] is None or train_config['usage_of_data'] == "Truncated":
        maxlen = model_config['maxlen']
    elif train_config['usage_of_data'] == "All":
        maxlen = 0
    else:
        raise NotImplementedError('"usage_of_data" should be ["Truncated", "All"]')

    whole_uid_list, whole_term_list = [], []
    for i, u in enumerate(user_train):
        trunc_term_list = user_train[u][-maxlen:]
        whole_uid_list += [u] * len(trunc_term_list)
        whole_term_list += trunc_term_list

    last_uid = None
    seq_start = 0
    maxlen = model_config['maxlen']
    uid_list, term_slice_list, target_term, term_list_length = [], [], [], []
    for i, uid in enumerate(whole_uid_list):
        if last_uid != uid:
            last_uid = uid
            seq_start = i
        else:
            if i - seq_start > maxlen:
                seq_start += 1
            uid_list.append(uid)
            term_slice_list.append(slice(seq_start, i))
            target_term.append(whole_term_list[i])
            term_list_length.append(i - seq_start)

    augs = {
        'uid_list': uid_list,
        'term_list': whole_term_list,
        'term_slice_list': term_slice_list,
        'target_term': target_term,
        'term_list_length': term_list_length
    }
    return augs

def prepare_eval_data(train, target, config):
    '''
    For validation: train, valid
    For test: train + valid + bvt, test
    '''
    model_config = config['Model']
    maxlen = model_config['maxlen']

    uid_list, term_list, term_slice_list, target_term, term_list_length = [], [], [], [], []
    seq_start = 0
    for _, u in enumerate(train):
        if len(target[u]) == 0:
            continue

        trunc_term_list = train[u][-maxlen:]
        term_list += trunc_term_list
        l = len(trunc_term_list)

        uid_list.append(u)
        target_term.append(target[u][0])
        term_list_length.append(l)
        term_slice_list.append(slice(seq_start, seq_start + l))

        seq_start += l

    eva = {
        'uid_list': uid_list,
        'term_list': term_list,
        'term_slice_list': term_slice_list,
        'target_term': target_term,
        'term_list_length': term_list_length
    }
    return eva

def _merge_dict(*dict):
    merge = defaultdict(list)
    for u in dict[0].keys():
        for i in range(len(dict)):
            merge[u] += dict[i][u]
    return merge

def semantic_aug(target_term, config):
    main_config = config['Main']
    train_config = config['Train']

    if config['behavior_types'] == 1:
        target_item = np.array(target_term)
    else:
        target_item = np.array([term[0] for term in target_term])

    aug_path = './data/' + main_config['dataset'] + os.sep + f'semantic_aug_{train_config["usage_of_data"].lower()}.npy'
    if os.path.exists(aug_path):
        same_target_idx = np.load(aug_path, allow_pickle=True)
    else:
        same_target_idx = []
        for idx, i in enumerate(target_item):
            all_same_idx = np.where(target_item == i)[0]
            del_idx = np.argwhere(all_same_idx == idx)
            all_same_idx_wo_self = np.delete(all_same_idx, del_idx)
            same_target_idx.append(all_same_idx_wo_self)
        same_target_idx = np.array(same_target_idx, dtype=object)
        np.save(aug_path, same_target_idx)
    return same_target_idx

def data_partition(config):
    main_config = config['Main']

    dataset_name = main_config['dataset']
    base_path = './data/' + dataset_name + os.sep

    if dataset_name == 'Beauty':
        data_path = base_path + f'{dataset_name}.txt'
        user_seq = defaultdict(list)

        path_list = [data_path]
        dict_list = [user_seq]

        sd = SequentialDataset(dataset_name, path_list, dict_list)
        return sd.datapacking()

    else:
        train_data_path = base_path + 'train.txt'
        valid_data_path = base_path + 'valid.txt'
        test_data_path = base_path + 'test.txt'
        bvt_data_path = base_path + 'between_val_test.txt'

        user_train = defaultdict(list)
        user_valid = defaultdict(list)
        user_bvt = defaultdict(list)
        user_test = defaultdict(list)

        path_list = [train_data_path, valid_data_path, bvt_data_path, test_data_path]
        dict_list = [user_train, user_valid, user_bvt, user_test]

        if dataset_name[:3] in ['QKV', 'QKA']:
            nbsd = NaturalBehaviorSetDataset(dataset_name, path_list, dict_list)
            return nbsd.datapacking()

        elif dataset_name in ['UB']:
            mbsd = MultiBehaviorSequentialDataset(dataset_name, path_list, dict_list)
            return mbsd.datapacking()

        else:
            raise NotImplementedError('Dataset name only valid for [Beauty, QKV, QKA, UB]')

def data_preparation(config_dict, data):
    config_dict['user_num'] = max(data[-3])
    config_dict['item_num'] = max(data[-2])
    config_dict['behavior_types'] = data[-1]

    main_config = config_dict['Main']
    train_config = config_dict['Train']
    aug_type = train_config['aug_type']

    if aug_type == 'BIRD':
        bird_config = config_dict['BIRD']
        bird_config['mask_id'] = 0
    elif aug_type is None:
        pass
    else:
        raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

    if config_dict['behavior_types'] == 1:
        train_dataset = SRecDataset(config_dict, data)
        valid_dataset = SRecDataset(config_dict, data, data_type="valid")
        test_dataset = SRecDataset(config_dict, data, data_type="test")

    else:
        train_dataset = BSSRecDataset(config_dict, data)
        valid_dataset = BSSRecDataset(config_dict, data, data_type="valid")
        test_dataset = BSSRecDataset(config_dict, data, data_type="test")

    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=train_config['batch_size'])

    valid_sampler = SequentialSampler(valid_dataset)
    valid_dataloader = DataLoader(valid_dataset, sampler=valid_sampler, batch_size=train_config['batch_size'])

    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=train_config['batch_size'])

    return train_dataloader, valid_dataloader, test_dataloader, config_dict

def ndcg_k(pred, ground_truth, topk):
    ndcg = 0
    count = float(len(ground_truth))
    for uid in range(len(ground_truth)):
        if ground_truth[uid] == [0]:
            count -= 1.0
            continue
        k = min(topk, len(ground_truth[uid]))
        idcg = idcg_k(k)
        dcg_k = sum([int(pred[uid][j] in set(ground_truth[uid]))
                     / math.log(j+2, 2) for j in range(topk)])
        ndcg += dcg_k / idcg
    # val: count: 12370
    return ndcg / count

def idcg_k(k):
    '''
    Calculates the Ideal Discounted Cumulative Gain at k
    '''
    idcg = sum([1.0 / math.log(i+2, 2) for i in range(k)])
    if not idcg:
        return 1.0
    else:
        return idcg

def hr_k(pred, ground_truth, topk):
    hr = 0.0
    count = float(len(ground_truth))
    for uid in range(len(ground_truth)):
        if ground_truth[uid] == [0]:
            count -= 1.0
            continue
        pred_set = set(pred[uid][:topk])
        ground_truth_set = set(ground_truth[uid])
        hr += len(pred_set & ground_truth_set) / \
                  float(len(ground_truth_set))
    return hr / count

class EarlyStopping:
    '''
    Early stops the training if the val metrics doesn't improve after a given patience.
    '''
    def __init__(self, patience=20, verbose=True, delta=1e-5, save_path="./output", best_model_save_path="./output"):
        '''
        Args:
        :param patience: How long to wait after last time Rec metrics improved.
                         Default: 20
        :param verbose: If True, prints a message for each metric improvement.
                         Default: True
        :param delta: Minimum change in the monitored quantity to qualify as improvement.
                      Default: 1e-5
        :param save_path: the folder path to save the best performance model.
        :param best_model_save_path: the folder path to save the best performed model.
        '''
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_scores = None
        self.best_valid_epoch = 0
        self.hr_10_max = 0
        self.early_stop = False
        self.delta = delta
        self.save_path = save_path
        self.best_model_save_path = best_model_save_path

    def __call__(self, scores, epoch, params_dict):
        '''
        scores: [HR_5, NDCG_5, HR_10, NDCG_10, HR_20, NDCG_20]
        Here we only focus on HR_10
        '''
        hr_10 = scores[2]

        if self.best_scores is None:
            self.best_scores = scores
            self.best_valid_epoch = epoch

            self.save_best_performed_checkpoint(scores, params_dict)

        # HR@10 only
        elif hr_10 > self.hr_10_max + self.delta:
            self.counter = 0
            self.best_scores = scores
            self.best_valid_epoch = epoch

            self.save_best_performed_checkpoint(scores, params_dict)

        else:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

        generator = params_dict['generator']
        updated_params_dict = {
            'epoch': epoch,
            'model': params_dict['model'].state_dict(),
            'optimizer': params_dict['optimizer'].state_dict(),
            'scheduler': params_dict['scheduler'].state_dict(),
            'early_stop': self,
            'dataloader_rng_state': generator.get_state() if generator is not None else None,
            'rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all(),
            'numpy_rng_state': np.random.get_state(),
            'python_rng_state': random.getstate()
        }

        torch.save(updated_params_dict, self.save_path)

    def save_best_performed_checkpoint(self, scores, params_dict):
        '''
        Saves model when HR increases
        '''
        hr_10 = scores[2]
        if self.verbose:
            print(f'HR@10 metrics has increased from ({self.hr_10_max:.4f} --> {hr_10:.4f}). Saving model ...')

        self.hr_10_max = hr_10
        self.best_epoch_generator = params_dict['generator']
        self.best_epoch_optimizer = params_dict['optimizer']
        self.best_epoch_scheduler = params_dict['scheduler']

        updated_params_dict = {
            'epoch': self.best_valid_epoch,
            'model': params_dict['model'].state_dict(),
            'optimizer': self.best_epoch_optimizer.state_dict(),
            'scheduler': self.best_epoch_scheduler.state_dict(),
            'early_stop': self,
            'dataloader_rng_state': self.best_epoch_generator.get_state()
            if self.best_epoch_generator is not None else None,
            'rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all(),
            'numpy_rng_state': np.random.get_state(),
            'python_rng_state': random.getstate()
        }

        torch.save(updated_params_dict, self.best_model_save_path)