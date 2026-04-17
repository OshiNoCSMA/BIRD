# ----------------------------------
# BIRD: Behavior-Informed Representation Diffusion

import argparse
import os

import torch

from model import *
from trainer import CustomizedTrainer
from utils import (
    check_output_path,
    data_partition,
    data_preparation,
    load_config_files,
    set_color,
    setup_global_seed,
    show_args_info,
)


def str2bool(s):
    if s.lower() not in {'false', 'true'}:
        raise ValueError('Not a valid boolean string')
    return s.lower() == 'true'


def parse_aug_type(value):
    if value is None:
        return None

    value = value.strip().lower()
    if value in {'none', 'null', ''}:
        return None
    if value == 'bird':
        return 'BIRD'

    raise argparse.ArgumentTypeError("aug_type must be one of: None, BIRD")


def main():
    parser = argparse.ArgumentParser()

    # Main args
    parser.add_argument('--dataset', default='QKV', type=str)
    parser.add_argument('--config_files', type=str, default='./config/', help='config yaml files')
    parser.add_argument('--do_eval', action='store_true')

    # Model args
    parser.add_argument('--backbone', type=str, default='SA', choices=['SA', 'GRU', 'CNN'],
                        help='backbone model used')
    parser.add_argument('--init_std', type=float, help='init std of embedding tables')
    parser.add_argument('--pert_init_std', type=float, help='init std of behavior covariance')
    parser.add_argument('--hidden_dims', type=int, help='dimension size of entity embeddings')
    parser.add_argument('--no', type=int, default=1, help='batch number of the training terminal')

    # SASRec
    parser.add_argument('--sals', type=int, help='num of self attention layers')
    parser.add_argument('--sal_heads', type=int, help='num of attention heads of SAL')
    parser.add_argument('--sal_dropout', type=float, help='hidden dropout p of SASRec')

    # GRU4Rec
    parser.add_argument('--hidden_states', type=int, default=128, help='hidden dims of hidden states')
    parser.add_argument('--num_layers', type=int, help='num_layers params in nn.GRU')
    parser.add_argument('--gru_dropout', type=float, help='embedding dropout rate of GRU4Rec')

    # Caser
    parser.add_argument('--nv', type=int, help='number of vertical convolutional filters')
    parser.add_argument('--nh', type=int, help='number of horizontal convolutional filters')
    parser.add_argument('--conv_h_maxlen', type=int, default=10,
                        help='maximum horizontal convolution height in Caser')
    parser.add_argument('--caser_dropout', type=float, help='FCL dropout rate of Caser')

    # Train args
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate of optimizer')
    parser.add_argument('--batch_size', type=int, help='batch size of training phase')
    parser.add_argument('--load', action='store_true', help='load the model from the checkpoint file')
    parser.add_argument('--seed', type=int, help='global random seed for CUDA and PyTorch')
    parser.add_argument('--gpu_id', type=str, default='0', help='gpu id')
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--tensorboard_on', type=str2bool, default=False,
                        help='whether to enable TensorBoard logging')
    parser.add_argument('--usage_of_data', type=str, default='Truncated', help="['Truncated' or 'All']")
    parser.add_argument('--loss_type', type=str, default='BCE', help="['BCE' or 'CE']")
    parser.add_argument('--aug_type', type=parse_aug_type, default=None,
                        help='None for backbone-only training, set to BIRD for BIRD augmentation')
    parser.add_argument('--tau', type=float, default=1.0, help='temperature coefficient of InfoNCE')

    # BIRD args
    parser.add_argument('--SSL', type=str2bool, default=True,
                        help='whether to activate the SSL manner for BIRD')
    parser.add_argument('--mode', type=str, default='SR', help="['SR', 'MBSR' or 'BSSR']")
    parser.add_argument('--pretrained', action='store_true', help='whether to use pretrained denoise model')
    parser.add_argument('--cov_acti', type=str, default='square',
                        help='activation function to keep covariance parameters positive')
    parser.add_argument('--wo_warm_up', action='store_true',
                        help='whether to disable gradual warm-up for perturbation loss')
    parser.add_argument('--ratio', type=float, default=1.0, help='warm-up saturation ratio')
    parser.add_argument('--bird_ptb_cl_type', default='last', type=str,
                        help="aggregation op of perturbed seq representations: ['mean', 'last', 'cat']")
    parser.add_argument('--bird_ptb_tau', type=float, default=1.0,
                        help='temperature coefficient for perturbation CL loss')
    parser.add_argument('--perturb_coef', type=float, help='coefficient of perturbation contrastive loss')
    parser.add_argument('--bird_aug_type', type=str, default='random',
                        help='BIRD sequence augmentation type')
    parser.add_argument('--bird_tao', type=float, help='removal ratio for removal operator')
    parser.add_argument('--bird_gamma', type=float, help='mask ratio for mask operator')
    parser.add_argument('--bird_beta', type=float, help='diffusion sampling ratio')
    parser.add_argument('--rescale_timesteps', type=str2bool, default=True,
                        help='whether to map time step back to 1k scale in embeddings')
    parser.add_argument('--timesteps', type=int, default=1000, help='total num of diffusion steps')
    parser.add_argument('--sche_name', default='linear', help='beta schedule name')
    parser.add_argument('--scale', type=str2bool, default=True,
                        help='whether to scale beta schedule according to timesteps')
    parser.add_argument('--beta_start', type=float, default=0.0001, help='min value of beta')
    parser.add_argument('--beta_end', type=float, default=0.02, help='max value of beta')
    parser.add_argument('--hidden_dropout_prob', type=float, help='hidden dropout rate for denoise model')
    parser.add_argument('--diffu_loss_type', type=str, default='BCE',
                        help='loss type for denoise model training')
    parser.add_argument('--btenc_num_blocks', type=int, help='block num of denoise model')
    parser.add_argument('--btenc_heads', type=int, help='head num of denoise model')
    parser.add_argument('--attn_dropout_prob', type=float, help='attn dropout rate for denoise model')
    parser.add_argument('--bidirectional', type=str2bool, default=True, help='whether denoise attention is bidirectional')
    parser.add_argument('--diffu_coef', type=float, default=1.0, help='coefficient for denoise model loss')
    parser.add_argument('--ddim_step', type=int, default=100, help='sampling stride for DDIM acceleration')
    parser.add_argument('--bird_prob_cl_type', default='mean', type=str,
                        help="aggregation op of diffusion seq representations: ['mean', 'last', 'cat']")
    parser.add_argument('--bird_prob_aug_tau', type=float, default=1.0,
                        help='temperature coefficient for probability augmentation CL loss')
    parser.add_argument('--prob_cl_coef', type=float, help='coefficient of behavior-probability CL loss')

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    print(set_color('Using CUDA: ' + str(args.cuda_condition) + '\n', 'green'))

    config_dict = load_config_files(args.config_files, args)
    main_config = config_dict['Main']
    train_config = config_dict['Train']

    show_args_info(argparse.Namespace(**config_dict))

    setup_global_seed(train_config['seed'])
    check_output_path(main_config['output_dir'])

    data = data_partition(config_dict)
    train_dataloader, valid_dataloader, test_dataloader, config_dict = data_preparation(config_dict, data)

    model = Backbone_Aug(config=config_dict)
    print(model.n_parameters)
    trainer = CustomizedTrainer(model, train_dataloader, valid_dataloader, test_dataloader, config_dict)

    if main_config['do_eval']:
        trainer.load_model()
        _, test_info = trainer.test(record=False)
        print(set_color(f'\nFinal Test Metrics: ' +
                        test_info + '\n', 'pink'))
    else:
        trainer.train()


if __name__ == '__main__':
    main()