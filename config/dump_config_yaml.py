import yaml


def build_config_template(dataset='QKV'):
    return {
        'Main': {
            'dataset': dataset,
            'config_files': './config/',
            'output_dir': './output',
        },
        'Train': {
            'lr': 0.001,
            'batch_size': 128,
            'max_epochs': 1000,
            'log_freq': 1,
            'eval_freq': 5,
            'seed': 2023,
            'tensorboard_on': False,
            'run_dir': './run',
            'usage_of_data': 'Truncated',
            'loss_type': 'CE',
            'aug_type': None,
            'tau': 1.0,
        },
        'BIRD': {
            'SSL': False,
            'mode': 'SR',
            'cov_acti': 'square',
            'ratio': 1.0,
            'bird_ptb_cl_type': 'last',
            'perturb_coef': 0.0,
            'bird_aug_type': 'random',
            'bird_tao': 0.2,
            'bird_gamma': 0.7,
            'bird_beta': 0.1,
            'rescale_timesteps': True,
            'timesteps': 1000,
            'sche_name': 'linear',
            'scale': True,
            'beta_start': 0.0001,
            'beta_end': 0.02,
            'hidden_dropout_prob': 0.3,
            'diffu_loss_type': 'BCE',
            'btenc_num_blocks': 1,
            'btenc_heads': 1,
            'attn_dropout_prob': 0.3,
            'bidirectional': False,
            'ddim_step': 100,
            'prob_cl_coef': 0.0,
        },
        'Optimizer': {
            'weight_decay': 0.0,
            'adam_beta1': 0.9,
            'adam_beta2': 0.999,
        },
        'Scheduler': {
            'decay_factor': 0.1,
            'patience': 10,
            'min_lr': 0.00001,
        },
    }


if __name__ == '__main__':
    template = build_config_template()
    with open('template.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(template, f, sort_keys=False, allow_unicode=True)
