import os
from module import *

class BasicModel(nn.Module):
    ''' put some public attributes and methods here... '''
    def __init__(self, config):
        super(BasicModel, self).__init__()

        self.config = config
        self.main_config = config['Main']
        self.model_config = config['Model']
        self.train_config = config['Train']

        self.user_num = config['user_num']
        self.item_num = config['item_num']
        self.behavior_types = config['behavior_types']

        self.cuda_condition = self.train_config['cuda_condition']
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.batch_size = self.train_config['batch_size']
        self.maxlen = self.model_config['maxlen']
        self.hidden_dims = self.model_config['hidden_dims']
        self.init_std = self.model_config['init_std']  # 0.02
        self.pert_init_std = self.model_config['pert_init_std']

        self.output_dir = self.main_config['output_dir']
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        self.no = self.model_config['no']

    @property
    def n_parameters(self):
        ''' Reference from: https://github.com/lswhim/PreferDiff/blob/main/base.py '''
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f'Total number of trainable parameters: {total_params}'

    def init_weights(self, module):
        """ Initialize the weights. """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            if hasattr(module, 'name') and module.name in ['bsem4item']:
                module.weight.data.normal_(mean=0.0, std=self.pert_init_std)
            else:
                module.weight.data.normal_(mean=0.0, std=self.init_std)
        elif isinstance(module, LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.weight.data.normal_(mean=0.0, std=self.init_std)
            module.bias.data.zero_()

class Backbone_Aug(BasicModel):
    def __init__(self, config):
        super().__init__(config=config)

        self.cuda_condition = self.train_config['cuda_condition']
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.item_emb = nn.Embedding(self.item_num+1, self.hidden_dims, padding_idx=0)
        self.pos_emb = nn.Embedding(self.maxlen, self.hidden_dims)

        self.backbone = self.model_config['backbone']
        if self.backbone == 'SA':
            self.sasrec_config = config['SASRec']
            self.needed_bbone_keys = ['seq_embs', 'input_item']

            self.dropout_rate = self.sasrec_config['sal_dropout']
            self.seq_encoder = SASRec(config=config)
            fname_postfix = f"sl={self.sasrec_config['sals']}.sh={self.sasrec_config['sal_heads']}.sd={self.sasrec_config['sal_dropout']}."

        elif self.backbone == 'GRU':
            self.gru4rec_config = config['GRU4Rec']
            self.needed_bbone_keys = ['seq_embs']

            self.dropout_rate = self.gru4rec_config['gru_dropout']
            self.seq_encoder = GRU4Rec(config=config)
            fname_postfix = f"h={self.gru4rec_config['hidden_states']}.nl={self.gru4rec_config['num_layers']}.d={self.gru4rec_config['gru_dropout']}."

        elif self.backbone == 'CNN':
            self.caser_config = config['Caser']
            self.needed_bbone_keys = ['item_embs', 'user_id']

            self.dropout_rate = self.caser_config['caser_dropout']
            self.seq_encoder = Caser(config=config)
            fname_postfix = f"nv={self.caser_config['nv']}.nh={self.caser_config['nh']}.h={self.caser_config['conv_h_maxlen']}." \
                            f"d={self.caser_config['caser_dropout']}"

        else:
            raise NotImplementedError(
                'Backbone model only available for ["SA", "GRU", and "CNN"]'
            )

        self.emb_dropout = nn.Dropout(p=self.dropout_rate)

        self.aug_type = self.train_config['aug_type']
        if self.aug_type == None:
            fname_postfix += "pth"

        elif self.aug_type == 'BIRD':
            self.bird_config = config['BIRD']
            self.needed_aug_keys = ['perturb', 'mode']
            self.cov_acti = self.bird_config['cov_acti']

            if self.bird_config['SSL']:
                self.mask_id = self.bird_config['mask_id']
                if self.bird_config['mode'] == 'SR':
                    pass
                else:
                    if self.bird_config['mode'] == 'MBSR':
                        self.bsem4item = nn.Embedding(self.behavior_types+1, self.hidden_dims, padding_idx=0)

                    if self.bird_config['mode'] == 'BSSR':
                        self.bsem4item = nn.Embedding(2 ** self.behavior_types, self.hidden_dims, padding_idx=0)

                    self.bsem4item.name = 'bsem4item'

                self.birdiffu = BehaviorInformedRepresentationDiffusion(config=config)

            fname_postfix += f"std={self.model_config['pert_init_std']}.ssl={self.bird_config['SSL']}.md={self.bird_config['mode']}." \
                             f"a={self.bird_config['cov_acti']}.ptb={self.bird_config['perturb_coef']}." \
                             f"at={self.bird_config['bird_aug_type']}.t={self.bird_config['bird_tao']}." \
                             f"g={self.bird_config['bird_gamma']}.b={self.bird_config['bird_beta']}.cl={self.bird_config['prob_cl_coef']}." \
                             f"T={self.bird_config['timesteps']}.sn={self.bird_config['sche_name']}." \
                             f"hd={self.bird_config['hidden_dropout_prob']}.bb={self.bird_config['btenc_num_blocks']}." \
                             f"bh={self.bird_config['btenc_heads']}.ad={self.bird_config['attn_dropout_prob']}." \
                             f"bi={self.bird_config['bidirectional']}.di={self.bird_config['ddim_step']}.pth"

        else:
            raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

        self.backbone_model_name = str(self.seq_encoder.__class__.__name__)
        fname_prefix = f"{self.backbone_model_name}."
        best_model_fname_prefix = f"Best_{self.backbone_model_name}."

        fname_body = f"dt={self.main_config['dataset']}.bs={self.train_config['batch_size']}.at={self.train_config['aug_type']}." \
                     f"uod={self.train_config['usage_of_data']}.lt={self.train_config['loss_type']}.sd={self.train_config['seed']}.no={self.no}."

        fname = fname_prefix + fname_body + fname_postfix
        best_model_fname = best_model_fname_prefix + fname_body + fname_postfix

        self.save_path = os.path.join(self.output_dir, fname)
        self.best_model_save_path = os.path.join(self.output_dir, best_model_fname)

        self.apply(self.init_weights)

    def behavior_aware_emb_perturb(self, input_seqs, **kwargs):
        '''
        Create behavior-aware perturbations for BIRD.
        :param item_seqs: (b, L)

        kwargs:
        :param mode: ['SR', 'MBSR', 'BSSR']
        
        When mode == 'MBSR':
        :param input_bt: (b, L)
        
        When mode == 'BSSR':
        :param input_bs: (b, L, bt)
        
        :param diffusion: used for representation diffusion, boolean
        
        :return: (b, L, d)
        '''
        acti_func = ACTIVATION_FUNCTION[self.cov_acti]

        if 'mode' not in kwargs:
            raise ValueError("'mode' param must be provided for 'BIRD' augmentation.")
        mode = kwargs['mode']

        diffu = getattr(kwargs, 'diffusion', False)
        item_embs = self.item_emb(input_seqs)  # (b, L, d)

        if mode == 'SR':
            # perturb_item_embs = item_embs
            perturb_item_embs = item_embs + torch.randn_like(item_embs).to(self.device) # (b, L, d)

        elif mode == 'MBSR':
            if 'input_bt' not in kwargs:
                raise ValueError("'input_bt' must be provided when mode is 'MBSR'.")
            input_bt = kwargs['input_bt'] # (b, L)

            bt_sem_cov = acti_func(self.bsem4item(input_bt)) # (b, L, d)
            Z = torch.randn((bt_sem_cov.size(0),) + item_embs.size()[1:]).to(self.device)  # (b, L, d)

            if diffu:
                perturb_item_embs = item_embs + Z * bt_sem_cov
            else:
                perturb_item_embs = item_embs + Z * bt_sem_cov.detach()  # (b, L, d)

        elif mode == 'BSSR':
            if 'input_bs' not in kwargs:
                raise ValueError("'input_bs' must be provided when mode is 'BSSR'.")
            input_bs = kwargs['input_bs']  # (b, L, bt)

            behavior_intensity = (2 ** torch.arange(self.behavior_types)).to(self.device) # (bt)
            behavior_intensity = behavior_intensity.expand_as(input_bs) # (b, L, bt)

            bs_intensity = (behavior_intensity * input_bs).sum(dim=-1) # (b, L)

            bs_sem_cov = acti_func(self.bsem4item(bs_intensity.long())) # (b, L, d)
            Z = torch.randn((bs_sem_cov.size(0),) + item_embs.size()[1:]).to(self.device)  # (b, L, d)

            if diffu:
                perturb_item_embs = item_embs + Z * bs_sem_cov
            else:
                perturb_item_embs = item_embs + Z * bs_sem_cov.detach()  # (b, L, d)

        else:
            raise NotImplementedError('"mode" value should be in ["SR", "MBSR" and "BSSR"]')

        return perturb_item_embs # (b, L, d)

    def get_b_seq_intensity(self, mode, b_seq, intensity_shape):
        '''
        B = 2*batch_size
        :param mode: ['SR', 'MBSR', 'BSSR']
        :param b_seq: None for SR; (B, L) for MBSR; (B, L, bt) for BSSR
        :param intensity_shape: (B, L)
        
        :return: (B, L, 1) for SR; (B, L, d) for MBSR/BSSR
        '''
        acti_func = ACTIVATION_FUNCTION[self.cov_acti]

        if mode == 'SR':
            beha_sem_intensity = torch.zeros(intensity_shape).unsqueeze(-1).to(self.device) # expected to be (B, L, 1)

        elif mode == 'MBSR':
            beha_sem_intensity = acti_func(self.bsem4item(b_seq))  # (B, L, d)

        elif mode == 'BSSR':
            behavior_intensity = (2 ** torch.arange(self.behavior_types)).to(self.device)  # (bt,)

            bs_intensity = (behavior_intensity * b_seq).sum(dim=-1).long()  # (B, L)
            beha_sem_intensity = acti_func(self.bsem4item(bs_intensity))  # (B, L, d)

        else:
            raise NotImplementedError('"mode" value should be in ["SR", "MBSR" and "BSSR"]')

        return beha_sem_intensity # (B, L, d)

    def required_bbone_key_check(self, bbone_idtn_keys):
        missing_bbone_keys = [k for k in self.needed_bbone_keys if k not in list(bbone_idtn_keys)]
        if missing_bbone_keys:
            raise KeyError(f"Missing keys for backbone forward: {missing_bbone_keys}")

    def required_aug_key_check(self, aug_idtn_keys):
        missing_aug_keys = [k for k in self.needed_aug_keys if k not in list(aug_idtn_keys)]
        if missing_aug_keys:
            raise KeyError(f"Missing keys for augmentation: {missing_aug_keys}")

    def BIRD_perturb_forward(self, bbone_id_tensors, aug_id_tensors):
        '''
        :param bbone_id_tensors: depend on the backbone model
        :param aug_id_tensors:
            perturb: boolean, whether to use the behavior-semantic perturbed embeddings
            mode: ['SR', 'MBSR', 'BSSR']
            input_bt: (b, L), necessary when mode is 'MBSR'
            input_bs: (b, L, bt), necessary when mode is 'BSSR'
        '''
        self.required_aug_key_check(aug_id_tensors.keys())

        item_seqs = bbone_id_tensors['input_item']  # (b, L)
        perturb = aug_id_tensors['perturb'] # boolean

        item_embs = self.item_emb(item_seqs)  # (b, L) --> (b, L, d)
        positions = np.tile(np.array(range(item_seqs.shape[1])), [item_seqs.shape[0], 1])

        if perturb:
            item_embs = self.behavior_aware_emb_perturb(item_seqs, **aug_id_tensors)

        item_embs *= self.item_emb.embedding_dim ** 0.5  # (b, L, d)

        seq_embs = item_embs + self.pos_emb(torch.LongTensor(positions).to(self.device))  # (b, L, d)
        seq_embs = self.emb_dropout(seq_embs)  # (b, L, d)

        bbone_id_tensors.update({'item_embs': item_embs, 'seq_embs': seq_embs})
        self.required_bbone_key_check(bbone_id_tensors.keys())
        seq_output = self.seq_encoder(bbone_id_tensors)  # (b, L, d)

        return seq_output

    def BIRD_diffusion(self, aug_id_tensors, aug_seq_output, masks):
        '''
        :param aug_id_tensors: id_tensors dict
            'mode': ['SR', 'MBSR', 'BSSR']
            'aug_item_batches': (B, L)
            'tgt_item_batches': (B, L)
            'aug_b_batches': None for SR; (B, L) for MBSR; (B, L, bt) for BSSR
        :param aug_seq_output: the sequence representation obtained by sending aug_item_batches into the backbone,
        i.e., (B, L, d), where B = 2b
        :param masks: [batch1_mask, batch2_mask], i.e., (B, L), where B = 2b
        :return: Lt_term_loss, nll_loss, diffu_seq_output.
        '''
        mode = aug_id_tensors['mode']
        aug_item_batches = aug_id_tensors['aug_item_batches'] # (B, L)
        aug_b_seq = aug_id_tensors['aug_b_batches']

        positions = np.array(range(aug_item_batches.shape[1])) # (L,)
        pos_embs = self.pos_emb(torch.LongTensor(positions).to(self.device)) # (L, d)

        masks = masks.long()
        valid_mask = (masks > 0) & (masks != self.mask_id)
        diff_masks = masks.masked_fill(~valid_mask, 0)  # (B, L)
        # diff_masks = torch.where(
        #     (masks > 0) & (masks != self.mask_id), masks.bool(), 0
        # ).to(self.device)  # (B, L)

        t = torch.randint(
            1, self.bird_config['timesteps'], ##
            (aug_item_batches.shape[0],),
            device=self.device
        ).long() # (B,), range from [1 ~ T-1]

        Lt_term_loss, nll_loss, z_0 = self.birdiffu.training_cloze_task_losses(
            aug_id_tensors,
            self.item_emb,
            None if mode == 'SR' else self.bsem4item,
            self.behavior_aware_emb_perturb,
            pos_embs, diff_masks, t
        )

        b_inten = self.get_b_seq_intensity(mode, aug_b_seq, aug_item_batches.size()) # (B, L, *)
        regenerated_seq_output = self.birdiffu.behavior_aware_sampling_reverse(
            aug_id_tensors,
            z_0,
            b_inten, pos_embs, diff_masks
        )  # (B, L, d)

        diffu_seq_output = torch.where(diff_masks.unsqueeze(-1) == 0, aug_seq_output, regenerated_seq_output)
        return Lt_term_loss, nll_loss, diffu_seq_output

    def forward(self, input_item, bbone_id_tensors, aug_id_tensors=None):
        '''
        :param input_item: (B, L), ps. B may be equal to 2*batch_size
        :param bbone_id_tensors: dict of id tensors used for backbone forward.
            Note that `input_item` is passed as a standalone argument and then injected into
            `bbone_id_tensors` inside this method.
        :param aug_id_tensors: dict of id tensors that used for some specific SR augmentation techniques

        Specifically,
        ## For all the 'backbone' models:
        # 'SA' (SASRec):
            bbone_id_tensors:
                seq_embs: (b, L, d)
                input_item: (b, L)
                timeline_mask: Optional, (b, L)

        # 'GRU' (GRU4Rec):
            bbone_id_tensors:
                seq_embs: (b, L, d)

        # 'CNN' (Caser):
            bbone_id_tensors:
                user_id: (b,)

        ----------------------------------------------------------------------------------------------------------------
        ## Augmentation support:
        # aug_type=None:
            aug_id_tensors:
                None

        # 'BIRD':
            aug_id_tensors:
                perturb: boolean, whether to use the behavior-semantic perturbed embeddings
                mode: ['SR', 'MBSR', 'BSSR']
                input_bt: (b, L), necessary when mode is 'MBSR'
                input_bs: (b, L, bt), necessary when mode is 'BSSR'

        :return:
            seq_output: (b, L, d)
        '''
        bbone_id_tensors.update({'input_item': input_item})

        if aug_id_tensors is not None:
            if self.aug_type == 'BIRD':
                seq_output = self.BIRD_perturb_forward(bbone_id_tensors, aug_id_tensors) # (b, L, d)

            else:
                raise NotImplementedError('Only supports aug_type in [None, "BIRD"]')

        else:
            item_embs = self.item_emb(input_item) # (B, L) --> (B, L, d)
            positions = np.tile(np.array(range(input_item.shape[1])), [input_item.shape[0], 1]) # (b, L)

            item_embs *= self.item_emb.embedding_dim ** 0.5 # (b, L, d)
            seq_embs = item_embs + self.pos_emb(torch.LongTensor(positions).to(self.device)) # (b, L, d)
            seq_embs = self.emb_dropout(seq_embs) # (b, L, d)

            bbone_id_tensors.update({'item_embs': item_embs, 'seq_embs': seq_embs})
            self.required_bbone_key_check(bbone_id_tensors.keys())
            seq_output = self.seq_encoder(bbone_id_tensors) # (b, L, d)

        return seq_output # (b, L, d)

class SASRec(BasicModel):
    def __init__(self, config):
        super(SASRec, self).__init__(config=config)
        self.sasrec_config = config['SASRec']
        self.num_blocks = self.sasrec_config['sals']
        self.num_heads = self.sasrec_config['sal_heads']
        self.dropout_rate = self.sasrec_config['sal_dropout']

        self.attention_layernorms = nn.ModuleList() # to be Q for self-attention
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        self.last_layernorm = nn.LayerNorm(self.hidden_dims, eps=1e-8)

        for _ in range(self.num_blocks):
            new_attn_layernorm = nn.LayerNorm(self.hidden_dims, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = nn.MultiheadAttention(self.hidden_dims,
                                                   self.num_heads,
                                                   self.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = nn.LayerNorm(self.hidden_dims, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(self.hidden_dims, self.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

    def generate_mask(self, item_seqs, timeline_mask=None):
        '''
        :param item_seqs: (b, L)
        :param timeline_mask: (b, L)

        :return:
        timeline_mask: (b, L), bool
        attention_mask: (L, L), bool
        '''
        # (b, L)
        self.timeline_mask = (item_seqs == 0).to(self.device) if timeline_mask is None else timeline_mask
        # (L, L)
        self.attention_mask = ~torch.tril(torch.ones((self.maxlen, self.maxlen),
                                                     dtype=torch.bool, device=self.device))

    def forward(self, bbone_id_tensors):
        '''
        :param bbone_id_tensors:
        - seq_embs: (b, L, d)
        - input_seqs: (b, L)
        - timeline_mask: (b, L)

        :return: (b, L, d)
        '''
        seq_embs = bbone_id_tensors['seq_embs']
        item_seqs = bbone_id_tensors['input_item']
        timeline_mask = bbone_id_tensors['timeline_mask'] if 'timeline_mask' in bbone_id_tensors.keys() else None

        self.generate_mask(item_seqs, timeline_mask)
        seq_embs *= ~self.timeline_mask.unsqueeze(-1)  # broadcast in last dim

        for i in range(len(self.attention_layers)):
            seq_embs = torch.transpose(seq_embs, 0, 1)
            Q = self.attention_layernorms[i](seq_embs)
            mha_outputs, _ = self.attention_layers[i](Q, seq_embs, seq_embs,
                                            attn_mask=self.attention_mask)

            seq_embs = Q + mha_outputs
            seq_embs = torch.transpose(seq_embs, 0, 1)

            seq_embs = self.forward_layernorms[i](seq_embs)
            seq_embs = self.forward_layers[i](seq_embs)
            seq_embs *= ~self.timeline_mask.unsqueeze(-1)

        seq_embs = self.last_layernorm(seq_embs) # (b, L, d) -> (b, -1, d)
        return seq_embs

class GRU4Rec(BasicModel):
    '''
    GRU4Rec uses RNN-based sequence encoding
    Reference from: https://github.com/RUCAIBox/RecBole/blob/master/recbole/model/sequential_recommender/gru4rec.py
    '''
    def __init__(self, config):
        super().__init__(config=config)
        self.gru4rec_config = config['GRU4Rec']
        self.emb_dims = self.model_config['hidden_dims']
        self.hidden_states = self.gru4rec_config['hidden_states']
        self.num_layers = self.gru4rec_config['num_layers']

        self.gru_layers = nn.GRU(
            input_size=self.emb_dims,
            hidden_size=self.hidden_states,
            num_layers=self.num_layers,
            bias=False,
            batch_first=True
        )
        self.dense = nn.Linear(self.hidden_states, self.emb_dims)

    def forward(self, bbone_id_tensors):
        '''
        h: hidden states
        :param bbone_id_tensors
        - seq_embs: (b, L, d)
        :return: (b, L, d)
        '''
        seq_embs = bbone_id_tensors['seq_embs']
        gru_output, _ = self.gru_layers(seq_embs) # (b, L, d) --> (b, L, H)
        gru_output = self.dense(gru_output) # (b, L, H) --> (b, L, d)
        return gru_output

class Caser(BasicModel):
    '''
    Caser uses CNN-based sequence encoding

    Note:
    - We did not use the sliding window to generate training instances as in the paper, in order that
    the generation method we used is common to other sequential models.
    - For comparison with other models, we set the parameter T in the paper as 1.
    - In addition, to prevent excessive CNN layers (ValueError: Training loss is nan),
    please make sure the parameters MAX_ITEM_LIST_LENGTH small, such as 10.

    Reference from: https://github.com/RUCAIBox/RecBole/blob/master/recbole/model/sequential_recommender/caser.py
    '''
    def __init__(self, config):
        super().__init__(config=config)
        self.caser_config = config['Caser']

        self.user_emb = nn.Embedding(self.user_num + 1, self.hidden_dims, padding_idx=0)

        self.n_v = self.caser_config['nv'] # number of vertical convolutional filters
        self.n_h = self.caser_config['nh'] # number of horizontal convolutional filters
        self.conv_h_maxlen = self.caser_config['conv_h_maxlen'] # \ell: 10
        self.dropout_prob = self.caser_config['caser_dropout']

        self.conv_v = nn.Conv2d(
            in_channels=1, out_channels=self.n_v, kernel_size=(self.maxlen, 1)
        )

        # To accommodate the change in the training method from A2 (RecBole-like) -> B (SASRec-like),
        # we need to apply padding. All sequences are padded at the beginning (i.e., pre-padded at index 0)
        # to ensure the output tensor has a shape of (b, L, d) and corresponds one-to-one with each timestep.
        lengths = [i+1 for i in range(self.conv_h_maxlen)]
        self.conv_h = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=1,
                    out_channels=self.n_h,
                    kernel_size=(i, self.hidden_dims),
                )
                for i in lengths
            ]
        )
        self.conv_h_padding = [i for i in range(self.conv_h_maxlen)]
        self.ac_conv = nn.ReLU()
        self.dropout = nn.Dropout(self.dropout_prob)
        self.ac_fc = nn.ReLU()

        # fully-connected layer
        self.fc1_dim_v = self.n_v * self.hidden_dims # (n_v * d)
        self.fc1_dim_h = self.n_h * len(lengths) # (n_h * \ell)
        fc1_dim_in = self.fc1_dim_v + self.fc1_dim_h # n_v*d + n_h*\ell
        self.fc1 = nn.Linear(fc1_dim_in, self.hidden_dims)
        self.fc2 = nn.Linear(2 * self.hidden_dims, self.hidden_dims)

    def forward(self, bbone_id_tensors):
        item_embs, user_seq = bbone_id_tensors['item_embs'], bbone_id_tensors['user_id'] # (b, L, d), (b,)

        # Embedding Look-up
        item_seq_embs = item_embs.unsqueeze(1) # (b, 1, L, d)
        user_embs = self.user_emb(user_seq).unsqueeze(1).expand(-1, self.maxlen, -1) # (b, L, d)

        # Convolutional Layers
        out, out_h, out_v = None, None, None
        # vertical conv layer
        if self.n_v:
            out_v = self.conv_v(item_seq_embs) # (b, n_v, 1, d)
            out_v = out_v.view(-1, self.fc1_dim_v) # prepare for fully connect, (b, n_v*d)
            out_v = out_v.unsqueeze(1).expand(-1, self.maxlen, -1) # (b, L, n_v*d)

        # horizontal conv layer
        # out_hs = list()
        # if self.n_h:
        #     for conv, pad in zip(self.conv_h, self.conv_h_padding):
        #         x_padded = F.pad(item_seq_embs, (0, 0, pad, 0)) # (b, 1, L+\ell-1, d)
        #         # (b, 1, L, d) --> (b, n_h, L, 1) --> (b, n_h, L)
        #         conv_out = self.ac_conv(conv(x_padded).squeeze(3))
        #         # (b, n_h, L) --> (b, n_h, 1) --> (b, 1, n_h) ...
        #         # (b, 1, n_h) --> (b, L, n_h)
        #         pool_out = torch.cat(
        #             [
        #                 F.max_pool1d(conv_out[:, :, :l+1], l+1).permute(0, 2, 1)
        #                 for l in range(conv_out.size(-1))
        #             ], 1
        #         )
        #         out_hs.append(pool_out)
        #     out_h = torch.cat(out_hs, -1) # (b, L, n_h*\ell)

        out_hconv = list()
        if self.n_h:
            for conv, pad in zip(self.conv_h, self.conv_h_padding):
                x_padded = F.pad(item_seq_embs, (0, 0, pad, 0))  # (b, 1, L+\ell-1, d)
                # (b, 1, L, d) --> (b, n_h, L, 1) --> (b, n_h, 1, L)
                conv_out = self.ac_conv(conv(x_padded).permute(0, 1, 3, 2))
                out_hconv.append(conv_out)
            out_hc = torch.cat(out_hconv, 1) # (b, n_h, \ell, L)
            out_hc = out_hc.reshape(out_hc.size(0), -1, out_hc.size(-1)) # (b, n_h*\ell, L)

            # (b, n_h*\ell, L) --> (b, n_h*\ell, 1) --> (b, 1, n_h*\ell)
            pool_out = torch.cat(
                [
                    F.max_pool1d(out_hc[..., :l+1], l+1).permute(0, 2, 1)
                    for l in range(self.maxlen)
                ], 1
            )
            # (b, 1, n_h*\ell) --> (b, L, n_h*\ell)
            out_h = pool_out.flatten(start_dim=2)

        # Fully-connected Layers
        out = torch.cat([out_v, out_h], -1) # (b, L, n_v*d+n_h*\ell)
        out = self.dropout(out)
        z = self.ac_fc(self.fc1(out)) # (b, L, d)

        if z.size(0) != user_embs.size(0):
            rep_count =  z.size(0) // user_embs.size(0)
            user_embs = user_embs.repeat(rep_count, *([1] * (len(user_embs.size())-1)))
        x = torch.cat([z, user_embs], -1) # (b, L, 2d)
        seq_output = self.ac_fc(self.fc2(x)) # (b, L, d), b is not necessarily equal to batch_size
        return seq_output

class BehaviorInformedRepresentationDiffusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_config = config['Model']
        self.bird_config = config['BIRD']

        self.item_num = config['item_num']
        self.mask_id = self.bird_config['mask_id']
        self.behavior_types = config['behavior_types']
        self.cov_acti = self.bird_config['cov_acti']

        self.rescale_timesteps = self.bird_config['rescale_timesteps']

        self.timesteps = self.bird_config['timesteps']
        self.betas = get_named_beta_schedule(
            self.bird_config['sche_name'],
            self.bird_config['timesteps'],
            self.bird_config['scale'],
            self.bird_config['beta_start'],
            self.bird_config['beta_end']
        )
        self.alphas = 1. - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])

        # calculations for diffusion q(x_t | x_0)
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1. - self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for diffusion q(x_{t-1} | x_0, x_t)
        self.ddpm_posterior_variance = (
                self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.ddpm_posterior_log_variance_clipped = np.log(
            np.append(self.ddpm_posterior_variance[1], self.ddpm_posterior_variance[1:])
        )

        self.hidden_dims = self.model_config['hidden_dims']
        self.step_nn = nn.Sequential(
            SinusoidalTimestepEmbedding(self.hidden_dims),
            nn.Linear(self.hidden_dims, self.hidden_dims * 2),
            nn.GELU(),
            nn.Linear(self.hidden_dims * 2, self.hidden_dims)
        )

        self.LayerNorm = LayerNorm(self.hidden_dims)
        self.hidden_dropout_prob = self.bird_config['hidden_dropout_prob']
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        self.btenc = BTenc(config)
        self.inv_baw_norm = InverseBehaviorAwareWeightedNorm()

        self.loss_type = self.bird_config['diffu_loss_type']
        if self.loss_type == 'BCE':
            self.loss_func = self.BCELoss
        elif self.loss_type == 'BPR':
            self.loss_func = self.BPRLoss
        elif self.loss_type == 'MSE':
            self.loss_func = F.mse_loss

        self.ddim_step = self.bird_config['ddim_step']
        self.init_ddim_variables()

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.timesteps)
        return t

    def BCELoss(self, pos_logits, neg_logits, weight=None, eps=1e-12):
        '''
        Binary Cross Entropy Loss
        '''
        if weight is None:
            loss = torch.mean(
                -torch.log(torch.sigmoid(pos_logits) + eps)
                - torch.log(1 - torch.sigmoid(neg_logits) + eps)
            )

        else:
            loss = torch.mean(
                (-torch.log(torch.sigmoid(pos_logits) + eps)
                - torch.log(1 - torch.sigmoid(neg_logits) + eps)) * weight
            )

        return loss

    def BPRLoss(self, pos_logits, neg_logits, weight=None, eps=1e-12):
        if weight is None:
            loss = -F.logsigmoid(
                -torch.log(torch.mean(torch.exp(pos_logits - neg_logits)) + eps) + eps
            )

        else:
            loss = -F.logsigmoid(
                -torch.log(torch.mean(torch.exp(pos_logits - neg_logits) * weight) + eps) + eps
            )

        return loss

    def conditional_q_forward(self, z_0, t, noise=None, mask=None):
        '''
        Forward process: adding noise to the initial interaction embeddings, i.e., q(z_t|z_0)
        :param z_0: (b, L, d)
        :param t: (b,)
        :param noise: None or expected to be (b, L, d)
        :param mask: diff_mask, (b, L)
        
        :return: (b, L, d)
        '''
        if noise is None:
            noise = torch.randn_like(z_0)

        z_t = extract_into_tensor(self.sqrt_alphas_cumprod, t, z_0.shape) * z_0 + \
              extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, z_0.shape) * noise

        if mask == None:
            return z_t

        else:
            mask = torch.broadcast_to(mask.unsqueeze(-1), z_0.shape)
            return torch.where(mask == 0, z_0, z_t)

    def denoise_p_reverse(self, s, z_t, p, timesteps, mode, b_seq):
        '''
        :param s: (B, L)
        :param z_t: (B, L, d)
        :param p: (L, d)
        :param timesteps: (B,)
        :param mode: ['SR', 'MBSR', 'BSSR']
        :param b_seq:
            For 'SR', b_seq is None
            For 'MBSR', b_seq is (B, L)
            For 'BSSR', b_seq is (B, L, bt)
        
        :return: (B, L, d)
        '''
        timestep_embs = self.step_nn(self._scale_timesteps(timesteps))  # (B, d)
        zt_with_t = z_t + p.unsqueeze(0).expand(z_t.size(0), -1, -1) + timestep_embs.unsqueeze(1).expand(-1, z_t.size(1), -1)  # (B, L, d)
        emb_inputs = self.dropout(zt_with_t)  # (B, L, d)
        z_hat_0 = self.btenc(s, emb_inputs, mode, b_seq) # supposed to be (B, L, d)
        return z_hat_0

    def in_batch_negative_sampling(self, diff_masks, mode, b_seq):
        '''
        :param diff_masks: (B, L)
        :param mode: ['SR', 'MBSR', 'BSSR']
        :param b_seq:
            For mode == 'SR', b_seq is None;
            For mode == 'MBSR', b_seq is (B, L)
            For mode == 'BSSR', b_seq is (B, L, bt)
        
        :return:
            valid_idx: (X,)
            tgt_items: (X,), i.e., positive labels, where X is the num of valid targets
            mask_with_fn: (X, X)
            tgt_b_seq:
                For mode == 'SR', tgt_b_seq is None;
                For mode == 'MBSR', tgt_b_seq is (X,)
                For mode == 'BSSR', tgt_b_seq is (X, bt)
        '''
        tgt_items = diff_masks.view(-1) # (BL,)
        valid_idx = tgt_items.nonzero().squeeze() # (X,)
        tgt_items = tgt_items[valid_idx] # filtering out the indices not in the diffu pos, (X,)

        # Mask the positions with the same item ID as 0, and filter out the false negative samples
        mask_with_fn = (tgt_items != tgt_items.unsqueeze(1)).float()  # (X, X)

        if mode == 'MBSR':
            tgt_b_seq = b_seq.view(-1)[valid_idx] # (X,)

        elif mode == 'BSSR':
            bt = b_seq.size(-1)
            tgt_b_seq = b_seq.view(-1, bt)[valid_idx] # (X, bt)

        else:
            tgt_b_seq = None

        return valid_idx, tgt_items, mask_with_fn, tgt_b_seq

    def calculate_vlb_with_rounding_loss(self, z_hat_0, pos, neg, weight=None):
        '''
        (ICLR 23) DiffuSeq:
        \sum{t=2}_T ||z_0 - f_\theta(z_t, t)||^2 + ||e - f_\theta(z_1, 1)||, in Eq.(2)
        or (CIKM 24) CaDiRec in Eq.(14)
        :param z_hat_0: (X, d), i.e., f_\theta(z_t, b, t)
        :param pos: (X, d), positive sample z_0, replaced by e only when t=1, only for BCE
        :param neg: (X, d), negative sample centroids z_0, replaced by e only when t=1, only for BCE
        :param weight: (X,), loss weights for each pair based on the interaction behavior type
        '''
        if self.loss_type == 'MSE':
            loss = self.loss_func(z_hat_0, pos)

        else:
            pos_logits = torch.sum(z_hat_0 * pos, -1)  # (X,)
            neg_logits = torch.sum(z_hat_0 * neg, -1)  # (X,)
            loss = self.loss_func(pos_logits, neg_logits, weight)

        return loss

    def calculate_nll_loss(self, z_hat_0, item_emb, labels, weight=None):
        '''
        Negative log-likelihood loss
        :param z_hat_0: (X, d), i.e., f_\theta(z_t, b, t)
        :param item_emb: original Backbone's self.item_emb
        :param labels: (X,), ground truth for predicted item id
        '''
        logits = torch.matmul(z_hat_0, item_emb.weight.transpose(0, 1)) # (X, |I|+1)
        loss_func = nn.CrossEntropyLoss(reduction='none', ignore_index=0)
        decoder_nll = loss_func(logits, labels) # (X,)
        if weight is None:
            return decoder_nll.mean(dim=-1)

        else:
            return (weight * decoder_nll).mean(dim=-1)

    def training_cloze_task_losses(self, aug_id_tensors, item_emb, b_emb, get_ba_perturbed_emb, p, diff_masks, t, eps=1e-12):
        '''
        :param aug_id_tensors: id_tensors dict
            'mode': ['SR', 'MBSR', 'BSSR'],
            'aug_item_batches': (B, L),
            'tgt_item_batches': (B, L), original ids of the augmented sequence, including masked ids
            'aug_b_batches': None for SR; (B, L) for MBSR; (B, L, bt) for BSSR
        :param item_emb: original Backbone's self.item_emb, primarily used during the loss calculation phase for looking up some item tokens
        :param b_emb: behavior embedding table or None
        :param get_ba_perturbed_emb: In Backbone_Aug, behavior_aware_emb_perturb method:
            Required parameters:
                item_seq: i.e., aug_item_batches, (B, L)
                **dict: i.e., diffu_aug_id_tensors = {
                    'mode': aug_id_tensors['mode'],
                    'diffusion': True,
                    'input_bt' / 'input_bs' are derived from aug_b_batches depending on mode
                }
        :param p: (L, d), pos_embs, together with diffusion timesteps as input conditions to BTenc
        :param diff_masks: (B, L), where B = 2b, positions for diffusion-regeneration are the item id's ground truth, otherwise 0
        :param t: (B,), sampled timestep indices for data with a size of 2 * batch size
        '''
        mode = aug_id_tensors['mode']
        s = aug_id_tensors['aug_item_batches'] # (B, L)
        b_seq = aug_id_tensors['aug_b_batches']

        diffu_aug_id_tensors = {
            'mode': mode,
            'diffusion': True,
            'input_bt': b_seq,
            'input_bs': b_seq
        }
        z_0 = get_ba_perturbed_emb(s, **diffu_aug_id_tensors) # (B, L, d)
        z_t = self.conditional_q_forward(z_0, t, mask=diff_masks)  # (B, L, d)
        z_hat_0 = self.denoise_p_reverse(s, z_t, p, t, mode, b_seq) # (B, L, d)
        z_0_clone = z_0.clone()

        # According to (ICLR 23), for the L_{VLB} considering the rounding loss,
        # the term at t=1 needs special calculation, i.e., ||e - f_\theta(z_1, 1)||
        # For the remaining t=2~T, the normal calculation is \sum{t=2}_T ||z_0 - f_\theta(z_t, t)||^2

        # valid_idx: (X,)
        # tgt_items: (X,)
        # mask_with_fn: (X, X)
        # tgt_b_seqs: None for SR; (X,) for MBSR; (X, bt) for BSSR
        valid_idx, tgt_items, mask_with_fn, tgt_b_seq = self.in_batch_negative_sampling(diff_masks, mode, b_seq)

        # For t=1, perform the term \mathcal{L}_0
        expanded_valid_t = (t == 1).unsqueeze(-1).expand(s.size()) # (B, L)
        valid_t = expanded_valid_t.reshape(-1)[valid_idx] # (X,)

        z_hat_0 = z_hat_0.view(-1, self.hidden_dims)[valid_idx] # (X, d)

        z_0 = z_0.view(-1, self.hidden_dims)[valid_idx]  # (X, d)
        e = item_emb(s)  # (B, L, d), for the \mathcal{L}_0 term
        e = e.view(-1, self.hidden_dims)[valid_idx]  # (X, d)

        cov_acti = ACTIVATION_FUNCTION[self.cov_acti]
        tgt_num = tgt_items.size(0)
        expanded_items = tgt_items.unsqueeze(0).expand(tgt_num, -1)  # (X, X)
        if mode == 'MBSR':
            tgt_b_weight = torch.mean(cov_acti(b_emb(tgt_b_seq)), dim=-1) # (X,)
            bw = self.inv_baw_norm(tgt_b_weight)
            expanded_b_seqs = tgt_b_seq.unsqueeze(0).expand(tgt_num, -1)  # (X, X)

        elif mode == 'BSSR':
            bt_inten = (2 ** torch.arange(self.behavior_types)).to(tgt_b_seq.device) # (bt,)
            tgt_b_weight = torch.mean(cov_acti(b_emb((bt_inten * tgt_b_seq).sum(dim=-1).long()))) # (X,)
            bw = self.inv_baw_norm(tgt_b_weight)
            expanded_b_seqs = tgt_b_seq.unsqueeze(0).expand(tgt_num, -1, -1)  # (X, X, bt)

        else:
            bw = torch.ones(tgt_num, device=e.device) # (X,)
            expanded_b_seqs = tgt_b_seq # None

        diffu_aug_id_tensors.update({
            'input_bt': expanded_b_seqs,
            'input_bs': expanded_b_seqs
        })
        bap_expanded_item_embs = get_ba_perturbed_emb(expanded_items, **diffu_aug_id_tensors)  # (X, X, d)

        neg_e = torch.sum(          
            item_emb(expanded_items) * mask_with_fn.unsqueeze(-1), dim=1) / (
                        torch.sum(mask_with_fn, dim=1, keepdim=True) + eps
        ) # (X, d)
        neg_z0 = torch.sum(
            bap_expanded_item_embs * mask_with_fn.unsqueeze(-1), dim=1) / (
                         torch.sum(mask_with_fn, dim=1, keepdim=True) + eps
        ) # (X, d)

        # when t = 1, pos is e; or z_0 for any other t value
        # same for neg
        pos = torch.where(valid_t.unsqueeze(1) == True, e, z_0)  # (X, d)
        neg = torch.where(valid_t.unsqueeze(1) == True, neg_e, neg_z0)  # (X, d)

        Lt_term_loss = self.calculate_vlb_with_rounding_loss(z_hat_0, pos=pos, neg=neg, weight=bw)
        # Lt_term_loss = self.calculate_vlb_with_rounding_loss(z_hat_0, pos=pos, neg=neg)

        # nll loss for -log{p_\theta(s|\hat{z}_0)}
        nll_loss = self.calculate_nll_loss(z_hat_0, item_emb, tgt_items, weight=bw)
        # nll_loss = self.calculate_nll_loss(z_hat_0, item_emb, tgt_items)

        return Lt_term_loss, nll_loss, z_0_clone

    def init_ddim_variables(self):
        self.ddim_indices = list(range(0, self.timesteps, self.ddim_step)) # make sure start from 0 idx
        if len(self.ddim_indices) == 1:
            self.ddim_indices = [0, 1, self.timesteps-1]

        elif self.ddim_indices[1] > 1:
            self.ddim_indices = [0, 1] + self.ddim_indices[1:]

        self.sub_timestep_num = len(self.ddim_indices)

        self.ddim_betas = self.betas[self.ddim_indices]
        self.ddim_alphas_cumprod = self.alphas_cumprod[self.ddim_indices]

        # [1.         0.9999     0.99978009 0.89514159 0.65634701 0.39401112
        #  0.19357201 0.07779666 0.02556749 0.00686828 0.00150752]
        self.ddim_alphas_cumprod_prev = np.append(1.0, self.ddim_alphas_cumprod[:-1])

        self.ddim_sqrt_recipm1_alphas_cumprod = self.sqrt_recipm1_alphas_cumprod[self.ddim_indices]
        self.ddim_sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod[self.ddim_indices]

        self.ddim_posterior_variance = (
                self.ddim_betas * (1.0 - self.ddim_alphas_cumprod_prev) / (1.0 - self.ddim_alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.ddim_posterior_log_variance_clipped = np.log(
            np.append(self.ddim_posterior_variance[1], self.ddim_posterior_variance[1:])
        )

    def v2eta(self, v, eps=1e-12):
        '''
        :param v: (B, L, 1) for SR; (B, L, d) for MBSR/BSSR
        :return:
        '''
        vmin = v.min()
        vmax = v.max()
        return torch.clamp((v - vmin) / (vmax - vmin + eps), min=0.0, max=1.0)

    def get_current_ddim_coefs(self, n, v, eps=1e-12):
        '''
        :param n: sub_timesteps index, from self.sub_timestep_num-1 to 0
        :param v: (B, L, d)
        '''
        self.one_minus_alphas_cumprod_prev = 1.0 - self.ddim_alphas_cumprod_prev[n]

        ## DDIM-like var parameterization
        eta = self.v2eta(v)
        self.behavior_aware_Sigma = eta * extract_into_tensor(
            1.0 - self.ddim_alphas_cumprod_prev,
            torch.tensor(n).to(v.device),
            v.shape
        )

        self.sqrt_one_minus_alphas_cumprod_prev_minus_bcov = torch.sqrt(
            torch.tensor(self.one_minus_alphas_cumprod_prev).to(v.device) -
            self.behavior_aware_Sigma + eps
        )  # (b, L, *)

        ddim_posterior_coef1_for_z0 = torch.sqrt(
            torch.tensor(self.ddim_alphas_cumprod_prev[n]).to(v.device)
        ) - self.sqrt_one_minus_alphas_cumprod_prev_minus_bcov / torch.tensor(
            self.ddim_sqrt_recipm1_alphas_cumprod[n] + eps
        ).to(v.device) # (b, L, *)

        ddim_posterior_coef2_for_zt = self.sqrt_one_minus_alphas_cumprod_prev_minus_bcov / torch.tensor(
            self.ddim_sqrt_one_minus_alphas_cumprod[n] + eps
        ).to(v.device) # (b, L, *)

        return ddim_posterior_coef1_for_z0, ddim_posterior_coef2_for_zt

    def specific_pos_corrupted_with_noise(self, aug_seq_output, diff_masks, noise=None):
        '''
        :param aug_seq_output: (B, L, d)
        :param diff_masks: (B, L)
        :return: (B, L, d)
        '''
        if noise is None:
            noise = torch.randn_like(aug_seq_output) # (B, L, d)

        corrupted_seq_output = torch.where(diff_masks.unsqueeze(-1) == 0, aug_seq_output, noise) # (B, L, d)
        return corrupted_seq_output

    def behavior_aware_i_sample(self, s, z_t, p, timesteps, n, mode, b_seq, v, eps=1e-12):
        '''
        :param s: (B, L)
        :param z_t: (B, L, d)
        :param p: (L, d)
        :param timesteps: (B,)
        :param n: sub_timesteps index, from self.sub_timestep_num-1 to 0
        :param mode: ['SR', 'MBSR', 'BSSR']
        :param b_seq:
            For 'SR', b_seq is None
            For 'MBSR', b_seq is (B, L)
            For 'BSSR', b_seq is (B, L, bt)
        :param v: (B, L, 1) for 'SR'; (B, L, d) for 'MBSR' / 'BSSR', 
        used to parameterize the behavior-aware variance, which in turn determines the DDIM coefficients for z_0 and z_t
        ** if follow iDDPM, we should parameterize the behavior-aware variance as
        \Sigma_\theta(b_\ell, t) = exp(v * \log(\beta_t) + (1-v) * \log(\tilde(\beta_t))),
        where \tilde(\beta_t) = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t} * \beta_t
        :return: (B, L, d)
        '''
        z_0 = self.denoise_p_reverse(s, z_t, p, timesteps, mode, b_seq) # (B, L, d)
        ddim_coef1_for_z0, ddim_coef2_for_zt = self.get_current_ddim_coefs(n, v) # (B, L, d)
        z_t_minus_one = ddim_coef1_for_z0 * z_0 + ddim_coef2_for_zt * z_t # (B, L, d)

        if n == 0:
            return z_t_minus_one

        else:
            noise = torch.randn_like(z_t_minus_one)  # (B, L, d)
            return z_t_minus_one + torch.sqrt(self.behavior_aware_Sigma + eps) * noise  # (B, L, d)

    def behavior_aware_sampling_reverse(self, aug_id_tensors, z_0, v, p, diff_masks):
        '''
        B = 2b for default
        :param aug_id_tensors:
            'mode': ['SR', 'MBSR', 'BSSR'],
            'aug_item_batches': (B, L),
            'tgt_item_batches': (B, L), original ids of the augmented sequence, including masked ids
            'aug_b_batches': None for SR; (B, L) for MBSR; (B, L, bt) for BSSR
        :param z_0: (B, L, d), behavior-aware perturbed item sequence representations
        :param v: (B, L, 1) for 'SR'; (B, L, d) for 'MBSR' / 'BSSR', 
        used to parameterize the behavior-aware variance, which in turn determines the DDIM coefficients for z_0 and z_t
        :param p: (L, d), pos_emb from the backbone model
        :param diff_masks: (B, L), positions for diffusion-regeneration are the item id's ground truth, otherwise 0
        :return:
        '''
        mode = aug_id_tensors['mode']
        s = aug_id_tensors['aug_item_batches']  # (B, L)
        b_seq = aug_id_tensors['aug_b_batches']

        z_t = self.specific_pos_corrupted_with_noise(
            z_0, diff_masks
        ) # (B, L, d), initialized noisy state on diffusion-selected positions

        for n, cur_step in zip(reversed(range(self.sub_timestep_num)), reversed(self.ddim_indices)):
            step_tensor = torch.full(
                (z_0.shape[0],), cur_step,
                device=z_0.device
            ) # (B,)

            z_t = torch.where(
                diff_masks.unsqueeze(-1) == 0,
                z_0, z_t
            )

            z_t = self.behavior_aware_i_sample(
                s, z_t, p, step_tensor, n, mode, b_seq, v
            ) # (B, L, d)

        return z_t