import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import faiss
import warnings

def gelu(x):
    """
    Implementation of the gelu activation function.
    For information: OpenAI GPT's gelu is slightly different
    (and gives slightly different results):
    0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) *
    (x + 0.044715 * torch.pow(x, 3))))
    Also see https://arxiv.org/abs/1606.08415

    Reference from: ICLRec: https://github.com/salesforce/ICLRec
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def elu(x, alpha=1.0):
    ''' Here, we extra plus one to keep all the value postive '''
    return torch.where(x > 0, x, alpha * (torch.exp(x) - 1)) + 1

def square(x):
    ''' i.e., x^2 '''
    return x ** 2

def abs(x):
    ''' i.e., when x>=0, x; x<0, -x '''
    return torch.where(x >= 0, x, -x)

def identity(x):
    '''i.e., x itself'''
    return x

def swish(x):
    return x * torch.sigmoid(x)

ACTIVATION_FUNCTION = {
    "gelu": gelu,
    "relu": F.relu,
    "elu": elu,
    "square": square,
    "abs": abs,
    "identity": identity,
    "swish": swish
}

class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=(1,))
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=(1,))
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs

class LayerNorm(nn.Module):
    """
    Construct a layernorm module in the TF style (epsilon inside the square root).
    Reference from: ICLRec: https://github.com/salesforce/ICLRec
    """
    def __init__(self, hidden_size, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias

class BatchNorm(nn.Module):
    '''
    take the input as the shape of (B, L, D), different from nn.BatchNorm1d (N, C, L)
    Reference from: https://github.com/Antinomy20001/BatchNorm_Pytorch_Experiment/blob/master/BatchNorm.py
    '''
    def __init__(self, hidden_dims):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.eps = 1e-5
        self.momentum = 0.1

        # hyper parameters
        self.gamma = nn.Parameter(torch.Tensor(self.hidden_dims), requires_grad=True)
        self.beta = nn.Parameter(torch.Tensor(self.hidden_dims), requires_grad=True)

        # moving average
        self.moving_mean = torch.zeros(self.hidden_dims)
        self.moving_var = torch.ones(self.hidden_dims)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.gamma)
        nn.init.zeros_(self.beta)
        nn.init.ones_(self.moving_var)
        nn.init.zeros_(self.moving_mean)

    def batch_norm(self, x, gamma, beta, moving_mean, moving_var,
                   is_training=True, eps=1e-5, momentum=0.9):
        assert x.shape[-1] == self.hidden_dims
        mu = torch.mean(x, dim=(0, 1), keepdim=True) # (d, )
        var = torch.std(x, dim=(0, 1), unbiased=False) # (d, )
        if is_training:
            x_hat = (x - mu) / torch.sqrt(var + eps)
            moving_mean = momentum * moving_mean + (1.0 - momentum) * mu
            moving_var = momentum * moving_var + (1.0 - momentum) * var
        else:
            x_hat = (x - moving_mean) / torch.sqrt(moving_var + eps)
        out = gamma * x_hat + beta

        return out, moving_mean, moving_var

    def forward(self, x):
        '''
        :param x: expected (b, L, d)
        '''
        self.moving_mean = self.moving_mean.to(x.device)
        self.moving_var = self.moving_var.to(x.device)

        bn_x, self.moving_mean, self.moving_var = self.batch_norm(x, self.gamma, self.beta,
                                                                  self.moving_mean, self.moving_var,
                                                                  self.training, self.eps, self.momentum)
        return bn_x

# https://faiss.ai/cpp_api/struct/structfaiss_1_1Clustering.html
# https://www.aiuai.cn/aifarm1747.html
class KMeans(object):
    '''
    Reference from: https://github.com/salesforce/ICLRec/blob/master/src/models.py
    '''
    def __init__(self, num_cluster, seed, hidden_size, device="cpu"):
        """
        Args:
            k: number of clusters
        """
        self.seed = seed
        self.num_cluster = num_cluster # 256
        self.max_points_per_centroid = 4096
        self.min_points_per_centroid = 0
        self.gpu_id = 0
        self.device = device
        self.first_batch = True
        self.hidden_size = hidden_size
        self.clus, self.index = self.__init_cluster(self.hidden_size)
        self.centroids = []

    def __init_cluster(
        self, hidden_size, verbose=False, niter=20, nredo=5, max_points_per_centroid=4096, min_points_per_centroid=0
    ):
        print("Cluster train iterations:", niter)
        clus = faiss.Clustering(hidden_size, self.num_cluster)
        clus.verbose = verbose
        clus.niter = niter
        clus.nredo = nredo
        clus.seed = self.seed
        clus.max_points_per_centroid = max_points_per_centroid
        clus.min_points_per_centroid = min_points_per_centroid

        # res: reserve_faiss_gpu_memory()
        res = faiss.StandardGpuResources()
        res.noTempMemory()
        cfg = faiss.GpuIndexFlatConfig()
        cfg.useFloat16 = False
        cfg.device = self.gpu_id
        index = faiss.GpuIndexFlatL2(res, hidden_size, cfg) # use L2-distance to create knn search indices
        return clus, index

    def train(self, x):
        # train to get centroids
        if x.shape[0] > self.num_cluster:
            self.clus.train(x, self.index)
        # get cluster centroids
        centroids = faiss.vector_to_array(self.clus.centroids).reshape(self.num_cluster, self.hidden_size) # (|C|, d)
        # convert to cuda Tensors for broadcast
        centroids = torch.Tensor(centroids).to(self.device)
        self.centroids = nn.functional.normalize(centroids, p=2, dim=1) # L2-normalization

    def query(self, x):
        # self.index.add(x)

        # for each sample, find cluster distance and assignments
        # L2 distance to the nearest cluster for each point (|C|, 1);
        # Index of the nearest cluster (i.e., which cluster each point belongs to, (|C|, 1) scalar)
        D, I = self.index.search(x, 1)

        seq2cluster = [int(n[0]) for n in I]
        seq2cluster = torch.LongTensor(seq2cluster).to(self.device)

        # output (each sequence represents the corresponding cluster label);
        # Center points of the corresponding clusters (b, d)
        return seq2cluster, self.centroids[seq2cluster]

class Normalize(nn.Module):
    def __init__(self, power=2):
        super().__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(-1, keepdim=True).pow(1. / self.power)
        out = x.div(norm)
        return out

class NCELoss(nn.Module):
    """
    Eq. (12): L_{NCE}
    Reference from: https://github.com/salesforce/ICLRec/blob/master/src/modules.py
    Since ICLRec has a denoise option and the subsequent call to PCLoss, it will not be integrated into the info_nce method here.
    """
    def __init__(self, temperature, device):
        super().__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = temperature

    # modified based on: https://github.com/ae-foster/pytorch-simclr/blob/dc9ac57a35aec5c7d7d5fe6dc070a975f493c1a5/critic.py#L5
    def forward(self, batch_sample_one, batch_sample_two, intent_ids=None):
        '''
        :param batch_sample_one: (b, d)
        :param batch_sample_two: (b, d)
        :param intent_ids: (b,)
        :return:
        '''
        # sim**: (b, b)
        sim11 = torch.matmul(batch_sample_one, batch_sample_one.T) / self.temperature
        sim22 = torch.matmul(batch_sample_two, batch_sample_two.T) / self.temperature
        sim12 = torch.matmul(batch_sample_one, batch_sample_two.T) / self.temperature
        b = sim12.shape[-1]

        # avoid contrast against positive intents
        # treat the last target id, i.e., the sequence with the same seq_class_label,
        # as sequences with the same intent, and mask the corresponding positions of the logits.
        if intent_ids is not None:
            intent_ids = intent_ids.contiguous().view(-1, 1)
            mask_11_22 = torch.eq(intent_ids, intent_ids.T).long().to(self.device)
            sim11[mask_11_22 == 1] = float("-inf")
            sim22[mask_11_22 == 1] = float("-inf")
            eye_metrix = torch.eye(b, dtype=torch.long).to(self.device)
            mask_11_22[eye_metrix == 1] = 0
            sim12[mask_11_22 == 1] = float("-inf")

        else:
            mask = torch.eye(b, dtype=torch.long).to(self.device)
            sim11[mask == 1] = float("-inf")
            sim22[mask == 1] = float("-inf")

        raw_scores1 = torch.cat([sim12, sim11], dim=-1) # (b, 2b)
        raw_scores2 = torch.cat([sim22, sim12.transpose(-1, -2)], dim=-1) # (b, 2b)
        logits = torch.cat([raw_scores1, raw_scores2], dim=-2) # (2b, 2b)

        # the logit matrix constructed in this way has positive sample pairs' scores to maximize at each diagonal position.
        labels = torch.arange(2*b, dtype=torch.long, device=logits.device)
        nce_loss = self.criterion(logits, labels)
        return nce_loss

class PCLoss(nn.Module):
    """
    Reference:
    https://github.com/salesforce/PCL/blob/018a929c53fcb93fd07041b1725185e1237d2c0e/pcl/builder.py#L168
    https://github.com/salesforce/ICLRec/blob/master/src/modules.py
    """
    def __init__(self, temperature, device, contrast_mode="all"):
        super().__init__()
        self.contrast_mode = contrast_mode
        self.criterion = NCELoss(temperature, device)

    def forward(self, batch_sample_one, batch_sample_two, intents, intent_ids):
        """
        :param batch_sample_one: (b, d)
        :param batch_sample_two: (b, d)
        :param intents: (b, d) * |C|, i.e., the center points of the clusters to which the user sequence representations in each cluster belong.
        :param intent_ids: (b,) * |C|, i.e., the labels of the clusters to which the user sequence representations in each cluster belong.
        """
        # instance contrast with prototypes
        mean_pcl_loss = 0

        if intent_ids is not None:
            for intent, intent_id in zip(intents, intent_ids):
                ''' intent: (b, d); intent_ids: (b,) '''
                pos_one_compare_loss = self.criterion(batch_sample_one, intent, intent_id)
                pos_two_compare_loss = self.criterion(batch_sample_two, intent, intent_id)
                mean_pcl_loss += pos_one_compare_loss
                mean_pcl_loss += pos_two_compare_loss
            mean_pcl_loss /= 2 * len(intents)

        else:
            for intent in intents:
                pos_one_compare_loss = self.criterion(batch_sample_one, intent, intent_ids=None)
                pos_two_compare_loss = self.criterion(batch_sample_two, intent, intent_ids=None)
                mean_pcl_loss += pos_one_compare_loss
                mean_pcl_loss += pos_two_compare_loss
            mean_pcl_loss /= 2 * len(intents)
        return mean_pcl_loss

# Augmentation encoder
class Extractor(nn.Module):
    def __init__(self, layers, activation='gelu'):
        super().__init__()
        self.dense1 = nn.Linear(layers[0], layers[1])
        self.dense2 = nn.Linear(layers[1], layers[2])
        self.dense3 = nn.Linear(layers[2], layers[3])
        if activation != None:
            self.activation = ACTIVATION_FUNCTION[activation]
        self.normal = Normalize()

    def forward(self, input):
        # Layer 1
        output = self.dense1(input)
        if self.activation != None:
            output = self.activation(output)
        # Layer 2
        output = self.dense2(output)
        if self.activation != None:
            output = self.activation(output)
        # Layer 3
        output = self.dense3(output)
        output = self.normal(output)
        return output

# Diffusion
def get_named_beta_schedule(schedule_name, num_diffusion_timesteps, scale=True, beta_start=None, beta_end=None):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once they are committed to maintain backwards
    compatibility.
    """
    if not scale:
        if beta_start is None or beta_end is None:
            raise ValueError("When 'scale' is False, 'beta_start' and 'beta_end' must be provided")

    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of diffusion steps.
        if scale:
            scale = 1000 / num_diffusion_timesteps
            if beta_start is None or beta_end is None:
                beta_start = scale * 0.0001
                beta_end = scale * 0.02
            else:
                beta_start = scale * beta_start
                beta_end = scale * beta_end

        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )

    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )

    elif schedule_name == 'sqrt':
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: 1-np.sqrt(t + 0.0001),
        )

    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")

def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)

def extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)

class SinusoidalTimestepEmbedding(nn.Module):
    """
    Create sinusoidal timestep embeddings.

    :param timesteps: a 1-D Tensor of b indices, one per batch element. These may be fractional. i.e., (b,), range from 1-T
    :param hidden_dims: the dimension of the output, i.e., 64
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an (b, d) Tensor of positional embeddings.
    """
    def __init__(self, hidden_dims):
        super().__init__()
        self.hidden_dims = hidden_dims

    def forward(self, timesteps, max_period=10000):
        '''
        :param timesteps: (b,)
        :return: timestep embeddings: (b, d)
        '''
        half = self.hidden_dims // 2 # 32
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=timesteps.device)
        args = timesteps[:, None].float() * freqs[None] # (b, 32)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1) # (b, 64)
        if self.hidden_dims % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

class BehaviorAwareMultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_config = config['Model']
        self.bird_config = config['BIRD']
        self.nb = config['behavior_types']

        self.d = self.model_config['hidden_dims']
        self.h = self.bird_config['btenc_heads']
        if self.d % self.h != 0:
            warnings.warn(
                "The hidden size (%d) is not a multiple of the number of "
                "attention heads (%d)" % (self.d, self.h)
            )

        self.d_h = int(self.d / self.h)
        self.d_recon = self.h * self.d_h

        self.mode = self.bird_config['mode']
        if self.mode == 'SR':
            self.qkv_proj = nn.Parameter(torch.randn(3, self.d, self.d_recon))
        else:
            self.qkv_proj = nn.Parameter(torch.randn(3, self.nb+1, self.d, self.d_recon))
        nn.init.xavier_normal_(self.qkv_proj)

        self.bidirectional = self.bird_config['bidirectional']
        self.attn_dropout_prob = self.bird_config['attn_dropout_prob']
        self.attn_dropout = nn.Dropout(self.attn_dropout_prob)
        self.fcl = nn.Linear(self.d_recon, self.d)
        self.final_ln = LayerNorm(self.d)

    def split_head(self, x):
        '''
        :param x: (b, L, d)
        :return: (b, h, L, d/h)
        '''
        split_tensor_shape = x.size()[:-1] + (self.h, self.d_h)
        x = x.view(*split_tensor_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, query, key, value, mask=None, b_seq=None):
        if self.mode == 'SR':
            query, key, value = [
                torch.einsum("bld, dk-> blk", x, self.qkv_proj[l])
                for l, x in zip(range(3), (query, key, value))
            ]

        elif self.mode == 'MBSR':
            ''' b_seq: (b, L) '''
            assert b_seq is not None, "b_seq should be provided when b_seq is 'True'!"
            # (b, L, d) * (bt+1, d, d') * (b, L, bt+1) --> (b, L, d')
            query, key, value = [
                torch.einsum("bld, tdk, blt->blk", x, self.qkv_proj[l],
                             F.one_hot(b_seq, num_classes=self.nb + 1).float())
                for l, x in zip(range(3), (query, key, value))
            ]

        else:
            ''' BSSR: b_seq: (b, L, bt) '''
            assert b_seq is not None, "b_seq should be provided when b_seq is 'True'!"
            bs_seq = torch.cat([torch.zeros(b_seq.size()[:-1] + (1,)).to(b_seq.device), b_seq], dim=-1) # for padding idx 0
            # (b, L, d) * (bt+1, d, d') * (b, L, bt+1) --> (b, L, d')
            query, key, value = [
                torch.einsum("bld, tdk, blt->blk", x, self.qkv_proj[l], bs_seq.float())
                for l, x in zip(range(3), (query, key, value))
            ]

        mh_q = self.split_head(query) # (b, h, L, d/h)
        mh_k = self.split_head(key)  # (b, h, L, d/h)
        mh_v = self.split_head(value)  # (b, h, L, d/h)

        # (b, h, L, d/h) * (b, h, d/h, L) --> (b, h, L, L)
        attn_scores = torch.matmul(mh_q, mh_k.transpose(-1, -2))
        attn_scores = attn_scores / math.sqrt(self.d_h)
        if not self.bidirectional:
            attn_scores += mask

        attn_probs = nn.Softmax(dim=-1)(attn_scores)
        attn_probs = self.attn_dropout(attn_probs)

        # (b, h, L, L) * (b, h, L, d/h) --> (b, h, L, d/h)
        mha_output = torch.matmul(attn_probs, mh_v)

        # (b, h, L, d/h) --> (b, L, h, d/h)
        mha_output = mha_output.permute(0, 2, 1, 3).contiguous()
        recon_tensor_shape = mha_output.size()[:-2] + (self.d_recon,)
        mha_output = mha_output.view(*recon_tensor_shape) # (b, L, d)

        mha_output = self.fcl(mha_output)
        return mha_output

class FeedForwardNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_config = config['Model']
        self.bird_config = config['BIRD']

        self.d = self.model_config['hidden_dims']
        self.hidden_dropout_prob = self.bird_config['hidden_dropout_prob']

        self.activation = nn.ReLU()
        self.conv1 = nn.Conv1d(self.d, self.d, kernel_size=(1,))
        self.dropout1 = nn.Dropout(p=self.hidden_dropout_prob)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(self.d, self.d, kernel_size=(1,))
        self.dropout2 = nn.Dropout(p=self.hidden_dropout_prob)

    def forward(self, x):
        '''
        :param x: expected to be (b, L, d)
        :return:
        '''
        return self.conv2(self.relu(self.dropout1(self.conv1(x.transpose(-1, -2))))).transpose(-1, -2)

class SubLayerConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_config = config['Model']
        self.bird_config = config['BIRD']

        self.hidden_dropout_prob = self.bird_config['hidden_dropout_prob']
        self.norm = LayerNorm(self.model_config['hidden_dims'])
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

    def forward(self, x, sublayer, norm_first=False):
        if norm_first:
            return x + self.dropout(sublayer(self.norm(x)))

        else:
            return self.norm(x + self.dropout(sublayer(x)))

class BTenc_block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_config = config['Model']
        self.bird_config = config['BIRD']

        self.maxlen = self.model_config['maxlen']
        self.bidirectional = self.bird_config['bidirectional']

        self.bmha = BehaviorAwareMultiHeadAttention(config)
        self.ffn = FeedForwardNetwork(config)
        self.input_sublayer = SubLayerConnection(config)
        self.output_sublayer = SubLayerConnection(config)

    def generate_mask(self, s):
        padding_mask = (s > 0).long() # (b, L)
        ori_padding_mask = padding_mask.clone()

        padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
        attn_mask_shape = (1, self.maxlen, self.maxlen) # (1, L, L)

        if self.bidirectional:
            attn_mask = torch.zeros(attn_mask_shape)
        else:
            attn_mask = torch.triu(torch.ones(attn_mask_shape), diagonal=1)
        attn_mask = (attn_mask == 0).unsqueeze(1)
        attn_mask = attn_mask.long()
        attn_mask = attn_mask.to(s.device)

        # (b, 1, 1, L) * (1, 1, L, L)  --> (b, 1, L, L)
        attn_mask = padding_mask * attn_mask
        # (b, 1, L, L)
        attn_mask = (1.0 - attn_mask) * -1e5

        # (b, L), (b, 1, L, L)
        return ori_padding_mask, attn_mask

    def forward(self, s, z_t, mode, b_seq):
        _, attn_mask = self.generate_mask(s)
        if mode == 'SR':
            x = self.input_sublayer(z_t, lambda _x: self.bmha(_x, _x, _x, mask=attn_mask))
        else:
            x = self.input_sublayer(z_t, lambda _x: self.bmha(_x, _x, _x, mask=attn_mask, b_seq=b_seq))

        z_0 = self.output_sublayer(x, lambda _x: self.ffn(_x))
        return z_0

class BTenc(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bird_config = config['BIRD']
        self.blocks = nn.ModuleList([
            BTenc_block(config)
            for _ in range(self.bird_config['btenc_num_blocks'])
        ])

    def forward(self, s, x, mode, b_seq):
        for block in self.blocks:
            x = block(s, x, mode, b_seq)
        return x

class InverseBehaviorAwareWeightedNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw_shift_coef = nn.Parameter(torch.tensor(0.0))
        self.shift_coef_min = 0.0
        self.shift_coef_max = 0.5

    def get_shift_coef(self):
        return self.shift_coef_min + (self.shift_coef_max - self.shift_coef_min) * torch.sigmoid(self.raw_shift_coef)

    def forward(self, weights, eps=1e-8):
        shift_coef = self.get_shift_coef()
        inv_w = 1. / (weights + eps)

        if weights.numel() == 1:
            # std returns nan when weight.numel() is 1
            inv_w_norm = (inv_w - inv_w.mean()) / (inv_w.std(unbiased=False) + eps)
        else:
            inv_w_norm = (inv_w - inv_w.mean()) / (inv_w.std() + eps)

        norm_w = 1.0 + shift_coef * torch.tanh(inv_w_norm)

        return norm_w