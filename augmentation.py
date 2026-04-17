import copy
import random
import numpy as np

class BIRD_Remove(object):
    """Randomly drop items from the sequence and return an all-zero auxiliary mask.

    The returned `mask` keeps the original sequence length convention used by the
    augmentation pipeline, but removal itself is represented only through the
    shortened output sequence rather than non-zero mask entries.
    """

    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence, beh_intensity=None):
        copied_sequence = copy.deepcopy(sequence)
        mask = [0 for _ in range(len(copied_sequence))]
        if len(sequence) == 0:
            return copied_sequence, mask

        remove_nums = int(self.tao * len(copied_sequence))
        if remove_nums == 0:
            return copied_sequence, mask

        remove_idx = np.random.choice(range(len(copied_sequence)), size=remove_nums, replace=False)
        temp_mask = np.ones(len(copied_sequence), dtype=bool)
        temp_mask[remove_idx] = False
        return np.array(copied_sequence)[temp_mask].tolist(), mask


class BIRD_Mask(object):
    """Replace sampled items with `mask_id` and mark those positions in `mask`.

    The returned `mask` is an item-id carrier rather than a pure boolean mask:
    selected positions are filled with `mask_id`, and unselected positions remain 0.
    """

    def __init__(self, gamma=0.7, mask_id=0):
        self.gamma = gamma
        self.mask_id = mask_id

    def __call__(self, sequence):
        copied_sequence = copy.deepcopy(sequence)
        mask = [0 for _ in range(len(copied_sequence))]
        if len(sequence) == 0:
            return copied_sequence, mask

        mask_nums = int(self.gamma * len(copied_sequence))
        if mask_nums == 0:
            return copied_sequence, mask

        mask_values = [self.mask_id for _ in range(mask_nums)]
        mask_idx = np.random.choice(range(len(copied_sequence)), size=mask_nums, replace=False)
        for idx, mask_value in zip(mask_idx, mask_values):
            copied_sequence[idx] = mask_value
            mask[idx] = mask_value
        return copied_sequence, mask


class BIRD_Diffusion(object):
    """Keep the sequence unchanged and mark diffusion-selected positions in `mask`.

    The returned `mask` stores the original item ids at sampled positions and 0
    elsewhere, so downstream code can identify which tokens participate in
    diffusion without altering the visible input sequence.
    """

    def __init__(self, beta=0.1):
        self.beta = beta

    def __call__(self, sequence):
        copied_sequence = copy.deepcopy(sequence)
        mask = [0 for _ in range(len(copied_sequence))]
        if len(sequence) == 0:
            return copied_sequence, mask

        diff_nums = max(int(self.beta * len(copied_sequence)), 1)
        diff_idx = np.random.choice(range(len(copied_sequence)), size=diff_nums, replace=False)
        mask = np.array(mask)
        mask[diff_idx] = np.array(copied_sequence)[diff_idx]
        return copied_sequence, mask.tolist()


class BIRD_Copy(object):
    """Return an unchanged copy of the sequence (and behavior sequence, if provided).

    The auxiliary `mask` is always all zeros, indicating that no positions were
    explicitly selected by the augmentation operator.
    """

    def __call__(self, seq, b_seq=None, beh_intensity=None):
        copied_seq = copy.deepcopy(seq)
        mask = [0 for _ in range(len(copied_seq))]
        if b_seq is not None:
            copied_b_seq = copy.deepcopy(b_seq)
            return copied_seq, copied_b_seq, mask
        return copied_seq, mask


class BIRD_Random(object):
    """Uniformly sample one sequence-level BIRD augmentation per call."""

    def __init__(self, tao=0.2, gamma=0.7, beta=0.1, mask_id=0):
        self.data_augmentation_methods = [
            BIRD_Remove(tao=tao),
            BIRD_Mask(gamma=gamma, mask_id=mask_id),
            BIRD_Copy(),
            BIRD_Diffusion(beta=beta),
        ]

    def __call__(self, sequence):
        augment_method_idx = random.randint(0, len(self.data_augmentation_methods) - 1)
        augment_method = self.data_augmentation_methods[augment_method_idx]
        return augment_method(sequence)


class Prob_Remove(object):
    """Remove items with probabilities inversely proportional to behavior intensity.

    Items with smaller non-zero behavior intensity are more likely to be removed.
    The returned `mask` remains all zeros because removal is represented by the
    shortened `(seq, b_seq)` outputs.
    """

    def __init__(self, tao=0.2):
        self.tao = tao

    def _intensity2invprob(self, beh_intensity):
        beh_intensity = np.array(beh_intensity, dtype=float)
        non_zero_idx = beh_intensity != 0
        beh_intensity[non_zero_idx] = 1.0 / beh_intensity[non_zero_idx]
        intensity_sum = beh_intensity.sum()
        if intensity_sum != 0:
            beh_intensity /= intensity_sum
        return beh_intensity

    def __call__(self, seq, b_seq, beh_intensity):
        copied_seq = copy.deepcopy(seq)
        copied_b_seq = copy.deepcopy(b_seq)
        mask = [0 for _ in range(len(copied_seq))]
        if len(seq) == 0:
            return copied_seq, copied_b_seq, mask

        remove_nums = int(self.tao * len(copied_seq))
        if remove_nums == 0:
            return copied_seq, copied_b_seq, mask

        remove_idx = np.random.choice(
            range(len(copied_seq)),
            size=remove_nums,
            p=self._intensity2invprob(beh_intensity),
            replace=False,
        )
        temp_mask = np.ones(len(copied_seq), dtype=bool)
        temp_mask[remove_idx] = False
        return np.array(copied_seq)[temp_mask].tolist(), np.array(copied_b_seq)[temp_mask].tolist(), mask


class Prob_Mask(object):
    """Mask items using behavior-intensity-weighted sampling probabilities.

    The returned `mask` stores `mask_id` at masked positions and 0 elsewhere,
    matching the masked tokens written into the copied item sequence.
    """

    def __init__(self, gamma=0.7, mask_id=0):
        self.gamma = gamma
        self.mask_id = mask_id

    def _intensity2prob(self, beh_intensity):
        beh_intensity = np.array(beh_intensity, dtype=float)
        intensity_sum = beh_intensity.sum()
        if intensity_sum != 0:
            beh_intensity /= intensity_sum
        return beh_intensity

    def __call__(self, seq, b_seq, beh_intensity):
        copied_seq = copy.deepcopy(seq)
        copied_b_seq = copy.deepcopy(b_seq)
        mask = [0 for _ in range(len(copied_seq))]
        if len(seq) == 0:
            return copied_seq, copied_b_seq, mask

        mask_nums = int(self.gamma * len(copied_seq))
        if mask_nums == 0:
            return copied_seq, copied_b_seq, mask

        mask_values = [self.mask_id for _ in range(mask_nums)]
        mask_idx = np.random.choice(
            range(len(copied_seq)),
            size=mask_nums,
            p=self._intensity2prob(beh_intensity),
            replace=False,
        )
        for idx, mask_value in zip(mask_idx, mask_values):
            mask[idx] = mask_value
            copied_seq[idx] = mask_value
        return copied_seq, copied_b_seq, mask


class Prob_Diffusion(object):
    """Sample diffusion positions while keeping item and behavior sequences unchanged.

    The returned `mask` stores the original item ids at sampled positions and 0
    elsewhere, so downstream diffusion code can recover the selected tokens.
    """

    def __init__(self, beta=0.1):
        self.beta = beta

    def __call__(self, seq, b_seq, beh_intensity=None):
        copied_seq = copy.deepcopy(seq)
        copied_b_seq = copy.deepcopy(b_seq)
        mask = [0 for _ in range(len(copied_seq))]
        if len(seq) == 0:
            return copied_seq, copied_b_seq, mask

        diff_nums = max(int(self.beta * len(copied_seq)), 1)
        diff_idx = np.random.choice(range(len(copied_seq)), size=diff_nums, replace=False)
        mask = np.array(mask)
        mask[diff_idx] = np.array(copied_seq)[diff_idx]
        return copied_seq, copied_b_seq, mask.tolist()


class BIRD_Prob_Random(object):
    """Uniformly sample one behavior-aware BIRD augmentation per call."""

    def __init__(self, tao=0.2, gamma=0.7, beta=0.1, mask_id=0):
        self.data_augmentation_methods = [
            Prob_Remove(tao=tao),
            Prob_Mask(gamma=gamma, mask_id=mask_id),
            BIRD_Copy(),
            Prob_Diffusion(beta=beta),
        ]

    def __call__(self, seq, b_seq, beh_intensity):
        augment_method_idx = random.randint(0, len(self.data_augmentation_methods) - 1)
        augment_method = self.data_augmentation_methods[augment_method_idx]
        return augment_method(seq, b_seq, beh_intensity)