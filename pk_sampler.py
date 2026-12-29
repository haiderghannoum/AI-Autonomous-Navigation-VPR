import random
from torch.utils.data import Sampler


class PKBatchSampler(Sampler):
    """Yields batches where every batch contains P classes with K samples each.

    Batch size = P * K. The number of batches per "epoch" is finite and
    derived from the total number of labelled samples.
    """

    def __init__(self, labels, p=4, k=4, samples_per_epoch=None):
        self.p = p
        self.k = k
        self.batch_size = p * k
        self.labels = list(labels)

        # Group indices by class label
        self.label_to_indices = {}
        for idx, label in enumerate(self.labels):
            self.label_to_indices.setdefault(label, []).append(idx)

        self.unique_classes = list(self.label_to_indices.keys())

        # Total batches = how many P*K chunks we can form from the dataset
        if samples_per_epoch is None:
            samples_per_epoch = len(self.labels)
        self.num_batches = max(1, samples_per_epoch // self.batch_size)

    def __iter__(self):
        # Shuffle class order so each epoch covers different groupings
        class_order = self.unique_classes.copy()
        random.shuffle(class_order)

        batches = []
        for start in range(0, len(class_order) - self.p + 1, self.p):
            selected_classes = class_order[start:start + self.p]
            batch = []
            for cls in selected_classes:
                indices = self.label_to_indices[cls]
                if len(indices) >= self.k:
                    sampled = random.sample(indices, self.k)
                else:
                    sampled = random.choices(indices, k=self.k)
                batch.extend(sampled)
            batches.append(batch)

        random.shuffle(batches)
        # If we have more slots than full class groups, cycle through batches
        # so we still hit `num_batches` without going infinite.
        for i in range(self.num_batches):
            yield batches[i % len(batches)]

    def __len__(self):
        return self.num_batches
