from collections import defaultdict
from .AbstractDataset import AbstractDatatset

class SequentialDataset(AbstractDatatset):
    def __init__(self, dataset_name, path_list, dict_list):
        super().__init__(dataset_name=dataset_name,
                         path_list=path_list,
                         dict_list=dict_list)

    def datapacking(self):
        user_valid = defaultdict(list)
        user_bvt = defaultdict(list)
        user_test = defaultdict(list)

        for path, dict in zip(self.path_list, self.dict_list):
            f = open(path, 'r')
            for line in f:
                user, items = line.strip().split(" ", 1)
                user = int(user)
                self.userset.add(user)

                items = items.split(" ")
                items = [int(item) for item in items]

                self.interaction_num += len(items)

                dict[user].extend(items[:-2])
                user_valid[user].append(items[-2])
                user_test[user].append(items[-1])

                for item in items:
                    self.itemset.add(item)

            f.close()

        user_seq = self.dict_list[0]
        self.all_behavior_type = 1

        self.printout_base_dataset_info(user_seq)
        return (user_seq, user_valid, user_bvt, user_test,
                self.userset, self.itemset, self.all_behavior_type)