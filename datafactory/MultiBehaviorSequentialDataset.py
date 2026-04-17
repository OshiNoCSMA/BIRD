from .AbstractDataset import AbstractDatatset

class MultiBehaviorSequentialDataset(AbstractDatatset):
    def __init__(self, dataset_name, path_list, dict_list):
        super().__init__(dataset_name=dataset_name,
                         path_list=path_list,
                         dict_list=dict_list)

    def datapacking(self):
        behavior_set = []
        for path, dict in zip(self.path_list, self.dict_list):
            f = open(path, 'r')
            for line in f:
                u = line.rstrip().split(',')[0]
                i = line.rstrip().split(',')[1]
                bt = line.rstrip().split(',')[2]
                u = int(u)
                i = int(i)
                bt = int(bt)

                behavior_set = [int(b) for b in line.rstrip().split(',')[4:]]

                # Here we ignore the set that is all zeros (the true negative feedback).
                if bt != 0:
                    self.userset.add(u)
                    self.itemset.add(i)
                    self.interaction_num += 1
                    dict[u].append([i, bt, behavior_set])
                else:
                    continue
            f.close()

        self.all_behavior_type = len(behavior_set)
        user_train = self.dict_list[0]
        user_valid = self.dict_list[1]
        user_bvt = self.dict_list[2]
        user_test = self.dict_list[3]

        self.printout_base_dataset_info(user_train)
        return (user_train, user_valid, user_bvt, user_test,
                self.userset, self.itemset, self.all_behavior_type)
