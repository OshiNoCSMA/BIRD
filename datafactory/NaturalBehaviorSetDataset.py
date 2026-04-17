from .AbstractDataset import AbstractDatatset

class NaturalBehaviorSetDataset(AbstractDatatset):
    def __init__(self, dataset_name, path_list, dict_list):
        super().__init__(dataset_name=dataset_name,
                         path_list=path_list,
                         dict_list=dict_list)

    def datapacking(self):
        for path, dict in zip(self.path_list, self.dict_list):
            f = open(path, 'r')
            for line in f:
                u = line.rstrip().split(',')[0]
                i = line.rstrip().split(',')[1]
                u = int(u)
                i = int(i)

                behavior_set = [int(b) for b in line.rstrip().split(',')[2:]]
                bt = self.determine_behavior_type(behavior_set)

                # Here we ignore the set that is all zeros (the true negative feedback).
                if bt != 0:
                    self.userset.add(u)
                    self.itemset.add(i)
                    self.interaction_num += 1
                    self.all_behavior_type = max(bt, self.all_behavior_type)
                    dict[u].append([i, bt, behavior_set])
                else:
                    continue
            f.close()

        user_train = self.dict_list[0]
        user_valid = self.dict_list[1]
        user_bvt = self.dict_list[2]
        user_test = self.dict_list[3]

        self.printout_base_dataset_info(user_train)
        return (user_train, user_valid, user_bvt, user_test,
                self.userset, self.itemset, self.all_behavior_type)
