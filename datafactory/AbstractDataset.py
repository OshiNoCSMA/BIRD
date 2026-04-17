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

class AbstractDatatset():
    def __init__(self, dataset_name, path_list, dict_list):
        self.dataset_name = dataset_name
        self.path_list = path_list
        self.dict_list = dict_list

        self.userset = set()
        self.itemset = set()
        self.interaction_num = 0
        self.all_behavior_type = 0

    def determine_behavior_type(self, l):
        idx = len(l)
        while(idx):
            if int(l[idx-1]) == 1:
                return idx
            idx -= 1
        return idx

    def printout_base_dataset_info(self, user_train):
        print_dataset_msg = '\n'
        print_dataset_msg += set_color('Basic Statistics of ' +
                                       self.dataset_name + ' Dataset:\n', 'white')
        print_dataset_msg += set_color('# User Num: ' + str(len(self.userset)) + '\n', 'white')
        print_dataset_msg += set_color('# Max UserId: ' + str(max(self.userset)) + '\n', 'white')
        print_dataset_msg += set_color('# Item Num: ' + str(len(self.itemset)) + '\n', 'white')
        print_dataset_msg += set_color('# Max ItemId: ' + str(max(self.itemset)) + '\n', 'white')
        print_dataset_msg += set_color('# Interaction Num: ' + str(self.interaction_num) + '\n', 'white')
        print_dataset_msg += set_color('# Behavior Type Num: ' + str(self.all_behavior_type) + '\n', 'white')

        total_seq_length = 0.0
        for u in user_train:
            total_seq_length += len(user_train[u])

        print_dataset_msg += set_color(f'# Avg Seq Length: {total_seq_length / len(user_train):.2f}' + '\n', 'white')
        print(print_dataset_msg)