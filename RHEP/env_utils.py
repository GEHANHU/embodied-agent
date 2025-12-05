from regex import R
from sqlalchemy import REAL
from sympy import im
from torch import rand_like


COMPLETESIGNAL = "task completed"

REAL_NAVIGATION_POINTS = [
    "oven", 
    "kitchen_counter", 
    "sink", 
    "left_desk", 
    "mid_desk", 
]

REAL_OBJECTS = [
    "banana", 
    "orange",
    "apple",
    "green can", 
    "paper ball", 
    "basket", 
    "bottle", 
    "cup"
]

# 捡起 -> 搬运 -> 放下
REAL_TASK_LIST_1 = [
    "Please pick up a banana and put it to the desk.",
    "Please pick up a gum box and put it to the sink.",
    "Please pick up a paper ball and put it to the oven.",
    "Please pick up a cup and throw it to the trash can near the desk.",
]

#  寻找 -> 捡起 -> 加工 -> 放到指定地点
REAL_TASK_LIST_2 = [
    "please heat the banana and put it to the desk.",
    "please clean the apple and put it to the oven.",
    "please clean the bottle and put it to the desk.",
    "please heat the cup and put it to the sink.",
]

#  寻找 -> 放到篮⼦中 -> 将篮⼦放到指定地点
REAL_TASK_LIST_3 = [
    "Please pick up the bottle, put it into the basket and take basket to the sink.",
    "Please pick up the gum box, put it into the basket and take basket to the desk.",
    "Please pick up the banana, put it into the basket and take basket to the sink.",
    "Please pick up the cup, put it into the basket and take basket to the sink.",
]

'''
import numpy as np

REAL_TASKS_LIST = [
    
]

for i in range(10):
    random_numbers = np.random.choice(12, size=3, replace=False)
    
    buffer = []
    
    for random_number in random_numbers:
        random_number = random_number + 1  # 1-12
        type = (random_number - 1) // 4
        id = random_number % 4
        
        buffer.append(f"REAL_TASK_LIST_{type + 1}[{id}]")
    
    REAL_TASKS_LIST.append(buffer)
    
print(REAL_TASKS_LIST)
    
for i in range(len(REAL_TASKS_LIST)):
    print(f"REAL_TASKS_LIST[{i}]: ", end="")
    for j in range(len(REAL_TASKS_LIST[i])):
        print(f"{eval(REAL_TASKS_LIST[i][j])}", end=", ")
        
    print()
'''





REAL_TASKS_LIST = [
    [REAL_TASK_LIST_3[0], REAL_TASK_LIST_2[3], REAL_TASK_LIST_3[3]], 
    [REAL_TASK_LIST_3[1], REAL_TASK_LIST_1[1], REAL_TASK_LIST_2[0]], 
    [REAL_TASK_LIST_3[0], REAL_TASK_LIST_1[2], REAL_TASK_LIST_2[3]], 
    [REAL_TASK_LIST_2[2], REAL_TASK_LIST_2[3], REAL_TASK_LIST_1[0]], 
    [REAL_TASK_LIST_2[2], REAL_TASK_LIST_1[2], REAL_TASK_LIST_3[2]], 
    [REAL_TASK_LIST_1[2], REAL_TASK_LIST_3[0], REAL_TASK_LIST_3[1]], 
    [REAL_TASK_LIST_3[1], REAL_TASK_LIST_1[0], REAL_TASK_LIST_3[0]], 
    [REAL_TASK_LIST_3[3], REAL_TASK_LIST_1[2], REAL_TASK_LIST_3[2]], 
    [REAL_TASK_LIST_2[0], REAL_TASK_LIST_1[2], REAL_TASK_LIST_3[2]], 
    [REAL_TASK_LIST_3[0], REAL_TASK_LIST_1[2], REAL_TASK_LIST_1[3]]
]



    

REAL_TASKS = [
    REAL_TASK_LIST_1,
    REAL_TASK_LIST_2,   
    REAL_TASK_LIST_3
]

HABITAT_ACTION_TYPES = [
    'navigate to the ',
    'pick up the ',
    'open the ',
    'close the ',
    'place at the '
]

ALFRED_ACTION_TYPES = [
    "find a ",
    "pick up the ",
    "put down the object in hand",
    "drop the object in hand",
    "open the ",
    "close the ",
    "turn on the ",
    "turn off the ",
    "slice the "
]

ALFREDValidEvalSets = [
'base', 'common_sense', 'complex_instruction', 'spatial', 
'visual_appearance', 'long_horizon'
]


HabitatValidEvalSets = [
    'base', 'common_sense', 'complex_instruction', 
    'spatial_relationship', 'visual_appearance', 'long_horizon'
] 

def get_objects(action_types: list[str], actions_list: list[str]) -> list[str]:
    '''
    获取action中的所有可能object
    '''
    objs = []
    for action in actions_list:
        for action_type in action_types:
            if action_type in action:
                # 表明就是type
                type_len = len(action_type)
                obj = action[type_len:]  
                if len(obj) > 0: # object 长度肯定要大于0才行
                    objs.append(obj)
                break # 下一个 action
            
    return list(set(objs)) # 去重   