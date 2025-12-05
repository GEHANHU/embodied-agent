from RHEP.BaseModules.BaseFunctionManager import BaseFunctionManager

fn1 ="""
def add(a, b):
    return a + b
"""

fn2 = """
def add_10_times(a, b):
    for i in range(10):
        a += b
    return a
"""

fn3 = """
def multiply(a, b):
    return a * b
"""

fn4 = """
def final_test():
    '''
    return 63
    '''
    c = add_10_times(1, 2)
    return multiply(c, 3)
"""

fn5 = """
def final_test():
    '''
    return 15
    '''
    c = 5
    return multiply(c, 3)
"""

fnfalt1 = """
def final_test_1():
    '''
    return 63
    '''
    c = add_10_times(1, 2)
    dfsdfsdf
    return multiply(c, 3)
"""

fnfalt2 = """
def final_test_2():
    '''
    return 63
    '''
    c = add_1_times(1, 2)
    return multiply(c, 3)
"""

if __name__ == "__main__":
    
    # 测试 1： 基础测试
    
    functions = [fn1, fn2, fn3]
    
    manager = BaseFunctionManager("./ckpt/test_func")
    
    print(manager.add_function(functions))
    print(manager.add_function(fn4)) # 注意，同一层级之间不可相互引用
    called_fn = manager.get_function('final_test')
    print(called_fn())
    print(manager.get_function('add')(1, 2))
    print(manager.get_function('add_10_times')(1, 2))
    print(manager.get_function('multiply')(32, 3))
    
    # 测试覆盖
    print(manager.add_function(fn5))
    print(manager.get_function('final_test')())
    
    
    # 测试 2： 调用问题测试
    try:
        manager.add_function(fnfalt1)
        print(manager.get_function('final_test_1')())
    except Exception as e:
        print(e)
        
    try:
        manager.add_function(fnfalt2)
        print(manager.get_function('final_test_2')())
    except Exception as e:
        print(e)
        
    # 测试删除
    
    #print(manager.namespace)
    print(manager.function_name_list)
    manager.del_function('add_10_times')
    print('/////////////////////////////////////////////////////////////////')
    #print(manager.namespace)
    print(manager.function_name_list)