from RHEP.APIs.APIprocesser import APIProcesser
import RHEP.APIs.AlfredAPI as AlfredAPI
import importlib.util
import os


processor = APIProcesser(AlfredAPI.__file__, function_filter_list=["add"])

# 输出函数名列表
print("Function Names:", processor.function_name_list)

# 输出 BaseFunction 列表
base_functions = processor.get_base_fn_list()
print("BaseFunction List:", base_functions)

# 输出 API 描述信息
api_description = processor.get_api_description()
print("API Description:", api_description)