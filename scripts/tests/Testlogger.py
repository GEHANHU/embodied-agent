'''
测试logger能力
'''

TEST_DIR = "./ckpt/test"

from RHEP.Datas.DataCollectLogger import DataLogger
from RHEP.Datas.ModuleLogger import ModuleLogger


print(
    (
        "Hello, "
        "world"
    )
)

TEXT = "This is a test\ntest\ntest"

logger = ModuleLogger(ckpt_path=TEST_DIR)

for i in range(10):
    logger.log(i, TEXT)