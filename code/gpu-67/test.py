a=(0,1)
print(len(a))
from transformers import file_utils

print(file_utils.TRANSFORMERS_CACHE)
# 或者新版本中：
from transformers.utils import TRANSFORMERS_CACHE
print(TRANSFORMERS_CACHE)